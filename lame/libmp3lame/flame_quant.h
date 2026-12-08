/*
 * flame_quant.h -- rate-distortion optimized CBR quantization with lookahead.
 *
 * Included by quantize.c; replaces CBR_iteration_loop() when enabled with
 * lame_set_flame_option(gfp, "enabled", 1). MPEG-1 (32/44.1/48 kHz) only;
 * other sample rates use the stock loop.
 *
 * 1. For every granule and channel (a "unit") a table is built per
 *    scalefactor band: for each useful quantizer step, the distortion and the
 *    bits of the band, for a few ways of rounding it (normal, energy-preserving,
 *    wider dead zones).
 * 2. For a Lagrange multiplier lambda, a search picks the global gain,
 *    scalefac_scale, preflag, subblock gains, scalefactor lengths and
 *    scalefactors of a unit that minimize D + lambda * R. One lambda is shared
 *    by the units of a frame, which splits the bits between granules and
 *    channels.
 * 3. Frames wait in a queue with estimates of their rate-distortion curves:
 *    what the tables say each band would cost by itself, scaled to agree with
 *    one real quantization of the frame. A dynamic program over the bit
 *    reservoir works out, from the frames that follow, what every byte left
 *    in the reservoir after the oldest frame is worth.
 * 4. The oldest frame is then quantized at a few lambdas around the one the
 *    plan expects, and the quantization with the least distortion plus value
 *    of the reservoir it leaves is written.
 *
 * In mid/side frames a side band that is 30 dB or more below its mid band
 * (35 dB below about 1.4 kHz) counts as masked by it.
 *
 * The tables are built only as deep as the lambdas a frame is likely to see
 * need, and deepened when a frame turns out to want more.
 *
 * The stream stays plain CBR: every frame has the same bitrate and size, and
 * only where each frame's data sits in the reservoir changes.
 *
 * Part of the Forecast changes to LAME, under the same license as the library
 * (LGPL, see COPYING).
 */

#include <stdlib.h>
#include "tables.h"
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define FQ_NEON 1
#endif


#define FQ_NS 64             /* quantizer steps kept per band */
#define FQ_SOFF 130          /* step tables cover steps -FQ_SOFF .. 299 */
#define FQ_BIG 1e30f
#define FQ_NV 4              /* rounding variants: normal, energy-preserving, two dead zones */
#define FQ_NONE 0xffff
#define FQ_PTS 48            /* points kept of a frame's rate-distortion curve */
#define FQ_DENSE 6           /* points of the curve on each side of its start that are ptstep apart ... */
#define FQ_SPARSE 4          /* ... and the rest are this many times further apart */
#define FQ_DZMAX 7           /* largest value of a band that is also tried with wider dead zones */
#define FQ_SUB 2             /* the plan interpolates this many steps between points */
#define FQ_CLIMB 0.25        /* step, in log2(lambda), of the search for the quantization of a frame */
#define FQ_DEPTH 3.0         /* the tables first serve lambdas down to this far below where the last frame was ... */
#define FQ_DEEPER 2.0        /* ... and this much further each time that is not enough */
#define FQ_TOPBITS 1.25f     /* the sampled curve of a frame reaches at least this many times its own bits */
#define FQ_TAIL 1            /* table entries kept past the first that is not worth a bit at the floor */
#define FQ_SIDEMASK_LOW 0.316f /* the mid channel masks the side 5 dB less below about 1.4 kHz, where the ear tells the two apart better */
#define FQ_MOFF 60           /* largest scalefactor times largest multiplier */
#define FQ_GMAX 40 /* a multiple of 8 */          /* most global gains searched */
#define FQ_MW (FQ_GMAX + 56 + 2 * FQ_MOFF + 4)

static float fq_istep[FQ_SOFF + 300], fq_step[FQ_SOFF + 300];
static int fq_tables_ready = 0;

/*
 * The code lengths of the Huffman tables that suit a largest value of 1 .. 15
 * (the same sets that choose_table() compares), packed so that one lookup per
 * pair of values counts up to three tables: 21 bits each, indexed by
 * x * 16 + y.
 */
static uint64_t fq_hpack[6][256];
static const unsigned char fq_hclass[16] = { 0, 0, 1, 2, 3, 3, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5 };
static const int fq_hcmax[6] = { 1, 2, 3, 5, 7, 15 }; /* largest value of each class */
/* the same for the two families of tables with escapes (values clipped to 15) */
static uint64_t fq_hesc[256];
#define FQ_HMASK 0x1fffff

static void
fq_tables_init(void)
{
    int     s;
    if (fq_tables_ready)
        return;
    for (s = -FQ_SOFF; s < 300; s++) {
        fq_istep[s + FQ_SOFF] = (float) pow(2.0, -(s - 210) * 0.1875);
        fq_step[s + FQ_SOFF] = (float) pow(2.0, (s - 210) * 0.25);
    }
    {
        static const int first[6] = { 1, 2, 5, 7, 10, 13 }, count[6] = { 1, 2, 2, 3, 3, 3 };
        int     c, t, x, y;
        for (c = 0; c < 6; c++) {
            int const xlen = (int) ht[first[c]].xlen;
            for (x = 0; x < 16; x++)
                for (y = 0; y < 16; y++) {
                    uint64_t v = 0;
                    for (t = 0; t < 3; t++) {
                        /* a class with fewer tables repeats its last one */
                        const uint8_t *const hlen = ht[first[c] + Min(t, count[c] - 1)].hlen;
                        uint64_t const len = (x < xlen && y < xlen) ? hlen[x * xlen + y] : 0;
                        v |= len << (21 * t);
                    }
                    fq_hpack[c][x * 16 + y] = v;
                }
        }
        for (x = 0; x < 16; x++)
            for (y = 0; y < 16; y++)
                fq_hesc[x * 16 + y] = (uint64_t) ht[16].hlen[x * 16 + y] | ((uint64_t) ht[24].hlen[x * 16 + y] << 21);
    }
    fq_tables_ready = 1;
}

typedef struct {
    int     active;
    int     nb, nsf;         /* bands; bands that have a scalefactor */
    int     is_short;
    int     start[SFBMAX + 1];
    float   w[SFBMAX];
    float   xmin[SFBMAX], en[SFBMAX];
    float   dz[SFBMAX], pz[SFBMAX]; /* distortion and hole penalty of the band when it is all zero */
    int     szero[SFBMAX];   /* smallest step that quantizes the band to zero */
    int     kmax[SFBMAX];    /* table entries; entry k is step szero - k */
    unsigned char trunc[SFBMAX]; /* the table stops where finer steps were not worth it at the floor */
    float   mxp[SFBMAX];
    float   dist[FQ_NV][SFBMAX][FQ_NS];
    float   pen[FQ_NV][SFBMAX][FQ_NS]; /* hole penalty, in bits */
    unsigned short bits[FQ_NV][SFBMAX][FQ_NS]; /* FQ_NONE: variant not available */
    float   fb[FQ_NV][SFBMAX][FQ_NS]; /* bits as float; a variant that is not available has dist FQ_BIG */
    float   fbp[FQ_NV][SFBMAX][FQ_NS]; /* fb + pen */
    /* at the current lambda: */
    float   C[SFBMAX][FQ_NS];
    unsigned char var[SFBMAX][FQ_NS];
    float   ks;              /* scale of the hole penalty (1, or less if the frame can't afford it) */
    int     sbest;           /* largest unconstrained best step of a nonzero band */
} fq_unit;

typedef struct {
    int     g, scale, pre, comp;
    int     share;           /* scfsi classes that reuse the scalefactors of the first granule */
    int     sbg[3];
    int     sf[SFBMAX];
    int     k[SFBMAX];       /* table entry per band, 0 = zeroed */
    int     v[SFBMAX];       /* rounding variant per band */
    float   D;
    int     estbits;
} fq_choice;

typedef struct {
    gr_info tt[2][2];
    FLOAT   xrpow[2][2][SAMPLES_PER_GRANULE];
    fq_unit units[4];
    int     mode_ext, padding;
    int     share[2];        /* per channel: the scfsi classes shared by the last evaluation */
    int     mean_bits;       /* main data bits of the frame's own slot */
    double  l2_floor;        /* the tables hold what lambdas from here up can want */
    int     npts;
    int     unsampled;       /* no point of the curve is real */
    float   pt_l2[FQ_PTS];   /* ascending log2(lambda), so bits descend */
    int     pt_bits[FQ_PTS];
    float   pt_D[FQ_PTS];
    int     nsub;            /* the curve as the plan sees it: the points and steps between them */
    int     sub_bits[FQ_PTS * FQ_SUB];
    float   sub_D[FQ_PTS * FQ_SUB];
} fq_frame;

/* M[mult][c][band][k + FQ_MOFF]: the lowest cost of the band over the
   scalefactors 0 .. fq_cap1[c], when scalefactor 0 means table entry k */
typedef struct {
    float   M[2][5][SFBMAX][FQ_MW];
    double  est, real;       /* statistics: estimated and real bits of all evaluations */
    /* the choice that each unit of the frame under evaluation holds in its
       granule, and its size: the same choice again need not be written again */
    fq_choice last[4];
    int     last_bits[4], last_valid[4];
    int     same;            /* the last evaluation changed no unit */
} fq_scratch;

/* what the masking model needs to know of the bands of one block type */
typedef struct {
    int     ready, nb;
    float   wz[SFBMAX];      /* width in Bark */
    float   hf[SFBMAX];      /* factor on the threshold from the hf_offset option */
    float   S[SFBMAX][SFBMAX]; /* how much of the energy of band k masks in band b */
} fq_geom;

typedef struct {
    flame_params_t p;
    fq_geom geom[2];         /* long, short */
    float   side_mask;       /* the side_mask option as a factor */
    fq_scratch sc;
    fq_frame *q;
    int     cap, head, count;
    long    nout;            /* frames written */
    double  l2_center;       /* where the last analysed frame used about its own bits */
    double  l2_last;         /* lambda of the last frame written */
    float   V[2][512];
    const float *Vfut;       /* from the last plan: the value of the reservoir, in bytes, after the first frame */
    int     r0, rcap0;       /* the reservoir before that frame, and the most it may leave */
    float   Vp[3 * 512 + 16]; /* the values after a frame, padded below (cannot be afforded) and above (reservoir full) */
    double  sumD, sumBits, sumBudget, sumPart2, sumScfsi, sumShort, sumLR;
} fq_state;

void
flame_free(lame_internal_flags * gfc)
{
    fq_state *const st = (fq_state *) gfc->flame;
    if (st) {
        if (st->p.verbose)
            fprintf(stderr, "flame: frames=%ld D/frame=%.4f bits/budget=%.4f part2=%.4f scfsi=%.3f short=%.3f lr=%.3f\n", st->nout,
                    st->sumD / Max(1, st->nout), st->sumBits / Max(1.0, st->sumBudget),
                    st->sumPart2 / Max(1.0, st->sumBits), st->sumScfsi / Max(1, st->nout) / 8.0,
                    st->sumShort / Max(1, st->nout) / 4.0, st->sumLR / Max(1, st->nout));
        if (st->p.verbose)
            fprintf(stderr, "flame: real/estimated bits=%.4f\n", st->sc.real / Max(1.0, st->sc.est));
        free(st->q);
        free(st);
        gfc->flame = NULL;
    }
}

/* frames analysed but not written yet */
int
flame_pending(const lame_internal_flags * gfc)
{
    fq_state const *const st = (fq_state const *) gfc->flame;
    return st ? st->count : 0;
}

/* distortion of a band with the given noise and masking threshold:
   (noise / xmin) ^ p, weighted by xmin ^ alpha */
static inline float
fq_dist(const flame_params_t * fp, float noise, float xmin, float xmin_alpha)
{
    float const x = noise / xmin;
    float   d = (fp->p == 1.0f) ? x : powf(x, fp->p);
    if (fp->alpha != 0.0f)
        d *= xmin_alpha;
    return d;
}

/* penalty, in bits, for a band of n lines whose quantized energy is eq instead of en */
static inline float
fq_hole_pen(const flame_params_t * fp, float eq, float en, float xmin, int n)
{
    float   v;
    if (fp->kappa <= 0 || en <= xmin || eq >= en)
        return 0;
    if (eq <= en * 1e-3f)
        v = 1;
    else {
        v = 10.0f * log10f(en / eq) / fp->hole_db;
        if (v > 1)
            v = 1;
    }
    if (fp->hole_p != 1.0f)
        v = powf(v, fp->hole_p);
    return fp->kappa * n * v;
}

static inline float
fq_bark(float f)
{
    return 13.0f * atanf(0.00076f * f) + 3.5f * atanf((f / 7500.0f) * (f / 7500.0f));
}

/* quantizes one band at step s with the rounding offset scaled by rho;
   returns the largest value, or -1 on overflow */
static inline int
fq_quant_band(const FLOAT * xp, int n, int s, float rho, int *ix)
{
    float const istep = fq_istep[s + FQ_SOFF];
    int     i, mx = 0;
    for (i = 0; i < n; i++) {
        float const x = xp[i] * istep;
        int     q;
        if (x > 8190.0f)
            return -1;
        q = (int) x;
        q = (int) (x + rho * adj43[q]);
        ix[i] = q;
        if (q > mx)
            mx = q;
    }
    return mx;
}

/* the same for a band that is known not to overflow at this step */
static inline int
fq_quant_band_fits(const FLOAT * xp, int n, int s, int *ix)
{
    float const istep = fq_istep[s + FQ_SOFF];
    int     i, mx = 0;
    for (i = 0; i < n; i++) {
        float const x = xp[i] * istep;
        int     q = (int) x;
        q = (int) (x + 1.0f * adj43[q]);
        ix[i] = q;
        mx = q > mx ? q : mx;
    }
    return mx;
}

/*
 * Quantizes a band with both dead zones in one pass. ix0 is its normal
 * quantization. same[0], same[1]: ixa, ixb equal ix0; same[2]: ixb equals ixa.
 */
static inline void
fq_quant_band_two(const FLOAT * xp, int n, int s, float rhoa, float rhob, const int *ix0, int *ixa, int *ixb,
                  int *mxa, int *mxb, int *same)
{
    float const istep = fq_istep[s + FQ_SOFF];
    int     i, ma = 0, mb = 0, d0a = 0, d0b = 0, dab = 0;
    for (i = 0; i < n; i++) {
        float const x = xp[i] * istep;
        float const t = adj43[(int) x];
        int const a = (int) (x + rhoa * t);
        int const b = (int) (x + rhob * t);
        ixa[i] = a;
        ixb[i] = b;
        ma = a > ma ? a : ma;
        mb = b > mb ? b : mb;
        d0a |= a ^ ix0[i];
        d0b |= b ^ ix0[i];
        dab |= a ^ b;
    }
    *mxa = ma;
    *mxb = mb;
    same[0] = !d0a;
    same[1] = !d0b;
    same[2] = !dab;
}

/* noise of a quantized band; also returns the energy of the quantized band */
static inline float
fq_noise_band(const FLOAT * xr, const int *ix, int n, int s, float *eq)
{
    float const step = fq_step[s + FQ_SOFF];
    float   noise = 0, e = 0;
    int     i;
    for (i = 0; i < n; i++) {
        float const q = pow43[ix[i]] * step;
        float const t = fabsf(xr[i]) - q;
        noise += t * t;
        e += q * q;
    }
    *eq = e;
    return noise;
}

/*
 * Energy-preserving rounding: lines that round to zero but are at least tau
 * (in quantizer units) are raised to 1, largest first, until the quantized
 * band has the energy of the original. ix holds the normal quantization and
 * is changed in place. Returns the number of lines raised.
 */
static int
fq_preserve_energy(const flame_params_t * fp, const FLOAT * xp, int n, int s, float en, float eq, int *ix)
{
    float const istep = fq_istep[s + FQ_SOFF];
    float const step = fq_step[s + FQ_SOFF];
    int     need = (int) ((en - eq) / (step * step) + 0.5f), raised = 0;
    if (need <= 0 || fp->tau <= 0)
        return 0;
    while (need > 0) {
        float   best = fp->tau;
        int     i, bi = -1;
        for (i = 0; i < n; i++) {
            if (ix[i] == 0) {
                float const x = xp[i] * istep;
                if (x >= best) {
                    best = x;
                    bi = i;
                }
            }
        }
        if (bi < 0)
            break;
        ix[bi] = 1;
        raised++;
        need--;
    }
    return raised;
}

/* quantizes a band the way variant v does */
static int
fq_quant_variant(const flame_params_t * fp, const fq_unit * u, const gr_info * gi, const FLOAT * xrpow,
                 int b, int s, int v, int *ix)
{
    const FLOAT *const xp = xrpow + u->start[b];
    int const n = gi->granule.width[b];
    int     mx;
    if (v >= 2)
        return fq_quant_band(xp, n, s, v == 2 ? fp->rho1 : fp->rho2, ix);
    mx = fq_quant_band(xp, n, s, 1.0f, ix);
    if (v == 1 && mx >= 0) {
        float   eq;
        (void) fq_noise_band(gi->granule.xr + u->start[b], ix, n, s, &eq);
        if (fq_preserve_energy(fp, xp, n, s, u->en[b], eq, ix) > 0 && mx < 1)
            mx = 1;
    }
    return mx;
}

/* bits of a band by itself, in the table that suits it best */
static int
fq_band_bits(const lame_internal_flags * gfc, const int *ix, int n, int mx)
{
    int     bits = 0;
    if (mx == 0)
        return 0;
    if (mx > 15)
        (void) gfc->choose_table(ix, ix + n, &bits);
    else {
        const uint64_t *const pack = fq_hpack[fq_hclass[mx]];
        uint64_t acc = 0;
        int     i, b1, b2;
        for (i = 0; i < n; i += 2)
            acc += pack[ix[i] * 16 + ix[i + 1]];
        bits = (int) (acc & 0x1fffff);
        b1 = (int) ((acc >> 21) & 0x1fffff);
        b2 = (int) (acc >> 42);
        bits = b1 < bits ? b1 : bits;
        bits = b2 < bits ? b2 : bits;
    }
    if (mx == 1) {
        int     i, a1 = 0, a2 = 0;
        for (i = 0; i + 3 < n; i += 4) {
            int const p = ((ix[i] * 2 + ix[i + 1]) * 2 + ix[i + 2]) * 2 + ix[i + 3];
            a1 += t32l[p];
            a2 += t33l[p];
        }
        if (i < n) {
            int const p = (ix[i] * 2 + ix[i + 1]) * 4;
            a1 += (t32l[p] + 1) / 2;
            a2 += (t33l[p] + 1) / 2;
        }
        if (a2 < a1)
            a1 = a2;
        if (a1 < bits)
            bits = a1;
    }
    return bits;
}

static void
fq_build(const lame_internal_flags * gfc, const flame_params_t * fp, const gr_info * gi,
         const FLOAT * l3_xmin, const FLOAT * xrpow, fq_unit * u, float dstop, int extend)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    int     b, j = 0, ix[SAMPLES_PER_GRANULE];
    float const hz_l = cfg->samplerate_out / 1152.0f, hz_s = cfg->samplerate_out / 384.0f;

    if (!extend) {
    u->nb = gi->granule.psymax;
    u->nsf = gi->granule.sfbmax;
    u->is_short = (gi->granule.block_type == SHORT_TYPE);
    for (b = 0; b < u->nb; b++) {
        u->start[b] = j;
        j += gi->granule.width[b];
    }
    u->start[u->nb] = j;
    }

    for (b = 0; b < u->nb; b++) {
        const FLOAT *const xr = gi->granule.xr + u->start[b];
        const FLOAT *const xp = xrpow + u->start[b];
        int const n = gi->granule.width[b];
        float   en = 0, mxp = 0, fc;
        float const xmin = extend ? u->xmin[b] : l3_xmin[b];
        float const xa = (fp->alpha != 0.0f) ? powf(xmin, fp->alpha) : 1.0f;
        int     i, k, s0, v, ix0[SAMPLES_PER_GRANULE], ix2[SAMPLES_PER_GRANULE], extra = 0;

        if (extend) {
            if (!u->trunc[b])
                continue;
            en = u->en[b];
            mxp = u->mxp[b];
            s0 = u->szero[b];
            u->trunc[b] = 0;
            goto entries;
        }

        /* weight: the width of the band in Bark, and a third of it for each
           window of a short block */
        if (u->is_short) {
            int const sfb = b / 3;
            float const lo = gfc->scalefac_band.s[sfb] * hz_s, hi = gfc->scalefac_band.s[sfb + 1] * hz_s;
            u->w[b] = (fq_bark(hi) - fq_bark(lo)) * (1.0f / 3.0f);
            fc = 0.5f * (lo + hi);
        }
        else {
            float const lo = u->start[b] * hz_l, hi = (u->start[b] + n) * hz_l;
            u->w[b] = fq_bark(hi) - fq_bark(lo);
            fc = 0.5f * (lo + hi);
        }
        if (fp->tilt != 0.0f)
            u->w[b] *= powf(Max(fq_bark(fc), 0.5f) * 0.1f, fp->tilt);

        for (i = 0; i < n; i++) {
            en += xr[i] * xr[i];
            if (xp[i] > mxp)
                mxp = xp[i];
        }
        u->xmin[b] = xmin;
        u->en[b] = en;
        u->dz[b] = u->w[b] * fq_dist(fp, en, xmin, xa);
        u->pz[b] = fq_hole_pen(fp, 0, en, xmin, n);
        u->kmax[b] = 1;
        u->szero[b] = 0;
        u->trunc[b] = 0;
        u->mxp[b] = mxp;
        if (mxp < 1e-12f)
            continue;
        s0 = (int) ceil(210.0 + (16.0 / 3.0) * log2(mxp / 0.5946));
        if (s0 > 298)
            s0 = 298;
        if (s0 < -FQ_SOFF + 1)
            s0 = -FQ_SOFF + 1;
        while (s0 > -FQ_SOFF + 1 && mxp * fq_istep[s0 - 1 + FQ_SOFF] < 0.5945f)
            s0--;
        while (s0 < 298 && mxp * fq_istep[s0 + FQ_SOFF] >= 0.5945f)
            s0++;
        u->szero[b] = s0;
      entries:
        for (k = extend ? u->kmax[b] : 1; k < FQ_NS; k++) {
            int const s = s0 - k;
            int     mx0, mxv[2], same[3];
            float   noise0, eq0;
            if (s < -FQ_SOFF)
                break;
            for (v = 0; v < FQ_NV; v++) {
                u->bits[v][b][k] = FQ_NONE;
                u->dist[v][b][k] = FQ_BIG;
                u->fb[v][b][k] = 0;
                u->pen[v][b][k] = 0;
                u->fbp[v][b][k] = 0;
            }
#define FQ_ENTRY(v_, ix_, mx_, noise_, eq_) do { \
                noise_ = fq_noise_band(xr, ix_, n, s, &eq_); \
                u->dist[v_][b][k] = u->w[b] * fq_dist(fp, noise_, xmin, xa); \
                u->pen[v_][b][k] = fq_hole_pen(fp, eq_, en, xmin, n); \
                u->bits[v_][b][k] = (unsigned short) fq_band_bits(gfc, ix_, n, mx_); \
                u->fb[v_][b][k] = (float) u->bits[v_][b][k]; \
                u->fbp[v_][b][k] = u->fb[v_][b][k] + u->pen[v_][b][k]; \
            } while (0)
            if (mxp * fq_istep[s + FQ_SOFF] > 8190.0f)
                break;
            mx0 = fq_quant_band_fits(xp, n, s, ix0);
            FQ_ENTRY(0, ix0, mx0, noise0, eq0);
            /* a variant that quantizes like an earlier one is left out: it
               would cost the same and the earlier one wins ties */
            /* energy-preserving rounding only where the band loses more than 10% */
            if (fp->tau > 0 && en > xmin && eq0 < en * 0.9f) {
                memcpy(ix, ix0, n * sizeof(int));
                if (fq_preserve_energy(fp, xp, n, s, en, eq0, ix) > 0) {
                    float   noise, eq;
                    FQ_ENTRY(1, ix, (mx0 < 1 ? 1 : mx0), noise, eq);
                }
            }
            /* wider dead zones only pay where the values are small */
            if (mx0 <= FQ_DZMAX && (fp->rho1 > 0 || fp->rho2 > 0)) {
                float   noise, eq;
                fq_quant_band_two(xp, n, s, fp->rho1, fp->rho2, ix0, ix2, ix, &mxv[0], &mxv[1], same);
                if (fp->rho1 > 0 && mxv[0] > 0 && !same[0])
                    FQ_ENTRY(2, ix2, mxv[0], noise, eq);
                if (fp->rho2 > 0 && mxv[1] > 0 && !same[1] && !(u->bits[2][b][k] != FQ_NONE && same[2]))
                    FQ_ENTRY(3, ix, mxv[1], noise, eq);
            }
#undef FQ_ENTRY
            if (u->bits[0][b][k] == FQ_NONE)
                break;
            u->kmax[b] = k + 1;
            if (noise0 < xmin * fp->fine)
                break;
            if (u->dist[0][b][k] < dstop && ++extra > FQ_TAIL) {
                u->trunc[b] = 1;
                break;
            }
        }
    }
}

static void
fq_set_lambda(fq_unit * u, float lambda)
{
    int     b, k, sbest = -1000;
    float const ks = u->ks;
    for (b = 0; b < u->nb; b++) {
        float const cz = u->dz[b] + lambda * u->ks * u->pz[b];
        float   best = cz, raw[FQ_NS];
        int     kb = 0;
        int const km = u->kmax[b];
        float  *restrict C = u->C[b];
        unsigned char *restrict var = u->var[b];
        const float *restrict d0 = u->dist[0][b], *restrict d1 = u->dist[1][b];
        const float *restrict d2 = u->dist[2][b], *restrict d3 = u->dist[3][b];
        const float *restrict f0 = u->fb[0][b], *restrict f1 = u->fb[1][b];
        const float *restrict f2 = u->fb[2][b], *restrict f3 = u->fb[3][b];
        const float *restrict p0 = u->pen[0][b], *restrict p1 = u->pen[1][b];
        const float *restrict p2 = u->pen[2][b], *restrict p3 = u->pen[3][b];
        C[0] = cz;
        var[0] = 0;
        /* the best variant of every step; a variant that is not there costs FQ_BIG */
        if (ks == 1.0f) {
            const float *restrict q0 = u->fbp[0][b], *restrict q1 = u->fbp[1][b];
            const float *restrict q2 = u->fbp[2][b], *restrict q3 = u->fbp[3][b];
            for (k = 1; k < km; k++) {
                float   c = d0[k] + lambda * q0[k];
                float const c1 = d1[k] + lambda * q1[k];
                float const c2 = d2[k] + lambda * q2[k];
                float const c3 = d3[k] + lambda * q3[k];
                int     bv = 0;
                bv = c1 < c ? 1 : bv;
                c = c1 < c ? c1 : c;
                bv = c2 < c ? 2 : bv;
                c = c2 < c ? c2 : c;
                bv = c3 < c ? 3 : bv;
                c = c3 < c ? c3 : c;
                var[k] = (unsigned char) bv;
                raw[k] = c;
                C[k] = c < cz ? c : cz;
            }
        }
        else
        for (k = 1; k < km; k++) {
            float   c = d0[k] + lambda * (f0[k] + ks * p0[k]);
            float const c1 = d1[k] + lambda * (f1[k] + ks * p1[k]);
            float const c2 = d2[k] + lambda * (f2[k] + ks * p2[k]);
            float const c3 = d3[k] + lambda * (f3[k] + ks * p3[k]);
            int     bv = 0;
            bv = c1 < c ? 1 : bv;
            c = c1 < c ? c1 : c;
            bv = c2 < c ? 2 : bv;
            c = c2 < c ? c2 : c;
            bv = c3 < c ? 3 : bv;
            c = c3 < c ? c3 : c;
            var[k] = (unsigned char) bv;
            raw[k] = c;
            C[k] = c < cz ? c : cz;
        }
        for (k = 1; k < km; k++)
            if (raw[k] < best) {
                best = raw[k];
                kb = k;
            }
        if (kb > 0 && u->szero[b] - kb > sbest)
            sbest = u->szero[b] - kb;
    }
    u->sbest = sbest;
}

static inline float
fq_cost(const fq_unit * u, int b, int s)
{
    int const k = u->szero[b] - s;
    if (k <= 0 || k >= u->kmax[b])
        return u->C[b][0];
    return u->C[b][k];
}

static const int fq_cap1[5] = { 0, 1, 3, 7, 15 }; /* slen1 0..4 bits */
static const int fq_cap2[4] = { 0, 1, 3, 7 }; /* slen2 0..3 bits */
static const int fq_scale_long[16] = { 0, 10, 20, 30, 33, 21, 31, 41, 32, 42, 52, 43, 53, 63, 64, 74 };
static const int fq_scale_short[16] = { 0, 18, 36, 54, 54, 36, 54, 72, 54, 72, 90, 72, 90, 108, 108, 126 };
static const int fq_slen1[16] = { 0, 0, 0, 0, 3, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4 };
static const int fq_slen2[16] = { 0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 2, 3 };

/* best scalefactor <= cap for one band; base = step at scalefactor 0 */
static inline float
fq_best_sf(const fq_unit * u, int b, int base, int mult, int cap, int *sf_out)
{
    float   best = FQ_BIG;
    int     sf, bsf = 0;
    for (sf = 0; sf <= cap; sf++) {
        float const c = fq_cost(u, b, base - mult * sf);
        if (c < best) {
            best = c;
            bsf = sf;
        }
    }
    if (sf_out)
        *sf_out = bsf;
    return best;
}

/*
 * Fills the tables of the scratch. They are indexed by j = ghi - step, so a
 * lower step (a higher scalefactor) is a higher index. Level 0 is the cost of
 * the band at the step; level c is the lowest cost over the scalefactors
 * 0 .. fq_cap1[c] when scalefactor 0 gives the step. nj entries of level 0
 * are filled. The search reads ng entries of the other levels, from an offset
 * that is at most the preemphasis (long blocks) or the largest subblock gain
 * (short blocks); each level is as long as that and the levels above it need.
 */
static void
fq_min_tables(const fq_unit * u, fq_scratch * sc, int ghi, int nj, int ng)
{
    int     b, mi, c, j;
    for (b = 0; b < u->nb; b++) {
        float  *restrict e = sc->M[0][0][b];
        const float *const C = u->C[b];
        float const c0 = C[0];
        int const k0 = u->szero[b] - ghi; /* table entry at j = 0 */
        int     j1 = 1 - k0, j2 = u->kmax[b] - k0; /* j1 <= j < j2 is inside the table */
        if (j1 < 0)
            j1 = 0;
        if (j1 > nj)
            j1 = nj;
        if (j2 > nj)
            j2 = nj;
        if (j2 < j1)
            j2 = j1;
        for (j = 0; j < j1; j++)
            e[j] = c0;
        for (; j < j2; j++)
            e[j] = C[k0 + j];
        for (; j < nj; j++)
            e[j] = c0;
        if (b < u->nsf) {
            int const ncap = u->is_short ? (b < 18 ? 4 : 3) : (b < 11 ? 4 : 3);
            for (mi = 0; mi < 2; mi++) {
                int     n[5];
                n[ncap] = ng + (u->is_short ? 56 : (2 << mi) * pretab[b]);
                for (c = ncap; c > 1; c--)
                    n[c - 1] = n[c] + ((2 << mi) << (c - 1));
                for (c = 1; c <= ncap; c++) {
                    int const off = (2 << mi) << (c - 1);
                    const float *restrict src = sc->M[c == 1 ? 0 : mi][c - 1][b];
                    float  *restrict m = sc->M[mi][c][b];
                    int const nc = n[c];
#ifdef FQ_NEON
                    /* whole vectors; up to three entries past the end are
                       computed from what lies there and not used */
                    for (j = 0; j + 16 <= nc; j += 16) {
                        float32x4_t const a0 = vminq_f32(vld1q_f32(src + j), vld1q_f32(src + j + off));
                        float32x4_t const a1 = vminq_f32(vld1q_f32(src + j + 4), vld1q_f32(src + j + 4 + off));
                        float32x4_t const a2 = vminq_f32(vld1q_f32(src + j + 8), vld1q_f32(src + j + 8 + off));
                        float32x4_t const a3 = vminq_f32(vld1q_f32(src + j + 12), vld1q_f32(src + j + 12 + off));
                        vst1q_f32(m + j, a0);
                        vst1q_f32(m + j + 4, a1);
                        vst1q_f32(m + j + 8, a2);
                        vst1q_f32(m + j + 12, a3);
                    }
                    for (; j < nc; j += 4)
                        vst1q_f32(m + j, vminq_f32(vld1q_f32(src + j), vld1q_f32(src + j + off)));
#else
                    for (j = 0; j < nc; j++)
                        m[j] = src[j] < src[j + off] ? src[j] : src[j + off];
#endif
                }
            }
        }
    }
}

/* the row of level c of band b for the multiplier index mi */
static inline const float *
fq_row(const fq_scratch * sc, int mi, int c, int b)
{
    return sc->M[c == 0 ? 0 : mi][c][b];
}

/*
 * The search proper. gfix is the number of global gains the vector loops run
 * over if it is known when compiling (the loops then need no counters), or 0;
 * returns 0 if the unit has more gains than that.
 */
static inline __attribute__((always_inline)) int
fqi_search(const flame_params_t * fp, const fq_unit * u, fq_scratch * sc, float lambda, const int *sf0,
           fq_choice * out, int const gfix)
{
    int     scale, pre, g, k, b, w, jg;
    float   bestJ = FQ_BIG;
    int     glo, ghi, G, GP;

    memset(out, 0, sizeof(*out));
    out->g = 210;
    if (u->sbest <= -1000) {
        /* everything is zero */
        for (b = 0; b < u->nb; b++)
            out->D += u->dz[b];
        return 1;
    }
    glo = u->sbest - fp->gdown;
    ghi = u->sbest + fp->gup;
    if (glo < 0)
        glo = 0;
    if (ghi > 255)
        ghi = 255;
    if (ghi - glo + 1 > FQ_GMAX)
        glo = ghi - FQ_GMAX + 1;
    G = ghi - glo + 1;
    if (gfix && G > gfix)
        return 0;
    GP = gfix ? gfix : ((G + 7) & ~7); /* the loops over the gains run in whole vectors */
    fq_min_tables(u, sc, ghi, GP + (u->is_short ? 56 : 12) + FQ_MOFF, GP);

    if (!u->is_short) {
        /* sf0: the scalefactors of the first granule, which each of the four
           scfsi classes of bands may reuse at no cost in bits */
        int const nshare = sf0 ? 16 : 1;
        float   c3[FQ_GMAX];
        for (jg = 0; jg < GP; jg++)
            c3[jg] = 0;
        for (b = u->nsf; b < u->nb; b++) {
            const float *restrict row = fq_row(sc, 0, 0, b);
            for (jg = 0; jg < GP; jg++)
                c3[jg] += row[jg];
        }
        for (scale = 0; scale < 2; scale++) {
            int const mult = 2 << scale;
            /* the sums over the bands for all global gains at once: jg = ghi - g */
            float   T[4][5][FQ_GMAX], sh[4][FQ_GMAX];
            float   h1[5][FQ_GMAX];
            int     s1[5][FQ_GMAX];
            for (pre = 0; pre < 2; pre++) {
                int     cl, c;
                /* the first two classes of bands have no preemphasis: what
                   was summed for them without it serves again */
                for (cl = pre ? 2 : 0; cl < 4; cl++) {
                    int const nc = cl < 2 ? 5 : 4;
                    for (c = 0; c < nc; c++)
                        for (jg = 0; jg < GP; jg++)
                            T[cl][c][jg] = 0;
                    for (jg = 0; jg < GP; jg++)
                        sh[cl][jg] = 0;
                    for (b = scfsi_band[cl]; b < scfsi_band[cl + 1] && b < u->nsf; b++) {
                        int const off = mult * pre * pretab[b];
                        for (c = 0; c < nc; c++) {
                            const float *restrict row = fq_row(sc, scale, c, b) + off;
                            float  *restrict t = T[cl][c];
                            for (jg = 0; jg < GP; jg++)
                                t[jg] += row[jg];
                        }
                        if (sf0) {
                            const float *restrict row = fq_row(sc, 0, 0, b) + off + mult * sf0[b];
                            float  *restrict t = sh[cl];
                            for (jg = 0; jg < GP; jg++)
                                t[jg] += row[jg];
                        }
                    }
                }
                /* the two halves of the bands (slen1 and slen2) share
                   independently: the best of each for every length */
                {
                    float   h2[4][FQ_GMAX], Jg[FQ_GMAX];
                    int     s2[4][FQ_GMAX], kg[FQ_GMAX], i;
                    for (i = 0; i < 5 && pre == 0; i++) {
                        const float *restrict t0 = T[0][i], *restrict t1 = T[1][i];
                        const float *restrict a0 = sh[0], *restrict a1 = sh[1];
                        float  *restrict h = h1[i];
                        int    *restrict sx = s1[i];
                        if (nshare > 1)
                            for (jg = 0; jg < GP; jg++) {
                                float   hh = t0[jg] + t1[jg] + lambda * (i * 11);
                                float const v1 = a0[jg] + t1[jg] + lambda * (i * 5);
                                float const v2 = t0[jg] + a1[jg] + lambda * (i * 6);
                                float const v3 = a0[jg] + a1[jg] + lambda * (i * 0);
                                int     ss = 0;
                                ss = v1 < hh ? 1 : ss;
                                hh = v1 < hh ? v1 : hh;
                                ss = v2 < hh ? 2 : ss;
                                hh = v2 < hh ? v2 : hh;
                                ss = v3 < hh ? 3 : ss;
                                hh = v3 < hh ? v3 : hh;
                                h[jg] = hh;
                                sx[jg] = ss;
                            }
                        else
                            for (jg = 0; jg < GP; jg++) {
                                h[jg] = t0[jg] + t1[jg] + lambda * (i * 11);
                                sx[jg] = 0;
                            }
                    }
                    for (i = 0; i < 4; i++) {
                        const float *restrict t0 = T[2][i], *restrict t1 = T[3][i];
                        const float *restrict a0 = sh[2], *restrict a1 = sh[3];
                        float  *restrict h = h2[i];
                        int    *restrict sx = s2[i];
                        if (nshare > 1)
                            for (jg = 0; jg < GP; jg++) {
                                float   hh = t0[jg] + t1[jg] + lambda * (i * 10);
                                float const v1 = a0[jg] + t1[jg] + lambda * (i * 5);
                                float const v2 = t0[jg] + a1[jg] + lambda * (i * 5);
                                float const v3 = a0[jg] + a1[jg] + lambda * (i * 0);
                                int     ss = 0;
                                ss = v1 < hh ? 1 : ss;
                                hh = v1 < hh ? v1 : hh;
                                ss = v2 < hh ? 2 : ss;
                                hh = v2 < hh ? v2 : hh;
                                ss = v3 < hh ? 3 : ss;
                                hh = v3 < hh ? v3 : hh;
                                h[jg] = hh;
                                sx[jg] = ss;
                            }
                        else
                            for (jg = 0; jg < GP; jg++) {
                                h[jg] = t0[jg] + t1[jg] + lambda * (i * 10);
                                sx[jg] = 0;
                            }
                    }
                    /* the best pair of lengths for every global gain; the first wins ties */
                    for (jg = 0; jg < GP; jg++) {
                        Jg[jg] = FQ_BIG;
                        kg[jg] = 0;
                    }
                    for (k = 0; k < 16; k++) {
                        const float *restrict a = h1[fq_slen1[k]], *restrict bb = h2[fq_slen2[k]];
                        for (jg = 0; jg < GP; jg++) {
                            float const J = a[jg] + bb[jg] + c3[jg];
                            kg[jg] = J < Jg[jg] ? k : kg[jg];
                            Jg[jg] = J < Jg[jg] ? J : Jg[jg];
                        }
                    }
                    for (g = glo; g <= ghi; g++) {
                        if (g + scale > 255)
                            continue;
                        jg = ghi - g;
                        if (Jg[jg] < bestJ) {
                            bestJ = Jg[jg];
                            out->g = g;
                            out->scale = scale;
                            out->pre = pre;
                            out->comp = kg[jg];
                            out->share = s1[fq_slen1[kg[jg]]][jg] | (s2[fq_slen2[kg[jg]]][jg] << 2);
                        }
                    }
                }
            }
        }
        {
            int const mult = 2 << out->scale;
            for (b = 0; b < u->nb; b++) {
                int     sf = 0;
                if (b < u->nsf) {
                    int const cl = b < 6 ? 0 : b < 11 ? 1 : b < 16 ? 2 : 3;
                    if ((out->share >> cl) & 1)
                        sf = sf0[b];
                    else if (b < 11)
                        (void) fq_best_sf(u, b, out->g, mult, fq_cap1[fq_slen1[out->comp]], &sf);
                    else
                        (void) fq_best_sf(u, b, out->g - mult * out->pre * pretab[b], mult,
                                          fq_cap2[fq_slen2[out->comp]], &sf);
                }
                out->sf[b] = sf;
            }
        }
    }
    else {
        for (scale = 0; scale < 2; scale++) {
            /* for all global gains at once (jg = ghi - g): the best over the
               subblock gains of each window, for every pair of lengths */
            float   wc[3][5][4][FQ_GMAX];
            for (w = 0; w < 3; w++) {
                int     sbg, i1, i2, c;
                for (i1 = 0; i1 < 5; i1++)
                    for (i2 = 0; i2 < 4; i2++)
                        for (jg = 0; jg < GP; jg++)
                            wc[w][i1][i2][jg] = FQ_BIG;
                for (sbg = 0; sbg < 8; sbg++) {
                    float   c1[5][FQ_GMAX], c2[4][FQ_GMAX], c3[FQ_GMAX];
                    int const off = 8 * sbg;
                    for (jg = 0; jg < GP; jg++) {
                        c1[0][jg] = c1[1][jg] = c1[2][jg] = c1[3][jg] = c1[4][jg] = 0;
                        c2[0][jg] = c2[1][jg] = c2[2][jg] = c2[3][jg] = 0;
                        c3[jg] = 0;
                    }
                    for (b = w; b < 18 && b < u->nsf; b += 3)
                        for (c = 0; c < 5; c++) {
                            const float *restrict row = fq_row(sc, scale, c, b) + off;
                            float  *restrict t = c1[c];
                            for (jg = 0; jg < GP; jg++)
                                t[jg] += row[jg];
                        }
                    for (; b < u->nsf; b += 3)
                        for (c = 0; c < 4; c++) {
                            const float *restrict row = fq_row(sc, scale, c, b) + off;
                            float  *restrict t = c2[c];
                            for (jg = 0; jg < GP; jg++)
                                t[jg] += row[jg];
                        }
                    for (; b < u->nb; b += 3) {
                        const float *restrict row = fq_row(sc, 0, 0, b) + off;
                        for (jg = 0; jg < GP; jg++)
                            c3[jg] += row[jg];
                    }
                    for (i1 = 0; i1 < 5; i1++)
                        for (i2 = 0; i2 < 4; i2++) {
                            float  *restrict t = wc[w][i1][i2];
                            for (jg = 0; jg < GP; jg++) {
                                float const cc = c1[i1][jg] + c2[i2][jg] + c3[jg];
                                t[jg] = cc < t[jg] ? cc : t[jg];
                            }
                        }
                }
            }
            {
                float   Jg[FQ_GMAX];
                int     kg[FQ_GMAX];
                for (jg = 0; jg < GP; jg++) {
                    Jg[jg] = FQ_BIG;
                    kg[jg] = 0;
                }
                for (k = 0; k < 16; k++) {
                    int const i1 = fq_slen1[k], i2 = fq_slen2[k];
                    const float *restrict a0 = wc[0][i1][i2], *restrict a1 = wc[1][i1][i2], *restrict a2 = wc[2][i1][i2];
                    for (jg = 0; jg < GP; jg++) {
                        float const J = a0[jg] + a1[jg] + a2[jg] + lambda * fq_scale_short[k];
                        kg[jg] = J < Jg[jg] ? k : kg[jg];
                        Jg[jg] = J < Jg[jg] ? J : Jg[jg];
                    }
                }
                for (g = glo; g <= ghi; g++) {
                    if (g + scale > 255)
                        continue;
                    jg = ghi - g;
                    if (Jg[jg] < bestJ) {
                        bestJ = Jg[jg];
                        out->g = g;
                        out->scale = scale;
                        out->comp = kg[jg];
                    }
                }
            }
        }
        {
            int const mult = 2 << out->scale;
            int const cap1 = fq_cap1[fq_slen1[out->comp]], cap2 = fq_cap2[fq_slen2[out->comp]];
            for (w = 0; w < 3; w++) {
                int     sbg, bsbg = 0;
                float   bc = FQ_BIG;
                for (sbg = 0; sbg < 8; sbg++) {
                    float   c = 0;
                    int const base = out->g - 8 * sbg;
                    for (b = w; b < 18 && b < u->nsf; b += 3)
                        c += fq_best_sf(u, b, base, mult, cap1, NULL);
                    for (; b < u->nsf; b += 3)
                        c += fq_best_sf(u, b, base, mult, cap2, NULL);
                    for (; b < u->nb; b += 3)
                        c += fq_cost(u, b, base);
                    if (c < bc) {
                        bc = c;
                        bsbg = sbg;
                    }
                }
                out->sbg[w] = bsbg;
                for (b = w; b < u->nb; b += 3) {
                    int     sf = 0;
                    if (b < 18 && b < u->nsf)
                        (void) fq_best_sf(u, b, out->g - 8 * bsbg, mult, cap1, &sf);
                    else if (b < u->nsf)
                        (void) fq_best_sf(u, b, out->g - 8 * bsbg, mult, cap2, &sf);
                    out->sf[b] = sf;
                }
            }
        }
    }

    /* the table entry of every band, estimated bits and distortion */
    {
        int const mult = 2 << out->scale;
        int     bits = u->is_short ? fq_scale_short[out->comp] : fq_scale_long[out->comp];
        float   D = 0;
        for (b = 0; b < u->nb; b++) {
            int     s = out->g, kk;
            if (u->is_short)
                s -= 8 * out->sbg[b % 3];
            if (b < u->nsf)
                s -= mult * (out->sf[b] + ((!u->is_short && out->pre) ? pretab[b] : 0));
            kk = u->szero[b] - s;
            if (kk <= 0 || kk >= u->kmax[b] || u->C[b][kk] >= u->C[b][0])
                kk = 0;
            out->k[b] = kk;
            if (kk == 0) {
                if (b < u->nsf && !((out->share >> (b < 6 ? 0 : b < 11 ? 1 : b < 16 ? 2 : 3)) & 1))
                    out->sf[b] = 0;
                D += u->dz[b];
            }
            else {
                out->v[b] = u->var[b][kk];
                bits += u->bits[out->v[b]][b][kk];
                D += u->dist[out->v[b]][b][kk];
            }
        }
        out->estbits = bits;
        out->D = D;
    }
    return 1;
}

static void
fq_search(const flame_params_t * fp, const fq_unit * u, fq_scratch * sc, float lambda, const int *sf0,
          fq_choice * out)
{
    if (!fqi_search(fp, u, sc, lambda, sf0, out, 16))
        (void) fqi_search(fp, u, sc, lambda, sf0, out, 0);
}

/*
 * The size of the Huffman-coded part of a long-block granule, as
 * noquant_count_bits() followed by best_huffman_divide() find it, without
 * their result (which tables, which regions). Those look at some 150 ranges
 * of whole scalefactor bands; here the code lengths of every band are summed
 * once per class of tables, and a range is a difference of prefix sums.
 */
typedef struct {
    const int *ix;
    const int *sfb;
    int     nfull;           /* bands that lie wholly inside the big values */
    int     have;            /* classes whose sums are there */
    int     m[SBMAX_l];      /* largest value of each band */
    uint64_t ps[7][SBMAX_l + 1];
} fq_hctx;

static inline uint64_t
fq_hpairs(const int *ix, int a, int b, int c)
{
    uint64_t acc = 0;
    int     i;
    if (c < 6) {
        const uint64_t *const pack = fq_hpack[c];
        for (i = a; i < b; i += 2)
            acc += pack[ix[i] * 16 + ix[i + 1]];
    }
    else
        for (i = a; i < b; i += 2) {
            int     x = ix[i], y = ix[i + 1];
            uint64_t n = 0;
            if (x >= 15) {
                x = 15;
                n++;
            }
            if (y >= 15) {
                y = 15;
                n++;
            }
            acc += fq_hesc[x * 16 + y] + (n << 42);
        }
    return acc;
}

static void
fq_hfill(fq_hctx * h, int c)
{
    int     s;
    h->ps[c][0] = 0;
    for (s = 0; s < h->nfull; s++)
        h->ps[c][s + 1] = h->ps[c][s]
            + ((c == 6 || h->m[s] <= fq_hcmax[c]) ? fq_hpairs(h->ix, h->sfb[s], h->sfb[s + 1], c) : 0);
    h->have |= 1 << c;
}

/* bits of the bands s0 .. s1-1 and the lines from the end of those up to end;
   mx is the largest value in all of that */
static inline int
fq_hrange(fq_hctx * h, int s0, int s1, int end, int mx)
{
    int     c;
    uint64_t acc;
    if (mx == 0)
        return 0;
    c = mx > 15 ? 6 : fq_hclass[mx];
    if (!((h->have >> c) & 1))
        fq_hfill(h, c);
    acc = h->ps[c][s1] - h->ps[c][s0];
    if (end > h->sfb[s1])
        acc += fq_hpairs(h->ix, h->sfb[s1], end, c);
    if (c < 6) {
        int     bits = (int) (acc & FQ_HMASK);
        int const b1 = (int) ((acc >> 21) & FQ_HMASK), b2 = (int) (acc >> 42);
        bits = b1 < bits ? b1 : bits;
        bits = b2 < bits ? b2 : bits;
        return bits;
    }
    else {
        /* the tables whose escapes are long enough, as choose_table() picks them */
        int const lin = mx - 15, n = (int) (acc >> 42);
        int     t1, t2, b1, b2;
        for (t2 = 24; t2 < 32; t2++)
            if ((int) ht[t2].linmax >= lin)
                break;
        for (t1 = t2 - 8; t1 < 24; t1++)
            if ((int) ht[t1].linmax >= lin)
                break;
        b1 = (int) (acc & FQ_HMASK) + n * (int) ht[t1].xlen;
        b2 = (int) ((acc >> 21) & FQ_HMASK) + n * (int) ht[t2].xlen;
        return b1 > b2 ? b2 : b1;
    }
}

/* recalc_divide_sub(): the best split with the last region ending at bigv */
static int
fq_hdivide(fq_hctx * h, const int *r01, int bigv, int count1bits, int best)
{
    int     r2, nfull = 0, i, mx = 0;
    int     tmax[SBMAX_l + 1]; /* largest value from each band up to bigv */
    while (nfull < h->nfull && h->sfb[nfull + 1] <= bigv)
        nfull++;
    for (i = h->sfb[nfull]; i < bigv; i++)
        mx = h->ix[i] > mx ? h->ix[i] : mx;
    tmax[nfull] = mx;
    for (r2 = nfull - 1; r2 >= 0; r2--)
        tmax[r2] = mx = h->m[r2] > mx ? h->m[r2] : mx;
    for (r2 = 2; r2 < SBMAX_l + 1; r2++) {
        int     bits;
        if (h->sfb[r2] >= bigv)
            break;
        bits = r01[r2 - 2] + count1bits;
        if (best <= bits)
            break;
        bits += fq_hrange(h, r2, nfull, bigv, tmax[r2]);
        if (best <= bits)
            continue;
        best = bits;
    }
    return best;
}

static int
fq_huff_bits(const lame_internal_flags * gfc, const gr_info * gi)
{
    const int *const ix = gi->quant.l3_enc;
    const int *const sfb = gfc->scalefac_band.l;
    fq_hctx h;
    int     r01[(REGION0_COUNT_LIMIT + REGION1_COUNT_LIMIT - 1)];
    int     i, a1, a2, count1, bigv, c1bits, bits, best, s, r0, r1, r0c, r1c, mx;
    int     tmax[SBMAX_l + 1]; /* largest value from each band up to bigv */

    i = Min(SAMPLES_PER_GRANULE, ((gi->granule.max_nonzero_coeff + 2) >> 1) << 1);
    for (; i > 1; i -= 2)
        if (ix[i - 1] | ix[i - 2])
            break;
    count1 = i;
    a1 = a2 = 0;
    for (; i > 3; i -= 4) {
        int const x4 = ix[i - 4], x3 = ix[i - 3], x2 = ix[i - 2], x1 = ix[i - 1];
        int     p;
        if ((unsigned int) (x4 | x3 | x2 | x1) > 1)
            break;
        p = ((x4 * 2 + x3) * 2 + x2) * 2 + x1;
        a1 += t32l[p];
        a2 += t33l[p];
    }
    c1bits = a1 > a2 ? a2 : a1;
    bigv = i;
    if (bigv == 0)
        return c1bits;

    h.ix = ix;
    h.sfb = sfb;
    h.have = 0;
    for (s = 0; s < SBMAX_l && sfb[s + 1] <= bigv; s++) {
        int     mx = 0;
        for (i = sfb[s]; i < sfb[s + 1]; i++)
            mx = ix[i] > mx ? ix[i] : mx;
        h.m[s] = mx;
    }
    h.nfull = s;
    mx = 0;
    for (i = sfb[s]; i < bigv; i++)
        mx = ix[i] > mx ? ix[i] : mx;
    tmax[s] = mx;
    for (s = h.nfull - 1; s >= 0; s--)
        tmax[s] = mx = h.m[s] > mx ? h.m[s] : mx;
#define FQ_BMAX(s0_, s1_, mx_) do { int s_; mx_ = 0; for (s_ = (s0_); s_ < (s1_); s_++) mx_ = h.m[s_] > mx_ ? h.m[s_] : mx_; } while (0)

    /* noquant_count_bits(): the regions that suit the number of big values */
    r0c = gfc->sv_qnt.bv_scf[bigv - 2];
    r1c = gfc->sv_qnt.bv_scf[bigv - 1];
    a2 = sfb[r0c + r1c + 2];
    a1 = sfb[r0c + 1];
    bits = c1bits;
    if (a2 < bigv)
        bits += fq_hrange(&h, r0c + r1c + 2, h.nfull, bigv, tmax[r0c + r1c + 2]);
    if (a1 >= bigv)
        bits += fq_hrange(&h, 0, h.nfull, bigv, tmax[0]);
    else {
        FQ_BMAX(0, r0c + 1, mx);
        bits += fq_hrange(&h, 0, r0c + 1, a1, mx);
        if (a2 >= bigv)
            bits += fq_hrange(&h, r0c + 1, h.nfull, bigv, tmax[r0c + 1]);
        else {
            FQ_BMAX(r0c + 1, r0c + r1c + 2, mx);
            bits += fq_hrange(&h, r0c + 1, r0c + r1c + 2, a2, mx);
        }
    }
#undef FQ_BMAX
    best = bits;

    /* best_huffman_divide(): recalc_divide_init() */
    for (r0 = 0; r0 < (REGION0_COUNT_LIMIT + REGION1_COUNT_LIMIT - 1); r0++)
        r01[r0] = LARGE_BITS;
    mx = 0;
    for (r0 = 0; r0 < REGION0_COUNT_LIMIT; r0++) {
        int     r0bits, mx1 = 0;
        if (sfb[r0 + 1] >= bigv)
            break;
        mx = h.m[r0] > mx ? h.m[r0] : mx;
        r0bits = fq_hrange(&h, 0, r0 + 1, sfb[r0 + 1], mx);
        for (r1 = 0; r1 < REGION1_COUNT_LIMIT; r1++) {
            if (sfb[r0 + r1 + 2] >= bigv)
                break;
            mx1 = h.m[r0 + r1 + 1] > mx1 ? h.m[r0 + r1 + 1] : mx1;
            bits = r0bits + fq_hrange(&h, r0 + 1, r0 + r1 + 2, sfb[r0 + r1 + 2], mx1);
            if (r01[r0 + r1] > bits)
                r01[r0 + r1] = bits;
        }
    }
    best = fq_hdivide(&h, r01, bigv, c1bits, best);

    /* and once more with the last pair of big values coded as a quadruple */
    if ((unsigned int) (ix[bigv - 2] | ix[bigv - 1]) > 1)
        return best;
    i = count1 + 2;
    if (i > SAMPLES_PER_GRANULE)
        return best;
    a1 = a2 = 0;
    for (; i > bigv; i -= 4) {
        int const p = ((ix[i - 4] * 2 + ix[i - 3]) * 2 + ix[i - 2]) * 2 + ix[i - 1];
        a1 += t32l[p];
        a2 += t33l[p];
    }
    return fq_hdivide(&h, r01, i, a1 > a2 ? a2 : a1, best);
}

/* the full count, with the tables and regions that the bitstream needs */
static void
fq_huff_final(const lame_internal_flags * gfc, gr_info * gi)
{
    /* the tables of regions that are not used are written too: keep them
       from depending on what was counted before */
    memset(gi->huffman.table_select, 0, sizeof(gi->huffman.table_select));
    gi->huffman.region0_count = gi->huffman.region1_count = 0;
    gi->huffman.part2_3_length = noquant_count_bits(gfc, gi, NULL);
    if (gfc->cfg.use_best_huffman == 1)
        best_huffman_divide(gfc, gi);
}

/*
 * Writes the choice into the granule and returns its real size in bits. For
 * long blocks the Huffman details are left out (see fq_huff_bits); the frame
 * that is kept gets them from fq_huff_final().
 */
static int
fq_realize(const lame_internal_flags * gfc, const flame_params_t * fp, gr_info * gi, const fq_unit * u,
           const fq_choice * c, const FLOAT * xrpow)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    int     b;
    int    *const ix = gi->quant.l3_enc;

    gi->quant.global_gain = c->g;
    gi->quant.scalefac_scale = c->scale;
    gi->quant.preflag = c->pre;
    gi->quant.subblock_gain[0] = c->sbg[0];
    gi->quant.subblock_gain[1] = c->sbg[1];
    gi->quant.subblock_gain[2] = c->sbg[2];
    gi->quant.subblock_gain[3] = 0;
    memset(gi->quant.scalefac, 0, sizeof(gi->quant.scalefac));
    memset(ix, 0, sizeof(gi->quant.l3_enc));
    for (b = 0; b < u->nb; b++) {
        if (b < u->nsf)
            gi->quant.scalefac[b] = c->sf[b];
        if (c->k[b] > 0)
            (void) fq_quant_variant(fp, u, gi, xrpow, b, u->szero[b] - c->k[b], c->v[b], ix + u->start[b]);
    }
    if (c->share) {
        int const n1 = ((c->share & 1) ? 0 : 6) + ((c->share & 2) ? 0 : 5);
        int const n2 = ((c->share & 4) ? 0 : 5) + ((c->share & 8) ? 0 : 5);
        int     s1 = 0, s2 = 0, i;
        /* the shortest lengths that hold the scalefactors that are sent */
        for (b = 0; b < u->nsf; b++)
            if (!((c->share >> (b < 6 ? 0 : b < 11 ? 1 : b < 16 ? 2 : 3)) & 1)) {
                if (b < 11)
                    s1 = Max(s1, c->sf[b]);
                else
                    s2 = Max(s2, c->sf[b]);
            }
        gi->quant.scalefac_compress = c->comp;
        gi->quant.part2_length = fq_slen1[c->comp] * n1 + fq_slen2[c->comp] * n2;
        for (i = 0; i < 16; i++)
            if (s1 <= fq_cap1[fq_slen1[i]] && s2 <= fq_cap2[fq_slen2[i]]
                && fq_slen1[i] * n1 + fq_slen2[i] * n2 < gi->quant.part2_length) {
                gi->quant.scalefac_compress = i;
                gi->quant.part2_length = fq_slen1[i] * n1 + fq_slen2[i] * n2;
            }
    }
    else if (scale_bitcount(gfc, gi))
        return LARGE_BITS;
    if (cfg->use_best_huffman == 1 && gi->granule.block_type == NORM_TYPE) {
        int const bits = fq_huff_bits(gfc, gi);
#ifdef FQ_CHECK
        fq_huff_final(gfc, gi);
        if (bits != gi->huffman.part2_3_length) {
            fprintf(stderr, "flame: fast count %d, real %d\n", bits, gi->huffman.part2_3_length);
            abort();
        }
#endif
        return bits + gi->quant.part2_length;
    }
    fq_huff_final(gfc, gi);
    return gi->huffman.part2_3_length + gi->quant.part2_length;
}

/* quantizes all units of a frame at one lambda into f->tt; returns the bits */
static int
fq_frame_eval(const lame_internal_flags * gfc, const flame_params_t * fp, fq_scratch * sc, fq_frame * f, double l2,
              float ks, float *D_out, int *ok_out)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    float const lambda = (float) pow(2.0, l2);
    int     gr, ch, bits = 0, ok = 1;
    float   D = 0;
    f->share[0] = f->share[1] = 0;
    sc->same = 1;
    for (gr = 0; gr < cfg->mode_gr; gr++)
        for (ch = 0; ch < cfg->channels_out; ch++) {
            fq_unit *const u = &f->units[gr * 2 + ch];
            fq_choice c;
            fq_choice *const last = &sc->last[gr * 2 + ch];
            int     b;
            const int *sf0 = NULL;
            if (!u->active)
                continue;
            if (gr == 1 && fp->scfsi && f->tt[0][ch].granule.block_type != SHORT_TYPE
                && f->tt[1][ch].granule.block_type != SHORT_TYPE)
                sf0 = f->tt[0][ch].quant.scalefac;
            u->ks = ks;
            fq_set_lambda(u, lambda);
            fq_search(fp, u, sc, lambda, sf0, &c);
            if (gr == 1)
                f->share[ch] = c.share;
            if (sc->last_valid[gr * 2 + ch] && !memcmp(&c, last, sizeof(c)))
                b = sc->last_bits[gr * 2 + ch];
            else {
                b = fq_realize(gfc, fp, &f->tt[gr][ch], u, &c, f->xrpow[gr][ch]);
                *last = c;
                sc->last_bits[gr * 2 + ch] = b;
                sc->last_valid[gr * 2 + ch] = 1;
                sc->same = 0;
            }
            if (b > MAX_BITS_PER_CHANNEL)
                ok = 0;
            else {
                sc->est += c.estbits;
                sc->real += b;
            }
            bits += b;
            D += c.D;
        }
    *D_out = D;
    *ok_out = ok;
    return bits;
}

/* deepens the tables of the frame so that they serve lambdas down to l2_floor */
static int
fq_extend(const lame_internal_flags * gfc, const flame_params_t * fp, fq_frame * f, double l2_floor)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    int     gr, ch, b, any = 0;
    for (gr = 0; gr < cfg->mode_gr; gr++)
        for (ch = 0; ch < cfg->channels_out; ch++) {
            fq_unit *const u = &f->units[gr * 2 + ch];
            if (!u->active)
                continue;
            for (b = 0; b < u->nb; b++)
                any |= u->trunc[b];
        }
    if (!any)
        return 0;
    f->l2_floor = l2_floor;
    for (gr = 0; gr < cfg->mode_gr; gr++)
        for (ch = 0; ch < cfg->channels_out; ch++)
            if (f->units[gr * 2 + ch].active)
                fq_build(gfc, fp, &f->tt[gr][ch], NULL, f->xrpow[gr][ch], &f->units[gr * 2 + ch],
                         (float) pow(2.0, l2_floor), 1);
    return 1;
}

/*
 * What the unit would cost at lambda if every band could have the step that
 * suits it best: no scalefactors to pay for and no limits on them.
 */
static void
fq_proxy_unit(const fq_unit * u, float lambda, float *bits_out, float *D_out)
{
    int     b, k;
    float   bits = 0, D = 0;
    for (b = 0; b < u->nb; b++) {
        float const cz = u->dz[b] + lambda * u->pz[b];
        float   best = cz, raw[FQ_NS];
        unsigned char var[FQ_NS];
        int     kb = 0;
        int const km = u->kmax[b];
        const float *restrict d0 = u->dist[0][b], *restrict d1 = u->dist[1][b];
        const float *restrict d2 = u->dist[2][b], *restrict d3 = u->dist[3][b];
        const float *restrict q0 = u->fbp[0][b], *restrict q1 = u->fbp[1][b];
        const float *restrict q2 = u->fbp[2][b], *restrict q3 = u->fbp[3][b];
        for (k = 1; k < km; k++) {
            float   c = d0[k] + lambda * q0[k];
            float const c1 = d1[k] + lambda * q1[k];
            float const c2 = d2[k] + lambda * q2[k];
            float const c3 = d3[k] + lambda * q3[k];
            int     bv = 0;
            bv = c1 < c ? 1 : bv;
            c = c1 < c ? c1 : c;
            bv = c2 < c ? 2 : bv;
            c = c2 < c ? c2 : c;
            bv = c3 < c ? 3 : bv;
            c = c3 < c ? c3 : c;
            var[k] = (unsigned char) bv;
            raw[k] = c;
        }
        for (k = 1; k < km; k++)
            if (raw[k] < best) {
                best = raw[k];
                kb = k;
            }
        if (kb > 0) {
            bits += u->fb[var[kb]][b][kb];
            D += u->dist[var[kb]][b][kb];
        }
        else
            D += u->dz[b];
    }
    *bits_out = bits;
    *D_out = D;
}

static void
fq_proxy_frame(const lame_internal_flags * gfc, const fq_frame * f, double l2, float *bits_out, float *D_out)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    float const lambda = (float) pow(2.0, l2);
    int     gr, ch;
    float   bits = 0, D = 0, b1, D1;
    for (gr = 0; gr < cfg->mode_gr; gr++)
        for (ch = 0; ch < cfg->channels_out; ch++) {
            const fq_unit *const u = &f->units[gr * 2 + ch];
            if (!u->active)
                continue;
            fq_proxy_unit(u, lambda, &b1, &D1);
            bits += b1;
            D += D1;
        }
    *bits_out = bits;
    *D_out = D;
}

/* the lambda at which the curve of the frame has the given bits */
static double
fq_curve_l2(const fq_frame * f, int bits)
{
    int     j;
    if (bits >= f->pt_bits[0])
        return f->pt_l2[0];
    for (j = 0; j + 1 < f->npts; j++)
        if (bits >= f->pt_bits[j + 1]) {
            double const t = (double) (f->pt_bits[j] - bits) / (f->pt_bits[j] - f->pt_bits[j + 1]);
            return f->pt_l2[j] + t * (f->pt_l2[j + 1] - f->pt_l2[j]);
        }
    return f->pt_l2[f->npts - 1];
}

/*
 * Estimates the rate-distortion curve of a frame for the plan. l2c is where
 * the last frame used about its own bits; the frame may be very different
 * (after a pause, for example), so the start is first moved to where the frame
 * can be coded at all. The frame is quantized there, and the rest of the curve
 * is what fq_proxy_frame() says, scaled to agree with the quantization at the
 * start. The samples go down to maxbits, or to where the tables end if the
 * frame is unlikely to get more bits than it has there, and up to almost no
 * bits; they are dense near the start and sparse far from it.
 */
static void
fq_frame_points(const lame_internal_flags * gfc, const flame_params_t * fp, fq_scratch * sc, fq_frame * f,
                double l2c, int maxbits, double *l2_mean)
{
    float   tl2[FQ_PTS], tD[FQ_PTS], D;
    int     tb[FQ_PTS], n = 0, i, ok, nd = 0, b;
    int const half = FQ_PTS / 2 - 1;
    int const lowbits = f->mean_bits / 3; /* the plan does not starve a frame further than this */
    float   dl2[FQ_PTS], dD[FQ_PTS];
    int     db[FQ_PTS];
    double  l2, start = l2c;
    float   rb = 1, rD = 1, pb, pD;

    memset(sc->last_valid, 0, sizeof(sc->last_valid));
    /* a start at which the frame fits into a full reservoir */
    for (;;) {
        b = fq_frame_eval(gfc, fp, sc, f, start, 1.0f, &D, &ok);
        if ((ok && b <= maxbits) || start >= 40)
            break;
        start += (!ok || b > 2 * maxbits) ? 4 : 1;
    }
    if (ok) {
        dl2[0] = (float) start;
        db[0] = b;
        dD[0] = D;
        nd = 1;
        fq_proxy_frame(gfc, f, start, &pb, &pD);
        if (pb > 0 && b > 0)
            rb = b / pb;
        if (pD > 0 && D > 0)
            rD = D / pD;
    }
    /* downwards in lambda: more bits */
    for (l2 = start - fp->ptstep, i = 1; nd > 0 && i < half && b < maxbits && b > 0 && l2 >= start - (half - 1) * fp->ptstep - 1e-9;
         i++, l2 -= fp->ptstep * (i > FQ_DENSE ? FQ_SPARSE : 1)) {
        if (l2 < f->l2_floor) {
            /* the tables end here: go on only if the frame may be given more bits than this */
            if (b >= maxbits || b >= FQ_TOPBITS * f->mean_bits || !fq_extend(gfc, fp, f, Min(l2, f->l2_floor - FQ_DEEPER)))
                break;
        }
        fq_proxy_frame(gfc, f, l2, &pb, &pD);
        b = (int) (pb * rb);
        D = pD * rD;
        dl2[nd] = (float) l2;
        db[nd] = b;
        dD[nd] = D;
        nd++;
    }
    for (i = nd - 1; i >= 0; i--) {
        tl2[n] = dl2[i];
        tb[n] = db[i];
        tD[n] = dD[i];
        n++;
    }
    /* upwards: fewer bits */
    b = nd > 0 ? db[0] : maxbits;
    for (l2 = start + fp->ptstep, i = 0; i < half && b > lowbits && l2 <= start + half * fp->ptstep + 1e-9;
         i++, l2 += fp->ptstep * (i >= FQ_DENSE ? FQ_SPARSE : 1)) {
        fq_proxy_frame(gfc, f, l2, &pb, &pD);
        b = (int) (pb * rb);
        D = pD * rD;
        tl2[n] = (float) l2;
        tb[n] = b;
        tD[n] = D;
        n++;
    }
    /* keep the points on which bits strictly descend and D ascends */
    f->npts = 0;
    for (i = 0; i < n; i++) {
        int const j = f->npts;
        if (j > 0 && (tb[i] >= f->pt_bits[j - 1] || tD[i] <= f->pt_D[j - 1]))
            continue;
        f->pt_l2[j] = tl2[i];
        f->pt_bits[j] = tb[i];
        f->pt_D[j] = tD[i];
        f->npts++;
    }
    if (f->npts == 0) {
        /* no sample could be coded; the solver searches the whole range */
        f->pt_l2[0] = 40;
        f->pt_bits[0] = 0;
        f->pt_D[0] = 0;
        f->npts = 1;
        f->unsampled = 1;
    }
    else
        f->unsampled = 0;
    /* Between two points the bits are taken as linear and the distortion as
       geometric (it falls by about the same factor for every bit added),
       which lets the points be far apart. */
    f->nsub = 0;
    for (i = 0; i < f->npts; i++) {
        int const sub = (i + 1 < f->npts) ? FQ_SUB : 1;
        int     k;
        for (k = 0; k < sub; k++) {
            int     sb = f->pt_bits[i];
            float   sD = f->pt_D[i];
            if (k) {
                float const t = (float) k / sub;
                sb += (int) (t * (f->pt_bits[i + 1] - f->pt_bits[i]));
                if (sD > 0 && f->pt_D[i + 1] > 0)
                    sD *= powf(f->pt_D[i + 1] / sD, t);
                else
                    sD += t * (f->pt_D[i + 1] - sD);
            }
            f->sub_bits[f->nsub] = sb;
            f->sub_D[f->nsub] = sD;
            f->nsub++;
        }
    }
    /* the lambda at which the frame uses its own bits. A frame that needs
       fewer bits than that everywhere (near silence) says nothing about it. */
    *l2_mean = l2c;
    if (f->pt_bits[0] > f->mean_bits)
        for (i = 0; i < f->npts; i++) {
            if (f->pt_bits[i] <= f->mean_bits) {
                *l2_mean = f->pt_l2[i];
                break;
            }
            *l2_mean = f->pt_l2[i] + fp->ptstep;
        }
    else if (f->npts > 1 && f->pt_l2[0] < l2c - 1 && f->pt_bits[0] > f->mean_bits / 4
             && f->pt_bits[0] > f->pt_bits[1] + f->pt_bits[1] / 16)
        /* The samples end before the frame uses its own bits, and it was
           still gaining there: this is not near silence, the bitrate is high
           for the material. The next frame looks further down. */
        *l2_mean = f->pt_l2[0];
}

/* plans the reservoir over the queued frames; returns the bits the first frame may use */
static int
fq_plan(fq_state * st, int resv_bits, int resv_max)
{
    int const R = resv_max / 8;
    int const n = st->count;
    float const lam_end = (float) pow(2.0, st->l2_last) * st->p.endval;
    float  *Vn = st->V[0], *Vc = st->V[1];
    int     i, r, budget = 0;
    int const r0 = Min(resv_bits, resv_max) / 8;

    /* what is left in the reservoir after the last queued frame is worth
       what the bits would buy at the current lambda */
    for (r = 0; r <= R; r++)
        Vn[r] = -lam_end * 8.0f * r;
    for (i = n - 1; i >= 0; i--) {
        const fq_frame *const f = &st->q[(st->head + i) % st->cap];
        int const rlo = (i == 0) ? r0 : 0, rhi = (i == 0) ? r0 : R;
        /* the reservoir must be empty before the frame at reset_frame */
        int const rcap = (st->p.reset_frame > 0 && st->nout + i == st->p.reset_frame - 1) ? 0 : R;
        int     bestr = 0, j, np = 0;
        if (i == 0) {
            /* what the frames that follow make of every reservoir this one may leave */
            st->Vfut = Vn;
            st->r0 = r0;
            st->rcap0 = rcap;
        }
        int     pshift[FQ_PTS * FQ_SUB];
        float   pD[FQ_PTS * FQ_SUB];
        for (r = rlo; r <= rhi; r++)
            Vc[r] = FQ_BIG;
        for (j = 0; j < f->nsub; j++) {
            {
                int const bits = f->sub_bits[j];
                float const D = f->sub_D[j];
                int     shift, ra, rb;
                /* from reservoir r the frame leaves r + shift bytes */
                shift = (f->mean_bits >= bits) ? (f->mean_bits - bits) / 8 : -((bits - f->mean_bits + 7) / 8);
                ra = Max(rlo, -shift);
                /* below rb the reservoir after the frame is not capped */
                rb = Min(rhi, rcap - shift);
                if (i > 0) {
                    /* done below, several at a time */
                    if (shift > R + 1)
                        shift = R + 1;
                    if (shift < -(R + 1))
                        shift = -(R + 1);
                    pshift[np] = shift;
                    pD[np] = D;
                    np++;
                }
                else {
                    /* one state only, and the choice is wanted */
                    for (r = ra; r <= rb; r++) {
                        float const v = D + Vn[r + shift];
                        if (v < Vc[r]) {
                            Vc[r] = v;
                            bestr = r + shift;
                        }
                    }
                    {
                        float const v = D + Vn[rcap];
                        for (r = Max(ra, rb + 1); r <= rhi; r++)
                            if (v < Vc[r]) {
                                Vc[r] = v;
                                bestr = rcap;
                            }
                    }
                }
            }
        }
        if (i > 0) {
            /* From reservoir r a point leaves min(r + shift, rcap), which it
               cannot afford if that is negative: with the values of the next
               frame padded on both sides, every point is one pass over all
               states, and four points share a pass. */
            float  *restrict vp = st->Vp + (R + 1);
            float  *restrict vc = Vc;
            for (r = -(R + 1); r < 0; r++)
                vp[r] = FQ_BIG;
            for (r = 0; r <= rcap; r++)
                vp[r] = Vn[r];
            for (; r <= 2 * R + 1; r++)
                vp[r] = Vn[rcap];
            for (j = 0; j + 4 <= np; j += 4) {
                const float *restrict a0 = vp + pshift[j], *restrict a1 = vp + pshift[j + 1];
                const float *restrict a2 = vp + pshift[j + 2], *restrict a3 = vp + pshift[j + 3];
                float const D0 = pD[j], D1 = pD[j + 1], D2 = pD[j + 2], D3 = pD[j + 3];
                for (r = 0; r <= R; r++) {
                    float   v = vc[r];
                    float const v0 = D0 + a0[r], v1 = D1 + a1[r], v2 = D2 + a2[r], v3 = D3 + a3[r];
                    v = v0 < v ? v0 : v;
                    v = v1 < v ? v1 : v;
                    v = v2 < v ? v2 : v;
                    v = v3 < v ? v3 : v;
                    vc[r] = v;
                }
            }
            for (; j < np; j++) {
                const float *restrict a0 = vp + pshift[j];
                float const D0 = pD[j];
                for (r = 0; r <= R; r++) {
                    float const v0 = D0 + a0[r];
                    vc[r] = v0 < vc[r] ? v0 : vc[r];
                }
            }
        }
        for (r = rlo; r <= rhi; r++)
            if (Vc[r] >= FQ_BIG) {
                /* cannot afford even the cheapest point: spend everything */
                float const D = f->pt_D[f->npts - 1];
                int const need = f->pt_bits[f->npts - 1];
                int const avail = f->mean_bits + 8 * r;
                Vc[r] = D * (1.0f + 4.0f * (need - avail) / (float) Max(need, 1)) + Vn[0];
                if (i == 0)
                    bestr = 0;
            }
        if (i == 0)
            budget = f->mean_bits + 8 * r0 - 8 * bestr;
        {
            float  *const t = Vn;
            Vn = Vc;
            Vc = t;
        }
    }
    return budget;
}

/*
 * Quantizes frame f into f->tt and returns the bits used. The plan expects it
 * to use about budget bits; the reservoir holds r0 bytes, may hold rcap after
 * the frame, and Vfut is what the plan says it is worth then.
 */
static int
fq_frame_solve(const lame_internal_flags * gfc, const flame_params_t * fp, fq_scratch * sc, fq_frame * f, int budget,
               const float *Vfut, int r0, int rcap, double *l2_used, float *D_used)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    gr_quant best_quant[2][2];
    gr_huffman best_huff[2][2];
    int     gr, ch, it, best_bits = -1, ok;
    int     best_share[2];
    float   best_D = 0, ks, D;
    double  best_l2 = f->pt_l2[0];

#define FQ_KEEP(bits_, D_, l2_) do { \
        best_bits = (bits_); best_D = (D_); best_l2 = (l2_); \
        best_share[0] = f->share[0]; best_share[1] = f->share[1]; \
        for (gr = 0; gr < cfg->mode_gr; gr++) \
            for (ch = 0; ch < cfg->channels_out; ch++) { \
                best_quant[gr][ch] = f->tt[gr][ch].quant; \
                best_huff[gr][ch] = f->tt[gr][ch].huffman; \
            } \
    } while (0)

    best_share[0] = best_share[1] = 0;
    memset(sc->last_valid, 0, sizeof(sc->last_valid));
    for (gr = 0; gr < cfg->mode_gr; gr++)
        for (ch = 0; ch < cfg->channels_out; ch++) {
            best_quant[gr][ch] = f->tt[gr][ch].quant;
            best_huff[gr][ch] = f->tt[gr][ch].huffman;
        }

    if (!f->unsampled) {
        /*
         * The curves the plan works on are estimates, but what it made of the
         * frames that follow says what every byte left in the reservoir is
         * worth. Starting where the plan expects the frame, take the real
         * quantization that is best with that: its distortion plus the value
         * of the reservoir it leaves.
         */
        double  l2 = fq_curve_l2(f, budget), bl2 = l2, step = FQ_CLIMB;
        float   bJ = FQ_BIG, J;
        int     dir, n = 0, pass, bits = 0;
#define FQ_TRY(l2_) do { \
            int     shift_, r_; \
            bits = fq_frame_eval(gfc, fp, sc, f, (l2_), 1.0f, &D, &ok); \
            shift_ = (f->mean_bits >= bits) ? (f->mean_bits - bits) / 8 : -((bits - f->mean_bits + 7) / 8); \
            r_ = r0 + shift_; \
            n++; \
            J = FQ_BIG; \
            if (ok && r_ >= 0) { \
                J = D + Vfut[r_ > rcap ? rcap : r_]; \
                if (J < bJ) { \
                    bJ = J; \
                    bl2 = (l2_); \
                    FQ_KEEP(bits, D, (l2_)); \
                } \
            } \
        } while (0)
        FQ_TRY(l2);
        if (J >= FQ_BIG) {
            /* does not fit: up until it does */
            for (; l2 < 40 && J >= FQ_BIG && n < 24; step *= 1.5) {
                l2 += step;
                FQ_TRY(l2);
            }
        }
        else {
            /* first towards what the plan wanted */
            dir = (bits > budget) ? 1 : -1;
            for (pass = 0; pass < 2; pass++, dir = -dir) {
                int     moved = 0;
                for (;;) {
                    double const c = bl2;
                    if (dir < 0 && c - step < f->pt_l2[0] - 4)
                        break;
                    if (dir < 0 && c - step < f->l2_floor) {
                        /* the tables do not go that far yet */
                        if (!fq_extend(gfc, fp, f, f->l2_floor - FQ_DEEPER))
                            f->l2_floor = -1e9;
                    }
                    FQ_TRY(c + dir * step);
                    if (bl2 == c)
                        break;
                    moved = 1;
                }
                if (moved)
                    break;
            }
        }
#undef FQ_TRY
    }
    if (best_bits < 0) {
        /* cannot afford the cheapest point: raise lambda, and if that is not
           enough, make holes cheaper */
        for (ks = 1.0f;; ks *= 0.5f) {
            double  lo = f->unsampled ? -40 : f->pt_l2[f->npts - 1], hi = 40;
            if (ks < 0.01f)
                ks = 0;
            for (it = 0; it < 14; it++) {
                double const mid = 0.5 * (lo + hi);
                int const bits = fq_frame_eval(gfc, fp, sc, f, mid, ks, &D, &ok);
                if (ok && bits <= budget) {
                    hi = mid;
                    if (bits > best_bits)
                        FQ_KEEP(bits, D, mid);
                }
                else
                    lo = mid;
            }
            if (best_bits >= 0 || ks == 0)
                break;
        }
    }
#undef FQ_KEEP
    f->share[0] = best_share[0];
    f->share[1] = best_share[1];
    for (gr = 0; gr < cfg->mode_gr; gr++)
        for (ch = 0; ch < cfg->channels_out; ch++) {
            f->tt[gr][ch].quant = best_quant[gr][ch];
            f->tt[gr][ch].huffman = best_huff[gr][ch];
            if (f->units[gr * 2 + ch].active)
                fq_huff_final(gfc, &f->tt[gr][ch]);
        }
#ifdef FQ_CHECK
    if (best_bits >= 0) {
        int     sum = 0;
        for (gr = 0; gr < cfg->mode_gr; gr++)
            for (ch = 0; ch < cfg->channels_out; ch++)
                if (f->units[gr * 2 + ch].active)
                    sum += f->tt[gr][ch].huffman.part2_3_length + f->tt[gr][ch].quant.part2_length;
        if (sum != best_bits) {
            fprintf(stderr, "flame: frame is %d bits, was counted as %d\n", sum, best_bits);
            abort();
        }
    }
#endif
    *l2_used = best_l2;
    *D_used = best_D;
    return Max(best_bits, 0);
}


/*
 * FLAME's own masking model.
 *
 * LAME's thresholds are made to find what cannot be heard at all. At the
 * bitrates FLAME works at the noise is well above them nearly everywhere, and
 * what matters is how the thresholds of the bands compare. Measured against
 * six objective quality models, a second opinion on that helps: thresholds
 * computed from the MDCT energies of the bands themselves, where
 *  - every band masks its neighbours, 8 dB per Bark upwards and 20 downwards
 *    (mask_up, mask_lo), far wider than LAME spreads;
 *  - a band whose energy sits in a few lines masks up to mask_tonal dB less
 *    than a band of noise. Without this term the model does harm.
 * The result is scaled so that over the audible bands of the block it agrees
 * with LAME's thresholds on average (only the shape is taken from it, the
 * level stays LAME's), and each threshold then moves the fraction mask_blend
 * of the way, in dB, from LAME's value to the model's.
 *
 * hf_offset moves the thresholds from 4.5 kHz up, by that many dB from 12 kHz
 * up and proportionally less (in Bark) below.
 */
static void
fq_geom_init(const lame_internal_flags * gfc, const flame_params_t * fp, const gr_info * gi, fq_geom * g)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    int const nb = gi->granule.psymax, nl = gi->granule.psy_lmax;
    float const hz_l = cfg->samplerate_out / 1152.0f, hz_s = cfg->samplerate_out / 384.0f;
    float   z[SFBMAX];
    int     win[SFBMAX], b, k, j = 0;
    for (b = 0; b < nb; b++) {
        int const n = gi->granule.width[b];
        float   lo, hi, r;
        if (b < nl) {
            lo = j * hz_l;
            hi = (j + n) * hz_l;
            win[b] = 0;
        }
        else {
            int const sfb = gi->granule.sfb_smin + (b - nl) / 3;
            lo = gfc->scalefac_band.s[sfb] * hz_s;
            hi = gfc->scalefac_band.s[sfb + 1] * hz_s;
            win[b] = 1 + (b - nl) % 3;
        }
        z[b] = fq_bark(0.5f * (lo + hi));
        g->wz[b] = fq_bark(hi) - fq_bark(lo);
        r = (z[b] - 18.0f) / (23.5f - 18.0f);
        r = Min(Max(r, 0.0f), 1.0f);
        g->hf[b] = powf(10.0f, 0.1f * fp->hf_offset * r);
        j += n;
    }
    for (b = 0; b < nb; b++)
        for (k = 0; k < nb; k++) {
            float const dz = z[b] - z[k];
            float const a = (dz >= 0) ? fp->mask_up * dz : -fp->mask_lo * dz;
            /* the windows of a short block do not mask each other here */
            g->S[b][k] = (win[k] == win[b] && a < 80) ? powf(10.0f, -0.1f * a) : 0.0f;
        }
    g->nb = nb;
    g->ready = 1;
}

static void
fq_mask_model(const lame_internal_flags * gfc, const flame_params_t * fp, fq_geom * g, const gr_info * gi, FLOAT * l3_xmin)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    ATH_t const *const ATH = gfc->ATH;
    int const nb = gi->granule.psymax, nl = gi->granule.psy_lmax;
    float const hz_l = cfg->samplerate_out / 1152.0f, hz_s = cfg->samplerate_out / 384.0f;
    float   en[SFBMAX], eg[SFBMAX], M[SFBMAX], ath[SFBMAX];
    float   sw = 0, sd = 0, c = 1;
    int     b, k, j = 0;

    if (!g->ready || g->nb != nb)
        fq_geom_init(gfc, fp, gi, g);
    if (fp->mask_blend > 0) {
        for (b = 0; b < nb; b++) {
            const FLOAT *const xr = gi->granule.xr + j;
            int const n = gi->granule.width[b];
            float   e = 0, pk = 0, ton = 0, lf;
            int     i;
            for (i = 0; i < n; i++) {
                float const x2 = xr[i] * xr[i];
                e += x2;
                if (x2 > pk)
                    pk = x2;
            }
            if (b < nl) {
                lf = gfc->sv_qnt.longfact[b];
                ath[b] = athAdjust(ATH->adjust_factor, ATH->l[b], ATH->floor, cfg->ATHfixpoint) * lf;
                if (e > 1e-20f && n >= 4) {
                    /* peak line over mean line: about 0.58 + ln(n) for noise, most of n for a tone */
                    float const rn = 0.58f + logf((float) n), rt = Max(0.7f * n, rn * 1.3f);
                    ton = logf(pk * n / e / rn) / logf(rt / rn);
                    ton = Min(Max(ton, 0.0f), 1.0f);
                }
            }
            else {
                int const sfb = gi->granule.sfb_smin + (b - nl) / 3;
                lf = gfc->sv_qnt.shortfact[sfb];
                ath[b] = athAdjust(ATH->adjust_factor, ATH->s[sfb], ATH->floor, cfg->ATHfixpoint) * lf;
            }
            en[b] = e;
            eg[b] = e * expf(-0.2302585f * fp->mask_tonal * ton);
            M[b] = lf; /* for now */
            j += n;
        }
        for (b = 0; b < nb; b++) {
            const float *const S = g->S[b];
            float   m = 0;
            for (k = 0; k < nb; k++)
                m += S[k] * eg[k];
            M[b] *= m;
            if (en[b] > ath[b] && l3_xmin[b] < en[b] && M[b] > 0) {
                sw += g->wz[b];
                sd += g->wz[b] * (logf(l3_xmin[b]) - logf(Max(M[b], ath[b])));
            }
        }
        if (sw > 0)
            c = expf(sd / sw);
        j = 0;
        for (b = 0; b < nb; b++) {
            int const n = gi->granule.width[b];
            float   x, fl;
            if (b < nl)
                fl = j * hz_l;
            else
                fl = gfc->scalefac_band.s[gi->granule.sfb_smin + (b - nl) / 3] * hz_s;
            j += n;
            if (en[b] <= ath[b] || l3_xmin[b] >= en[b])
                continue;
            x = Max(M[b] * c, ath[b]);
            x = expf((1.0f - fp->mask_blend) * logf(l3_xmin[b]) + fp->mask_blend * logf(x));
            if (cfg->hf_masking_cap > 0 && fl >= cfg->hf_masking_cap_freq && x > en[b] * cfg->hf_masking_cap)
                x = en[b] * cfg->hf_masking_cap;
            if (x > en[b])
                x = en[b];
            l3_xmin[b] = x;
        }
    }
    if (fp->hf_offset != 0)
        for (b = 0; b < nb; b++)
            l3_xmin[b] *= g->hf[b];
}

static void
flame_cbr_frame(lame_internal_flags * gfc, const III_psy_ratio ratio[2][2])
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    III_side_info_t *const l3_side = &gfc->l3_side;
    fq_state *st = (fq_state *) gfc->flame;
    fq_frame *f;
    FLOAT   l3_xmin[SFBMAX];
    int     gr, ch, mean_bits, resv_max, budget, bits;
    double  l2c, l2_used;
    float   D_used;

    if (!st) {
        fq_tables_init();
        st = (fq_state *) calloc(1, sizeof(fq_state));
        if (st)
            st->q = (fq_frame *) calloc(Max(cfg->flame.lookahead, 0) + 1, sizeof(fq_frame));
        if (!st || !st->q) {
            free(st);
            gfc->sv_enc.internal_error = 1;
            return;
        }
        st->p = cfg->flame;
        st->side_mask = (st->p.side_mask == -30.0f) ? 0.001f : (float) pow(10.0, 0.1 * st->p.side_mask);
        st->cap = Max(st->p.lookahead, 0) + 1;
        gfc->flame = st;
    }

    /* analyse the new frame into the queue */
    f = &st->q[(st->head + st->count) % st->cap];
    f->mode_ext = gfc->ov_enc.mode_ext;
    f->padding = gfc->ov_enc.padding;
    f->mean_bits = getframebits(gfc) - cfg->sideinfo_len * 8;
    resv_max = Min(cfg->buffer_constraint - getframebits(gfc), (8 * 256) * cfg->mode_gr - 8);
    if (resv_max < 0 || cfg->disable_reservoir)
        resv_max = 0;
    f->l2_floor = st->l2_center - FQ_DEPTH;
    for (gr = 0; gr < cfg->mode_gr; gr++) {
        if (gfc->ov_enc.mode_ext == MPG_MD_MS_LR)
            ms_convert(&gfc->l3_side, gr);
        for (ch = 0; ch < cfg->channels_out; ch++) {
            gr_info *const gi = &l3_side->tt[gr][ch];
            fq_unit *const u = &f->units[gr * 2 + ch];
            /* include the band above the last scalefactor band (16 kHz up at
               44.1 kHz): the stock CBR loop quantizes it without looking at it */
            int const sfb21_extra = gfc->sv_qnt.sfb21_extra;
            gfc->sv_qnt.sfb21_extra = 1;
            set_masking_lower(gfc, gi, 0);
            init_outer_loop(gfc, gi);
            u->active = init_xrpow(gfc, gi, f->xrpow[gr][ch]);
            if (u->active) {
                (void) calc_xmin(gfc, &ratio[gr][ch], gi, l3_xmin);
                if (st->p.mask_blend > 0 || st->p.hf_offset != 0)
                    fq_mask_model(gfc, &st->p, &st->geom[gi->granule.block_type == SHORT_TYPE], gi, l3_xmin);
                if (ch == 1 && gfc->ov_enc.mode_ext == MPG_MD_MS_LR) {
                    /* The mid channel masks a side that is far below it in the
                       same band: by the side_mask option, -30 dB as tuned for
                       64 to 96 kbps. LAME's thresholds for the side do not count
                       on that, and on speech that is nearly mono a good part
                       of the bits would go to a side nobody can hear. */
                    const fq_unit *const um = &f->units[gr * 2];
                    int const nlow = (gi->granule.block_type != SHORT_TYPE) ? 8 : 12;
                    int     b;
                    if (um->active && um->nb == gi->granule.psymax)
                        for (b = 0; b < um->nb; b++) {
                            float const t = st->side_mask * (b < nlow ? FQ_SIDEMASK_LOW : 1.0f) * um->en[b];
                            if (l3_xmin[b] < t)
                                l3_xmin[b] = t;
                        }
                }
                fq_build(gfc, &st->p, gi, l3_xmin, f->xrpow[gr][ch], u, (float) pow(2.0, f->l2_floor), 0);
            }
            gfc->sv_qnt.sfb21_extra = sfb21_extra;
            f->tt[gr][ch] = *gi;
        }
    }
    fq_frame_points(gfc, &st->p, &st->sc, f, st->l2_center, f->mean_bits + resv_max, &l2c);
    st->l2_center = l2c;
    st->count++;

    if (st->count < st->cap) {
        gfc->flame_skip_output = 1;
        return;
    }

    /* write the oldest frame */
    f = &st->q[st->head];
    gfc->ov_enc.mode_ext = f->mode_ext;
    gfc->ov_enc.padding = f->padding;
    (void) ResvFrameBegin(gfc, &mean_bits);
    budget = fq_plan(st, gfc->sv_enc.ResvSize, gfc->sv_enc.ResvMax);
    bits = fq_frame_solve(gfc, &st->p, &st->sc, f, budget, st->Vfut, st->r0, st->rcap0, &l2_used, &D_used);
    st->l2_last = l2_used;
    if (st->p.verbose > 1)
        fprintf(stderr, "fr %ld resv=%d budget=%d bits=%d npts=%d pt=[%d@%.1f .. %d@%.1f] l2=%.2f D=%.4f\n", st->nout,
                gfc->sv_enc.ResvSize, budget, bits, f->npts, f->pt_bits[0], f->pt_l2[0],
                f->pt_bits[f->npts - 1], f->pt_l2[f->npts - 1], l2_used, D_used);
    for (gr = 0; gr < cfg->mode_gr; gr++)
        for (ch = 0; ch < cfg->channels_out; ch++) {
            l3_side->tt[gr][ch] = f->tt[gr][ch];
            st->sumPart2 += f->tt[gr][ch].quant.part2_length;
            st->sumShort += (f->tt[gr][ch].granule.block_type == SHORT_TYPE);
            if (!st->p.scfsi)
                iteration_finish_one(gfc, gr, ch);
        }
    if (st->p.scfsi) {
        /* the search has decided what is shared; mark it for the bitstream */
        for (ch = 0; ch < cfg->channels_out; ch++) {
            int     cl, b;
            for (cl = 0; cl < 4; cl++) {
                l3_side->scfsi[ch][cl] = (f->share[ch] >> cl) & 1;
                if (l3_side->scfsi[ch][cl])
                    for (b = scfsi_band[cl]; b < scfsi_band[cl + 1]; b++)
                        l3_side->tt[1][ch].quant.scalefac[b] = SCALEFAC_SCFSI;
            }
            for (gr = 0; gr < cfg->mode_gr; gr++)
                ResvAdjust(gfc, &l3_side->tt[gr][ch]);
        }
    }
    for (ch = 0; ch < cfg->channels_out; ch++)
        for (gr = 0; gr < 4; gr++)
            st->sumScfsi += l3_side->scfsi[ch][gr];
    st->sumLR += (f->mode_ext != MPG_MD_MS_LR);
    if (st->p.reset_frame > 0 && st->nout == st->p.reset_frame - 1)
        gfc->sv_enc.ResvMax = 0; /* pad out what is left so the next frame starts with an empty reservoir */
    st->sumD += D_used;
    st->sumBits += bits;
    st->sumBudget += f->mean_bits;
    st->nout++;
    st->head = (st->head + 1) % st->cap;
    st->count--;
    ResvFrameEnd(gfc, mean_bits);
}
