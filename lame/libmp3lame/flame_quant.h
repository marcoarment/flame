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
 *    plan expects (with joint gr0/gr1 scalefactor sharing and optional
 *    exact-Huffman line-level RDOQ including 2D pair, 4-tuple count1, and
 *    Pass-4 cliff moves), and the quantization with the least distortion plus
 *    value of the reservoir it leaves is polished per band (with scalefactor
 *    length-drop search and a post-polish RDOQ pass) and written.
 *
 * In mid/side frames a side band that is 30 dB or more below its mid band
 * (35 dB below about 1.4 kHz) counts as masked by it. Optional high-frequency
 * masking rolloff (above ~8.3 kHz), smoothed stereo-passage adaptation,
 * piecewise sub/above-masking distortion exponents, temporal anti-birdie band
 * hysteresis, and a compact embedded 1D Bark convolutional neural perceptual
 * model keep speech and music balanced at low CBR bitrates.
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
#define FQ_DZMAX 2           /* largest value of a band that is also tried with wider dead zones */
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
#define FQ_MW_L 96           /* compact L1-resident stride for long blocks (GP<=16: max idx < 88) */

static float fq_istep[FQ_SOFF + 300], fq_step[FQ_SOFF + 300], fq_step34[FQ_SOFF + 300];
static float fq_qthr[4]; /* (m+1) - adj43[m] for branchless NEON quantization when x < 4 */
static int fq_tables_ready = 0;

/*
 * The code lengths of the Huffman tables that suit a largest value of 1 .. 15
 * (the same sets that choose_table() compares), packed so that one lookup per
 * pair of values counts up to three tables: 21 bits each, indexed by
 * x * 16 + y.
 */
static uint64_t fq_hpack[6][256];
static uint64_t fq_mx1_pack[16]; /* for mx==1: 4 lines -> (ht[1] bits) | (t32l<<21) | (t33l<<42) */
static const unsigned char fq_hclass[16] = { 0, 0, 1, 2, 3, 3, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5 };
static const int fq_hcmax[6] = { 1, 2, 3, 5, 7, 15 }; /* largest value of each class */
/* the same for the two families of tables with escapes (values clipped to 15) */
static uint64_t fq_hesc[256];
static unsigned char fq_esc_t1[15], fq_esc_t2[15]; /* O(1) escape table lookup by bit-width of (mx - 15) */
#define FQ_HMASK 0x1fffff

static inline __attribute__((always_inline)) void
fq_esc_tables(int lin, int *t1_out, int *t2_out)
{
    int const nb = (lin <= 0) ? 0 : (32 - __builtin_clz((unsigned int) lin));
    int const idx = nb > 14 ? 14 : nb;
    *t1_out = fq_esc_t1[idx];
    *t2_out = fq_esc_t2[idx];
}

static void
fq_tables_init(void)
{
    int     s;
    if (fq_tables_ready)
        return;
    for (s = -FQ_SOFF; s < 300; s++) {
        fq_istep[s + FQ_SOFF] = (float) pow(2.0, -(s - 210) * 0.1875);
        fq_step34[s + FQ_SOFF] = (float) pow(2.0, (s - 210) * 0.1875);
        fq_step[s + FQ_SOFF] = (float) pow(2.0, (s - 210) * 0.25);
    }
    {
        static const int first[6] = { 1, 2, 5, 7, 10, 13 }, count[6] = { 1, 2, 2, 3, 3, 3 };
        int     c, t, x, y, p;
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
        for (p = 0; p < 16; p++) {
            int const x0 = (p >> 3) & 1, x1 = (p >> 2) & 1, x2 = (p >> 1) & 1, x3 = p & 1;
            uint64_t const b1 = (uint64_t) ht[1].hlen[x0 * 2 + x1] + (uint64_t) ht[1].hlen[x2 * 2 + x3];
            fq_mx1_pack[p] = b1 | ((uint64_t) t32l[p] << 21) | ((uint64_t) t33l[p] << 42);
        }
        for (p = 0; p < 4; p++)
            fq_qthr[p] = (float) (p + 1) - adj43[p];
        for (p = 0; p < 15; p++) {
            int const lin = (p == 0) ? 0 : ((1 << p) - 1);
            int     t1, t2;
            for (t2 = 24; t2 < 32; t2++)
                if ((int) ht[t2].linmax >= lin)
                    break;
            if (t2 > 31) t2 = 31;
            for (t1 = t2 - 8; t1 < 24; t1++)
                if ((int) ht[t1].linmax >= lin)
                    break;
            if (t1 > 23) t1 = 23;
            fq_esc_t1[p] = (unsigned char) t1;
            fq_esc_t2[p] = (unsigned char) t2;
        }
    }
    fq_tables_ready = 1;
}

typedef struct {
    int     active;
    int     nb, nsf;         /* bands; bands that have a scalefactor */
    int     is_short;
    int     start[SFBMAX + 1];
    int     n_eff[SFBMAX];   /* effective line count for hole penalty */
    float   kappa_u;         /* hole penalty kappa for this unit */
    float   p_lo_u;          /* sub-masking (x<=1) distortion exponent for this unit */
    float   p_hi_u;          /* unmasked (x>1) distortion exponent for this unit (0 = same as p) */
    float   hole_scale;      /* 3.0103 / hole_db */
    float   hole_floor;      /* 10^(-hole_db / 10): eq <= en * hole_floor saturates penalty */
    float   w[SFBMAX];
    float   xmin[SFBMAX], en[SFBMAX], xa[SFBMAX];
    float   inv_xmin[SFBMAX], inv_en[SFBMAX], wxa[SFBMAX], kn[SFBMAX];
    float   dz[SFBMAX], pz[SFBMAX]; /* distortion and hole penalty of the band when it is all zero */
    int     szero[SFBMAX];   /* smallest step that quantizes the band to zero */
    int     kmax[SFBMAX];    /* table entries; entry k is step szero - k */
    unsigned char trunc[SFBMAX]; /* the table stops where finer steps were not worth it at the floor */
    unsigned char has_v[SFBMAX]; /* bitmask of populated extra variants (bit 1=v1, 2=v2, 3=v3) */
    float   mxp[SFBMAX];
    float   dist[FQ_NV][SFBMAX][FQ_NS];
    float   fb[FQ_NV][SFBMAX][FQ_NS]; /* bits as float; an unavailable variant has dist FQ_BIG and fb = fbp = 0 */
    float   fbp[FQ_NV][SFBMAX][FQ_NS]; /* fb + pen (so pen = fbp - fb; saves 240 KB/frame) */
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

typedef struct {
    int     bigv, c1_end, r0_end, r1_end;
    int     r0c, r1c, c1bits;
    int     tbl[3], c1tbl;
} fq_hlayout;

typedef struct {
    int     bm[SBMAX_l];
    uint64_t bacc[7][SBMAX_l];
    int     have_cls;
} fq_hcache;

/* M_long / M_short: band-major layout so all 9 rows of a band sit contiguously
   in L1 cache (row 0 = level 0; rows 1..4 = mi=0, c=1..4; rows 5..8 = mi=1, c=1..4).
   M_long fits entirely inside L1D cache (22 * 9 * 96 * 4 = 76 KB). */
typedef struct {
    float   M_long[22][9][FQ_MW_L];
    float   M_short[SFBMAX][9][FQ_MW];
    int     use_long_m;
    double  est, real;       /* statistics: estimated and real bits of all evaluations */
    /* the choice that each unit of the frame under evaluation holds in its
       granule, and its size: the same choice again need not be written again */
    fq_choice last[4];
    int     last_bits[4], last_valid[4], last_rdoq[4];
    float   last_D[4];
    double  last_l2[4];
    fq_hcache last_hc[4];
    fq_hlayout last_lo[4];
    int     last_hc_valid[4];
    int     same;            /* the last evaluation changed no unit */
} fq_scratch;

/*
 * Compact embedded 1D Bark convolutional neural perceptual model (549 floats).
 * Pure C99, read-only weights, zero external dependencies, thread-safe.
 *   Global encoder: 10 -> 10 -> 4 (tanh)
 *   Per-band MLP + residual depthwise 1D Bark conv (k=3): (12+4) -> 16 -> conv1d(16x3) -> 3 (tanh)
 *   Heads: dw_db[22], dm_db[22], dk_db[22], dfr_db, dsd_db[22], dp_lo, dp_hi
 */
#define FQ_NN_NWEIGHTS 549

static const float fq_nn_w[FQ_NN_NWEIGHTS] = {
    -0.1324747f, +0.0202151f, +0.0728588f, +0.1528504f, +0.0702136f, -0.1151209f, -0.9386016f, +0.0127864f,
    +0.8403681f, -0.1063070f, -0.0110312f, -0.0294891f, -0.0843090f, -0.1361752f, +0.0989775f, +0.1029033f,
    +0.2599321f, -0.1219864f, +0.9671394f, -0.1338731f, +0.0307678f, +0.2619364f, +0.4569878f, -0.0315529f,
    -0.3447028f, +0.4169755f, -0.0115320f, +0.5170444f, +0.7158407f, +0.0112415f, -0.1483967f, -0.0747885f,
    +0.1992062f, -0.0215959f, +0.2059331f, -0.1649603f, -0.3051075f, +0.0938546f, -1.0774083f, +0.1193122f,
    +0.0548925f, +0.1514036f, +0.1866852f, +0.3591611f, +0.5954010f, +0.6466106f, -0.1884099f, -0.4978395f,
    -0.5491338f, -0.6380734f, +0.1082249f, +0.0303798f, -0.1832161f, +0.0100744f, -0.0178712f, -0.2437373f,
    +0.0048570f, -0.1243722f, -1.5007192f, -0.3756078f, +0.1363153f, -0.0591630f, +0.0162300f, +0.0519680f,
    +0.1183697f, -0.3371904f, -0.0536931f, -0.0810620f, +1.3524718f, -0.2833388f, -0.2328964f, +0.0367449f,
    +0.0149817f, +0.3108948f, -0.0464317f, -0.0845800f, +1.1262467f, +0.1190708f, -0.5021228f, -0.0137155f,
    +0.6047285f, -0.1319824f, +0.4201490f, +0.2166851f, +0.1879026f, +0.3720337f, +0.2574326f, -0.1385467f,
    +0.2370172f, -0.3091680f, -0.0968810f, +0.0144439f, -0.5129595f, -0.3430763f, -0.2867637f, -0.3679526f,
    +0.3079864f, +0.1143777f, -0.1971994f, -0.0010256f, -0.1004867f, -0.1461110f, -0.0471128f, -0.0732902f,
    -0.3404945f, +0.0109795f, -0.0256810f, +0.0791621f, -0.1207061f, -0.0117659f, -0.2638429f, +0.2871175f,
    +0.0331418f, -0.5325364f, -0.2603177f, -0.8404031f, +0.6954712f, +0.4808783f, +0.1219814f, -0.6102764f,
    -0.6822438f, -0.0040174f, -0.0175467f, +0.0981094f, +0.6698791f, +0.4627098f, -0.3476165f, +0.3474777f,
    +0.0786699f, -0.4513204f, +0.2601450f, -0.6094167f, -0.1833031f, +0.0580057f, -0.6770344f, +0.0422671f,
    +0.3279966f, +0.2545965f, -0.4271794f, +0.2640224f, +0.1257461f, +0.7240590f, +0.1373037f, -0.3176718f,
    +0.1076337f, -0.9060258f, +0.8054268f, -0.3514022f, +0.0192342f, +0.1575183f, +0.1095278f, -0.1250164f,
    +0.1236827f, -0.0342307f, -0.0691669f, +1.2403018f, +0.1089888f, -0.0129787f, -0.0354649f, -0.0020090f,
    +0.1715472f, -0.0125196f, -0.0402776f, +0.0872975f, -0.0016966f, +0.0396010f, -0.1217427f, -0.0525402f,
    -0.5641509f, -0.0269215f, +0.8773416f, +0.6487480f, +0.0017406f, -0.1577400f, -0.1252233f, -0.0206466f,
    -0.1581031f, +0.2388061f, +0.0712559f, +0.0255084f, +0.0178213f, -0.0074873f, -0.3645159f, +0.1854714f,
    -0.6413607f, -0.5623631f, -0.3592466f, +0.2816913f, -0.0846208f, +0.0618526f, +0.0074170f, +0.3936015f,
    -0.0535465f, -0.0739900f, -0.0246267f, +0.0126881f, -0.0137860f, -0.0875696f, -0.5173314f, +0.4056017f,
    +0.0084009f, -0.0432192f, +0.0689032f, +1.3668648f, +0.1684506f, +0.0301248f, +0.1299383f, +0.0381322f,
    -0.0907996f, +0.0168387f, -0.0872586f, +0.0107093f, -0.0450576f, -0.0375838f, +0.5876376f, -0.0978095f,
    -0.2927226f, +0.8305996f, +0.0812898f, +0.3257229f, -0.3733401f, +0.0125896f, -0.0452619f, -0.1149027f,
    -0.4230357f, +0.1407499f, -0.1171497f, +0.0035176f, -0.0142232f, -0.1904221f, -0.6018654f, +0.2052058f,
    -0.6172961f, +0.4339791f, -0.2809425f, +0.2109162f, +0.2254805f, -0.2799616f, +0.1209987f, +0.0310065f,
    -0.4713478f, -0.0532343f, +0.0377609f, -0.0191953f, +0.0666795f, +0.0846860f, -0.2230149f, -0.1403457f,
    +0.0856276f, +0.6602122f, -0.0667505f, +0.0038218f, +0.1847617f, -0.2372400f, +0.3872578f, -0.2329734f,
    +0.1341790f, +0.5207679f, -0.1900352f, +0.1937806f, +0.3621062f, -0.0013901f, -0.0023662f, -0.0037396f,
    -0.0912009f, -0.3462823f, +0.3040602f, -0.2730788f, +0.0471933f, +0.1884576f, +0.0926656f, -0.3387641f,
    -0.2425119f, -0.0516312f, -0.0427486f, +0.0381703f, -0.0116805f, -0.1140973f, +0.3364578f, -0.2087932f,
    +0.1038141f, -0.3918632f, +0.0387668f, +0.1867811f, +0.2076748f, -0.0453922f, -0.1307507f, +0.0225681f,
    +0.2213995f, +0.6929010f, -0.1127080f, +0.0173439f, -0.0592591f, +0.1386419f, +0.2489505f, -0.2147867f,
    +0.4133347f, +0.7147716f, -0.0011762f, -0.1863320f, +0.3462462f, +0.3021426f, +0.1505801f, +0.0058114f,
    -0.0552387f, +0.6735578f, -0.2869741f, -0.1097042f, -0.3334838f, -0.1167376f, +0.1820230f, +0.1548076f,
    +0.2246230f, -0.1357215f, -0.0759469f, -0.7029741f, +0.0772895f, +0.2468753f, +0.1948633f, -0.1139744f,
    +0.0027836f, +0.3721685f, -0.0389559f, +0.0076028f, +0.0189692f, -0.2968335f, +0.3991984f, -0.2988816f,
    -0.2829263f, +0.3377103f, -0.1715226f, +0.1084709f, +0.0343665f, -0.0724439f, -0.0800811f, -0.2903394f,
    -0.1942666f, -0.1098021f, +0.0381374f, -0.0070301f, -0.0684641f, -0.0418253f, +0.1948253f, -0.0237991f,
    -0.2394255f, +0.4721752f, +0.3667928f, -0.2423447f, +0.1483208f, +0.1276642f, +0.0023905f, +0.0204416f,
    +0.4921665f, +0.1864068f, -0.1032031f, +0.0135714f, +0.2523783f, -0.0621562f, -0.1659133f, -0.3327638f,
    +0.1857567f, -0.1050991f, +0.0237763f, -0.0505244f, -0.1166798f, +0.1342874f, +0.0968566f, +0.0892928f,
    +0.1471172f, +1.1502901f, -0.0112705f, -0.0171003f, -0.0400154f, -0.1437882f, +0.1723766f, -0.2795380f,
    +0.2501377f, -0.2520536f, -0.4541079f, -0.8374346f, -0.0344475f, +0.0341434f, +0.0939417f, -0.0476766f,
    +0.0826586f, -0.0352202f, -0.0113295f, +0.0028486f, -0.0026485f, -0.1284569f, -0.0199153f, -0.1968084f,
    +0.3194223f, -0.0773985f, +0.3442853f, +0.8951636f, +0.0390164f, -0.0435684f, -0.0611784f, -0.0208206f,
    -0.2318903f, -0.0169150f, -0.0756390f, -0.0434333f, +0.0060237f, +0.0132298f, +0.0062980f, +0.1269414f,
    -0.4910032f, +0.1337459f, -0.5303040f, -0.1064121f, +0.0449656f, -0.0756322f, -0.1179237f, +0.0447681f,
    +0.0482593f, -0.0807789f, +0.2380002f, -0.1451426f, -0.1195542f, -0.1198916f, +0.2012694f, +0.0901678f,
    +0.2255215f, -0.2866781f, +0.4837773f, +0.2798309f, +0.9634589f, +0.4752971f, +0.1608060f, +0.3135720f,
    +0.3257511f, +0.1512501f, +0.1200204f, +0.6330418f, +0.8913069f, +0.5293118f, -0.0395039f, -0.1906027f,
    +0.0488549f, -0.1132029f, -0.1236248f, +0.2223146f, -0.3409715f, -0.0486642f, -0.0509410f, +0.1978759f,
    +0.1853724f, +0.4183725f, -0.2158304f, +0.5912343f, -0.1142648f, +0.2656261f, +0.0309327f, -0.2942409f,
    +0.1350523f, -0.1681615f, +0.5049849f, +0.2481678f, +0.3304067f, +0.1446659f, +0.5540622f, +0.0807535f,
    +0.0573049f, +0.0593472f, +0.0442041f, +0.2002195f, -0.0745271f, +0.1948573f, +1.5319155f, +0.0501578f,
    -0.0015622f, +0.2694961f, -0.7076787f, +0.1263252f, -0.2920960f, -0.6255258f, +0.0988175f, +0.0336217f,
    +0.1256882f, +0.5123892f, +0.5751804f, -0.1301457f, -0.4129937f, -0.5923793f, +0.3226410f, +0.5474699f,
    +0.0455123f, -0.1145478f, +0.1714049f, -0.1341238f, -0.1379683f, +0.3052277f, -0.8364419f, -0.2762734f,
    +0.6877187f, +0.2075292f, -0.0496175f, -0.1270675f, -0.6825968f, -0.0123297f, -0.1165614f, +0.1767072f,
    +0.1104371f, +0.4664422f, -0.1689773f, +0.1886007f, -0.4592482f, -0.5715874f, -0.0524785f, -0.0195276f,
    +0.2813179f, +0.0245864f, +0.2075538f, -0.0289730f, +0.2073303f, +0.1101877f, +0.1168029f, +0.3021762f,
    -0.3545831f, -0.6913102f, +0.1843739f, -0.2033370f, -0.0211030f, +0.2507362f, +0.6715090f, -0.4796348f,
    -0.1095784f, -0.4223212f, -0.2131295f, -0.1548342f, +0.1003462f, -0.3236253f, +0.3291438f, +0.5195681f,
    +0.1421483f, +0.2610438f, +0.2632883f, +0.5333445f, +0.2781192f, +0.2631104f, +0.3099648f, -0.3479366f,
    -0.0314388f, -0.1424689f, -0.3067684f, -0.2333862f, -0.1912334f,
};

static void
fq_nn_eval(const float g_in[10], const float x_band[22][12], int nb, float stereo_t_env, float sc,
           float *dw_db_out, float *dm_db_out, float *dk_db_out, float *dfr_db_out,
           float *dsd_db_out, float *dp_lo_out, float *dp_hi_out)
{
    const float *p = fq_nn_w;
    const float *Wg1 = p; p += 100;  /* 10 x 10 */
    const float *bg1 = p; p += 10;
    const float *Wg2 = p; p += 40;   /* 4 x 10 */
    const float *bg2 = p; p += 4;
    const float *Wb1 = p; p += 256;  /* 16 x 16 */
    const float *bb1 = p; p += 16;
    const float *Wcv = p; p += 48;   /* 16 x 3 depthwise 1D Bark conv */
    const float *Wb2 = p; p += 48;   /* 3 x 16 */
    const float *bb2 = p; p += 3;
    const float *Wfr = p; p += 4;
    float const  bfr = *p++;
    const float *Wsd = p; p += 8;    /* ctx[4], zn, stereo_t_env, s2m, ath_m */
    float const  bsd = *p++;
    const float *Wpp = p; p += 8;    /* 2 x 4 -> dp_lo, dp_hi */
    const float *bpp = p; p += 2;
    float   hg[10], ctx[4], hb_raw[22][16];
    int     i, j, b;
    int const nbc = Min(nb, 22);

    for (i = 0; i < 10; i++) {
        float   s = bg1[i];
        const float *row = Wg1 + i * 10;
        for (j = 0; j < 10; j++) s += row[j] * g_in[j];
        hg[i] = tanhf(s);
    }
    for (i = 0; i < 4; i++) {
        float   s = bg2[i];
        const float *row = Wg2 + i * 10;
        for (j = 0; j < 10; j++) s += row[j] * hg[j];
        ctx[i] = tanhf(s);
    }
    {
        float   s = bfr;
        for (j = 0; j < 4; j++) s += Wfr[j] * ctx[j];
        *dfr_db_out = 4.0f * sc * tanhf(s);
    }
    if (dp_lo_out && dp_hi_out) {
        float   s0 = bpp[0], s1 = bpp[1];
        for (j = 0; j < 4; j++) { s0 += Wpp[j] * ctx[j]; s1 += Wpp[4 + j] * ctx[j]; }
        *dp_lo_out = 0.15f * sc * tanhf(s0);
        *dp_hi_out = 0.20f * sc * tanhf(s1);
    }
    for (b = 0; b < nbc; b++) {
        float   xin[16];
        for (j = 0; j < 12; j++) xin[j] = x_band[b][j];
        for (j = 0; j < 4; j++) xin[12 + j] = ctx[j];
        for (i = 0; i < 16; i++) {
            float   s = bb1[i];
            const float *row = Wb1 + i * 16;
            for (j = 0; j < 16; j++) s += row[j] * xin[j];
            hb_raw[b][i] = tanhf(s);
        }
    }
    for (b = 0; b < nbc; b++) {
        int const bm = (b > 0) ? (b - 1) : 0;
        int const bp = (b + 1 < nbc) ? (b + 1) : (nbc - 1);
        float   hc[16], o[3];
        for (i = 0; i < 16; i++) {
            const float *kc = Wcv + i * 3;
            hc[i] = tanhf(hb_raw[b][i] + kc[0] * hb_raw[bm][i] + kc[1] * hb_raw[b][i] + kc[2] * hb_raw[bp][i]);
        }
        for (i = 0; i < 3; i++) {
            float   s = bb2[i];
            const float *row = Wb2 + i * 16;
            for (j = 0; j < 16; j++) s += row[j] * hc[j];
            o[i] = tanhf(s);
        }
        dw_db_out[b] = 6.0f * sc * o[0];
        dm_db_out[b] = 4.0f * sc * o[1];
        dk_db_out[b] = 5.0f * sc * o[2];
        if (dsd_db_out) {
            float   ss = bsd + Wsd[4] * x_band[b][0] + Wsd[5] * stereo_t_env
                             + Wsd[6] * x_band[b][9] + Wsd[7] * x_band[b][8];
            for (j = 0; j < 4; j++) ss += Wsd[j] * ctx[j];
            dsd_db_out[b] = 10.0f * sc * tanhf(ss);
        }
    }
}

/* what the masking model needs to know of the bands of one block type */
typedef struct {
    int     ready, nb, nsf;
    float   zb[SFBMAX];      /* center frequency in Bark */
    float   wz[SFBMAX];      /* width in Bark */
    float   w_band[SFBMAX];  /* lowpass-clipped tilted band weight for fq_build */
    float   kap_mul[SFBMAX]; /* per-band hole-penalty multiplier (default 1.0) */
    float   dp_lo, dp_hi;    /* per-granule dynamic p_lo / p_hi offsets from fq_nn_eval */
    int     n_eff[SFBMAX];   /* effective line count for hole penalty */
    float   hf[SFBMAX];      /* factor on the threshold from the hf_offset option */
    float   sthf[SFBMAX];    /* 0..1 Bark ramp 21.4..24.2 (~8.3..15.5 kHz) for hf_rolloff/stereo_hf */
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
    float   stereo_env;      /* smooth ~1s IIR envelope of ms_ener_ratio (-1 = uninitialized) */
    float   prev_en[2][SFBMAX]; /* previous granule band energies for temporal features / hysteresis */
    int     prev_en_ok[2];
    unsigned char prev_coded[2][22]; /* whether band was coded nonzero in previous written granule */
    int     prev_coded_ok;
    float   rdoq_b_ratio;    /* running EMA of (rdoq bits / raw bits) for curve calibration */
    float   est_b_ratio;     /* running EMA of (rdoq bits / est bits) for search-only Stage 1 */
    float   rdoq_D_ratio;    /* running EMA of (rdoq D / raw D) for fast coarse search */
    float   proxy_b_ratio, proxy_D_ratio; /* running EMAs for pure-proxy lookahead curve calibration */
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

/* Division-free inline IEEE-754 log2/exp2/pow (max rel error < 1e-5 across [1e-10, 1e10]) */
static inline __attribute__((always_inline)) float
fq_fast_log2f(float x)
{
    uint32_t u, u2, m_bits;
    int32_t e;
    float   m, f, f2, p0, p1, p2;
    memcpy(&u, &x, sizeof(u));
    u2 = u + 0x004afb0du;
    e = (int32_t) (u2 >> 23) - 127;
    m_bits = (u2 & 0x007fffffu) + 0x3f3504f3u;
    memcpy(&m, &m_bits, sizeof(m));
    f = m - 1.0f;
    f2 = f * f;
    /* Degree-6 minimax polynomial for log2(1+f)/f on [sqrt(0.5)-1, sqrt(2)-1], max err 3.8e-6 */
    p0 = 1.44270180f + f * -0.72120847f;
    p1 = 0.47979388f + f * -0.36641326f;
    p2 = 0.31840712f + f * -0.20685812f;
    return (float) e + f * (p0 + f2 * (p1 + f2 * p2));
}

static inline __attribute__((always_inline)) float
fq_fast_exp2f(float x)
{
    int32_t xi;
    float   xc, f, f2, p, scale;
    uint32_t scale_bits;
    if (x < -126.0f)
        return 0.0f;
    xc = x > 127.0f ? 127.0f : x;
    xi = (int32_t) (xc + 126.0f) - 126;
    f = xc - (float) xi;
    f2 = f * f;
    /* Degree-4 Chebyshev minimax for 2^f on [0, 1], max rel err 3.5e-6 */
    p = (1.00000349f + f * 0.69297292f) + f2 * ((0.24160436f + f * 0.05174500f) + f2 * 0.01367031f);
    scale_bits = (uint32_t) (xi + 127) << 23;
    memcpy(&scale, &scale_bits, sizeof(scale));
    return p * scale;
}

static inline __attribute__((always_inline)) float
fq_fast_powf(float x, float p)
{
    if (x <= 0.0f)
        return 0.0f;
    return fq_fast_exp2f(p * fq_fast_log2f(x));
}

/* Division-free band distortion: wxa * (noise * inv_xmin) ^ pe */
static inline __attribute__((always_inline)) float
fq_dist_fast(float p, float p_hi, float wxa, float noise, float inv_xmin)
{
    float   x, pe;
    if (noise <= 0.0f)
        return 0.0f;
    x = noise * inv_xmin;
    pe = (p_hi > 0.0f && x > 1.0f) ? p_hi : p;
    return wxa * ((pe == 1.0f) ? x : fq_fast_powf(x, pe));
}

/* Division-free hole penalty with exact saturation early-out (eq <= en * hole_floor -> kn) */
static inline __attribute__((always_inline)) float
fq_hole_pen_fast(float kn, float hole_p, float hole_scale, float hole_floor, float eq, float en, float inv_en)
{
    float   v;
    if (eq >= en)
        return 0.0f;
    if (eq <= en * hole_floor)
        return kn;
    v = -hole_scale * fq_fast_log2f(eq * inv_en);
    if (v >= 1.0f)
        return kn;
    if (hole_p != 1.0f) {
        if (hole_p == 1.5f)
            v = v * sqrtf(v);
        else if (hole_p == 2.0f)
            v = v * v;
        else
            v = fq_fast_powf(v, hole_p);
    }
    return kn * v;
}

#ifdef FQ_NEON
/* 4-wide pure-NEON IEEE-754 log2/exp2 (zero FPR<->GPR crossings, identical 3.8e-6 precision) */
static inline __attribute__((always_inline)) float32x4_t
fq_fast_log2f_v4(float32x4_t x)
{
    uint32x4_t const u = vreinterpretq_u32_f32(x);
    uint32x4_t const u2 = vaddq_u32(u, vdupq_n_u32(0x004afb0du));
    int32x4_t const e = vsubq_s32(vreinterpretq_s32_u32(vshrq_n_u32(u2, 23)), vdupq_n_s32(127));
    uint32x4_t const m_bits = vaddq_u32(vandq_u32(u2, vdupq_n_u32(0x007fffffu)), vdupq_n_u32(0x3f3504f3u));
    float32x4_t const f = vsubq_f32(vreinterpretq_f32_u32(m_bits), vdupq_n_f32(1.0f));
    float32x4_t const f2 = vmulq_f32(f, f);
    float32x4_t const p0 = vfmaq_f32(vdupq_n_f32(1.44270180f), f, vdupq_n_f32(-0.72120847f));
    float32x4_t const p1 = vfmaq_f32(vdupq_n_f32(0.47979388f), f, vdupq_n_f32(-0.36641326f));
    float32x4_t const p2 = vfmaq_f32(vdupq_n_f32(0.31840712f), f, vdupq_n_f32(-0.20685812f));
    return vfmaq_f32(vcvtq_f32_s32(e), f, vfmaq_f32(p0, f2, vfmaq_f32(p1, f2, p2)));
}

static inline __attribute__((always_inline)) float32x4_t
fq_fast_exp2f_v4(float32x4_t x)
{
    uint32x4_t const under = vcltq_f32(x, vdupq_n_f32(-126.0f));
    float32x4_t const xc = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-126.0f)), vdupq_n_f32(127.0f));
    int32x4_t const xi = vsubq_s32(vcvtq_s32_f32(vaddq_f32(xc, vdupq_n_f32(126.0f))), vdupq_n_s32(126));
    float32x4_t const f = vsubq_f32(xc, vcvtq_f32_s32(xi));
    float32x4_t const f2 = vmulq_f32(f, f);
    float32x4_t const c0 = vfmaq_f32(vdupq_n_f32(1.00000349f), f, vdupq_n_f32(0.69297292f));
    float32x4_t const c1 = vfmaq_f32(vdupq_n_f32(0.24160436f), f, vdupq_n_f32(0.05174500f));
    float32x4_t const p = vfmaq_f32(c0, f2, vfmaq_f32(c1, f2, vdupq_n_f32(0.01367031f)));
    uint32x4_t const sbits = vshlq_n_u32(vreinterpretq_u32_s32(vaddq_s32(xi, vdupq_n_s32(127))), 23);
    float32x4_t const res = vmulq_f32(p, vreinterpretq_f32_u32(sbits));
    return vbslq_f32(under, vdupq_n_f32(0.0f), res);
}

/* Batch 4-wide NEON dist + hole_pen for cnt contiguous entries (caller arrays must have >= cnt+3 padding) */
static inline void
fq_batch_dist_pen(int cnt, const float *n_in, const float *eq_in,
                  float p_base, float p_hi_u, float wxa, float inv_xmin,
                  int has_pen, float kn_b, float hole_p, float h_scale, float h_floor,
                  float en, float inv_en, float *d_out, float *p_out)
{
    int     j;
    float32x4_t const vzero = vdupq_n_f32(0.0f);
    float32x4_t const vone = vdupq_n_f32(1.0f);
    float32x4_t const veps = vdupq_n_f32(1e-30f);
    float32x4_t const vinv_xmin = vdupq_n_f32(inv_xmin);
    float32x4_t const vwxa = vdupq_n_f32(wxa);
    float32x4_t const vp_base = vdupq_n_f32(p_base);
    float32x4_t const vp_hi = vdupq_n_f32(p_hi_u);
    int const lin_d = (p_base == 1.0f && p_hi_u <= 0.0f);
    int const has_phi = (p_hi_u > 0.0f);

    if (has_pen) {
        float32x4_t const ven = vdupq_n_f32(en);
        float32x4_t const vinv_en = vdupq_n_f32(inv_en);
        float32x4_t const vfloor_en = vdupq_n_f32(en * h_floor);
        float32x4_t const vneg_hscale = vdupq_n_f32(-h_scale);
        float32x4_t const vkn = vdupq_n_f32(kn_b);
        float32x4_t const vhp = vdupq_n_f32(hole_p);
        for (j = 0; j < cnt; j += 4) {
            float32x4_t const vn = vld1q_f32(n_in + j);
            float32x4_t const vx = vmulq_f32(vn, vinv_xmin);
            uint32x4_t const m_pos = vcgtq_f32(vn, vzero);
            float32x4_t vd;
            if (lin_d)
                vd = vmulq_f32(vwxa, vx);
            else {
                float32x4_t const vpe = has_phi ? vbslq_f32(vcgtq_f32(vx, vone), vp_hi, vp_base) : vp_base;
                vd = vmulq_f32(vwxa, fq_fast_exp2f_v4(vmulq_f32(vpe, fq_fast_log2f_v4(vmaxq_f32(vx, veps)))));
            }
            vst1q_f32(d_out + j, vbslq_f32(m_pos, vd, vzero));
            {
                float32x4_t const veq = vld1q_f32(eq_in + j);
                uint32x4_t const m_zero = vcgeq_f32(veq, ven);
                uint32x4_t const m_sat = vcleq_f32(veq, vfloor_en);
                float32x4_t const vratio = vmaxq_f32(vmulq_f32(veq, vinv_en), veps);
                float32x4_t vv = vminq_f32(vmaxq_f32(vmulq_f32(vneg_hscale, fq_fast_log2f_v4(vratio)), vzero), vone);
                if (hole_p == 1.5f) {
#ifdef __aarch64__
                    vv = vmulq_f32(vv, vsqrtq_f32(vv));
#else
                    vv = fq_fast_exp2f_v4(vmulq_f32(vhp, fq_fast_log2f_v4(vmaxq_f32(vv, veps))));
#endif
                }
                else if (hole_p == 2.0f)
                    vv = vmulq_f32(vv, vv);
                else if (hole_p != 1.0f)
                    vv = fq_fast_exp2f_v4(vmulq_f32(vhp, fq_fast_log2f_v4(vmaxq_f32(vv, veps))));
                {
                    float32x4_t vpen = vmulq_f32(vkn, vv);
                    vpen = vbslq_f32(m_sat, vkn, vpen);
                    vpen = vbslq_f32(m_zero, vzero, vpen);
                    vst1q_f32(p_out + j, vpen);
                }
            }
        }
    }
    else {
        for (j = 0; j < cnt; j += 4) {
            float32x4_t const vn = vld1q_f32(n_in + j);
            float32x4_t const vx = vmulq_f32(vn, vinv_xmin);
            uint32x4_t const m_pos = vcgtq_f32(vn, vzero);
            float32x4_t vd;
            if (lin_d)
                vd = vmulq_f32(vwxa, vx);
            else {
                float32x4_t const vpe = has_phi ? vbslq_f32(vcgtq_f32(vx, vone), vp_hi, vp_base) : vp_base;
                vd = vmulq_f32(vwxa, fq_fast_exp2f_v4(vmulq_f32(vpe, fq_fast_log2f_v4(vmaxq_f32(vx, veps)))));
            }
            vst1q_f32(d_out + j, vbslq_f32(m_pos, vd, vzero));
            vst1q_f32(p_out + j, vzero);
        }
    }
}
#else
static inline void
fq_batch_dist_pen(int cnt, const float *n_in, const float *eq_in,
                  float p_base, float p_hi_u, float wxa, float inv_xmin,
                  int has_pen, float kn_b, float hole_p, float h_scale, float h_floor,
                  float en, float inv_en, float *d_out, float *p_out)
{
    int     j;
    for (j = 0; j < cnt; j++) {
        d_out[j] = fq_dist_fast(p_base, p_hi_u, wxa, n_in[j], inv_xmin);
        p_out[j] = has_pen ? fq_hole_pen_fast(kn_b, hole_p, h_scale, h_floor, eq_in[j], en, inv_en) : 0.0f;
    }
}
#endif

/* distortion of a band with the given noise and masking threshold:
   (noise / xmin) ^ p, weighted by xmin ^ alpha */
static inline float
fq_dist_hi(const flame_params_t * fp, float p_hi, float noise, float xmin, float xmin_alpha)
{
    float   x, pe, d;
    if (noise <= 0.0f)
        return 0.0f;
    x = noise / xmin;
    pe = (p_hi > 0.0f && x > 1.0f) ? p_hi : fp->p;
    d = (pe == 1.0f) ? x : fq_fast_powf(x, pe);
    if (fp->alpha != 0.0f)
        d *= xmin_alpha;
    return d;
}

/* penalty, in bits, for a band of n lines whose quantized energy is eq instead of en */
static inline float
fq_hole_pen_k(const flame_params_t * fp, float kappa, float eq, float en, float xmin, int n)
{
    float   v;
    if (kappa <= 0 || n <= 0 || en <= xmin || eq >= en)
        return 0;
    if (eq <= en * 1e-3f)
        v = 1;
    else {
        v = (3.0102999566f / fp->hole_db) * fq_fast_log2f(en / eq);
        if (v > 1)
            v = 1;
    }
    if (fp->hole_p != 1.0f)
        v = fq_fast_powf(v, fp->hole_p);
    return kappa * n * v;
}

static inline float
fq_hole_pen(const flame_params_t * fp, float eq, float en, float xmin, int n)
{
    return fq_hole_pen_k(fp, fp->kappa, eq, en, xmin, n);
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

/* Fused quantize + noise + quantized energy for a band known not to overflow (v0).
   When mx_x = mxp * istep < 4.0, uses pure 4-wide NEON threshold comparisons with
   ZERO adj43/pow43 table lookups and ZERO SIMD<->GPR lane crossings (~70% of steps). */
static inline int
fq_quant_noise_fits(const FLOAT * restrict xp, const float * restrict ax, int n, int s, float mxp,
                    int * restrict ix, float *noise_out, float *eq_out)
{
    float const istep = fq_istep[s + FQ_SOFF];
    float const step = fq_step[s + FQ_SOFF];
    int     i = 0, mx = 0;
    float   noise0 = 0.0f, noise1 = 0.0f, eq0 = 0.0f, eq1 = 0.0f;
#ifdef FQ_NEON
    float const mx_x = mxp * istep;
    if (mx_x < 4.0f) {
        float32x4_t const vistep = vdupq_n_f32(istep);
        float32x4_t const vzero = vdupq_n_f32(0.0f);
        float32x4_t const vt0 = vdupq_n_f32(fq_qthr[0]);
        float32x4_t const vs1 = vdupq_n_f32(step);
        float32x4_t vnoise = vzero, vnoise1 = vzero, veq = vzero, veq1 = vzero;
        int32x4_t vmx = vdupq_n_s32(0), vmx1 = vdupq_n_s32(0);
        if (mx_x < 1.0f) {
            float32x4_t const vth_xp = vdupq_n_f32(fq_qthr[0] * fq_step34[s + FQ_SOFF]);
            for (; i + 8 <= n; i += 8) {
                uint32x4_t const m1a = vcgeq_f32(vld1q_f32(xp + i), vth_xp);
                uint32x4_t const m1b = vcgeq_f32(vld1q_f32(xp + i + 4), vth_xp);
                int32x4_t const q4a = vnegq_s32(vreinterpretq_s32_u32(m1a));
                int32x4_t const q4b = vnegq_s32(vreinterpretq_s32_u32(m1b));
                float32x4_t const qv4a = vbslq_f32(m1a, vs1, vzero);
                float32x4_t const qv4b = vbslq_f32(m1b, vs1, vzero);
                float32x4_t const err4a = vsubq_f32(vld1q_f32(ax + i), qv4a);
                float32x4_t const err4b = vsubq_f32(vld1q_f32(ax + i + 4), qv4b);
                vst1q_s32(ix + i, q4a);
                vst1q_s32(ix + i + 4, q4b);
                vmx = vmaxq_s32(vmx, q4a);
                vmx1 = vmaxq_s32(vmx1, q4b);
                vnoise = vfmaq_f32(vnoise, err4a, err4a);
                vnoise1 = vfmaq_f32(vnoise1, err4b, err4b);
                veq = vfmaq_f32(veq, qv4a, qv4a);
                veq1 = vfmaq_f32(veq1, qv4b, qv4b);
            }
            for (; i + 4 <= n; i += 4) {
                uint32x4_t const m1 = vcgeq_f32(vld1q_f32(xp + i), vth_xp);
                int32x4_t const q4 = vnegq_s32(vreinterpretq_s32_u32(m1));
                float32x4_t const qv4 = vbslq_f32(m1, vs1, vzero);
                float32x4_t const err4 = vsubq_f32(vld1q_f32(ax + i), qv4);
                vst1q_s32(ix + i, q4);
                vmx = vmaxq_s32(vmx, q4);
                vnoise = vfmaq_f32(vnoise, err4, err4);
                veq = vfmaq_f32(veq, qv4, qv4);
            }
        }
        else if (mx_x < 2.0f) {
            float32x4_t const vt1 = vdupq_n_f32(fq_qthr[1]);
            float32x4_t const vs2 = vdupq_n_f32(step * pow43[2]);
            for (; i + 8 <= n; i += 8) {
                float32x4_t const x4a = vmulq_f32(vld1q_f32(xp + i), vistep);
                float32x4_t const x4b = vmulq_f32(vld1q_f32(xp + i + 4), vistep);
                uint32x4_t const m1a = vcgeq_f32(x4a, vt0), m2a = vcgeq_f32(x4a, vt1);
                uint32x4_t const m1b = vcgeq_f32(x4b, vt0), m2b = vcgeq_f32(x4b, vt1);
                int32x4_t const q4a = vnegq_s32(vaddq_s32(vreinterpretq_s32_u32(m1a), vreinterpretq_s32_u32(m2a)));
                int32x4_t const q4b = vnegq_s32(vaddq_s32(vreinterpretq_s32_u32(m1b), vreinterpretq_s32_u32(m2b)));
                float32x4_t const qv4a = vbslq_f32(m2a, vs2, vbslq_f32(m1a, vs1, vzero));
                float32x4_t const qv4b = vbslq_f32(m2b, vs2, vbslq_f32(m1b, vs1, vzero));
                float32x4_t const err4a = vsubq_f32(vld1q_f32(ax + i), qv4a);
                float32x4_t const err4b = vsubq_f32(vld1q_f32(ax + i + 4), qv4b);
                vst1q_s32(ix + i, q4a);
                vst1q_s32(ix + i + 4, q4b);
                vmx = vmaxq_s32(vmx, q4a);
                vmx1 = vmaxq_s32(vmx1, q4b);
                vnoise = vfmaq_f32(vnoise, err4a, err4a);
                vnoise1 = vfmaq_f32(vnoise1, err4b, err4b);
                veq = vfmaq_f32(veq, qv4a, qv4a);
                veq1 = vfmaq_f32(veq1, qv4b, qv4b);
            }
            for (; i + 4 <= n; i += 4) {
                float32x4_t const x4 = vmulq_f32(vld1q_f32(xp + i), vistep);
                uint32x4_t const m1 = vcgeq_f32(x4, vt0);
                uint32x4_t const m2 = vcgeq_f32(x4, vt1);
                int32x4_t const q4 = vnegq_s32(vaddq_s32(vreinterpretq_s32_u32(m1), vreinterpretq_s32_u32(m2)));
                float32x4_t const qv4 = vbslq_f32(m2, vs2, vbslq_f32(m1, vs1, vzero));
                float32x4_t const err4 = vsubq_f32(vld1q_f32(ax + i), qv4);
                vst1q_s32(ix + i, q4);
                vmx = vmaxq_s32(vmx, q4);
                vnoise = vfmaq_f32(vnoise, err4, err4);
                veq = vfmaq_f32(veq, qv4, qv4);
            }
        }
        else {
            float32x4_t const vt1 = vdupq_n_f32(fq_qthr[1]);
            float32x4_t const vt2 = vdupq_n_f32(fq_qthr[2]);
            float32x4_t const vt3 = vdupq_n_f32(fq_qthr[3]);
            float32x4_t const vs2 = vdupq_n_f32(step * pow43[2]);
            float32x4_t const vs3 = vdupq_n_f32(step * pow43[3]);
            float32x4_t const vs4 = vdupq_n_f32(step * pow43[4]);
            for (; i + 8 <= n; i += 8) {
                float32x4_t const x4a = vmulq_f32(vld1q_f32(xp + i), vistep);
                float32x4_t const x4b = vmulq_f32(vld1q_f32(xp + i + 4), vistep);
                uint32x4_t const m1a = vcgeq_f32(x4a, vt0), m2a = vcgeq_f32(x4a, vt1);
                uint32x4_t const m3a = vcgeq_f32(x4a, vt2), m4a = vcgeq_f32(x4a, vt3);
                uint32x4_t const m1b = vcgeq_f32(x4b, vt0), m2b = vcgeq_f32(x4b, vt1);
                uint32x4_t const m3b = vcgeq_f32(x4b, vt2), m4b = vcgeq_f32(x4b, vt3);
                int32x4_t const q4a = vnegq_s32(vaddq_s32(
                    vaddq_s32(vreinterpretq_s32_u32(m1a), vreinterpretq_s32_u32(m2a)),
                    vaddq_s32(vreinterpretq_s32_u32(m3a), vreinterpretq_s32_u32(m4a))));
                int32x4_t const q4b = vnegq_s32(vaddq_s32(
                    vaddq_s32(vreinterpretq_s32_u32(m1b), vreinterpretq_s32_u32(m2b)),
                    vaddq_s32(vreinterpretq_s32_u32(m3b), vreinterpretq_s32_u32(m4b))));
                float32x4_t qv4a = vbslq_f32(m4a, vs4, vbslq_f32(m3a, vs3, vbslq_f32(m2a, vs2, vbslq_f32(m1a, vs1, vzero))));
                float32x4_t qv4b = vbslq_f32(m4b, vs4, vbslq_f32(m3b, vs3, vbslq_f32(m2b, vs2, vbslq_f32(m1b, vs1, vzero))));
                float32x4_t const err4a = vsubq_f32(vld1q_f32(ax + i), qv4a);
                float32x4_t const err4b = vsubq_f32(vld1q_f32(ax + i + 4), qv4b);
                vst1q_s32(ix + i, q4a);
                vst1q_s32(ix + i + 4, q4b);
                vmx = vmaxq_s32(vmx, q4a);
                vmx1 = vmaxq_s32(vmx1, q4b);
                vnoise = vfmaq_f32(vnoise, err4a, err4a);
                vnoise1 = vfmaq_f32(vnoise1, err4b, err4b);
                veq = vfmaq_f32(veq, qv4a, qv4a);
                veq1 = vfmaq_f32(veq1, qv4b, qv4b);
            }
            for (; i + 4 <= n; i += 4) {
                float32x4_t const x4 = vmulq_f32(vld1q_f32(xp + i), vistep);
                uint32x4_t const m1 = vcgeq_f32(x4, vt0);
                uint32x4_t const m2 = vcgeq_f32(x4, vt1);
                uint32x4_t const m3 = vcgeq_f32(x4, vt2);
                uint32x4_t const m4 = vcgeq_f32(x4, vt3);
                int32x4_t const q4 = vnegq_s32(vaddq_s32(
                    vaddq_s32(vreinterpretq_s32_u32(m1), vreinterpretq_s32_u32(m2)),
                    vaddq_s32(vreinterpretq_s32_u32(m3), vreinterpretq_s32_u32(m4))));
                float32x4_t qv4 = vbslq_f32(m1, vs1, vzero);
                qv4 = vbslq_f32(m2, vs2, qv4);
                qv4 = vbslq_f32(m3, vs3, qv4);
                qv4 = vbslq_f32(m4, vs4, qv4);
                float32x4_t const err4 = vsubq_f32(vld1q_f32(ax + i), qv4);
                vst1q_s32(ix + i, q4);
                vmx = vmaxq_s32(vmx, q4);
                vnoise = vfmaq_f32(vnoise, err4, err4);
                veq = vfmaq_f32(veq, qv4, qv4);
            }
        }
        mx = vmaxvq_s32(vmaxq_s32(vmx, vmx1));
        noise0 = vaddvq_f32(vaddq_f32(vnoise, vnoise1));
        eq0 = vaddvq_f32(vaddq_f32(veq, veq1));
    }
#ifdef __aarch64__
    else if (mx_x < 15.0f) {
        static const uint8_t dup_idx[16] = { 0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12 };
        static const uint8_t add_idx[16] = { 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3 };
        uint8x16x4_t const t_adj = vld1q_u8_x4((const uint8_t *) adj43);
        uint8x16x4_t const t_pow = vld1q_u8_x4((const uint8_t *) pow43);
        uint8x16_t const vdup = vld1q_u8(dup_idx);
        uint8x16_t const vadd = vld1q_u8(add_idx);
        float32x4_t const vistep = vdupq_n_f32(istep);
        float32x4_t const vstep = vdupq_n_f32(step);
        float32x4_t vnoise = vdupq_n_f32(0.0f), vnoise1 = vdupq_n_f32(0.0f);
        float32x4_t veq = vdupq_n_f32(0.0f), veq1 = vdupq_n_f32(0.0f);
        uint32x4_t vmx = vdupq_n_u32(0), vmx1 = vdupq_n_u32(0);
        for (; i + 8 <= n; i += 8) {
            float32x4_t const x4a = vmulq_f32(vld1q_f32(xp + i), vistep);
            float32x4_t const x4b = vmulq_f32(vld1q_f32(xp + i + 4), vistep);
            uint32x4_t const q0a = vcvtq_u32_f32(x4a), q0b = vcvtq_u32_f32(x4b);
            uint8x16_t const bi0a = vorrq_u8(vqtbl1q_u8(vreinterpretq_u8_u32(vshlq_n_u32(q0a, 2)), vdup), vadd);
            uint8x16_t const bi0b = vorrq_u8(vqtbl1q_u8(vreinterpretq_u8_u32(vshlq_n_u32(q0b, 2)), vdup), vadd);
            float32x4_t const adj4a = vreinterpretq_f32_u8(vqtbl4q_u8(t_adj, bi0a));
            float32x4_t const adj4b = vreinterpretq_f32_u8(vqtbl4q_u8(t_adj, bi0b));
            uint32x4_t const qfa = vcvtq_u32_f32(vaddq_f32(x4a, adj4a));
            uint32x4_t const qfb = vcvtq_u32_f32(vaddq_f32(x4b, adj4b));
            uint8x16_t const bifa = vorrq_u8(vqtbl1q_u8(vreinterpretq_u8_u32(vshlq_n_u32(qfa, 2)), vdup), vadd);
            uint8x16_t const bifb = vorrq_u8(vqtbl1q_u8(vreinterpretq_u8_u32(vshlq_n_u32(qfb, 2)), vdup), vadd);
            float32x4_t const qv4a = vmulq_f32(vreinterpretq_f32_u8(vqtbl4q_u8(t_pow, bifa)), vstep);
            float32x4_t const qv4b = vmulq_f32(vreinterpretq_f32_u8(vqtbl4q_u8(t_pow, bifb)), vstep);
            float32x4_t const err4a = vsubq_f32(vld1q_f32(ax + i), qv4a);
            float32x4_t const err4b = vsubq_f32(vld1q_f32(ax + i + 4), qv4b);
            vst1q_s32(ix + i, vreinterpretq_s32_u32(qfa));
            vst1q_s32(ix + i + 4, vreinterpretq_s32_u32(qfb));
            vmx = vmaxq_u32(vmx, qfa);
            vmx1 = vmaxq_u32(vmx1, qfb);
            vnoise = vfmaq_f32(vnoise, err4a, err4a);
            vnoise1 = vfmaq_f32(vnoise1, err4b, err4b);
            veq = vfmaq_f32(veq, qv4a, qv4a);
            veq1 = vfmaq_f32(veq1, qv4b, qv4b);
        }
        for (; i + 4 <= n; i += 4) {
            float32x4_t const x4 = vmulq_f32(vld1q_f32(xp + i), vistep);
            uint32x4_t const q0 = vcvtq_u32_f32(x4);
            uint8x16_t const bi0 = vorrq_u8(vqtbl1q_u8(vreinterpretq_u8_u32(vshlq_n_u32(q0, 2)), vdup), vadd);
            float32x4_t const adj4 = vreinterpretq_f32_u8(vqtbl4q_u8(t_adj, bi0));
            uint32x4_t const qf = vcvtq_u32_f32(vaddq_f32(x4, adj4));
            uint8x16_t const bif = vorrq_u8(vqtbl1q_u8(vreinterpretq_u8_u32(vshlq_n_u32(qf, 2)), vdup), vadd);
            float32x4_t const qv4 = vmulq_f32(vreinterpretq_f32_u8(vqtbl4q_u8(t_pow, bif)), vstep);
            float32x4_t const err4 = vsubq_f32(vld1q_f32(ax + i), qv4);
            vst1q_s32(ix + i, vreinterpretq_s32_u32(qf));
            vmx = vmaxq_u32(vmx, qf);
            vnoise = vfmaq_f32(vnoise, err4, err4);
            veq = vfmaq_f32(veq, qv4, qv4);
        }
        mx = (int) vmaxvq_u32(vmaxq_u32(vmx, vmx1));
        noise0 = vaddvq_f32(vaddq_f32(vnoise, vnoise1));
        eq0 = vaddvq_f32(vaddq_f32(veq, veq1));
    }
#endif
#else
    (void) mxp;
#endif
    for (; i + 3 < n; i += 4) {
        float const x0 = xp[i] * istep, x1 = xp[i + 1] * istep;
        float const x2 = xp[i + 2] * istep, x3 = xp[i + 3] * istep;
        int const q0 = (int) (x0 + adj43[(int) x0]), q1 = (int) (x1 + adj43[(int) x1]);
        int const q2 = (int) (x2 + adj43[(int) x2]), q3 = (int) (x3 + adj43[(int) x3]);
        float const qv0 = pow43[q0] * step, qv1 = pow43[q1] * step;
        float const qv2 = pow43[q2] * step, qv3 = pow43[q3] * step;
        float const t0 = ax[i] - qv0, t1 = ax[i + 1] - qv1;
        float const t2 = ax[i + 2] - qv2, t3 = ax[i + 3] - qv3;
        ix[i] = q0; ix[i + 1] = q1; ix[i + 2] = q2; ix[i + 3] = q3;
        mx = q0 > mx ? q0 : mx; mx = q1 > mx ? q1 : mx;
        mx = q2 > mx ? q2 : mx; mx = q3 > mx ? q3 : mx;
        noise0 += t0 * t0 + t2 * t2;
        noise1 += t1 * t1 + t3 * t3;
        eq0 += qv0 * qv0 + qv2 * qv2;
        eq1 += qv1 * qv1 + qv3 * qv3;
    }
    for (; i + 1 < n; i += 2) {
        float const x0 = xp[i] * istep;
        float const x1 = xp[i + 1] * istep;
        int const q0 = (int) (x0 + adj43[(int) x0]);
        int const q1 = (int) (x1 + adj43[(int) x1]);
        float const qv0 = pow43[q0] * step;
        float const qv1 = pow43[q1] * step;
        float const t0 = ax[i] - qv0;
        float const t1 = ax[i + 1] - qv1;
        ix[i] = q0;
        ix[i + 1] = q1;
        mx = q0 > mx ? q0 : mx;
        mx = q1 > mx ? q1 : mx;
        noise0 += t0 * t0;
        noise1 += t1 * t1;
        eq0 += qv0 * qv0;
        eq1 += qv1 * qv1;
    }
    if (i < n) {
        float const x0 = xp[i] * istep;
        int const q0 = (int) (x0 + adj43[(int) x0]);
        float const qv0 = pow43[q0] * step;
        float const t0 = ax[i] - qv0;
        ix[i] = q0;
        mx = q0 > mx ? q0 : mx;
        noise0 += t0 * t0;
        eq0 += qv0 * qv0;
    }
    *noise_out = noise0 + noise1;
    *eq_out = eq0 + eq1;
    return mx;
}

/* Fused single dead-zone quantization + noise + eq (NEON fast path when mxp*istep < 4) */
static inline void
fq_quant_noise_one(const FLOAT * restrict xp, const float * restrict ax, int n, int s, float mxp, float rhoa,
                   const int * restrict ix0, int * restrict ixa, int *mxa, int *same_out,
                   float *noise_out, float *eq_out)
{
    float const istep = fq_istep[s + FQ_SOFF];
    float const step = fq_step[s + FQ_SOFF];
    int     i = 0, ma = 0, d0a = 0;
    float   noise0 = 0.0f, noise1 = 0.0f, eq0 = 0.0f, eq1 = 0.0f;
#ifdef FQ_NEON
    float const mx_x = mxp * istep;
    if (mx_x < 4.0f) {
        float32x4_t const vistep = vdupq_n_f32(istep);
        float32x4_t const vzero = vdupq_n_f32(0.0f);
        float32x4_t const vt0 = vdupq_n_f32(1.0f - rhoa * adj43[0]);
        float32x4_t const vs1 = vdupq_n_f32(step);
        float32x4_t vnoise = vzero, veq = vzero;
        int32x4_t vma = vdupq_n_s32(0);
        uint32x4_t vd0 = vdupq_n_u32(0);
        if (mx_x < 1.0f) {
            float32x4_t const vth = vdupq_n_f32((1.0f - rhoa * adj43[0]) * fq_step34[s + FQ_SOFF]);
            for (; i + 4 <= n; i += 4) {
                uint32x4_t const m1 = vcgeq_f32(vld1q_f32(xp + i), vth);
                int32x4_t const a4 = vnegq_s32(vreinterpretq_s32_u32(m1));
                float32x4_t const qv4 = vbslq_f32(m1, vs1, vzero);
                float32x4_t const err4 = vsubq_f32(vld1q_f32(ax + i), qv4);
                vst1q_s32(ixa + i, a4);
                vma = vmaxq_s32(vma, a4);
                vd0 = vorrq_u32(vd0, vreinterpretq_u32_s32(veorq_s32(a4, vld1q_s32(ix0 + i))));
                vnoise = vfmaq_f32(vnoise, err4, err4);
                veq = vfmaq_f32(veq, qv4, qv4);
            }
        }
        else if (mx_x < 2.0f) {
            float32x4_t const vt1 = vdupq_n_f32(2.0f - rhoa * adj43[1]);
            float32x4_t const vs2 = vdupq_n_f32(step * pow43[2]);
            for (; i + 4 <= n; i += 4) {
                float32x4_t const x4 = vmulq_f32(vld1q_f32(xp + i), vistep);
                uint32x4_t const m1 = vcgeq_f32(x4, vt0);
                uint32x4_t const m2 = vcgeq_f32(x4, vt1);
                int32x4_t const a4 = vnegq_s32(vaddq_s32(vreinterpretq_s32_u32(m1), vreinterpretq_s32_u32(m2)));
                float32x4_t const qv4 = vbslq_f32(m2, vs2, vbslq_f32(m1, vs1, vzero));
                float32x4_t const err4 = vsubq_f32(vld1q_f32(ax + i), qv4);
                vst1q_s32(ixa + i, a4);
                vma = vmaxq_s32(vma, a4);
                vd0 = vorrq_u32(vd0, vreinterpretq_u32_s32(veorq_s32(a4, vld1q_s32(ix0 + i))));
                vnoise = vfmaq_f32(vnoise, err4, err4);
                veq = vfmaq_f32(veq, qv4, qv4);
            }
        }
        else {
            float32x4_t const vt1 = vdupq_n_f32(2.0f - rhoa * adj43[1]);
            float32x4_t const vt2 = vdupq_n_f32(3.0f - rhoa * adj43[2]);
            float32x4_t const vt3 = vdupq_n_f32(4.0f - rhoa * adj43[3]);
            float32x4_t const vs2 = vdupq_n_f32(step * pow43[2]);
            float32x4_t const vs3 = vdupq_n_f32(step * pow43[3]);
            float32x4_t const vs4 = vdupq_n_f32(step * pow43[4]);
            for (; i + 4 <= n; i += 4) {
                float32x4_t const x4 = vmulq_f32(vld1q_f32(xp + i), vistep);
                uint32x4_t const m1 = vcgeq_f32(x4, vt0);
                uint32x4_t const m2 = vcgeq_f32(x4, vt1);
                uint32x4_t const m3 = vcgeq_f32(x4, vt2);
                uint32x4_t const m4 = vcgeq_f32(x4, vt3);
                int32x4_t const a4 = vnegq_s32(vaddq_s32(
                    vaddq_s32(vreinterpretq_s32_u32(m1), vreinterpretq_s32_u32(m2)),
                    vaddq_s32(vreinterpretq_s32_u32(m3), vreinterpretq_s32_u32(m4))));
                float32x4_t qv4 = vbslq_f32(m1, vs1, vzero);
                qv4 = vbslq_f32(m2, vs2, qv4);
                qv4 = vbslq_f32(m3, vs3, qv4);
                qv4 = vbslq_f32(m4, vs4, qv4);
                float32x4_t const err4 = vsubq_f32(vld1q_f32(ax + i), qv4);
                vst1q_s32(ixa + i, a4);
                vma = vmaxq_s32(vma, a4);
                vd0 = vorrq_u32(vd0, vreinterpretq_u32_s32(veorq_s32(a4, vld1q_s32(ix0 + i))));
                vnoise = vfmaq_f32(vnoise, err4, err4);
                veq = vfmaq_f32(veq, qv4, qv4);
            }
        }
        ma = vmaxvq_s32(vma);
        d0a = vmaxvq_u32(vd0) != 0;
        noise0 = vaddvq_f32(vnoise);
        eq0 = vaddvq_f32(veq);
    }
#else
    (void) mxp;
#endif
    for (; i + 1 < n; i += 2) {
        float const x0 = xp[i] * istep, x1 = xp[i + 1] * istep;
        int const a0 = (int) (x0 + rhoa * adj43[(int) x0]);
        int const a1 = (int) (x1 + rhoa * adj43[(int) x1]);
        float const qv0 = pow43[a0] * step, qv1 = pow43[a1] * step;
        float const t0 = ax[i] - qv0, t1 = ax[i + 1] - qv1;
        ixa[i] = a0; ixa[i + 1] = a1;
        ma = a0 > ma ? a0 : ma;
        ma = a1 > ma ? a1 : ma;
        d0a |= (a0 ^ ix0[i]) | (a1 ^ ix0[i + 1]);
        noise0 += t0 * t0; noise1 += t1 * t1;
        eq0 += qv0 * qv0; eq1 += qv1 * qv1;
    }
    if (i < n) {
        float const x0 = xp[i] * istep;
        int const a0 = (int) (x0 + rhoa * adj43[(int) x0]);
        float const qv0 = pow43[a0] * step;
        float const t0 = ax[i] - qv0;
        ixa[i] = a0;
        ma = a0 > ma ? a0 : ma;
        d0a |= a0 ^ ix0[i];
        noise0 += t0 * t0;
        eq0 += qv0 * qv0;
    }
    *mxa = ma;
    *same_out = !d0a;
    *noise_out = noise0 + noise1;
    *eq_out = eq0 + eq1;
}

/* Branchless dead-zone quantization for both rhoa and rhob (NEON fast path when mxp*istep < 4) */
static inline void
fq_quant_band_two(const FLOAT * restrict xp, int n, int s, float mxp, float rhoa, float rhob, const int * restrict ix0,
                  int * restrict ixa, int * restrict ixb, int *mxa, int *mxb, int *same)
{
    float const istep = fq_istep[s + FQ_SOFF];
    int     i = 0, ma = 0, mb = 0, d0a = 0, d0b = 0, dab = 0;
#ifdef FQ_NEON
    float const mx_x = mxp * istep;
    if (mx_x < 4.0f) {
        float32x4_t const vistep = vdupq_n_f32(istep);
        float32x4_t const va0 = vdupq_n_f32(1.0f - rhoa * adj43[0]);
        float32x4_t const vb0 = vdupq_n_f32(1.0f - rhob * adj43[0]);
        int32x4_t vma = vdupq_n_s32(0), vmb = vdupq_n_s32(0);
        uint32x4_t vd0a = vdupq_n_u32(0), vd0b = vdupq_n_u32(0), vdab = vdupq_n_u32(0);
        if (mx_x < 1.0f) {
            float32x4_t const vtha = vdupq_n_f32((1.0f - rhoa * adj43[0]) * fq_step34[s + FQ_SOFF]);
            float32x4_t const vthb = vdupq_n_f32((1.0f - rhob * adj43[0]) * fq_step34[s + FQ_SOFF]);
            for (; i + 4 <= n; i += 4) {
                float32x4_t const xp4 = vld1q_f32(xp + i);
                int32x4_t const q04 = vld1q_s32(ix0 + i);
                int32x4_t const a4 = vnegq_s32(vreinterpretq_s32_u32(vcgeq_f32(xp4, vtha)));
                int32x4_t const b4 = vnegq_s32(vreinterpretq_s32_u32(vcgeq_f32(xp4, vthb)));
                vst1q_s32(ixa + i, a4); vst1q_s32(ixb + i, b4);
                vma = vmaxq_s32(vma, a4); vmb = vmaxq_s32(vmb, b4);
                vd0a = vorrq_u32(vd0a, vreinterpretq_u32_s32(veorq_s32(a4, q04)));
                vd0b = vorrq_u32(vd0b, vreinterpretq_u32_s32(veorq_s32(b4, q04)));
                vdab = vorrq_u32(vdab, vreinterpretq_u32_s32(veorq_s32(a4, b4)));
            }
        }
        else if (mx_x < 2.0f) {
            float32x4_t const va1 = vdupq_n_f32(2.0f - rhoa * adj43[1]);
            float32x4_t const vb1 = vdupq_n_f32(2.0f - rhob * adj43[1]);
            for (; i + 4 <= n; i += 4) {
                float32x4_t const x4 = vmulq_f32(vld1q_f32(xp + i), vistep);
                int32x4_t const q04 = vld1q_s32(ix0 + i);
                int32x4_t const a4 = vnegq_s32(vaddq_s32(vreinterpretq_s32_u32(vcgeq_f32(x4, va0)), vreinterpretq_s32_u32(vcgeq_f32(x4, va1))));
                int32x4_t const b4 = vnegq_s32(vaddq_s32(vreinterpretq_s32_u32(vcgeq_f32(x4, vb0)), vreinterpretq_s32_u32(vcgeq_f32(x4, vb1))));
                vst1q_s32(ixa + i, a4); vst1q_s32(ixb + i, b4);
                vma = vmaxq_s32(vma, a4); vmb = vmaxq_s32(vmb, b4);
                vd0a = vorrq_u32(vd0a, vreinterpretq_u32_s32(veorq_s32(a4, q04)));
                vd0b = vorrq_u32(vd0b, vreinterpretq_u32_s32(veorq_s32(b4, q04)));
                vdab = vorrq_u32(vdab, vreinterpretq_u32_s32(veorq_s32(a4, b4)));
            }
        }
        else {
            float32x4_t const va1 = vdupq_n_f32(2.0f - rhoa * adj43[1]), va2 = vdupq_n_f32(3.0f - rhoa * adj43[2]), va3 = vdupq_n_f32(4.0f - rhoa * adj43[3]);
            float32x4_t const vb1 = vdupq_n_f32(2.0f - rhob * adj43[1]), vb2 = vdupq_n_f32(3.0f - rhob * adj43[2]), vb3 = vdupq_n_f32(4.0f - rhob * adj43[3]);
            for (; i + 4 <= n; i += 4) {
                float32x4_t const x4 = vmulq_f32(vld1q_f32(xp + i), vistep);
                int32x4_t const q04 = vld1q_s32(ix0 + i);
                int32x4_t const a4 = vnegq_s32(vaddq_s32(
                    vaddq_s32(vreinterpretq_s32_u32(vcgeq_f32(x4, va0)), vreinterpretq_s32_u32(vcgeq_f32(x4, va1))),
                    vaddq_s32(vreinterpretq_s32_u32(vcgeq_f32(x4, va2)), vreinterpretq_s32_u32(vcgeq_f32(x4, va3)))));
                int32x4_t const b4 = vnegq_s32(vaddq_s32(
                    vaddq_s32(vreinterpretq_s32_u32(vcgeq_f32(x4, vb0)), vreinterpretq_s32_u32(vcgeq_f32(x4, vb1))),
                    vaddq_s32(vreinterpretq_s32_u32(vcgeq_f32(x4, vb2)), vreinterpretq_s32_u32(vcgeq_f32(x4, vb3)))));
                vst1q_s32(ixa + i, a4); vst1q_s32(ixb + i, b4);
                vma = vmaxq_s32(vma, a4); vmb = vmaxq_s32(vmb, b4);
                vd0a = vorrq_u32(vd0a, vreinterpretq_u32_s32(veorq_s32(a4, q04)));
                vd0b = vorrq_u32(vd0b, vreinterpretq_u32_s32(veorq_s32(b4, q04)));
                vdab = vorrq_u32(vdab, vreinterpretq_u32_s32(veorq_s32(a4, b4)));
            }
        }
        ma = vmaxvq_s32(vma);
        mb = vmaxvq_s32(vmb);
        d0a = vmaxvq_u32(vd0a) != 0;
        d0b = vmaxvq_u32(vd0b) != 0;
        dab = vmaxvq_u32(vdab) != 0;
    }
#else
    (void) mxp;
#endif
    for (; i < n; i++) {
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

/* noise of a quantized band using precomputed ax[i] = fabsf(xr[i]);
   pure 4-wide NEON when mx <= 4 (zero pow43 table lookups!) */
static inline float
fq_noise_band_ax_mx(const float * restrict ax, const int * restrict ix, int n, int s, int mx, float *eq)
{
    float const step = fq_step[s + FQ_SOFF];
    float   noise0 = 0.0f, noise1 = 0.0f, e0 = 0.0f, e1 = 0.0f;
    int     i = 0;
#ifdef FQ_NEON
    if (mx <= 4) {
        float32x4_t const vzero = vdupq_n_f32(0.0f);
        float32x4_t const vs1 = vdupq_n_f32(step);
        float32x4_t vnoise = vzero, veq = vzero;
        if (mx == 1) {
            int32x4_t const v1 = vdupq_n_s32(1);
            for (; i + 4 <= n; i += 4) {
                uint32x4_t const m1 = vceqq_s32(vld1q_s32(ix + i), v1);
                float32x4_t const q4 = vbslq_f32(m1, vs1, vzero);
                float32x4_t const t4 = vsubq_f32(vld1q_f32(ax + i), q4);
                vnoise = vfmaq_f32(vnoise, t4, t4);
                veq = vfmaq_f32(veq, q4, q4);
            }
        }
        else if (mx == 2) {
            int32x4_t const v1 = vdupq_n_s32(1), v2 = vdupq_n_s32(2);
            float32x4_t const vs2 = vdupq_n_f32(step * pow43[2]);
            for (; i + 4 <= n; i += 4) {
                int32x4_t const qi = vld1q_s32(ix + i);
                float32x4_t q4 = vbslq_f32(vceqq_s32(qi, v1), vs1, vzero);
                q4 = vbslq_f32(vceqq_s32(qi, v2), vs2, q4);
                float32x4_t const t4 = vsubq_f32(vld1q_f32(ax + i), q4);
                vnoise = vfmaq_f32(vnoise, t4, t4);
                veq = vfmaq_f32(veq, q4, q4);
            }
        }
        else {
            int32x4_t const v1 = vdupq_n_s32(1), v2 = vdupq_n_s32(2), v3 = vdupq_n_s32(3), v4 = vdupq_n_s32(4);
            float32x4_t const vs2 = vdupq_n_f32(step * pow43[2]);
            float32x4_t const vs3 = vdupq_n_f32(step * pow43[3]);
            float32x4_t const vs4 = vdupq_n_f32(step * pow43[4]);
            for (; i + 4 <= n; i += 4) {
                int32x4_t const qi = vld1q_s32(ix + i);
                float32x4_t q4 = vbslq_f32(vceqq_s32(qi, v1), vs1, vzero);
                q4 = vbslq_f32(vceqq_s32(qi, v2), vs2, q4);
                q4 = vbslq_f32(vceqq_s32(qi, v3), vs3, q4);
                q4 = vbslq_f32(vceqq_s32(qi, v4), vs4, q4);
                float32x4_t const t4 = vsubq_f32(vld1q_f32(ax + i), q4);
                vnoise = vfmaq_f32(vnoise, t4, t4);
                veq = vfmaq_f32(veq, q4, q4);
            }
        }
        noise0 = vaddvq_f32(vnoise);
        e0 = vaddvq_f32(veq);
    }
#ifdef __aarch64__
    else if (mx <= 15) {
        static const uint8_t dup_idx[16] = { 0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12 };
        static const uint8_t add_idx[16] = { 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3 };
        uint8x16x4_t const t_pow = vld1q_u8_x4((const uint8_t *) pow43);
        uint8x16_t const vdup = vld1q_u8(dup_idx);
        uint8x16_t const vadd = vld1q_u8(add_idx);
        float32x4_t const vstep = vdupq_n_f32(step);
        float32x4_t vnoise = vdupq_n_f32(0.0f), veq = vdupq_n_f32(0.0f);
        for (; i + 4 <= n; i += 4) {
            uint32x4_t const qf = vreinterpretq_u32_s32(vld1q_s32(ix + i));
            uint8x16_t const bif = vorrq_u8(vqtbl1q_u8(vreinterpretq_u8_u32(vshlq_n_u32(qf, 2)), vdup), vadd);
            float32x4_t const q4 = vmulq_f32(vreinterpretq_f32_u8(vqtbl4q_u8(t_pow, bif)), vstep);
            float32x4_t const t4 = vsubq_f32(vld1q_f32(ax + i), q4);
            vnoise = vfmaq_f32(vnoise, t4, t4);
            veq = vfmaq_f32(veq, q4, q4);
        }
        noise0 = vaddvq_f32(vnoise);
        e0 = vaddvq_f32(veq);
    }
#endif
#else
    (void) mx;
#endif
    for (; i + 1 < n; i += 2) {
        float const q0 = pow43[ix[i]] * step;
        float const q1 = pow43[ix[i + 1]] * step;
        float const t0 = ax[i] - q0;
        float const t1 = ax[i + 1] - q1;
        noise0 += t0 * t0;
        noise1 += t1 * t1;
        e0 += q0 * q0;
        e1 += q1 * q1;
    }
    if (i < n) {
        float const q0 = pow43[ix[i]] * step;
        float const t0 = ax[i] - q0;
        noise0 += t0 * t0;
        e0 += q0 * q0;
    }
    *eq = e0 + e1;
    return noise0 + noise1;
}

static inline float
fq_noise_band_ax(const float * restrict ax, const int * restrict ix, int n, int s, float *eq)
{
    return fq_noise_band_ax_mx(ax, ix, n, s, 99, eq);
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
 * Fast energy-preserving rounding: division-free threshold, O(n) single-pass
 * argmax when need == 1, zero-copy when no candidates exist, incremental noise/eq.
 */
static int
fq_preserve_energy_fast(const flame_params_t * fp, const FLOAT * xp, const float *ax, int n, int s,
                        float en, float eq, const int *ix0, int *ix_out, int *raised_out, float *noise_io, float *eq_io)
{
    float const step = fq_step[s + FQ_SOFF];
    float const step2 = step * step;
    int     need = (int) ((en - eq) / step2 + 0.5f);
    float const thresh = fp->tau * fq_step34[s + FQ_SOFF];
    int     cand_i[SAMPLES_PER_GRANULE], nc = 0, i, raised = 0;
    float   cand_x[SAMPLES_PER_GRANULE];
    if (need <= 0 || fp->tau <= 0)
        return 0;
    if (need == 1) {
        int     best_i = -1;
        float   best_v = thresh;
#ifdef FQ_NEON
        static const int32_t init_idx[4] = { 0, 1, 2, 3 };
        float32x4_t const vneg = vdupq_n_f32(-1.0f);
        float32x4_t const vthr = vdupq_n_f32(thresh);
        int32x4_t const v0 = vdupq_n_s32(0), vstep4 = vdupq_n_s32(4);
        float32x4_t vmax = vneg;
        int32x4_t vbi = vdupq_n_s32(-1), vci = vld1q_s32(init_idx);
        for (i = 0; i + 4 <= n; i += 4) {
            float32x4_t const xp4 = vld1q_f32(xp + i);
            uint32x4_t const m = vandq_u32(vceqq_s32(vld1q_s32(ix0 + i), v0), vcgeq_f32(xp4, vthr));
            float32x4_t const cand = vbslq_f32(m, xp4, vneg);
            uint32x4_t const gt = vcgtq_f32(cand, vmax);
            vmax = vbslq_f32(gt, cand, vmax);
            vbi = vbslq_s32(gt, vci, vbi);
            vci = vaddq_s32(vci, vstep4);
        }
        {
            float   vm_arr[4];
            int32_t bi_arr[4];
            int     lane;
            float   vm = -1.0f;
            vst1q_f32(vm_arr, vmax);
            vst1q_s32(bi_arr, vbi);
            for (lane = 0; lane < 4; lane++) {
                if (bi_arr[lane] >= 0 && (vm_arr[lane] > vm || (vm_arr[lane] == vm && (best_i < 0 || bi_arr[lane] < best_i)))) {
                    vm = vm_arr[lane];
                    best_i = bi_arr[lane];
                }
            }
            for (; i < n; i++)
                if (ix0[i] == 0 && xp[i] >= thresh && (best_i < 0 || xp[i] > vm)) {
                    vm = xp[i];
                    best_i = i;
                }
            best_v = vm;
        }
#else
        for (i = 0; i < n; i++) {
            if (ix0[i] == 0 && xp[i] >= best_v) {
                if (best_i < 0 || xp[i] > best_v) {
                    best_v = xp[i];
                    best_i = i;
                }
            }
        }
#endif
        (void) best_v;
        if (best_i < 0)
            return 0;
        if (ix_out) {
            if (ix_out != ix0)
                memcpy(ix_out, ix0, n * sizeof(int));
            ix_out[best_i] = 1;
        }
        if (raised_out)
            raised_out[0] = best_i;
        if (ax && noise_io && eq_io) {
            float const axi = ax[best_i];
            float const dn = (axi - step) * (axi - step) - axi * axi;
            *noise_io = Max(0.0f, *noise_io + dn);
            *eq_io = *eq_io + step2;
        }
        return 1;
    }
#ifdef FQ_NEON
    {
        static const uint32_t bweights0[4] = { 1u, 2u, 4u, 8u };
        static const uint32_t bweights1[4] = { 16u, 32u, 64u, 128u };
        uint32x4_t const vw0 = vld1q_u32(bweights0), vw1 = vld1q_u32(bweights1);
        float32x4_t const vthr = vdupq_n_f32(thresh);
        int32x4_t const v0 = vdupq_n_s32(0);
        for (i = 0; i + 8 <= n; i += 8) {
            uint32x4_t const m0 = vandq_u32(vceqq_s32(vld1q_s32(ix0 + i), v0), vcgeq_f32(vld1q_f32(xp + i), vthr));
            uint32x4_t const m1 = vandq_u32(vceqq_s32(vld1q_s32(ix0 + i + 4), v0), vcgeq_f32(vld1q_f32(xp + i + 4), vthr));
            uint32_t bits = vaddvq_u32(vorrq_u32(vandq_u32(m0, vw0), vandq_u32(m1, vw1)));
            while (bits) {
                int const bpos = __builtin_ctz(bits);
                cand_i[nc] = i + bpos;
                cand_x[nc] = xp[i + bpos];
                nc++;
                bits &= bits - 1;
            }
        }
        for (; i + 4 <= n; i += 4) {
            uint32x4_t const m0 = vandq_u32(vceqq_s32(vld1q_s32(ix0 + i), v0), vcgeq_f32(vld1q_f32(xp + i), vthr));
            uint32_t bits = vaddvq_u32(vandq_u32(m0, vw0));
            while (bits) {
                int const bpos = __builtin_ctz(bits);
                cand_i[nc] = i + bpos;
                cand_x[nc] = xp[i + bpos];
                nc++;
                bits &= bits - 1;
            }
        }
        for (; i < n; i++) {
            if (ix0[i] == 0 && xp[i] >= thresh) {
                cand_i[nc] = i;
                cand_x[nc] = xp[i];
                nc++;
            }
        }
    }
#else
    for (i = 0; i < n; i++) {
        if (ix0[i] == 0 && xp[i] >= thresh) {
            cand_i[nc] = i;
            cand_x[nc] = xp[i];
            nc++;
        }
    }
#endif
    if (nc == 0)
        return 0;
    if (ix_out && ix_out != ix0)
        memcpy(ix_out, ix0, n * sizeof(int));
    if (nc <= need) {
        float   dn = 0.0f;
        for (i = 0; i < nc; i++) {
            int const bi = cand_i[i];
            if (ix_out)
                ix_out[bi] = 1;
            if (raised_out)
                raised_out[i] = bi;
            if (ax) {
                float const axi = ax[bi];
                dn += (axi - step) * (axi - step) - axi * axi;
            }
        }
        if (noise_io && eq_io) {
            *noise_io = Max(0.0f, *noise_io + dn);
            *eq_io = *eq_io + (float) nc * step2;
        }
        return nc;
    }
    {
        float   dn = 0.0f;
        while (need > 0) {
            int     best_k = 0;
            float   best_v = cand_x[0];
            int     bi;
            for (i = 1; i < nc; i++) {
                if (cand_x[i] > best_v) {
                    best_v = cand_x[i];
                    best_k = i;
                }
            }
            bi = cand_i[best_k];
            if (ix_out)
                ix_out[bi] = 1;
            if (raised_out)
                raised_out[raised] = bi;
            if (ax) {
                float const axi = ax[bi];
                dn += (axi - step) * (axi - step) - axi * axi;
            }
            cand_i[best_k] = cand_i[nc - 1];
            cand_x[best_k] = cand_x[nc - 1];
            nc--;
            raised++;
            need--;
        }
        if (noise_io && eq_io) {
            *noise_io = Max(0.0f, *noise_io + dn);
            *eq_io = *eq_io + (float) raised * step2;
        }
        return raised;
    }
}

static int
fq_preserve_energy(const flame_params_t * fp, const FLOAT * xp, int n, int s, float en, float eq, int *ix)
{
    return fq_preserve_energy_fast(fp, xp, NULL, n, s, en, eq, ix, ix, NULL, NULL, NULL);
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

/* bits of a band by itself, optionally returning packed table accumulator for O(raised) v1 updates */
static inline int
fq_band_bits_acc(const lame_internal_flags * gfc, const int *ix, int n, int mx, uint64_t *acc_out)
{
    (void) gfc;
    if (mx == 0) {
        if (acc_out) *acc_out = 0;
        return 0;
    }
    if (mx == 1) {
        uint64_t acc0 = 0, acc1 = 0, acc;
        int     i, b0, a1, a2;
        for (i = 0; i + 7 < n; i += 8) {
            acc0 += fq_mx1_pack[((ix[i] << 3) | (ix[i + 1] << 2) | (ix[i + 2] << 1) | ix[i + 3])];
            acc1 += fq_mx1_pack[((ix[i + 4] << 3) | (ix[i + 5] << 2) | (ix[i + 6] << 1) | ix[i + 7])];
        }
        acc = acc0 + acc1;
        for (; i + 3 < n; i += 4)
            acc += fq_mx1_pack[((ix[i] << 3) | (ix[i + 1] << 2) | (ix[i + 2] << 1) | ix[i + 3])];
        if (acc_out) *acc_out = acc;
        b0 = (int) (acc & FQ_HMASK);
        a1 = (int) ((acc >> 21) & FQ_HMASK);
        a2 = (int) (acc >> 42);
        if (i < n) {
            int const p = (ix[i] * 2 + ix[i + 1]) * 4;
            b0 += (int) ht[1].hlen[ix[i] * 2 + ix[i + 1]];
            a1 += (t32l[p] + 1) / 2;
            a2 += (t33l[p] + 1) / 2;
        }
        if (a2 < a1)
            a1 = a2;
        return a1 < b0 ? a1 : b0;
    }
    if (mx > 15) {
        uint64_t acc = 0;
        int     i, t1, t2, b1, b2, nesc;
        int const lin = mx - 15;
        for (i = 0; i < n; i += 2) {
            int     x = ix[i], y = ix[i + 1];
            uint64_t ne = 0;
            if (x >= 15) { x = 15; ne++; }
            if (y >= 15) { y = 15; ne++; }
            acc += fq_hesc[x * 16 + y] + (ne << 42);
        }
        if (acc_out) *acc_out = acc;
        nesc = (int) (acc >> 42);
        fq_esc_tables(lin, &t1, &t2);
        b1 = (int) (acc & FQ_HMASK) + nesc * (int) ht[t1].xlen;
        b2 = (int) ((acc >> 21) & FQ_HMASK) + nesc * (int) ht[t2].xlen;
        return b1 > b2 ? b2 : b1;
    }
    {
        const uint64_t *const pack = fq_hpack[fq_hclass[mx]];
        uint64_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        int     i, bits, b1, b2;
        for (i = 0; i + 7 < n; i += 8) {
            acc0 += pack[ix[i] * 16 + ix[i + 1]];
            acc1 += pack[ix[i + 2] * 16 + ix[i + 3]];
            acc2 += pack[ix[i + 4] * 16 + ix[i + 5]];
            acc3 += pack[ix[i + 6] * 16 + ix[i + 7]];
        }
        acc0 += acc1 + acc2 + acc3;
        for (; i + 1 < n; i += 2)
            acc0 += pack[ix[i] * 16 + ix[i + 1]];
        if (acc_out) *acc_out = acc0;
        bits = (int) (acc0 & 0x1fffff);
        b1 = (int) ((acc0 >> 21) & 0x1fffff);
        b2 = (int) (acc0 >> 42);
        bits = b1 < bits ? b1 : bits;
        bits = b2 < bits ? b2 : bits;
        return bits;
    }
}

static inline int
fq_band_bits(const lame_internal_flags * gfc, const int *ix, int n, int mx)
{
    return fq_band_bits_acc(gfc, ix, n, mx, NULL);
}

/* Exact O(raised) bit count after raising ix0[raised_idx[0..raised-1]] from 0 to 1 (zero memcpy!) */
static inline int
fq_v1_bits_delta(const lame_internal_flags * gfc, int *ix0, int n, int mx0, uint64_t acc0,
                 const int *raised_idx, int raised)
{
    int     r, bits_out;
    if (mx0 == 0) {
        for (r = 0; r < raised; r++)
            ix0[raised_idx[r]] = 1;
        bits_out = fq_band_bits(gfc, ix0, n, 1);
        for (r = 0; r < raised; r++)
            ix0[raised_idx[r]] = 0;
        return bits_out;
    }
    if (mx0 == 1) {
        uint64_t acc = acc0;
        int const n4 = n & ~3;
        int     b0, a1, a2;
        for (r = 0; r < raised; r++) {
            int const bi = raised_idx[r];
            if (bi < n4) {
                int const q0 = bi & ~3;
                acc -= fq_mx1_pack[(ix0[q0] << 3) | (ix0[q0 + 1] << 2) | (ix0[q0 + 2] << 1) | ix0[q0 + 3]];
                ix0[bi] = 1;
                acc += fq_mx1_pack[(ix0[q0] << 3) | (ix0[q0 + 1] << 2) | (ix0[q0 + 2] << 1) | ix0[q0 + 3]];
            }
            else
                ix0[bi] = 1;
        }
        b0 = (int) (acc & FQ_HMASK);
        a1 = (int) ((acc >> 21) & FQ_HMASK);
        a2 = (int) (acc >> 42);
        if (n4 < n) {
            int const p = (ix0[n4] * 2 + ix0[n4 + 1]) * 4;
            b0 += (int) ht[1].hlen[ix0[n4] * 2 + ix0[n4 + 1]];
            a1 += (t32l[p] + 1) / 2;
            a2 += (t33l[p] + 1) / 2;
        }
        bits_out = a2 < a1 ? a2 : a1;
        if (b0 < bits_out)
            bits_out = b0;
#ifdef FQ_CHECK
        {
            int const chk = fq_band_bits(gfc, ix0, n, 1);
            if (chk != bits_out) {
                fprintf(stderr, "flame: v1 delta mx1 mismatch %d vs %d\n", bits_out, chk);
                abort();
            }
        }
#endif
        for (r = 0; r < raised; r++)
            ix0[raised_idx[r]] = 0;
        return bits_out;
    }
    if (mx0 > 15) {
        uint64_t acc = acc0;
        int     t1, t2, b1, b2, nesc;
        for (r = 0; r < raised; r++) {
            int const bi = raised_idx[r];
            int const p0 = bi & ~1;
            int     x = ix0[p0], y = ix0[p0 + 1];
            acc -= fq_hesc[(x >= 15 ? 15 : x) * 16 + (y >= 15 ? 15 : y)];
            ix0[bi] = 1;
            x = ix0[p0]; y = ix0[p0 + 1];
            acc += fq_hesc[(x >= 15 ? 15 : x) * 16 + (y >= 15 ? 15 : y)];
        }
        nesc = (int) (acc >> 42);
        fq_esc_tables(mx0 - 15, &t1, &t2);
        b1 = (int) (acc & FQ_HMASK) + nesc * (int) ht[t1].xlen;
        b2 = (int) ((acc >> 21) & FQ_HMASK) + nesc * (int) ht[t2].xlen;
        bits_out = b1 > b2 ? b2 : b1;
#ifdef FQ_CHECK
        {
            int const chk = fq_band_bits(gfc, ix0, n, mx0);
            if (chk != bits_out) {
                fprintf(stderr, "flame: v1 delta esc mismatch %d vs %d\n", bits_out, chk);
                abort();
            }
        }
#endif
        for (r = 0; r < raised; r++)
            ix0[raised_idx[r]] = 0;
        return bits_out;
    }
    {
        const uint64_t *const pack = fq_hpack[fq_hclass[mx0]];
        uint64_t acc = acc0;
        int     b1, b2;
        for (r = 0; r < raised; r++) {
            int const bi = raised_idx[r];
            int const p0 = bi & ~1;
            acc -= pack[ix0[p0] * 16 + ix0[p0 + 1]];
            ix0[bi] = 1;
            acc += pack[ix0[p0] * 16 + ix0[p0 + 1]];
        }
        bits_out = (int) (acc & FQ_HMASK);
        b1 = (int) ((acc >> 21) & FQ_HMASK);
        b2 = (int) (acc >> 42);
        bits_out = b1 < bits_out ? b1 : bits_out;
        bits_out = b2 < bits_out ? b2 : bits_out;
#ifdef FQ_CHECK
        {
            int const chk = fq_band_bits(gfc, ix0, n, mx0);
            if (chk != bits_out) {
                fprintf(stderr, "flame: v1 delta mid mismatch %d vs %d\n", bits_out, chk);
                abort();
            }
        }
#endif
        for (r = 0; r < raised; r++)
            ix0[raised_idx[r]] = 0;
        return bits_out;
    }
}

static void
fq_build(const lame_internal_flags * gfc, const flame_params_t * fp, const fq_geom * gm, const gr_info * gi,
         const FLOAT * l3_xmin, const FLOAT * xrpow, fq_unit * u, float dstop, int extend, int is_side, float stereo_t_env)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    int     b, j = 0, ix[SAMPLES_PER_GRANULE];
    float const hz_l = cfg->samplerate_out / 1152.0f, hz_s = cfg->samplerate_out / 384.0f;
    float const lp_hz = (cfg->lowpass2 > 0) ? (0.5f * cfg->lowpass2 * cfg->samplerate_out) : 0.0f;
    int const dzmax = FQ_DZMAX;
    int const use_gm = (gm != NULL && gm->ready && gm->nb == gi->granule.psymax && gm->nsf == gi->granule.sfbmax);

    if (!extend) {
    u->nb = gi->granule.psymax;
    u->nsf = gi->granule.sfbmax;
    u->is_short = (gi->granule.block_type == SHORT_TYPE);
    u->kappa_u = (is_side && fp->side_kappa >= 0.0f) ? fp->side_kappa : fp->kappa;
    u->p_lo_u = fp->p;
    u->p_hi_u = (fp->p_hi > 0.0f) ? fp->p_hi
        : ((fp->stereo_p_hi > 0.0f) ? (fp->p + stereo_t_env * (fp->stereo_p_hi - fp->p)) : 0.0f);
    if (gm != NULL && !is_side && !u->is_short && fp->nn_scale > 0.0f) {
        if (gm->dp_lo != 0.0f)
            u->p_lo_u = Min(Max(u->p_lo_u + gm->dp_lo, 0.72f), 1.35f);
        if (u->p_hi_u > 0.0f && gm->dp_hi != 0.0f)
            u->p_hi_u = Min(Max(u->p_hi_u + gm->dp_hi, 1.00f), 1.65f);
    }
    u->hole_scale = 3.0102999566f / fp->hole_db;
    u->hole_floor = powf(10.0f, -0.1f * fp->hole_db);
    for (b = 0; b < u->nb; b++) {
        u->start[b] = j;
        j += gi->granule.width[b];
    }
    u->start[u->nb] = j;
    }

    /* Optional decoupled inter-frame vs intra-frame alpha reference scale */
    float   xmin_ref_pow = 1.0f;
    if (!extend && fp->alpha_band >= 0.0f && fp->alpha != fp->alpha_band) {
        double  sw = 0.0, sl = 0.0;
        for (b = 0; b < u->nb; b++) {
            float const wb = use_gm ? gm->wz[b] : 1.0f;
            if (l3_xmin[b] > 1e-20f && wb > 0.0f) {
                sw += wb;
                sl += wb * log((double) l3_xmin[b]);
            }
        }
        if (sw > 0.0)
            xmin_ref_pow = (float) exp((fp->alpha - fp->alpha_band) * (sl / sw));
    }

    for (b = 0; b < u->nb; b++) {
        const FLOAT *const xr = gi->granule.xr + u->start[b];
        const FLOAT *const xp = xrpow + u->start[b];
        int const n = gi->granule.width[b];
        int     n_eff;
        float   en = 0, mxp = 0, fc;
        float const xmin = extend ? u->xmin[b] : l3_xmin[b];
        float const xa = extend ? u->xa[b]
            : ((fp->alpha_band >= 0.0f)
                ? (xmin_ref_pow * ((fp->alpha_band != 0.0f) ? fq_fast_powf(xmin, fp->alpha_band) : 1.0f))
                : ((fp->alpha != 0.0f) ? fq_fast_powf(xmin, fp->alpha) : 1.0f));
        float   inv_xmin, inv_en, wxa, kn_b;
        float const p_base = u->p_lo_u, p_hi_u = u->p_hi_u, hole_p = fp->hole_p;
        float const h_scale = u->hole_scale, h_floor = u->hole_floor;
        float   ax[SAMPLES_PER_GRANULE];
        int     i, k, s0, ix0[SAMPLES_PER_GRANULE], ix2[SAMPLES_PER_GRANULE], extra = 0;
        int     has_pen_b;

        if (extend) {
            if (!u->trunc[b])
                continue;
            en = u->en[b];
            mxp = u->mxp[b];
            s0 = u->szero[b];
            n_eff = u->n_eff[b];
            inv_xmin = u->inv_xmin[b];
            inv_en = u->inv_en[b];
            wxa = u->wxa[b];
            kn_b = u->kn[b];
            u->trunc[b] = 0;
            has_pen_b = (kn_b > 0.0f && en > xmin);
            if (!has_pen_b && u->kmax[b] == 1 && u->dz[b] < dstop) {
                u->trunc[b] = 1;
                continue;
            }
            if (u->kmax[b] == 1 && u->szero[b] == 0 && mxp >= 1e-12f) {
                s0 = (int) ceil(210.0 + (16.0 / 3.0) * log2(mxp / 0.5946));
                if (s0 > 298) s0 = 298;
                if (s0 < -FQ_SOFF + 1) s0 = -FQ_SOFF + 1;
                while (s0 > -FQ_SOFF + 1 && mxp * fq_istep[s0 - 1 + FQ_SOFF] < 0.5945f) s0--;
                while (s0 < 298 && mxp * fq_istep[s0 + FQ_SOFF] >= 0.5945f) s0++;
                u->szero[b] = s0;
            }
            for (i = 0; i < n; i++)
                ax[i] = fabsf(xr[i]);
            goto entries;
        }

        if (use_gm) {
            u->w[b] = gm->w_band[b];
            n_eff = gm->n_eff[b];
            u->n_eff[b] = n_eff;
        }
        else {
        /* weight: the width of the band in Bark, and a third of it for each
           window of a short block */
        {
            float   lo, hi, hi_orig;
            if (u->is_short) {
                int const sfb = b / 3;
                lo = gfc->scalefac_band.s[sfb] * hz_s;
                hi_orig = gfc->scalefac_band.s[sfb + 1] * hz_s;
            }
            else {
                lo = u->start[b] * hz_l;
                hi_orig = (u->start[b] + n) * hz_l;
            }
            hi = (lp_hz > 0.0f && hi_orig > lp_hz) ? Max(lo, lp_hz) : hi_orig;
            u->w[b] = (fq_bark(hi) - fq_bark(lo)) * (u->is_short ? (1.0f / 3.0f) : 1.0f);
            fc = 0.5f * (lo + hi);
            if (lp_hz > 0.0f && hi_orig > lp_hz) {
                if (hi <= lo)
                    n_eff = 0;
                else
                    n_eff = Max(1, (int) (n * (hi - lo) / (hi_orig - lo) + 0.5f));
            }
            else
                n_eff = n;
            if (b >= u->nsf)
                n_eff = 0;
            u->n_eff[b] = n_eff;
        }
        if (fp->tilt != 0.0f)
            u->w[b] *= powf(Max(fq_bark(fc), 0.5f) * 0.1f, fp->tilt);
        }

        for (i = 0; i < n; i++) {
            float const axi = fabsf(xr[i]);
            ax[i] = axi;
            en += axi * axi;
            if (xp[i] > mxp)
                mxp = xp[i];
        }
        inv_xmin = 1.0f / xmin;
        inv_en = (en > 0.0f) ? (1.0f / en) : 0.0f;
        wxa = u->w[b] * xa;
        kn_b = u->kappa_u * (float) n_eff * (use_gm ? gm->kap_mul[b] : 1.0f);
        has_pen_b = (kn_b > 0.0f && en > xmin);
        u->xmin[b] = xmin;
        u->xa[b] = xa;
        u->en[b] = en;
        u->inv_xmin[b] = inv_xmin;
        u->inv_en[b] = inv_en;
        u->wxa[b] = wxa;
        u->kn[b] = kn_b;
        u->dz[b] = fq_dist_fast(p_base, p_hi_u, wxa, en, inv_xmin);
        u->pz[b] = has_pen_b ? kn_b : 0.0f;
        u->kmax[b] = 1;
        u->szero[b] = 0;
        u->trunc[b] = 0;
        u->has_v[b] = 0;
        u->mxp[b] = mxp;
        if (mxp < 1e-12f)
            continue;
        /* Exact lossless skip: if zeroing a penalty-free band already costs < 1 bit at l2_floor,
           no nonzero step can win unless fq_extend() later deepens the floor. */
        if (!has_pen_b && u->dz[b] < dstop) {
            u->trunc[b] = 1;
            continue;
        }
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
        {
            int const k_start = extend ? u->kmax[b] : 1;
            unsigned char const old_hv = extend ? u->has_v[b] : 0;
            float   noise_stop;
            float   n0_buf[FQ_NS + 4], eq0_buf[FQ_NS + 4], fb0_buf[FQ_NS + 4];
            float   v_n[3][FQ_NS + 4], v_eq[3][FQ_NS + 4], v_fb[3][FQ_NS + 4];
            float   d_tmp[FQ_NS + 4], p_tmp[FQ_NS + 4];
            int     v_idx[3][FQ_NS], v_cnt[3] = { 0, 0, 0 };
            int     cnt0 = 0, k_end, vi, j;
            int     pe_ord[SAMPLES_PER_GRANULE], pe_n = 0, pe_ready = 0, pe_ptr = 0;
            float   pe_val[SAMPLES_PER_GRANULE];
            if (dstop <= 0.0f)
                noise_stop = -1.0f;
            else if (wxa <= 0.0f)
                noise_stop = FQ_BIG;
            else {
                float const r_stop = dstop / wxa;
                float const pe_stop = (p_hi_u > 0.0f && r_stop > 1.0f) ? p_hi_u : p_base;
                noise_stop = xmin * ((pe_stop == 1.0f) ? r_stop : fq_fast_powf(r_stop, 1.0f / pe_stop));
            }
            for (k = k_start; k < FQ_NS; k++) {
                int const s = s0 - k;
                int     mx0, mxv[2], same[3], b0;
                float   noise0, eq0;
                uint64_t acc0 = 0;
                if (s < -FQ_SOFF)
                    break;
                if (mxp * fq_istep[s + FQ_SOFF] > 8190.0f)
                    break;
                mx0 = fq_quant_noise_fits(xp, ax, n, s, mxp, ix0, &noise0, &eq0);
                b0 = fq_band_bits_acc(gfc, ix0, n, mx0, &acc0);
                if (b0 >= FQ_NONE)
                    break;
                n0_buf[cnt0] = noise0;
                eq0_buf[cnt0] = eq0;
                fb0_buf[cnt0] = (float) b0;
                cnt0++;
                /* energy-preserving rounding only where the band loses more than 10% and needs >= 1 line.
                   Since xp[i] is fixed across all k and ix0[i] is monotonic in xp[i], sorting xp descending
                   lazily once per band makes every k an O(raised) monotonic pointer advance (zero O(n*need) scan!). */
                if (fp->tau > 0 && has_pen_b && en > xmin && eq0 < en * 0.9f && mxp * fq_istep[s + FQ_SOFF] >= fp->tau) {
                    float const step_s = fq_step[s + FQ_SOFF];
                    float const step2_s = step_s * step_s;
                    if (en - eq0 >= 0.5f * step2_s) {
                        int const need_p = (int) ((en - eq0) / step2_s + 0.5f);
                        float const thr_p = fp->tau * fq_step34[s + FQ_SOFF];
                        int     raised_n = 0;
                        if (!pe_ready) {
                            int     ii_p;
                            pe_n = 0;
                            for (ii_p = 0; ii_p < n; ii_p++) {
                                float const vx_p = xp[ii_p];
                                if (vx_p > 0.0f) {
                                    int     pos = pe_n++;
                                    while (pos > 0 && pe_val[pos - 1] < vx_p) {
                                        pe_val[pos] = pe_val[pos - 1];
                                        pe_ord[pos] = pe_ord[pos - 1];
                                        pos--;
                                    }
                                    pe_val[pos] = vx_p;
                                    pe_ord[pos] = ii_p;
                                }
                            }
                            pe_ptr = 0;
                            pe_ready = 1;
                        }
                        while (pe_ptr < pe_n && ix0[pe_ord[pe_ptr]] != 0)
                            pe_ptr++;
                        if (pe_ptr < pe_n && pe_val[pe_ptr] >= thr_p) {
                            float   dn_p = 0.0f;
                            int     lim_p = pe_ptr + need_p;
                            int     pp;
                            if (lim_p > pe_n)
                                lim_p = pe_n;
                            for (pp = pe_ptr; pp < lim_p; pp++) {
                                int     bi;
                                float   axi;
                                if (pe_val[pp] < thr_p)
                                    break;
                                bi = pe_ord[pp];
                                ix[raised_n++] = bi;
                                axi = ax[bi];
                                dn_p += (axi - step_s) * (axi - step_s) - axi * axi;
                            }
                            if (raised_n > 0) {
                                int const vc = v_cnt[0]++;
                                float const noise1 = Max(0.0f, noise0 + dn_p);
                                float const eq1 = eq0 + (float) raised_n * step2_s;
                                v_idx[0][vc] = k;
                                v_n[0][vc] = noise1;
                                v_eq[0][vc] = eq1;
                                v_fb[0][vc] = (float) fq_v1_bits_delta(gfc, ix0, n, mx0, acc0, ix, raised_n);
                            }
                        }
                    }
                }
                /* wider dead zones provide better rate-distortion candidates for small-amplitude bands */
                if (mx0 <= dzmax && (fp->rho1 > 0 || fp->rho2 > 0)) {
                    if (fp->rho2 > 0) {
                        int     v2_ok = 0;
                        fq_quant_band_two(xp, n, s, mxp, fp->rho1, fp->rho2, ix0, ix2, ix, &mxv[0], &mxv[1], same);
                        if (fp->rho1 > 0 && mxv[0] > 0 && !same[0]) {
                            float   ea;
                            float const na = fq_noise_band_ax_mx(ax, ix2, n, s, mxv[0], &ea);
                            int const vc = v_cnt[1]++;
                            v_idx[1][vc] = k;
                            v_n[1][vc] = na;
                            v_eq[1][vc] = ea;
                            v_fb[1][vc] = (float) fq_band_bits(gfc, ix2, n, mxv[0]);
                            v2_ok = 1;
                        }
                        if (mxv[1] > 0 && !same[1] && !(v2_ok && same[2])) {
                            float   eb_v;
                            float const nb_v = fq_noise_band_ax_mx(ax, ix, n, s, mxv[1], &eb_v);
                            int const vc = v_cnt[2]++;
                            v_idx[2][vc] = k;
                            v_n[2][vc] = nb_v;
                            v_eq[2][vc] = eb_v;
                            v_fb[2][vc] = (float) fq_band_bits(gfc, ix, n, mxv[1]);
                        }
                    }
                    else if (mxp * fq_istep[s + FQ_SOFF] >= 1.0f - fp->rho1 * adj43[0]) {
                        float   na, ea;
                        fq_quant_noise_one(xp, ax, n, s, mxp, fp->rho1, ix0, ix2, &mxv[0], &same[0], &na, &ea);
                        if (mxv[0] > 0 && !same[0]) {
                            int const vc = v_cnt[1]++;
                            v_idx[1][vc] = k;
                            v_n[1][vc] = na;
                            v_eq[1][vc] = ea;
                            v_fb[1][vc] = (float) fq_band_bits(gfc, ix2, n, mxv[0]);
                        }
                    }
                }
                u->kmax[b] = k + 1;
                if (noise0 < xmin * fp->fine)
                    break;
                if (noise0 < noise_stop && ++extra > FQ_TAIL) {
                    u->trunc[b] = 1;
                    break;
                }
            }
            k_end = u->kmax[b];
            /* Batch 4-wide NEON dist + hole_pen for v=0 */
            if (cnt0 > 0) {
                int const pad0 = (cnt0 + 3) & ~3;
                float  *restrict d0 = u->dist[0][b] + k_start;
                float  *restrict f0 = u->fb[0][b] + k_start;
                for (j = cnt0; j < pad0; j++) {
                    n0_buf[j] = 0.0f;
                    eq0_buf[j] = en;
                }
                fq_batch_dist_pen(cnt0, n0_buf, eq0_buf, p_base, p_hi_u, wxa, inv_xmin,
                                  has_pen_b, kn_b, hole_p, h_scale, h_floor, en, inv_en, d_tmp, p_tmp);
                if (has_pen_b) {
                    float  *restrict q0 = u->fbp[0][b] + k_start;
                    for (j = 0; j < cnt0; j++) {
                        d0[j] = d_tmp[j];
                        f0[j] = fb0_buf[j];
                        q0[j] = fb0_buf[j] + p_tmp[j];
                    }
                }
                else {
                    for (j = 0; j < cnt0; j++) {
                        d0[j] = d_tmp[j];
                        f0[j] = fb0_buf[j];
                    }
                }
            }
            /* Deferred fill + batched NEON dist/pen for populated extra variants only */
            for (vi = 0; vi < 3; vi++) {
                int const v = vi + 1;
                int const vc = v_cnt[vi];
                int const had = (old_hv >> v) & 1;
                int     fill_lo;
                if (vc == 0 && !had)
                    continue;
                fill_lo = (extend && !had) ? 1 : k_start;
                {
                    float  *restrict dv = u->dist[v][b];
                    float  *restrict fv = u->fb[v][b];
                    if (has_pen_b) {
                        float  *restrict qv = u->fbp[v][b];
                        for (j = fill_lo; j < k_end; j++) {
                            dv[j] = FQ_BIG;
                            fv[j] = 0.0f;
                            qv[j] = 0.0f;
                        }
                    }
                    else {
                        for (j = fill_lo; j < k_end; j++) {
                            dv[j] = FQ_BIG;
                            fv[j] = 0.0f;
                        }
                    }
                    if (vc > 0) {
                        int const padv = (vc + 3) & ~3;
                        for (j = vc; j < padv; j++) {
                            v_n[vi][j] = 0.0f;
                            v_eq[vi][j] = en;
                        }
                        fq_batch_dist_pen(vc, v_n[vi], v_eq[vi], p_base, p_hi_u, wxa, inv_xmin,
                                          has_pen_b, kn_b, hole_p, h_scale, h_floor, en, inv_en, d_tmp, p_tmp);
                        if (has_pen_b) {
                            float  *restrict qv = u->fbp[v][b];
                            for (j = 0; j < vc; j++) {
                                int const kk = v_idx[vi][j];
                                dv[kk] = d_tmp[j];
                                fv[kk] = v_fb[vi][j];
                                qv[kk] = v_fb[vi][j] + p_tmp[j];
                            }
                        }
                        else {
                            for (j = 0; j < vc; j++) {
                                int const kk = v_idx[vi][j];
                                dv[kk] = d_tmp[j];
                                fv[kk] = v_fb[vi][j];
                            }
                        }
                        u->has_v[b] |= (unsigned char) (1 << v);
                    }
                }
            }
            if (u->has_v[b] == 0 && k_end > k_start)
                memset(u->var[b] + k_start, 0, (size_t) (k_end - k_start));
        }
    }
}

static void
fq_set_lambda(const flame_params_t * fp, fq_unit * u, float lambda)
{
    int     b, k, sbest = -1000;
    float const lam_pen = (fp->hole_lam_cap > 0.0f && lambda > fp->hole_lam_cap) ? fp->hole_lam_cap : lambda;
    float const lpks = lam_pen * u->ks;
    float const dl = lambda - lpks;
    int const fast_p = (lpks == lambda);
    for (b = 0; b < u->nb; b++) {
        float const pz = u->pz[b];
        float const cz = u->dz[b] + lpks * pz;
        float   best = cz;
        int     kb = 0;
        int const km = u->kmax[b];
        unsigned char const hv = u->has_v[b];
        int const has_p = (pz > 0.0f);
        int const one_term = (!has_p || fast_p);
        float  *restrict C = u->C[b];
        unsigned char *restrict var = u->var[b];
        const float *restrict d0 = u->dist[0][b];
        C[0] = cz;
        var[0] = 0;
        if (km <= 1)
            continue;
        /* Fast path 1: only variant 0 exists for this band (var[1..km-1] already zeroed in fq_build!) */
        if (hv == 0) {
            const float *restrict f0 = u->fb[0][b];
            const float *restrict q0 = has_p ? u->fbp[0][b] : f0;
            if (one_term) {
#ifdef FQ_NEON
                static const int32_t init_k[4] = { 1, 2, 3, 4 };
                float32x4_t const vlam = vdupq_n_f32(lambda);
                float32x4_t const vcz = vdupq_n_f32(cz);
                int32x4_t const vk4 = vdupq_n_s32(4);
                float32x4_t vb = vcz;
                int32x4_t vbi = vdupq_n_s32(0), vck = vld1q_s32(init_k);
                for (k = 1; k + 4 <= km; k += 4) {
                    float32x4_t const c = vfmaq_f32(vld1q_f32(d0 + k), vlam, vld1q_f32(q0 + k));
                    uint32x4_t const lt = vcltq_f32(c, vb);
                    vst1q_f32(C + k, vminq_f32(c, vcz));
                    vb = vbslq_f32(lt, c, vb);
                    vbi = vbslq_s32(lt, vck, vbi);
                    vck = vaddq_s32(vck, vk4);
                }
                {
                    float   b_arr[4];
                    int32_t k_arr[4];
                    int     lane;
                    vst1q_f32(b_arr, vb);
                    vst1q_s32(k_arr, vbi);
                    for (lane = 0; lane < 4; lane++)
                        if (b_arr[lane] < best || (b_arr[lane] == best && k_arr[lane] < kb)) {
                            best = b_arr[lane];
                            kb = k_arr[lane];
                        }
                }
                for (; k < km; k++) {
                    float const c = d0[k] + lambda * q0[k];
                    C[k] = c < cz ? c : cz;
                    if (c < best) { best = c; kb = k; }
                }
#else
                for (k = 1; k < km; k++) {
                    float const c = d0[k] + lambda * q0[k];
                    C[k] = c < cz ? c : cz;
                    if (c < best) { best = c; kb = k; }
                }
#endif
            }
            else {
#ifdef FQ_NEON
                static const int32_t init_k[4] = { 1, 2, 3, 4 };
                float32x4_t const vdl = vdupq_n_f32(dl);
                float32x4_t const vlp = vdupq_n_f32(lpks);
                float32x4_t const vcz = vdupq_n_f32(cz);
                int32x4_t const vk4 = vdupq_n_s32(4);
                float32x4_t vb = vcz;
                int32x4_t vbi = vdupq_n_s32(0), vck = vld1q_s32(init_k);
                for (k = 1; k + 4 <= km; k += 4) {
                    float32x4_t const c = vfmaq_f32(vfmaq_f32(vld1q_f32(d0 + k), vdl, vld1q_f32(f0 + k)), vlp, vld1q_f32(q0 + k));
                    uint32x4_t const lt = vcltq_f32(c, vb);
                    vst1q_f32(C + k, vminq_f32(c, vcz));
                    vb = vbslq_f32(lt, c, vb);
                    vbi = vbslq_s32(lt, vck, vbi);
                    vck = vaddq_s32(vck, vk4);
                }
                {
                    float   b_arr[4];
                    int32_t k_arr[4];
                    int     lane;
                    vst1q_f32(b_arr, vb);
                    vst1q_s32(k_arr, vbi);
                    for (lane = 0; lane < 4; lane++)
                        if (b_arr[lane] < best || (b_arr[lane] == best && k_arr[lane] < kb)) {
                            best = b_arr[lane];
                            kb = k_arr[lane];
                        }
                }
                for (; k < km; k++) {
                    float const c = d0[k] + dl * f0[k] + lpks * q0[k];
                    C[k] = c < cz ? c : cz;
                    if (c < best) { best = c; kb = k; }
                }
#else
                for (k = 1; k < km; k++) {
                    float const c = d0[k] + dl * f0[k] + lpks * q0[k];
                    C[k] = c < cz ? c : cz;
                    if (c < best) { best = c; kb = k; }
                }
#endif
            }
            if (kb > 0 && u->szero[b] - kb > sbest)
                sbest = u->szero[b] - kb;
            continue;
        }
        /* Fast path 2: two variants (v0 + v2, or v0 + v1) */
        if (hv == 4 || hv == 2) {
            int const vx = (hv == 4) ? 2 : 1;
            const float *restrict dx = u->dist[vx][b];
            const float *restrict f0 = u->fb[0][b], *restrict fx = u->fb[vx][b];
            const float *restrict q0 = has_p ? u->fbp[0][b] : f0;
            const float *restrict qx = has_p ? u->fbp[vx][b] : fx;
            if (one_term) {
#ifdef FQ_NEON
                static const int32_t init_k[4] = { 1, 2, 3, 4 };
                float32x4_t const vlam = vdupq_n_f32(lambda);
                float32x4_t const vcz = vdupq_n_f32(cz);
                uint32x4_t const vvx = vdupq_n_u32((uint32_t) vx);
                int32x4_t const vk4 = vdupq_n_s32(4);
                float32x4_t vb = vcz;
                int32x4_t vbi = vdupq_n_s32(0), vck = vld1q_s32(init_k);
                for (k = 1; k + 4 <= km; k += 4) {
                    float32x4_t c = vfmaq_f32(vld1q_f32(d0 + k), vlam, vld1q_f32(q0 + k));
                    float32x4_t const cx = vfmaq_f32(vld1q_f32(dx + k), vlam, vld1q_f32(qx + k));
                    uint32x4_t const mx = vcltq_f32(cx, c);
                    uint32x4_t const bv = vandq_u32(mx, vvx);
                    uint32x4_t lt;
                    c = vbslq_f32(mx, cx, c);
                    lt = vcltq_f32(c, vb);
                    vst1q_f32(C + k, vminq_f32(c, vcz));
                    vb = vbslq_f32(lt, c, vb);
                    vbi = vbslq_s32(lt, vck, vbi);
                    vck = vaddq_s32(vck, vk4);
                    {
                        uint16x4_t const b16 = vmovn_u32(bv);
                        uint8x8_t const b8 = vmovn_u16(vcombine_u16(b16, b16));
                        uint32_t const w = vget_lane_u32(vreinterpret_u32_u8(b8), 0);
                        memcpy(var + k, &w, 4);
                    }
                }
                {
                    float   b_arr[4];
                    int32_t k_arr[4];
                    int     lane;
                    vst1q_f32(b_arr, vb);
                    vst1q_s32(k_arr, vbi);
                    for (lane = 0; lane < 4; lane++)
                        if (b_arr[lane] < best || (b_arr[lane] == best && k_arr[lane] < kb)) {
                            best = b_arr[lane];
                            kb = k_arr[lane];
                        }
                }
                for (; k < km; k++) {
                    float   c = d0[k] + lambda * q0[k];
                    float const cx = dx[k] + lambda * qx[k];
                    int     bv = 0;
                    if (cx < c) { c = cx; bv = vx; }
                    var[k] = (unsigned char) bv;
                    C[k] = c < cz ? c : cz;
                    if (c < best) { best = c; kb = k; }
                }
#else
                for (k = 1; k < km; k++) {
                    float   c = d0[k] + lambda * q0[k];
                    float const cx = dx[k] + lambda * qx[k];
                    int     bv = 0;
                    if (cx < c) { c = cx; bv = vx; }
                    var[k] = (unsigned char) bv;
                    C[k] = c < cz ? c : cz;
                    if (c < best) { best = c; kb = k; }
                }
#endif
            }
            else {
#ifdef FQ_NEON
                static const int32_t init_k[4] = { 1, 2, 3, 4 };
                float32x4_t const vdl = vdupq_n_f32(dl);
                float32x4_t const vlp = vdupq_n_f32(lpks);
                float32x4_t const vcz = vdupq_n_f32(cz);
                uint32x4_t const vvx = vdupq_n_u32((uint32_t) vx);
                int32x4_t const vk4 = vdupq_n_s32(4);
                float32x4_t vb = vcz;
                int32x4_t vbi = vdupq_n_s32(0), vck = vld1q_s32(init_k);
                for (k = 1; k + 4 <= km; k += 4) {
                    float32x4_t c = vfmaq_f32(vfmaq_f32(vld1q_f32(d0 + k), vdl, vld1q_f32(f0 + k)), vlp, vld1q_f32(q0 + k));
                    float32x4_t const cx = vfmaq_f32(vfmaq_f32(vld1q_f32(dx + k), vdl, vld1q_f32(fx + k)), vlp, vld1q_f32(qx + k));
                    uint32x4_t const mx = vcltq_f32(cx, c);
                    uint32x4_t const bv = vandq_u32(mx, vvx);
                    uint32x4_t lt;
                    c = vbslq_f32(mx, cx, c);
                    lt = vcltq_f32(c, vb);
                    vst1q_f32(C + k, vminq_f32(c, vcz));
                    vb = vbslq_f32(lt, c, vb);
                    vbi = vbslq_s32(lt, vck, vbi);
                    vck = vaddq_s32(vck, vk4);
                    {
                        uint16x4_t const b16 = vmovn_u32(bv);
                        uint8x8_t const b8 = vmovn_u16(vcombine_u16(b16, b16));
                        uint32_t const w = vget_lane_u32(vreinterpret_u32_u8(b8), 0);
                        memcpy(var + k, &w, 4);
                    }
                }
                {
                    float   b_arr[4];
                    int32_t k_arr[4];
                    int     lane;
                    vst1q_f32(b_arr, vb);
                    vst1q_s32(k_arr, vbi);
                    for (lane = 0; lane < 4; lane++)
                        if (b_arr[lane] < best || (b_arr[lane] == best && k_arr[lane] < kb)) {
                            best = b_arr[lane];
                            kb = k_arr[lane];
                        }
                }
                for (; k < km; k++) {
                    float   c = d0[k] + dl * f0[k] + lpks * q0[k];
                    float const cx = dx[k] + dl * fx[k] + lpks * qx[k];
                    int     bv = 0;
                    if (cx < c) { c = cx; bv = vx; }
                    var[k] = (unsigned char) bv;
                    C[k] = c < cz ? c : cz;
                    if (c < best) { best = c; kb = k; }
                }
#else
                for (k = 1; k < km; k++) {
                    float   c = d0[k] + dl * f0[k] + lpks * q0[k];
                    float const cx = dx[k] + dl * fx[k] + lpks * qx[k];
                    int     bv = 0;
                    if (cx < c) { c = cx; bv = vx; }
                    var[k] = (unsigned char) bv;
                    C[k] = c < cz ? c : cz;
                    if (c < best) { best = c; kb = k; }
                }
#endif
            }
            if (kb > 0 && u->szero[b] - kb > sbest)
                sbest = u->szero[b] - kb;
            continue;
        }
        /* General path: 3-way (v0+v1+v2) or any subset with v3; strictly guard unpopulated variants */
        {
            const float *restrict d1 = u->dist[1][b], *restrict d2 = u->dist[2][b], *restrict d3 = u->dist[3][b];
            int const has1 = (hv & 2) != 0, has2 = (hv & 4) != 0, has3 = (hv & 8) != 0;
            if (one_term) {
                const float *restrict q0 = has_p ? u->fbp[0][b] : u->fb[0][b];
                const float *restrict q1 = has_p ? u->fbp[1][b] : u->fb[1][b];
                const float *restrict q2 = has_p ? u->fbp[2][b] : u->fb[2][b];
                const float *restrict q3 = has_p ? u->fbp[3][b] : u->fb[3][b];
#ifdef FQ_NEON
                float32x4_t const vlam = vdupq_n_f32(lambda);
                float32x4_t const vcz = vdupq_n_f32(cz);
                uint32x4_t const v1 = vdupq_n_u32(1), v2 = vdupq_n_u32(2), v3 = vdupq_n_u32(3);
                for (k = 1; k + 4 <= km; k += 4) {
                    float32x4_t c = vfmaq_f32(vld1q_f32(d0 + k), vlam, vld1q_f32(q0 + k));
                    uint32x4_t bv = vdupq_n_u32(0);
                    if (has1) {
                        float32x4_t const c1 = vfmaq_f32(vld1q_f32(d1 + k), vlam, vld1q_f32(q1 + k));
                        uint32x4_t const m1 = vcltq_f32(c1, c);
                        bv = vbslq_u32(m1, v1, bv);
                        c = vbslq_f32(m1, c1, c);
                    }
                    if (has2) {
                        float32x4_t const c2 = vfmaq_f32(vld1q_f32(d2 + k), vlam, vld1q_f32(q2 + k));
                        uint32x4_t const m2 = vcltq_f32(c2, c);
                        bv = vbslq_u32(m2, v2, bv);
                        c = vbslq_f32(m2, c2, c);
                    }
                    if (has3) {
                        float32x4_t const c3 = vfmaq_f32(vld1q_f32(d3 + k), vlam, vld1q_f32(q3 + k));
                        uint32x4_t const m3 = vcltq_f32(c3, c);
                        bv = vbslq_u32(m3, v3, bv);
                        c = vbslq_f32(m3, c3, c);
                    }
                    vst1q_f32(C + k, vminq_f32(c, vcz));
                    {
                        uint16x4_t const b16 = vmovn_u32(bv);
                        uint8x8_t const b8 = vmovn_u16(vcombine_u16(b16, b16));
                        uint32_t const w = vget_lane_u32(vreinterpret_u32_u8(b8), 0);
                        memcpy(var + k, &w, 4);
                    }
                }
                for (; k < km; k++) {
#else
                for (k = 1; k < km; k++) {
#endif
                    float   c = d0[k] + lambda * q0[k];
                    int     bv = 0;
                    if (has1) {
                        float const c1 = d1[k] + lambda * q1[k];
                        if (c1 < c) { c = c1; bv = 1; }
                    }
                    if (has2) {
                        float const c2 = d2[k] + lambda * q2[k];
                        if (c2 < c) { c = c2; bv = 2; }
                    }
                    if (has3) {
                        float const c3 = d3[k] + lambda * q3[k];
                        if (c3 < c) { c = c3; bv = 3; }
                    }
                    var[k] = (unsigned char) bv;
                    C[k] = c < cz ? c : cz;
                }
            }
            else {
                const float *restrict f0 = u->fb[0][b], *restrict f1 = u->fb[1][b];
                const float *restrict f2 = u->fb[2][b], *restrict f3 = u->fb[3][b];
                const float *restrict q0 = u->fbp[0][b], *restrict q1 = u->fbp[1][b];
                const float *restrict q2 = u->fbp[2][b], *restrict q3 = u->fbp[3][b];
#ifdef FQ_NEON
                float32x4_t const vdl = vdupq_n_f32(dl);
                float32x4_t const vlp = vdupq_n_f32(lpks);
                float32x4_t const vcz = vdupq_n_f32(cz);
                uint32x4_t const v1 = vdupq_n_u32(1), v2 = vdupq_n_u32(2), v3 = vdupq_n_u32(3);
                for (k = 1; k + 4 <= km; k += 4) {
                    float32x4_t c = vfmaq_f32(vfmaq_f32(vld1q_f32(d0 + k), vdl, vld1q_f32(f0 + k)), vlp, vld1q_f32(q0 + k));
                    uint32x4_t bv = vdupq_n_u32(0);
                    if (has1) {
                        float32x4_t const c1 = vfmaq_f32(vfmaq_f32(vld1q_f32(d1 + k), vdl, vld1q_f32(f1 + k)), vlp, vld1q_f32(q1 + k));
                        uint32x4_t const m1 = vcltq_f32(c1, c);
                        bv = vbslq_u32(m1, v1, bv);
                        c = vbslq_f32(m1, c1, c);
                    }
                    if (has2) {
                        float32x4_t const c2 = vfmaq_f32(vfmaq_f32(vld1q_f32(d2 + k), vdl, vld1q_f32(f2 + k)), vlp, vld1q_f32(q2 + k));
                        uint32x4_t const m2 = vcltq_f32(c2, c);
                        bv = vbslq_u32(m2, v2, bv);
                        c = vbslq_f32(m2, c2, c);
                    }
                    if (has3) {
                        float32x4_t const c3 = vfmaq_f32(vfmaq_f32(vld1q_f32(d3 + k), vdl, vld1q_f32(f3 + k)), vlp, vld1q_f32(q3 + k));
                        uint32x4_t const m3 = vcltq_f32(c3, c);
                        bv = vbslq_u32(m3, v3, bv);
                        c = vbslq_f32(m3, c3, c);
                    }
                    vst1q_f32(C + k, vminq_f32(c, vcz));
                    {
                        uint16x4_t const b16 = vmovn_u32(bv);
                        uint8x8_t const b8 = vmovn_u16(vcombine_u16(b16, b16));
                        uint32_t const w = vget_lane_u32(vreinterpret_u32_u8(b8), 0);
                        memcpy(var + k, &w, 4);
                    }
                }
                for (; k < km; k++) {
#else
                for (k = 1; k < km; k++) {
#endif
                    float   c = d0[k] + dl * f0[k] + lpks * q0[k];
                    int     bv = 0;
                    if (has1) {
                        float const c1 = d1[k] + dl * f1[k] + lpks * q1[k];
                        if (c1 < c) { c = c1; bv = 1; }
                    }
                    if (has2) {
                        float const c2 = d2[k] + dl * f2[k] + lpks * q2[k];
                        if (c2 < c) { c = c2; bv = 2; }
                    }
                    if (has3) {
                        float const c3 = d3[k] + dl * f3[k] + lpks * q3[k];
                        if (c3 < c) { c = c3; bv = 3; }
                    }
                    var[k] = (unsigned char) bv;
                    C[k] = c < cz ? c : cz;
                }
            }
            for (k = 1; k < km; k++)
                if (C[k] < best) {
                    best = C[k];
                    kb = k;
                }
            if (kb > 0 && u->szero[b] - kb > sbest)
                sbest = u->szero[b] - kb;
        }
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
static uint64_t
fq_min_tables(const fq_unit * u, fq_scratch * sc, int ghi, int nj, int ng)
{
    int     b, mi, c, j;
    int const use_l = (!u->is_short && u->nb <= 22 && nj <= FQ_MW_L);
    uint64_t active_mask = 0;
    sc->use_long_m = use_l;
    for (b = 0; b < u->nb; b++) {
        float  *restrict e = use_l ? sc->M_long[b][0] : sc->M_short[b][0];
        const float *const C = u->C[b];
        float const c0 = C[0];
        int const k0 = u->szero[b] - ghi; /* table entry at j = 0 */
        int     njb = nj, j1, j2;
        if (u->kmax[b] <= 1)
            continue;
        if (!u->is_short) {
            if (b >= u->nsf)
                njb = ng;
            else if (b >= 11)
                njb = Min(nj, ng + 32 + 4 * pretab[b]);
            else
                njb = Min(nj, ng + 64);
        }
        j1 = 1 - k0;
        j2 = u->kmax[b] - k0; /* j1 <= j < j2 is inside the table */
        if (j1 < 0)
            j1 = 0;
        if (j1 > njb)
            j1 = njb;
        if (j2 > njb)
            j2 = njb;
        if (j2 <= j1)
            continue; /* band is identically c0 across entire reachable gain window */
        active_mask |= (1ULL << b);
#ifdef FQ_NEON
        {
            float32x4_t const vc0 = vdupq_n_f32(c0);
            for (j = 0; j + 4 <= j1; j += 4)
                vst1q_f32(e + j, vc0);
            for (; j < j1; j++)
                e[j] = c0;
            if (j2 > j1)
                memcpy(e + j1, C + k0 + j1, (size_t) (j2 - j1) * sizeof(float));
            for (j = j2; j + 4 <= njb; j += 4)
                vst1q_f32(e + j, vc0);
            for (; j < njb; j++)
                e[j] = c0;
        }
#else
        for (j = 0; j < j1; j++)
            e[j] = c0;
        for (; j < j2; j++)
            e[j] = C[k0 + j];
        for (; j < njb; j++)
            e[j] = c0;
#endif
        if (b < u->nsf) {
            int const ncap = u->is_short ? (b < 18 ? 4 : 3) : (b < 11 ? 4 : 3);
#ifdef FQ_NEON
            if (use_l && ng <= 16 && njb >= (b < 11 ? 76 : (((ng + 4 * pretab[b] + 3) & ~3) + 28))) {
                /* Register-fused NEON min-tables for long blocks (ng <= 16):
                   - Uses vextq_f32 for off=2 (zero unaligned loads!)
                   - Keeps intermediate c=1..3 levels in registers (zero store-to-load stalls!)
                   - Stores ONLY the [0..n_out-1] slices that fqi_search actually reads (~60% fewer stores!). */
                if (b < 11) {
                    /* ncap == 4, pretab[b] == 0: fqi_search only reads [0..15] (4 vecs) of rows 1..8! */
                    float32x4_t m1[11], m2[10], m3[8];
                    float32x4_t m5[18], m6[16], m7[12];
                    int     v;
                    /* mi = 0: off = 2, 4, 8, 16 */
                    {
                        float32x4_t ev = vld1q_f32(e);
                        for (v = 0; v < 11; v++) {
                            float32x4_t const en = vld1q_f32(e + (v + 1) * 4);
                            m1[v] = vminq_f32(ev, vextq_f32(ev, en, 2));
                            ev = en;
                        }
                        for (v = 0; v < 4; v++) vst1q_f32(sc->M_long[b][1] + v * 4, m1[v]);
                        for (v = 0; v < 10; v++) m2[v] = vminq_f32(m1[v], m1[v + 1]);
                        for (v = 0; v < 4; v++) vst1q_f32(sc->M_long[b][2] + v * 4, m2[v]);
                        for (v = 0; v < 8; v++) m3[v] = vminq_f32(m2[v], m2[v + 2]);
                        for (v = 0; v < 4; v++) vst1q_f32(sc->M_long[b][3] + v * 4, m3[v]);
                        for (v = 0; v < 4; v++) vst1q_f32(sc->M_long[b][4] + v * 4, vminq_f32(m3[v], m3[v + 4]));
                    }
                    /* mi = 1: off = 4, 8, 16, 32 */
                    {
                        float32x4_t ev = vld1q_f32(e);
                        for (v = 0; v < 18; v++) {
                            float32x4_t const en = vld1q_f32(e + (v + 1) * 4);
                            m5[v] = vminq_f32(ev, en);
                            ev = en;
                        }
                        for (v = 0; v < 4; v++) vst1q_f32(sc->M_long[b][5] + v * 4, m5[v]);
                        for (v = 0; v < 16; v++) m6[v] = vminq_f32(m5[v], m5[v + 2]);
                        for (v = 0; v < 4; v++) vst1q_f32(sc->M_long[b][6] + v * 4, m6[v]);
                        for (v = 0; v < 12; v++) m7[v] = vminq_f32(m6[v], m6[v + 4]);
                        for (v = 0; v < 4; v++) vst1q_f32(sc->M_long[b][7] + v * 4, m7[v]);
                        for (v = 0; v < 4; v++) vst1q_f32(sc->M_long[b][8] + v * 4, vminq_f32(m7[v], m7[v + 8]));
                    }
                }
                else {
                    /* b >= 11: ncap == 3, pretab[b] in {1, 2, 3} */
                    int const ov0 = (ng + 2 * pretab[b] + 3) >> 2; /* <= 6 */
                    int const ov1 = (ng + 4 * pretab[b] + 3) >> 2; /* <= 7 */
                    float32x4_t m1[9], m2[8];
                    float32x4_t m5[13], m6[11];
                    int     v;
                    /* mi = 0: off = 2, 4, 8 */
                    {
                        float32x4_t ev = vld1q_f32(e);
                        for (v = 0; v < ov0 + 3; v++) {
                            float32x4_t const en = vld1q_f32(e + (v + 1) * 4);
                            m1[v] = vminq_f32(ev, vextq_f32(ev, en, 2));
                            ev = en;
                        }
                        for (v = 0; v < ov0; v++) vst1q_f32(sc->M_long[b][1] + v * 4, m1[v]);
                        for (v = 0; v < ov0 + 2; v++) m2[v] = vminq_f32(m1[v], m1[v + 1]);
                        for (v = 0; v < ov0; v++) vst1q_f32(sc->M_long[b][2] + v * 4, m2[v]);
                        for (v = 0; v < ov0; v++) vst1q_f32(sc->M_long[b][3] + v * 4, vminq_f32(m2[v], m2[v + 2]));
                    }
                    /* mi = 1: off = 4, 8, 16 */
                    {
                        float32x4_t ev = vld1q_f32(e);
                        for (v = 0; v < ov1 + 6; v++) {
                            float32x4_t const en = vld1q_f32(e + (v + 1) * 4);
                            m5[v] = vminq_f32(ev, en);
                            ev = en;
                        }
                        for (v = 0; v < ov1; v++) vst1q_f32(sc->M_long[b][5] + v * 4, m5[v]);
                        for (v = 0; v < ov1 + 4; v++) m6[v] = vminq_f32(m5[v], m5[v + 2]);
                        for (v = 0; v < ov1; v++) vst1q_f32(sc->M_long[b][6] + v * 4, m6[v]);
                        for (v = 0; v < ov1; v++) vst1q_f32(sc->M_long[b][7] + v * 4, vminq_f32(m6[v], m6[v + 4]));
                    }
                }
                continue;
            }
#endif
            for (mi = 0; mi < 2; mi++) {
                int     n[5];
                n[ncap] = ng + (u->is_short ? 56 : (2 << mi) * pretab[b]);
                for (c = ncap; c > 1; c--)
                    n[c - 1] = n[c] + ((2 << mi) << (c - 1));
                for (c = 1; c <= ncap; c++) {
                    int const off = (2 << mi) << (c - 1);
                    int const srow = (c == 1) ? 0 : (mi * 4 + c - 1);
                    int const drow = mi * 4 + c;
                    const float *restrict src = use_l ? sc->M_long[b][srow] : sc->M_short[b][srow];
                    float  *restrict m = use_l ? sc->M_long[b][drow] : sc->M_short[b][drow];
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
    return active_mask;
}

/* the row of level c of band b for the multiplier index mi */
static inline const float *
fq_row(const fq_scratch * sc, int mi, int c, int b)
{
    int const row = (c == 0) ? 0 : (mi * 4 + c);
    return sc->use_long_m ? sc->M_long[b][row] : sc->M_short[b][row];
}

/*
 * The search proper. gfix is the number of global gains the vector loops run
 * over if it is known when compiling (the loops then need no counters), or 0;
 * returns 0 if the unit has more gains than that.
 */
static inline __attribute__((always_inline)) int
fqi_search(const flame_params_t * fp, const fq_unit * u, fq_scratch * sc, float lambda, const int *sf0,
           unsigned int zero0_mask, int slen1_0, int slen2_0,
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
    {
    uint64_t const active_mask = fq_min_tables(u, sc, ghi, GP + (u->is_short ? 56 : 12) + FQ_MOFF, GP);

    if (!u->is_short) {
        /* sf0: the scalefactors of the first granule, which each of the four
           scfsi classes of bands may reuse at no cost in bits */
        int const nshare = sf0 ? 16 : 1;
        int const npre = ((active_mask >> 11) & 0x3ffULL) ? 2 : 1;
        float   c3[FQ_GMAX];
        float   z_const = 0.0f;
        for (b = 0; b < u->nb; b++)
            if (!((active_mask >> b) & 1ULL))
                z_const += u->C[b][0];
        for (jg = 0; jg < GP; jg++)
            c3[jg] = z_const;
        for (b = u->nsf; b < u->nb; b++) {
            if (!((active_mask >> b) & 1ULL))
                continue;
            {
                const float *restrict row = fq_row(sc, 0, 0, b);
                for (jg = 0; jg < GP; jg++)
                    c3[jg] += row[jg];
            }
        }
        for (scale = 0; scale < 2; scale++) {
            int const mult = 2 << scale;
            /* the sums over the bands for all global gains at once: jg = ghi - g */
            float   T[4][5][FQ_GMAX], sh[4][FQ_GMAX];
            float   h1[5][FQ_GMAX];
            int     s1[5][FQ_GMAX];
            for (pre = 0; pre < npre; pre++) {
                int     cl, c;
                /* the first two classes of bands have no preemphasis: what
                   was summed for them without it serves again */
                for (cl = pre ? 2 : 0; cl < 4; cl++) {
                    int const nc = cl < 2 ? 5 : 4;
#ifdef FQ_NEON
                    if (gfix == 16) {
                        int const b_lo = scfsi_band[cl];
                        int const b_hi = Min(scfsi_band[cl + 1], u->nsf);
                        for (c = 0; c < nc; c++) {
                            float32x4_t t0 = vdupq_n_f32(0.0f), t1 = vdupq_n_f32(0.0f);
                            float32x4_t t2 = vdupq_n_f32(0.0f), t3 = vdupq_n_f32(0.0f);
                            for (b = b_lo; b < b_hi; b++) {
                                if (!((active_mask >> b) & 1ULL))
                                    continue;
                                {
                                    const float *restrict row = fq_row(sc, scale, c, b) + mult * pre * pretab[b];
                                    t0 = vaddq_f32(t0, vld1q_f32(row));
                                    t1 = vaddq_f32(t1, vld1q_f32(row + 4));
                                    t2 = vaddq_f32(t2, vld1q_f32(row + 8));
                                    t3 = vaddq_f32(t3, vld1q_f32(row + 12));
                                }
                            }
                            {
                                float  *restrict t = T[cl][c];
                                vst1q_f32(t, t0); vst1q_f32(t + 4, t1);
                                vst1q_f32(t + 8, t2); vst1q_f32(t + 12, t3);
                            }
                        }
                        if (sf0) {
                            float32x4_t s0 = vdupq_n_f32(0.0f), s1v = vdupq_n_f32(0.0f);
                            float32x4_t s2v = vdupq_n_f32(0.0f), s3v = vdupq_n_f32(0.0f);
                            for (b = b_lo; b < b_hi; b++) {
                                if (!((active_mask >> b) & 1ULL))
                                    continue;
                                {
                                    int const off = mult * pre * pretab[b];
                                    const float *restrict row = ((zero0_mask >> b) & 1)
                                        ? (fq_row(sc, scale, b < 11 ? slen1_0 : slen2_0, b) + off)
                                        : (fq_row(sc, 0, 0, b) + off + mult * sf0[b]);
                                    s0 = vaddq_f32(s0, vld1q_f32(row));
                                    s1v = vaddq_f32(s1v, vld1q_f32(row + 4));
                                    s2v = vaddq_f32(s2v, vld1q_f32(row + 8));
                                    s3v = vaddq_f32(s3v, vld1q_f32(row + 12));
                                }
                            }
                            {
                                float  *restrict t = sh[cl];
                                vst1q_f32(t, s0); vst1q_f32(t + 4, s1v);
                                vst1q_f32(t + 8, s2v); vst1q_f32(t + 12, s3v);
                            }
                        }
                    }
                    else
#endif
                    {
                        for (c = 0; c < nc; c++)
                            for (jg = 0; jg < GP; jg++)
                                T[cl][c][jg] = 0;
                        if (sf0)
                            for (jg = 0; jg < GP; jg++)
                                sh[cl][jg] = 0;
                        for (b = scfsi_band[cl]; b < scfsi_band[cl + 1] && b < u->nsf; b++) {
                            int const off = mult * pre * pretab[b];
                            if (!((active_mask >> b) & 1ULL))
                                continue;
                            for (c = 0; c < nc; c++) {
                                const float *restrict row = fq_row(sc, scale, c, b) + off;
                                float  *restrict t = T[cl][c];
                                for (jg = 0; jg < GP; jg++)
                                    t[jg] += row[jg];
                            }
                            if (sf0) {
                                const float *restrict row;
                                if ((zero0_mask >> b) & 1)
                                    row = fq_row(sc, scale, b < 11 ? slen1_0 : slen2_0, b) + off;
                                else
                                    row = fq_row(sc, 0, 0, b) + off + mult * sf0[b];
                                float  *restrict t = sh[cl];
                                for (jg = 0; jg < GP; jg++)
                                    t[jg] += row[jg];
                            }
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
#ifdef FQ_NEON
                        if (gfix == 16) {
                            float32x4_t const vc0 = vdupq_n_f32(lambda * (float) (i * 11));
                            if (nshare > 1) {
                                float32x4_t const vc1 = vdupq_n_f32(lambda * (float) (i * 5));
                                float32x4_t const vc2 = vdupq_n_f32(lambda * (float) (i * 6));
                                int32x4_t const vs1 = vdupq_n_s32(1), vs2 = vdupq_n_s32(2), vs3 = vdupq_n_s32(3);
                                for (jg = 0; jg < 16; jg += 4) {
                                    float32x4_t const vt0 = vld1q_f32(t0 + jg), vt1 = vld1q_f32(t1 + jg);
                                    float32x4_t const va0 = vld1q_f32(a0 + jg), va1 = vld1q_f32(a1 + jg);
                                    float32x4_t hh = vaddq_f32(vaddq_f32(vt0, vt1), vc0);
                                    float32x4_t const v1 = vaddq_f32(vaddq_f32(va0, vt1), vc1);
                                    float32x4_t const v2 = vaddq_f32(vaddq_f32(vt0, va1), vc2);
                                    float32x4_t const v3 = vaddq_f32(va0, va1);
                                    uint32x4_t m1 = vcltq_f32(v1, hh);
                                    int32x4_t ss = vandq_s32(vreinterpretq_s32_u32(m1), vs1);
                                    hh = vbslq_f32(m1, v1, hh);
                                    uint32x4_t m2 = vcltq_f32(v2, hh);
                                    ss = vbslq_s32(m2, vs2, ss);
                                    hh = vbslq_f32(m2, v2, hh);
                                    uint32x4_t m3 = vcltq_f32(v3, hh);
                                    ss = vbslq_s32(m3, vs3, ss);
                                    hh = vbslq_f32(m3, v3, hh);
                                    vst1q_f32(h + jg, hh);
                                    vst1q_s32(sx + jg, ss);
                                }
                            }
                            else {
                                for (jg = 0; jg < 16; jg += 4)
                                    vst1q_f32(h + jg, vaddq_f32(vaddq_f32(vld1q_f32(t0 + jg), vld1q_f32(t1 + jg)), vc0));
                            }
                        }
                        else
#endif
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
                            for (jg = 0; jg < GP; jg++)
                                h[jg] = t0[jg] + t1[jg] + lambda * (i * 11);
                    }
                    for (i = 0; i < 4; i++) {
                        const float *restrict t0 = T[2][i], *restrict t1 = T[3][i];
                        const float *restrict a0 = sh[2], *restrict a1 = sh[3];
                        float  *restrict h = h2[i];
                        int    *restrict sx = s2[i];
#ifdef FQ_NEON
                        if (gfix == 16) {
                            float32x4_t const vc0 = vdupq_n_f32(lambda * (float) (i * 10));
                            if (nshare > 1) {
                                float32x4_t const vc1 = vdupq_n_f32(lambda * (float) (i * 5));
                                int32x4_t const vs1 = vdupq_n_s32(1), vs2 = vdupq_n_s32(2), vs3 = vdupq_n_s32(3);
                                for (jg = 0; jg < 16; jg += 4) {
                                    float32x4_t const vt0 = vld1q_f32(t0 + jg), vt1 = vld1q_f32(t1 + jg);
                                    float32x4_t const va0 = vld1q_f32(a0 + jg), va1 = vld1q_f32(a1 + jg);
                                    float32x4_t hh = vaddq_f32(vaddq_f32(vt0, vt1), vc0);
                                    float32x4_t const v1 = vaddq_f32(vaddq_f32(va0, vt1), vc1);
                                    float32x4_t const v2 = vaddq_f32(vaddq_f32(vt0, va1), vc1);
                                    float32x4_t const v3 = vaddq_f32(va0, va1);
                                    uint32x4_t m1 = vcltq_f32(v1, hh);
                                    int32x4_t ss = vandq_s32(vreinterpretq_s32_u32(m1), vs1);
                                    hh = vbslq_f32(m1, v1, hh);
                                    uint32x4_t m2 = vcltq_f32(v2, hh);
                                    ss = vbslq_s32(m2, vs2, ss);
                                    hh = vbslq_f32(m2, v2, hh);
                                    uint32x4_t m3 = vcltq_f32(v3, hh);
                                    ss = vbslq_s32(m3, vs3, ss);
                                    hh = vbslq_f32(m3, v3, hh);
                                    vst1q_f32(h + jg, hh);
                                    vst1q_s32(sx + jg, ss);
                                }
                            }
                            else {
                                for (jg = 0; jg < 16; jg += 4)
                                    vst1q_f32(h + jg, vaddq_f32(vaddq_f32(vld1q_f32(t0 + jg), vld1q_f32(t1 + jg)), vc0));
                            }
                        }
                        else
#endif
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
                            for (jg = 0; jg < GP; jg++)
                                h[jg] = t0[jg] + t1[jg] + lambda * (i * 10);
                    }
                    /* the best pair of lengths for every global gain; c3[jg] hoisted out of k-loop */
#ifdef FQ_NEON
                    if (gfix == 16) {
                        float32x4_t j0 = vdupq_n_f32(FQ_BIG), j1 = vdupq_n_f32(FQ_BIG);
                        float32x4_t j2 = vdupq_n_f32(FQ_BIG), j3 = vdupq_n_f32(FQ_BIG);
                        int32x4_t k0 = vdupq_n_s32(0), k1 = vdupq_n_s32(0);
                        int32x4_t k2 = vdupq_n_s32(0), k3 = vdupq_n_s32(0);
                        for (k = 0; k < 16; k++) {
                            const float *restrict a = h1[fq_slen1[k]], *restrict bb = h2[fq_slen2[k]];
                            int32x4_t const vk = vdupq_n_s32(k);
                            float32x4_t const v0 = vaddq_f32(vld1q_f32(a), vld1q_f32(bb));
                            float32x4_t const v1 = vaddq_f32(vld1q_f32(a + 4), vld1q_f32(bb + 4));
                            float32x4_t const v2 = vaddq_f32(vld1q_f32(a + 8), vld1q_f32(bb + 8));
                            float32x4_t const v3 = vaddq_f32(vld1q_f32(a + 12), vld1q_f32(bb + 12));
                            uint32x4_t const m0 = vcltq_f32(v0, j0), m1 = vcltq_f32(v1, j1);
                            uint32x4_t const m2 = vcltq_f32(v2, j2), m3 = vcltq_f32(v3, j3);
                            j0 = vbslq_f32(m0, v0, j0); k0 = vbslq_s32(m0, vk, k0);
                            j1 = vbslq_f32(m1, v1, j1); k1 = vbslq_s32(m1, vk, k1);
                            j2 = vbslq_f32(m2, v2, j2); k2 = vbslq_s32(m2, vk, k2);
                            j3 = vbslq_f32(m3, v3, j3); k3 = vbslq_s32(m3, vk, k3);
                        }
                        vst1q_f32(Jg,      vaddq_f32(j0, vld1q_f32(c3)));
                        vst1q_f32(Jg + 4,  vaddq_f32(j1, vld1q_f32(c3 + 4)));
                        vst1q_f32(Jg + 8,  vaddq_f32(j2, vld1q_f32(c3 + 8)));
                        vst1q_f32(Jg + 12, vaddq_f32(j3, vld1q_f32(c3 + 12)));
                        vst1q_s32(kg,      k0);
                        vst1q_s32(kg + 4,  k1);
                        vst1q_s32(kg + 8,  k2);
                        vst1q_s32(kg + 12, k3);
                    }
                    else
#endif
                    {
                        for (jg = 0; jg < GP; jg++) {
                            Jg[jg] = FQ_BIG;
                            kg[jg] = 0;
                        }
                        for (k = 0; k < 16; k++) {
                            const float *restrict a = h1[fq_slen1[k]], *restrict bb = h2[fq_slen2[k]];
                            for (jg = 0; jg < GP; jg++) {
                                float const J = a[jg] + bb[jg];
                                kg[jg] = J < Jg[jg] ? k : kg[jg];
                                Jg[jg] = J < Jg[jg] ? J : Jg[jg];
                            }
                        }
                        for (jg = 0; jg < GP; jg++)
                            Jg[jg] += c3[jg];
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
                            out->share = (nshare > 1) ? (s1[fq_slen1[kg[jg]]][jg] | (s2[fq_slen2[kg[jg]]][jg] << 2)) : 0;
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
                    if ((out->share >> cl) & 1) {
                        if ((zero0_mask >> b) & 1) {
                            int const base = out->g - (b < 11 ? 0 : mult * out->pre * pretab[b]);
                            int const cap0 = b < 11 ? fq_cap1[slen1_0] : fq_cap2[slen2_0];
                            (void) fq_best_sf(u, b, base, mult, cap0, &sf);
                        }
                        else
                            sf = sf0[b];
                    }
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
                    for (b = w; b < 18 && b < u->nsf; b += 3) {
                        if (!((active_mask >> b) & 1ULL)) continue;
                        for (c = 0; c < 5; c++) {
                            const float *restrict row = fq_row(sc, scale, c, b) + off;
                            float  *restrict t = c1[c];
                            for (jg = 0; jg < GP; jg++)
                                t[jg] += row[jg];
                        }
                    }
                    for (; b < u->nsf; b += 3) {
                        if (!((active_mask >> b) & 1ULL)) continue;
                        for (c = 0; c < 4; c++) {
                            const float *restrict row = fq_row(sc, scale, c, b) + off;
                            float  *restrict t = c2[c];
                            for (jg = 0; jg < GP; jg++)
                                t[jg] += row[jg];
                        }
                    }
                    for (; b < u->nb; b += 3) {
                        if (!((active_mask >> b) & 1ULL)) continue;
                        {
                            const float *restrict row = fq_row(sc, 0, 0, b) + off;
                            for (jg = 0; jg < GP; jg++)
                                c3[jg] += row[jg];
                        }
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
                bits += (int) u->fb[out->v[b]][b][kk];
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
          unsigned int zero0_mask, int slen1_0, int slen2_0, fq_choice * out)
{
    if (!fqi_search(fp, u, sc, lambda, sf0, zero0_mask, slen1_0, slen2_0, out, 16))
        (void) fqi_search(fp, u, sc, lambda, sf0, zero0_mask, slen1_0, slen2_0, out, 0);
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
    int     tail_have;       /* classes whose partial tail [sfb[nfull]..tail_end) is cached */
    int     tail_end;
    int     m[SBMAX_l];      /* largest value of each band */
    uint64_t ps[7][SBMAX_l + 1];
    uint64_t tail_acc[7];
} fq_hctx;

static inline uint64_t
fq_hpairs(const int *ix, int a, int b, int c)
{
    uint64_t acc = 0;
    int     i;
    if (c < 6) {
        const uint64_t *const pack = fq_hpack[c];
        uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        for (i = a; i + 7 < b; i += 8) {
            a0 += pack[ix[i] * 16 + ix[i + 1]];
            a1 += pack[ix[i + 2] * 16 + ix[i + 3]];
            a2 += pack[ix[i + 4] * 16 + ix[i + 5]];
            a3 += pack[ix[i + 6] * 16 + ix[i + 7]];
        }
        acc = a0 + a1 + a2 + a3;
        for (; i < b; i += 2)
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
fq_hrange_t(fq_hctx * h, int s0, int s1, int end, int mx, int *tbl_out)
{
    static const int first[6] = { 1, 2, 5, 7, 10, 13 }, count[6] = { 1, 2, 2, 3, 3, 3 };
    int     c;
    uint64_t acc;
    if (mx == 0) {
        if (tbl_out)
            *tbl_out = 0;
        return 0;
    }
    c = mx > 15 ? 6 : fq_hclass[mx];
    if (!((h->have >> c) & 1))
        fq_hfill(h, c);
    acc = h->ps[c][s1] - h->ps[c][s0];
    if (end > h->sfb[s1]) {
        if (s1 == h->nfull && end == h->tail_end) {
            if (!((h->tail_have >> c) & 1)) {
                h->tail_acc[c] = fq_hpairs(h->ix, h->sfb[s1], end, c);
                h->tail_have |= 1 << c;
            }
            acc += h->tail_acc[c];
        }
        else
            acc += fq_hpairs(h->ix, h->sfb[s1], end, c);
    }
    if (c < 6) {
        int     bits = (int) (acc & FQ_HMASK), bt = 0;
        int const b1 = (int) ((acc >> 21) & FQ_HMASK), b2 = (int) (acc >> 42);
        if (b1 < bits) { bits = b1; bt = 1; }
        if (b2 < bits) { bits = b2; bt = 2; }
        if (tbl_out) {
            int const t = first[c] + Min(bt, count[c] - 1);
            *tbl_out = (t == 14) ? 16 : t;
        }
        return bits;
    }
    else {
        /* the tables whose escapes are long enough, as choose_table() picks them */
        int const lin = mx - 15, n = (int) (acc >> 42);
        int     t1, t2, b1, b2;
        fq_esc_tables(lin, &t1, &t2);
        b1 = (int) (acc & FQ_HMASK) + n * (int) ht[t1].xlen;
        b2 = (int) ((acc >> 21) & FQ_HMASK) + n * (int) ht[t2].xlen;
        if (b1 > b2) {
            if (tbl_out) *tbl_out = t2;
            return b2;
        }
        if (tbl_out) *tbl_out = t1;
        return b1;
    }
}

static inline int
fq_hrange(fq_hctx * h, int s0, int s1, int end, int mx)
{
    return fq_hrange_t(h, s0, s1, end, mx, NULL);
}

/* Fast whole-band range bit counter (no tail, no layout output) for fq_huff_bits_ex r0/r1 search */
static inline int
fq_hrange_whole_ex(fq_hctx * h, int s0, int s1, int mx)
{
    int     c;
    uint64_t acc;
    if (mx == 0)
        return 0;
    c = mx > 15 ? 6 : fq_hclass[mx];
    if (!((h->have >> c) & 1))
        fq_hfill(h, c);
    acc = h->ps[c][s1] - h->ps[c][s0];
    if (c < 6) {
        int     bits = (int) (acc & FQ_HMASK);
        int const b1 = (int) ((acc >> 21) & FQ_HMASK), b2 = (int) (acc >> 42);
        bits = b1 < bits ? b1 : bits;
        bits = b2 < bits ? b2 : bits;
        return bits;
    }
    else {
        int const lin = mx - 15, n = (int) (acc >> 42);
        int     t1, t2, b1, b2;
        fq_esc_tables(lin, &t1, &t2);
        b1 = (int) (acc & FQ_HMASK) + n * (int) ht[t1].xlen;
        b2 = (int) ((acc >> 21) & FQ_HMASK) + n * (int) ht[t2].xlen;
        return b1 > b2 ? b2 : b1;
    }
}

/* recalc_divide_sub(): the best split with the last region ending at bigv */
static int
fq_hdivide_ex(fq_hctx * h, const int *r01, const int *r01_r0, const int *r01_t0, const int *r01_t1,
              int bigv, int count1, int c1bits, int c1tbl, int best, fq_hlayout * lo)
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
        int     bits, t2 = 0;
        if (h->sfb[r2] >= bigv)
            break;
        bits = r01[r2 - 2] + c1bits;
        if (best <= bits)
            break;
        bits += fq_hrange_t(h, r2, nfull, bigv, tmax[r2], lo ? &t2 : NULL);
        if (best <= bits)
            continue;
        best = bits;
        if (lo) {
            lo->bigv = bigv;
            lo->c1_end = count1;
            lo->c1tbl = c1tbl;
            lo->c1bits = c1bits;
            lo->r0c = r01_r0[r2 - 2];
            lo->r1c = r2 - 2 - r01_r0[r2 - 2];
            lo->r0_end = h->sfb[r01_r0[r2 - 2] + 1];
            lo->r1_end = h->sfb[r2];
            lo->tbl[0] = r01_t0[r2 - 2];
            lo->tbl[1] = r01_t1[r2 - 2];
            lo->tbl[2] = t2;
        }
    }
    return best;
}

static int
fq_huff_bits_ex(const lame_internal_flags * gfc, const gr_info * gi, fq_hlayout * lo)
{
    const int *const ix = gi->quant.l3_enc;
    const int *const sfb = gfc->scalefac_band.l;
    fq_hctx h;
    int     r01[(REGION0_COUNT_LIMIT + REGION1_COUNT_LIMIT - 1)];
    int     r01_r0[(REGION0_COUNT_LIMIT + REGION1_COUNT_LIMIT - 1)];
    int     r01_t0[(REGION0_COUNT_LIMIT + REGION1_COUNT_LIMIT - 1)];
    int     r01_t1[(REGION0_COUNT_LIMIT + REGION1_COUNT_LIMIT - 1)];
    int     i, a1, a2, count1, bigv, c1bits, c1tbl, bits, best, s, r0, r1, r0c, r1c, mx;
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
    c1tbl = a1 > a2 ? 1 : 0;
    c1bits = c1tbl ? a2 : a1;
    bigv = i;
    if (bigv == 0) {
        if (lo) {
            memset(lo, 0, sizeof(*lo));
            lo->c1_end = count1;
            lo->c1tbl = c1tbl;
            lo->c1bits = c1bits;
        }
        return c1bits;
    }

    h.ix = ix;
    h.sfb = sfb;
    h.have = 0;
    h.tail_have = 0;
    h.tail_end = bigv;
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
    {
        int     t0 = 0, t1 = 0, t2 = 0;
        if (a2 < bigv)
            bits += fq_hrange_t(&h, r0c + r1c + 2, h.nfull, bigv, tmax[r0c + r1c + 2], lo ? &t2 : NULL);
        if (a1 >= bigv)
            bits += fq_hrange_t(&h, 0, h.nfull, bigv, tmax[0], lo ? &t0 : NULL);
        else {
            FQ_BMAX(0, r0c + 1, mx);
            bits += fq_hrange_t(&h, 0, r0c + 1, a1, mx, lo ? &t0 : NULL);
            if (a2 >= bigv)
                bits += fq_hrange_t(&h, r0c + 1, h.nfull, bigv, tmax[r0c + 1], lo ? &t1 : NULL);
            else {
                FQ_BMAX(r0c + 1, r0c + r1c + 2, mx);
                bits += fq_hrange_t(&h, r0c + 1, r0c + r1c + 2, a2, mx, lo ? &t1 : NULL);
            }
        }
        if (lo) {
            lo->bigv = bigv;
            lo->c1_end = count1;
            lo->c1tbl = c1tbl;
            lo->c1bits = c1bits;
            lo->r0c = r0c;
            lo->r1c = r1c;
            lo->r0_end = a1;
            lo->r1_end = a2;
            lo->tbl[0] = t0;
            lo->tbl[1] = t1;
            lo->tbl[2] = t2;
        }
    }
#undef FQ_BMAX
    best = bits;

    /* Fast exact r2-lower-bound pruned search when count1+2 cannot trigger (~90% of calls) */
    if ((unsigned int) (ix[bigv - 2] | ix[bigv - 1]) > 1 || count1 + 2 > SAMPLES_PER_GRANULE) {
        int     r2_hi = 1, r2, best_r0 = -1, best_r1 = -1;
        int     r2bits[SBMAX_l + 1], r2min[SBMAX_l + 1];
        while (r2_hi + 1 < SBMAX_l + 1 && sfb[r2_hi + 1] < bigv)
            r2_hi++;
        if (r2_hi >= 2) {
            for (r2 = 2; r2 <= r2_hi; r2++)
                r2bits[r2] = fq_hrange_t(&h, r2, h.nfull, bigv, tmax[r2], NULL);
            r2min[r2_hi] = r2bits[r2_hi];
            for (r2 = r2_hi - 1; r2 >= 2; r2--)
                r2min[r2] = r2bits[r2] < r2min[r2 + 1] ? r2bits[r2] : r2min[r2 + 1];
            mx = 0;
            for (r0 = 0; r0 < REGION0_COUNT_LIMIT; r0++) {
                int     r0bits, mx1 = 0, r2_lim;
                if (r0 + 2 > r2_hi)
                    break;
                mx = h.m[r0] > mx ? h.m[r0] : mx;
                r0bits = fq_hrange_whole_ex(&h, 0, r0 + 1, mx);
                if (r0bits + c1bits + r2min[r2_hi] >= best)
                    break;
                r2_lim = r0 + REGION1_COUNT_LIMIT + 1;
                if (r2_lim > r2_hi) r2_lim = r2_hi;
                if (r0bits + c1bits + r2min[r2_lim] >= best)
                    continue;
                for (r1 = 0; r1 < REGION1_COUNT_LIMIT; r1++) {
                    int const r2c = r0 + r1 + 2;
                    int     r1bits, tot;
                    if (r2c > r2_hi)
                        break;
                    mx1 = h.m[r0 + r1 + 1] > mx1 ? h.m[r0 + r1 + 1] : mx1;
                    r1bits = fq_hrange_whole_ex(&h, r0 + 1, r2c, mx1);
                    if (r0bits + r1bits + c1bits + r2min[r2_lim] >= best)
                        break;
                    tot = r0bits + r1bits + r2bits[r2c] + c1bits;
                    if (tot < best) {
                        best = tot;
                        best_r0 = r0;
                        best_r1 = r1;
                    }
                }
            }
            if (lo && best_r0 >= 0) {
                int     t0 = 0, t1 = 0, t2 = 0, mx0_w = 0, mx1_w = 0;
                int const r2_w = best_r0 + best_r1 + 2;
                for (s = 0; s < best_r0 + 1; s++)
                    mx0_w = h.m[s] > mx0_w ? h.m[s] : mx0_w;
                for (s = best_r0 + 1; s < r2_w; s++)
                    mx1_w = h.m[s] > mx1_w ? h.m[s] : mx1_w;
                (void) fq_hrange_t(&h, 0, best_r0 + 1, sfb[best_r0 + 1], mx0_w, &t0);
                (void) fq_hrange_t(&h, best_r0 + 1, r2_w, sfb[r2_w], mx1_w, &t1);
                (void) fq_hrange_t(&h, r2_w, h.nfull, bigv, tmax[r2_w], &t2);
                lo->bigv = bigv;
                lo->c1_end = count1;
                lo->c1tbl = c1tbl;
                lo->c1bits = c1bits;
                lo->r0c = best_r0;
                lo->r1c = best_r1;
                lo->r0_end = sfb[best_r0 + 1];
                lo->r1_end = sfb[r2_w];
                lo->tbl[0] = t0;
                lo->tbl[1] = t1;
                lo->tbl[2] = t2;
            }
        }
        return best;
    }

    /* best_huffman_divide(): recalc_divide_init() (count1+2 is possible here, so prune with min(c1bits, c1bits2)) */
    {
        int     i2 = count1 + 2, a1_2 = 0, a2_2 = 0, c1t2, c1bits2, c1_min;
        for (; i2 > bigv; i2 -= 4) {
            int const p = ((ix[i2 - 4] * 2 + ix[i2 - 3]) * 2 + ix[i2 - 2]) * 2 + ix[i2 - 1];
            a1_2 += t32l[p];
            a2_2 += t33l[p];
        }
        c1t2 = a1_2 > a2_2 ? 1 : 0;
        c1bits2 = c1t2 ? a2_2 : a1_2;
        c1_min = c1bits2 < c1bits ? c1bits2 : c1bits;
        for (r0 = 0; r0 < (REGION0_COUNT_LIMIT + REGION1_COUNT_LIMIT - 1); r0++)
            r01[r0] = LARGE_BITS;
        mx = 0;
        if (lo == NULL) {
            for (r0 = 0; r0 < REGION0_COUNT_LIMIT; r0++) {
                int     r0bits, mx1 = 0;
                if (sfb[r0 + 1] >= bigv)
                    break;
                mx = h.m[r0] > mx ? h.m[r0] : mx;
                r0bits = fq_hrange_whole_ex(&h, 0, r0 + 1, mx);
                if (r0bits + c1_min >= best)
                    break;
                for (r1 = 0; r1 < REGION1_COUNT_LIMIT; r1++) {
                    if (sfb[r0 + r1 + 2] >= bigv)
                        break;
                    mx1 = h.m[r0 + r1 + 1] > mx1 ? h.m[r0 + r1 + 1] : mx1;
                    bits = r0bits + fq_hrange_whole_ex(&h, r0 + 1, r0 + r1 + 2, mx1);
                    if (bits + c1_min >= best)
                        break;
                    if (r01[r0 + r1] > bits)
                        r01[r0 + r1] = bits;
                }
            }
        }
        else {
            for (r0 = 0; r0 < REGION0_COUNT_LIMIT; r0++) {
                int     r0bits, mx1 = 0, t0 = 0;
                if (sfb[r0 + 1] >= bigv)
                    break;
                mx = h.m[r0] > mx ? h.m[r0] : mx;
                r0bits = fq_hrange_t(&h, 0, r0 + 1, sfb[r0 + 1], mx, &t0);
                if (r0bits + c1_min >= best)
                    break;
                for (r1 = 0; r1 < REGION1_COUNT_LIMIT; r1++) {
                    int     t1 = 0;
                    if (sfb[r0 + r1 + 2] >= bigv)
                        break;
                    mx1 = h.m[r0 + r1 + 1] > mx1 ? h.m[r0 + r1 + 1] : mx1;
                    bits = r0bits + fq_hrange_t(&h, r0 + 1, r0 + r1 + 2, sfb[r0 + r1 + 2], mx1, &t1);
                    if (bits + c1_min >= best)
                        break;
                    if (r01[r0 + r1] > bits) {
                        r01[r0 + r1] = bits;
                        r01_r0[r0 + r1] = r0;
                        r01_t0[r0 + r1] = t0;
                        r01_t1[r0 + r1] = t1;
                    }
                }
            }
        }
        best = fq_hdivide_ex(&h, r01, r01_r0, r01_t0, r01_t1, bigv, count1, c1bits, c1tbl, best, lo);
        return fq_hdivide_ex(&h, r01, r01_r0, r01_t0, r01_t1, i2, count1 + 2, c1bits2, c1t2, best, lo);
    }
}

static int
fq_huff_bits(const lame_internal_flags * gfc, const gr_info * gi)
{
    return fq_huff_bits_ex(gfc, gi, NULL);
}

/*
 * Incremental per-band Huffman bit cache for NORM_TYPE long blocks.
 * Maintains per-band max values and per-class pair bit sums so modifying
 * a single band (e.g. during sf_polish or RDOQ Pass 4) only re-scans that
 * band's lines instead of all 576 lines.
 */
static void
fq_hcache_init(fq_hcache * hc, const int *ix, const int *sfb)
{
    int     s, i;
    hc->have_cls = 0;
    for (s = 0; s < SBMAX_l; s++) {
        int     mx = 0;
        for (i = sfb[s]; i < sfb[s + 1]; i++)
            mx = ix[i] > mx ? ix[i] : mx;
        hc->bm[s] = mx;
    }
}

static inline void
fq_hcache_update_band(fq_hcache * hc, const int *ix, const int *sfb, int b)
{
    int     i, c, mx = 0;
    for (i = sfb[b]; i < sfb[b + 1]; i++)
        mx = ix[i] > mx ? ix[i] : mx;
    hc->bm[b] = mx;
    for (c = 0; c < 7; c++) {
        if ((hc->have_cls >> c) & 1)
            hc->bacc[c][b] = (c == 6 || mx <= fq_hcmax[c]) ? fq_hpairs(ix, sfb[b], sfb[b + 1], c) : 0;
    }
}

static inline void
fq_hfill_cached(fq_hctx * h, fq_hcache * hc, int c)
{
    int     s;
    if (!((hc->have_cls >> c) & 1)) {
        for (s = 0; s < SBMAX_l; s++)
            hc->bacc[c][s] = (c == 6 || hc->bm[s] <= fq_hcmax[c]) ? fq_hpairs(h->ix, h->sfb[s], h->sfb[s + 1], c) : 0;
        hc->have_cls |= 1 << c;
    }
    h->ps[c][0] = 0;
    for (s = 0; s < h->nfull; s++)
        h->ps[c][s + 1] = h->ps[c][s] + hc->bacc[c][s];
    h->have |= 1 << c;
}

static inline int
fq_hrange_ct(fq_hctx * h, fq_hcache * hc, int s0, int s1, int end, int mx, int *tbl_out)
{
    static const int first[6] = { 1, 2, 5, 7, 10, 13 }, count[6] = { 1, 2, 2, 3, 3, 3 };
    int     c;
    uint64_t acc;
    if (mx == 0) {
        if (tbl_out)
            *tbl_out = 0;
        return 0;
    }
    c = mx > 15 ? 6 : fq_hclass[mx];
    if (!((h->have >> c) & 1))
        fq_hfill_cached(h, hc, c);
    acc = h->ps[c][s1] - h->ps[c][s0];
    if (end > h->sfb[s1]) {
        if (s1 == h->nfull && end == h->tail_end) {
            if (!((h->tail_have >> c) & 1)) {
                h->tail_acc[c] = fq_hpairs(h->ix, h->sfb[s1], end, c);
                h->tail_have |= 1 << c;
            }
            acc += h->tail_acc[c];
        }
        else
            acc += fq_hpairs(h->ix, h->sfb[s1], end, c);
    }
    if (c < 6) {
        int     bits = (int) (acc & FQ_HMASK), bt = 0;
        int const b1 = (int) ((acc >> 21) & FQ_HMASK), b2 = (int) (acc >> 42);
        if (b1 < bits) { bits = b1; bt = 1; }
        if (b2 < bits) { bits = b2; bt = 2; }
        if (tbl_out) {
            int const t = first[c] + Min(bt, count[c] - 1);
            *tbl_out = (t == 14) ? 16 : t;
        }
        return bits;
    }
    else {
        int const lin = mx - 15, n = (int) (acc >> 42);
        int     t1, t2, b1, b2;
        fq_esc_tables(lin, &t1, &t2);
        b1 = (int) (acc & FQ_HMASK) + n * (int) ht[t1].xlen;
        b2 = (int) ((acc >> 21) & FQ_HMASK) + n * (int) ht[t2].xlen;
        if (b1 > b2) {
            if (tbl_out) *tbl_out = t2;
            return b2;
        }
        if (tbl_out) *tbl_out = t1;
        return b1;
    }
}

/* Fast whole-band range bit counter (no tail, no layout output) for r0/r1 search */
static inline int
fq_hrange_whole_fast(fq_hctx * h, fq_hcache * hc, int s0, int s1, int mx)
{
    int     c;
    uint64_t acc;
    if (mx == 0)
        return 0;
    c = mx > 15 ? 6 : fq_hclass[mx];
    if (!((h->have >> c) & 1))
        fq_hfill_cached(h, hc, c);
    acc = h->ps[c][s1] - h->ps[c][s0];
    if (c < 6) {
        int     bits = (int) (acc & FQ_HMASK);
        int const b1 = (int) ((acc >> 21) & FQ_HMASK), b2 = (int) (acc >> 42);
        bits = b1 < bits ? b1 : bits;
        bits = b2 < bits ? b2 : bits;
        return bits;
    }
    else {
        int const lin = mx - 15, n = (int) (acc >> 42);
        int     t1, t2, b1, b2;
        fq_esc_tables(lin, &t1, &t2);
        b1 = (int) (acc & FQ_HMASK) + n * (int) ht[t1].xlen;
        b2 = (int) ((acc >> 21) & FQ_HMASK) + n * (int) ht[t2].xlen;
        return b1 > b2 ? b2 : b1;
    }
}

static int
fq_hdivide_ct(fq_hctx * h, fq_hcache * hc, const int *r01, const int *r01_r0, const int *r01_t0, const int *r01_t1,
              int bigv, int count1, int c1bits, int c1tbl, int best, fq_hlayout * lo)
{
    int     r2, nfull = 0, i, mx = 0;
    int     tmax[SBMAX_l + 1];
    while (nfull < h->nfull && h->sfb[nfull + 1] <= bigv)
        nfull++;
    for (i = h->sfb[nfull]; i < bigv; i++)
        mx = h->ix[i] > mx ? h->ix[i] : mx;
    tmax[nfull] = mx;
    for (r2 = nfull - 1; r2 >= 0; r2--)
        tmax[r2] = mx = h->m[r2] > mx ? h->m[r2] : mx;
    for (r2 = 2; r2 < SBMAX_l + 1; r2++) {
        int     bits, t2 = 0;
        if (h->sfb[r2] >= bigv)
            break;
        bits = r01[r2 - 2] + c1bits;
        if (best <= bits)
            break;
        bits += fq_hrange_ct(h, hc, r2, nfull, bigv, tmax[r2], lo ? &t2 : NULL);
        if (best <= bits)
            continue;
        best = bits;
        if (lo) {
            lo->bigv = bigv;
            lo->c1_end = count1;
            lo->c1tbl = c1tbl;
            lo->c1bits = c1bits;
            lo->r0c = r01_r0[r2 - 2];
            lo->r1c = r2 - 2 - r01_r0[r2 - 2];
            lo->r0_end = h->sfb[r01_r0[r2 - 2] + 1];
            lo->r1_end = h->sfb[r2];
            lo->tbl[0] = r01_t0[r2 - 2];
            lo->tbl[1] = r01_t1[r2 - 2];
            lo->tbl[2] = t2;
        }
    }
    return best;
}

static int
fq_huff_bits_cached_lim(const lame_internal_flags * gfc, const gr_info * gi, fq_hcache * hc, fq_hlayout * lo, int limit)
{
    const int *const ix = gi->quant.l3_enc;
    const int *const sfb = gfc->scalefac_band.l;
    fq_hctx h;
    int     r01[(REGION0_COUNT_LIMIT + REGION1_COUNT_LIMIT - 1)];
    int     r01_r0[(REGION0_COUNT_LIMIT + REGION1_COUNT_LIMIT - 1)];
    int     r01_t0[(REGION0_COUNT_LIMIT + REGION1_COUNT_LIMIT - 1)];
    int     r01_t1[(REGION0_COUNT_LIMIT + REGION1_COUNT_LIMIT - 1)];
    int     i, a1, a2, count1, bigv, c1bits, c1tbl, bits, best, s, r0, r1, r0c, r1c, mx;
    int     tmax[SBMAX_l + 1];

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
    c1tbl = a1 > a2 ? 1 : 0;
    c1bits = c1tbl ? a2 : a1;
    bigv = i;
    if (bigv == 0) {
        if (lo) {
            memset(lo, 0, sizeof(*lo));
            lo->c1_end = count1;
            lo->c1tbl = c1tbl;
            lo->c1bits = c1bits;
        }
        return c1bits;
    }
    if (lo == NULL && c1bits >= limit
        && ((unsigned int) (ix[bigv - 2] | ix[bigv - 1]) > 1 || count1 + 2 > SAMPLES_PER_GRANULE))
        return limit;

    h.ix = ix;
    h.sfb = sfb;
    h.have = 0;
    h.tail_have = 0;
    h.tail_end = bigv;
    for (s = 0; s < SBMAX_l && sfb[s + 1] <= bigv; s++)
        h.m[s] = hc->bm[s];
    h.nfull = s;
    mx = 0;
    for (i = sfb[s]; i < bigv; i++)
        mx = ix[i] > mx ? ix[i] : mx;
    tmax[s] = mx;
    for (s = h.nfull - 1; s >= 0; s--)
        tmax[s] = mx = h.m[s] > mx ? h.m[s] : mx;
#define FQ_BMAX(s0_, s1_, mx_) do { int s_; mx_ = 0; for (s_ = (s0_); s_ < (s1_); s_++) mx_ = h.m[s_] > mx_ ? h.m[s_] : mx_; } while (0)

    r0c = gfc->sv_qnt.bv_scf[bigv - 2];
    r1c = gfc->sv_qnt.bv_scf[bigv - 1];
    a2 = sfb[r0c + r1c + 2];
    a1 = sfb[r0c + 1];
    bits = c1bits;
    {
        int     t0 = 0, t1 = 0, t2 = 0;
        if (a2 < bigv)
            bits += fq_hrange_ct(&h, hc, r0c + r1c + 2, h.nfull, bigv, tmax[r0c + r1c + 2], lo ? &t2 : NULL);
        if (a1 >= bigv)
            bits += fq_hrange_ct(&h, hc, 0, h.nfull, bigv, tmax[0], lo ? &t0 : NULL);
        else {
            FQ_BMAX(0, r0c + 1, mx);
            bits += fq_hrange_ct(&h, hc, 0, r0c + 1, a1, mx, lo ? &t0 : NULL);
            if (a2 >= bigv)
                bits += fq_hrange_ct(&h, hc, r0c + 1, h.nfull, bigv, tmax[r0c + 1], lo ? &t1 : NULL);
            else {
                FQ_BMAX(r0c + 1, r0c + r1c + 2, mx);
                bits += fq_hrange_ct(&h, hc, r0c + 1, r0c + r1c + 2, a2, mx, lo ? &t1 : NULL);
            }
        }
        if (lo) {
            lo->bigv = bigv;
            lo->c1_end = count1;
            lo->c1tbl = c1tbl;
            lo->c1bits = c1bits;
            lo->r0c = r0c;
            lo->r1c = r1c;
            lo->r0_end = a1;
            lo->r1_end = a2;
            lo->tbl[0] = t0;
            lo->tbl[1] = t1;
            lo->tbl[2] = t2;
        }
    }
#undef FQ_BMAX
    best = (lo == NULL && limit < bits) ? limit : bits;

    /* Fast exact r2-lower-bound pruned search when count1+2 cannot trigger (~90% of calls) */
    if ((unsigned int) (ix[bigv - 2] | ix[bigv - 1]) > 1 || count1 + 2 > SAMPLES_PER_GRANULE) {
        int     r2_hi = 1, r2, best_r0 = -1, best_r1 = -1;
        int     r2bits[SBMAX_l + 1], r2min[SBMAX_l + 1];
        while (r2_hi + 1 < SBMAX_l + 1 && sfb[r2_hi + 1] < bigv)
            r2_hi++;
        if (r2_hi >= 2) {
            for (r2 = 2; r2 <= r2_hi; r2++)
                r2bits[r2] = fq_hrange_ct(&h, hc, r2, h.nfull, bigv, tmax[r2], NULL);
            r2min[r2_hi] = r2bits[r2_hi];
            for (r2 = r2_hi - 1; r2 >= 2; r2--)
                r2min[r2] = r2bits[r2] < r2min[r2 + 1] ? r2bits[r2] : r2min[r2 + 1];
            mx = 0;
            for (r0 = 0; r0 < REGION0_COUNT_LIMIT; r0++) {
                int     r0bits, mx1 = 0, r2_lim;
                if (r0 + 2 > r2_hi)
                    break;
                mx = h.m[r0] > mx ? h.m[r0] : mx;
                r0bits = fq_hrange_whole_fast(&h, hc, 0, r0 + 1, mx);
                if (r0bits + c1bits + r2min[r2_hi] >= best)
                    break;
                r2_lim = r0 + REGION1_COUNT_LIMIT + 1;
                if (r2_lim > r2_hi) r2_lim = r2_hi;
                if (r0bits + c1bits + r2min[r2_lim] >= best)
                    continue;
                for (r1 = 0; r1 < REGION1_COUNT_LIMIT; r1++) {
                    int const r2c = r0 + r1 + 2;
                    int     r1bits, tot;
                    if (r2c > r2_hi)
                        break;
                    mx1 = h.m[r0 + r1 + 1] > mx1 ? h.m[r0 + r1 + 1] : mx1;
                    r1bits = fq_hrange_whole_fast(&h, hc, r0 + 1, r2c, mx1);
                    if (r0bits + r1bits + c1bits + r2min[r2_lim] >= best)
                        break;
                    tot = r0bits + r1bits + r2bits[r2c] + c1bits;
                    if (tot < best) {
                        best = tot;
                        best_r0 = r0;
                        best_r1 = r1;
                    }
                }
            }
            if (lo && best_r0 >= 0) {
                int     t0 = 0, t1 = 0, t2 = 0, mx0_w = 0, mx1_w = 0;
                int const r2_w = best_r0 + best_r1 + 2;
                for (s = 0; s < best_r0 + 1; s++)
                    mx0_w = h.m[s] > mx0_w ? h.m[s] : mx0_w;
                for (s = best_r0 + 1; s < r2_w; s++)
                    mx1_w = h.m[s] > mx1_w ? h.m[s] : mx1_w;
                (void) fq_hrange_ct(&h, hc, 0, best_r0 + 1, sfb[best_r0 + 1], mx0_w, &t0);
                (void) fq_hrange_ct(&h, hc, best_r0 + 1, r2_w, sfb[r2_w], mx1_w, &t1);
                (void) fq_hrange_ct(&h, hc, r2_w, h.nfull, bigv, tmax[r2_w], &t2);
                lo->bigv = bigv;
                lo->c1_end = count1;
                lo->c1tbl = c1tbl;
                lo->c1bits = c1bits;
                lo->r0c = best_r0;
                lo->r1c = best_r1;
                lo->r0_end = sfb[best_r0 + 1];
                lo->r1_end = sfb[r2_w];
                lo->tbl[0] = t0;
                lo->tbl[1] = t1;
                lo->tbl[2] = t2;
            }
        }
        return best;
    }

    {
        int     i2 = count1 + 2, a1_2 = 0, a2_2 = 0, c1t2, c1bits2, c1_min;
        for (; i2 > bigv; i2 -= 4) {
            int const p = ((ix[i2 - 4] * 2 + ix[i2 - 3]) * 2 + ix[i2 - 2]) * 2 + ix[i2 - 1];
            a1_2 += t32l[p];
            a2_2 += t33l[p];
        }
        c1t2 = a1_2 > a2_2 ? 1 : 0;
        c1bits2 = c1t2 ? a2_2 : a1_2;
        c1_min = c1bits2 < c1bits ? c1bits2 : c1bits;
        for (r0 = 0; r0 < (REGION0_COUNT_LIMIT + REGION1_COUNT_LIMIT - 1); r0++)
            r01[r0] = LARGE_BITS;
        mx = 0;
        if (lo == NULL) {
            for (r0 = 0; r0 < REGION0_COUNT_LIMIT; r0++) {
                int     r0bits, mx1 = 0;
                if (sfb[r0 + 1] >= bigv)
                    break;
                mx = h.m[r0] > mx ? h.m[r0] : mx;
                r0bits = fq_hrange_whole_fast(&h, hc, 0, r0 + 1, mx);
                if (r0bits + c1_min >= best)
                    break;
                for (r1 = 0; r1 < REGION1_COUNT_LIMIT; r1++) {
                    if (sfb[r0 + r1 + 2] >= bigv)
                        break;
                    mx1 = h.m[r0 + r1 + 1] > mx1 ? h.m[r0 + r1 + 1] : mx1;
                    bits = r0bits + fq_hrange_whole_fast(&h, hc, r0 + 1, r0 + r1 + 2, mx1);
                    if (bits + c1_min >= best)
                        break;
                    if (r01[r0 + r1] > bits)
                        r01[r0 + r1] = bits;
                }
            }
        }
        else {
            for (r0 = 0; r0 < REGION0_COUNT_LIMIT; r0++) {
                int     r0bits, mx1 = 0, t0 = 0;
                if (sfb[r0 + 1] >= bigv)
                    break;
                mx = h.m[r0] > mx ? h.m[r0] : mx;
                r0bits = fq_hrange_ct(&h, hc, 0, r0 + 1, sfb[r0 + 1], mx, &t0);
                if (r0bits + c1_min >= best)
                    break;
                for (r1 = 0; r1 < REGION1_COUNT_LIMIT; r1++) {
                    int     t1 = 0;
                    if (sfb[r0 + r1 + 2] >= bigv)
                        break;
                    mx1 = h.m[r0 + r1 + 1] > mx1 ? h.m[r0 + r1 + 1] : mx1;
                    bits = r0bits + fq_hrange_ct(&h, hc, r0 + 1, r0 + r1 + 2, sfb[r0 + r1 + 2], mx1, &t1);
                    if (bits + c1_min >= best)
                        break;
                    if (r01[r0 + r1] > bits) {
                        r01[r0 + r1] = bits;
                        r01_r0[r0 + r1] = r0;
                        r01_t0[r0 + r1] = t0;
                        r01_t1[r0 + r1] = t1;
                    }
                }
            }
        }
        best = fq_hdivide_ct(&h, hc, r01, r01_r0, r01_t0, r01_t1, bigv, count1, c1bits, c1tbl, best, lo);
        return fq_hdivide_ct(&h, hc, r01, r01_r0, r01_t0, r01_t1, i2, count1 + 2, c1bits2, c1t2, best, lo);
    }
}

static inline int
fq_huff_bits_cached(const lame_internal_flags * gfc, const gr_info * gi, fq_hcache * hc, fq_hlayout * lo)
{
    return fq_huff_bits_cached_lim(gfc, gi, hc, lo, LARGE_BITS);
}

/* Exact maximum Huffman bits of unit (gr,ch) that can strictly improve J = D + Vfut[r] (returns -1 if impossible) */
static inline int
fq_max_win_huff_bits(const float *Vfut, int r0, int rcap, int mean_bits, float cur_V, float d_dp,
                     int cur_bits, int u_bits, int part2_len)
{
    float const v_thresh = cur_V - d_dp - 1e-6f;
    int     lo = 0, hi = rcap, r_min, max_tot, max_nh;
    if (Vfut[rcap] >= v_thresh)
        return -1;
    while (lo < hi) {
        int const mid = (lo + hi) >> 1;
        if (Vfut[mid] < v_thresh)
            hi = mid;
        else
            lo = mid + 1;
    }
    r_min = lo;
    max_tot = mean_bits - 8 * (r_min - r0);
    max_nh = max_tot - (cur_bits - u_bits) - part2_len;
    if (max_nh > MAX_BITS_PER_CHANNEL - part2_len)
        max_nh = MAX_BITS_PER_CHANNEL - part2_len;
    return max_nh;
}

static inline int
fq_huff_fixed_region_b(fq_hcache * hc, const int *ix, const int *sfb, int s0, int s1, int end,
                       int mod_b, int mod_mx, const int *saved_ix_b)
{
    int     s, i, mx = 0, c;
    uint64_t acc = 0;
    for (s = s0; s < s1; s++) {
        int const mb = (s == mod_b) ? mod_mx : hc->bm[s];
        if (mb > mx)
            mx = mb;
    }
    for (i = sfb[s1]; i < end; i++)
        if (ix[i] > mx)
            mx = ix[i];
    if (mx == 0)
        return 0;
    c = mx > 15 ? 6 : fq_hclass[mx];
    if (!((hc->have_cls >> c) & 1)) {
        for (s = 0; s < SBMAX_l; s++) {
            if (s == mod_b)
                hc->bacc[c][s] = (c == 6 || hc->bm[s] <= fq_hcmax[c])
                    ? fq_hpairs(saved_ix_b, 0, sfb[s + 1] - sfb[s], c) : 0;
            else
                hc->bacc[c][s] = (c == 6 || hc->bm[s] <= fq_hcmax[c])
                    ? fq_hpairs(ix, sfb[s], sfb[s + 1], c) : 0;
        }
        hc->have_cls |= 1 << c;
    }
    for (s = s0; s < s1; s++) {
        if (s == mod_b)
            acc += fq_hpairs(ix, sfb[s], sfb[s + 1], c);
        else
            acc += hc->bacc[c][s];
    }
    if (end > sfb[s1])
        acc += fq_hpairs(ix, sfb[s1], end, c);
    if (c < 6) {
        int     bits = (int) (acc & FQ_HMASK);
        int const b1 = (int) ((acc >> 21) & FQ_HMASK), b2 = (int) (acc >> 42);
        bits = b1 < bits ? b1 : bits;
        bits = b2 < bits ? b2 : bits;
        return bits;
    }
    else {
        int const lin = mx - 15, n = (int) (acc >> 42);
        int     t1, t2, b1, b2;
        fq_esc_tables(lin, &t1, &t2);
        b1 = (int) (acc & FQ_HMASK) + n * (int) ht[t1].xlen;
        b2 = (int) ((acc >> 21) & FQ_HMASK) + n * (int) ht[t2].xlen;
        return b1 > b2 ? b2 : b1;
    }
}

static inline int
fq_huff_fixed_bits_b(fq_hcache * hc, const int *ix, const int *sfb, const fq_hlayout * lo,
                     int mod_b, int mod_mx, const int *saved_ix_b)
{
    int const bigv = lo->bigv;
    int     nfull = 0, bits = lo->c1bits;
    int const s1 = lo->r0c + 1;
    int const s2 = lo->r0c + lo->r1c + 2;
    if (bigv == 0)
        return bits;
    while (nfull < SBMAX_l && sfb[nfull + 1] <= bigv)
        nfull++;
    if (lo->r0_end >= bigv)
        bits += fq_huff_fixed_region_b(hc, ix, sfb, 0, nfull, bigv, mod_b, mod_mx, saved_ix_b);
    else {
        bits += fq_huff_fixed_region_b(hc, ix, sfb, 0, s1, lo->r0_end, mod_b, mod_mx, saved_ix_b);
        if (lo->r1_end >= bigv)
            bits += fq_huff_fixed_region_b(hc, ix, sfb, s1, nfull, bigv, mod_b, mod_mx, saved_ix_b);
        else {
            bits += fq_huff_fixed_region_b(hc, ix, sfb, s1, s2, lo->r1_end, mod_b, mod_mx, saved_ix_b);
            bits += fq_huff_fixed_region_b(hc, ix, sfb, s2, nfull, bigv, mod_b, mod_mx, saved_ix_b);
        }
    }
    return bits;
}

/* the full count, with the tables and regions that the bitstream needs */
static void
fq_huff_final(const lame_internal_flags * gfc, gr_info * gi)
{
    if (gfc->cfg.use_best_huffman == 1 && gi->granule.block_type == NORM_TYPE) {
        fq_hlayout lo;
        int const bits = fq_huff_bits_ex(gfc, gi, &lo);
        gi->huffman.big_values = lo.bigv;
        gi->huffman.count1 = lo.c1_end;
        gi->huffman.count1table_select = lo.c1tbl;
        gi->huffman.count1bits = lo.c1bits;
        gi->huffman.region0_count = lo.r0c;
        gi->huffman.region1_count = lo.r1c;
        gi->huffman.table_select[0] = lo.tbl[0];
        gi->huffman.table_select[1] = lo.tbl[1];
        gi->huffman.table_select[2] = lo.tbl[2];
        gi->huffman.part2_3_length = bits;
        return;
    }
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
           const fq_choice * c, const FLOAT * xrpow, int will_rdoq)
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
    if (c->share || fp->scfsi) {
        int const sh = c->share;
        int const n1 = ((sh & 1) ? 0 : 6) + ((sh & 2) ? 0 : 5);
        int const n2 = ((sh & 4) ? 0 : 5) + ((sh & 8) ? 0 : 5);
        int     s1 = 0, s2 = 0, i;
        /* the shortest lengths that hold the scalefactors that are sent,
           without silently mutating preflag/scalefac behind scfsi's back */
        if (!u->is_short) {
            for (b = 0; b < u->nsf; b++)
                if (!((sh >> (b < 6 ? 0 : b < 11 ? 1 : b < 16 ? 2 : 3)) & 1)) {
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
    }
    else if (scale_bitcount(gfc, gi))
        return LARGE_BITS;
    if (will_rdoq && !u->is_short) {
        /* fq_rdoq will run fq_huff_bits_ex immediately; skip redundant count here */
        return gi->quant.part2_length;
    }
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

static inline int
fq_pair_bits(int tbl, int x, int y)
{
    if (tbl == 0)
        return 0;
    if (tbl < 16) {
        int const xlen = (int) ht[tbl].xlen;
        return (int) ht[tbl].hlen[x * xlen + y];
    }
    else {
        int const linbits = (int) ht[tbl].xlen;
        int const xc = x >= 15 ? 15 : x, yc = y >= 15 ? 15 : y;
        return (int) ht[tbl].hlen[xc * 16 + yc] + ((x >= 15) + (y >= 15)) * linbits;
    }
}

static inline int
fq_tbl_max(int tbl)
{
    if (tbl == 0)
        return 0;
    if (tbl < 16)
        return (int) ht[tbl].xlen - 1;
    {
        int const m = 15 + (int) ht[tbl].linmax;
        return m > 8191 ? 8191 : m;
    }
}

/*
 * Post-realize True-Huffman RDOQ (line-level soft-decision quantization):
 * refines individual quantized coefficients ix[i] against exact Huffman pair/
 * quadruple bit costs and exact backward count1->rzero tail trimming.
 * When do_p4 is non-zero, also runs Pass 4 (region table-class ceiling clamping
 * and big_values->count1 pulling). Always gated on exact J.
 */
static int
fq_rdoq(const lame_internal_flags * gfc, const flame_params_t * fp, gr_info * gi, const fq_unit * u,
        const fq_choice * c, const FLOAT * xrpow, float lambda, float ks, float *D_out, int do_p4,
        fq_hcache * hc_out, fq_hlayout * lo_out, int *hc_ok_out)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    int    *const ix = gi->quant.l3_enc;
    const FLOAT *const xr = gi->granule.xr;
    int     orig_ix[SAMPLES_PER_GRANULE];
    int     b_of[SAMPLES_PER_GRANULE];
    float   ax_arr[SAMPLES_PER_GRANULE];
    float   step[SFBMAX], istep[SFBMAX], noise[SFBMAX], eq[SFBMAX], dist[SFBMAX], pen[SFBMAX], dD_dn[SFBMAX];
    unsigned char has_pen[SFBMAX];
    float const lam_pen = (fp->hole_lam_cap > 0.0f && lambda > fp->hole_lam_cap) ? fp->hole_lam_cap : lambda;
    float const lpks = lam_pen * ks;
    float const p_base = u->p_lo_u, p_hi_u = u->p_hi_u, hole_p = fp->hole_p;
    float const h_scale = u->hole_scale, h_floor = u->hole_floor;
    int const convex_ok = (p_base >= 1.0f && (p_hi_u <= 0.0f || p_hi_u >= p_base));
    int const concave_ok = (p_base > 0.0f && p_base <= 1.0f && (p_hi_u <= 0.0f || (p_hi_u >= p_base && p_hi_u <= 1.0f)));
    int const piecewise_ok = (!convex_ok && !concave_ok && p_base > 0.0f && p_base <= 1.0f && p_hi_u >= 1.0f);
    float   tot_D = 0, tot_pen = 0, orig_D, orig_J;
    int     b, i, orig_huff, bigv, c1_end, orig_c1_end, r0_end, r1_end;
    int     have_final_huff = 0, cached_final_huff = 0, any_chg = 0, have_hc = 0;
    unsigned int dirty_b = 0;
    fq_hcache hc_local;
    fq_hcache *const hc_p = hc_out ? hc_out : &hc_local;
    fq_hlayout orig_lo;
    const int *const sfb_l = gfc->scalefac_band.l;
    int const mult = 2 << c->scale;

    if (hc_ok_out)
        *hc_ok_out = 0;

    if (u->is_short) {
        /* Keep fast and safe on long/start/stop blocks (~97% of frames) */
        *D_out = c->D;
        return gi->huffman.part2_3_length + gi->quant.part2_length;
    }
    if (gi->granule.max_nonzero_coeff <= 0 || c->estbits <= fq_scale_long[c->comp]) {
        /* All bands zeroed: nothing for RDOQ to modify */
        *D_out = c->D;
        return gi->quant.part2_length;
    }

    /* Get exact current Huffman regions and tables FIRST via cached prefix-sum layout,
       so band setup only touches bands < c1_end and end-of-RDOQ only updates dirty bands! */
    {
        if (cfg->use_best_huffman == 1 && gi->granule.block_type == NORM_TYPE) {
            fq_hcache_init(hc_p, ix, sfb_l);
            orig_huff = fq_huff_bits_cached(gfc, gi, hc_p, &orig_lo);
            have_hc = 1;
            bigv = orig_lo.bigv;
            c1_end = orig_lo.c1_end;
            r0_end = orig_lo.r0_end;
            r1_end = orig_lo.r1_end;
            gi->huffman.table_select[0] = orig_lo.tbl[0];
            gi->huffman.table_select[1] = orig_lo.tbl[1];
            gi->huffman.table_select[2] = orig_lo.tbl[2];
            gi->huffman.count1table_select = orig_lo.c1tbl;
        }
        else {
            fq_huff_final(gfc, gi);
            orig_huff = gi->huffman.part2_3_length;
            bigv = gi->huffman.big_values;
            c1_end = gi->huffman.count1;
            r0_end = gfc->scalefac_band.l[8];
            r1_end = SAMPLES_PER_GRANULE;
        }
    }
    if (bigv > SAMPLES_PER_GRANULE)
        bigv = SAMPLES_PER_GRANULE;
    if (c1_end > SAMPLES_PER_GRANULE)
        c1_end = SAMPLES_PER_GRANULE;
    if (c1_end <= 0) {
        if (have_hc && hc_ok_out) {
            *hc_ok_out = 1;
            if (lo_out)
                *lo_out = orig_lo;
        }
        *D_out = c->D;
        return orig_huff + gi->quant.part2_length;
    }

    for (i = 0; i < c1_end; i++)
        b_of[i] = -1;
    for (b = 0; b < u->nb; b++) {
        int const st_b = u->start[b], en_b_idx = u->start[b + 1];
        int     s;
        has_pen[b] = (u->kappa_u > 0.0f && u->n_eff[b] > 0 && u->en[b] > u->xmin[b]) ? 1 : 0;
        if (st_b >= c1_end) {
            /* Entirely in rzero tail: never modified by Passes 1-3 (or Pass 4 if do_p4==0) */
            if (c->k[b] == 0) {
                tot_D += u->dz[b];
                if (has_pen[b])
                    tot_pen += u->pz[b];
                continue;
            }
        }
        s = c->g;
        if (b < u->nsf)
            s -= mult * (c->sf[b] + (c->pre ? pretab[b] : 0));
        if (s < -FQ_SOFF)
            s = -FQ_SOFF;
        if (s >= 300)
            s = 299;
        step[b] = fq_step[s + FQ_SOFF];
        istep[b] = fq_istep[s + FQ_SOFF];
        if (st_b < c1_end) {
            int const ie = Min(en_b_idx, c1_end);
            for (i = st_b; i < ie; i++)
                b_of[i] = b;
        }
        if (c->k[b] == 0) {
            int const ie = Min(en_b_idx, c1_end);
            i = st_b;
#ifdef FQ_NEON
            for (; i + 4 <= ie; i += 4)
                vst1q_f32(ax_arr + i, vabsq_f32(vld1q_f32(xr + i)));
#endif
            for (; i < ie; i++)
                ax_arr[i] = fabsf(xr[i]);
            noise[b] = u->en[b];
            eq[b] = 0.0f;
            dist[b] = u->dz[b];
            pen[b] = has_pen[b] ? u->pz[b] : 0.0f;
            if (convex_ok)
                dD_dn[b] = (noise[b] > 0.0f) ? (((p_hi_u > 0.0f && noise[b] > u->xmin[b]) ? p_hi_u : p_base) * dist[b] / noise[b]) : 0.0f;
            tot_D += dist[b];
            tot_pen += pen[b];
            continue;
        }
        {
            int const nb_w = en_b_idx - st_b;
            int const mx_b = (have_hc && b < SBMAX_l) ? hc_p->bm[b] : 99;
            i = st_b;
#ifdef FQ_NEON
            for (; i + 4 <= en_b_idx; i += 4)
                vst1q_f32(ax_arr + i, vabsq_f32(vld1q_f32(xr + i)));
#endif
            for (; i < en_b_idx; i++)
                ax_arr[i] = fabsf(xr[i]);
            noise[b] = fq_noise_band_ax_mx(ax_arr + st_b, ix + st_b, nb_w, s, mx_b, &eq[b]);
        }
        dist[b] = fq_dist_fast(p_base, p_hi_u, u->wxa[b], noise[b], u->inv_xmin[b]);
        pen[b] = has_pen[b] ? fq_hole_pen_fast(u->kn[b], hole_p, h_scale, h_floor, eq[b], u->en[b], u->inv_en[b]) : 0.0f;
        if (convex_ok)
            dD_dn[b] = (noise[b] > 0.0f) ? (((p_hi_u > 0.0f && noise[b] > u->xmin[b]) ? p_hi_u : p_base) * dist[b] / noise[b]) : 0.0f;
        tot_D += dist[b];
        tot_pen += pen[b];
    }
    orig_D = tot_D;
    orig_J = tot_D + lambda * (float) orig_huff + lpks * tot_pen;
    orig_c1_end = c1_end;
    memcpy(orig_ix, ix, (size_t) orig_c1_end * sizeof(int));

    /* Pass 1: within-region pair RDOQ (split by region so table/hlen/xlen/qmax are hoisted) */
    {
        int     r_bounds[4], reg;
        r_bounds[0] = 0;
        r_bounds[1] = Min(r0_end, bigv);
        r_bounds[2] = Min(r1_end, bigv);
        r_bounds[3] = bigv;
        for (reg = 0; reg < 3; reg++) {
            int const rs = r_bounds[reg], re = r_bounds[reg + 1];
            int const tbl = gi->huffman.table_select[reg];
            int const qmax = fq_tbl_max(tbl);
            const uint8_t *hlen;
            int     xlen, is_esc;
            if (rs >= re || tbl == 0 || tbl >= 32 || !ht[tbl].hlen || ht[tbl].xlen == 0)
                continue;
            hlen = ht[tbl].hlen;
            xlen = (int) ht[tbl].xlen;
            is_esc = (tbl >= 16);
            for (i = rs; i < re; i += 2) {
                int     lane;
                if (ix[i] == 0 && ix[i + 1] == 0) {
                    int const b0 = b_of[i], b1 = b_of[i + 1];
                    float const th0 = (b0 >= 0 && pen[b0] > 0.0f) ? 0.25f : 0.5945f;
                    float const th1 = (b1 >= 0 && pen[b1] > 0.0f) ? 0.25f : 0.5945f;
                    if ((b0 < 0 || xrpow[i] * istep[b0] < th0) && (b1 < 0 || xrpow[i + 1] * istep[b1] < th1))
                        continue;
                }
                for (lane = 0; lane < 2; lane++) {
                    int const idx = i + lane;
                    int const bb = b_of[idx];
                    int     q0, cur_b, best_q;
                    float   best_dJ = -1e-7f;
                    float   best_noise = 0, best_eq = 0, best_dist = 0, best_pen = 0;
                    if (bb < 0)
                        continue;
                    q0 = ix[idx];
                    if (q0 == 0 && (q0 >= qmax || xrpow[idx] * istep[bb] < (pen[bb] > 0.0f ? 0.25f : 0.5945f)))
                        continue;
                    {
                        int const ix0_v = ix[i], ix1_v = ix[i + 1];
                        if (!is_esc)
                            cur_b = (int) hlen[ix0_v * xlen + ix1_v];
                        else {
                            int const xc = ix0_v >= 15 ? 15 : ix0_v, yc = ix1_v >= 15 ? 15 : ix1_v;
                            cur_b = (int) hlen[xc * 16 + yc] + ((ix0_v >= 15) + (ix1_v >= 15)) * xlen;
                        }
                    }
                    best_q = q0;
                    {
                        int     cands[2], nc = 0, ci;
                        float const ax = ax_arr[idx];
                        float const qold_v = pow43[q0] * step[bb];
                        float const old_err2 = (ax - qold_v) * (ax - qold_v);
                        float const old_q2 = qold_v * qold_v;
                        float const wxa_b = u->wxa[bb], ixm_b = u->inv_xmin[bb];
                        float const kn_b = u->kn[bb], en_b = u->en[bb], ien_b = u->inv_en[bb];
                        int const hp_b = has_pen[bb];
                        if (q0 > 0)
                            cands[nc++] = q0 - 1;
                        if (q0 < qmax && (q0 > 0 || xrpow[idx] * istep[bb] >= 0.25f))
                            cands[nc++] = q0 + 1;
                        for (ci = 0; ci < nc; ci++) {
                            int const qn = cands[ci];
                            int const nx = (lane == 0) ? qn : ix[i];
                            int const ny = (lane == 1) ? qn : ix[i + 1];
                            int     nb_v, db;
                            float   qnew_v, dnoise, deq, nn, ne, nd, np, dJ;
                            if (!is_esc)
                                nb_v = (int) hlen[nx * xlen + ny];
                            else {
                                int const xc = nx >= 15 ? 15 : nx, yc = ny >= 15 ? 15 : ny;
                                nb_v = (int) hlen[xc * 16 + yc] + ((nx >= 15) + (ny >= 15)) * xlen;
                            }
                            db = nb_v - cur_b;
                            /* On normal rounding (v<2) with zero hole penalty, q0 -> q0+1 guarantees dnoise >= 0 */
                            if (qn > q0 && c->v[bb] < 2 && pen[bb] == 0.0f && db >= 0)
                                continue;
                            qnew_v = pow43[qn] * step[bb];
                            dnoise = (ax - qnew_v) * (ax - qnew_v) - old_err2;
                            deq = qnew_v * qnew_v - old_q2;
                            if (db >= 0 && dnoise >= 0.0f && (pen[bb] == 0.0f || deq <= 0.0f))
                                continue;
                            /* Exact global convex/concave lower-bound prune (skips ~90% of fq_dist_fast calls!) */
                            {
                                int const no_pen_gain = (deq <= 0.0f || pen[bb] == 0.0f || eq[bb] + deq <= en_b * h_floor);
                                float const pen_lb = no_pen_gain ? 0.0f : (-lpks * pen[bb]);
                                if (concave_ok && noise[bb] > 0.0f) {
                                    if (dnoise > 0.0f) {
                                        float const need = best_dJ - lambda * (float) db - pen_lb;
                                        if (need <= 0.0f)
                                            continue;
                                        {
                                            float const pe = (p_hi_u > 0.0f && noise[bb] > u->xmin[bb]) ? p_hi_u : p_base;
                                            if (0.998f * dist[bb] * pe * dnoise >= need * (noise[bb] + (1.0f - pe) * dnoise))
                                                continue;
                                        }
                                    }
                                    else if (dnoise < 0.0f) {
                                        if (1.002f * dist[bb] * dnoise + (lambda * (float) db + pen_lb - best_dJ) * noise[bb] >= 0.0f)
                                            continue;
                                    }
                                }
                                else if (convex_ok && no_pen_gain) {
                                    float const lb_dD = dD_dn[bb] * dnoise * (dnoise > 0.0f ? 0.995f : 1.005f);
                                    if (lb_dD + lambda * (float) db >= best_dJ)
                                        continue;
                                }
                                else if (piecewise_ok && noise[bb] > 0.0f) {
                                    float const n_cur = noise[bb], n_new = n_cur + dnoise, xm = u->xmin[bb];
                                    if (n_cur <= xm && n_new <= xm) {
                                        if (dnoise > 0.0f) {
                                            float const need = best_dJ - lambda * (float) db - pen_lb;
                                            if (need <= 0.0f)
                                                continue;
                                            if (0.998f * dist[bb] * p_base * dnoise >= need * (n_cur + (1.0f - p_base) * dnoise))
                                                continue;
                                        }
                                        else if (dnoise < 0.0f) {
                                            if (1.002f * dist[bb] * dnoise + (lambda * (float) db + pen_lb - best_dJ) * n_cur >= 0.0f)
                                                continue;
                                        }
                                    }
                                    else if (n_cur >= xm && n_new >= xm && no_pen_gain) {
                                        float const lb_dD = (p_hi_u * dist[bb] / n_cur) * dnoise * (dnoise > 0.0f ? 0.995f : 1.005f);
                                        if (lb_dD + lambda * (float) db >= best_dJ)
                                            continue;
                                    }
                                }
                            }
                            nn = Max(0.0f, noise[bb] + dnoise);
                            ne = Max(0.0f, eq[bb] + deq);
                            nd = fq_dist_fast(p_base, p_hi_u, wxa_b, nn, ixm_b);
                            np = hp_b ? fq_hole_pen_fast(kn_b, hole_p, h_scale, h_floor, ne, en_b, ien_b) : 0.0f;
                            dJ = (nd - dist[bb]) + lpks * (np - pen[bb]) + lambda * (float) db;
                            if (dJ < best_dJ) {
                                best_dJ = dJ;
                                best_q = qn;
                                best_noise = nn;
                                best_eq = ne;
                                best_dist = nd;
                                best_pen = np;
                            }
                        }
                    }
                    if (best_q != q0) {
                        ix[idx] = best_q;
                        any_chg = 1;
                        if (bb < SBMAX_l) dirty_b |= (1u << bb);
                        tot_D += best_dist - dist[bb];
                        tot_pen += best_pen - pen[bb];
                        noise[bb] = best_noise;
                        eq[bb] = best_eq;
                        dist[bb] = best_dist;
                        pen[bb] = best_pen;
                        if (convex_ok)
                            dD_dn[bb] = (best_noise > 0.0f) ? (((p_hi_u > 0.0f && best_noise > u->xmin[bb]) ? p_hi_u : p_base) * best_dist / best_noise) : 0.0f;
                    }
                }
                /* Joint 2D pair RDOQ (catches (1,1)->(0,0), (2,1)->(1,1), (2,2)->(1,1), etc.) */
                if (ix[i] <= 4 && ix[i + 1] <= 4 && (ix[i] | ix[i + 1]) > 0) {
                    int const b0 = b_of[i], b1 = b_of[i + 1];
                    if (b0 >= 0 && b0 == b1) {
                        int const q0i = ix[i], q1i = ix[i + 1];
                        int const base_b = fq_pair_bits(tbl, q0i, q1i);
                        float const ax0 = ax_arr[i], ax1 = ax_arr[i + 1], stp = step[b0];
                        float const qo0 = pow43[q0i] * stp, qo1 = pow43[q1i] * stp;
                        float const eo0 = (ax0 - qo0) * (ax0 - qo0) + (ax1 - qo1) * (ax1 - qo1);
                        float const qq0 = qo0 * qo0 + qo1 * qo1;
                        float   best_dJ = -1e-7f, best_nn = 0, best_ne = 0, best_nd = 0, best_np = 0;
                        int     bq0 = q0i, bq1 = q1i, a0, a1;
                        int const lo0 = q0i > 0 ? q0i - 1 : 0, hi0 = q0i < qmax ? q0i + 1 : qmax;
                        int const lo1 = q1i > 0 ? q1i - 1 : 0, hi1 = q1i < qmax ? q1i + 1 : qmax;
                        for (a0 = lo0; a0 <= hi0; a0++) {
                            float const qn0 = pow43[a0] * stp;
                            float const e0 = (ax0 - qn0) * (ax0 - qn0);
                            float const q0s = qn0 * qn0;
                            for (a1 = lo1; a1 <= hi1; a1++) {
                                if (a0 == q0i || a1 == q1i)
                                    continue; /* 1D moves already checked above */
                                {
                                    int const db = fq_pair_bits(tbl, a0, a1) - base_b;
                                    float const qn1 = pow43[a1] * stp;
                                    float const nn = Max(0.0f, noise[b0] + (e0 + (ax1 - qn1) * (ax1 - qn1)) - eo0);
                                    float const ne = Max(0.0f, eq[b0] + (q0s + qn1 * qn1) - qq0);
                                    float const nd = fq_dist_fast(p_base, p_hi_u, u->wxa[b0], nn, u->inv_xmin[b0]);
                                    float const np = has_pen[b0] ? fq_hole_pen_fast(u->kn[b0], hole_p, h_scale, h_floor, ne, u->en[b0], u->inv_en[b0]) : 0.0f;
                                    float const dJ = (nd - dist[b0]) + lpks * (np - pen[b0]) + lambda * (float) db;
                                    if (dJ < best_dJ) {
                                        best_dJ = dJ; bq0 = a0; bq1 = a1;
                                        best_nn = nn; best_ne = ne; best_nd = nd; best_np = np;
                                    }
                                }
                            }
                        }
                        if (bq0 != q0i || bq1 != q1i) {
                            ix[i] = bq0; ix[i + 1] = bq1;
                            any_chg = 1;
                            if (b0 < SBMAX_l) dirty_b |= (1u << b0);
                            tot_D += best_nd - dist[b0];
                            tot_pen += best_np - pen[b0];
                            noise[b0] = best_nn; eq[b0] = best_ne; dist[b0] = best_nd; pen[b0] = best_np;
                            if (convex_ok)
                                dD_dn[b0] = (best_nn > 0.0f) ? (((p_hi_u > 0.0f && best_nn > u->xmin[b0]) ? p_hi_u : p_base) * best_nd / best_nn) : 0.0f;
                        }
                    }
                }
            }
        }
    }

    /* Pass 2: within-count1 quadruple RDOQ */
    {
        const uint8_t *const tc1 = gi->huffman.count1table_select ? t33l : t32l;
        for (i = bigv; i + 3 < c1_end; i += 4) {
            int     lane;
            for (lane = 0; lane < 4; lane++) {
                int const idx = i + lane;
                int const bb = b_of[idx];
                int     q0, qn, p_old, p_new, db;
                float   ax, qold_v, qnew_v, nn, ne, nd, np, dJ;
                if (bb < 0)
                    continue;
                q0 = ix[idx];
                qn = q0 ^ 1;
                if (qn == 1 && xrpow[idx] * istep[bb] < (pen[bb] > 0.0f ? 0.25f : 0.5945f))
                    continue;
                p_old = ((ix[i] * 2 + ix[i + 1]) * 2 + ix[i + 2]) * 2 + ix[i + 3];
                p_new = p_old ^ (1 << (3 - lane));
                db = (int) tc1[p_new] - (int) tc1[p_old];
                ax = ax_arr[idx];
                qold_v = pow43[q0] * step[bb];
                qnew_v = pow43[qn] * step[bb];
                {
                    float const dnoise = (ax - qnew_v) * (ax - qnew_v) - (ax - qold_v) * (ax - qold_v);
                    float const deq = qnew_v * qnew_v - qold_v * qold_v;
                    if (db >= 0 && dnoise >= 0.0f && (pen[bb] == 0.0f || deq <= 0.0f))
                        continue;
                    if (deq <= 0.0f || pen[bb] == 0.0f) {
                        if (concave_ok && noise[bb] > 0.0f) {
                            if (dnoise > 0.0f) {
                                float const need = -1e-7f - lambda * (float) db;
                                if (need <= 0.0f)
                                    continue;
                                {
                                    float const pe = (p_hi_u > 0.0f && noise[bb] > u->xmin[bb]) ? p_hi_u : p_base;
                                    if (0.998f * dist[bb] * pe * dnoise >= need * (noise[bb] + (1.0f - pe) * dnoise))
                                        continue;
                                }
                            }
                            else if (dnoise < 0.0f) {
                                if (1.002f * dist[bb] * dnoise + (lambda * (float) db + 1e-7f) * noise[bb] >= 0.0f)
                                    continue;
                            }
                        }
                        else if (convex_ok) {
                            float const lb_dD = dD_dn[bb] * dnoise * (dnoise > 0.0f ? 0.995f : 1.005f);
                            if (lb_dD + lambda * (float) db >= -1e-7f)
                                continue;
                        }
                    }
                    nn = Max(0.0f, noise[bb] + dnoise);
                    ne = Max(0.0f, eq[bb] + deq);
                }
                nd = fq_dist_fast(p_base, p_hi_u, u->wxa[bb], nn, u->inv_xmin[bb]);
                np = has_pen[bb] ? fq_hole_pen_fast(u->kn[bb], hole_p, h_scale, h_floor, ne, u->en[bb], u->inv_en[bb]) : 0.0f;
                dJ = (nd - dist[bb]) + lpks * (np - pen[bb]) + lambda * (float) db;
                if (dJ < -1e-7f) {
                    ix[idx] = qn;
                    any_chg = 1;
                    if (bb < SBMAX_l) dirty_b |= (1u << bb);
                    tot_D += nd - dist[bb];
                    tot_pen += np - pen[bb];
                    noise[bb] = nn;
                    eq[bb] = ne;
                    dist[bb] = nd;
                    pen[bb] = np;
                    if (convex_ok)
                        dD_dn[bb] = (nn > 0.0f) ? (((p_hi_u > 0.0f && nn > u->xmin[bb]) ? p_hi_u : p_base) * nd / nn) : 0.0f;
                }
            }
            /* Exact joint subset drop across active lanes of the count1 4-tuple */
            {
                int     nz_l[4], nz_n = 0;
                for (lane = 0; lane < 4; lane++)
                    if (b_of[i + lane] >= 0 && ix[i + lane] == 1)
                        nz_l[nz_n++] = lane;
                if (nz_n >= 2) {
                    int const p_old = ((ix[i] * 2 + ix[i + 1]) * 2 + ix[i + 2]) * 2 + ix[i + 3];
                    int const b_old = (int) tc1[p_old];
                    int     sub, best_sub = -1;
                    float   best_dJ = -1e-7f;
                    int const nsub = (1 << nz_n) - 1;
                    for (sub = 0; sub < nsub; sub++) {
                        int const pc = (sub & 1) + ((sub >> 1) & 1) + ((sub >> 2) & 1) + ((sub >> 3) & 1);
                        if (pc == nz_n - 1)
                            continue; /* single-lane drops already tested above */
                        {
                            int     p_new = p_old, k_l, nb_chg = 0, b_chg[4];
                            float   dn_b[4] = { 0, 0, 0, 0 }, de_b[4] = { 0, 0, 0, 0 };
                            float   dD_s = 0.0f, dP_s = 0.0f, dJ_s;
                            int     db;
                            for (k_l = 0; k_l < nz_n; k_l++) {
                                if (!((sub >> k_l) & 1)) {
                                    int const ln = nz_l[k_l], idx = i + ln, bb = b_of[idx];
                                    float const ax = ax_arr[idx], qv = step[bb];
                                    float const dn = ax * ax - (ax - qv) * (ax - qv);
                                    float const de = -(qv * qv);
                                    int     bi, found = -1;
                                    p_new ^= (1 << (3 - ln));
                                    for (bi = 0; bi < nb_chg; bi++)
                                        if (b_chg[bi] == bb) { found = bi; break; }
                                    if (found < 0) { found = nb_chg++; b_chg[found] = bb; }
                                    dn_b[found] += dn;
                                    de_b[found] += de;
                                }
                            }
                            db = (int) tc1[p_new] - b_old;
                            for (k_l = 0; k_l < nb_chg; k_l++) {
                                int const bb = b_chg[k_l];
                                float const nn = Max(0.0f, noise[bb] + dn_b[k_l]);
                                float const ne = Max(0.0f, eq[bb] + de_b[k_l]);
                                float const nd = fq_dist_fast(p_base, p_hi_u, u->wxa[bb], nn, u->inv_xmin[bb]);
                                float const np = has_pen[bb] ? fq_hole_pen_fast(u->kn[bb], hole_p, h_scale, h_floor, ne, u->en[bb], u->inv_en[bb]) : 0.0f;
                                dD_s += nd - dist[bb];
                                dP_s += np - pen[bb];
                            }
                            dJ_s = dD_s + lpks * dP_s + lambda * (float) db;
                            if (dJ_s < best_dJ) {
                                best_dJ = dJ_s;
                                best_sub = sub;
                            }
                        }
                    }
                    if (best_sub >= 0) {
                        int     k_l, nb_chg = 0, b_chg[4];
                        for (k_l = 0; k_l < nz_n; k_l++) {
                            if (!((best_sub >> k_l) & 1)) {
                                int const ln = nz_l[k_l], idx = i + ln, bb = b_of[idx];
                                float const ax = ax_arr[idx], qv = step[bb];
                                int     bi, found = 0;
                                ix[idx] = 0;
                                any_chg = 1;
                                if (bb < SBMAX_l) dirty_b |= (1u << bb);
                                noise[bb] = Max(0.0f, noise[bb] + ax * ax - (ax - qv) * (ax - qv));
                                eq[bb] = Max(0.0f, eq[bb] - qv * qv);
                                for (bi = 0; bi < nb_chg; bi++)
                                    if (b_chg[bi] == bb) { found = 1; break; }
                                if (!found) b_chg[nb_chg++] = bb;
                            }
                        }
                        for (k_l = 0; k_l < nb_chg; k_l++) {
                            int const bb = b_chg[k_l];
                            float const nd = fq_dist_fast(p_base, p_hi_u, u->wxa[bb], noise[bb], u->inv_xmin[bb]);
                            float const np = has_pen[bb] ? fq_hole_pen_fast(u->kn[bb], hole_p, h_scale, h_floor, eq[bb], u->en[bb], u->inv_en[bb]) : 0.0f;
                            tot_D += nd - dist[bb];
                            tot_pen += np - pen[bb];
                            dist[bb] = nd;
                            pen[bb] = np;
                            if (convex_ok)
                                dD_dn[bb] = (noise[bb] > 0.0f) ? (((p_hi_u > 0.0f && noise[bb] > u->xmin[bb]) ? p_hi_u : p_base) * nd / noise[bb]) : 0.0f;
                        }
                    }
                }
            }
        }
    }

    /* Pass 3: exact backward count1 -> rzero tail trim */
    if (c1_end > bigv) {
        const uint8_t *const tc1 = gi->huffman.count1table_select ? t33l : t32l;
        float   tnoise[SFBMAX], teq[SFBMAX], tdist[SFBMAX], tpen[SFBMAX];
        float   acc_dD = 0, acc_dpen = 0, best_dJ = -1e-7f;
        int     acc_bits = 0, best_cut = -1;
        memcpy(tnoise, noise, sizeof(noise));
        memcpy(teq, eq, sizeof(eq));
        memcpy(tdist, dist, sizeof(dist));
        memcpy(tpen, pen, sizeof(pen));
        for (i = c1_end - 4; i >= bigv; i -= 4) {
            int const p = ((ix[i] * 2 + ix[i + 1]) * 2 + ix[i + 2]) * 2 + ix[i + 3];
            int     lane, nb_chg = 0, b_chg[4];
            float   dJ;
            acc_bits += (int) tc1[p];
            for (lane = 0; lane < 4; lane++) {
                int const idx = i + lane;
                int const bb = b_of[idx];
                if (bb >= 0 && ix[idx] > 0) {
                    float const ax = ax_arr[idx];
                    float const qv = pow43[ix[idx]] * step[bb];
                    int     bi, seen = 0;
                    tnoise[bb] = Max(0.0f, tnoise[bb] + ax * ax - (ax - qv) * (ax - qv));
                    teq[bb] = Max(0.0f, teq[bb] - qv * qv);
                    for (bi = 0; bi < nb_chg; bi++)
                        if (b_chg[bi] == bb) { seen = 1; break; }
                    if (!seen)
                        b_chg[nb_chg++] = bb;
                }
            }
            for (lane = 0; lane < nb_chg; lane++) {
                int const bb = b_chg[lane];
                float const nd = fq_dist_fast(p_base, p_hi_u, u->wxa[bb], tnoise[bb], u->inv_xmin[bb]);
                float const np = has_pen[bb] ? fq_hole_pen_fast(u->kn[bb], hole_p, h_scale, h_floor, teq[bb], u->en[bb], u->inv_en[bb]) : 0.0f;
                acc_dD += nd - tdist[bb];
                acc_dpen += np - tpen[bb];
                tdist[bb] = nd;
                tpen[bb] = np;
            }
            dJ = acc_dD + lpks * acc_dpen - lambda * (float) acc_bits;
            if (dJ < best_dJ) {
                best_dJ = dJ;
                best_cut = i;
            }
        }
        if (best_cut >= 0) {
            for (i = best_cut; i < c1_end; i++) {
                int const bb = b_of[i];
                if (bb >= 0 && ix[i] > 0) {
                    float const ax = ax_arr[i];
                    float const qv = pow43[ix[i]] * step[bb];
                    float const nn = Max(0.0f, noise[bb] + ax * ax - (ax - qv) * (ax - qv));
                    float const ne = Max(0.0f, eq[bb] - qv * qv);
                    float const nd = fq_dist_fast(p_base, p_hi_u, u->wxa[bb], nn, u->inv_xmin[bb]);
                    float const np = has_pen[bb] ? fq_hole_pen_fast(u->kn[bb], hole_p, h_scale, h_floor, ne, u->en[bb], u->inv_en[bb]) : 0.0f;
                    tot_D += nd - dist[bb];
                    tot_pen += np - pen[bb];
                    noise[bb] = nn;
                    eq[bb] = ne;
                    dist[bb] = nd;
                    pen[bb] = np;
                    ix[i] = 0;
                    any_chg = 1;
                    if (bb < SBMAX_l) dirty_b |= (1u << bb);
                }
            }
            c1_end = best_cut;
        }
    }

    /* Pass 4: table-class cliff clamping & big_values->count1 pull */
    if (do_p4 && cfg->use_best_huffman == 1 && gi->granule.block_type == NORM_TYPE) {
        const int *const sfb_l = gfc->scalefac_band.l;
        fq_hcache hc;
        int     cur_huff;
        float   cur_J;
        int     bigv_now = 0;
        fq_hcache_init(&hc, ix, sfb_l);
        cur_huff = fq_huff_bits_cached(gfc, gi, &hc, NULL);
        cur_J = tot_D + lambda * (float) cur_huff + lpks * tot_pen;
        for (i = SAMPLES_PER_GRANULE - 2; i >= 0; i -= 2)
            if (ix[i] > 1 || ix[i + 1] > 1) {
                bigv_now = i + 2;
                break;
            }
        /* 4a: pull big_values down into count1 by clamping stray >1s in high bands */
        if (bigv_now > 0) {
            int     b_last = b_of[bigv_now - 1];
            int     b_try;
            for (b_try = b_last; b_try >= Max(0, b_last - 5); b_try--) {
                int     rs = u->start[b_try];
                int     cnt = 0, mxv = 0;
                int     saved_idx[12], saved_val[12];
                for (i = rs; i < bigv_now; i++)
                    if (ix[i] > 1) {
                        if (ix[i] > mxv)
                            mxv = ix[i];
                        if (cnt < 12) {
                            saved_idx[cnt] = i;
                            saved_val[cnt] = ix[i];
                        }
                        cnt++;
                    }
                if (cnt == 0 || cnt > 10 || mxv > 3)
                    break;
                {
                    float   dD = 0, dpen = 0;
                    float   tnoise[SFBMAX], teq[SFBMAX], tdist[SFBMAX], tpen[SFBMAX];
                    int     ci, thuff;
                    unsigned int dirty = 0;
                    int     saved_bm[SBMAX_l];
                    uint64_t saved_bacc[7][SBMAX_l];
                    float   tJ;
                    memcpy(tnoise, noise, sizeof(noise));
                    memcpy(teq, eq, sizeof(eq));
                    memcpy(tdist, dist, sizeof(dist));
                    memcpy(tpen, pen, sizeof(pen));
                    for (ci = 0; ci < cnt; ci++) {
                        int const idx = saved_idx[ci];
                        int const bb = b_of[idx];
                        float const ax = ax_arr[idx];
                        float const qold_v = pow43[ix[idx]] * step[bb], qnew_v = pow43[1] * step[bb];
                        float const nn = Max(0.0f, tnoise[bb] + (ax - qnew_v) * (ax - qnew_v) - (ax - qold_v) * (ax - qold_v));
                        float const ne = Max(0.0f, teq[bb] + qnew_v * qnew_v - qold_v * qold_v);
                        float const nd = fq_dist_fast(p_base, p_hi_u, u->wxa[bb], nn, u->inv_xmin[bb]);
                        float const np = has_pen[bb] ? fq_hole_pen_fast(u->kn[bb], hole_p, h_scale, h_floor, ne, u->en[bb], u->inv_en[bb]) : 0.0f;
                        dD += nd - tdist[bb];
                        dpen += np - tpen[bb];
                        tnoise[bb] = nn;
                        teq[bb] = ne;
                        tdist[bb] = nd;
                        tpen[bb] = np;
                        ix[idx] = 1;
                        if (bb < SBMAX_l)
                            dirty |= (1u << bb);
                    }
                    {
                        int     sb, cc;
                        for (sb = 0; sb < SBMAX_l; sb++)
                            if ((dirty >> sb) & 1) {
                                saved_bm[sb] = hc.bm[sb];
                                for (cc = 0; cc < 7; cc++)
                                    saved_bacc[cc][sb] = hc.bacc[cc][sb];
                                fq_hcache_update_band(&hc, ix, sfb_l, sb);
                            }
                    }
                    thuff = fq_huff_bits_cached(gfc, gi, &hc, NULL);
                    tJ = (tot_D + dD) + lambda * (float) thuff + lpks * (tot_pen + dpen);
                    if (tJ < cur_J - 1e-7f) {
                        tot_D += dD;
                        tot_pen += dpen;
                        cur_huff = thuff;
                        cur_J = tJ;
                        memcpy(noise, tnoise, sizeof(noise));
                        memcpy(eq, teq, sizeof(eq));
                        memcpy(dist, tdist, sizeof(dist));
                        memcpy(pen, tpen, sizeof(pen));
                        bigv_now = rs;
                    }
                    else {
                        int     sb, cc;
                        for (ci = 0; ci < cnt; ci++)
                            ix[saved_idx[ci]] = saved_val[ci];
                        for (sb = 0; sb < SBMAX_l; sb++)
                            if ((dirty >> sb) & 1) {
                                hc.bm[sb] = saved_bm[sb];
                                for (cc = 0; cc < 7; cc++)
                                    if ((hc.have_cls >> cc) & 1)
                                        hc.bacc[cc][sb] = (cc == 6 || hc.bm[sb] <= fq_hcmax[cc])
                                            ? fq_hpairs(ix, sfb_l[sb], sfb_l[sb + 1], cc) : 0;
                            }
                    }
                }
            }
        }
        /* 4b: clamp region max-value outliers down to next Huffman table class */
        {
            static const int cliffs[6] = { 15, 7, 5, 3, 2, 1 };
            int     bounds[4];
            int     reg;
            bounds[0] = 0;
            bounds[1] = Min(r0_end, bigv_now);
            bounds[2] = Min(r1_end, bigv_now);
            bounds[3] = bigv_now;
            for (reg = 0; reg < 3; reg++) {
                int const rs = bounds[reg], re = bounds[reg + 1];
                int     mxr = 0, cap = 0, k;
                if (re <= rs)
                    continue;
                for (i = rs; i < re; i++)
                    if (ix[i] > mxr)
                        mxr = ix[i];
                for (k = 0; k < 6; k++)
                    if (cliffs[k] < mxr) {
                        cap = cliffs[k];
                        break;
                    }
                if (cap == 0 || mxr > cap + 3)
                    continue;
                {
                    int     cnt = 0, saved_idx[8], saved_val[8];
                    for (i = rs; i < re; i++)
                        if (ix[i] > cap) {
                            if (cnt < 8) {
                                saved_idx[cnt] = i;
                                saved_val[cnt] = ix[i];
                            }
                            cnt++;
                        }
                    if (cnt >= 1 && cnt <= 6) {
                        float   dD = 0, dpen = 0;
                        float   tnoise[SFBMAX], teq[SFBMAX], tdist[SFBMAX], tpen[SFBMAX];
                        int     ci, thuff;
                        unsigned int dirty = 0;
                        int     saved_bm[SBMAX_l];
                        float   tJ;
                        memcpy(tnoise, noise, sizeof(noise));
                        memcpy(teq, eq, sizeof(eq));
                        memcpy(tdist, dist, sizeof(dist));
                        memcpy(tpen, pen, sizeof(pen));
                        for (ci = 0; ci < cnt; ci++) {
                            int const idx = saved_idx[ci];
                            int const bb = b_of[idx];
                            float const ax = ax_arr[idx];
                            float const qold_v = pow43[ix[idx]] * step[bb], qnew_v = pow43[cap] * step[bb];
                            float const nn = Max(0.0f, tnoise[bb] + (ax - qnew_v) * (ax - qnew_v) - (ax - qold_v) * (ax - qold_v));
                            float const ne = Max(0.0f, teq[bb] + qnew_v * qnew_v - qold_v * qold_v);
                            float const nd = u->w[bb] * fq_dist_hi(fp, u->p_hi_u, nn, u->xmin[bb], u->xa[bb]);
                            float const np = has_pen[bb] ? fq_hole_pen_k(fp, u->kappa_u, ne, u->en[bb], u->xmin[bb], u->n_eff[bb]) : 0.0f;
                            dD += nd - tdist[bb];
                            dpen += np - tpen[bb];
                            tnoise[bb] = nn;
                            teq[bb] = ne;
                            tdist[bb] = nd;
                            tpen[bb] = np;
                            ix[idx] = cap;
                            if (bb < SBMAX_l)
                                dirty |= (1u << bb);
                        }
                        if (dD + lpks * dpen < lambda * (float) (cnt * 12 + (re - rs) * 3)) {
                            int     sb;
                            for (sb = 0; sb < SBMAX_l; sb++)
                                if ((dirty >> sb) & 1) {
                                    saved_bm[sb] = hc.bm[sb];
                                    fq_hcache_update_band(&hc, ix, sfb_l, sb);
                                }
                            thuff = fq_huff_bits_cached(gfc, gi, &hc, NULL);
                            tJ = (tot_D + dD) + lambda * (float) thuff + lpks * (tot_pen + dpen);
                        }
                        else {
                            tJ = FQ_BIG;
                            thuff = cur_huff;
                        }
                        if (tJ < cur_J - 1e-7f) {
                            tot_D += dD;
                            tot_pen += dpen;
                            cur_huff = thuff;
                            cur_J = tJ;
                            memcpy(noise, tnoise, sizeof(noise));
                            memcpy(eq, teq, sizeof(eq));
                            memcpy(dist, tdist, sizeof(dist));
                            memcpy(pen, tpen, sizeof(pen));
                        }
                        else {
                            int     sb, cc;
                            for (ci = 0; ci < cnt; ci++)
                                ix[saved_idx[ci]] = saved_val[ci];
                            if (tJ < FQ_BIG)
                                for (sb = 0; sb < SBMAX_l; sb++)
                                    if ((dirty >> sb) & 1) {
                                        hc.bm[sb] = saved_bm[sb];
                                        for (cc = 0; cc < 7; cc++)
                                            if ((hc.have_cls >> cc) & 1)
                                                hc.bacc[cc][sb] = (cc == 6 || hc.bm[sb] <= fq_hcmax[cc])
                                                    ? fq_hpairs(ix, sfb_l[sb], sfb_l[sb + 1], cc) : 0;
                                    }
                        }
                    }
                }
            }
        }
        have_final_huff = 1;
        cached_final_huff = cur_huff;
    }

    /* Final exact gate */
    {
        int     final_huff, have_final_lo = 0;
        float   final_J;
        fq_hlayout final_lo;
        if (have_final_huff)
            final_huff = cached_final_huff;
        else if (!any_chg) {
            if (have_hc && hc_ok_out) {
                *hc_ok_out = 1;
                if (lo_out)
                    *lo_out = orig_lo;
            }
            *D_out = orig_D;
            return orig_huff + gi->quant.part2_length;
        }
        else if (have_hc) {
            int     sb;
            for (sb = 0; sb < SBMAX_l; sb++)
                if ((dirty_b >> sb) & 1u)
                    fq_hcache_update_band(hc_p, ix, sfb_l, sb);
            final_huff = fq_huff_bits_cached(gfc, gi, hc_p, &final_lo);
            have_final_lo = 1;
        }
        else if (cfg->use_best_huffman == 1 && gi->granule.block_type == NORM_TYPE)
            final_huff = fq_huff_bits(gfc, gi);
        else {
            fq_huff_final(gfc, gi);
            final_huff = gi->huffman.part2_3_length;
        }
        final_J = tot_D + lambda * (float) final_huff + lpks * tot_pen;
        if (final_J >= orig_J) {
            memcpy(ix, orig_ix, (size_t) orig_c1_end * sizeof(int));
            *D_out = orig_D;
            return orig_huff + gi->quant.part2_length;
        }
        if (have_final_lo && hc_ok_out) {
            *hc_ok_out = 1;
            if (lo_out)
                *lo_out = final_lo;
        }
        *D_out = tot_D;
        return final_huff + gi->quant.part2_length;
    }
}

/* quantizes all units of a frame at one lambda into f->tt; returns the bits */
static int
fq_frame_eval(const lame_internal_flags * gfc, const flame_params_t * fp, fq_scratch * sc, fq_frame * f, double l2,
              float ks, float *D_out, int *ok_out, int use_rdoq)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    float const lambda = (float) pow(2.0, l2);
    int const search_only = (use_rdoq < 0);
    int const do_rdoq = (use_rdoq > 0 && fp->rdoq > 0) ? use_rdoq : 0;
    int     gr, ch, bits = 0, ok = 1;
    float   D = 0;
    f->share[0] = f->share[1] = 0;
    sc->same = 1;
    for (ch = 0; ch < cfg->channels_out; ch++) {
        fq_choice c_gr[2];
        int     b_gr[2] = { 0, 0 };
        float   D_gr[2] = { 0, 0 };
        int     realized_gr[2] = { 0, 0 };
        unsigned int zero0_mask = 0;
        int     slen1_0 = 0, slen2_0 = 0;
        /* Phase 1: search both granules and apply joint gr0/gr1 scfsi BEFORE realizing/RDOQ */
        for (gr = 0; gr < cfg->mode_gr; gr++) {
            fq_unit *const u = &f->units[gr * 2 + ch];
            fq_choice *const c = &c_gr[gr];
            const int *sf0 = NULL;
            if (!u->active)
                continue;
            if (gr == 1 && fp->scfsi && f->tt[0][ch].granule.block_type != SHORT_TYPE
                && f->tt[1][ch].granule.block_type != SHORT_TYPE && f->units[ch].active) {
                /* Compute exact tightened scalefac_compress for gr0 (same logic as fq_realize) */
                const fq_unit *const u0 = &f->units[ch];
                const fq_choice *const c0 = &c_gr[0];
                int     s1 = 0, s2 = 0, bi, ii, comp0 = c0->comp;
                int     p2 = fq_slen1[comp0] * 11 + fq_slen2[comp0] * 10;
                for (bi = 0; bi < u0->nsf; bi++) {
                    if (bi < 11) s1 = Max(s1, c0->sf[bi]);
                    else s2 = Max(s2, c0->sf[bi]);
                }
                for (ii = 0; ii < 16; ii++)
                    if (s1 <= fq_cap1[fq_slen1[ii]] && s2 <= fq_cap2[fq_slen2[ii]]
                        && fq_slen1[ii] * 11 + fq_slen2[ii] * 10 < p2) {
                        comp0 = ii;
                        p2 = fq_slen1[ii] * 11 + fq_slen2[ii] * 10;
                    }
                sf0 = c0->sf;
                slen1_0 = fq_slen1[comp0];
                slen2_0 = fq_slen2[comp0];
            }
            u->ks = ks;
            fq_set_lambda(fp, u, lambda);
            fq_search(fp, u, sc, lambda, sf0, zero0_mask, slen1_0, slen2_0, c);
            if (gr == 0) {
                zero0_mask = 0;
                if (!u->is_short) {
                    int     bi;
                    for (bi = 0; bi < u->nsf && bi < 21; bi++)
                        if (c->k[bi] == 0)
                            zero0_mask |= (1u << bi);
                }
            }
            if (gr == 1) {
                f->share[ch] = c->share;
                /* If scfsi reused zeroed bands of gr0, copy their sf back to gr0 BEFORE realize */
                if (sf0 && c->share) {
                    int     bi;
                    for (bi = 0; bi < u->nsf; bi++) {
                        int const cl = bi < 6 ? 0 : bi < 11 ? 1 : bi < 16 ? 2 : 3;
                        if (((c->share >> cl) & 1) && ((zero0_mask >> bi) & 1))
                            c_gr[0].sf[bi] = c->sf[bi];
                    }
                }
            }
            /* Joint gr0/gr1 scfsi optimization */
            if (gr == 1 && fp->scfsi && sf0 && f->units[ch].active) {
                const fq_unit *const u0 = &f->units[ch];
                fq_choice *const c0 = &c_gr[0];
                int const m0 = 2 << c0->scale, m1 = 2 << c->scale;
                int     cl, changed = 0;
                for (cl = 0; cl < 4; cl++) {
                    int const b_lo = scfsi_band[cl], b_hi = Min(scfsi_band[cl + 1], u->nsf);
                    int const cap0 = cl < 2 ? fq_cap1[slen1_0] : fq_cap2[slen2_0];
                    int     bi, sf_opt[SFBMAX];
                    float   cur_c = 0, new_c = 0;
                    int     old_p2, new_p2, new_share = c->share | (1 << cl);
                    {
                        int const o_n1 = ((c->share & 1) ? 0 : 6) + ((c->share & 2) ? 0 : 5);
                        int const o_n2 = ((c->share & 4) ? 0 : 5) + ((c->share & 8) ? 0 : 5);
                        int const n_n1 = ((new_share & 1) ? 0 : 6) + ((new_share & 2) ? 0 : 5);
                        int const n_n2 = ((new_share & 4) ? 0 : 5) + ((new_share & 8) ? 0 : 5);
                        int     os1 = 0, os2 = 0, ns1 = 0, ns2 = 0, ii;
                        for (bi = 0; bi < u->nsf; bi++) {
                            int const bcl = bi < 6 ? 0 : bi < 11 ? 1 : bi < 16 ? 2 : 3;
                            if (!((c->share >> bcl) & 1)) {
                                if (bi < 11) os1 = Max(os1, c->sf[bi]); else os2 = Max(os2, c->sf[bi]);
                            }
                            if (!((new_share >> bcl) & 1)) {
                                if (bi < 11) ns1 = Max(ns1, c->sf[bi]); else ns2 = Max(ns2, c->sf[bi]);
                            }
                        }
                        old_p2 = 999; new_p2 = 999;
                        for (ii = 0; ii < 16; ii++) {
                            if (os1 <= fq_cap1[fq_slen1[ii]] && os2 <= fq_cap2[fq_slen2[ii]])
                                old_p2 = Min(old_p2, fq_slen1[ii] * o_n1 + fq_slen2[ii] * o_n2);
                            if (ns1 <= fq_cap1[fq_slen1[ii]] && ns2 <= fq_cap2[fq_slen2[ii]])
                                new_p2 = Min(new_p2, fq_slen1[ii] * n_n1 + fq_slen2[ii] * n_n2);
                        }
                    }
                    for (bi = b_lo; bi < b_hi; bi++) {
                        int const base0 = c0->g - m0 * c0->pre * pretab[bi];
                        int const base1 = c->g - m1 * c->pre * pretab[bi];
                        int     sf, bsf = c0->sf[bi];
                        float   bc = FQ_BIG;
                        cur_c += fq_cost(u0, bi, base0 - m0 * c0->sf[bi]) + fq_cost(u, bi, base1 - m1 * c->sf[bi]);
                        for (sf = 0; sf <= cap0; sf++) {
                            float const cc = fq_cost(u0, bi, base0 - m0 * sf) + fq_cost(u, bi, base1 - m1 * sf);
                            if (cc < bc) {
                                bc = cc;
                                bsf = sf;
                            }
                        }
                        sf_opt[bi] = bsf;
                        new_c += bc;
                    }
                    if (new_c + lambda * (float) (new_p2 - old_p2) < cur_c - 1e-6f) {
                        for (bi = b_lo; bi < b_hi; bi++) {
                            c0->sf[bi] = sf_opt[bi];
                            c->sf[bi] = sf_opt[bi];
                        }
                        c->share = new_share;
                        changed = 1;
                    }
                }
                if (changed) {
                    int     gg;
                    for (gg = 0; gg < 2; gg++) {
                        fq_choice *const cg = &c_gr[gg];
                        const fq_unit *const ug = &f->units[gg * 2 + ch];
                        int const mg = 2 << cg->scale;
                        int     bi, eb = fq_scale_long[cg->comp];
                        float   dg = 0;
                        for (bi = 0; bi < ug->nb; bi++) {
                            int     s = cg->g, kk;
                            if (bi < ug->nsf)
                                s -= mg * (cg->sf[bi] + (cg->pre ? pretab[bi] : 0));
                            kk = ug->szero[bi] - s;
                            if (kk <= 0 || kk >= ug->kmax[bi] || ug->C[bi][kk] >= ug->C[bi][0])
                                kk = 0;
                            cg->k[bi] = kk;
                            if (kk == 0)
                                dg += ug->dz[bi];
                            else {
                                cg->v[bi] = ug->var[bi][kk];
                                eb += (int) ug->fb[cg->v[bi]][bi][kk];
                                dg += ug->dist[cg->v[bi]][bi][kk];
                            }
                        }
                        cg->estbits = eb;
                        cg->D = dg;
                    }
                    f->share[ch] = c->share;
                }
            }
            realized_gr[gr] = 1;
        }
        /* Phase 2: realize & (optionally) RDOQ each active granule ONCE (or return estbits in search_only mode) */
        if (search_only) {
            for (gr = 0; gr < cfg->mode_gr; gr++) {
                fq_unit const *const u = &f->units[gr * 2 + ch];
                fq_choice *const c = &c_gr[gr];
                int     eb;
                if (!realized_gr[gr])
                    continue;
                eb = c->estbits;
                if (!u->is_short && c->share) {
                    int const sh = c->share;
                    int const n1 = ((sh & 1) ? 0 : 6) + ((sh & 2) ? 0 : 5);
                    int const n2 = ((sh & 4) ? 0 : 5) + ((sh & 8) ? 0 : 5);
                    int const old_p2 = fq_scale_long[c->comp];
                    int const new_p2 = fq_slen1[c->comp] * n1 + fq_slen2[c->comp] * n2;
                    eb += new_p2 - old_p2;
                }
                sc->last[gr * 2 + ch] = *c;
                sc->last_valid[gr * 2 + ch] = 0;
                sc->last_hc_valid[gr * 2 + ch] = 0;
                if (eb > MAX_BITS_PER_CHANNEL)
                    ok = 0;
                bits += eb;
                D += c->D;
            }
            continue;
        }
        for (gr = 0; gr < cfg->mode_gr; gr++) {
            fq_unit *const u = &f->units[gr * 2 + ch];
            fq_choice *const c = &c_gr[gr];
            fq_choice *const last = &sc->last[gr * 2 + ch];
            int     b;
            float   d_u;
            if (!realized_gr[gr])
                continue;
            if (sc->last_valid[gr * 2 + ch] && sc->last_rdoq[gr * 2 + ch] == do_rdoq
                && !memcmp(c, last, sizeof(*c)) && (!do_rdoq || sc->last_l2[gr * 2 + ch] == l2)) {
                b = sc->last_bits[gr * 2 + ch];
                d_u = sc->last_D[gr * 2 + ch];
            }
            else {
                b = fq_realize(gfc, fp, &f->tt[gr][ch], u, c, f->xrpow[gr][ch], do_rdoq != 0);
                d_u = c->D;
                sc->last_hc_valid[gr * 2 + ch] = 0;
                if (do_rdoq && b <= MAX_BITS_PER_CHANNEL)
                    b = fq_rdoq(gfc, fp, &f->tt[gr][ch], u, c, f->xrpow[gr][ch], lambda, ks, &d_u, do_rdoq >= 2,
                                &sc->last_hc[gr * 2 + ch], &sc->last_lo[gr * 2 + ch], &sc->last_hc_valid[gr * 2 + ch]);
                *last = *c;
                sc->last_bits[gr * 2 + ch] = b;
                sc->last_D[gr * 2 + ch] = d_u;
                sc->last_l2[gr * 2 + ch] = l2;
                sc->last_rdoq[gr * 2 + ch] = do_rdoq;
                sc->last_valid[gr * 2 + ch] = 1;
                sc->same = 0;
            }
            b_gr[gr] = b;
            D_gr[gr] = d_u;
        }
        for (gr = 0; gr < cfg->mode_gr; gr++) {
            if (!realized_gr[gr])
                continue;
            if (b_gr[gr] > MAX_BITS_PER_CHANNEL)
                ok = 0;
            else {
                sc->est += c_gr[gr].estbits;
                sc->real += b_gr[gr];
            }
            bits += b_gr[gr];
            D += D_gr[gr];
        }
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
                fq_build(gfc, fp, NULL, &f->tt[gr][ch], NULL, f->xrpow[gr][ch], &f->units[gr * 2 + ch],
                         (float) pow(2.0, l2_floor), 1, ch == 1 && f->mode_ext == MPG_MD_MS_LR, 0.0f);
    return 1;
}

#ifdef FQ_CHECK
/*
 * What the unit would cost at lambda if every band could have the step that
 * suits it best: no scalefactors to pay for and no limits on them.
 */
static void
fq_proxy_unit(const flame_params_t * fp, const fq_unit * u, float lambda, float *bits_out, float *D_out)
{
    int     b, k;
    float   bits = 0, D = 0;
    float const lam_pen = (fp->hole_lam_cap > 0.0f && lambda > fp->hole_lam_cap) ? fp->hole_lam_cap : lambda;
    float const dl = lambda - lam_pen;
    int const fast_p = (lam_pen == lambda);
    for (b = 0; b < u->nb; b++) {
        float const pz = u->pz[b];
        float const cz = u->dz[b] + lam_pen * pz;
        float   best = cz, raw[FQ_NS];
        unsigned char var[FQ_NS];
        int     kb = 0;
        int const km = u->kmax[b];
        unsigned char const hv = u->has_v[b];
        int const has_p = (pz > 0.0f);
        int const one_term = (!has_p || fast_p);
        const float *restrict d0 = u->dist[0][b];
        if (km <= 1) {
            D += u->dz[b];
            continue;
        }
        /* Fast path 1: only variant 0 exists for this band */
        if (hv == 0) {
            const float *restrict f0 = u->fb[0][b];
            const float *restrict q0 = has_p ? u->fbp[0][b] : f0;
            for (k = 1; k < km; k++) {
                float const c = one_term ? (d0[k] + lambda * q0[k]) : (d0[k] + dl * f0[k] + lam_pen * q0[k]);
                if (c < best) {
                    best = c;
                    kb = k;
                }
            }
            if (kb > 0) {
                bits += f0[kb];
                D += d0[kb];
            }
            else
                D += u->dz[b];
            continue;
        }
        /* Fast path 2: two variants (v0 + v2 or v0 + v1) */
        if (hv == 4 || hv == 2) {
            int const vx = (hv == 4) ? 2 : 1;
            const float *restrict dx = u->dist[vx][b];
            const float *restrict f0 = u->fb[0][b], *restrict fx = u->fb[vx][b];
            const float *restrict q0 = has_p ? u->fbp[0][b] : f0;
            const float *restrict qx = has_p ? u->fbp[vx][b] : fx;
            int     vb = 0;
            for (k = 1; k < km; k++) {
                float   c = one_term ? (d0[k] + lambda * q0[k]) : (d0[k] + dl * f0[k] + lam_pen * q0[k]);
                float const cx = one_term ? (dx[k] + lambda * qx[k]) : (dx[k] + dl * fx[k] + lam_pen * qx[k]);
                int     bv = 0;
                if (cx < c) { c = cx; bv = vx; }
                if (c < best) { best = c; kb = k; vb = bv; }
            }
            if (kb > 0) {
                bits += u->fb[vb][b][kb];
                D += u->dist[vb][b][kb];
            }
            else
                D += u->dz[b];
            continue;
        }
        {
        const float *restrict d1 = u->dist[1][b], *restrict d2 = u->dist[2][b], *restrict d3 = u->dist[3][b];
        int const has1 = (hv & 2) != 0, has2 = (hv & 4) != 0, has3 = (hv & 8) != 0;
        if (one_term) {
            const float *restrict q0 = has_p ? u->fbp[0][b] : u->fb[0][b];
            const float *restrict q1 = has_p ? u->fbp[1][b] : u->fb[1][b];
            const float *restrict q2 = has_p ? u->fbp[2][b] : u->fb[2][b];
            const float *restrict q3 = has_p ? u->fbp[3][b] : u->fb[3][b];
            for (k = 1; k < km; k++) {
                float   c = d0[k] + lambda * q0[k];
                int     bv = 0;
                if (has1) {
                    float const c1 = d1[k] + lambda * q1[k];
                    if (c1 < c) { c = c1; bv = 1; }
                }
                if (has2) {
                    float const c2 = d2[k] + lambda * q2[k];
                    if (c2 < c) { c = c2; bv = 2; }
                }
                if (has3) {
                    float const c3 = d3[k] + lambda * q3[k];
                    if (c3 < c) { c = c3; bv = 3; }
                }
                var[k] = (unsigned char) bv;
                raw[k] = c;
            }
        }
        else {
            const float *restrict f0 = u->fb[0][b], *restrict f1 = u->fb[1][b];
            const float *restrict f2 = u->fb[2][b], *restrict f3 = u->fb[3][b];
            const float *restrict q0 = u->fbp[0][b], *restrict q1 = u->fbp[1][b];
            const float *restrict q2 = u->fbp[2][b], *restrict q3 = u->fbp[3][b];
            for (k = 1; k < km; k++) {
                float   c = d0[k] + dl * f0[k] + lam_pen * q0[k];
                int     bv = 0;
                if (has1) {
                    float const c1 = d1[k] + dl * f1[k] + lam_pen * q1[k];
                    if (c1 < c) { c = c1; bv = 1; }
                }
                if (has2) {
                    float const c2 = d2[k] + dl * f2[k] + lam_pen * q2[k];
                    if (c2 < c) { c = c2; bv = 2; }
                }
                if (has3) {
                    float const c3 = d3[k] + dl * f3[k] + lam_pen * q3[k];
                    if (c3 < c) { c = c3; bv = 3; }
                }
                var[k] = (unsigned char) bv;
                raw[k] = c;
            }
        }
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
fq_proxy_frame(const lame_internal_flags * gfc, const flame_params_t * fp, const fq_frame * f, double l2,
               float *bits_out, float *D_out)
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
            fq_proxy_unit(fp, u, lambda, &b1, &D1);
            bits += b1;
            D += D1;
        }
    *bits_out = bits;
    *D_out = D;
}
#endif

/*
 * Branchless 2-accumulator 4/8-lambda NEON proxy evaluator:
 * - Zero branches inside k-loop (missing variants already have dist == FQ_BIG)
 * - Uses precomputed fbp[v][b][k] whenever all lambdas in batch <= hole_lam_cap (1 FMA instead of 2)
 * - 2-way k-unrolled accumulators break ARM64 fcmp+bsl 5-cycle dependency chain
 * - 100% bit-exact vs scalar fq_proxy_unit.
 */
static void
fq_proxy_frame_batch(const lame_internal_flags * gfc, const flame_params_t * fp, const fq_frame * f,
                     const float *lams, int nlam, float *bits_out, float *D_out)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    int     gr, ch, j;
    float const hcap = fp->hole_lam_cap;
#ifdef FQ_NEON
    float   lam_pad[8];
    float32x4_t vlam0, vlam1, vlp0, vlp1, vdl0, vdl1;
    float32x4_t tot_b0 = vdupq_n_f32(0.0f), tot_b1 = vdupq_n_f32(0.0f);
    float32x4_t tot_d0 = vdupq_n_f32(0.0f), tot_d1 = vdupq_n_f32(0.0f);
    int const two_vecs = (nlam > 4);
    int     all_lo = (hcap <= 0.0f);
    if (!all_lo) {
        all_lo = 1;
        for (j = 0; j < nlam; j++)
            if (lams[j] > hcap) { all_lo = 0; break; }
    }
    for (j = 0; j < 8; j++)
        lam_pad[j] = (j < nlam) ? lams[j] : lams[nlam - 1];
    vlam0 = vld1q_f32(lam_pad);
    vlam1 = vld1q_f32(lam_pad + 4);
    if (all_lo) {
        vlp0 = vlam0;
        vlp1 = vlam1;
    }
    else {
        float32x4_t const vh = vdupq_n_f32(hcap);
        vlp0 = vminq_f32(vlam0, vh);
        vlp1 = vminq_f32(vlam1, vh);
    }
    vdl0 = vsubq_f32(vlam0, vlp0);
    vdl1 = vsubq_f32(vlam1, vlp1);
    for (gr = 0; gr < cfg->mode_gr; gr++)
        for (ch = 0; ch < cfg->channels_out; ch++) {
            const fq_unit *const u = &f->units[gr * 2 + ch];
            int     b;
            if (!u->active)
                continue;
            for (b = 0; b < u->nb; b++) {
                int const km = u->kmax[b];
                unsigned char const hv = u->has_v[b];
                float const dz = u->dz[b], pz = u->pz[b];
                float32x4_t const vdz = vdupq_n_f32(dz);
                if (km <= 1) {
                    tot_d0 = vaddq_f32(tot_d0, vdz);
                    if (two_vecs) tot_d1 = vaddq_f32(tot_d1, vdz);
                    continue;
                }
                {
                    int const fast_p = (all_lo || pz == 0.0f);
                    float32x4_t best0a = (pz == 0.0f) ? vdz : vfmaq_f32(vdz, vlp0, vdupq_n_f32(pz));
                    float32x4_t best0b = best0a;
                    float32x4_t bb0a = vdupq_n_f32(0.0f), bd0a = vdz;
                    float32x4_t bb0b = bb0a, bd0b = vdz;
                    float32x4_t best1a = two_vecs ? ((pz == 0.0f) ? vdz : vfmaq_f32(vdz, vlp1, vdupq_n_f32(pz))) : vdz;
                    float32x4_t best1b = best1a;
                    float32x4_t bb1a = vdupq_n_f32(0.0f), bd1a = vdz;
                    float32x4_t bb1b = bb1a, bd1b = vdz;
                    int     k, v;
                    for (v = 0; v < FQ_NV; v++) {
                        const float *restrict dv, *restrict fv, *restrict qv, *restrict pv;
                        if (v > 0 && !((hv >> v) & 1))
                            continue;
                        dv = u->dist[v][b];
                        fv = u->fb[v][b];
                        if (fast_p) {
                            qv = (pz == 0.0f) ? fv : u->fbp[v][b];
                            if (!two_vecs) {
                                for (k = 1; k + 1 < km; k += 2) {
                                    float32x4_t const vda = vdupq_n_f32(dv[k]);
                                    float32x4_t const vdb = vdupq_n_f32(dv[k + 1]);
                                    float32x4_t const ca = vfmaq_f32(vda, vlam0, vdupq_n_f32(qv[k]));
                                    float32x4_t const cb = vfmaq_f32(vdb, vlam0, vdupq_n_f32(qv[k + 1]));
                                    uint32x4_t const ma = vcltq_f32(ca, best0a);
                                    uint32x4_t const mb = vcltq_f32(cb, best0b);
                                    best0a = vbslq_f32(ma, ca, best0a);
                                    best0b = vbslq_f32(mb, cb, best0b);
                                    bb0a = vbslq_f32(ma, vdupq_n_f32(fv[k]), bb0a);
                                    bb0b = vbslq_f32(mb, vdupq_n_f32(fv[k + 1]), bb0b);
                                    bd0a = vbslq_f32(ma, vda, bd0a);
                                    bd0b = vbslq_f32(mb, vdb, bd0b);
                                }
                                if (k < km) {
                                    float32x4_t const vda = vdupq_n_f32(dv[k]);
                                    float32x4_t const ca = vfmaq_f32(vda, vlam0, vdupq_n_f32(qv[k]));
                                    uint32x4_t const ma = vcltq_f32(ca, best0a);
                                    best0a = vbslq_f32(ma, ca, best0a);
                                    bb0a = vbslq_f32(ma, vdupq_n_f32(fv[k]), bb0a);
                                    bd0a = vbslq_f32(ma, vda, bd0a);
                                }
                            }
                            else {
#ifdef __aarch64__
#define FQ_PB_STEP_A(V_, Q_, F_, L_) do { \
                                    float32x4_t const vd_ = vdupq_laneq_f32((V_), L_); \
                                    float32x4_t const vf_ = vdupq_laneq_f32((F_), L_); \
                                    float32x4_t const c0_ = vfmaq_laneq_f32(vd_, vlam0, (Q_), L_); \
                                    float32x4_t const c1_ = vfmaq_laneq_f32(vd_, vlam1, (Q_), L_); \
                                    uint32x4_t const m0_ = vcltq_f32(c0_, best0a); \
                                    uint32x4_t const m1_ = vcltq_f32(c1_, best1a); \
                                    best0a = vbslq_f32(m0_, c0_, best0a); \
                                    bb0a = vbslq_f32(m0_, vf_, bb0a); \
                                    bd0a = vbslq_f32(m0_, vd_, bd0a); \
                                    best1a = vbslq_f32(m1_, c1_, best1a); \
                                    bb1a = vbslq_f32(m1_, vf_, bb1a); \
                                    bd1a = vbslq_f32(m1_, vd_, bd1a); \
                                } while (0)
#define FQ_PB_STEP_B(V_, Q_, F_, L_) do { \
                                    float32x4_t const vd_ = vdupq_laneq_f32((V_), L_); \
                                    float32x4_t const vf_ = vdupq_laneq_f32((F_), L_); \
                                    float32x4_t const c0_ = vfmaq_laneq_f32(vd_, vlam0, (Q_), L_); \
                                    float32x4_t const c1_ = vfmaq_laneq_f32(vd_, vlam1, (Q_), L_); \
                                    uint32x4_t const m0_ = vcltq_f32(c0_, best0b); \
                                    uint32x4_t const m1_ = vcltq_f32(c1_, best1b); \
                                    best0b = vbslq_f32(m0_, c0_, best0b); \
                                    bb0b = vbslq_f32(m0_, vf_, bb0b); \
                                    bd0b = vbslq_f32(m0_, vd_, bd0b); \
                                    best1b = vbslq_f32(m1_, c1_, best1b); \
                                    bb1b = vbslq_f32(m1_, vf_, bb1b); \
                                    bd1b = vbslq_f32(m1_, vd_, bd1b); \
                                } while (0)
                                for (k = 1; k + 3 < km; k += 4) {
                                    float32x4_t const vdv = vld1q_f32(dv + k);
                                    float32x4_t const vqv = vld1q_f32(qv + k);
                                    float32x4_t const vfv = vld1q_f32(fv + k);
                                    FQ_PB_STEP_A(vdv, vqv, vfv, 0);
                                    FQ_PB_STEP_B(vdv, vqv, vfv, 1);
                                    FQ_PB_STEP_A(vdv, vqv, vfv, 2);
                                    FQ_PB_STEP_B(vdv, vqv, vfv, 3);
                                }
#undef FQ_PB_STEP_A
#undef FQ_PB_STEP_B
                                for (; k < km; k++) {
#else
                                for (k = 1; k + 1 < km; k += 2) {
                                    float32x4_t const vda = vdupq_n_f32(dv[k]);
                                    float32x4_t const vdb = vdupq_n_f32(dv[k + 1]);
                                    float32x4_t const vqa = vdupq_n_f32(qv[k]);
                                    float32x4_t const vqb = vdupq_n_f32(qv[k + 1]);
                                    float32x4_t const vfa = vdupq_n_f32(fv[k]);
                                    float32x4_t const vfb = vdupq_n_f32(fv[k + 1]);
                                    float32x4_t const c0a = vfmaq_f32(vda, vlam0, vqa);
                                    float32x4_t const c0b = vfmaq_f32(vdb, vlam0, vqb);
                                    float32x4_t const c1a = vfmaq_f32(vda, vlam1, vqa);
                                    float32x4_t const c1b = vfmaq_f32(vdb, vlam1, vqb);
                                    uint32x4_t const m0a = vcltq_f32(c0a, best0a);
                                    uint32x4_t const m0b = vcltq_f32(c0b, best0b);
                                    uint32x4_t const m1a = vcltq_f32(c1a, best1a);
                                    uint32x4_t const m1b = vcltq_f32(c1b, best1b);
                                    best0a = vbslq_f32(m0a, c0a, best0a);
                                    best0b = vbslq_f32(m0b, c0b, best0b);
                                    bb0a = vbslq_f32(m0a, vfa, bb0a);
                                    bb0b = vbslq_f32(m0b, vfb, bb0b);
                                    bd0a = vbslq_f32(m0a, vda, bd0a);
                                    bd0b = vbslq_f32(m0b, vdb, bd0b);
                                    best1a = vbslq_f32(m1a, c1a, best1a);
                                    best1b = vbslq_f32(m1b, c1b, best1b);
                                    bb1a = vbslq_f32(m1a, vfa, bb1a);
                                    bb1b = vbslq_f32(m1b, vfb, bb1b);
                                    bd1a = vbslq_f32(m1a, vda, bd1a);
                                    bd1b = vbslq_f32(m1b, vdb, bd1b);
                                }
                                if (k < km) {
#endif
                                    float32x4_t const vd = vdupq_n_f32(dv[k]);
                                    float32x4_t const vq = vdupq_n_f32(qv[k]);
                                    float32x4_t const vf = vdupq_n_f32(fv[k]);
                                    float32x4_t const c0 = vfmaq_f32(vd, vlam0, vq);
                                    float32x4_t const c1 = vfmaq_f32(vd, vlam1, vq);
                                    uint32x4_t const m0 = vcltq_f32(c0, best0a);
                                    uint32x4_t const m1 = vcltq_f32(c1, best1a);
                                    best0a = vbslq_f32(m0, c0, best0a);
                                    bb0a = vbslq_f32(m0, vf, bb0a);
                                    bd0a = vbslq_f32(m0, vd, bd0a);
                                    best1a = vbslq_f32(m1, c1, best1a);
                                    bb1a = vbslq_f32(m1, vf, bb1a);
                                    bd1a = vbslq_f32(m1, vd, bd1a);
                                }
                            }
                        }
                        else {
                            pv = u->fbp[v][b];
                            if (!two_vecs) {
                                for (k = 1; k + 1 < km; k += 2) {
                                    float32x4_t const vda = vdupq_n_f32(dv[k]);
                                    float32x4_t const vdb = vdupq_n_f32(dv[k + 1]);
                                    float32x4_t const vfa = vdupq_n_f32(fv[k]);
                                    float32x4_t const vfb = vdupq_n_f32(fv[k + 1]);
                                    float32x4_t const ca = vfmaq_f32(vfmaq_f32(vda, vdl0, vfa), vlp0, vdupq_n_f32(pv[k]));
                                    float32x4_t const cb = vfmaq_f32(vfmaq_f32(vdb, vdl0, vfb), vlp0, vdupq_n_f32(pv[k + 1]));
                                    uint32x4_t const ma = vcltq_f32(ca, best0a);
                                    uint32x4_t const mb = vcltq_f32(cb, best0b);
                                    best0a = vbslq_f32(ma, ca, best0a);
                                    best0b = vbslq_f32(mb, cb, best0b);
                                    bb0a = vbslq_f32(ma, vfa, bb0a);
                                    bb0b = vbslq_f32(mb, vfb, bb0b);
                                    bd0a = vbslq_f32(ma, vda, bd0a);
                                    bd0b = vbslq_f32(mb, vdb, bd0b);
                                }
                                if (k < km) {
                                    float32x4_t const vda = vdupq_n_f32(dv[k]);
                                    float32x4_t const vfa = vdupq_n_f32(fv[k]);
                                    float32x4_t const ca = vfmaq_f32(vfmaq_f32(vda, vdl0, vfa), vlp0, vdupq_n_f32(pv[k]));
                                    uint32x4_t const ma = vcltq_f32(ca, best0a);
                                    best0a = vbslq_f32(ma, ca, best0a);
                                    bb0a = vbslq_f32(ma, vfa, bb0a);
                                    bd0a = vbslq_f32(ma, vda, bd0a);
                                }
                            }
                            else {
                                for (k = 1; k + 1 < km; k += 2) {
                                    float32x4_t const vda = vdupq_n_f32(dv[k]);
                                    float32x4_t const vdb = vdupq_n_f32(dv[k + 1]);
                                    float32x4_t const vfa = vdupq_n_f32(fv[k]);
                                    float32x4_t const vfb = vdupq_n_f32(fv[k + 1]);
                                    float32x4_t const vpa = vdupq_n_f32(pv[k]);
                                    float32x4_t const vpb = vdupq_n_f32(pv[k + 1]);
                                    float32x4_t const c0a = vfmaq_f32(vfmaq_f32(vda, vdl0, vfa), vlp0, vpa);
                                    float32x4_t const c0b = vfmaq_f32(vfmaq_f32(vdb, vdl0, vfb), vlp0, vpb);
                                    float32x4_t const c1a = vfmaq_f32(vfmaq_f32(vda, vdl1, vfa), vlp1, vpa);
                                    float32x4_t const c1b = vfmaq_f32(vfmaq_f32(vdb, vdl1, vfb), vlp1, vpb);
                                    uint32x4_t const m0a = vcltq_f32(c0a, best0a);
                                    uint32x4_t const m0b = vcltq_f32(c0b, best0b);
                                    uint32x4_t const m1a = vcltq_f32(c1a, best1a);
                                    uint32x4_t const m1b = vcltq_f32(c1b, best1b);
                                    best0a = vbslq_f32(m0a, c0a, best0a);
                                    best0b = vbslq_f32(m0b, c0b, best0b);
                                    bb0a = vbslq_f32(m0a, vfa, bb0a);
                                    bb0b = vbslq_f32(m0b, vfb, bb0b);
                                    bd0a = vbslq_f32(m0a, vda, bd0a);
                                    bd0b = vbslq_f32(m0b, vdb, bd0b);
                                    best1a = vbslq_f32(m1a, c1a, best1a);
                                    best1b = vbslq_f32(m1b, c1b, best1b);
                                    bb1a = vbslq_f32(m1a, vfa, bb1a);
                                    bb1b = vbslq_f32(m1b, vfb, bb1b);
                                    bd1a = vbslq_f32(m1a, vda, bd1a);
                                    bd1b = vbslq_f32(m1b, vdb, bd1b);
                                }
                                if (k < km) {
                                    float32x4_t const vd = vdupq_n_f32(dv[k]);
                                    float32x4_t const vf = vdupq_n_f32(fv[k]);
                                    float32x4_t const vp = vdupq_n_f32(pv[k]);
                                    float32x4_t const c0 = vfmaq_f32(vfmaq_f32(vd, vdl0, vf), vlp0, vp);
                                    float32x4_t const c1 = vfmaq_f32(vfmaq_f32(vd, vdl1, vf), vlp1, vp);
                                    uint32x4_t const m0 = vcltq_f32(c0, best0a);
                                    uint32x4_t const m1 = vcltq_f32(c1, best1a);
                                    best0a = vbslq_f32(m0, c0, best0a);
                                    bb0a = vbslq_f32(m0, vf, bb0a);
                                    bd0a = vbslq_f32(m0, vd, bd0a);
                                    best1a = vbslq_f32(m1, c1, best1a);
                                    bb1a = vbslq_f32(m1, vf, bb1a);
                                    bd1a = vbslq_f32(m1, vd, bd1a);
                                }
                            }
                        }
                    }
                    {
                        uint32x4_t const m0_win = vcltq_f32(best0b, best0a);
                        bb0a = vbslq_f32(m0_win, bb0b, bb0a);
                        bd0a = vbslq_f32(m0_win, bd0b, bd0a);
                    }
                    tot_b0 = vaddq_f32(tot_b0, bb0a);
                    tot_d0 = vaddq_f32(tot_d0, bd0a);
                    if (two_vecs) {
                        uint32x4_t const m1_win = vcltq_f32(best1b, best1a);
                        bb1a = vbslq_f32(m1_win, bb1b, bb1a);
                        bd1a = vbslq_f32(m1_win, bd1b, bd1a);
                        tot_b1 = vaddq_f32(tot_b1, bb1a);
                        tot_d1 = vaddq_f32(tot_d1, bd1a);
                    }
                }
            }
        }
    {
        float   b_tmp[8], d_tmp[8];
        vst1q_f32(b_tmp, tot_b0);
        vst1q_f32(d_tmp, tot_d0);
        if (two_vecs) {
            vst1q_f32(b_tmp + 4, tot_b1);
            vst1q_f32(d_tmp + 4, tot_d1);
        }
        for (j = 0; j < nlam; j++) {
            bits_out[j] = b_tmp[j];
            D_out[j] = d_tmp[j];
        }
    }
#ifdef FQ_CHECK
    for (j = 0; j < nlam; j++) {
        float   b_ref, D_ref;
        float const lam = lams[j];
        float const obj_b = D_out[j] + lam * bits_out[j];
        float   obj_r;
        fq_proxy_frame(gfc, fp, f, log2((double) lam), &b_ref, &D_ref);
        obj_r = D_ref + lam * b_ref;
        if (fabsf(obj_b - obj_r) > 2e-3f * (fabsf(obj_r) + 1e-5f)
            && fabsf(bits_out[j] - b_ref) > 4.0f) {
            fprintf(stderr, "flame: batch proxy mismatch b=%.1f vs %.1f D=%.6g vs %.6g obj=%.6g vs %.6g\n",
                    bits_out[j], b_ref, D_out[j], D_ref, obj_b, obj_r);
            abort();
        }
    }
#endif
#else
    for (j = 0; j < nlam; j++) {
        float const lam = lams[j];
        float const lp = (hcap > 0.0f && lam > hcap) ? hcap : lam;
        float   tb = 0.0f, tD = 0.0f;
        for (gr = 0; gr < cfg->mode_gr; gr++)
            for (ch = 0; ch < cfg->channels_out; ch++) {
                const fq_unit *const u = &f->units[gr * 2 + ch];
                int     b;
                if (!u->active)
                    continue;
                for (b = 0; b < u->nb; b++) {
                    int const km = u->kmax[b];
                    unsigned char const hv = u->has_v[b];
                    float   best = u->dz[b] + lp * u->pz[b], bb = 0.0f, bd = u->dz[b];
                    int     k, v;
                    for (v = 0; v < FQ_NV; v++) {
                        if (v > 0 && !((hv >> v) & 1))
                            continue;
                        for (k = 1; k < km; k++) {
                            float   c;
                            if (v > 0 && u->dist[v][b][k] >= FQ_BIG)
                                continue;
                            c = (u->pz[b] > 0.0f)
                                ? (u->dist[v][b][k] + (lam - lp) * u->fb[v][b][k] + lp * u->fbp[v][b][k])
                                : (u->dist[v][b][k] + lam * u->fb[v][b][k]);
                            if (c < best) {
                                best = c;
                                bb = u->fb[v][b][k];
                                bd = u->dist[v][b][k];
                            }
                        }
                    }
                    tb += bb;
                    tD += bd;
                }
            }
        bits_out[j] = tb;
        D_out[j] = tD;
    }
#endif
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
                double l2c, int maxbits, float proxy_b_ratio, float proxy_D_ratio, double *l2_mean)
{
    float   tl2[FQ_PTS], tD[FQ_PTS], D;
    int     tb[FQ_PTS], n = 0, i = 1, nd = 0, b;
    int const half = FQ_PTS / 2 - 1;
    int const lowbits = f->mean_bits / 10;
    float const topbits = 1.50f;
    float   dl2[FQ_PTS], dD[FQ_PTS];
    int     db[FQ_PTS];
    double  l2 = l2c, start = l2c;
    float const rb = proxy_b_ratio, rD = proxy_D_ratio;
    float   pb, pD;
    (void) sc;

    /* Fast path: batch start + first 7 downward lambdas in ONE 8-lambda NEON pass (zero fq_frame_eval!) */
    {
        float   blams[8], bp[8], bD[8];
        double  bl2_v[8];
        int     nb = 1, bi;
        bl2_v[0] = start;
        blams[0] = (float) pow(2.0, start);
        l2 = start - fp->ptstep;
        i = 1;
        while (nb < 8 && i < half && l2 >= start - (half - 1) * fp->ptstep - 1e-9 && l2 >= f->l2_floor) {
            bl2_v[nb] = l2;
            blams[nb] = (float) pow(2.0, l2);
            nb++;
            i++;
            l2 -= fp->ptstep * (i > FQ_DENSE ? FQ_SPARSE : 1);
        }
        fq_proxy_frame_batch(gfc, fp, f, blams, nb, bp, bD);
        b = (int) (bp[0] * rb + 0.5f);
        D = bD[0] * rD;
        if (b <= maxbits && (b > 0 || D <= 0.0f)) {
            dl2[0] = (float) start;
            db[0] = b;
            dD[0] = D;
            nd = 1;
            if (b > 0 && b < maxbits) {
                for (bi = 1; bi < nb; bi++) {
                    b = (int) (bp[bi] * rb);
                    D = bD[bi] * rD;
                    dl2[nd] = (float) bl2_v[bi];
                    db[nd] = b;
                    dD[nd] = D;
                    nd++;
                    if (b >= maxbits || b <= 0)
                        break;
                }
            }
        }
        else {
            /* Rare case: start exceeded maxbits or coded to 0 bits on audible frame; adjust start */
            if (b > maxbits) {
                while (b > maxbits && start < 40) {
                    float   lam_s;
                    start += (b > 2 * maxbits) ? 4 : 1;
                    lam_s = (float) pow(2.0, start);
                    fq_proxy_frame_batch(gfc, fp, f, &lam_s, 1, &pb, &pD);
                    b = (int) (pb * rb + 0.5f);
                    D = pD * rD;
                }
            }
            else if (b == 0 && D > 0.0f) {
                double  lo_start = start;
                while (lo_start > -24 && b == 0) {
                    float   lam_s;
                    lo_start -= 4;
                    if (lo_start < f->l2_floor)
                        (void) fq_extend(gfc, fp, f, Min(lo_start, f->l2_floor - FQ_DEEPER));
                    lam_s = (float) pow(2.0, lo_start);
                    fq_proxy_frame_batch(gfc, fp, f, &lam_s, 1, &pb, &pD);
                    b = (int) (pb * rb + 0.5f);
                    D = pD * rD;
                    if (b > maxbits) {
                        double  a = lo_start, c = lo_start + 4;
                        lo_start = c;
                        for (bi = 0; bi < 4; bi++) {
                            double const m = 0.5 * (a + c);
                            float   lam_m = (float) pow(2.0, m);
                            int     bm;
                            fq_proxy_frame_batch(gfc, fp, f, &lam_m, 1, &pb, &pD);
                            bm = (int) (pb * rb + 0.5f);
                            if (bm <= maxbits && bm > 0) { lo_start = m; c = m; }
                            else if (bm > maxbits) a = m;
                            else c = m;
                        }
                        lam_s = (float) pow(2.0, lo_start);
                        fq_proxy_frame_batch(gfc, fp, f, &lam_s, 1, &pb, &pD);
                        b = (int) (pb * rb + 0.5f);
                        D = pD * rD;
                        break;
                    }
                }
                start = lo_start;
            }
            dl2[0] = (float) start;
            db[0] = b;
            dD[0] = D;
            nd = 1;
            l2 = start - fp->ptstep;
            i = 1;
        }
    }
    /* remaining downwards in lambda: more bits (evaluated in 8-lambda NEON batches!) */
    while (nd > 0 && i < half && b < maxbits && b > 0 && l2 >= start - (half - 1) * fp->ptstep - 1e-9) {
        float   blams[8], bp[8], bD[8];
        double  bl2_v[8];
        int     nb = 0, bi;
        if (l2 < f->l2_floor) {
            if (b >= maxbits || b >= topbits * f->mean_bits || !fq_extend(gfc, fp, f, Min(l2, f->l2_floor - FQ_DEEPER)))
                break;
        }
        while (nb < 8 && i < half && l2 >= start - (half - 1) * fp->ptstep - 1e-9 && l2 >= f->l2_floor) {
            bl2_v[nb] = l2;
            blams[nb] = (float) pow(2.0, l2);
            nb++;
            i++;
            l2 -= fp->ptstep * (i > FQ_DENSE ? FQ_SPARSE : 1);
        }
        if (nb == 0)
            break;
        fq_proxy_frame_batch(gfc, fp, f, blams, nb, bp, bD);
        for (bi = 0; bi < nb; bi++) {
            b = (int) (bp[bi] * rb);
            D = bD[bi] * rD;
            dl2[nd] = (float) bl2_v[bi];
            db[nd] = b;
            dD[nd] = D;
            nd++;
            if (b >= maxbits || b <= 0)
                break;
        }
    }
    for (i = nd - 1; i >= 0; i--) {
        tl2[n] = dl2[i];
        tb[n] = db[i];
        tD[n] = dD[i];
        n++;
    }
    /* upwards: fewer bits (evaluated in 4-lambda NEON batches to avoid overshooting lowbits!) */
    b = nd > 0 ? db[0] : maxbits;
    l2 = start + fp->ptstep;
    i = 0;
    while (i < half && b > lowbits && l2 <= start + half * fp->ptstep + 1e-9) {
        float   blams[4], bp[4], bD[4];
        double  bl2_v[4];
        int     nb = 0, bi;
        while (nb < 4 && i < half && l2 <= start + half * fp->ptstep + 1e-9) {
            bl2_v[nb] = l2;
            blams[nb] = (float) pow(2.0, l2);
            nb++;
            i++;
            l2 += fp->ptstep * (i >= FQ_DENSE ? FQ_SPARSE : 1);
        }
        fq_proxy_frame_batch(gfc, fp, f, blams, nb, bp, bD);
        for (bi = 0; bi < nb; bi++) {
            b = (int) (bp[bi] * rb);
            D = bD[bi] * rD;
            tl2[n] = (float) bl2_v[bi];
            tb[n] = b;
            tD[n] = D;
            n++;
            if (b <= lowbits)
                break;
        }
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
                    sD = (sub == 2) ? sqrtf(sD * f->pt_D[i + 1]) : (sD * powf(f->pt_D[i + 1] / sD, t));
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
    int const R2 = R / 2;
    int const R4 = R2 / 2;
    int const n = st->count;
    float const lam_end = (float) pow(2.0, st->l2_last) * st->p.endval;
    float  *Vn = st->V[0], *Vc = st->V[1];
    int     i, r, budget = 0;
    int const r0 = Min(resv_bits, resv_max) / 8;
    int const use_r4 = (R4 >= 16 && n > 5);
    int const i_split = use_r4 ? 4 : (n - 1);

    /* Distant frames i = n-1..7 run on a 4-byte (32-bit) grid (R4 states), near frames
       i = 6..1 run on a 2-byte (16-bit) grid (R2 states), and frame 0 uses 1-byte resolution. */
    if (use_r4) {
        for (r = 0; r <= R4; r++)
            Vn[r] = -lam_end * 32.0f * r;
        for (i = n - 1; i > i_split; i--) {
            const fq_frame *const f = &st->q[(st->head + i) % st->cap];
            int const rcap4 = (st->p.reset_frame > 0 && st->nout + i == st->p.reset_frame - 1) ? 0 : R4;
            int     j, np = 0;
            int     pshift[FQ_PTS * FQ_SUB];
            float   pD[FQ_PTS * FQ_SUB];
            for (r = 0; r <= R4; r++)
                Vc[r] = FQ_BIG;
            for (j = 0; j < f->npts; j++) {
                int const bits = f->pt_bits[j];
                float const D = f->pt_D[j];
                int     shift4 = (f->mean_bits >= bits) ? (f->mean_bits - bits) / 32 : -((bits - f->mean_bits + 31) / 32);
                if (shift4 > R4 + 1) shift4 = R4 + 1;
                if (shift4 < -(R4 + 1)) shift4 = -(R4 + 1);
                if (np > 0 && pshift[np - 1] == shift4) {
                    if (D < pD[np - 1])
                        pD[np - 1] = D;
                }
                else {
                    pshift[np] = shift4;
                    pD[np] = D;
                    np++;
                }
            }
            {
                float  *restrict vp = st->Vp + (R4 + 1);
                float  *restrict vc = Vc;
                for (r = -(R4 + 1); r < 0; r++)
                    vp[r] = FQ_BIG;
                for (r = 0; r <= rcap4; r++)
                    vp[r] = Vn[r];
                for (; r <= 2 * R4 + 1; r++)
                    vp[r] = Vn[rcap4];
                for (j = 0; j + 4 <= np; j += 4) {
                    const float *restrict a0 = vp + pshift[j], *restrict a1 = vp + pshift[j + 1];
                    const float *restrict a2 = vp + pshift[j + 2], *restrict a3 = vp + pshift[j + 3];
                    float const D0 = pD[j], D1 = pD[j + 1], D2 = pD[j + 2], D3 = pD[j + 3];
#ifdef FQ_NEON
                    float32x4_t const vD0 = vdupq_n_f32(D0), vD1 = vdupq_n_f32(D1);
                    float32x4_t const vD2 = vdupq_n_f32(D2), vD3 = vdupq_n_f32(D3);
                    for (r = 0; r + 8 <= R4 + 1; r += 8) {
                        float32x4_t v_lo = vld1q_f32(vc + r);
                        float32x4_t v_hi = vld1q_f32(vc + r + 4);
                        v_lo = vminq_f32(v_lo, vaddq_f32(vD0, vld1q_f32(a0 + r)));
                        v_hi = vminq_f32(v_hi, vaddq_f32(vD0, vld1q_f32(a0 + r + 4)));
                        v_lo = vminq_f32(v_lo, vaddq_f32(vD1, vld1q_f32(a1 + r)));
                        v_hi = vminq_f32(v_hi, vaddq_f32(vD1, vld1q_f32(a1 + r + 4)));
                        v_lo = vminq_f32(v_lo, vaddq_f32(vD2, vld1q_f32(a2 + r)));
                        v_hi = vminq_f32(v_hi, vaddq_f32(vD2, vld1q_f32(a2 + r + 4)));
                        v_lo = vminq_f32(v_lo, vaddq_f32(vD3, vld1q_f32(a3 + r)));
                        v_hi = vminq_f32(v_hi, vaddq_f32(vD3, vld1q_f32(a3 + r + 4)));
                        vst1q_f32(vc + r, v_lo);
                        vst1q_f32(vc + r + 4, v_hi);
                    }
                    for (; r <= R4; r++) {
                        float   v = vc[r];
                        float const v0 = D0 + a0[r], v1 = D1 + a1[r], v2 = D2 + a2[r], v3 = D3 + a3[r];
                        v = v0 < v ? v0 : v; v = v1 < v ? v1 : v;
                        v = v2 < v ? v2 : v; v = v3 < v ? v3 : v;
                        vc[r] = v;
                    }
#else
                    for (r = 0; r <= R4; r++) {
                        float   v = vc[r];
                        float const v0 = D0 + a0[r], v1 = D1 + a1[r], v2 = D2 + a2[r], v3 = D3 + a3[r];
                        v = v0 < v ? v0 : v; v = v1 < v ? v1 : v;
                        v = v2 < v ? v2 : v; v = v3 < v ? v3 : v;
                        vc[r] = v;
                    }
#endif
                }
                for (; j < np; j++) {
                    const float *restrict a0 = vp + pshift[j];
                    float const D0 = pD[j];
                    for (r = 0; r <= R4; r++) {
                        float const v0 = D0 + a0[r];
                        vc[r] = v0 < vc[r] ? v0 : vc[r];
                    }
                }
            }
            for (r = 0; r <= R4; r++)
                if (Vc[r] >= FQ_BIG) {
                    float const D = f->pt_D[f->npts - 1];
                    int const need = f->pt_bits[f->npts - 1];
                    int const avail = f->mean_bits + 32 * r;
                    Vc[r] = D * (1.0f + 4.0f * (need - avail) / (float) Max(need, 1)) + Vn[0];
                }
            {
                float  *const t = Vn;
                Vn = Vc;
                Vc = t;
            }
        }
        /* Expand 4-byte Vn[0..R4] to 2-byte Vc[0..R2] */
        for (r = 0; r <= R2; r++) {
            int const k = r >> 1;
            if ((r & 1) == 0)
                Vc[r] = (k <= R4) ? Vn[k] : (Vn[R4] + (float) (k - R4) * (Vn[R4] - Vn[R4 - 1]));
            else if (k + 1 <= R4)
                Vc[r] = 0.5f * (Vn[k] + Vn[k + 1]);
            else
                Vc[r] = Vn[R4] + 0.5f * (Vn[R4] - Vn[R4 - 1]);
        }
        {
            float  *const t = Vn;
            Vn = Vc;
            Vc = t;
        }
    }
    else {
        for (r = 0; r <= R2; r++)
            Vn[r] = -lam_end * 16.0f * r;
    }
    for (i = i_split; i >= 1; i--) {
        const fq_frame *const f = &st->q[(st->head + i) % st->cap];
        int const rcap2 = (st->p.reset_frame > 0 && st->nout + i == st->p.reset_frame - 1) ? 0 : R2;
        int     j, np = 0;
        int     pshift[FQ_PTS * FQ_SUB];
        float   pD[FQ_PTS * FQ_SUB];
        for (r = 0; r <= R2; r++)
            Vc[r] = FQ_BIG;
        for (j = 0; j < f->nsub; j++) {
            int const bits = f->sub_bits[j];
            float const D = f->sub_D[j];
            int     shift2 = (f->mean_bits >= bits) ? (f->mean_bits - bits) / 16 : -((bits - f->mean_bits + 15) / 16);
            if (shift2 > R2 + 1)
                shift2 = R2 + 1;
            if (shift2 < -(R2 + 1))
                shift2 = -(R2 + 1);
            if (np > 0 && pshift[np - 1] == shift2) {
                if (D < pD[np - 1])
                    pD[np - 1] = D;
            }
            else {
                pshift[np] = shift2;
                pD[np] = D;
                np++;
            }
        }
        {
            float  *restrict vp = st->Vp + (R2 + 1);
            float  *restrict vc = Vc;
            for (r = -(R2 + 1); r < 0; r++)
                vp[r] = FQ_BIG;
            for (r = 0; r <= rcap2; r++)
                vp[r] = Vn[r];
            for (; r <= 2 * R2 + 1; r++)
                vp[r] = Vn[rcap2];
            for (j = 0; j + 4 <= np; j += 4) {
                const float *restrict a0 = vp + pshift[j], *restrict a1 = vp + pshift[j + 1];
                const float *restrict a2 = vp + pshift[j + 2], *restrict a3 = vp + pshift[j + 3];
                float const D0 = pD[j], D1 = pD[j + 1], D2 = pD[j + 2], D3 = pD[j + 3];
#ifdef FQ_NEON
                float32x4_t const vD0 = vdupq_n_f32(D0), vD1 = vdupq_n_f32(D1);
                float32x4_t const vD2 = vdupq_n_f32(D2), vD3 = vdupq_n_f32(D3);
                for (r = 0; r + 8 <= R2 + 1; r += 8) {
                    float32x4_t v_lo = vld1q_f32(vc + r);
                    float32x4_t v_hi = vld1q_f32(vc + r + 4);
                    v_lo = vminq_f32(v_lo, vaddq_f32(vD0, vld1q_f32(a0 + r)));
                    v_hi = vminq_f32(v_hi, vaddq_f32(vD0, vld1q_f32(a0 + r + 4)));
                    v_lo = vminq_f32(v_lo, vaddq_f32(vD1, vld1q_f32(a1 + r)));
                    v_hi = vminq_f32(v_hi, vaddq_f32(vD1, vld1q_f32(a1 + r + 4)));
                    v_lo = vminq_f32(v_lo, vaddq_f32(vD2, vld1q_f32(a2 + r)));
                    v_hi = vminq_f32(v_hi, vaddq_f32(vD2, vld1q_f32(a2 + r + 4)));
                    v_lo = vminq_f32(v_lo, vaddq_f32(vD3, vld1q_f32(a3 + r)));
                    v_hi = vminq_f32(v_hi, vaddq_f32(vD3, vld1q_f32(a3 + r + 4)));
                    vst1q_f32(vc + r, v_lo);
                    vst1q_f32(vc + r + 4, v_hi);
                }
                for (; r <= R2; r++) {
                    float   v = vc[r];
                    float const v0 = D0 + a0[r], v1 = D1 + a1[r], v2 = D2 + a2[r], v3 = D3 + a3[r];
                    v = v0 < v ? v0 : v;
                    v = v1 < v ? v1 : v;
                    v = v2 < v ? v2 : v;
                    v = v3 < v ? v3 : v;
                    vc[r] = v;
                }
#else
                for (r = 0; r <= R2; r++) {
                    float   v = vc[r];
                    float const v0 = D0 + a0[r], v1 = D1 + a1[r], v2 = D2 + a2[r], v3 = D3 + a3[r];
                    v = v0 < v ? v0 : v;
                    v = v1 < v ? v1 : v;
                    v = v2 < v ? v2 : v;
                    v = v3 < v ? v3 : v;
                    vc[r] = v;
                }
#endif
            }
            for (; j < np; j++) {
                const float *restrict a0 = vp + pshift[j];
                float const D0 = pD[j];
                for (r = 0; r <= R2; r++) {
                    float const v0 = D0 + a0[r];
                    vc[r] = v0 < vc[r] ? v0 : vc[r];
                }
            }
        }
        for (r = 0; r <= R2; r++)
            if (Vc[r] >= FQ_BIG) {
                float const D = f->pt_D[f->npts - 1];
                int const need = f->pt_bits[f->npts - 1];
                int const avail = f->mean_bits + 16 * r;
                Vc[r] = D * (1.0f + 4.0f * (need - avail) / (float) Max(need, 1)) + Vn[0];
            }
        {
            float  *const t = Vn;
            Vn = Vc;
            Vc = t;
        }
    }
    /* Expand 2-byte Vn[0..R2] to 1-byte Vc[0..R] for frame 0 */
    for (r = 0; r <= R; r++) {
        int const k = r >> 1;
        if ((r & 1) == 0)
            Vc[r] = Vn[k];
        else if (k + 1 <= R2)
            Vc[r] = 0.5f * (Vn[k] + Vn[k + 1]);
        else
            Vc[r] = R2 > 0 ? (Vn[R2] + 0.5f * (Vn[R2] - Vn[R2 - 1])) : Vn[0];
    }
    {
        const fq_frame *const f = &st->q[st->head % st->cap];
        int const rcap = (st->p.reset_frame > 0 && st->nout == st->p.reset_frame - 1) ? 0 : R;
        int     bestr = 0, j;
        float   bestv = FQ_BIG;
        st->Vfut = Vc;
        st->r0 = r0;
        st->rcap0 = rcap;
        for (j = 0; j < f->nsub; j++) {
            int const bits = f->sub_bits[j];
            float const D = f->sub_D[j];
            int const shift = (f->mean_bits >= bits) ? (f->mean_bits - bits) / 8 : -((bits - f->mean_bits + 7) / 8);
            int const nr = r0 + shift;
            if (nr >= 0) {
                int const rr = nr > rcap ? rcap : nr;
                float const v = D + Vc[rr];
                if (v < bestv) {
                    bestv = v;
                    bestr = rr;
                }
            }
        }
        if (bestv >= FQ_BIG)
            bestr = 0;
        budget = f->mean_bits + 8 * r0 - 8 * bestr;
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
               const float *Vfut, int r0, int rcap, float *est_b_ratio, float *rdoq_D_ratio, double *l2_used, float *D_used)
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    gr_quant best_quant[2][2];
    gr_huffman best_huff[2][2];
    fq_hcache best_hc[2][2];
    fq_hlayout best_lo[2][2];
    int     best_ub[2][2], best_hc_ok[2][2];
    fq_hlayout lo_u[2][2];
    int     u_bits[2][2], have_lo_u[2][2];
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
                best_hc_ok[gr][ch] = sc->last_hc_valid[gr * 2 + ch]; \
                if (best_hc_ok[gr][ch]) { \
                    best_hc[gr][ch] = sc->last_hc[gr * 2 + ch]; \
                    best_lo[gr][ch] = sc->last_lo[gr * 2 + ch]; \
                    best_ub[gr][ch] = sc->last_bits[gr * 2 + ch]; \
                } \
            } \
    } while (0)

    best_share[0] = best_share[1] = 0;
    memset(best_hc_ok, 0, sizeof(best_hc_ok));
    memset(have_lo_u, 0, sizeof(have_lo_u));
    memset(sc->last_valid, 0, sizeof(sc->last_valid));
    memset(sc->last_hc_valid, 0, sizeof(sc->last_hc_valid));
    for (gr = 0; gr < cfg->mode_gr; gr++)
        for (ch = 0; ch < cfg->channels_out; ch++) {
            best_quant[gr][ch] = f->tt[gr][ch].quant;
            best_huff[gr][ch] = f->tt[gr][ch].huffman;
        }

    if (!f->unsampled && fp->rdoq > 0) {
        /*
         * Two-stage solve when RDOQ is enabled:
         * Stage 1: search-only (zero fq_realize / zero fq_huff_bits!) coarse lambda
         *          hill-climb using estbits * est_b_ratio and D * rdoq_D_ratio.
         *          Caches winning fq_choice[4] and share[2].
         * Stage 2: realizes Stage-1 winner ONCE, runs RDOQ (Passes 1-3), then uses
         *          exact Vfut marginal KKT slope to decide whether 0 or 1-2 extra
         *          RDOQ probes are needed. Pass 4 runs once on the final winner.
         */
        double  l2 = fq_curve_l2(f, budget), bl2 = l2, step = FQ_CLIMB;
        float   bJ = FQ_BIG, J;
        float const rb_est = *est_b_ratio, rD_est = *rdoq_D_ratio;
        double const kkt_scale = (rD_est > 1e-6f) ? ((double) rb_est / (double) rD_est) : 1.0;
        int     dir, n = 0, pass, bits = 0, est_bits_bl2 = 0, have_s1 = 0, last_r = -1;
        float   raw_D_bl2 = 0.0f;
        fq_choice s1_choice[4];
        int     s1_share[2] = { 0, 0 };
        int     s1_ok = 0;
#define FQ_TRY_COARSE(l2_) do { \
            int     bits_e_, shift_, r_; \
            float   D_e_; \
            bits = fq_frame_eval(gfc, fp, sc, f, (l2_), 1.0f, &D, &ok, -1); \
            bits_e_ = (int) (bits * rb_est + 0.5f); \
            D_e_ = D * rD_est; \
            shift_ = (f->mean_bits >= bits_e_) ? (f->mean_bits - bits_e_) / 8 : -((bits_e_ - f->mean_bits + 7) / 8); \
            r_ = r0 + shift_; \
            n++; \
            J = FQ_BIG; \
            last_r = -1; \
            if (ok && r_ >= 0) { \
                last_r = r_ > rcap ? rcap : r_; \
                J = D_e_ + Vfut[last_r]; \
                if (J < bJ) { \
                    bJ = J; \
                    bl2 = (l2_); \
                    est_bits_bl2 = bits; \
                    raw_D_bl2 = D; \
                    s1_ok = ok; \
                    s1_share[0] = f->share[0]; s1_share[1] = f->share[1]; \
                    for (gr = 0; gr < cfg->mode_gr; gr++) \
                        for (ch = 0; ch < cfg->channels_out; ch++) \
                            s1_choice[gr * 2 + ch] = sc->last[gr * 2 + ch]; \
                    have_s1 = 1; \
                } \
            } \
        } while (0)
        FQ_TRY_COARSE(l2);
        if (J >= FQ_BIG) {
            for (; l2 < 40 && J >= FQ_BIG && n < 24; step *= 1.5) {
                l2 += step;
                FQ_TRY_COARSE(l2);
            }
        }
        else {
            int     kkt_done = 0;
            if (last_r > 0 && last_r < rcap) {
                float const dV0 = (last_r >= 2 && last_r + 2 <= rcap)
                    ? ((Vfut[last_r - 2] - Vfut[last_r + 2]) * (1.0f / 32.0f))
                    : ((Vfut[last_r - 1] - Vfut[last_r + 1]) * (1.0f / 16.0f));
                if (dV0 > 1e-20f) {
                    double  x0 = l2;
                    double  e0 = x0 - log2((double) dV0 * kkt_scale);
                    kkt_done = 1;
                    if (fabs(e0) >= 0.06) {
                        double  d1 = -e0;
                        double  x1;
                        int     kit;
                        if (d1 > 0.75) d1 = 0.75;
                        if (d1 < -0.75) d1 = -0.75;
                        x1 = x0 + 0.65 * d1;
                        if (x1 < f->pt_l2[0] - 4) x1 = f->pt_l2[0] - 4;
                        for (kit = 0; kit < 2; kit++) {
                            if (x1 < f->l2_floor && !fq_extend(gfc, fp, f, f->l2_floor - FQ_DEEPER))
                                f->l2_floor = -1e9;
                            FQ_TRY_COARSE(x1);
                            if (last_r <= 0 || last_r >= rcap) {
                                /* hit reservoir boundary: one local check around winner */
                                double const c = bl2;
                                double const s1 = 0.5 * step;
                                if (c - s1 >= f->pt_l2[0] - 4 && fabs((c - s1) - x0) > 0.03) {
                                    if (c - s1 < f->l2_floor && !fq_extend(gfc, fp, f, f->l2_floor - FQ_DEEPER))
                                        f->l2_floor = -1e9;
                                    FQ_TRY_COARSE(c - s1);
                                }
                                if (fabs((c + s1) - x0) > 0.03)
                                    FQ_TRY_COARSE(c + s1);
                                break;
                            }
                            {
                                float const dV1 = (last_r >= 2 && last_r + 2 <= rcap)
                                    ? ((Vfut[last_r - 2] - Vfut[last_r + 2]) * (1.0f / 32.0f))
                                    : ((Vfut[last_r - 1] - Vfut[last_r + 1]) * (1.0f / 16.0f));
                                if (dV1 <= 1e-20f)
                                    break;
                                {
                                    double const e1 = x1 - log2((double) dV1 * kkt_scale);
                                    double  x2;
                                    if (fabs(e1) < 0.06)
                                        break;
                                    if ((e1 - e0) * (x1 - x0) > 1e-6) {
                                        x2 = x1 - e1 * (x1 - x0) / (e1 - e0);
                                        if (x2 > x1 + 0.5) x2 = x1 + 0.5;
                                        if (x2 < x1 - 0.5) x2 = x1 - 0.5;
                                    }
                                    else {
                                        double  d2 = -0.65 * e1;
                                        if (d2 > 0.5) d2 = 0.5;
                                        if (d2 < -0.5) d2 = -0.5;
                                        x2 = x1 + d2;
                                    }
                                    if (x2 < f->pt_l2[0] - 4) x2 = f->pt_l2[0] - 4;
                                    if (fabs(x2 - x1) < 0.05 || fabs(x2 - x0) < 0.05)
                                        break;
                                    x0 = x1; e0 = e1; x1 = x2;
                                }
                            }
                        }
                    }
                }
            }
            if (!kkt_done) {
                int const bits_e0 = (int) (bits * rb_est + 0.5f);
                dir = (bits_e0 > budget) ? 1 : -1;
                for (pass = 0; pass < 2; pass++, dir = -dir) {
                    int     moved = 0;
                    for (;;) {
                        double const c = bl2;
                        double const nxt = c + dir * step;
                        if (dir < 0 && nxt < f->pt_l2[0] - 4)
                            break;
                        if (dir < 0 && nxt < f->l2_floor) {
                            if (!fq_extend(gfc, fp, f, f->l2_floor - FQ_DEEPER))
                                f->l2_floor = -1e9;
                        }
                        FQ_TRY_COARSE(nxt);
                        if (bl2 == c)
                            break;
                        moved = 1;
                    }
                    if (moved)
                        break;
                }
                {
                    double const c = bl2;
                    double const s1 = 0.5 * step;
                    if (c - s1 >= f->pt_l2[0] - 4) {
                        if (c - s1 < f->l2_floor && !fq_extend(gfc, fp, f, f->l2_floor - FQ_DEEPER))
                            f->l2_floor = -1e9;
                        FQ_TRY_COARSE(c - s1);
                    }
                    FQ_TRY_COARSE(c + s1);
                }
            }
        }
#undef FQ_TRY_COARSE

        /* Stage 2: exact realize + RDOQ (Passes 1-3) on Stage-1 winner, then KKT-slope check */
        l2 = bl2;
        bJ = FQ_BIG;
        n = 0;
        step = 0.5 * FQ_CLIMB;
        {
        int     cur_r2 = -1;
#define FQ_TRY_RDOQ(l2_) do { \
            int     shift_, r_; \
            bits = fq_frame_eval(gfc, fp, sc, f, (l2_), 1.0f, &D, &ok, 1); \
            shift_ = (f->mean_bits >= bits) ? (f->mean_bits - bits) / 8 : -((bits - f->mean_bits + 7) / 8); \
            r_ = r0 + shift_; \
            n++; \
            J = FQ_BIG; \
            if (ok && r_ >= 0) { \
                J = D + Vfut[r_ > rcap ? rcap : r_]; \
                if (J < bJ) { \
                    bJ = J; \
                    bl2 = (l2_); \
                    cur_r2 = r_ > rcap ? rcap : r_; \
                    FQ_KEEP(bits, D, (l2_)); \
                } \
            } \
        } while (0)
        if (have_s1 && s1_ok) {
            /* Realize Stage-1 winner ONCE (will_rdoq=1 skips pre-RDOQ huff count) + run RDOQ directly */
            float const lam_s1 = (float) pow(2.0, bl2);
            int     shift_, r_;
            bits = 0;
            D = 0.0f;
            ok = 1;
            f->share[0] = s1_share[0];
            f->share[1] = s1_share[1];
            for (gr = 0; gr < cfg->mode_gr; gr++)
                for (ch = 0; ch < cfg->channels_out; ch++) {
                    fq_unit *const u = &f->units[gr * 2 + ch];
                    fq_choice *const c = &s1_choice[gr * 2 + ch];
                    int     b_u;
                    float   d_u;
                    if (!u->active)
                        continue;
                    b_u = fq_realize(gfc, fp, &f->tt[gr][ch], u, c, f->xrpow[gr][ch], 1);
                    d_u = c->D;
                    sc->last_hc_valid[gr * 2 + ch] = 0;
                    if (b_u <= MAX_BITS_PER_CHANNEL)
                        b_u = fq_rdoq(gfc, fp, &f->tt[gr][ch], u, c, f->xrpow[gr][ch], lam_s1, 1.0f, &d_u, 0,
                                      &sc->last_hc[gr * 2 + ch], &sc->last_lo[gr * 2 + ch], &sc->last_hc_valid[gr * 2 + ch]);
                    sc->last[gr * 2 + ch] = *c;
                    sc->last_bits[gr * 2 + ch] = b_u;
                    sc->last_D[gr * 2 + ch] = d_u;
                    sc->last_l2[gr * 2 + ch] = bl2;
                    sc->last_rdoq[gr * 2 + ch] = 1;
                    sc->last_valid[gr * 2 + ch] = 1;
                    if (b_u > MAX_BITS_PER_CHANNEL)
                        ok = 0;
                    bits += b_u;
                    D += d_u;
                }
            shift_ = (f->mean_bits >= bits) ? (f->mean_bits - bits) / 8 : -((bits - f->mean_bits + 7) / 8);
            r_ = r0 + shift_;
            n++;
            J = FQ_BIG;
            if (ok && r_ >= 0) {
                J = D + Vfut[r_ > rcap ? rcap : r_];
                if (J < bJ) {
                    bJ = J;
                    cur_r2 = r_ > rcap ? rcap : r_;
                    FQ_KEEP(bits, D, bl2);
                }
            }
        }
        else {
            FQ_TRY_RDOQ(l2);
        }
        if (ok && bits > 0 && est_bits_bl2 > 0) {
            float const rb_cur = (float) bits / (float) est_bits_bl2;
            if (rb_cur > 0.80f && rb_cur < 1.20f)
                *est_b_ratio = 0.95f * (*est_b_ratio) + 0.05f * rb_cur;
        }
        if (ok && D > 0.0f && raw_D_bl2 > 0.0f) {
            float const rD_cur = D / raw_D_bl2;
            if (rD_cur > 0.75f && rD_cur < 1.15f)
                *rdoq_D_ratio = 0.95f * (*rdoq_D_ratio) + 0.05f * rD_cur;
        }
        if (J >= FQ_BIG) {
            double  up_step = FQ_CLIMB;
            for (; l2 < 40 && J >= FQ_BIG && n < 24; up_step *= 1.5) {
                l2 += up_step;
                FQ_TRY_RDOQ(l2);
            }
        }
        else {
            /* Smart Stage-2 KKT check: skip when already within 0.10 of exact Vfut slope,
               otherwise take a single direct damped jump toward l2_kkt! */
            double const c0 = bl2;
            int     use_kkt = 0, need_probe = 1;
            double  l2_target = c0 + ((bits > budget) ? step : -step);
            if (cur_r2 > 0 && cur_r2 < rcap) {
                float const dV = (cur_r2 >= 2 && cur_r2 + 2 <= rcap)
                    ? ((Vfut[cur_r2 - 2] - Vfut[cur_r2 + 2]) * (1.0f / 32.0f))
                    : ((Vfut[cur_r2 - 1] - Vfut[cur_r2 + 1]) * (1.0f / 16.0f));
                if (dV > 1e-20f) {
                    double const l2_kkt = log2((double) dV);
                    double const diff = l2_kkt - c0;
                    use_kkt = 1;
                    if (fabs(diff) < 0.10)
                        need_probe = 0;
                    else {
                        double  jump = 0.80 * diff;
                        if (jump > 0.30) jump = 0.30;
                        if (jump < -0.30) jump = -0.30;
                        l2_target = c0 + jump;
                    }
                }
            }
            if (need_probe) {
                if (l2_target >= f->pt_l2[0] - 4) {
                    if (l2_target < f->l2_floor && !fq_extend(gfc, fp, f, f->l2_floor - FQ_DEEPER))
                        f->l2_floor = -1e9;
                    FQ_TRY_RDOQ(l2_target);
                }
                if (!use_kkt && bl2 == c0) {
                    double const alt = c0 + ((bits > budget) ? -step : step);
                    if (alt >= f->pt_l2[0] - 4) {
                        if (alt < f->l2_floor && !fq_extend(gfc, fp, f, f->l2_floor - FQ_DEEPER))
                            f->l2_floor = -1e9;
                        FQ_TRY_RDOQ(alt);
                    }
                }
            }
        }
#undef FQ_TRY_RDOQ
        }
    }
    else if (!f->unsampled) {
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
            bits = fq_frame_eval(gfc, fp, sc, f, (l2_), 1.0f, &D, &ok, 0); \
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
            {
                int     ref;
                for (ref = 0; ref < 2; ref++) {
                    double const c = bl2;
                    step *= 0.5;
                    if (c - step >= f->pt_l2[0] - 4) {
                        if (c - step < f->l2_floor && !fq_extend(gfc, fp, f, f->l2_floor - FQ_DEEPER))
                            f->l2_floor = -1e9;
                        FQ_TRY(c - step);
                    }
                    FQ_TRY(c + step);
                }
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
                int const bits = fq_frame_eval(gfc, fp, sc, f, mid, ks, &D, &ok, fp->rdoq > 0);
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
        }
    /* Post-solve RDOQ Pass 4 (cliff clamping & big_values->count1 pull) + band scalefactor polish on the single winning frame */
    if ((fp->rdoq > 0 || fp->sf_polish > 0) && best_bits >= 0 && cfg->use_best_huffman == 1) {
        float const lam_use = (float) pow(2.0, best_l2);
        float const lam_pen = (fp->hole_lam_cap > 0.0f && lam_use > fp->hole_lam_cap) ? fp->hole_lam_cap : lam_use;
        int     cur_bits = best_bits;
        float   cur_D = best_D;
        int     cur_shift = (f->mean_bits >= cur_bits) ? (f->mean_bits - cur_bits) / 8 : -((cur_bits - f->mean_bits + 7) / 8);
        int     cur_r = r0 + cur_shift;
        if (cur_r >= 0) {
            float   cur_V = Vfut[cur_r > rcap ? rcap : cur_r];
            int     pass_p;
            fq_hcache hc_u[2][2];
            const int *const sfb_l = gfc->scalefac_band.l;
            for (gr = 0; gr < cfg->mode_gr; gr++)
                for (ch = 0; ch < cfg->channels_out; ch++) {
                    gr_info *const gi = &f->tt[gr][ch];
                    fq_unit const *const u = &f->units[gr * 2 + ch];
                    if (!u->active)
                        u_bits[gr][ch] = 0;
                    else if (gi->granule.block_type == NORM_TYPE) {
                        if (best_hc_ok[gr][ch]) {
                            hc_u[gr][ch] = best_hc[gr][ch];
                            lo_u[gr][ch] = best_lo[gr][ch];
                            u_bits[gr][ch] = best_ub[gr][ch];
                            have_lo_u[gr][ch] = 1;
                        }
                        else if (gi->granule.max_nonzero_coeff <= 0) {
                            memset(&lo_u[gr][ch], 0, sizeof(lo_u[gr][ch]));
                            memset(&hc_u[gr][ch], 0, sizeof(hc_u[gr][ch]));
                            u_bits[gr][ch] = gi->quant.part2_length;
                        }
                        else {
                            fq_hcache_init(&hc_u[gr][ch], gi->quant.l3_enc, sfb_l);
                            u_bits[gr][ch] = fq_huff_bits_cached(gfc, gi, &hc_u[gr][ch], &lo_u[gr][ch]) + gi->quant.part2_length;
                            have_lo_u[gr][ch] = 1;
                        }
                    }
                    else {
                        fq_huff_final(gfc, gi);
                        u_bits[gr][ch] = gi->huffman.part2_3_length + gi->quant.part2_length;
                    }
                }
            /* Run RDOQ Pass 4 (4a big_values->count1 pull + 4b table-class cliff clamping) */
            if (fp->rdoq > 0) {
                for (ch = 0; ch < cfg->channels_out; ch++) {
                    for (gr = 0; gr < cfg->mode_gr; gr++) {
                        gr_info *const gi = &f->tt[gr][ch];
                        fq_unit const *const u = &f->units[gr * 2 + ch];
                        int    *const ix = gi->quant.l3_enc;
                        const FLOAT *const xr = gi->granule.xr;
                        fq_hcache *const hc = &hc_u[gr][ch];
                        fq_hlayout *const lo = &lo_u[gr][ch];
                        int const mult = 2 << gi->quant.scalefac_scale;
                        int     b_of[SAMPLES_PER_GRANULE];
                        float   step_b[SFBMAX], noise_b[SFBMAX], eq_b[SFBMAX], dist_b[SFBMAX], pen_b[SFBMAX];
                        unsigned char has_pen[SFBMAX];
                        uint64_t band_ready = 0;
                        int     b, i, bigv_now = lo->bigv;
                        if (!u->active || gi->granule.block_type != NORM_TYPE || bigv_now <= 0)
                            continue;
                        for (i = 0; i < bigv_now; i++)
                            b_of[i] = -1;
                        for (b = 0; b < u->nb && u->start[b] < bigv_now; b++) {
                            int const ie = Min(u->start[b + 1], bigv_now);
                            for (i = u->start[b]; i < ie; i++)
                                b_of[i] = b;
                        }
#define FQ_ENSURE_P4_BAND(bb_) do { \
                            int const b__ = (bb_); \
                            if (!((band_ready >> b__) & 1ULL)) { \
                                int     s__ = gi->quant.global_gain, ii__; \
                                float   nb__ = 0.0f, eb__ = 0.0f; \
                                if (b__ < u->nsf) \
                                    s__ -= mult * (gi->quant.scalefac[b__] + (gi->quant.preflag ? pretab[b__] : 0)); \
                                if (s__ < -FQ_SOFF) s__ = -FQ_SOFF; \
                                if (s__ >= 300) s__ = 299; \
                                step_b[b__] = fq_step[s__ + FQ_SOFF]; \
                                has_pen[b__] = (u->kappa_u > 0.0f && u->n_eff[b__] > 0 && u->en[b__] > u->xmin[b__]) ? 1 : 0; \
                                for (ii__ = u->start[b__]; ii__ < u->start[b__ + 1]; ii__++) { \
                                    float const axi__ = fabsf(xr[ii__]); \
                                    float const q__ = pow43[ix[ii__]] * step_b[b__]; \
                                    float const t__ = axi__ - q__; \
                                    nb__ += t__ * t__; \
                                    eb__ += q__ * q__; \
                                } \
                                noise_b[b__] = nb__; \
                                eq_b[b__] = eb__; \
                                dist_b[b__] = fq_dist_fast(u->p_lo_u, u->p_hi_u, u->wxa[b__], nb__, u->inv_xmin[b__]); \
                                pen_b[b__] = has_pen[b__] ? fq_hole_pen_fast(u->kn[b__], fp->hole_p, u->hole_scale, u->hole_floor, eb__, u->en[b__], u->inv_en[b__]) : 0.0f; \
                                band_ready |= (1ULL << b__); \
                            } \
                        } while (0)
                        /* 4a: pull big_values down into count1 by clamping stray >1s in high bands */
                        if (bigv_now > 0 && b_of[bigv_now - 1] >= 0) {
                            int const b_last = b_of[bigv_now - 1];
                            int     b_try;
                            for (b_try = b_last; b_try >= Max(0, b_last - 5); b_try--) {
                                int const rs = u->start[b_try];
                                int     cnt = 0, mxv = 0;
                                int     saved_idx[12], saved_val[12];
                                for (i = rs; i < bigv_now; i++)
                                    if (ix[i] > 1) {
                                        if (ix[i] > mxv) mxv = ix[i];
                                        if (cnt < 12) {
                                            saved_idx[cnt] = i;
                                            saved_val[cnt] = ix[i];
                                        }
                                        cnt++;
                                    }
                                if (cnt == 0 || cnt > 10 || mxv > 3)
                                    break;
                                {
                                    float   dD = 0, dpen = 0;
                                    float   tnoise[SFBMAX], teq[SFBMAX], tdist[SFBMAX], tpen[SFBMAX];
                                    int     ci, thuff, new_ub, new_tot, new_sh, new_r, sb, cc;
                                    unsigned int dirty = 0, copied = 0;
                                    int     saved_bm[SBMAX_l], saved_have = hc->have_cls;
                                    uint64_t saved_bacc[7][SBMAX_l];
                                    for (ci = 0; ci < cnt; ci++) {
                                        int const idx = saved_idx[ci];
                                        int const bb = b_of[idx];
                                        float const ax = fabsf(xr[idx]);
                                        float   qold_v, qnew_v, nn, ne, nd, np;
                                        FQ_ENSURE_P4_BAND(bb);
                                        if (!((copied >> bb) & 1u)) {
                                            tnoise[bb] = noise_b[bb]; teq[bb] = eq_b[bb];
                                            tdist[bb] = dist_b[bb]; tpen[bb] = pen_b[bb];
                                            copied |= (1u << bb);
                                        }
                                        qold_v = pow43[ix[idx]] * step_b[bb];
                                        qnew_v = pow43[1] * step_b[bb];
                                        nn = Max(0.0f, tnoise[bb] + (ax - qnew_v) * (ax - qnew_v) - (ax - qold_v) * (ax - qold_v));
                                        ne = Max(0.0f, teq[bb] + qnew_v * qnew_v - qold_v * qold_v);
                                        nd = fq_dist_fast(u->p_lo_u, u->p_hi_u, u->wxa[bb], nn, u->inv_xmin[bb]);
                                        np = has_pen[bb] ? fq_hole_pen_fast(u->kn[bb], fp->hole_p, u->hole_scale, u->hole_floor, ne, u->en[bb], u->inv_en[bb]) : 0.0f;
                                        dD += nd - tdist[bb];
                                        dpen += np - tpen[bb];
                                        tnoise[bb] = nn; teq[bb] = ne; tdist[bb] = nd; tpen[bb] = np;
                                        ix[idx] = 1;
                                        if (bb < SBMAX_l) dirty |= (1u << bb);
                                    }
                                    {
                                        int const nh_lim = fq_max_win_huff_bits(Vfut, r0, rcap, f->mean_bits, cur_V,
                                                                                dD + lam_pen * dpen, cur_bits, u_bits[gr][ch], gi->quant.part2_length);
                                        if (nh_lim >= 0 && dD + lam_pen * dpen < lam_use * (float) (cnt * 12 + (bigv_now - rs) * 3)) {
                                            for (sb = 0; sb < SBMAX_l; sb++)
                                                if ((dirty >> sb) & 1) {
                                                    saved_bm[sb] = hc->bm[sb];
                                                    for (cc = 0; cc < 7; cc++)
                                                        saved_bacc[cc][sb] = hc->bacc[cc][sb];
                                                    fq_hcache_update_band(hc, ix, sfb_l, sb);
                                                }
                                            thuff = fq_huff_bits_cached_lim(gfc, gi, hc, NULL, nh_lim + 1);
                                            if (thuff <= nh_lim) {
                                                new_ub = thuff + gi->quant.part2_length;
                                                new_tot = cur_bits - u_bits[gr][ch] + new_ub;
                                                new_sh = (f->mean_bits >= new_tot) ? (f->mean_bits - new_tot) / 8 : -((new_tot - f->mean_bits + 7) / 8);
                                                new_r = r0 + new_sh;
                                                if (new_ub <= MAX_BITS_PER_CHANNEL && new_r >= 0) {
                                                    float const new_V = Vfut[new_r > rcap ? rcap : new_r];
                                                    if (dD + lam_pen * dpen + (new_V - cur_V) < -1e-6f) {
                                                        cur_D += dD;
                                                        cur_bits = new_tot;
                                                        cur_r = new_r;
                                                        cur_V = new_V;
                                                        u_bits[gr][ch] = new_ub;
                                                        for (sb = 0; sb < u->nb; sb++)
                                                            if ((copied >> sb) & 1u) {
                                                                noise_b[sb] = tnoise[sb]; eq_b[sb] = teq[sb];
                                                                dist_b[sb] = tdist[sb]; pen_b[sb] = tpen[sb];
                                                            }
                                                        (void) fq_huff_bits_cached(gfc, gi, hc, lo);
                                                        bigv_now = lo->bigv;
                                                        continue;
                                                    }
                                                }
                                            }
                                            for (ci = 0; ci < cnt; ci++)
                                                ix[saved_idx[ci]] = saved_val[ci];
                                            for (sb = 0; sb < SBMAX_l; sb++)
                                                if ((dirty >> sb) & 1) {
                                                    hc->bm[sb] = saved_bm[sb];
                                                    for (cc = 0; cc < 7; cc++) {
                                                        if ((saved_have >> cc) & 1)
                                                            hc->bacc[cc][sb] = saved_bacc[cc][sb];
                                                        else if ((hc->have_cls >> cc) & 1)
                                                            hc->bacc[cc][sb] = (cc == 6 || saved_bm[sb] <= fq_hcmax[cc])
                                                                ? fq_hpairs(ix, sfb_l[sb], sfb_l[sb + 1], cc) : 0;
                                                    }
                                                }
                                        }
                                        else {
                                            for (ci = 0; ci < cnt; ci++)
                                                ix[saved_idx[ci]] = saved_val[ci];
                                        }
                                    }
                                }
                            }
                        }
                        /* 4b: clamp region max-value outliers down to next Huffman table class */
                        {
                            static const int cliffs[6] = { 15, 7, 5, 3, 2, 1 };
                            int     bounds[4], reg;
                            bounds[0] = 0;
                            bounds[1] = Min(lo->r0_end, bigv_now);
                            bounds[2] = Min(lo->r1_end, bigv_now);
                            bounds[3] = bigv_now;
                            for (reg = 0; reg < 3; reg++) {
                                int const rs = bounds[reg], re = bounds[reg + 1];
                                int     mxr = 0, cap = 0, k;
                                if (re <= rs) continue;
                                for (i = rs; i < re; i++)
                                    if (ix[i] > mxr) mxr = ix[i];
                                for (k = 0; k < 6; k++)
                                    if (cliffs[k] < mxr) { cap = cliffs[k]; break; }
                                if (cap == 0 || mxr > cap + 3) continue;
                                {
                                    int     cnt = 0, saved_idx[8], saved_val[8];
                                    for (i = rs; i < re; i++)
                                        if (ix[i] > cap) {
                                            if (cnt < 8) { saved_idx[cnt] = i; saved_val[cnt] = ix[i]; }
                                            cnt++;
                                        }
                                    if (cnt >= 1 && cnt <= 6) {
                                        float   dD = 0, dpen = 0;
                                        float   tnoise[SFBMAX], teq[SFBMAX], tdist[SFBMAX], tpen[SFBMAX];
                                        int     ci, thuff, new_ub, new_tot, new_sh, new_r, sb, cc;
                                        unsigned int dirty = 0, copied = 0;
                                        int     saved_bm[SBMAX_l], saved_have = hc->have_cls;
                                        uint64_t saved_bacc[7][SBMAX_l];
                                        for (ci = 0; ci < cnt; ci++) {
                                            int const idx = saved_idx[ci];
                                            int const bb = b_of[idx];
                                            float const ax = fabsf(xr[idx]);
                                            float   qold_v, qnew_v, nn, ne, nd, np;
                                            FQ_ENSURE_P4_BAND(bb);
                                            if (!((copied >> bb) & 1u)) {
                                                tnoise[bb] = noise_b[bb]; teq[bb] = eq_b[bb];
                                                tdist[bb] = dist_b[bb]; tpen[bb] = pen_b[bb];
                                                copied |= (1u << bb);
                                            }
                                            qold_v = pow43[ix[idx]] * step_b[bb];
                                            qnew_v = pow43[cap] * step_b[bb];
                                            nn = Max(0.0f, tnoise[bb] + (ax - qnew_v) * (ax - qnew_v) - (ax - qold_v) * (ax - qold_v));
                                            ne = Max(0.0f, teq[bb] + qnew_v * qnew_v - qold_v * qold_v);
                                            nd = fq_dist_fast(u->p_lo_u, u->p_hi_u, u->wxa[bb], nn, u->inv_xmin[bb]);
                                            np = has_pen[bb] ? fq_hole_pen_fast(u->kn[bb], fp->hole_p, u->hole_scale, u->hole_floor, ne, u->en[bb], u->inv_en[bb]) : 0.0f;
                                            dD += nd - tdist[bb];
                                            dpen += np - tpen[bb];
                                            tnoise[bb] = nn; teq[bb] = ne; tdist[bb] = nd; tpen[bb] = np;
                                            ix[idx] = cap;
                                            if (bb < SBMAX_l) dirty |= (1u << bb);
                                        }
                                        {
                                            int const nh_lim = fq_max_win_huff_bits(Vfut, r0, rcap, f->mean_bits, cur_V,
                                                                                    dD + lam_pen * dpen, cur_bits, u_bits[gr][ch], gi->quant.part2_length);
                                            if (nh_lim >= 0 && dD + lam_pen * dpen < lam_use * (float) (cnt * 12 + (re - rs) * 3)) {
                                                for (sb = 0; sb < SBMAX_l; sb++)
                                                    if ((dirty >> sb) & 1) {
                                                        saved_bm[sb] = hc->bm[sb];
                                                        for (cc = 0; cc < 7; cc++)
                                                            saved_bacc[cc][sb] = hc->bacc[cc][sb];
                                                        fq_hcache_update_band(hc, ix, sfb_l, sb);
                                                    }
                                                thuff = fq_huff_bits_cached_lim(gfc, gi, hc, NULL, nh_lim + 1);
                                                if (thuff <= nh_lim) {
                                                    new_ub = thuff + gi->quant.part2_length;
                                                    new_tot = cur_bits - u_bits[gr][ch] + new_ub;
                                                    new_sh = (f->mean_bits >= new_tot) ? (f->mean_bits - new_tot) / 8 : -((new_tot - f->mean_bits + 7) / 8);
                                                    new_r = r0 + new_sh;
                                                    if (new_ub <= MAX_BITS_PER_CHANNEL && new_r >= 0) {
                                                        float const new_V = Vfut[new_r > rcap ? rcap : new_r];
                                                        if (dD + lam_pen * dpen + (new_V - cur_V) < -1e-6f) {
                                                            cur_D += dD;
                                                            cur_bits = new_tot;
                                                            cur_r = new_r;
                                                            cur_V = new_V;
                                                            u_bits[gr][ch] = new_ub;
                                                            for (sb = 0; sb < u->nb; sb++)
                                                                if ((copied >> sb) & 1u) {
                                                                    noise_b[sb] = tnoise[sb]; eq_b[sb] = teq[sb];
                                                                    dist_b[sb] = tdist[sb]; pen_b[sb] = tpen[sb];
                                                                }
                                                            (void) fq_huff_bits_cached(gfc, gi, hc, lo);
                                                            continue;
                                                        }
                                                    }
                                                }
                                                for (ci = 0; ci < cnt; ci++)
                                                    ix[saved_idx[ci]] = saved_val[ci];
                                                for (sb = 0; sb < SBMAX_l; sb++)
                                                    if ((dirty >> sb) & 1) {
                                                        hc->bm[sb] = saved_bm[sb];
                                                        for (cc = 0; cc < 7; cc++) {
                                                            if ((saved_have >> cc) & 1)
                                                                hc->bacc[cc][sb] = saved_bacc[cc][sb];
                                                            else if ((hc->have_cls >> cc) & 1)
                                                                hc->bacc[cc][sb] = (cc == 6 || saved_bm[sb] <= fq_hcmax[cc])
                                                                    ? fq_hpairs(ix, sfb_l[sb], sfb_l[sb + 1], cc) : 0;
                                                        }
                                                    }
                                            }
                                            else {
                                                for (ci = 0; ci < cnt; ci++)
                                                    ix[saved_idx[ci]] = saved_val[ci];
                                            }
                                        }
                                    }
                                }
                            }
                        }
#undef FQ_ENSURE_P4_BAND
                    }
                }
            }
            for (pass_p = 0; pass_p < fp->sf_polish; pass_p++) {
                int     any_imp = 0;
                for (ch = 0; ch < cfg->channels_out; ch++) {
                    for (gr = 0; gr < cfg->mode_gr; gr++) {
                        gr_info *const gi = &f->tt[gr][ch];
                        fq_unit const *const u = &f->units[gr * 2 + ch];
                        int const mult = 2 << gi->quant.scalefac_scale;
                        int const cap1 = fq_cap1[fq_slen1[gi->quant.scalefac_compress]];
                        int const cap2 = fq_cap2[fq_slen2[gi->quant.scalefac_compress]];
                        fq_hcache *const hc = &hc_u[gr][ch];
                        fq_hlayout *const lo_cur = &lo_u[gr][ch];
                        int     b;
                        if (!u->active || gi->granule.block_type != NORM_TYPE
                            || (ch == 1 && f->mode_ext == MPG_MD_MS_LR && lo_cur->bigv < 32))
                            continue;
                        for (b = 0; b < u->nsf; b++) {
                            int const cl = b < 6 ? 0 : b < 11 ? 1 : b < 16 ? 2 : 3;
                            int const cap = b < 11 ? cap1 : cap2;
                            int const sf_old = gi->quant.scalefac[b];
                            int const n = gi->granule.width[b];
                            int const st_b = u->start[b];
                            int    *const ix_b = gi->quant.l3_enc + st_b;
                            const FLOAT *const xr_b = gi->granule.xr + st_b;
                            const FLOAT *const xp_b = f->xrpow[gr][ch] + st_b;
                            float   ax_b[SAMPLES_PER_GRANULE];
                            int     saved_ix[SAMPLES_PER_GRANULE];
                            int     s_old = gi->quant.global_gain - mult * (sf_old + (gi->quant.preflag ? pretab[b] : 0));
                            float   eq_old, n_old, d_old, p_old;
                            int const has_pen_b = (u->kappa_u > 0.0f && u->n_eff[b] > 0 && u->en[b] > u->xmin[b]);
                            int     dsf, ii_b;
                            if (((f->share[ch] >> cl) & 1) || cap == 0 || u->mxp[b] == 0.0f)
                                continue;
                            if (s_old < -FQ_SOFF) s_old = -FQ_SOFF;
                            if (s_old >= 300) s_old = 299;
#ifdef FQ_NEON
                            for (ii_b = 0; ii_b + 4 <= n; ii_b += 4)
                                vst1q_f32(ax_b + ii_b, vabsq_f32(vld1q_f32(xr_b + ii_b)));
                            for (; ii_b < n; ii_b++)
                                ax_b[ii_b] = fabsf(xr_b[ii_b]);
#else
                            for (ii_b = 0; ii_b < n; ii_b++)
                                ax_b[ii_b] = fabsf(xr_b[ii_b]);
#endif
                            n_old = fq_noise_band_ax_mx(ax_b, ix_b, n, s_old, hc->bm[b], &eq_old);
                            d_old = fq_dist_fast(u->p_lo_u, u->p_hi_u, u->wxa[b], n_old, u->inv_xmin[b]);
                            p_old = has_pen_b ? fq_hole_pen_fast(u->kn[b], fp->hole_p, u->hole_scale, u->hole_floor, eq_old, u->en[b], u->inv_en[b]) : 0.0f;
                            memcpy(saved_ix, ix_b, n * sizeof(int));
                            for (dsf = -1; dsf <= 1; dsf += 2) {
                                int const sf_new = sf_old + dsf;
                                int     s_new, mx, nh, new_ub, new_tot, new_sh, new_r, cc;
                                int     saved_bm_b, saved_have;
                                uint64_t saved_bacc_b[7];
                                float   eq_new, n_new, d_new, p_new, new_V, delta, d_dp;
                                if (sf_new < 0 || sf_new > cap)
                                    continue;
                                s_new = gi->quant.global_gain - mult * (sf_new + (gi->quant.preflag ? pretab[b] : 0));
                                if (s_new < -FQ_SOFF || s_new >= 300)
                                    continue;
                                if (u->mxp[b] * fq_istep[s_new + FQ_SOFF] > 8190.0f)
                                    continue;
                                mx = fq_quant_noise_fits(xp_b, ax_b, n, s_new, u->mxp[b], ix_b, &n_new, &eq_new);
                                if (!memcmp(ix_b, saved_ix, n * sizeof(int)))
                                    continue;
                                d_new = fq_dist_fast(u->p_lo_u, u->p_hi_u, u->wxa[b], n_new, u->inv_xmin[b]);
                                p_new = has_pen_b ? fq_hole_pen_fast(u->kn[b], fp->hole_p, u->hole_scale, u->hole_floor, eq_new, u->en[b], u->inv_en[b]) : 0.0f;
                                d_dp = (d_new - d_old) + lam_pen * (p_new - p_old);
                                /* Conservative lower-bound prune before updating Huffman cache:
                                   for coarser step (dsf<0), max bits saved <= n*3+24; skip if even best Vfut cannot win */
                                if (dsf < 0 && d_dp > 0.0f) {
                                    int const max_save_b = (n * 3 + 32) / 8;
                                    int const best_r = cur_r + max_save_b;
                                    float const min_V = Vfut[best_r > rcap ? rcap : best_r];
                                    if (d_dp + (min_V - cur_V) >= 0.0f) {
                                        memcpy(ix_b, saved_ix, n * sizeof(int));
                                        continue;
                                    }
                                }
                                /* Exact count1/rzero fast path: when modifying a band at/beyond bigv with new max <= 1,
                                   bigv and all three big-value regions are 100% unchanged; only count1 bits change! */
                                {
                                    int const mx_now = mx;
                                    if (st_b >= lo_cur->bigv && mx_now <= 1
                                        && (lo_cur->bigv == 0 || (unsigned int) (gi->quant.l3_enc[lo_cur->bigv - 2] | gi->quant.l3_enc[lo_cur->bigv - 1]) > 1)) {
                                        const int *const ix_u = gi->quant.l3_enc;
                                        int     ii_c = Min(SAMPLES_PER_GRANULE, Max(lo_cur->c1_end, st_b + n));
                                        int     a1_c = 0, a2_c = 0, c1_new;
                                        ii_c = ((ii_c + 1) >> 1) << 1;
                                        for (; ii_c > lo_cur->bigv; ii_c -= 2)
                                            if (ix_u[ii_c - 1] | ix_u[ii_c - 2])
                                                break;
                                        for (; ii_c - 3 >= lo_cur->bigv; ii_c -= 4) {
                                            int const p = ((ix_u[ii_c - 4] * 2 + ix_u[ii_c - 3]) * 2 + ix_u[ii_c - 2]) * 2 + ix_u[ii_c - 1];
                                            a1_c += t32l[p];
                                            a2_c += t33l[p];
                                        }
                                        if (ii_c == lo_cur->bigv) {
                                            c1_new = a1_c > a2_c ? a2_c : a1_c;
                                            nh = (u_bits[gr][ch] - gi->quant.part2_length - lo_cur->c1bits) + c1_new;
                                            new_ub = nh + gi->quant.part2_length;
                                            new_tot = cur_bits - u_bits[gr][ch] + new_ub;
                                            new_sh = (f->mean_bits >= new_tot) ? (f->mean_bits - new_tot) / 8 : -((new_tot - f->mean_bits + 7) / 8);
                                            new_r = r0 + new_sh;
                                            if (new_ub <= MAX_BITS_PER_CHANNEL && new_r >= 0) {
                                                new_V = Vfut[new_r > rcap ? rcap : new_r];
                                                delta = d_dp + (new_V - cur_V);
                                                if (delta < -1e-6f) {
                                                    gi->quant.scalefac[b] = sf_new;
                                                    cur_D += (d_new - d_old);
                                                    cur_bits = new_tot;
                                                    cur_r = new_r;
                                                    cur_V = new_V;
                                                    u_bits[gr][ch] = new_ub;
                                                    d_old = d_new;
                                                    p_old = p_new;
                                                    memcpy(saved_ix, ix_b, n * sizeof(int));
                                                    fq_hcache_update_band(hc, gi->quant.l3_enc, sfb_l, b);
                                                    {
                                                        int const nh_ex = fq_huff_bits_cached(gfc, gi, hc, lo_cur);
                                                        if (nh_ex != nh) {
                                                            int const ub_ex = nh_ex + gi->quant.part2_length;
                                                            int const tot_ex = cur_bits - u_bits[gr][ch] + ub_ex;
                                                            int const sh_ex = (f->mean_bits >= tot_ex) ? (f->mean_bits - tot_ex) / 8 : -((tot_ex - f->mean_bits + 7) / 8);
                                                            cur_bits = tot_ex;
                                                            u_bits[gr][ch] = ub_ex;
                                                            cur_r = r0 + sh_ex;
                                                            cur_V = Vfut[cur_r > rcap ? rcap : cur_r];
                                                        }
                                                    }
                                                    any_imp = 1;
                                                    continue;
                                                }
                                            }
                                            memcpy(ix_b, saved_ix, n * sizeof(int));
                                            continue;
                                        }
                                    }
                                    /* Zero-cache-mutation fixed-layout screen for bands inside bigv */
                                    if (sfb_l[b + 1] < lo_cur->bigv || (sfb_l[b + 1] == lo_cur->bigv && mx_now > 1)) {
                                        int const old_bm = hc->bm[b];
                                        int const old_cls = old_bm == 0 ? -1 : (old_bm > 15 ? 6 : (int) fq_hclass[old_bm]);
                                        int const new_cls = mx_now == 0 ? -1 : (mx_now > 15 ? 6 : (int) fq_hclass[mx_now]);
                                        int const margin = (old_cls == new_cls) ? 2 : 8;
                                        int const nh_fix = fq_huff_fixed_bits_b(hc, gi->quant.l3_enc, sfb_l, lo_cur, b, mx_now, saved_ix);
                                        int const est_ub = Max(0, nh_fix - margin) + gi->quant.part2_length;
                                        int const est_tot = cur_bits - u_bits[gr][ch] + est_ub;
                                        int const est_sh = (f->mean_bits >= est_tot) ? (f->mean_bits - est_tot) / 8 : -((est_tot - f->mean_bits + 7) / 8);
                                        int const est_r = r0 + est_sh;
                                        if (est_ub > MAX_BITS_PER_CHANNEL || est_r < 0
                                            || d_dp + (Vfut[est_r > rcap ? rcap : est_r] - cur_V) >= 0.0f) {
                                            memcpy(ix_b, saved_ix, n * sizeof(int));
                                            continue;
                                        }
                                    }
                                }
                                {
                                    int const nh_lim = fq_max_win_huff_bits(Vfut, r0, rcap, f->mean_bits, cur_V, d_dp,
                                                                            cur_bits, u_bits[gr][ch], gi->quant.part2_length);
                                    if (nh_lim < 0) {
                                        memcpy(ix_b, saved_ix, n * sizeof(int));
                                        continue;
                                    }
                                    saved_bm_b = hc->bm[b];
                                    saved_have = hc->have_cls;
                                    for (cc = 0; cc < 7; cc++)
                                        saved_bacc_b[cc] = hc->bacc[cc][b];
                                    fq_hcache_update_band(hc, gi->quant.l3_enc, sfb_l, b);
                                    nh = fq_huff_bits_cached_lim(gfc, gi, hc, NULL, nh_lim + 1);
                                    if (nh <= nh_lim) {
                                        new_ub = nh + gi->quant.part2_length;
                                        new_tot = cur_bits - u_bits[gr][ch] + new_ub;
                                        new_sh = (f->mean_bits >= new_tot) ? (f->mean_bits - new_tot) / 8 : -((new_tot - f->mean_bits + 7) / 8);
                                        new_r = r0 + new_sh;
                                        if (new_ub <= MAX_BITS_PER_CHANNEL && new_r >= 0) {
                                            new_V = Vfut[new_r > rcap ? rcap : new_r];
                                            delta = d_dp + (new_V - cur_V);
                                            if (delta < -1e-6f) {
                                                gi->quant.scalefac[b] = sf_new;
                                                cur_D += (d_new - d_old);
                                                cur_bits = new_tot;
                                                cur_r = new_r;
                                                cur_V = new_V;
                                                u_bits[gr][ch] = new_ub;
                                                d_old = d_new;
                                                p_old = p_new;
                                                memcpy(saved_ix, ix_b, n * sizeof(int));
                                                (void) fq_huff_bits_cached(gfc, gi, hc, lo_cur);
                                                any_imp = 1;
                                                continue;
                                            }
                                        }
                                    }
                                }
                                memcpy(ix_b, saved_ix, n * sizeof(int));
                                hc->bm[b] = saved_bm_b;
                                for (cc = 0; cc < 7; cc++) {
                                    if ((saved_have >> cc) & 1)
                                        hc->bacc[cc][b] = saved_bacc_b[cc];
                                    else if ((hc->have_cls >> cc) & 1)
                                        hc->bacc[cc][b] = (cc == 6 || saved_bm_b <= fq_hcmax[cc])
                                            ? fq_hpairs(gi->quant.l3_enc, sfb_l[b], sfb_l[b + 1], cc) : 0;
                                }
                            }
                        }
                    }
                }
                if (!any_imp)
                    break;
            }
            /* Scalefac_compress (slen1/slen2) drop search: save 5-11 bits/granule by clamping 1-3 outlier scalefactors */
            {
                for (ch = 0; ch < cfg->channels_out; ch++) {
                    for (gr = 0; gr < cfg->mode_gr; gr++) {
                        gr_info *const gi = &f->tt[gr][ch];
                        fq_unit const *const u = &f->units[gr * 2 + ch];
                        int const mult = 2 << gi->quant.scalefac_scale;
                        int     comp_cur = gi->quant.scalefac_compress;
                        int     n1_u = 11, n2_u = 10, grp;
                        if (!u->active || gi->granule.block_type != NORM_TYPE || gi->granule.max_nonzero_coeff <= 0)
                            continue;
                        if (gr == 1 && f->share[ch]) {
                            n1_u = ((f->share[ch] & 1) ? 0 : 6) + ((f->share[ch] & 2) ? 0 : 5);
                            n2_u = ((f->share[ch] & 4) ? 0 : 5) + ((f->share[ch] & 8) ? 0 : 5);
                        }
                        for (grp = 0; grp < 2; grp++) {
                            int const b_lo = grp == 0 ? 0 : 11;
                            int const b_hi = grp == 0 ? Min(11, u->nsf) : u->nsf;
                            int const sl_cur = grp == 0 ? fq_slen1[comp_cur] : fq_slen2[comp_cur];
                            int const n_u = grp == 0 ? n1_u : n2_u;
                            int     sl_try, cap_try, b, cnt_over = 0, over_b[4], new_comp = -1, new_p2 = 999, ii;
                            int     other_max = 0;
                            if (sl_cur <= 0 || n_u == 0)
                                continue;
                            sl_try = sl_cur - 1;
                            cap_try = grp == 0 ? fq_cap1[sl_try] : fq_cap2[sl_try];
                            for (b = 0; b < u->nsf; b++) {
                                int const cl = b < 6 ? 0 : b < 11 ? 1 : b < 16 ? 2 : 3;
                                if (gr == 1 && ((f->share[ch] >> cl) & 1))
                                    continue;
                                if (b < b_lo || b >= b_hi) {
                                    if (gi->quant.scalefac[b] > other_max)
                                        other_max = gi->quant.scalefac[b];
                                }
                            }
                            for (ii = 0; ii < 16; ii++) {
                                int const c1 = fq_cap1[fq_slen1[ii]], c2 = fq_cap2[fq_slen2[ii]];
                                int const ok_g = (grp == 0) ? (c1 >= cap_try && fq_slen1[ii] <= sl_try && c2 >= other_max)
                                                            : (c2 >= cap_try && fq_slen2[ii] <= sl_try && c1 >= other_max);
                                int const p2 = fq_slen1[ii] * n1_u + fq_slen2[ii] * n2_u;
                                if (ok_g && p2 < new_p2) { new_p2 = p2; new_comp = ii; }
                            }
                            if (new_comp < 0 || new_p2 >= gi->quant.part2_length)
                                continue;
                            for (b = b_lo; b < b_hi; b++) {
                                int const cl = b < 6 ? 0 : b < 11 ? 1 : b < 16 ? 2 : 3;
                                if (gi->quant.scalefac[b] > cap_try) {
                                    if ((f->share[ch] >> cl) & 1) { cnt_over = 99; break; }
                                    if (cnt_over < 4) over_b[cnt_over] = b;
                                    cnt_over++;
                                }
                            }
                            if (cnt_over == 0 || cnt_over > 3)
                                continue;
                            {
                                int     saved_ix_all[SAMPLES_PER_GRANULE], k_o;
                                fq_hcache saved_hc = hc_u[gr][ch];
                                float   dD_tot = 0.0f, dP_tot = 0.0f;
                                int     ok_q = 1;
                                memcpy(saved_ix_all, gi->quant.l3_enc, SAMPLES_PER_GRANULE * sizeof(int));
                                for (k_o = 0; k_o < cnt_over; k_o++) {
                                    int const bb = over_b[k_o];
                                    int const n = gi->granule.width[bb], st_b = u->start[bb];
                                    int    *const ix_b = gi->quant.l3_enc + st_b;
                                    const FLOAT *const xr_b = gi->granule.xr + st_b;
                                    const FLOAT *const xp_b = f->xrpow[gr][ch] + st_b;
                                    float   ax_b[SAMPLES_PER_GRANULE], eq_o, n_o, eq_n, n_n, d_o, d_n, p_o, p_n;
                                    int     s_o = gi->quant.global_gain - mult * (gi->quant.scalefac[bb] + (gi->quant.preflag ? pretab[bb] : 0));
                                    int     s_n = gi->quant.global_gain - mult * (cap_try + (gi->quant.preflag ? pretab[bb] : 0));
                                    int const hp = (u->kappa_u > 0.0f && u->n_eff[bb] > 0 && u->en[bb] > u->xmin[bb]);
                                    int     ii_b;
                                    if (s_o < -FQ_SOFF) s_o = -FQ_SOFF;
                                    if (s_o >= 300) s_o = 299;
                                    if (s_n < -FQ_SOFF || s_n >= 300 || u->mxp[bb] * fq_istep[s_n + FQ_SOFF] > 8190.0f) { ok_q = 0; break; }
                                    for (ii_b = 0; ii_b < n; ii_b++) ax_b[ii_b] = fabsf(xr_b[ii_b]);
                                    n_o = fq_noise_band_ax_mx(ax_b, ix_b, n, s_o, hc_u[gr][ch].bm[bb], &eq_o);
                                    d_o = fq_dist_fast(u->p_lo_u, u->p_hi_u, u->wxa[bb], n_o, u->inv_xmin[bb]);
                                    p_o = hp ? fq_hole_pen_fast(u->kn[bb], fp->hole_p, u->hole_scale, u->hole_floor, eq_o, u->en[bb], u->inv_en[bb]) : 0.0f;
                                    (void) fq_quant_noise_fits(xp_b, ax_b, n, s_n, u->mxp[bb], ix_b, &n_n, &eq_n);
                                    d_n = fq_dist_fast(u->p_lo_u, u->p_hi_u, u->wxa[bb], n_n, u->inv_xmin[bb]);
                                    p_n = hp ? fq_hole_pen_fast(u->kn[bb], fp->hole_p, u->hole_scale, u->hole_floor, eq_n, u->en[bb], u->inv_en[bb]) : 0.0f;
                                    dD_tot += (d_n - d_o);
                                    dP_tot += (p_n - p_o);
                                    fq_hcache_update_band(&hc_u[gr][ch], gi->quant.l3_enc, sfb_l, bb);
                                }
                                if (ok_q) {
                                    fq_hlayout lo_try;
                                    int const nh = fq_huff_bits_cached(gfc, gi, &hc_u[gr][ch], &lo_try);
                                    int const new_ub = nh + new_p2;
                                    int const new_tot = cur_bits - u_bits[gr][ch] + new_ub;
                                    int const new_sh = (f->mean_bits >= new_tot) ? (f->mean_bits - new_tot) / 8 : -((new_tot - f->mean_bits + 7) / 8);
                                    int const new_r = r0 + new_sh;
                                    if (new_ub <= MAX_BITS_PER_CHANNEL && new_r >= 0) {
                                        float const new_V = Vfut[new_r > rcap ? rcap : new_r];
                                        if (dD_tot + lam_pen * dP_tot + (new_V - cur_V) < -1e-6f) {
                                            for (k_o = 0; k_o < cnt_over; k_o++)
                                                gi->quant.scalefac[over_b[k_o]] = cap_try;
                                            gi->quant.scalefac_compress = new_comp;
                                            gi->quant.part2_length = new_p2;
                                            comp_cur = new_comp;
                                            cur_D += dD_tot;
                                            cur_bits = new_tot;
                                            cur_r = new_r;
                                            cur_V = new_V;
                                            u_bits[gr][ch] = new_ub;
                                            lo_u[gr][ch] = lo_try;
                                            continue;
                                        }
                                    }
                                }
                                memcpy(gi->quant.l3_enc, saved_ix_all, SAMPLES_PER_GRANULE * sizeof(int));
                                hc_u[gr][ch] = saved_hc;
                            }
                        }
                    }
                }
            }
            /* Post-sf_polish RDOQ pass: re-runs line-level RDOQ under updated scalefactors & Huffman tables */
            if (fp->rdoq > 0) {
                for (ch = 0; ch < cfg->channels_out; ch++) {
                    for (gr = 0; gr < cfg->mode_gr; gr++) {
                        gr_info *const gi = &f->tt[gr][ch];
                        fq_unit const *const u = &f->units[gr * 2 + ch];
                        int     saved_ix[SAMPLES_PER_GRANULE], b, new_ub, new_tot, new_sh, new_r, hc_ok_try = 0;
                        fq_choice c_cur;
                        fq_hcache hc_try;
                        fq_hlayout lo_try;
                        float   d_old_u = 0.0f, p_old_u = 0.0f, d_new_u = 0.0f, p_new_u = 0.0f;
                        int const mult = 2 << gi->quant.scalefac_scale;
                        if (!u->active || gi->granule.block_type != NORM_TYPE || gi->granule.max_nonzero_coeff <= 0)
                            continue;
                        memset(&c_cur, 0, sizeof(c_cur));
                        c_cur.g = gi->quant.global_gain;
                        c_cur.scale = gi->quant.scalefac_scale;
                        c_cur.pre = gi->quant.preflag;
                        c_cur.comp = gi->quant.scalefac_compress;
                        c_cur.estbits = u_bits[gr][ch] + 16;
                        for (b = 0; b < u->nb; b++) {
                            int     s = c_cur.g, ii_b;
                            float   ax_b[SAMPLES_PER_GRANULE], eq_b, n_b;
                            int const n = gi->granule.width[b], st_b = u->start[b];
                            int const hp = (u->kappa_u > 0.0f && u->n_eff[b] > 0 && u->en[b] > u->xmin[b]);
                            if (b < u->nsf) {
                                c_cur.sf[b] = gi->quant.scalefac[b];
                                s -= mult * (c_cur.sf[b] + (c_cur.pre ? pretab[b] : 0));
                            }
                            if (s < -FQ_SOFF) s = -FQ_SOFF;
                            if (s >= 300) s = 299;
                            c_cur.k[b] = (b < SBMAX_l && hc_u[gr][ch].bm[b] == 0) ? 0 : 1;
                            if (c_cur.k[b] == 0) {
                                d_old_u += u->dz[b];
                                if (hp) p_old_u += u->pz[b];
                            }
                            else {
                                for (ii_b = 0; ii_b < n; ii_b++) ax_b[ii_b] = fabsf(gi->granule.xr[st_b + ii_b]);
                                n_b = fq_noise_band_ax_mx(ax_b, gi->quant.l3_enc + st_b, n, s, b < SBMAX_l ? hc_u[gr][ch].bm[b] : 99, &eq_b);
                                d_old_u += fq_dist_fast(u->p_lo_u, u->p_hi_u, u->wxa[b], n_b, u->inv_xmin[b]);
                                if (hp) p_old_u += fq_hole_pen_fast(u->kn[b], fp->hole_p, u->hole_scale, u->hole_floor, eq_b, u->en[b], u->inv_en[b]);
                            }
                        }
                        c_cur.D = d_old_u;
                        memcpy(saved_ix, gi->quant.l3_enc, SAMPLES_PER_GRANULE * sizeof(int));
                        new_ub = fq_rdoq(gfc, fp, gi, u, &c_cur, f->xrpow[gr][ch], lam_use, 1.0f, &d_new_u, 0, &hc_try, &lo_try, &hc_ok_try);
                        if (!memcmp(saved_ix, gi->quant.l3_enc, SAMPLES_PER_GRANULE * sizeof(int)))
                            continue;
                        for (b = 0; b < u->nb; b++) {
                            int const hp = (u->kappa_u > 0.0f && u->n_eff[b] > 0 && u->en[b] > u->xmin[b]);
                            if (!hp)
                                continue;
                            {
                                int     s = c_cur.g, ii_b;
                                int const n = gi->granule.width[b], st_b = u->start[b];
                                float   eq_b = 0.0f, stp;
                                if (b < u->nsf) s -= mult * (c_cur.sf[b] + (c_cur.pre ? pretab[b] : 0));
                                if (s < -FQ_SOFF) s = -FQ_SOFF;
                                if (s >= 300) s = 299;
                                stp = fq_step[s + FQ_SOFF];
                                for (ii_b = 0; ii_b < n; ii_b++) {
                                    float const q = pow43[gi->quant.l3_enc[st_b + ii_b]] * stp;
                                    eq_b += q * q;
                                }
                                p_new_u += fq_hole_pen_fast(u->kn[b], fp->hole_p, u->hole_scale, u->hole_floor, eq_b, u->en[b], u->inv_en[b]);
                            }
                        }
                        new_tot = cur_bits - u_bits[gr][ch] + new_ub;
                        new_sh = (f->mean_bits >= new_tot) ? (f->mean_bits - new_tot) / 8 : -((new_tot - f->mean_bits + 7) / 8);
                        new_r = r0 + new_sh;
                        if (new_ub <= MAX_BITS_PER_CHANNEL && new_r >= 0) {
                            float const new_V = Vfut[new_r > rcap ? rcap : new_r];
                            if ((d_new_u - d_old_u) + lam_pen * (p_new_u - p_old_u) + (new_V - cur_V) < -1e-6f) {
                                cur_D += (d_new_u - d_old_u);
                                cur_bits = new_tot;
                                cur_r = new_r;
                                cur_V = new_V;
                                u_bits[gr][ch] = new_ub;
                                if (hc_ok_try) {
                                    hc_u[gr][ch] = hc_try;
                                    lo_u[gr][ch] = lo_try;
                                }
                                else {
                                    fq_hcache_init(&hc_u[gr][ch], gi->quant.l3_enc, sfb_l);
                                    (void) fq_huff_bits_cached(gfc, gi, &hc_u[gr][ch], &lo_u[gr][ch]);
                                }
                                continue;
                            }
                        }
                        memcpy(gi->quant.l3_enc, saved_ix, SAMPLES_PER_GRANULE * sizeof(int));
                    }
                }
            }
            best_bits = cur_bits;
            best_D = cur_D;
        }
    }
    for (gr = 0; gr < cfg->mode_gr; gr++)
        for (ch = 0; ch < cfg->channels_out; ch++) {
            if (f->units[gr * 2 + ch].active) {
                gr_info *const gi = &f->tt[gr][ch];
                if (have_lo_u[gr][ch]) {
                    fq_hlayout const *const lo = &lo_u[gr][ch];
                    gi->huffman.big_values = lo->bigv;
                    gi->huffman.count1 = lo->c1_end;
                    gi->huffman.count1table_select = lo->c1tbl;
                    gi->huffman.count1bits = lo->c1bits;
                    gi->huffman.region0_count = lo->r0c;
                    gi->huffman.region1_count = lo->r1c;
                    gi->huffman.table_select[0] = lo->tbl[0];
                    gi->huffman.table_select[1] = lo->tbl[1];
                    gi->huffman.table_select[2] = lo->tbl[2];
                    gi->huffman.part2_3_length = u_bits[gr][ch] - gi->quant.part2_length;
#ifdef FQ_CHECK
                    {
                        fq_hlayout lo_ref;
                        int const b_ref = fq_huff_bits_ex(gfc, gi, &lo_ref);
                        if (b_ref != gi->huffman.part2_3_length || lo_ref.bigv != lo->bigv || lo_ref.c1_end != lo->c1_end
                            || lo_ref.r0c != lo->r0c || lo_ref.r1c != lo->r1c || lo_ref.c1tbl != lo->c1tbl
                            || lo_ref.tbl[0] != lo->tbl[0] || lo_ref.tbl[1] != lo->tbl[1] || lo_ref.tbl[2] != lo->tbl[2]) {
                            fprintf(stderr, "flame: cached lo_u mismatch bits %d vs %d\n", gi->huffman.part2_3_length, b_ref);
                            abort();
                        }
                    }
#endif
                }
                else
                    fq_huff_final(gfc, gi);
            }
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
    int const nb = gi->granule.psymax, nl = gi->granule.psy_lmax, nsf = gi->granule.sfbmax;
    int const is_short = (gi->granule.block_type == SHORT_TYPE);
    float const hz_l = cfg->samplerate_out / 1152.0f, hz_s = cfg->samplerate_out / 384.0f;
    float const lp_hz = (cfg->lowpass2 > 0) ? (0.5f * cfg->lowpass2 * cfg->samplerate_out) : 0.0f;
    float   z[SFBMAX];
    int     win[SFBMAX], b, k, j = 0;
    for (b = 0; b < nb; b++) {
        int const n = gi->granule.width[b];
        float   lo, hi, hi_clip, fc, r;
        int     ne;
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
        g->zb[b] = z[b];
        g->wz[b] = fq_bark(hi) - fq_bark(lo);
        g->kap_mul[b] = 1.0f;
        hi_clip = (lp_hz > 0.0f && hi > lp_hz) ? Max(lo, lp_hz) : hi;
        g->w_band[b] = (fq_bark(hi_clip) - fq_bark(lo)) * (is_short ? (1.0f / 3.0f) : 1.0f);
        fc = 0.5f * (lo + hi_clip);
        if (fp->tilt != 0.0f)
            g->w_band[b] *= powf(Max(fq_bark(fc), 0.5f) * 0.1f, fp->tilt);
        if (lp_hz > 0.0f && hi > lp_hz)
            ne = (hi_clip <= lo) ? 0 : Max(1, (int) (n * (hi_clip - lo) / (hi - lo) + 0.5f));
        else
            ne = n;
        if (b >= nsf)
            ne = 0;
        g->n_eff[b] = ne;
        r = (z[b] - 18.0f) / (23.5f - 18.0f);
        r = Min(Max(r, 0.0f), 1.0f);
        g->hf[b] = powf(10.0f, 0.1f * fp->hf_offset * r);
        {
            float const tr = (z[b] - 21.4f) / (24.2f - 21.4f);
            g->sthf[b] = Min(Max(tr, 0.0f), 1.0f);
        }
        j += n;
    }
    for (b = 0; b < nb; b++)
        for (k = 0; k < nb; k++) {
            float const dz = z[b] - z[k];
            float const a = (dz >= 0) ? fp->mask_up * dz : -fp->mask_lo * dz;
            /* the windows of a short block do not mask each other here */
            g->S[b][k] = (win[k] == win[b] && a < 80) ? powf(10.0f, -0.1f * a) : 0.0f;
        }
    g->dp_lo = 0.0f;
    g->dp_hi = 0.0f;
    g->nb = nb;
    g->nsf = nsf;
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

    if (!g->ready || g->nb != nb || g->nsf != gi->granule.sfbmax)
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
fq_analyze_units(lame_internal_flags * gfc, fq_state * st, fq_frame * f,
                 const III_psy_ratio ratio[2][2], int mode_ext)
{
    SessionConfig_t *const cfg = &gfc->cfg;
    III_side_info_t *const l3_side = &gfc->l3_side;
    FLOAT   l3_xmin[SFBMAX];
    int     gr, ch;
    float const orig_hfcap = cfg->hf_masking_cap;

    f->mode_ext = mode_ext;
    for (gr = 0; gr < cfg->mode_gr; gr++) {
        float   mid_dsd_db[22];
        int     mid_dsd_nb = 0;
        if (mode_ext == MPG_MD_MS_LR)
            ms_convert(&gfc->l3_side, gr);
        for (ch = 0; ch < cfg->channels_out; ch++) {
            gr_info *const gi = &l3_side->tt[gr][ch];
            fq_unit *const u = &f->units[gr * 2 + ch];
            int const is_side = (ch == 1 && mode_ext == MPG_MD_MS_LR);
            int const sfb21_extra = gfc->sv_qnt.sfb21_extra;
            gfc->sv_qnt.sfb21_extra = 1;
            set_masking_lower(gfc, gi, 0);
            init_outer_loop(gfc, gi);
            u->active = init_xrpow(gfc, gi, f->xrpow[gr][ch]);
            if (u->active) {
                if (is_side && st->p.side_hfcap != 0.0f) {
                    cfg->hf_masking_cap = (st->p.side_hfcap > 0.0f) ? 0.0f
                        : powf(10.0f, 0.1f * st->p.side_hfcap);
                }
                (void) calc_xmin(gfc, &ratio[gr][ch], gi, l3_xmin);
                {
                    fq_geom *const gm = &st->geom[gi->granule.block_type == SHORT_TYPE];
                    float const r_sm = (gfc->flame_ms_ener_ratio && cfg->channels_out == 2) ? gfc->flame_ms_ener_ratio[gr] : 0.0f;
                    float const stereo_t = Min(Max((r_sm - 0.02f) / 0.12f, 0.0f), 1.0f);
                    float const stereo_t_env = Min(Max((st->stereo_env - 0.02f) / 0.12f, 0.0f), 1.0f);
                    float const hf_db = st->p.hf_rolloff + st->p.stereo_hf * stereo_t;
                    if (st->p.mask_blend > 0 || st->p.hf_offset != 0)
                        fq_mask_model(gfc, &st->p, gm, gi, l3_xmin);
                    else if (!gm->ready || gm->nb != gi->granule.psymax || gm->nsf != gi->granule.sfbmax)
                        fq_geom_init(gfc, &st->p, gi, gm);
                    if (hf_db != 0.0f) {
                        int     b;
                        for (b = 0; b < gi->granule.psymax; b++)
                            if (gm->sthf[b] > 0.0f)
                                l3_xmin[b] *= powf(10.0f, 0.1f * hf_db * gm->sthf[b]);
                    }
                    if (is_side) {
                        const fq_unit *const um = &f->units[gr * 2];
                        int const nlow = (gi->granule.block_type != SHORT_TYPE) ? 8 : 12;
                        int     b;
                        if (um->active && um->nb == gi->granule.psymax)
                            for (b = 0; b < um->nb; b++) {
                                float   sm = st->side_mask * (b < nlow ? FQ_SIDEMASK_LOW : 1.0f);
                                if (b < mid_dsd_nb)
                                    sm *= powf(10.0f, 0.1f * mid_dsd_db[b]);
                                {
                                    float const t = sm * um->en[b];
                                    if (l3_xmin[b] < t)
                                        l3_xmin[b] = t;
                                }
                            }
                    }
                    /* Embedded neural perceptual model + anti-birdie temporal band hysteresis (long blocks) */
                    {
                        float   cur_en_t[SFBMAX], w_save[SFBMAX];
                        int     did_w_mod = 0, did_kap_mod = 0, b_t;
                        int const need_nn = (st->p.nn_scale > 0.0f) && gi->granule.block_type != SHORT_TYPE && gm->ready && gi->granule.psymax <= 22;
                        if ((st->p.hyst != 0.0f || need_nn) && gi->granule.block_type != SHORT_TYPE && gm->ready) {
                            int     jj_t = 0;
                            float   tonal_b[22];
                            int const nb_t = gi->granule.psymax;
                            for (b_t = 0; b_t < nb_t; b_t++) {
                                int const nw = gi->granule.width[b_t];
                                float   eb_t = 0.0f, pk_t = 0.0f;
                                int     ii_t;
                                for (ii_t = 0; ii_t < nw; ii_t++) {
                                    float const v = gi->granule.xr[jj_t + ii_t];
                                    float const v2 = v * v;
                                    eb_t += v2;
                                    if (v2 > pk_t) pk_t = v2;
                                }
                                cur_en_t[b_t] = eb_t;
                                if (b_t < 22) {
                                    float   ton = 0.0f;
                                    if (eb_t > 1e-20f && nw >= 4) {
                                        float const rn = 0.58f + logf((float) nw), rt = Max(0.7f * nw, rn * 1.3f);
                                        ton = logf(pk_t * nw / eb_t / rn) / logf(rt / rn);
                                        ton = Min(Max(ton, 0.0f), 1.0f);
                                    }
                                    tonal_b[b_t] = ton;
                                }
                                jj_t += nw;
                            }
                            if (need_nn && !is_side) {
                                float   g_in[10], x_band[22][12], le[22], ath_b[22], side_en[22];
                                float   e_tot = 1e-12f, e0 = 0, e1 = 0, e2 = 0, e3 = 0, e4 = 0, sum_le = 0, sum_ton = 0, sum_flux = 0;
                                ATH_t const *const ATH = gfc->ATH;
                                int const has_side_xr = (ch == 0 && mode_ext == MPG_MD_MS_LR && cfg->channels_out == 2
                                                         && l3_side->tt[gr][1].granule.block_type != SHORT_TYPE);
                                int     js_t = 0;
                                for (b_t = 0; b_t < nb_t; b_t++) {
                                    int const nw = gi->granule.width[b_t];
                                    float const eb = cur_en_t[b_t];
                                    float const zb = gm->zb[b_t];
                                    float   se_t = 0.0f;
                                    if (has_side_xr) {
                                        int     ii_s;
                                        const FLOAT *const sxr = l3_side->tt[gr][1].granule.xr + js_t;
                                        for (ii_s = 0; ii_s < nw; ii_s++)
                                            se_t += sxr[ii_s] * sxr[ii_s];
                                    }
                                    side_en[b_t] = se_t;
                                    ath_b[b_t] = athAdjust(ATH->adjust_factor, ATH->l[b_t], ATH->floor, cfg->ATHfixpoint) * gfc->sv_qnt.longfact[b_t];
                                    le[b_t] = fq_fast_log2f(eb + 1e-12f);
                                    sum_le += le[b_t];
                                    sum_ton += tonal_b[b_t];
                                    e_tot += eb;
                                    if (zb < 5.0f) e0 += eb;
                                    else if (zb < 11.0f) e1 += eb;
                                    else if (zb < 18.5f) e2 += eb;
                                    else if (zb < 23.0f) e3 += eb;
                                    else e4 += eb;
                                    js_t += nw;
                                }
                                {
                                    float const mean_le = sum_le / (float) nb_t;
                                    float const ltot = fq_fast_log2f(e_tot);
                                    float   dw_db[22], dm_db[22], dk_db[22], dfr_db = 0.0f, dp_lo = 0.0f, dp_hi = 0.0f;
                                    g_in[0] = Min(Max((fq_fast_log2f(e0 + 1e-12f) - ltot) * 0.1f, -2.0f), 1.0f);
                                    g_in[1] = Min(Max((fq_fast_log2f(e1 + 1e-12f) - ltot) * 0.1f, -2.0f), 1.0f);
                                    g_in[2] = Min(Max((fq_fast_log2f(e2 + 1e-12f) - ltot) * 0.1f, -2.0f), 1.0f);
                                    g_in[3] = Min(Max((fq_fast_log2f(e3 + 1e-12f) - ltot) * 0.1f, -2.0f), 1.0f);
                                    g_in[4] = Min(Max((fq_fast_log2f(e4 + 1e-12f) - ltot) * 0.1f, -2.0f), 1.0f);
                                    g_in[5] = Min(Max((mean_le - 10.0f) * 0.1f, -2.0f), 2.0f);
                                    g_in[6] = stereo_t_env;
                                    g_in[7] = sum_ton / (float) nb_t;
                                    for (b_t = 0; b_t < nb_t; b_t++) {
                                        float const zn = gm->zb[b_t] * (1.0f / 24.0f);
                                        float const pe = st->prev_en_ok[ch] ? st->prev_en[ch][b_t] : cur_en_t[b_t];
                                        float const l_lo = (b_t > 0) ? le[b_t - 1] : le[b_t];
                                        float const l_hi = (b_t + 1 < nb_t) ? le[b_t + 1] : le[b_t];
                                        x_band[b_t][0] = zn;
                                        x_band[b_t][1] = zn * zn;
                                        x_band[b_t][2] = Min(Max((le[b_t] - mean_le) * (1.0f / 12.0f), -2.0f), 2.0f);
                                        x_band[b_t][3] = Min(Max((l_lo - le[b_t]) * (1.0f / 8.0f), -2.0f), 2.0f);
                                        x_band[b_t][4] = Min(Max((l_hi - le[b_t]) * (1.0f / 8.0f), -2.0f), 2.0f);
                                        x_band[b_t][5] = tonal_b[b_t];
                                        x_band[b_t][6] = Min(Max((le[b_t] - fq_fast_log2f(l3_xmin[b_t] + 1e-12f)) * 0.1f, -2.0f), 2.0f);
                                        x_band[b_t][7] = Min(Max((le[b_t] - fq_fast_log2f(pe + 1e-12f)) * (1.0f / 6.0f), -2.0f), 2.0f);
                                        x_band[b_t][8] = Min(Max((le[b_t] - fq_fast_log2f(ath_b[b_t] + 1e-12f)) * 0.08f - 1.0f, -2.0f), 2.0f);
                                        x_band[b_t][9] = has_side_xr
                                            ? Min(Max((fq_fast_log2f(side_en[b_t] + 1e-12f) - le[b_t]) * 0.125f + 1.0f, -2.0f), 2.0f)
                                            : -2.0f;
                                        x_band[b_t][10] = (st->prev_coded_ok && st->prev_coded[ch][b_t]) ? 1.0f : -1.0f;
                                        x_band[b_t][11] = Min(Max((0.5f * (l_lo + l_hi) - le[b_t]) * 0.25f, -2.0f), 2.0f);
                                        sum_flux += fabsf(x_band[b_t][7]);
                                    }
                                    g_in[8] = Min(Max(((float) cfg->avg_bitrate - 64.0f) * (1.0f / 32.0f), -1.0f), 2.0f);
                                    g_in[9] = Min(Max(sum_flux / (float) nb_t, 0.0f), 2.0f);
                                    fq_nn_eval(g_in, x_band, nb_t, stereo_t_env, st->p.nn_scale,
                                               dw_db, dm_db, dk_db, &dfr_db, mid_dsd_db, &dp_lo, &dp_hi);
                                    mid_dsd_nb = nb_t;
                                    memcpy(w_save, gm->w_band, sizeof(w_save));
                                    did_w_mod = 1;
                                    did_kap_mod = 1;
                                    for (b_t = 0; b_t < nb_t; b_t++) {
                                        gm->w_band[b_t] *= powf(10.0f, 0.1f * (dw_db[b_t] + dfr_db));
                                        l3_xmin[b_t] *= powf(10.0f, 0.1f * dm_db[b_t]);
                                        gm->kap_mul[b_t] = powf(10.0f, 0.1f * dk_db[b_t]);
                                    }
                                    gm->dp_lo = dp_lo;
                                    gm->dp_hi = dp_hi;
                                }
                            }
                            if (st->p.hyst != 0.0f && st->prev_coded_ok && st->prev_en_ok[ch]) {
                                did_kap_mod = 1;
                                for (b_t = 0; b_t < nb_t && b_t < 22; b_t++) {
                                    if (gm->zb[b_t] > 14.0f && cur_en_t[b_t] > l3_xmin[b_t]) {
                                        float const pe = st->prev_en[ch][b_t];
                                        float const d_en = fabsf(fq_fast_log2f((cur_en_t[b_t] + 1e-12f) / (pe + 1e-12f)));
                                        if (d_en < 1.5f) {
                                            if (st->prev_coded[ch][b_t])
                                                gm->kap_mul[b_t] *= (1.0f + st->p.hyst);
                                            else
                                                gm->kap_mul[b_t] *= (1.0f / (1.0f + 0.5f * st->p.hyst));
                                        }
                                    }
                                }
                            }
                            memcpy(st->prev_en[ch], cur_en_t, (size_t) nb_t * sizeof(float));
                            st->prev_en_ok[ch] = 1;
                        }
                        else if (gi->granule.block_type == SHORT_TYPE) {
                            st->prev_en_ok[ch] = 0;
                        }
                        cfg->hf_masking_cap = orig_hfcap;
                        fq_build(gfc, &st->p, gm, gi, l3_xmin, f->xrpow[gr][ch], u, (float) pow(2.0, f->l2_floor), 0, is_side, stereo_t_env);
                        if (did_kap_mod) {
                            for (b_t = 0; b_t < 22; b_t++)
                                gm->kap_mul[b_t] = 1.0f;
                            gm->dp_lo = 0.0f;
                            gm->dp_hi = 0.0f;
                        }
                        if (did_w_mod)
                            memcpy(gm->w_band, w_save, sizeof(w_save));
                    }
                }
            }
            gfc->sv_qnt.sfb21_extra = sfb21_extra;
            f->tt[gr][ch] = *gi;
        }
    }
    cfg->hf_masking_cap = orig_hfcap;
}

static void
flame_cbr_frame(lame_internal_flags * gfc, const III_psy_ratio ratio[2][2])
{
    SessionConfig_t const *const cfg = &gfc->cfg;
    III_side_info_t *const l3_side = &gfc->l3_side;
    fq_state *st = (fq_state *) gfc->flame;
    fq_frame *f;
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
        st->stereo_env = -1.0f;
        st->rdoq_b_ratio = 0.96f;
        st->est_b_ratio = 1.00f;
        st->rdoq_D_ratio = 0.98f;
        st->proxy_b_ratio = 1.05f;
        st->proxy_D_ratio = 1.00f;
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
    {
        float const r_fr = (gfc->flame_ms_ener_ratio && cfg->channels_out == 2)
            ? 0.5f * (gfc->flame_ms_ener_ratio[0] + gfc->flame_ms_ener_ratio[1]) : 0.0f;
        st->stereo_env = (st->stereo_env < 0.0f) ? r_fr : (0.96f * st->stereo_env + 0.04f * r_fr);
    }

    /* Keep near-mono frames in M/S when both channels share block types,
       preventing spurious L/R switches on mono speech. */
    if (cfg->mode == JOINT_STEREO && !cfg->force_ms && cfg->channels_out == 2
        && gfc->ov_enc.mode_ext != MPG_MD_MS_LR
        && gfc->flame_masking_ms && gfc->flame_ms_ener_ratio
        && gfc->flame_ms_ener_ratio[0] < 0.05f && gfc->flame_ms_ener_ratio[1] < 0.05f
        && l3_side->tt[0][0].granule.block_type == l3_side->tt[0][1].granule.block_type
        && l3_side->tt[1][0].granule.block_type == l3_side->tt[1][1].granule.block_type) {
        fq_analyze_units(gfc, st, f, (const III_psy_ratio (*)[2]) gfc->flame_masking_ms, MPG_MD_MS_LR);
    }
    else {
        fq_analyze_units(gfc, st, f, ratio, gfc->ov_enc.mode_ext);
    }
    fq_frame_points(gfc, &st->p, &st->sc, f, st->l2_center, f->mean_bits + resv_max, st->proxy_b_ratio, st->proxy_D_ratio, &l2c);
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
    bits = fq_frame_solve(gfc, &st->p, &st->sc, f, budget, st->Vfut, st->r0, st->rcap0,
                          &st->est_b_ratio, &st->rdoq_D_ratio, &l2_used, &D_used);
    if (st->p.hyst != 0.0f || st->p.nn_scale > 0.0f) {
        int const last_gr = cfg->mode_gr - 1;
        for (ch = 0; ch < cfg->channels_out; ch++) {
            const gr_info *const gi1 = &f->tt[last_gr][ch];
            const fq_unit *const u1 = &f->units[last_gr * 2 + ch];
            if (u1->active && !u1->is_short) {
                int     bb;
                for (bb = 0; bb < u1->nb && bb < 22; bb++) {
                    int     ii, nz = 0;
                    for (ii = u1->start[bb]; ii < u1->start[bb + 1]; ii++)
                        if (gi1->quant.l3_enc[ii]) { nz = 1; break; }
                    st->prev_coded[ch][bb] = (unsigned char) nz;
                }
            }
        }
        st->prev_coded_ok = 1;
    }
    st->l2_last = l2_used;
    if ((st->nout < 8 || (st->nout & 3) == 0) && bits > 0 && D_used > 0.0f) {
        float   lam_u = (float) pow(2.0, l2_used), pb_u, pD_u;
        fq_proxy_frame_batch(gfc, &st->p, f, &lam_u, 1, &pb_u, &pD_u);
        if (pb_u > 32.0f) {
            float const rb_u = (float) bits / pb_u;
            if (rb_u > 0.70f && rb_u < 1.50f)
                st->proxy_b_ratio = 0.92f * st->proxy_b_ratio + 0.08f * rb_u;
        }
        if (pD_u > 1e-8f) {
            float const rD_u = D_used / pD_u;
            if (rD_u > 0.50f && rD_u < 2.00f)
                st->proxy_D_ratio = 0.92f * st->proxy_D_ratio + 0.08f * rD_u;
        }
    }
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
