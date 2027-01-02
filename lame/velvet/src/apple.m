// Apple hardware acceleration for Velvet MP3:
// 1. Accelerate vDSP_fft_zip (cached radix-2 FFT setups for 16..4096)
// 2. Accelerate AMX/SME cblas_sgemm for per-granule psychoacoustic spreading
// 3. Metal GPU compute shaders (StorageModeShared unified memory, zero-copy staging):
//    - Batched polyphase resampling (stereo & mono, bit-exact with CPU)
//    - Batched long psychoacoustics (log + masker + 4ch-unrolled spread + pre-echo + stereo + to_bands + loudness)
//    - Async overlapped polyphase filterbank + MDCT (Long/Start/Stop/Short + alias reduction + lowpass)
//    - Batched root + exact multi-book quantizer curve evaluation + fused VBR long search & quantize

#import <Foundation/Foundation.h>
#import <Accelerate/Accelerate.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#include <stdint.h>
#include <string.h>

// ---------------------------------------------------------------------------
// 1. Accelerate vDSP FFT (in-place split-complex, exact 1.0x unnormalized DFT)
// ---------------------------------------------------------------------------

static FFTSetup g_fft_setups[13] = {0};

static void ensure_fft_setups(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        for (int lg = 4; lg <= 12; lg++) {
            g_fft_setups[lg] = vDSP_create_fftsetup((vDSP_Length)lg, kFFTRadix2);
        }
    });
}

void velvet_apple_fft_inplace(float *re, float *im, int32_t log2n) {
    ensure_fft_setups();
    DSPSplitComplex sc = { re, im };
    vDSP_fft_zip(g_fft_setups[log2n], &sc, 1, (vDSP_Length)log2n, kFFTDirection_Forward);
}

// ---------------------------------------------------------------------------
// 2. Accelerate AMX/SME cblas_sgemm for psychoacoustic spreading
// ---------------------------------------------------------------------------

void velvet_apple_spread_sgemm(
    const float *masker,
    const float *spread,
    float *out,
    int32_t rows,
    int32_t np
) {
    cblas_sgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasTrans,
        rows,
        np,
        np,
        1.0f,
        masker,
        np,
        spread,
        np,
        0.0f,
        out,
        np
    );
}

// ---------------------------------------------------------------------------
// 3. Metal GPU compute shaders
// ---------------------------------------------------------------------------

typedef struct {
    uint32_t gr_idx;
    uint32_t start;
    uint32_t len;
    int32_t  e_start;
    uint32_t n_steps;
    uint32_t out_off;
    float    peak_root;
    float    d_empty;
    float    w_noise;
    float    w_energy;
    float    w_loss;
    float    w_scale;
    float    w_matter;
    float    w_power;
    float    round;
    uint32_t _pad;
} BandTask;

typedef struct {
    uint32_t gr_idx;
    float    price;
    float    up;
    int32_t  top;
    uint32_t edges[23];
    float    spare_band;
    int32_t  zero[22];
    float    d_empty[22];
    float    r_empty[22];
    float    energy[22];
    uint32_t hi[22];
    uint32_t out_off[22];
    uint32_t n_steps[22];
} VbrGrTask;

typedef struct {
    uint16_t ix[576];
    float    band_noise[22];
    float    band_left[22];
    float    band_step[22];
    float    d_empty[22];
    uint16_t band_max[22];
    uint8_t  sf[21];
    uint8_t  cand_mask[21];
    uint8_t  gain;
    uint8_t  scale;
    uint8_t  preflag;
    uint8_t  compress;
    uint8_t  _pad[2];
} VbrGrOut;

typedef struct {
    uint32_t shift;
    uint32_t empty_mask;
    float    price;
    float    up;
    uint32_t edges[23];
    int32_t  cur_exp[22];
    float    best_j[22];
    float    d_empty[22];
    float    energy[22];
    float    w_noise[22];
    float    w_energy[22];
    float    w_loss[22];
    float    w_scale[22];
    float    w_matter[22];
    float    w_power[22];
    uint8_t  sf[21];
    uint8_t  cand_mask[21];
    uint8_t  table[22];
} PolishTask;

typedef struct {
    uint32_t lowest;
    float    floor;
    uint32_t _p0;
    uint32_t _p1;
    float    d_empty[22];
    float    r_empty[22];
    float    width[22];
    uint32_t hi[22];
    uint32_t out_off[22];
    uint32_t n_steps[22];
} CbrGrTask;

typedef struct {
    uint16_t ix[576];
    float    d_band[22];
    uint32_t changed_mask;
    uint8_t  sf[21];
    uint8_t  _pad[3];
} PolishOut;

typedef struct {
    uint32_t lo;
    uint32_t hi;
    uint32_t flat_a;
    uint32_t flat_b;
    float    tone_offset;
    float    norm;
    float    unmask;
    float    side_trim;
    uint32_t long_to_short;
    uint32_t _p0;
    uint32_t _p1;
    uint32_t _p2;
} PsyPartDesc;

typedef struct {
    uint32_t full_lo;
    uint32_t full_hi;
    uint32_t e0_idx;
    uint32_t e1_idx;
    float    e0_w;
    float    e1_w;
    float    width;
    uint32_t part_off;
    uint32_t part_len;
    uint32_t _p0;
} PsyBandDesc;

typedef struct {
    uint32_t part_idx;
    float    weight;
} PsyBandPart;

typedef struct {
    uint32_t n_granules;
    uint32_t active;      // 1 (mono) or 4 (stereo L,R,M,S)
    uint32_t np;          // long partitions (<= 96)
    uint32_t short_np;    // short partitions (<= 44)
    float    flat_lo;
    float    flat_slope;
    float    noise_offset;
    float    add_exp;
    float    inv_add_exp;
    float    post_decay;
    float    pre_strength;
    float    pre_limit;
    float    ms_cap;
    float    side_cap;
    float    band_exp;
    float    inv_band_exp;
    float    smr_pivot;
    float    smr_exp;
    uint32_t _p0;
    uint32_t _p1;
} PsyUniforms;

typedef struct {
    float window[8 * 64];
    float c4[2];
    float c8[4];
    float c16[8];
    float c32[16];
    float shape[4 * 36];
    float pre18[9 * 2];
    float post18[9 * 2];
    float w9[4 * 2];
    float short_tbl[6 * 12];
    float alias[8 * 2];
} FbTables;

static NSString *const kMetalSource = @
"#include <metal_stdlib>\n"
"#pragma clang fp contract(off)\n"
"using namespace metal;\n"
"\n"
"// --- 1. Bit-exact polyphase resampler ---\n"
"kernel void resample_stereo(\n"
"    device const float *xl [[buffer(0)]],\n"
"    device const float *xr [[buffer(1)]],\n"
"    device const float *filt [[buffer(2)]],\n"
"    device float *ol [[buffer(3)]],\n"
"    device float *or_ [[buffer(4)]],\n"
"    constant uint &count [[buffer(5)]],\n"
"    constant uint &given [[buffer(6)]],\n"
"    constant uint &start [[buffer(7)]],\n"
"    constant uint &up [[buffer(8)]],\n"
"    constant uint &down [[buffer(9)]],\n"
"    constant uint &taps [[buffer(10)]],\n"
"    uint tid [[thread_position_in_grid]]\n"
") {\n"
"    if (tid >= count) return;\n"
"    uint k = given + tid;\n"
"    uint phase = (k * down) % up;\n"
"    uint off = (k * down) / up + 1 - start;\n"
"    device const float *f = filt + phase * taps;\n"
"    device const float *pl = xl + off;\n"
"    device const float *pr = xr + off;\n"
"    float sl[8] = {0,0,0,0,0,0,0,0};\n"
"    float sr[8] = {0,0,0,0,0,0,0,0};\n"
"    for (uint i = 0; i + 8 <= taps; i += 8) {\n"
"        for (uint l = 0; l < 8; l++) {\n"
"            float fv = f[i + l];\n"
"            sl[l] = sl[l] + pl[i + l] * fv;\n"
"            sr[l] = sr[l] + pr[i + l] * fv;\n"
"        }\n"
"    }\n"
"    float tl = 0.0f, tr = 0.0f;\n"
"    for (uint l = 0; l < 8; l++) { tl = tl + sl[l]; tr = tr + sr[l]; }\n"
"    ol[tid] = tl;\n"
"    or_[tid] = tr;\n"
"}\n"
"\n"
"kernel void resample_mono(\n"
"    device const float *x [[buffer(0)]],\n"
"    device const float *filt [[buffer(1)]],\n"
"    device float *o [[buffer(2)]],\n"
"    constant uint &count [[buffer(3)]],\n"
"    constant uint &given [[buffer(4)]],\n"
"    constant uint &start [[buffer(5)]],\n"
"    constant uint &up [[buffer(6)]],\n"
"    constant uint &down [[buffer(7)]],\n"
"    constant uint &taps [[buffer(8)]],\n"
"    uint tid [[thread_position_in_grid]]\n"
") {\n"
"    if (tid >= count) return;\n"
"    uint k = given + tid;\n"
"    uint phase = (k * down) % up;\n"
"    uint off = (k * down) / up + 1 - start;\n"
"    device const float *f = filt + phase * taps;\n"
"    device const float *px = x + off;\n"
"    float s[8] = {0,0,0,0,0,0,0,0};\n"
"    for (uint i = 0; i + 8 <= taps; i += 8) {\n"
"        for (uint l = 0; l < 8; l++) {\n"
"            s[l] = s[l] + px[i + l] * f[i + l];\n"
"        }\n"
"    }\n"
"    float t = 0.0f;\n"
"    for (uint l = 0; l < 8; l++) { t = t + s[l]; }\n"
"    o[tid] = t;\n"
"}\n"
"\n"
"// --- 2. Batched long psychoacoustics ---\n"
"struct PsyPartDesc {\n"
"    uint  lo, hi, flat_a, flat_b;\n"
"    float tone_offset, norm, unmask, side_trim;\n"
"    uint  long_to_short, _p0, _p1, _p2;\n"
"};\n"
"struct PsyBandDesc {\n"
"    uint  full_lo, full_hi, e0_idx, e1_idx;\n"
"    float e0_w, e1_w, width;\n"
"    uint  part_off, part_len, _p0;\n"
"};\n"
"struct PsyBandPart { uint part_idx; float weight; };\n"
"struct PsyUniforms {\n"
"    uint  n_granules, active, np, short_np;\n"
"    float flat_lo, flat_slope, noise_offset, add_exp, inv_add_exp;\n"
"    float post_decay, pre_strength, pre_limit, ms_cap, side_cap;\n"
"    float band_exp, inv_band_exp, smr_pivot, smr_exp;\n"
"    uint  _p0, _p1;\n"
"};\n"
"\n"
"kernel void psy_masker_tg_k(\n"
"    device const float *power [[buffer(0)]],\n"
"    device const PsyPartDesc *parts [[buffer(1)]],\n"
"    device const PsyBandDesc *bands [[buffer(2)]],\n"
"    device const float *loud_w [[buffer(3)]],\n"
"    device float *masker [[buffer(4)]],\n"
"    device float *out_energy [[buffer(5)]],\n"
"    device float *loud_ch [[buffer(6)]],\n"
"    constant PsyUniforms &u [[buffer(7)]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_index_in_threadgroup]],\n"
"    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
"    uint lane [[thread_index_in_simdgroup]]\n"
") {\n"
"    threadgroup float tg_pw[1025];\n"
"    threadgroup float tg_lp[1025];\n"
"    threadgroup float tg_lsum[4];\n"
"    uint row = tgid;\n"
"    uint g = row / u.active;\n"
"    uint ch = row % u.active;\n"
"    uint n_lr = (u.active == 4u) ? 2u : 1u;\n"
"    device const float *pw = power + row * 1025u;\n"
"    float my_loud = 0.0f;\n"
"    for (uint k = tid; k < 1025u; k += 128u) {\n"
"        float v = pw[k];\n"
"        tg_pw[k] = v;\n"
"        tg_lp[k] = log2(max(v, 1e-37f));\n"
"        if (ch < n_lr) my_loud += v * loud_w[k];\n"
"    }\n"
"    if (ch < n_lr) {\n"
"        float s = simd_sum(my_loud);\n"
"        if (lane == 0u) tg_lsum[sg_id] = s;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid == 0u && ch < n_lr) {\n"
"        loud_ch[g * 2u + ch] = (tg_lsum[0] + tg_lsum[1]) + (tg_lsum[2] + tg_lsum[3]);\n"
"    }\n"
"    if (tid < u.np) {\n"
"        PsyPartDesc q = parts[tid];\n"
"        float en = 0.0f;\n"
"        for (uint k = q.lo; k < q.hi; k++) en += tg_pw[k];\n"
"        float ar_sum = 0.0f, fl_sum = 0.0f;\n"
"        for (uint k = q.flat_a; k < q.flat_b; k++) {\n"
"            ar_sum += tg_pw[k];\n"
"            fl_sum += tg_lp[k];\n"
"        }\n"
"        float inv_cnt = 1.0f / float(q.flat_b - q.flat_a);\n"
"        float flat_db = 3.0103f * (log2(max(ar_sum * inv_cnt, 1e-37f)) - fl_sum * inv_cnt);\n"
"        float tone = clamp((flat_db - u.flat_lo) * u.flat_slope, 0.0f, 1.0f);\n"
"        float offset = tone * q.tone_offset + (1.0f - tone) * u.noise_offset;\n"
"        masker[row * u.np + tid] = exp2(clamp(u.add_exp * (log2(max(en, 1e-37f)) - offset * 0.3321928f), -126.0f, 126.0f));\n"
"    } else if (tid >= 96u && tid < 118u) {\n"
"        uint b = tid - 96u;\n"
"        PsyBandDesc bd = bands[b];\n"
"        float e = tg_pw[bd.e0_idx] * bd.e0_w + tg_pw[bd.e1_idx] * bd.e1_w;\n"
"        for (uint k = bd.full_lo; k < bd.full_hi; k++) e += tg_pw[k];\n"
"        out_energy[row * 22u + b] = e;\n"
"    }\n"
"}\n"
"\n"
"kernel void psy_spread_bands_k(\n"
"    device const float *masker [[buffer(0)]],\n"
"    device const float *spread [[buffer(1)]],\n"
"    device const float *short_energy [[buffer(2)]],\n"
"    device const PsyPartDesc *parts [[buffer(3)]],\n"
"    device const PsyBandDesc *bands [[buffer(4)]],\n"
"    device const PsyBandPart *bparts [[buffer(5)]],\n"
"    device const float *out_energy [[buffer(6)]],\n"
"    device const float *loud_ch [[buffer(7)]],\n"
"    device float *out_allowed [[buffer(8)]],\n"
"    device float *out_loud [[buffer(9)]],\n"
"    constant PsyUniforms &u [[buffer(10)]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint tid [[thread_index_in_threadgroup]]\n"
") {\n"
"    threadgroup float tg_den[4][96];\n"
"    uint g = tgid;\n"
"    if (tid == 127u) {\n"
"        out_loud[g] = (u.active == 4u) ? max(loud_ch[g * 2u], loud_ch[g * 2u + 1u]) : loud_ch[g * 2u];\n"
"    }\n"
"    if (tid < u.np) {\n"
"        uint j = tid;\n"
"        PsyPartDesc q = parts[j];\n"
"        device const float *sp = spread + j * u.np;\n"
"        uint sj = q.long_to_short;\n"
"        float allowed[4] = {0,0,0,0};\n"
"        if (u.active == 4u) {\n"
"            device const float *m0 = masker + (g * 4u + 0u) * u.np;\n"
"            device const float *m1 = masker + (g * 4u + 1u) * u.np;\n"
"            device const float *m2 = masker + (g * 4u + 2u) * u.np;\n"
"            device const float *m3 = masker + (g * 4u + 3u) * u.np;\n"
"            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;\n"
"            for (uint k = 0; k < u.np; k++) {\n"
"                float w = sp[k];\n"
"                s0 += w * m0[k]; s1 += w * m1[k]; s2 += w * m2[k]; s3 += w * m3[k];\n"
"            }\n"
"            float sv[4] = {s0, s1, s2, s3};\n"
"            uint base_w = 3u * g + 1u;\n"
"            for (uint ch = 0; ch < 4u; ch++) {\n"
"                float t = exp2(clamp(log2(max(sv[ch], 1e-37f)) * u.inv_add_exp, -126.0f, 126.0f)) * q.norm;\n"
"                float held = short_energy[(base_w * 4u + ch) * 44u + sj];\n"
"                float least = 3.4e38f;\n"
"                float sum = 0.0f;\n"
"                for (uint d = 1; d <= 5; d++) {\n"
"                    float x = short_energy[((base_w + d) * 4u + ch) * 44u + sj];\n"
"                    held = max(x, held * u.post_decay);\n"
"                    least = min(least, held);\n"
"                    sum += x;\n"
"                }\n"
"                float ratio = clamp(least / max(0.2f * sum, 1e-12f), 1e-6f, 1.0f);\n"
"                float drop = max(exp2(u.pre_strength * log2(ratio)), u.pre_limit);\n"
"                allowed[ch] = t * drop;\n"
"            }\n"
"            float least_lr = min(allowed[0], allowed[1]) * u.ms_cap;\n"
"            float a = allowed[2], b = allowed[3];\n"
"            allowed[2] = min(max(a, b * q.unmask), least_lr);\n"
"            allowed[3] = min(max(b, a * q.unmask), least_lr * u.side_cap) * q.side_trim;\n"
"        } else {\n"
"            device const float *ms = masker + g * u.np;\n"
"            float s = 0.0f;\n"
"            for (uint k = 0; k < u.np; k++) s += sp[k] * ms[k];\n"
"            float t = exp2(clamp(log2(max(s, 1e-37f)) * u.inv_add_exp, -126.0f, 126.0f)) * q.norm;\n"
"            uint base_w = 3u * g + 1u;\n"
"            float held = short_energy[base_w * 44u + sj];\n"
"            float least = 3.4e38f;\n"
"            float sum = 0.0f;\n"
"            for (uint d = 1; d <= 5; d++) {\n"
"                float x = short_energy[(base_w + d) * 44u + sj];\n"
"                held = max(x, held * u.post_decay);\n"
"                least = min(least, held);\n"
"                sum += x;\n"
"            }\n"
"            float ratio = clamp(least / max(0.2f * sum, 1e-12f), 1e-6f, 1.0f);\n"
"            float drop = max(exp2(u.pre_strength * log2(ratio)), u.pre_limit);\n"
"            allowed[0] = t * drop;\n"
"        }\n"
"        float inv_w = 1.0f / float(q.hi - q.lo);\n"
"        for (uint ch = 0; ch < u.active; ch++) {\n"
"            tg_den[ch][j] = exp2(clamp(u.band_exp * log2(max(allowed[ch] * inv_w + 1e-30f, 1e-37f)), -126.0f, 126.0f));\n"
"        }\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid < 22u * u.active) {\n"
"        uint ch = tid / 22u;\n"
"        uint b = tid % 22u;\n"
"        uint row = g * u.active + ch;\n"
"        PsyBandDesc bd = bands[b];\n"
"        float e = out_energy[row * 22u + b];\n"
"        float t = 0.0f;\n"
"        for (uint i = 0; i < bd.part_len; i++) {\n"
"            PsyBandPart bp = bparts[bd.part_off + i];\n"
"            t += tg_den[ch][bp.part_idx] * bp.weight;\n"
"        }\n"
"        float tv = bd.width * exp2(clamp(log2(max(t / bd.width, 1e-37f)) * u.inv_band_exp, -126.0f, 126.0f));\n"
"        float ratio = log2(max(tv / e, 1e-37f));\n"
"        out_allowed[row * 22u + b] = e * exp2(clamp(u.smr_pivot + (ratio - u.smr_pivot) * u.smr_exp, -126.0f, 126.0f));\n"
"    }\n"
"}\n"
"\n"
"// --- 3. Batched polyphase filterbank (32-pt Lee DCT-III) + MDCT ---\n"
"struct FbTables {\n"
"    float window[512];\n"
"    float c4[2];\n"
"    float c8[4];\n"
"    float c16[8];\n"
"    float c32[16];\n"
"    float shape[144];\n"
"    float pre18[18];\n"
"    float post18[18];\n"
"    float w9[8];\n"
"    float short_tbl[72];\n"
"    float alias[16];\n"
"};\n"
"\n"
"inline void dct3_4(thread const float x[4], thread float y[4], constant float c4[2]) {\n"
"    const float C2 = 0.7071067811865476f;\n"
"    float e1 = x[2] * C2;\n"
"    float a0 = x[0] + e1, a1 = x[0] - e1;\n"
"    float d0 = x[1], d1 = x[3] + x[1];\n"
"    float o1 = d1 * C2;\n"
"    float b0 = (d0 + o1) * c4[0], b1 = (d0 - o1) * c4[1];\n"
"    y[0] = a0 + b0; y[1] = a1 + b1; y[2] = a1 - b1; y[3] = a0 - b0;\n"
"}\n"
"inline void dct3_8(thread const float x[8], thread float y[8], constant FbTables &tb) {\n"
"    float e[4] = {x[0],x[2],x[4],x[6]};\n"
"    float d[4] = {x[1],x[3]+x[1],x[5]+x[3],x[7]+x[5]};\n"
"    float a[4], b[4];\n"
"    dct3_4(e, a, tb.c4); dct3_4(d, b, tb.c4);\n"
"    for (int k = 0; k < 4; k++) { float bk = b[k] * tb.c8[k]; y[k] = a[k] + bk; y[7-k] = a[k] - bk; }\n"
"}\n"
"inline void dct3_16(thread const float x[16], thread float y[16], constant FbTables &tb) {\n"
"    float e[8], d[8], a[8], b[8];\n"
"    e[0] = x[0]; d[0] = x[1];\n"
"    for (int i = 1; i < 8; i++) { e[i] = x[2*i]; d[i] = x[2*i+1] + x[2*i-1]; }\n"
"    dct3_8(e, a, tb); dct3_8(d, b, tb);\n"
"    for (int k = 0; k < 8; k++) { float bk = b[k] * tb.c16[k]; y[k] = a[k] + bk; y[15-k] = a[k] - bk; }\n"
"}\n"
"\n"
"kernel void subbands_k(\n"
"    device const float *pcm [[buffer(0)]],\n"
"    constant FbTables &tb [[buffer(1)]],\n"
"    device float *sb_out [[buffer(2)]],\n"
"    constant uint &n_gr [[buffer(3)]],\n"
"    constant uint &channels [[buffer(4)]],\n"
"    constant uint &pcm_stride [[buffer(5)]],\n"
"    uint2 gid [[thread_position_in_grid]]\n"
") {\n"
"    uint slot = gid.x;\n"
"    uint g_ch = gid.y;\n"
"    if (slot >= 18u || g_ch >= n_gr * channels) return;\n"
"    uint ch = g_ch / n_gr;\n"
"    uint g = g_ch % n_gr;\n"
"    device const float *s = pcm + ch * pcm_stride + g * 576u + slot * 32u;\n"
"    float zr[64];\n"
"    for (int i = 0; i < 64; i++) zr[i] = 0.0f;\n"
"    for (int j = 0; j < 8; j++) {\n"
"        constant float *w = tb.window + j * 64;\n"
"        device const float *part = s + (448 - j * 64);\n"
"        for (int i = 0; i < 64; i++) zr[i] = zr[i] + w[i] * part[i];\n"
"    }\n"
"    float u[32];\n"
"    u[0] = zr[63 - 16];\n"
"    for (int j = 1; j <= 16; j++) u[j] = zr[63 - (16 + j)] + zr[63 - (16 - j)];\n"
"    for (int j = 17; j < 32; j++) u[j] = zr[63 - (16 + j)] - zr[63 - (80 - j)];\n"
"    float e[16], d[16], a[16], b[16];\n"
"    e[0] = u[0]; d[0] = u[1];\n"
"    for (int i = 1; i < 16; i++) { e[i] = u[2*i]; d[i] = u[2*i+1] + u[2*i-1]; }\n"
"    dct3_16(e, a, tb); dct3_16(d, b, tb);\n"
"    device float *dst = sb_out + g_ch * 576u;\n"
"    bool odd_slot = (slot & 1u) != 0u;\n"
"    for (int k = 0; k < 16; k++) {\n"
"        float bk = b[k] * tb.c32[k];\n"
"        float v0 = a[k] + bk;\n"
"        float v1 = a[k] - bk;\n"
"        dst[k * 18 + slot] = (odd_slot && ((k & 1) != 0)) ? -v0 : v0;\n"
"        int k1 = 31 - k;\n"
"        dst[k1 * 18 + slot] = (odd_slot && ((k1 & 1) != 0)) ? -v1 : v1;\n"
"    }\n"
"}\n"
"\n"
"inline void dft3(float x0r, float x0i, float x1r, float x1i, float x2r, float x2i,\n"
"                 thread float &y0r, thread float &y0i, thread float &y1r, thread float &y1i, thread float &y2r, thread float &y2i) {\n"
"    const float S3 = 0.8660254f;\n"
"    float sr = x1r + x2r, si = x1i + x2i, dr = x1r - x2r, di = x1i - x2i;\n"
"    y0r = x0r + sr; y0i = x0i + si;\n"
"    float mr = x0r - 0.5f * sr, mi = x0i - 0.5f * si;\n"
"    y1r = mr - S3 * di; y1i = mi + S3 * dr;\n"
"    y2r = mr + S3 * di; y2i = mi - S3 * dr;\n"
"}\n"
"\n"
"kernel void mdct_k(\n"
"    device const float *sb [[buffer(0)]],\n"
"    constant FbTables &tb [[buffer(1)]],\n"
"    device const uchar *blocks [[buffer(2)]],\n"
"    device float *lines_out [[buffer(3)]],\n"
"    constant uint &n_gr [[buffer(4)]],\n"
"    constant uint &n_out_gr [[buffer(5)]],\n"
"    constant uint &channels [[buffer(6)]],\n"
"    constant uint &max_long [[buffer(7)]],\n"
"    constant uint &max_short [[buffer(8)]],\n"
"    uint gid [[thread_position_in_grid]]\n"
") {\n"
"    if (gid >= n_out_gr * channels) return;\n"
"    uint out_gr = gid / channels;\n"
"    uint ch = gid % channels;\n"
"    uchar blk = blocks[out_gr];\n"
"    device const float *before = sb + (ch * n_gr + out_gr) * 576u;\n"
"    device const float *now    = sb + (ch * n_gr + out_gr + 1u) * 576u;\n"
"    device float *out = lines_out + gid * 576u;\n"
"    if (blk == 2u) {\n"
"        for (uint i = 0; i < 576u; i++) out[i] = 0.0f;\n"
"        uint max_sb = min((max_short + 17u) / 18u, 32u);\n"
"        for (uint s = 0; s < max_sb; s++) {\n"
"            float z[36];\n"
"            for (int i = 0; i < 18; i++) { z[i] = before[s * 18 + i]; z[18 + i] = now[s * 18 + i]; }\n"
"            for (int w = 0; w < 3; w++) {\n"
"                for (int k = 0; k < 6; k++) {\n"
"                    float sum = 0.0f;\n"
"                    for (int i = 0; i < 12; i++) sum += tb.short_tbl[k * 12 + i] * z[6 + 6 * w + i];\n"
"                    out[s * 18 + k * 3 + w] = sum;\n"
"                }\n"
"            }\n"
"        }\n"
"        for (uint i = max_short; i < 576u; i++) out[i] = 0.0f;\n"
"        return;\n"
"    }\n"
"    uint active_sb = min((max_long + 17u) / 18u + 1u, 32u);\n"
"    constant float *w = tb.shape + uint(blk) * 36u;\n"
"    for (uint s = 0; s < active_sb; s++) {\n"
"        device const float *a = before + s * 18;\n"
"        device const float *b = now + s * 18;\n"
"        float t[18];\n"
"        for (int i = 0; i < 9; i++) {\n"
"            t[i] = -w[27 + i] * b[9 + i] - w[26 - i] * b[8 - i];\n"
"            t[9 + i] = w[i] * a[i] - w[17 - i] * a[17 - i];\n"
"        }\n"
"        float zr[9], zi[9];\n"
"        for (int m = 0; m < 9; m++) {\n"
"            float u = t[2 * m], v = t[17 - 2 * m];\n"
"            float c = tb.pre18[2 * m], sn = tb.pre18[2 * m + 1];\n"
"            zr[m] = u * c + v * sn;\n"
"            zi[m] = u * sn - v * c;\n"
"        }\n"
"        float a0r,a0i,a1r,a1i,a2r,a2i, b0r,b0i,b1r,b1i,b2r,b2i, c0r,c0i,c1r,c1i,c2r,c2i;\n"
"        dft3(zr[0],zi[0], zr[3],zi[3], zr[6],zi[6], a0r,a0i, a1r,a1i, a2r,a2i);\n"
"        dft3(zr[1],zi[1], zr[4],zi[4], zr[7],zi[7], b0r,b0i, b1r,b1i, b2r,b2i);\n"
"        dft3(zr[2],zi[2], zr[5],zi[5], zr[8],zi[8], c0r,c0i, c1r,c1i, c2r,c2i);\n"
"        float tr, ti;\n"
"        tr = b1r*tb.w9[0] - b1i*tb.w9[1]; ti = b1r*tb.w9[1] + b1i*tb.w9[0]; b1r = tr; b1i = ti;\n"
"        tr = b2r*tb.w9[2] - b2i*tb.w9[3]; ti = b2r*tb.w9[3] + b2i*tb.w9[2]; b2r = tr; b2i = ti;\n"
"        tr = c1r*tb.w9[4] - c1i*tb.w9[5]; ti = c1r*tb.w9[5] + c1i*tb.w9[4]; c1r = tr; c1i = ti;\n"
"        tr = c2r*tb.w9[6] - c2i*tb.w9[7]; ti = c2r*tb.w9[7] + c2i*tb.w9[6]; c2r = tr; c2i = ti;\n"
"        float wr[9], wi[9];\n"
"        dft3(a0r,a0i, b0r,b0i, c0r,c0i, wr[0],wi[0], wr[3],wi[3], wr[6],wi[6]);\n"
"        dft3(a1r,a1i, b1r,b1i, c1r,c1i, wr[1],wi[1], wr[4],wi[4], wr[7],wi[7]);\n"
"        dft3(a2r,a2i, b2r,b2i, c2r,c2i, wr[2],wi[2], wr[5],wi[5], wr[8],wi[8]);\n"
"        device float *dst = out + s * 18;\n"
"        dst[0] = wr[0]; dst[17] = wi[0];\n"
"        for (int r = 1; r < 9; r++) {\n"
"            float c = tb.post18[2 * r], sn = tb.post18[2 * r + 1];\n"
"            dst[2 * r] = wr[r] * c - wi[r] * sn;\n"
"            dst[17 - 2 * r] = wr[r] * sn + wi[r] * c;\n"
"        }\n"
"    }\n"
"    for (uint i = active_sb * 18u; i < 576u; i++) out[i] = 0.0f;\n"
"    for (uint s = 1; s < active_sb; s++) {\n"
"        for (int i = 0; i < 8; i++) {\n"
"            float cs = tb.alias[2 * i], ca = tb.alias[2 * i + 1];\n"
"            float d = out[18 * s - 1 - i], u = out[18 * s + i];\n"
"            out[18 * s + i] = u * cs + d * ca;\n"
"            out[18 * s - 1 - i] = d * cs - u * ca;\n"
"        }\n"
"    }\n"
"    for (uint i = max_long; i < 576u; i++) out[i] = 0.0f;\n"
"}\n"
"\n"
"// --- 4. Batched root + exact multi-book quantizer curve evaluation + VBR search & quantize ---\n"
"struct BandTask {\n"
"    uint  gr_idx, start, len;\n"
"    int   e_start;\n"
"    uint  n_steps, out_off;\n"
"    float peak_root, d_empty;\n"
"    float w_noise, w_energy, w_loss, w_scale, w_matter, w_power, round;\n"
"    uint  _pad;\n"
"};\n"
"\n"
"struct VbrGrTask {\n"
"    uint  gr_idx;\n"
"    float price, up;\n"
"    int   top;\n"
"    uint  edges[23];\n"
"    float spare_band;\n"
"    int   zero[22];\n"
"    float d_empty[22];\n"
"    float r_empty[22];\n"
"    float energy[22];\n"
"    uint  hi[22];\n"
"    uint  out_off[22];\n"
"    uint  n_steps[22];\n"
"};\n"
"\n"
"struct VbrGrOut {\n"
"    ushort ix[576];\n"
"    float  band_noise[22];\n"
"    float  band_left[22];\n"
"    float  band_step[22];\n"
"    float  d_empty[22];\n"
"    ushort band_max[22];\n"
"    uchar  sf[21];\n"
"    uchar  cand_mask[21];\n"
"    uchar  gain, scale, preflag, compress;\n"
"    uchar  _pad[2];\n"
"};\n"
"\n"
"struct CbrGrTask {\n"
"    uint  lowest;\n"
"    float floor;\n"
"    uint  _p0, _p1;\n"
"    float d_empty[22];\n"
"    float r_empty[22];\n"
"    float width[22];\n"
"    uint  hi[22];\n"
"    uint  out_off[22];\n"
"    uint  n_steps[22];\n"
"};\n"
"\n"
"struct PolishTask {\n"
"    uint  shift, empty_mask;\n"
"    float price, up;\n"
"    uint  edges[23];\n"
"    int   cur_exp[22];\n"
"    float best_j[22];\n"
"    float d_empty[22];\n"
"    float energy[22];\n"
"    float w_noise[22];\n"
"    float w_energy[22];\n"
"    float w_loss[22];\n"
"    float w_scale[22];\n"
"    float w_matter[22];\n"
"    float w_power[22];\n"
"    uchar sf[21];\n"
"    uchar cand_mask[21];\n"
"    uchar table[22];\n"
"};\n"
"\n"
"struct PolishOut {\n"
"    ushort ix[576];\n"
"    float  d_band[22];\n"
"    uint   changed_mask;\n"
"    uchar  sf[21];\n"
"    uchar  _pad[3];\n"
"};\n"
"\n"
"constant uchar kHBOOK[32] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,16,16,16,16,16,16,16,17,17,17,17,17,17,17,17};\n"
"constant uchar kHSIDE[32] = {0,2,3,3,0,4,4,6,6,6,8,8,8,16,0,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16,16};\n"
"\n"
"constant uchar kA[14] = {16, 16, 17, 18, 19, 20, 20, 21, 21, 22, 22, 23, 23, 23};\n"
"constant uchar kB[14] = {24, 24, 24, 24, 24, 25, 26, 27, 28, 29, 30, 30, 31, 31};\n"
"constant uchar kLIN[32] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,2,3,4,6,8,10,13,4,5,6,7,8,9,11,13};\n"
"constant uchar kQL0[16] = {1,4,4,5,4,6,5,6,4,5,5,6,5,6,6,6};\n"
"constant uchar kQL1[16] = {4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4};\n"
"constant uchar kSLEN0[16] = {0,0,0,0,3,1,1,1,2,2,2,3,3,3,4,4};\n"
"constant uchar kSLEN1[16] = {0,1,2,3,0,1,2,3,1,2,3,1,2,3,2,3};\n"
"constant uchar kPRETAB[22] = {0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,2,2,3,3,3,2,0};\n"
"\n"
"inline uint best_from_sums_gpu(ulong w0, ulong w1, ulong w2, ulong w3, uint m) {\n"
"    if (m == 0) return 0;\n"
"    if (m == 1) {\n"
"        uint bc = uint(w0 & 0xfffful);\n"
"        bc = min(bc, uint((w0 >> 16) & 0xfffful));\n"
"        bc = min(bc, uint((w0 >> 32) & 0xfffful));\n"
"        bc = min(bc, uint(w0 >> 48));\n"
"        bc = min(bc, uint(w1 & 0xfffful));\n"
"        return bc;\n"
"    }\n"
"    if (m == 2) {\n"
"        uint bc = uint((w0 >> 16) & 0xfffful);\n"
"        bc = min(bc, uint((w0 >> 32) & 0xfffful));\n"
"        bc = min(bc, uint(w0 >> 48));\n"
"        bc = min(bc, uint(w1 & 0xfffful));\n"
"        return bc;\n"
"    }\n"
"    if (m == 3) {\n"
"        uint bc = uint(w0 >> 48);\n"
"        bc = min(bc, uint(w1 & 0xfffful));\n"
"        bc = min(bc, uint((w1 >> 16) & 0xfffful));\n"
"        bc = min(bc, uint((w1 >> 32) & 0xfffful));\n"
"        bc = min(bc, uint(w1 >> 48));\n"
"        return bc;\n"
"    }\n"
"    if (m <= 5) {\n"
"        uint bc = uint((w1 >> 16) & 0xfffful);\n"
"        bc = min(bc, uint((w1 >> 32) & 0xfffful));\n"
"        bc = min(bc, uint(w1 >> 48));\n"
"        bc = min(bc, uint(w2 & 0xfffful));\n"
"        bc = min(bc, uint((w2 >> 16) & 0xfffful));\n"
"        bc = min(bc, uint((w2 >> 32) & 0xfffful));\n"
"        return bc;\n"
"    }\n"
"    if (m <= 7) {\n"
"        uint bc = uint(w2 & 0xfffful);\n"
"        bc = min(bc, uint((w2 >> 16) & 0xfffful));\n"
"        bc = min(bc, uint((w2 >> 32) & 0xfffful));\n"
"        bc = min(bc, uint(w2 >> 48));\n"
"        bc = min(bc, uint(w3 & 0xfffful));\n"
"        return bc;\n"
"    }\n"
"    if (m <= 15) {\n"
"        uint bc = uint(w2 >> 48);\n"
"        bc = min(bc, uint(w3 & 0xfffful));\n"
"        uint esc = uint(w3 >> 48);\n"
"        bc = min(bc, uint((w3 >> 16) & 0xfffful) + esc);\n"
"        bc = min(bc, uint((w3 >> 32) & 0xfffful) + 4u * esc);\n"
"        return bc;\n"
"    }\n"
"    uint bits = min(16u - clz(ushort(m - 15u)), 13u);\n"
"    uint esc = uint(w3 >> 48);\n"
"    uint c16 = uint((w3 >> 16) & 0xfffful) + uint(kLIN[kA[bits]]) * esc;\n"
"    uint c24 = uint((w3 >> 32) & 0xfffful) + uint(kLIN[kB[bits]]) * esc;\n"
"    return min(c16, c24);\n"
"}\n"
"\n"
"kernel void compute_roots_k(\n"
"    device const float *abs_x [[buffer(0)]],\n"
"    device float *root [[buffer(1)]],\n"
"    constant uint &total [[buffer(2)]],\n"
"    uint id [[thread_position_in_grid]]\n"
") {\n"
"    if (id >= total) return;\n"
"    float a = sqrt(abs_x[id]);\n"
"    root[id] = a * sqrt(a);\n"
"}\n"
"\n"
"kernel void eval_curves_gpu(\n"
"    device const float *abs_x [[buffer(0)]],\n"
"    device const float *root  [[buffer(1)]],\n"
"    device const BandTask *tasks [[buffer(2)]],\n"
"    device const float *pow43 [[buffer(3)]],\n"
"    device const float *step_tbl [[buffer(4)]],\n"
"    device const float *inv_tbl [[buffer(5)]],\n"
"    device const ulong *pack_w [[buffer(6)]],\n"
"    device float2 *out_dr [[buffer(7)]],\n"
"    constant uint &n_tasks [[buffer(8)]],\n"
"    constant uint &max_steps [[buffer(9)]],\n"
"    uint2 gid [[thread_position_in_grid]]\n"
") {\n"
"    uint s = gid.x;\n"
"    uint t_idx = gid.y;\n"
"    if (t_idx >= n_tasks) return;\n"
"    BandTask tk = tasks[t_idx];\n"
"    if (s >= tk.n_steps) return;\n"
"    int e = tk.e_start - int(s);\n"
"    if (e < -210) {\n"
"        out_dr[tk.out_off + s] = float2(-1.0f, 0.0f);\n"
"        return;\n"
"    }\n"
"    uint eidx = uint(e + 256);\n"
"    float step = step_tbl[eidx];\n"
"    float inv = inv_tbl[eidx];\n"
"    int max_est = int(tk.peak_root * inv + tk.round);\n"
"    if (max_est > 8206) {\n"
"        out_dr[tk.out_off + s] = float2(-1.0f, 0.0f);\n"
"        return;\n"
"    }\n"
"    if (max_est == 0) {\n"
"        out_dr[tk.out_off + s] = float2(tk.d_empty, float(tk.len / 4));\n"
"        return;\n"
"    }\n"
"    uint base = tk.gr_idx * 576u + tk.start;\n"
"    float noise = 0.0f, left = 0.0f;\n"
"    uint r_bits = 0;\n"
"    if (max_est == 1) {\n"
"        device const ulong *w0 = pack_w;\n"
"        device const ulong *w1 = pack_w + 256;\n"
"        ulong s0 = 0, s1 = 0;\n"
"        uint q0 = 0, q1 = 0;\n"
"        bool quad_ok = (tk.len % 4) == 0;\n"
"        uint i = 0;\n"
"        for (; i + 4 <= tk.len; i += 4) {\n"
"            uint c0 = uint(root[base+i] * inv + tk.round);\n"
"            uint c1 = uint(root[base+i+1] * inv + tk.round);\n"
"            uint c2 = uint(root[base+i+2] * inv + tk.round);\n"
"            uint c3 = uint(root[base+i+3] * inv + tk.round);\n"
"            float y0 = c0 ? step : 0.0f; float y1 = c1 ? step : 0.0f;\n"
"            float y2 = c2 ? step : 0.0f; float y3 = c3 ? step : 0.0f;\n"
"            float d0 = abs_x[base+i] - y0; float d1 = abs_x[base+i+1] - y1;\n"
"            float d2 = abs_x[base+i+2] - y2; float d3 = abs_x[base+i+3] - y3;\n"
"            noise += (d0*d0 + d1*d1) + (d2*d2 + d3*d3);\n"
"            left  += (y0*y0 + y1*y1) + (y2*y2 + y3*y3);\n"
"            uint p0 = (c0 << 4) | c1; uint p1 = (c2 << 4) | c3;\n"
"            s0 += w0[p0] + w0[p1]; s1 += w1[p0] + w1[p1];\n"
"            if (quad_ok) {\n"
"                uint qi = (c0 << 3) | (c1 << 2) | (c2 << 1) | c3;\n"
"                uint ones = popcount(qi);\n"
"                q0 += uint(kQL0[qi]) + ones;\n"
"                q1 += uint(kQL1[qi]) + ones;\n"
"            }\n"
"        }\n"
"        if (i + 2 <= tk.len) {\n"
"            uint c0 = uint(root[base+i] * inv + tk.round);\n"
"            uint c1 = uint(root[base+i+1] * inv + tk.round);\n"
"            float y0 = c0 ? step : 0.0f; float y1 = c1 ? step : 0.0f;\n"
"            float d0 = abs_x[base+i] - y0; float d1 = abs_x[base+i+1] - y1;\n"
"            noise += d0*d0 + d1*d1; left += y0*y0 + y1*y1;\n"
"            uint p0 = (c0 << 4) | c1;\n"
"            s0 += w0[p0]; s1 += w1[p0];\n"
"        }\n"
"        r_bits = best_from_sums_gpu(s0, s1, 0, 0, 1);\n"
"        if (quad_ok) r_bits = min(r_bits, min(q0, q1));\n"
"    } else if (max_est <= 15) {\n"
"        uint off0 = (max_est <= 3) ? 0u : ((max_est <= 5) ? 256u : 512u);\n"
"        device const ulong *t0 = pack_w + off0;\n"
"        device const ulong *t1 = pack_w + off0 + 256u;\n"
"        ulong s0 = 0, s1 = 0;\n"
"        for (uint i = 0; i < tk.len; i += 2) {\n"
"            uint c0 = uint(root[base+i] * inv + tk.round) & 15u;\n"
"            uint c1 = uint(root[base+i+1] * inv + tk.round) & 15u;\n"
"            float y0 = pow43[c0] * step; float y1 = pow43[c1] * step;\n"
"            float d0 = abs_x[base+i] - y0; float d1 = abs_x[base+i+1] - y1;\n"
"            noise += d0*d0 + d1*d1; left += y0*y0 + y1*y1;\n"
"            uint p = (c0 << 4) | c1;\n"
"            s0 += t0[p]; s1 += t1[p];\n"
"        }\n"
"        if (max_est <= 3) r_bits = best_from_sums_gpu(s0, s1, 0, 0, uint(max_est));\n"
"        else if (max_est <= 5) r_bits = best_from_sums_gpu(0, s0, s1, 0, uint(max_est));\n"
"        else r_bits = best_from_sums_gpu(0, 0, s0, s1, uint(max_est));\n"
"    } else {\n"
"        device const ulong *t3 = pack_w + 768u;\n"
"        ulong s3 = 0;\n"
"        for (uint i = 0; i < tk.len; i += 2) {\n"
"            uint c0 = uint(root[base+i] * inv + tk.round) & 16383u;\n"
"            uint c1 = uint(root[base+i+1] * inv + tk.round) & 16383u;\n"
"            float y0 = pow43[c0] * step; float y1 = pow43[c1] * step;\n"
"            float d0 = abs_x[base+i] - y0; float d1 = abs_x[base+i+1] - y1;\n"
"            noise += d0*d0 + d1*d1; left += y0*y0 + y1*y1;\n"
"            uint p = (min(c0, 15u) << 4) | min(c1, 15u);\n"
"            s3 += t3[p];\n"
"        }\n"
"        r_bits = best_from_sums_gpu(0, 0, 0, s3, uint(max_est));\n"
"    }\n"
"    float lost = (tk.w_energy == 0.0f) ? 0.0f : max(1.0f - left * tk.w_energy, 0.0f);\n"
"    float nv = max(noise * tk.w_noise, 1e-37f);\n"
"    float npow = (tk.w_power == 1.0f) ? nv : exp2(tk.w_power * log2(nv));\n"
"    float dist = tk.w_scale * (tk.w_matter * npow + tk.w_loss * (lost * lost));\n"
"    out_dr[tk.out_off + s] = float2(dist, float(r_bits));\n"
"}\n"
"\n"
"kernel void vbr_search_quant_k(\n"
"    device const float *abs_x [[buffer(0)]],\n"
"    device const float *root  [[buffer(1)]],\n"
"    device const float2 *out_dr [[buffer(2)]],\n"
"    device const VbrGrTask *vtasks [[buffer(3)]],\n"
"    device const float *pow43 [[buffer(4)]],\n"
"    device const float *step_tbl [[buffer(5)]],\n"
"    device const float *inv_tbl [[buffer(6)]],\n"
"    device VbrGrOut *vout_arr [[buffer(7)]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint tid  [[thread_index_in_threadgroup]]\n"
") {\n"
"    threadgroup float cost[22][80];\n"
"    threadgroup float tg_best_cost[16];\n"
"    threadgroup uint  tg_best_pack[16];\n"
"    threadgroup uint  tg_win_pack;\n"
"\n"
"    device const VbrGrTask &vt = vtasks[tgid];\n"
"    device VbrGrOut &vo = vout_arr[tgid];\n"
"    float price = vt.price;\n"
"\n"
"    // Step 1: 1 thread per band (tid < 22) reads its curve and computes best_e\n"
"    int local_top_e = -210;\n"
"    int local_min_e = 45;\n"
"    float cd[24], cr[24];\n"
"    uint valid_ns = 0u;\n"
"    uint hi = 63u;\n"
"    uint first = 63u;\n"
"    int zero_b = -200;\n"
"    float d_empty_b = 0.0f, r_empty_b = 0.0f;\n"
"    float width_b = 0.0f;\n"
"    if (tid < 22u) {\n"
"        zero_b = vt.zero[tid];\n"
"        d_empty_b = vt.d_empty[tid];\n"
"        r_empty_b = vt.r_empty[tid];\n"
"        width_b = float(vt.edges[tid + 1u] - vt.edges[tid]);\n"
"        hi = vt.hi[tid];\n"
"        int best_i = 63;\n"
"        float best_j = d_empty_b + price * r_empty_b;\n"
"        if (hi < 63u) {\n"
"            uint off = vt.out_off[tid];\n"
"            uint ns = vt.n_steps[tid];\n"
"            for (uint s = 0; s < ns; s++) {\n"
"                float2 dr = out_dr[off + s];\n"
"                if (dr.x < 0.0f) break;\n"
"                cd[s] = dr.x;\n"
"                cr[s] = dr.y;\n"
"                valid_ns = s + 1u;\n"
"                int idx = int(hi - s);\n"
"                first = uint(idx);\n"
"                float j = dr.x + price * dr.y;\n"
"                if (j < best_j) { best_j = j; best_i = idx; }\n"
"            }\n"
"        }\n"
"        int be = zero_b - (63 - best_i);\n"
"        local_top_e = be;\n"
"        if (be < zero_b) local_min_e = be;\n"
"    }\n"
"    int top_e = simd_max(local_top_e);\n"
"    int min_coded_e = simd_min(local_min_e);\n"
"    int top_win = min(top_e + 4, vt.top);\n"
"    uint gains = uint(min(16, max(1, top_win + 210 + 1)));\n"
"    bool need_scale1 = (top_win - min_coded_e) > 24;\n"
"    uint cols_used = need_scale1 ? 80u : 48u;\n"
"\n"
"    // Fill threadgroup cost[b][0..cols_used]\n"
"    if (tid < 22u) {\n"
"        float slope = price * width_b * 0.1875f;\n"
"        float c_empty = d_empty_b + price * r_empty_b;\n"
"        float c_first = (valid_ns > 0u) ? (cd[valid_ns - 1u] + price * cr[valid_ns - 1u]) : c_empty;\n"
"        float span = (valid_ns > 0u && hi < 62u) ? float(63u - hi) : 1.0f;\n"
"        float dr_step = (valid_ns > 0u && hi < 62u) ? ((r_empty_b - cr[0]) / span) : 0.0f;\n"
"        float log_ratio = (valid_ns > 0u && hi < 62u) ? (log2(max(d_empty_b / max(cd[0], 1e-30f), 1e-30f)) / span) : 0.0f;\n"
"        for (uint idx = 0; idx < cols_used; idx++) {\n"
"            int e_idx = top_win - int(idx);\n"
"            float val;\n"
"            if (e_idx >= zero_b) {\n"
"                val = c_empty;\n"
"            } else {\n"
"                int k = 63 - (zero_b - e_idx);\n"
"                if (k >= int(first)) {\n"
"                    if (k == 63) {\n"
"                        val = c_empty;\n"
"                    } else if (k <= int(hi)) {\n"
"                        uint s = uint(int(hi) - k);\n"
"                        val = cd[s] + price * cr[s];\n"
"                    } else {\n"
"                        float t = float(k - int(hi));\n"
"                        float dv = cd[0] * exp2(t * log_ratio);\n"
"                        float rv = cr[0] + t * dr_step;\n"
"                        val = dv + price * rv;\n"
"                    }\n"
"                } else {\n"
"                    val = c_first + float(int(first) - k) * slope;\n"
"                }\n"
"            }\n"
"            cost[tid][idx] = val;\n"
"        }\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    // Step 2: long_config in parallel across threads at = tid < gains\n"
"    if (tid < 16u) {\n"
"        float my_best = 3.4e38f;\n"
"        uint  my_pack = 0u;\n"
"        if (tid < gains) {\n"
"            uint at = tid;\n"
"            uint max_scale = need_scale1 ? 2u : 1u;\n"
"            for (uint scale = 0; scale < max_scale; scale++) {\n"
"                uint shift = 2u << scale;\n"
"                float c21 = cost[21][at];\n"
"                float low0 = c21, low1 = c21, low2 = c21, low3 = c21, low4 = c21;\n"
"                for (uint b = 0; b < 11u; b++) {\n"
"                    float m = cost[b][at];\n"
"                    low0 += m;\n"
"                    m = min(m, cost[b][at + shift]);\n"
"                    low1 += m;\n"
"                    m = min(m, min(cost[b][at + 2u * shift], cost[b][at + 3u * shift]));\n"
"                    low2 += m;\n"
"                    for (uint sf = 4u; sf < 8u; sf++) m = min(m, cost[b][at + sf * shift]);\n"
"                    low3 += m;\n"
"                    for (uint sf = 8u; sf < 16u; sf++) m = min(m, cost[b][at + sf * shift]);\n"
"                    low4 += m;\n"
"                }\n"
"                float low[5] = { low0, low1 + price * 11.0f, low2 + price * 22.0f, low3 + price * 33.0f, low4 + price * 44.0f };\n"
"                float h0[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
"                float h1[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
"                for (uint b = 11u; b < 21u; b++) {\n"
"                    float m = cost[b][at];\n"
"                    h0[0] += m;\n"
"                    m = min(m, cost[b][at + shift]);\n"
"                    h0[1] += m;\n"
"                    m = min(m, min(cost[b][at + 2u * shift], cost[b][at + 3u * shift]));\n"
"                    h0[2] += m;\n"
"                    for (uint sf = 4u; sf < 8u; sf++) m = min(m, cost[b][at + sf * shift]);\n"
"                    h0[3] += m;\n"
"\n"
"                    uint po = at + uint(kPRETAB[b]) * shift;\n"
"                    float mp = cost[b][po];\n"
"                    h1[0] += mp;\n"
"                    mp = min(mp, cost[b][po + shift]);\n"
"                    h1[1] += mp;\n"
"                    mp = min(mp, min(cost[b][po + 2u * shift], cost[b][po + 3u * shift]));\n"
"                    h1[2] += mp;\n"
"                    for (uint sf = 4u; sf < 8u; sf++) mp = min(mp, cost[b][po + sf * shift]);\n"
"                    h1[3] += mp;\n"
"                }\n"
"                for (uint n = 1u; n < 4u; n++) {\n"
"                    float bits = price * float(n * 10u);\n"
"                    h0[n] += bits;\n"
"                    h1[n] += bits;\n"
"                }\n"
"                for (uint k = 0; k < 16u; k++) {\n"
"                    uint s0 = uint(kSLEN0[k]), s1 = uint(kSLEN1[k]);\n"
"                    float c0 = low[s0] + h0[s1];\n"
"                    if (c0 < my_best) { my_best = c0; my_pack = at | (scale << 5) | (0u << 6) | (k << 7); }\n"
"                    float c1 = low[s0] + h1[s1];\n"
"                    if (c1 < my_best) { my_best = c1; my_pack = at | (scale << 5) | (1u << 6) | (k << 7); }\n"
"                }\n"
"            }\n"
"        }\n"
"        tg_best_cost[tid] = my_best;\n"
"        tg_best_pack[tid] = my_pack;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid == 0u) {\n"
"        float best_c = 3.4e38f;\n"
"        uint  best_p = 0u;\n"
"        for (uint a = 0; a < gains; a++) {\n"
"            if (tg_best_cost[a] < best_c) { best_c = tg_best_cost[a]; best_p = tg_best_pack[a]; }\n"
"        }\n"
"        tg_win_pack = best_p;\n"
"        uint win_at = best_p & 31u;\n"
"        vo.gain     = uchar(top_win + 210 - int(win_at));\n"
"        vo.scale    = uchar((best_p >> 5) & 1u);\n"
"        vo.preflag  = uchar((best_p >> 6) & 1u);\n"
"        vo.compress = uchar((best_p >> 7) & 15u);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    // Step 3: 1 thread per band (tid < 22) picks sf[b] and quantizes all lines in band b\n"
"    if (tid < 22u) {\n"
"        uint wp = tg_win_pack;\n"
"        uint win_at       = wp & 31u;\n"
"        uint win_scale    = (wp >> 5) & 1u;\n"
"        uint win_pre      = (wp >> 6) & 1u;\n"
"        uint win_compress = (wp >> 7) & 15u;\n"
"        uint shift        = 2u << win_scale;\n"
"        uint sf_val = 0u;\n"
"        if (tid < 21u) {\n"
"            uint more = win_pre ? (uint(kPRETAB[tid]) * shift) : 0u;\n"
"            uint wbits = (tid >= 11u) ? uint(kSLEN1[win_compress]) : uint(kSLEN0[win_compress]);\n"
"            uint cnt = 1u << wbits;\n"
"            float bv = 3.4e38f;\n"
"            uint base_off = win_at + more;\n"
"            for (uint sf = 0; sf < cnt; sf++) {\n"
"                float v = cost[tid][base_off + sf * shift];\n"
"                if (v < bv) { bv = v; sf_val = sf; }\n"
"            }\n"
"            vo.sf[tid] = uchar(sf_val);\n"
"            int most = int(cnt) - 1;\n"
"            float cur_cost = cost[tid][base_off + sf_val * shift];\n"
"            float lim = cur_cost + price * vt.spare_band;\n"
"            uchar cmask = 0u;\n"
"            for (int u = 0; u < 2; u++) {\n"
"                int dir = (u == 0) ? -1 : 1;\n"
"                for (int by = 1; by <= 2; by++) {\n"
"                    int v = int(sf_val) + dir * by;\n"
"                    if (v < 0 || v > most) break;\n"
"                    int ecand = (top_win - int(win_at)) - int(shift) * (v + (win_pre ? int(kPRETAB[tid]) : 0));\n"
"                    if (ecand >= zero_b) {\n"
"                        if (dir < 0) break;\n"
"                        continue;\n"
"                    }\n"
"                    uint col = base_off + uint(v) * shift;\n"
"                    if (col < cols_used && cost[tid][col] <= lim) {\n"
"                        cmask |= uchar(1u << (u * 3 + (by - 1)));\n"
"                    } else if (by > 1) {\n"
"                        break;\n"
"                    }\n"
"                }\n"
"            }\n"
"            vo.cand_mask[tid] = cmask;\n"
"        }\n"
"        vo.d_empty[tid] = d_empty_b;\n"
"        int exp = (top_win - int(win_at)) - int(shift) * (int(sf_val) + (win_pre ? int(kPRETAB[tid]) : 0));\n"
"        uint start = vt.edges[tid];\n"
"        uint end   = vt.edges[tid + 1u];\n"
"        if (exp >= zero_b || vt.energy[tid] == 0.0f) {\n"
"            for (uint i = start; i < end; i++) vo.ix[i] = 0;\n"
"            vo.band_step[tid]  = 0.0f;\n"
"            vo.band_max[tid]   = 0;\n"
"            vo.band_noise[tid] = vt.energy[tid];\n"
"            vo.band_left[tid]  = 0.0f;\n"
"        } else {\n"
"            uint eidx = uint(max(exp + 256, 0));\n"
"            float step = step_tbl[eidx];\n"
"            float inv  = inv_tbl[eidx];\n"
"            float up   = vt.up;\n"
"            uint gr_base = vt.gr_idx * 576u;\n"
"            float noise = 0.0f, left = 0.0f;\n"
"            uint bmax = 0u;\n"
"            for (uint i = start; i < end; i++) {\n"
"                uint q = min(uint(root[gr_base + i] * inv + up), 8206u);\n"
"                vo.ix[i] = ushort(q);\n"
"                bmax = max(bmax, q);\n"
"                float y = pow43[q & 16383u] * step;\n"
"                float e = abs_x[gr_base + i] - y;\n"
"                noise += e * e;\n"
"                left  += y * y;\n"
"            }\n"
"            vo.band_step[tid]  = step;\n"
"            vo.band_max[tid]   = ushort(bmax);\n"
"            vo.band_noise[tid] = noise;\n"
"            vo.band_left[tid]  = left;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"inline void hull_push(threadgroup float2 *hull, thread uint &n, float2 p) {\n"
"    if (n > 0u && p.x >= hull[n - 1u].x) return;\n"
"    while (n > 0u && p.y <= hull[n - 1u].y) n--;\n"
"    while (n > 1u) {\n"
"        float2 a = hull[n - 2u], b = hull[n - 1u];\n"
"        if ((a.x - b.x) * (p.y - b.y) <= (b.x - p.x) * (b.y - a.y)) n--;\n"
"        else break;\n"
"    }\n"
"    hull[n++] = p;\n"
"}\n"
"\n"
"kernel void cbr_estimate_k(\n"
"    device const float2 *out_dr [[buffer(0)]],\n"
"    device const CbrGrTask *ctasks [[buffer(1)]],\n"
"    device const float *prices [[buffer(2)]],\n"
"    device float2 *out_est [[buffer(3)]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint tid  [[thread_index_in_threadgroup]]\n"
") {\n"
"    threadgroup float2 tg_hull[22][65];\n"
"    device const CbrGrTask &ct = ctasks[tgid];\n"
"    uint hn = 0u;\n"
"    if (tid < 22u) {\n"
"        threadgroup float2 *hull = tg_hull[tid];\n"
"        float de = ct.d_empty[tid];\n"
"        float re = ct.r_empty[tid];\n"
"        hull_push(hull, hn, float2(de, re));\n"
"        uint hi = ct.hi[tid];\n"
"        if (hi < 63u) {\n"
"            uint off = ct.out_off[tid];\n"
"            uint ns = ct.n_steps[tid];\n"
"            float2 first_dr = out_dr[off];\n"
"            if (first_dr.x >= 0.0f) {\n"
"                if (hi < 62u) {\n"
"                    float span = float(63u - hi);\n"
"                    float dr = (re - first_dr.y) / span;\n"
"                    float log_ratio = log2(max(de / max(first_dr.x, 1e-30f), 1e-30f)) / span;\n"
"                    for (int m = 62; m > int(hi); m--) {\n"
"                        float t = float(m - int(hi));\n"
"                        hull_push(hull, hn, float2(first_dr.x * exp2(t * log_ratio), first_dr.y + t * dr));\n"
"                    }\n"
"                }\n"
"                float floor_n = ct.floor * ct.width[tid];\n"
"                for (uint s = 0; s < ns; s++) {\n"
"                    float2 p = out_dr[off + s];\n"
"                    if (p.x < 0.0f) break;\n"
"                    hull_push(hull, hn, p);\n"
"                    if (p.x < floor_n) break;\n"
"                }\n"
"            }\n"
"        }\n"
"    }\n"
"    uint i = 0u;\n"
"    int lo = int(ct.lowest);\n"
"    for (int l = 41; l >= lo; l--) {\n"
"        float price = prices[l];\n"
"        float d_val = 0.0f, r_val = 0.0f;\n"
"        if (tid < 22u) {\n"
"            threadgroup float2 *hull = tg_hull[tid];\n"
"            while (i + 1u < hn && hull[i].x - hull[i + 1u].x > price * (hull[i + 1u].y - hull[i].y)) {\n"
"                i++;\n"
"            }\n"
"            d_val = hull[i].x;\n"
"            r_val = hull[i].y;\n"
"        }\n"
"        float sd = simd_sum(d_val);\n"
"        float sr = simd_sum(r_val);\n"
"        if (tid == 0u) {\n"
"            out_est[tgid * 42u + uint(l)] = float2(sd, sr);\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"inline bool can_code_gpu(uchar t, uint m) {\n"
"    if (m == 0u) return true;\n"
"    if (t == 0u) return false;\n"
"    if (t < 16u) return m < uint(kHSIDE[t]);\n"
"    return m < (15u + (1u << uint(kLIN[t])));\n"
"}\n"
"\n"
"inline uint2 best_table_from_sums_gpu(ulong w0, ulong w1, ulong w2, ulong w3, uint m) {\n"
"    if (m == 0u) return uint2(0u, 0u);\n"
"    if (m == 1u) {\n"
"        uint bt = 1u, bc = uint(w0 & 0xfffful), c;\n"
"        c = uint((w0 >> 16) & 0xfffful); if (c < bc) { bc = c; bt = 2u; }\n"
"        c = uint((w0 >> 32) & 0xfffful); if (c < bc) { bc = c; bt = 3u; }\n"
"        c = uint(w0 >> 48);              if (c < bc) { bc = c; bt = 5u; }\n"
"        c = uint(w1 & 0xfffful);         if (c < bc) { bc = c; bt = 6u; }\n"
"        return uint2(bt, bc);\n"
"    }\n"
"    if (m == 2u) {\n"
"        uint bt = 2u, bc = uint((w0 >> 16) & 0xfffful), c;\n"
"        c = uint((w0 >> 32) & 0xfffful); if (c < bc) { bc = c; bt = 3u; }\n"
"        c = uint(w0 >> 48);              if (c < bc) { bc = c; bt = 5u; }\n"
"        c = uint(w1 & 0xfffful);         if (c < bc) { bc = c; bt = 6u; }\n"
"        return uint2(bt, bc);\n"
"    }\n"
"    if (m == 3u) {\n"
"        uint bt = 5u, bc = uint(w0 >> 48), c;\n"
"        c = uint(w1 & 0xfffful);         if (c < bc) { bc = c; bt = 6u; }\n"
"        c = uint((w1 >> 16) & 0xfffful); if (c < bc) { bc = c; bt = 7u; }\n"
"        c = uint((w1 >> 32) & 0xfffful); if (c < bc) { bc = c; bt = 8u; }\n"
"        c = uint(w1 >> 48);              if (c < bc) { bc = c; bt = 9u; }\n"
"        return uint2(bt, bc);\n"
"    }\n"
"    if (m <= 5u) {\n"
"        uint bt = 7u, bc = uint((w1 >> 16) & 0xfffful), c;\n"
"        c = uint((w1 >> 32) & 0xfffful); if (c < bc) { bc = c; bt = 8u; }\n"
"        c = uint(w1 >> 48);              if (c < bc) { bc = c; bt = 9u; }\n"
"        c = uint(w2 & 0xfffful);         if (c < bc) { bc = c; bt = 10u; }\n"
"        c = uint((w2 >> 16) & 0xfffful); if (c < bc) { bc = c; bt = 11u; }\n"
"        c = uint((w2 >> 32) & 0xfffful); if (c < bc) { bc = c; bt = 12u; }\n"
"        return uint2(bt, bc);\n"
"    }\n"
"    if (m <= 7u) {\n"
"        uint bt = 10u, bc = uint(w2 & 0xfffful), c;\n"
"        c = uint((w2 >> 16) & 0xfffful); if (c < bc) { bc = c; bt = 11u; }\n"
"        c = uint((w2 >> 32) & 0xfffful); if (c < bc) { bc = c; bt = 12u; }\n"
"        c = uint(w2 >> 48);              if (c < bc) { bc = c; bt = 13u; }\n"
"        c = uint(w3 & 0xfffful);         if (c < bc) { bc = c; bt = 15u; }\n"
"        return uint2(bt, bc);\n"
"    }\n"
"    if (m <= 15u) {\n"
"        uint bt = 13u, bc = uint(w2 >> 48), c;\n"
"        c = uint(w3 & 0xfffful); if (c < bc) { bc = c; bt = 15u; }\n"
"        uint esc = uint(w3 >> 48);\n"
"        c = uint((w3 >> 16) & 0xfffful) + esc;      if (c < bc) { bc = c; bt = 16u; }\n"
"        c = uint((w3 >> 32) & 0xfffful) + 4u * esc; if (c < bc) { bc = c; bt = 24u; }\n"
"        return uint2(bt, bc);\n"
"    }\n"
"    uint bits = min(16u - clz(ushort(m - 15u)), 13u);\n"
"    uint t16 = uint(kA[bits]), t24 = uint(kB[bits]);\n"
"    uint esc = uint(w3 >> 48);\n"
"    uint c16 = uint((w3 >> 16) & 0xfffful) + uint(kLIN[t16]) * esc;\n"
"    uint c24 = uint((w3 >> 32) & 0xfffful) + uint(kLIN[t24]) * esc;\n"
"    return (c24 < c16) ? uint2(t24, c24) : uint2(t16, c16);\n"
"}\n"
"\n"
"inline uint2 best_table_slice_gpu(threadgroup const ushort *ix, uint len, uint m, device const ulong *pack_w) {\n"
"    if (m == 0u) return uint2(0u, 0u);\n"
"    if (m <= 3u) {\n"
"        ulong s0 = 0, s1 = 0;\n"
"        for (uint i = 0; i < len; i += 2) {\n"
"            uint p = (uint(ix[i]) << 4) | uint(ix[i + 1]);\n"
"            s0 += pack_w[p]; s1 += pack_w[256u + p];\n"
"        }\n"
"        return best_table_from_sums_gpu(s0, s1, 0, 0, m);\n"
"    }\n"
"    if (m <= 5u) {\n"
"        ulong s1 = 0, s2 = 0;\n"
"        for (uint i = 0; i < len; i += 2) {\n"
"            uint p = (uint(ix[i]) << 4) | uint(ix[i + 1]);\n"
"            s1 += pack_w[256u + p]; s2 += pack_w[512u + p];\n"
"        }\n"
"        return best_table_from_sums_gpu(0, s1, s2, 0, m);\n"
"    }\n"
"    if (m <= 15u) {\n"
"        ulong s2 = 0, s3 = 0;\n"
"        for (uint i = 0; i < len; i += 2) {\n"
"            uint p = (uint(ix[i]) << 4) | uint(ix[i + 1]);\n"
"            s2 += pack_w[512u + p]; s3 += pack_w[768u + p];\n"
"        }\n"
"        return best_table_from_sums_gpu(0, 0, s2, s3, m);\n"
"    }\n"
"    ulong s3 = 0;\n"
"    for (uint i = 0; i < len; i += 2) {\n"
"        uint p = (min(uint(ix[i]), 15u) << 4) | min(uint(ix[i + 1]), 15u);\n"
"        s3 += pack_w[768u + p];\n"
"    }\n"
"    return best_table_from_sums_gpu(0, 0, 0, s3, m);\n"
"}\n"
"\n"
"inline uint bits_near_gpu(threadgroup const ushort *ix, uint len, uchar orig_t, uint m, device const uchar *len_sign, device const ulong *pack_w) {\n"
"    if (orig_t == 255u) {\n"
"        if (m <= 1u) {\n"
"            uint bits = 0u;\n"
"            for (uint at = 0; at < len; at += 4) {\n"
"                uint hi = min(at + 4u, len);\n"
"                uint qv = 0u;\n"
"                for (uint k = at; k < hi; k++) qv = (qv << 1) | uint(ix[k]);\n"
"                bits += uint(kQL0[qv]) + popcount(qv);\n"
"            }\n"
"            return bits;\n"
"        }\n"
"        return best_table_slice_gpu(ix, len, m, pack_w).y;\n"
"    }\n"
"    if (can_code_gpu(orig_t, m)) {\n"
"        if (orig_t == 0u) return 0u;\n"
"        device const uchar *ls = len_sign + uint(kHBOOK[orig_t]) * 256u;\n"
"        uint lin = (orig_t >= 16u) ? uint(kLIN[orig_t]) : 0u;\n"
"        uint bits = 0u;\n"
"        for (uint i = 0; i < len; i += 2) {\n"
"            uint a = uint(ix[i]), c = uint(ix[i + 1]);\n"
"            bits += uint(ls[(min(a, 15u) << 4) | min(c, 15u)]) + lin * (uint(a > 14u) + uint(c > 14u));\n"
"        }\n"
"        return bits;\n"
"    }\n"
"    return best_table_slice_gpu(ix, len, m, pack_w).y;\n"
"}\n"
"\n"
"kernel void gpu_polish_k(\n"
"    device const float *abs_x [[buffer(0)]],\n"
"    device const PolishTask *tasks [[buffer(1)]],\n"
"    device const float *pow43 [[buffer(2)]],\n"
"    device const float *step_tbl [[buffer(3)]],\n"
"    device const float *inv_tbl [[buffer(4)]],\n"
"    device const ulong *pack_w [[buffer(5)]],\n"
"    device const uchar *len_sign [[buffer(6)]],\n"
"    device PolishOut *out_arr [[buffer(7)]],\n"
"    uint tgid [[threadgroup_position_in_grid]],\n"
"    uint tid  [[thread_index_in_threadgroup]]\n"
") {\n"
"    threadgroup float  tg_rt[576];\n"
"    threadgroup ushort tg_spare[2304];\n"
"    threadgroup float  tg_cand_j[21][4];\n"
"    threadgroup float  tg_cand_db[21][4];\n"
"    device const PolishTask &tk = tasks[tgid];\n"
"    device PolishOut &po = out_arr[tgid];\n"
"    uint gr_off = tgid * 576u;\n"
"    for (uint i = tid; i < 576u; i += 96u) {\n"
"        float a = sqrt(abs_x[gr_off + i]);\n"
"        tg_rt[i] = a * sqrt(a);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid < 84u) {\n"
"        uint b = tid >> 2;\n"
"        uint cidx = tid & 3u;\n"
"        int u = int(cidx >> 1);\n"
"        int by = int((cidx & 1u) + 1u);\n"
"        uint bit = uint(u * 3 + (by - 1));\n"
"        if ((tk.cand_mask[b] & uchar(1u << bit)) == 0u) {\n"
"            tg_cand_j[b][cidx] = 3.4e38f;\n"
"        } else {\n"
"            int dir = (u == 0) ? -1 : 1;\n"
"            uint start = tk.edges[b];\n"
"            uint len = tk.edges[b + 1u] - start;\n"
"            float price = tk.price;\n"
"            uchar orig_t = tk.table[b];\n"
"            float w_noise  = tk.w_noise[b];\n"
"            float w_energy = tk.w_energy[b];\n"
"            float w_loss   = tk.w_loss[b];\n"
"            float w_scale  = tk.w_scale[b];\n"
"            float w_matter = tk.w_matter[b];\n"
"            float w_power  = tk.w_power[b];\n"
"            float up       = tk.up;\n"
"            uint  gr_base  = gr_off + start;\n"
"            threadgroup ushort *spare = tg_spare + cidx * 576u + start;\n"
"            threadgroup float  *rt    = tg_rt + start;\n"
"            int e = tk.cur_exp[b] - int(tk.shift) * (dir * by);\n"
"            uint eidx = uint(max(e + 256, 0));\n"
"            float step = step_tbl[eidx];\n"
"            float inv  = inv_tbl[eidx];\n"
"            float n0 = 0.0f, l0 = 0.0f;\n"
"            uint bmax = 0u;\n"
"            for (uint i = 0; i < len; i++) {\n"
"                uint q = min(uint(rt[i] * inv + up), 8206u);\n"
"                spare[i] = ushort(q);\n"
"                bmax = max(bmax, q);\n"
"                float y = pow43[q & 16383u] * step;\n"
"                float d = abs_x[gr_base + i] - y;\n"
"                n0 += d * d;\n"
"                l0 += y * y;\n"
"            }\n"
"            float st_n = n0, st_l = l0, ref_n = n0;\n"
"            float lost = max(1.0f - st_l * w_energy, 0.0f);\n"
"            float sl0 = w_scale * w_matter * w_noise * w_power * exp2((w_power - 1.0f) * log2(max(st_n * w_noise, 1e-37f)));\n"
"            float sl1 = w_scale * w_loss * 2.0f * lost * w_energy;\n"
"            uchar chosen_t;\n"
"            if (orig_t != 255u && can_code_gpu(orig_t, bmax)) {\n"
"                chosen_t = orig_t;\n"
"            } else if (orig_t == 255u && bmax <= 1u) {\n"
"                chosen_t = 255u;\n"
"            } else {\n"
"                chosen_t = uchar(best_table_slice_gpu(spare, len, bmax, pack_w).x);\n"
"            }\n"
"            bool used_fallback = false;\n"
"            uint total_bits = 0u;\n"
"            uint new_max = 0u;\n"
"            if (chosen_t != 255u && chosen_t > 0u) {\n"
"                device const uchar *ls = len_sign + uint(kHBOOK[chosen_t]) * 256u;\n"
"                uint lin = (chosen_t >= 16u) ? uint(kLIN[chosen_t]) : 0u;\n"
"                uint zp = uint(ls[0]);\n"
"                for (uint i = 0; i < len; i += 2) {\n"
"                    uint a = uint(spare[i]), c = uint(spare[i + 1]);\n"
"                    if ((a | c) == 0u) { total_bits += zp; continue; }\n"
"                    uint a15 = min(a, 15u), c15 = min(c, 15u);\n"
"                    uint ae1 = uint(a > 14u), ce1 = uint(c > 14u);\n"
"                    uint bits11 = uint(ls[(a15 << 4) | c15]) + lin * (ae1 + ce1);\n"
"                    if (a > 15u && c > 15u) {\n"
"                        total_bits += bits11; new_max = max(new_max, max(a, c)); continue;\n"
"                    }\n"
"                    uint bp = a, bq = c, bbits = bits11;\n"
"                    float pa1_n = 0.0f, pa1_l = 0.0f, pc1_n = 0.0f, pc1_l = 0.0f;\n"
"                    float bpa_n = 0.0f, bpa_l = 0.0f, bpc_n = 0.0f, bpc_l = 0.0f;\n"
"                    if (a > 0u && c > 0u) {\n"
"                        uint a0 = a - 1u, c0 = c - 1u;\n"
"                        uint a0_15 = min(a0, 15u), c0_15 = min(c0, 15u);\n"
"                        uint ae0 = uint(a0 > 14u), ce0 = uint(c0 > 14u);\n"
"                        uint bits00 = uint(ls[(a0_15 << 4) | c0_15]) + lin * (ae0 + ce0);\n"
"                        uint bits01 = uint(ls[(a0_15 << 4) | c15]) + lin * (ae0 + ce1);\n"
"                        uint bits10 = uint(ls[(a15 << 4) | c0_15]) + lin * (ae1 + ce0);\n"
"                        if (bits00 >= bits11 && bits01 >= bits11 && bits10 >= bits11) {\n"
"                            total_bits += bits11; new_max = max(new_max, max(a, c)); continue;\n"
"                        }\n"
"                        float ax0 = abs_x[gr_base + i], ax1 = abs_x[gr_base + i + 1u];\n"
"                        float ya1 = pow43[a & 16383u] * step; float ea1 = ax0 - ya1; pa1_n = ea1 * ea1; pa1_l = ya1 * ya1;\n"
"                        float yc1 = pow43[c & 16383u] * step; float ec1 = ax1 - yc1; pc1_n = ec1 * ec1; pc1_l = yc1 * yc1;\n"
"                        float ya0 = pow43[a0 & 16383u] * step; float ea0 = ax0 - ya0; float pa0_n = ea0 * ea0, pa0_l = ya0 * ya0;\n"
"                        float yc0 = pow43[c0 & 16383u] * step; float ec0 = ax1 - yc0; float pc0_n = ec0 * ec0, pc0_l = yc0 * yc0;\n"
"                        float ca1 = pa1_n * sl0 - pa1_l * sl1, cc1 = pc1_n * sl0 - pc1_l * sl1;\n"
"                        float ca0 = pa0_n * sl0 - pa0_l * sl1, cc0 = pc0_n * sl0 - pc0_l * sl1;\n"
"                        float j00 = ca0 + cc0 + price * float(bits00);\n"
"                        float j01 = ca0 + cc1 + price * float(bits01);\n"
"                        float j10 = ca1 + cc0 + price * float(bits10);\n"
"                        float j11 = ca1 + cc1 + price * float(bits11);\n"
"                        float bj = j00; bp = a0; bq = c0; bbits = bits00; bpa_n = pa0_n; bpa_l = pa0_l; bpc_n = pc0_n; bpc_l = pc0_l;\n"
"                        if (j01 < bj) { bj = j01; bp = a0; bq = c; bbits = bits01; bpa_n = pa0_n; bpa_l = pa0_l; bpc_n = pc1_n; bpc_l = pc1_l; }\n"
"                        if (j10 < bj) { bj = j10; bp = a; bq = c0; bbits = bits10; bpa_n = pa1_n; bpa_l = pa1_l; bpc_n = pc0_n; bpc_l = pc0_l; }\n"
"                        if (j11 < bj) { bp = a; bq = c; bbits = bits11; bpa_n = pa1_n; bpa_l = pa1_l; bpc_n = pc1_n; bpc_l = pc1_l; }\n"
"                    } else if (a > 0u) {\n"
"                        uint a0 = a - 1u;\n"
"                        uint bits0 = uint(ls[min(a0, 15u) << 4]) + lin * uint(a0 > 14u);\n"
"                        if (bits0 >= bits11) { total_bits += bits11; new_max = max(new_max, a); continue; }\n"
"                        float ax0 = abs_x[gr_base + i];\n"
"                        float ya1 = pow43[a & 16383u] * step; float ea1 = ax0 - ya1; pa1_n = ea1 * ea1; pa1_l = ya1 * ya1;\n"
"                        float ya0 = pow43[a0 & 16383u] * step; float ea0 = ax0 - ya0; float pa0_n = ea0 * ea0, pa0_l = ya0 * ya0;\n"
"                        if (pa1_n * sl0 - pa1_l * sl1 + price * float(bits11) < pa0_n * sl0 - pa0_l * sl1 + price * float(bits0)) {\n"
"                            bp = a; bq = 0u; bbits = bits11; bpa_n = pa1_n; bpa_l = pa1_l;\n"
"                        } else {\n"
"                            bp = a0; bq = 0u; bbits = bits0; bpa_n = pa0_n; bpa_l = pa0_l;\n"
"                        }\n"
"                    } else {\n"
"                        uint c0 = c - 1u;\n"
"                        uint bits0 = uint(ls[min(c0, 15u)]) + lin * uint(c0 > 14u);\n"
"                        if (bits0 >= bits11) { total_bits += bits11; new_max = max(new_max, c); continue; }\n"
"                        float ax1 = abs_x[gr_base + i + 1u];\n"
"                        float yc1 = pow43[c & 16383u] * step; float ec1 = ax1 - yc1; pc1_n = ec1 * ec1; pc1_l = yc1 * yc1;\n"
"                        float yc0 = pow43[c0 & 16383u] * step; float ec0 = ax1 - yc0; float pc0_n = ec0 * ec0, pc0_l = yc0 * yc0;\n"
"                        if (pc1_n * sl0 - pc1_l * sl1 + price * float(bits11) < pc0_n * sl0 - pc0_l * sl1 + price * float(bits0)) {\n"
"                            bp = 0u; bq = c; bbits = bits11; bpc_n = pc1_n; bpc_l = pc1_l;\n"
"                        } else {\n"
"                            bp = 0u; bq = c0; bbits = bits0; bpc_n = pc0_n; bpc_l = pc0_l;\n"
"                        }\n"
"                    }\n"
"                    total_bits += bbits;\n"
"                    new_max = max(new_max, max(bp, bq));\n"
"                    if (bp != a || bq != c) {\n"
"                        st_n = max(st_n + bpa_n - pa1_n, 0.0f); st_l = st_l + bpa_l - pa1_l;\n"
"                        st_n = max(st_n + bpc_n - pc1_n, 0.0f); st_l = st_l + bpc_l - pc1_l;\n"
"                        float l2 = max(1.0f - st_l * w_energy, 0.0f);\n"
"                        sl1 = w_scale * w_loss * 2.0f * l2 * w_energy;\n"
"                        if (w_power != 1.0f && fabs(st_n - ref_n) > 0.05f * ref_n) {\n"
"                            sl0 = w_scale * w_matter * w_noise * w_power * exp2((w_power - 1.0f) * log2(max(st_n * w_noise, 1e-37f)));\n"
"                            ref_n = st_n;\n"
"                        }\n"
"                        spare[i] = ushort(bp); spare[i + 1u] = ushort(bq);\n"
"                    }\n"
"                }\n"
"                if (new_max < bmax && orig_t != chosen_t) used_fallback = true;\n"
"            } else if (chosen_t == 255u) {\n"
"                for (uint at = 0; at < len; at += 4) {\n"
"                    uint hi = min(at + 4u, len);\n"
"                    uint qv = 0u;\n"
"                    for (uint k = at; k < hi; k++) qv |= uint(spare[k]) << (3u - (k - at));\n"
"                    if (qv == 0u) { total_bits += uint(kQL0[0]); continue; }\n"
"                    for (uint k = at; k < hi; k++) {\n"
"                        if (spare[k] == 0u) continue;\n"
"                        uint without = qv & ~(8u >> (k - at));\n"
"                        float saved = float(kQL0[qv]) + 1.0f - float(kQL0[without]);\n"
"                        float ax = abs_x[gr_base + k];\n"
"                        float z_n = ax * ax;\n"
"                        float e1 = ax - step;\n"
"                        float o_n = e1 * e1, o_l = step * step;\n"
"                        if ((z_n - o_n) * sl0 + o_l * sl1 < price * saved) {\n"
"                            spare[k] = 0u;\n"
"                            qv = without;\n"
"                            st_n = max(st_n + z_n - o_n, 0.0f); st_l = st_l - o_l;\n"
"                            float l2 = max(1.0f - st_l * w_energy, 0.0f);\n"
"                            sl1 = w_scale * w_loss * 2.0f * l2 * w_energy;\n"
"                            if (w_power != 1.0f && fabs(st_n - ref_n) > 0.05f * ref_n) {\n"
"                                sl0 = w_scale * w_matter * w_noise * w_power * exp2((w_power - 1.0f) * log2(max(st_n * w_noise, 1e-37f)));\n"
"                                ref_n = st_n;\n"
"                            }\n"
"                        }\n"
"                    }\n"
"                    uint qf = 0u;\n"
"                    for (uint k = at; k < hi; k++) qf = (qf << 1) | uint(spare[k]);\n"
"                    total_bits += uint(kQL0[qf]) + popcount(qf);\n"
"                }\n"
"            }\n"
"            uint final_bits = used_fallback ? bits_near_gpu(spare, len, orig_t, new_max, len_sign, pack_w) : total_bits;\n"
"            float fl_l = max(st_l, 0.0f);\n"
"            float fl_lost = (w_energy == 0.0f) ? 0.0f : max(1.0f - fl_l * w_energy, 0.0f);\n"
"            float nv = max(st_n * w_noise, 1e-37f);\n"
"            float npow = (w_power == 1.0f) ? nv : exp2(w_power * log2(nv));\n"
"            float dist = w_scale * (w_matter * npow + w_loss * (fl_lost * fl_lost));\n"
"            tg_cand_j[b][cidx]  = dist + price * float(final_bits);\n"
"            tg_cand_db[b][cidx] = dist;\n"
"        }\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (tid < 32u) {\n"
"        int win = -1;\n"
"        if (tid < 22u) {\n"
"            uint b = tid;\n"
"            uint start = tk.edges[b];\n"
"            uint end   = tk.edges[b + 1u];\n"
"            uint len   = end - start;\n"
"            float best = tk.best_j[b];\n"
"            float best_db = 0.0f;\n"
"            uchar orig_t = tk.table[b];\n"
"            if ((tk.empty_mask & (1u << b)) != 0u) {\n"
"                uint zbits;\n"
"                if (orig_t == 255u) {\n"
"                    zbits = (len + 3u) >> 2;\n"
"                } else if (orig_t == 0u) {\n"
"                    zbits = 0u;\n"
"                } else {\n"
"                    zbits = (len >> 1) * uint(len_sign[uint(kHBOOK[orig_t]) * 256u]);\n"
"                }\n"
"                float j_empty = tk.d_empty[b] + tk.price * float(zbits);\n"
"                if (j_empty < best) {\n"
"                    best = j_empty;\n"
"                    best_db = tk.d_empty[b];\n"
"                    win = -2;\n"
"                }\n"
"            }\n"
"            if (b < 21u && tk.cand_mask[b] != 0u) {\n"
"                for (uint cidx = 0; cidx < 4u; cidx++) {\n"
"                    float cj = tg_cand_j[b][cidx];\n"
"                    if (cj < best) {\n"
"                        best = cj;\n"
"                        best_db = tg_cand_db[b][cidx];\n"
"                        win = int(cidx);\n"
"                    }\n"
"                }\n"
"            }\n"
"            if (win != -1) {\n"
"                if (win == -2) {\n"
"                    for (uint i = start; i < end; i++) po.ix[i] = 0u;\n"
"                    if (b < 21u) po.sf[b] = tk.sf[b];\n"
"                } else {\n"
"                    threadgroup ushort *src = tg_spare + uint(win) * 576u + start;\n"
"                    for (uint i = 0; i < len; i++) po.ix[start + i] = src[i];\n"
"                    int dir = ((win >> 1) == 0) ? -1 : 1;\n"
"                    int by  = (win & 1) + 1;\n"
"                    po.sf[b] = uchar(int(tk.sf[b]) + dir * by);\n"
"                }\n"
"                po.d_band[b] = best_db;\n"
"            }\n"
"        }\n"
"        uint mask = simd_sum((win != -1 && tid < 22u) ? (1u << tid) : 0u);\n"
"        if (tid == 0u) po.changed_mask = mask;\n"
"    }\n"
"}\n";

typedef struct {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> p_res_st, p_res_mo;
    id<MTLComputePipelineState> p_psy_masker_tg, p_psy_spread_bands;
    id<MTLComputePipelineState> p_subbands, p_mdct;
    id<MTLComputePipelineState> p_roots, p_eval, p_vbr_sq, p_cbr_est, p_polish;
    // Reusable shared buffers
    id<MTLBuffer> b_xl, b_xr, b_filt, b_ol, b_or;
    id<MTLBuffer> b_pw, b_sen, b_pmask, b_pen, b_pallowed, b_ploud_ch, b_ploud;
    id<MTLBuffer> b_pparts, b_pspread, b_pbands, b_pbparts, b_plw;
    id<MTLBuffer> b_pcm, b_sb, b_blks, b_lines, b_fbt;
    id<MTLBuffer> b_ax[2], b_rt[2], b_tasks[2], b_out[2], b_vtasks[2], b_vout[2];
    id<MTLBuffer> b_ctasks[2], b_cprices[2], b_cest[2];
    id<MTLBuffer> b_pax[2], b_ptasks[2], b_pout[2];
    id<MTLBuffer> b_pow43, b_step, b_inv, b_packw, b_lensign;
    bool tables_uploaded;
    bool lensign_uploaded;
} MetalCtx;

static MetalCtx g_mtl;
static bool g_mtl_ok = false;

static id<MTLBuffer> ensure_buf(id<MTLDevice> dev, id<MTLBuffer> __strong *slot, size_t bytes) {
    if (bytes < 4096) bytes = 4096;
    if (*slot == nil || [*slot length] < bytes) {
        size_t alloc = bytes + (bytes >> 2);
        *slot = [dev newBufferWithLength:alloc options:MTLResourceStorageModeShared];
    }
    return *slot;
}

static bool ensure_metal(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (!dev) return;
            id<MTLCommandQueue> queue = [dev newCommandQueue];
            if (!queue) return;
            NSError *err = nil;
            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
            if ([opts respondsToSelector:@selector(setMathMode:)]) {
                ((void (*)(id, SEL, NSInteger))objc_msgSend)(opts, @selector(setMathMode:), 0); // MTLMathModeSafe = 0
            } else {
                #pragma clang diagnostic push
                #pragma clang diagnostic ignored "-Wdeprecated-declarations"
                opts.fastMathEnabled = NO;
                #pragma clang diagnostic pop
            }
            id<MTLLibrary> lib = [dev newLibraryWithSource:kMetalSource options:opts error:&err];
            if (!lib) return;
            g_mtl.p_res_st     = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"resample_stereo"] error:&err];
            g_mtl.p_res_mo     = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"resample_mono"] error:&err];
            g_mtl.p_psy_masker_tg    = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"psy_masker_tg_k"] error:&err];
            g_mtl.p_psy_spread_bands = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"psy_spread_bands_k"] error:&err];
            g_mtl.p_subbands   = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"subbands_k"] error:&err];
            g_mtl.p_mdct       = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mdct_k"] error:&err];
            g_mtl.p_roots      = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"compute_roots_k"] error:&err];
            g_mtl.p_eval       = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"eval_curves_gpu"] error:&err];
            g_mtl.p_vbr_sq     = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"vbr_search_quant_k"] error:&err];
            g_mtl.p_cbr_est    = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"cbr_estimate_k"] error:&err];
            g_mtl.p_polish     = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gpu_polish_k"] error:&err];
            if (!g_mtl.p_res_st || !g_mtl.p_res_mo || !g_mtl.p_psy_masker_tg || !g_mtl.p_psy_spread_bands ||
                !g_mtl.p_subbands || !g_mtl.p_mdct || !g_mtl.p_roots || !g_mtl.p_eval || !g_mtl.p_vbr_sq || !g_mtl.p_cbr_est || !g_mtl.p_polish) return;
            g_mtl.dev = dev;
            g_mtl.queue = queue;
            g_mtl_ok = true;
        }
    });
    return g_mtl_ok;
}

int32_t velvet_apple_resample_stereo(
    const float *xl, const float *xr, const float *filt,
    float *ol, float *or_,
    uint32_t in_len, uint32_t filt_len, uint32_t count,
    uint32_t given, uint32_t start, uint32_t up, uint32_t down, uint32_t taps
) {
    if (!ensure_metal()) return 0;
    @synchronized(g_mtl.queue) { @autoreleasepool {
        id<MTLBuffer> b_xl = ensure_buf(g_mtl.dev, &g_mtl.b_xl, (size_t)in_len * 4);
        id<MTLBuffer> b_xr = ensure_buf(g_mtl.dev, &g_mtl.b_xr, (size_t)in_len * 4);
        id<MTLBuffer> b_f  = ensure_buf(g_mtl.dev, &g_mtl.b_filt, (size_t)filt_len * 4);
        id<MTLBuffer> b_ol = ensure_buf(g_mtl.dev, &g_mtl.b_ol, (size_t)count * 4);
        id<MTLBuffer> b_or = ensure_buf(g_mtl.dev, &g_mtl.b_or, (size_t)count * 4);
        memcpy([b_xl contents], xl, (size_t)in_len * 4);
        memcpy([b_xr contents], xr, (size_t)in_len * 4);
        memcpy([b_f  contents], filt, (size_t)filt_len * 4);

        id<MTLCommandBuffer> cb = [g_mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:g_mtl.p_res_st];
        [ce setBuffer:b_xl offset:0 atIndex:0]; [ce setBuffer:b_xr offset:0 atIndex:1];
        [ce setBuffer:b_f  offset:0 atIndex:2]; [ce setBuffer:b_ol offset:0 atIndex:3];
        [ce setBuffer:b_or offset:0 atIndex:4];
        [ce setBytes:&count length:4 atIndex:5]; [ce setBytes:&given length:4 atIndex:6];
        [ce setBytes:&start length:4 atIndex:7]; [ce setBytes:&up    length:4 atIndex:8];
        [ce setBytes:&down  length:4 atIndex:9]; [ce setBytes:&taps  length:4 atIndex:10];
        [ce dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
        memcpy(ol,  [b_ol contents], (size_t)count * 4);
        memcpy(or_, [b_or contents], (size_t)count * 4);
    } }
    return 1;
}

int32_t velvet_apple_resample_mono(
    const float *x, const float *filt, float *o,
    uint32_t in_len, uint32_t filt_len, uint32_t count,
    uint32_t given, uint32_t start, uint32_t up, uint32_t down, uint32_t taps
) {
    if (!ensure_metal()) return 0;
    @synchronized(g_mtl.queue) { @autoreleasepool {
        id<MTLBuffer> b_x = ensure_buf(g_mtl.dev, &g_mtl.b_xl, (size_t)in_len * 4);
        id<MTLBuffer> b_f = ensure_buf(g_mtl.dev, &g_mtl.b_filt, (size_t)filt_len * 4);
        id<MTLBuffer> b_o = ensure_buf(g_mtl.dev, &g_mtl.b_ol, (size_t)count * 4);
        memcpy([b_x contents], x, (size_t)in_len * 4);
        memcpy([b_f contents], filt, (size_t)filt_len * 4);

        id<MTLCommandBuffer> cb = [g_mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:g_mtl.p_res_mo];
        [ce setBuffer:b_x offset:0 atIndex:0]; [ce setBuffer:b_f offset:0 atIndex:1];
        [ce setBuffer:b_o offset:0 atIndex:2];
        [ce setBytes:&count length:4 atIndex:3]; [ce setBytes:&given length:4 atIndex:4];
        [ce setBytes:&start length:4 atIndex:5]; [ce setBytes:&up    length:4 atIndex:6];
        [ce setBytes:&down  length:4 atIndex:7]; [ce setBytes:&taps  length:4 atIndex:8];
        [ce dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
        memcpy(o, [b_o contents], (size_t)count * 4);
    } }
    return 1;
}

// Zero-copy psy staging: Rust acquires shared MTLBuffer pointers, writes power & short_energy directly, then runs.
int32_t velvet_apple_psy_acquire(
    uint32_t rows,
    uint32_t short_en_len,
    float **out_pw,
    float **out_sen
) {
    if (!ensure_metal() || rows == 0) return 0;
    @autoreleasepool {
        id<MTLBuffer> b_pw  = ensure_buf(g_mtl.dev, &g_mtl.b_pw,  (size_t)rows * 1025 * 4);
        id<MTLBuffer> b_sen = ensure_buf(g_mtl.dev, &g_mtl.b_sen, (size_t)short_en_len * 4);
        *out_pw  = (float *)[b_pw contents];
        *out_sen = (float *)[b_sen contents];
    }
    return 1;
}

int32_t velvet_apple_psy_run(
    const PsyPartDesc *parts,
    const float *spread,
    const PsyBandDesc *bands,
    const PsyBandPart *bparts,
    uint32_t n_bparts,
    const float *loud_w,
    const PsyUniforms *u,
    const float **out_energy,
    const float **out_allowed,
    const float **out_loud
) {
    if (!ensure_metal() || u->n_granules == 0) return 0;
    @autoreleasepool {
        uint32_t rows = u->n_granules * u->active;
        size_t m_bytes = (size_t)rows * u->np * 4;
        size_t out_bytes = (size_t)rows * 22 * 4;
        id<MTLBuffer> b_pw     = g_mtl.b_pw;
        id<MTLBuffer> b_sen    = g_mtl.b_sen;
        id<MTLBuffer> b_pmask  = ensure_buf(g_mtl.dev, &g_mtl.b_pmask, m_bytes);
        id<MTLBuffer> b_pen    = ensure_buf(g_mtl.dev, &g_mtl.b_pen, out_bytes);
        id<MTLBuffer> b_pallowed   = ensure_buf(g_mtl.dev, &g_mtl.b_pallowed, out_bytes);
        id<MTLBuffer> b_plch   = ensure_buf(g_mtl.dev, &g_mtl.b_ploud_ch, (size_t)u->n_granules * 2 * 4);
        id<MTLBuffer> b_ploud  = ensure_buf(g_mtl.dev, &g_mtl.b_ploud, (size_t)u->n_granules * 4);
        id<MTLBuffer> b_parts  = ensure_buf(g_mtl.dev, &g_mtl.b_pparts, (size_t)u->np * sizeof(PsyPartDesc));
        id<MTLBuffer> b_spread = ensure_buf(g_mtl.dev, &g_mtl.b_pspread, (size_t)u->np * u->np * 4);
        id<MTLBuffer> b_bands  = ensure_buf(g_mtl.dev, &g_mtl.b_pbands, 22 * sizeof(PsyBandDesc));
        id<MTLBuffer> b_bparts = ensure_buf(g_mtl.dev, &g_mtl.b_pbparts, (size_t)n_bparts * sizeof(PsyBandPart));
        id<MTLBuffer> b_lw     = ensure_buf(g_mtl.dev, &g_mtl.b_plw, 1025 * 4);

        memcpy([b_parts contents], parts, (size_t)u->np * sizeof(PsyPartDesc));
        memcpy([b_spread contents], spread, (size_t)u->np * u->np * 4);
        memcpy([b_bands contents], bands, 22 * sizeof(PsyBandDesc));
        memcpy([b_bparts contents], bparts, (size_t)n_bparts * sizeof(PsyBandPart));
        memcpy([b_lw contents], loud_w, 1025 * 4);

        id<MTLCommandBuffer> cb = [g_mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];

        // Pass 1 (fused SRAM): log2(power) + masker + out_energy + loud_ch
        [ce setComputePipelineState:g_mtl.p_psy_masker_tg];
        [ce setBuffer:b_pw offset:0 atIndex:0];
        [ce setBuffer:b_parts offset:0 atIndex:1];
        [ce setBuffer:b_bands offset:0 atIndex:2];
        [ce setBuffer:b_lw offset:0 atIndex:3];
        [ce setBuffer:b_pmask offset:0 atIndex:4];
        [ce setBuffer:b_pen offset:0 atIndex:5];
        [ce setBuffer:b_plch offset:0 atIndex:6];
        [ce setBytes:u length:sizeof(PsyUniforms) atIndex:7];
        [ce dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // Pass 2 (fused SRAM): spread + pre-echo + stereo + to_bands + out_loud
        [ce setComputePipelineState:g_mtl.p_psy_spread_bands];
        [ce setBuffer:b_pmask offset:0 atIndex:0];
        [ce setBuffer:b_spread offset:0 atIndex:1];
        [ce setBuffer:b_sen offset:0 atIndex:2];
        [ce setBuffer:b_parts offset:0 atIndex:3];
        [ce setBuffer:b_bands offset:0 atIndex:4];
        [ce setBuffer:b_bparts offset:0 atIndex:5];
        [ce setBuffer:b_pen offset:0 atIndex:6];
        [ce setBuffer:b_plch offset:0 atIndex:7];
        [ce setBuffer:b_pallowed offset:0 atIndex:8];
        [ce setBuffer:b_ploud offset:0 atIndex:9];
        [ce setBytes:u length:sizeof(PsyUniforms) atIndex:10];
        [ce dispatchThreadgroups:MTLSizeMake(u->n_granules, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
        *out_energy   = (const float *)[b_pen contents];
        *out_allowed  = (const float *)[b_pallowed contents];
        *out_loud = (const float *)[b_ploud contents];
    }
    return 1;
}

// Async subbands + MDCT: commit early (overlapped with CPU FFTs), wait & read zero-copy later.
void *velvet_apple_subbands_mdct_begin(
    const float *pcm_ch0,
    const float *pcm_ch1,
    uint32_t pcm_stride,
    const FbTables *tb,
    const uint8_t *blocks,
    uint32_t n_gr,
    uint32_t n_out_gr,
    uint32_t channels,
    uint32_t max_long,
    uint32_t max_short
) {
    if (!ensure_metal() || n_out_gr == 0) return NULL;
    void *handle = NULL;
    @autoreleasepool {
        size_t pcm_bytes = (size_t)channels * pcm_stride * 4;
        size_t sb_bytes  = (size_t)channels * n_gr * 576 * 4;
        size_t out_bytes = (size_t)n_out_gr * channels * 576 * 4;
        id<MTLBuffer> b_pcm   = ensure_buf(g_mtl.dev, &g_mtl.b_pcm, pcm_bytes);
        id<MTLBuffer> b_sb    = ensure_buf(g_mtl.dev, &g_mtl.b_sb, sb_bytes);
        id<MTLBuffer> b_blks  = ensure_buf(g_mtl.dev, &g_mtl.b_blks, n_out_gr);
        id<MTLBuffer> b_lines = ensure_buf(g_mtl.dev, &g_mtl.b_lines, out_bytes);
        id<MTLBuffer> b_fbt   = ensure_buf(g_mtl.dev, &g_mtl.b_fbt, sizeof(FbTables));
        float *pcm_dst = (float *)[b_pcm contents];
        memcpy(pcm_dst, pcm_ch0, (size_t)pcm_stride * 4);
        if (channels == 2 && pcm_ch1 != NULL) {
            memcpy(pcm_dst + pcm_stride, pcm_ch1, (size_t)pcm_stride * 4);
        }
        memcpy([b_blks contents], blocks, n_out_gr);
        memcpy([b_fbt contents], tb, sizeof(FbTables));

        id<MTLCommandBuffer> cb = [g_mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];

        [ce setComputePipelineState:g_mtl.p_subbands];
        [ce setBuffer:b_pcm offset:0 atIndex:0];
        [ce setBuffer:b_fbt offset:0 atIndex:1];
        [ce setBuffer:b_sb  offset:0 atIndex:2];
        [ce setBytes:&n_gr length:4 atIndex:3];
        [ce setBytes:&channels length:4 atIndex:4];
        [ce setBytes:&pcm_stride length:4 atIndex:5];
        [ce dispatchThreads:MTLSizeMake(18, n_gr * channels, 1) threadsPerThreadgroup:MTLSizeMake(18, 14, 1)];

        [ce setComputePipelineState:g_mtl.p_mdct];
        [ce setBuffer:b_sb    offset:0 atIndex:0];
        [ce setBuffer:b_fbt   offset:0 atIndex:1];
        [ce setBuffer:b_blks  offset:0 atIndex:2];
        [ce setBuffer:b_lines offset:0 atIndex:3];
        [ce setBytes:&n_gr length:4 atIndex:4];
        [ce setBytes:&n_out_gr length:4 atIndex:5];
        [ce setBytes:&channels length:4 atIndex:6];
        [ce setBytes:&max_long length:4 atIndex:7];
        [ce setBytes:&max_short length:4 atIndex:8];
        [ce dispatchThreads:MTLSizeMake(n_out_gr * channels, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [ce endEncoding];
        [cb commit];
        handle = (__bridge_retained void *)cb;
    }
    return handle;
}

const float *velvet_apple_subbands_mdct_wait(void *handle) {
    if (!handle) return NULL;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)handle;
        [cb waitUntilCompleted];
        return (const float *)[g_mtl.b_lines contents];
    }
}

// Zero-copy double-buffered async eval_curves + VBR search/quantize + CBR convex-hull estimate
int32_t velvet_apple_eval_acquire(
    uint32_t slot,
    uint32_t n_granules,
    uint32_t n_tasks,
    uint32_t n_vbr,
    uint32_t n_cbr,
    float **out_ax,
    BandTask **out_tasks,
    VbrGrTask **out_vtasks,
    CbrGrTask **out_ctasks
) {
    if (!ensure_metal() || n_granules == 0 || slot >= 2) return 0;
    @autoreleasepool {
        size_t gr_bytes = (size_t)n_granules * 576 * 4;
        size_t tk_bytes = (size_t)(n_tasks ? n_tasks : 1) * sizeof(BandTask);
        size_t vt_bytes = (size_t)(n_vbr ? n_vbr : 1) * sizeof(VbrGrTask);
        size_t ct_bytes = (size_t)(n_cbr ? n_cbr : 1) * sizeof(CbrGrTask);
        id<MTLBuffer> b_ax = ensure_buf(g_mtl.dev, &g_mtl.b_ax[slot], gr_bytes);
        id<MTLBuffer> b_tk = ensure_buf(g_mtl.dev, &g_mtl.b_tasks[slot], tk_bytes);
        id<MTLBuffer> b_vt = ensure_buf(g_mtl.dev, &g_mtl.b_vtasks[slot], vt_bytes);
        id<MTLBuffer> b_ct = ensure_buf(g_mtl.dev, &g_mtl.b_ctasks[slot], ct_bytes);
        *out_ax     = (float *)[b_ax contents];
        *out_tasks  = (BandTask *)[b_tk contents];
        *out_vtasks = (VbrGrTask *)[b_vt contents];
        *out_ctasks = (CbrGrTask *)[b_ct contents];
    }
    return 1;
}

void *velvet_apple_eval_begin(
    uint32_t slot,
    uint32_t n_granules,
    uint32_t n_tasks,
    uint32_t max_steps,
    uint32_t total_out,
    uint32_t n_vbr,
    uint32_t n_cbr,
    const float *cbr_prices,
    const float *pow43,
    const float *step_tbl,
    const float *inv_tbl,
    const uint64_t *pack_w
) {
    if (!ensure_metal() || n_granules == 0 || slot >= 2) return NULL;
    void *handle = NULL;
    @autoreleasepool {
        @synchronized(g_mtl.queue) {
            if (!g_mtl.tables_uploaded) {
                g_mtl.b_pow43 = [g_mtl.dev newBufferWithBytes:pow43 length:(16384 * 4) options:MTLResourceStorageModeShared];
                g_mtl.b_step  = [g_mtl.dev newBufferWithBytes:step_tbl length:(512 * 4) options:MTLResourceStorageModeShared];
                g_mtl.b_inv   = [g_mtl.dev newBufferWithBytes:inv_tbl length:(512 * 4) options:MTLResourceStorageModeShared];
                g_mtl.b_packw = [g_mtl.dev newBufferWithBytes:pack_w length:(1024 * 8) options:MTLResourceStorageModeShared];
                g_mtl.tables_uploaded = true;
            }
        }
        uint32_t total_lines = n_granules * 576u;
        size_t gr_bytes = (size_t)total_lines * 4;
        size_t out_bytes = (size_t)(total_out ? total_out : 1) * 2 * 4;
        size_t vo_bytes = (size_t)(n_vbr ? n_vbr : 1) * sizeof(VbrGrOut);
        size_t ce_bytes = (size_t)(n_cbr ? n_cbr : 1) * 42 * 2 * 4;
        id<MTLBuffer> b_ax = g_mtl.b_ax[slot];
        id<MTLBuffer> b_tk = g_mtl.b_tasks[slot];
        id<MTLBuffer> b_vt = g_mtl.b_vtasks[slot];
        id<MTLBuffer> b_ct = g_mtl.b_ctasks[slot];
        id<MTLBuffer> b_rt = ensure_buf(g_mtl.dev, &g_mtl.b_rt[slot], gr_bytes);
        id<MTLBuffer> b_o  = ensure_buf(g_mtl.dev, &g_mtl.b_out[slot], out_bytes);
        id<MTLBuffer> b_vo = ensure_buf(g_mtl.dev, &g_mtl.b_vout[slot], vo_bytes);
        id<MTLBuffer> b_ce = ensure_buf(g_mtl.dev, &g_mtl.b_cest[slot], ce_bytes);
        id<MTLBuffer> b_cp = NULL;
        if (n_cbr > 0 && cbr_prices != NULL) {
            b_cp = ensure_buf(g_mtl.dev, &g_mtl.b_cprices[slot], 42 * 4);
            memcpy([b_cp contents], cbr_prices, 42 * 4);
        }

        id<MTLCommandBuffer> cb = [g_mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];

        // Pass 1: root = |x|^(3/4)
        [ce setComputePipelineState:g_mtl.p_roots];
        [ce setBuffer:b_ax offset:0 atIndex:0];
        [ce setBuffer:b_rt offset:0 atIndex:1];
        [ce setBytes:&total_lines length:4 atIndex:2];
        [ce dispatchThreads:MTLSizeMake(total_lines, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Pass 2: evaluate all band-steps in parallel
        if (n_tasks > 0 && max_steps > 0) {
            [ce setComputePipelineState:g_mtl.p_eval];
            [ce setBuffer:b_ax offset:0 atIndex:0];
            [ce setBuffer:b_rt offset:0 atIndex:1];
            [ce setBuffer:b_tk offset:0 atIndex:2];
            [ce setBuffer:g_mtl.b_pow43 offset:0 atIndex:3];
            [ce setBuffer:g_mtl.b_step  offset:0 atIndex:4];
            [ce setBuffer:g_mtl.b_inv   offset:0 atIndex:5];
            [ce setBuffer:g_mtl.b_packw offset:0 atIndex:6];
            [ce setBuffer:b_o  offset:0 atIndex:7];
            [ce setBytes:&n_tasks   length:4 atIndex:8];
            [ce setBytes:&max_steps length:4 atIndex:9];
            NSUInteger tg_x = max_steps < 32 ? max_steps : 32;
            NSUInteger tg_y = 256 / tg_x;
            if (tg_y == 0) tg_y = 1;
            [ce dispatchThreads:MTLSizeMake(max_steps, n_tasks, 1) threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, 1)];
        }

        // Pass 3A: fused VBR long search + quantize
        if (n_vbr > 0) {
            [ce setComputePipelineState:g_mtl.p_vbr_sq];
            [ce setBuffer:b_ax offset:0 atIndex:0];
            [ce setBuffer:b_rt offset:0 atIndex:1];
            [ce setBuffer:b_o  offset:0 atIndex:2];
            [ce setBuffer:b_vt offset:0 atIndex:3];
            [ce setBuffer:g_mtl.b_pow43 offset:0 atIndex:4];
            [ce setBuffer:g_mtl.b_step  offset:0 atIndex:5];
            [ce setBuffer:g_mtl.b_inv   offset:0 atIndex:6];
            [ce setBuffer:b_vo offset:0 atIndex:7];
            [ce dispatchThreadgroups:MTLSizeMake(n_vbr, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        // Pass 3B: fused CBR/ABR long convex-hull estimate across all prices
        if (n_cbr > 0 && b_cp != NULL) {
            [ce setComputePipelineState:g_mtl.p_cbr_est];
            [ce setBuffer:b_o  offset:0 atIndex:0];
            [ce setBuffer:b_ct offset:0 atIndex:1];
            [ce setBuffer:b_cp offset:0 atIndex:2];
            [ce setBuffer:b_ce offset:0 atIndex:3];
            [ce dispatchThreadgroups:MTLSizeMake(n_cbr, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        [ce endEncoding];
        [cb commit];
        handle = (__bridge_retained void *)cb;
    }
    return handle;
}

int32_t velvet_apple_eval_wait(
    uint32_t slot,
    void *handle,
    const float **out_root,
    const float **out_dr,
    const VbrGrOut **out_vbr,
    const float **out_cest
) {
    if (!handle || slot >= 2) return 0;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)handle;
        [cb waitUntilCompleted];
        if (out_root) *out_root = (const float *)[g_mtl.b_rt[slot] contents];
        if (out_dr)   *out_dr   = (const float *)[g_mtl.b_out[slot] contents];
        if (out_vbr)  *out_vbr  = (const VbrGrOut *)[g_mtl.b_vout[slot] contents];
        if (out_cest) *out_cest = (const float *)[g_mtl.b_cest[slot] contents];
    }
    return 1;
}

// Zero-copy double-buffered async GPU polish (84 parallel (band, cand) threads per granule)
int32_t velvet_apple_polish_acquire(
    uint32_t slot,
    uint32_t n_granules,
    float **out_ax,
    PolishTask **out_tasks
) {
    if (!ensure_metal() || n_granules == 0 || slot >= 2) return 0;
    @autoreleasepool {
        size_t gr_bytes = (size_t)n_granules * 576 * 4;
        size_t tk_bytes = (size_t)n_granules * sizeof(PolishTask);
        id<MTLBuffer> b_pax = ensure_buf(g_mtl.dev, &g_mtl.b_pax[slot], gr_bytes);
        id<MTLBuffer> b_ptk = ensure_buf(g_mtl.dev, &g_mtl.b_ptasks[slot], tk_bytes);
        *out_ax    = (float *)[b_pax contents];
        *out_tasks = (PolishTask *)[b_ptk contents];
    }
    return 1;
}

void *velvet_apple_polish_begin(
    uint32_t slot,
    uint32_t n_granules,
    const float *pow43,
    const float *step_tbl,
    const float *inv_tbl,
    const uint64_t *pack_w,
    const uint8_t *len_sign
) {
    if (!ensure_metal() || n_granules == 0 || slot >= 2) return NULL;
    void *handle = NULL;
    @autoreleasepool {
        @synchronized(g_mtl.queue) {
            if (!g_mtl.tables_uploaded) {
                g_mtl.b_pow43 = [g_mtl.dev newBufferWithBytes:pow43 length:(16384 * 4) options:MTLResourceStorageModeShared];
                g_mtl.b_step  = [g_mtl.dev newBufferWithBytes:step_tbl length:(512 * 4) options:MTLResourceStorageModeShared];
                g_mtl.b_inv   = [g_mtl.dev newBufferWithBytes:inv_tbl length:(512 * 4) options:MTLResourceStorageModeShared];
                g_mtl.b_packw = [g_mtl.dev newBufferWithBytes:pack_w length:(1024 * 8) options:MTLResourceStorageModeShared];
                g_mtl.tables_uploaded = true;
            }
            if (!g_mtl.lensign_uploaded) {
                g_mtl.b_lensign = [g_mtl.dev newBufferWithBytes:len_sign length:(18 * 256) options:MTLResourceStorageModeShared];
                g_mtl.lensign_uploaded = true;
            }
        }
        size_t out_bytes = (size_t)n_granules * sizeof(PolishOut);
        id<MTLBuffer> b_pax = g_mtl.b_pax[slot];
        id<MTLBuffer> b_ptk = g_mtl.b_ptasks[slot];
        id<MTLBuffer> b_po  = ensure_buf(g_mtl.dev, &g_mtl.b_pout[slot], out_bytes);

        id<MTLCommandBuffer> cb = [g_mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];

        // Single-pass 96-thread parallel (band, cand) polish in on-chip SRAM
        [ce setComputePipelineState:g_mtl.p_polish];
        [ce setBuffer:b_pax offset:0 atIndex:0];
        [ce setBuffer:b_ptk offset:0 atIndex:1];
        [ce setBuffer:g_mtl.b_pow43 offset:0 atIndex:2];
        [ce setBuffer:g_mtl.b_step  offset:0 atIndex:3];
        [ce setBuffer:g_mtl.b_inv   offset:0 atIndex:4];
        [ce setBuffer:g_mtl.b_packw offset:0 atIndex:5];
        [ce setBuffer:g_mtl.b_lensign offset:0 atIndex:6];
        [ce setBuffer:b_po  offset:0 atIndex:7];
        [ce dispatchThreadgroups:MTLSizeMake(n_granules, 1, 1) threadsPerThreadgroup:MTLSizeMake(96, 1, 1)];

        [ce endEncoding];
        [cb commit];
        handle = (__bridge_retained void *)cb;
    }
    return handle;
}

const PolishOut *velvet_apple_polish_wait(uint32_t slot, void *handle) {
    if (!handle || slot >= 2) return NULL;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)handle;
        [cb waitUntilCompleted];
        return (const PolishOut *)[g_mtl.b_pout[slot] contents];
    }
}
