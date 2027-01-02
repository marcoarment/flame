//! Polyphase filterbank, MDCT and alias reduction.

use crate::math::{cos, sin, sqrt64};
use crate::spectrum::fma;
use crate::tables::PROTOTYPE;
use alloc::vec::Vec;
use core::f64::consts::PI;

pub const LINES: usize = 576;
const SB: usize = 32;
const SLOTS: usize = 18;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Block {
    #[default]
    Long,
    Start,
    Short,
    Stop,
}

/// 4-wide SIMD lane helper (auto-vectorizes to NEON/SSE/WASM-SIMD without FMA fusion).
#[inline(always)]
fn add4(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

#[inline(always)]
fn sub4(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]
}

#[inline(always)]
fn mul4(a: [f32; 4], s: f32) -> [f32; 4] {
    [a[0] * s, a[1] * s, a[2] * s, a[3] * s]
}

#[inline(always)]
fn fma4(a: [f32; 4], s: f32, c: [f32; 4]) -> [f32; 4] {
    [fma(a[0], s, c[0]), fma(a[1], s, c[1]), fma(a[2], s, c[2]), fma(a[3], s, c[3])]
}

#[inline(always)]
fn cmul4(ar: [f32; 4], ai: [f32; 4], c: f32, s: f32) -> ([f32; 4], [f32; 4]) {
    let rr = [
        fma(ar[0], c, -(ai[0] * s)),
        fma(ar[1], c, -(ai[1] * s)),
        fma(ar[2], c, -(ai[2] * s)),
        fma(ar[3], c, -(ai[3] * s)),
    ];
    let ii = [
        fma(ar[0], s, ai[0] * c),
        fma(ar[1], s, ai[1] * c),
        fma(ar[2], s, ai[2] * c),
        fma(ar[3], s, ai[3] * c),
    ];
    (rr, ii)
}

type C4 = ([f32; 4], [f32; 4]);

#[inline(always)]
fn dft3_x4(
    x0r: [f32; 4],
    x0i: [f32; 4],
    x1r: [f32; 4],
    x1i: [f32; 4],
    x2r: [f32; 4],
    x2i: [f32; 4],
) -> (C4, C4, C4) {
    const S3: f32 = 0.866_025_4; // sqrt(3) / 2
    let sr = add4(x1r, x2r);
    let si = add4(x1i, x2i);
    let dr = sub4(x1r, x2r);
    let di = sub4(x1i, x2i);
    let y0r = add4(x0r, sr);
    let y0i = add4(x0i, si);
    let mr = fma4(sr, -0.5, x0r);
    let mi = fma4(si, -0.5, x0i);
    let sdi = mul4(di, S3);
    let sdr = mul4(dr, S3);
    let y1r = sub4(mr, sdi);
    let y1i = add4(mi, sdr);
    let y2r = add4(mr, sdi);
    let y2i = sub4(mi, sdr);
    ((y0r, y0i), (y1r, y1i), (y2r, y2i))
}

pub struct Filterbank {
    /// Prototype window split into 8 blocks of 64, pre-signed and reversed so `part[i]` multiplies `window[j][i]`.
    window: [[f32; 64]; 8],
    /// Lee DCT-III inverse-2-cosine tables for sizes 4, 8, 16, 32.
    c4: [f32; 2],
    c8: [f32; 4],
    c16: [f32; 8],
    c32: [f32; 16],
    /// Windows of the block types. The type `Short` is unused.
    shape: [[f32; 36]; 4],
    /// Pre- and post-twiddles for fast 18-point DCT-IV via 9-point radix-3 complex DFT.
    pre18: [(f32, f32); 9],
    post18: [(f32, f32); 9],
    w9: [(f32, f32); 4], // W9^1, W9^2, W9^4
    short: Vec<[f32; 12]>,
    alias: [(f32, f32); 8],
}

/// Subband samples of one granule, `[band][slot]`.
pub type Subbands = [[f32; SLOTS]; SB];

impl Default for Filterbank {
    fn default() -> Self {
        Self::new()
    }
}

impl Filterbank {
    pub fn new() -> Self {
        let mut window = [[0f32; 64]; 8];
        for j in 0..8 {
            let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
            for i in 0..64 {
                window[j][63 - i] = sign * (PROTOTYPE[j * 64 + i] as f32 / 65536.0 / 32.0);
            }
        }
        let inv2cos = |n: usize, k: usize| (1.0 / (2.0 * cos(PI * (2 * k + 1) as f64 / (2 * n) as f64))) as f32;
        let c4 = core::array::from_fn(|k| inv2cos(4, k));
        let c8 = core::array::from_fn(|k| inv2cos(8, k));
        let c16 = core::array::from_fn(|k| inv2cos(16, k));
        let c32 = core::array::from_fn(|k| inv2cos(32, k));

        let shape = |t: Block, i: usize| -> f64 {
            let long = sin(PI / 36.0 * (i as f64 + 0.5));
            let edge = |j: usize| sin(PI / 12.0 * (j as f64 + 0.5));
            match (t, i) {
                (Block::Start, 18..=23) | (Block::Stop, 12..=17) => 1.0,
                (Block::Start, 24..=29) => edge(i - 18),
                (Block::Start, 30..) | (Block::Stop, 0..=5) => 0.0,
                (Block::Stop, 6..=11) => edge(i - 6),
                _ => long,
            }
        };
        let shape = [Block::Long, Block::Start, Block::Short, Block::Stop].map(|t| core::array::from_fn(|i| (shape(t, i) / 9.0) as f32));
        let pre18 = core::array::from_fn(|m| {
            let a = PI * (4 * m + 1) as f64 / 72.0;
            (cos(a) as f32, sin(a) as f32)
        });
        let post18 = core::array::from_fn(|r| {
            let a = PI * r as f64 / 18.0;
            (cos(a) as f32, sin(a) as f32)
        });
        let w9 = [1usize, 2, 2, 4].map(|e| {
            let a = 2.0 * PI * e as f64 / 9.0;
            (cos(a) as f32, sin(a) as f32)
        });
        let short = (0..6)
            .map(|k| {
                core::array::from_fn(|i| {
                    let c = cos(PI / 24.0 * (2 * i + 1 + 6) as f64 * (2 * k + 1) as f64);
                    (c * sin(PI / 12.0 * (i as f64 + 0.5)) / 3.0) as f32
                })
            })
            .collect();
        let alias = [-0.6f64, -0.535, -0.33, -0.185, -0.095, -0.041, -0.0142, -0.0037].map(|c| {
            let n = sqrt64(1.0 + c * c);
            ((1.0 / n) as f32, (-c / n) as f32)
        });
        Filterbank { window, c4, c8, c16, c32, shape, pre18, post18, w9, short, alias }
    }

    #[inline(always)]
    fn dct3_4_x4(&self, x: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
        const C2: f32 = core::f32::consts::FRAC_1_SQRT_2;
        let e1 = mul4(x[2], C2);
        let a0 = add4(x[0], e1);
        let a1 = sub4(x[0], e1);
        let d0 = x[1];
        let d1 = add4(x[3], x[1]);
        let o1 = mul4(d1, C2);
        let b0 = mul4(add4(d0, o1), self.c4[0]);
        let b1 = mul4(sub4(d0, o1), self.c4[1]);
        [add4(a0, b0), add4(a1, b1), sub4(a1, b1), sub4(a0, b0)]
    }

    #[inline(always)]
    fn dct3_8_x4(&self, x: &[[f32; 4]; 8]) -> [[f32; 4]; 8] {
        let e = [x[0], x[2], x[4], x[6]];
        let d = [x[1], add4(x[3], x[1]), add4(x[5], x[3]), add4(x[7], x[5])];
        let a = self.dct3_4_x4(&e);
        let b = self.dct3_4_x4(&d);
        let mut y = [[0f32; 4]; 8];
        for k in 0..4 {
            let bk = mul4(b[k], self.c8[k]);
            y[k] = add4(a[k], bk);
            y[7 - k] = sub4(a[k], bk);
        }
        y
    }

    #[inline(always)]
    fn dct3_16_x4(&self, x: &[[f32; 4]; 16]) -> [[f32; 4]; 16] {
        let e = [x[0], x[2], x[4], x[6], x[8], x[10], x[12], x[14]];
        let d = [
            x[1],
            add4(x[3], x[1]),
            add4(x[5], x[3]),
            add4(x[7], x[5]),
            add4(x[9], x[7]),
            add4(x[11], x[9]),
            add4(x[13], x[11]),
            add4(x[15], x[13]),
        ];
        let a = self.dct3_8_x4(&e);
        let b = self.dct3_8_x4(&d);
        let mut y = [[0f32; 4]; 16];
        for k in 0..8 {
            let bk = mul4(b[k], self.c16[k]);
            y[k] = add4(a[k], bk);
            y[15 - k] = sub4(a[k], bk);
        }
        y
    }

    #[inline(always)]
    fn dct3_32_x4(&self, x: &[[f32; 4]; 32]) -> [[f32; 4]; 32] {
        let mut e = [[0f32; 4]; 16];
        let mut d = [[0f32; 4]; 16];
        e[0] = x[0];
        d[0] = x[1];
        for i in 1..16 {
            e[i] = x[2 * i];
            d[i] = add4(x[2 * i + 1], x[2 * i - 1]);
        }
        let a = self.dct3_16_x4(&e);
        let b = self.dct3_16_x4(&d);
        let mut y = [[0f32; 4]; 32];
        for k in 0..16 {
            let bk = mul4(b[k], self.c32[k]);
            y[k] = add4(a[k], bk);
            y[31 - k] = sub4(a[k], bk);
        }
        y
    }

    /// Subband samples of the 576 input samples that end `x`, which starts 480 samples earlier.
    pub fn subbands(&self, x: &[f32], out: &mut Subbands) {
        assert!(x.len() == LINES + 480);
        let [w0, w1, w2, w3, w4, w5, w6, w7] = &self.window;
        // 4 full 4-slot groups (slots 0..16): constant lane count 4 eliminates z_rev/u zeroing memsets.
        for group in [0usize, 4, 8, 12] {
            let mut z_rev = [[0f32; 64]; 4];
            for (lane, z) in z_rev.iter_mut().enumerate() {
                let s = &x[(group + lane) * 32..(group + lane) * 32 + 512];
                let p0: &[f32; 64] = s[448..512].try_into().unwrap();
                let p1: &[f32; 64] = s[384..448].try_into().unwrap();
                let p2: &[f32; 64] = s[320..384].try_into().unwrap();
                let p3: &[f32; 64] = s[256..320].try_into().unwrap();
                let p4: &[f32; 64] = s[192..256].try_into().unwrap();
                let p5: &[f32; 64] = s[128..192].try_into().unwrap();
                let p6: &[f32; 64] = s[64..128].try_into().unwrap();
                let p7: &[f32; 64] = s[0..64].try_into().unwrap();
                for i in 0..64 {
                    let v = fma(w0[i], p0[i], 0.0);
                    let v = fma(w1[i], p1[i], v);
                    let v = fma(w2[i], p2[i], v);
                    let v = fma(w3[i], p3[i], v);
                    let v = fma(w4[i], p4[i], v);
                    let v = fma(w5[i], p5[i], v);
                    let v = fma(w6[i], p6[i], v);
                    z[i] = fma(w7[i], p7[i], v);
                }
            }
            let mut u = [[0f32; 4]; 32];
            for (lane, zr) in z_rev.iter().enumerate() {
                u[0][lane] = zr[63 - 16];
                for j in 1..=16 {
                    u[j][lane] = zr[63 - (16 + j)] + zr[63 - (16 - j)];
                }
                for j in 17..32 {
                    u[j][lane] = zr[63 - (16 + j)] - zr[63 - (80 - j)];
                }
            }
            let y = self.dct3_32_x4(&u);
            for k in 0..SB {
                let yk = y[k];
                let row = &mut out[k];
                if k & 1 == 1 {
                    row[group] = yk[0];
                    row[group + 1] = -yk[1];
                    row[group + 2] = yk[2];
                    row[group + 3] = -yk[3];
                } else {
                    row[group] = yk[0];
                    row[group + 1] = yk[1];
                    row[group + 2] = yk[2];
                    row[group + 3] = yk[3];
                }
            }
        }
        // Final 2 slots (16, 17).
        {
            let mut z_rev = [[0f32; 64]; 2];
            for (lane, z) in z_rev.iter_mut().enumerate() {
                let s = &x[(16 + lane) * 32..(16 + lane) * 32 + 512];
                let p0: &[f32; 64] = s[448..512].try_into().unwrap();
                let p1: &[f32; 64] = s[384..448].try_into().unwrap();
                let p2: &[f32; 64] = s[320..384].try_into().unwrap();
                let p3: &[f32; 64] = s[256..320].try_into().unwrap();
                let p4: &[f32; 64] = s[192..256].try_into().unwrap();
                let p5: &[f32; 64] = s[128..192].try_into().unwrap();
                let p6: &[f32; 64] = s[64..128].try_into().unwrap();
                let p7: &[f32; 64] = s[0..64].try_into().unwrap();
                for i in 0..64 {
                    let v = fma(w0[i], p0[i], 0.0);
                    let v = fma(w1[i], p1[i], v);
                    let v = fma(w2[i], p2[i], v);
                    let v = fma(w3[i], p3[i], v);
                    let v = fma(w4[i], p4[i], v);
                    let v = fma(w5[i], p5[i], v);
                    let v = fma(w6[i], p6[i], v);
                    z[i] = fma(w7[i], p7[i], v);
                }
            }
            let mut u = [[0f32; 4]; 32];
            for (lane, zr) in z_rev.iter().enumerate() {
                u[0][lane] = zr[63 - 16];
                for j in 1..=16 {
                    u[j][lane] = zr[63 - (16 + j)] + zr[63 - (16 - j)];
                }
                for j in 17..32 {
                    u[j][lane] = zr[63 - (16 + j)] - zr[63 - (80 - j)];
                }
            }
            let y = self.dct3_32_x4(&u);
            for k in 0..SB {
                let yk = y[k];
                let row = &mut out[k];
                row[16] = yk[0];
                row[17] = if k & 1 == 1 { -yk[1] } else { yk[1] };
            }
        }
    }

    #[inline(always)]
    fn dct4_18_x4(&self, t: &[[f32; 4]; 18]) -> [[f32; 4]; 18] {
        // Pre-twiddle: Z[m] = (t[2m] - i * t[17 - 2m]) * exp(i * pi * (4m + 1) / 72)
        let mut zr = [[0f32; 4]; 9];
        let mut zi = [[0f32; 4]; 9];
        for m in 0..9 {
            let u = t[2 * m];
            let v = t[17 - 2 * m];
            let (c, s) = self.pre18[m];
            zr[m] = fma4(v, s, mul4(u, c));
            zi[m] = fma4(u, s, mul4(v, -c));
        }
        // 9-point complex DFT via 3x3 radix-3:
        // Stage 1: three 3-pt DFTs across m1 = 0,1,2 for each m0 = 0,1,2
        let (a0, a1, a2) = dft3_x4(zr[0], zi[0], zr[3], zi[3], zr[6], zi[6]);
        let (b0, b1, b2) = dft3_x4(zr[1], zi[1], zr[4], zi[4], zr[7], zi[7]);
        let (c0, c1, c2) = dft3_x4(zr[2], zi[2], zr[5], zi[5], zr[8], zi[8]);
        // Stage 2: inter-stage twiddles W9^(m0 * r0)
        let b1 = cmul4(b1.0, b1.1, self.w9[0].0, self.w9[0].1); // W9^1
        let b2 = cmul4(b2.0, b2.1, self.w9[1].0, self.w9[1].1); // W9^2
        let c1 = cmul4(c1.0, c1.1, self.w9[2].0, self.w9[2].1); // W9^2
        let c2 = cmul4(c2.0, c2.1, self.w9[3].0, self.w9[3].1); // W9^4
        // Stage 3: three 3-pt DFTs across m0 = 0,1,2 for each r0 = 0,1,2
        let (w0, w3, w6) = dft3_x4(a0.0, a0.1, b0.0, b0.1, c0.0, c0.1);
        let (w1, w4, w7) = dft3_x4(a1.0, a1.1, b1.0, b1.1, c1.0, c1.1);
        let (w2, w5, w8) = dft3_x4(a2.0, a2.1, b2.0, b2.1, c2.0, c2.1);
        let w = [w0, w1, w2, w3, w4, w5, w6, w7, w8];
        // Post-twiddle: P[r] = W[r] * exp(i * pi * r / 18), Y[2r] = Re(P[r]), Y[17 - 2r] = Im(P[r])
        let mut y = [[0f32; 4]; 18];
        y[0] = w[0].0;
        y[17] = w[0].1;
        for r in 1..9 {
            let (c, s) = self.post18[r];
            let (pr, pi) = cmul4(w[r].0, w[r].1, c, s);
            y[2 * r] = pr;
            y[17 - 2 * r] = pi;
        }
        y
    }

    /// The 576 lines of a granule from its subband samples and those of the granule before.
    /// Short blocks come out as `[subband][line * 3 + window]`; see `reorder`.
    #[cfg(test)]
    pub fn mdct(&self, before: &Subbands, now: &Subbands, block: Block, out: &mut [f32; LINES]) {
        self.mdct_cut(before, now, block, LINES, out);
    }

    /// Same as `mdct`, skipping subbands strictly above `max_lines` (which will be zeroed by lowpass).
    pub fn mdct_cut(&self, before: &Subbands, now: &Subbands, block: Block, max_lines: usize, out: &mut [f32; LINES]) {
        if block == Block::Short {
            out.fill(0.0);
            let max_sb = max_lines.div_ceil(18).min(SB);
            for sb in 0..max_sb {
                let mut z = [0f32; 36];
                z[..18].copy_from_slice(&before[sb]);
                z[18..].copy_from_slice(&now[sb]);
                let y = &mut out[sb * 18..sb * 18 + 18];
                for w in 0..3 {
                    for (k, row) in self.short.iter().enumerate() {
                        y[k * 3 + w] = dot(row, &z[6 + 6 * w..18 + 6 * w]);
                    }
                }
            }
            return;
        }
        // Alias reduction at boundary `sb` reads subband `sb` (lines 0..8) and subband `sb-1`,
        // so compute one extra subband past `max_lines` when `max_lines` isn't a multiple of 18 or aliases across.
        let active_sb = (max_lines.div_ceil(18) + 1).min(SB);
        let w = &self.shape[block as usize];
        let mut sb = 0;
        while sb + 4 <= active_sb {
            let mut t = [[0f32; 4]; 18];
            for lane in 0..4 {
                let a = &before[sb + lane];
                let b = &now[sb + lane];
                for i in 0..9 {
                    t[i][lane] = -w[27 + i] * b[9 + i] - w[26 - i] * b[8 - i];
                    t[9 + i][lane] = w[i] * a[i] - w[17 - i] * a[17 - i];
                }
            }
            let y = self.dct4_18_x4(&t);
            for lane in 0..4 {
                let dst = &mut out[(sb + lane) * 18..(sb + lane) * 18 + 18];
                for k in 0..18 {
                    dst[k] = y[k][lane];
                }
            }
            sb += 4;
        }
        if sb < active_sb {
            let count = active_sb - sb;
            let mut t = [[0f32; 4]; 18];
            for lane in 0..count {
                let a = &before[sb + lane];
                let b = &now[sb + lane];
                for i in 0..9 {
                    t[i][lane] = -w[27 + i] * b[9 + i] - w[26 - i] * b[8 - i];
                    t[9 + i][lane] = w[i] * a[i] - w[17 - i] * a[17 - i];
                }
            }
            let y = self.dct4_18_x4(&t);
            for lane in 0..count {
                let dst = &mut out[(sb + lane) * 18..(sb + lane) * 18 + 18];
                for k in 0..18 {
                    dst[k] = y[k][lane];
                }
            }
        }
        if active_sb < SB {
            out[active_sb * 18..].fill(0.0);
        }
        for sb in 1..active_sb {
            for (i, &(cs, ca)) in self.alias.iter().enumerate() {
                let (d, u) = (out[18 * sb - 1 - i], out[18 * sb + i]);
                out[18 * sb + i] = u * cs + d * ca;
                out[18 * sb - 1 - i] = d * cs - u * ca;
            }
        }
    }

    #[cfg(all(feature = "apple", target_vendor = "apple"))]
    pub(crate) fn gpu_tables(&self) -> crate::apple::FbTables {
        let mut window = [0f32; 8 * 64];
        for j in 0..8 {
            window[j * 64..(j + 1) * 64].copy_from_slice(&self.window[j]);
        }
        let mut shape = [0f32; 4 * 36];
        for b in 0..4 {
            shape[b * 36..(b + 1) * 36].copy_from_slice(&self.shape[b]);
        }
        let mut pre18 = [0f32; 9 * 2];
        let mut post18 = [0f32; 9 * 2];
        for i in 0..9 {
            pre18[2 * i] = self.pre18[i].0;
            pre18[2 * i + 1] = self.pre18[i].1;
            post18[2 * i] = self.post18[i].0;
            post18[2 * i + 1] = self.post18[i].1;
        }
        let mut w9 = [0f32; 4 * 2];
        for i in 0..4 {
            w9[2 * i] = self.w9[i].0;
            w9[2 * i + 1] = self.w9[i].1;
        }
        let mut short_tbl = [0f32; 6 * 12];
        for k in 0..6 {
            short_tbl[k * 12..(k + 1) * 12].copy_from_slice(&self.short[k]);
        }
        let mut alias = [0f32; 8 * 2];
        for i in 0..8 {
            alias[2 * i] = self.alias[i].0;
            alias[2 * i + 1] = self.alias[i].1;
        }
        crate::apple::FbTables {
            window,
            c4: self.c4,
            c8: self.c8,
            c16: self.c16,
            c32: self.c32,
            shape,
            pre18,
            post18,
            w9,
            short_tbl,
            alias,
        }
    }
}

/// Lines of a short granule in bitstream order: by band, then window, then frequency.
pub fn reorder(x: &[f32; LINES], edges: &[usize; 14]) -> [f32; LINES] {
    let mut out = [0f32; LINES];
    let mut i = 0;
    for e in edges.windows(2) {
        for w in 0..3 {
            for f in e[0]..e[1] {
                out[i] = x[f * 3 + w];
                i += 1;
            }
        }
    }
    out
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 4];
    let (ca, cb) = (a.chunks_exact(4), b.chunks_exact(4));
    let mut tail = 0.0;
    for (x, y) in ca.remainder().iter().zip(cb.remainder()) {
        tail += x * y;
    }
    for (x, y) in ca.zip(cb) {
        for i in 0..4 {
            s[i] += x[i] * y[i];
        }
    }
    s.iter().sum::<f32>() + tail
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_subbands_and_mdct_match_direct() {
        let fb = Filterbank::new();
        let mut seed = 42u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 16) as f32 / 32768.0) - 1.0
        };
        let x: Vec<f32> = (0..LINES + 480).map(|_| next()).collect();
        let mut fast_sb = [[0f32; SLOTS]; SB];
        fb.subbands(&x, &mut fast_sb);

        // Direct reference for subbands
        for slot in 0..SLOTS {
            let s = &x[slot * 32..slot * 32 + 512];
            let mut z = [0f64; 64];
            for j in 0..8 {
                let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
                for i in 0..64 {
                    z[i] += sign * (PROTOTYPE[j * 64 + i] as f64 / 65536.0 / 32.0) * s[511 - (j * 64 + i)] as f64;
                }
            }
            for (k, row) in fast_sb.iter().enumerate() {
                let mut sum = 0.0f64;
                for (i, &zi) in z.iter().enumerate() {
                    sum += zi * cos(((2 * k + 1) as f64 * (i as f64 - 16.0)) * PI / 64.0);
                }
                if slot % 2 == 1 && k % 2 == 1 {
                    sum = -sum;
                }
                assert!((row[slot] as f64 - sum).abs() < 2e-5, "sb[{k}][{slot}]: {} vs {sum}", row[slot]);
            }
        }

        // Direct reference for long MDCT
        let before = fast_sb;
        let x2: Vec<f32> = (0..LINES + 480).map(|_| next()).collect();
        let mut now = [[0f32; SLOTS]; SB];
        fb.subbands(&x2, &mut now);
        let mut fast_out = [0f32; LINES];
        fb.mdct(&before, &now, Block::Long, &mut fast_out);

        let mut ref_out = [0f32; LINES];
        for sb in 0..SB {
            let a = &before[sb];
            let b = &now[sb];
            let w = &fb.shape[Block::Long as usize];
            let mut t = [0f64; 18];
            for i in 0..9 {
                t[i] = -(w[27 + i] as f64) * (b[9 + i] as f64) - (w[26 - i] as f64) * (b[8 - i] as f64);
                t[9 + i] = (w[i] as f64) * (a[i] as f64) - (w[17 - i] as f64) * (a[17 - i] as f64);
            }
            for k in 0..18 {
                let mut s = 0.0;
                for (i, &ti) in t.iter().enumerate() {
                    s += ti * cos(PI / 72.0 * ((2 * i + 1) * (2 * k + 1)) as f64);
                }
                ref_out[sb * 18 + k] = s as f32;
            }
        }
        for sb in 1..SB {
            for (i, &(cs, ca)) in fb.alias.iter().enumerate() {
                let (d, u) = (ref_out[18 * sb - 1 - i], ref_out[18 * sb + i]);
                ref_out[18 * sb + i] = u * cs + d * ca;
                ref_out[18 * sb - 1 - i] = d * cs - u * ca;
            }
        }
        for i in 0..LINES {
            assert!((fast_out[i] - ref_out[i]).abs() < 1e-5, "mdct[{i}]: {} vs {}", fast_out[i], ref_out[i]);
        }
    }

    #[cfg(all(feature = "apple", target_vendor = "apple"))]
    #[test]
    fn gpu_subbands_mdct_matches_cpu() {
        let fb = Filterbank::new();
        let tb = fb.gpu_tables();
        let mut seed = 99u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 16) as f32 / 32768.0) - 1.0
        };
        let n_out_gr = 8usize;
        let n_gr = n_out_gr + 1;
        let pcm_len = n_gr * LINES + 480;
        let pcm0: Vec<f32> = (0..pcm_len).map(|_| next()).collect();
        let pcm1: Vec<f32> = (0..pcm_len).map(|_| next()).collect();
        let blocks = [Block::Long, Block::Start, Block::Short, Block::Stop, Block::Long, Block::Long, Block::Start, Block::Short];
        let blocks_u8: Vec<u8> = blocks.iter().map(|&b| b as u8).collect();
        let max_long = 500;
        let max_short = 480;
        let mut gpu_out = vec![0f32; n_out_gr * 2 * LINES];
        assert!(crate::apple::subbands_mdct(&pcm0, Some(&pcm1), &tb, &blocks_u8, n_gr, n_out_gr, max_long, max_short, &mut gpu_out));

        for (ch, pcm) in [&pcm0, &pcm1].iter().enumerate() {
            let sbs: Vec<Subbands> = (0..n_gr)
                .map(|g| {
                    let mut s = [[0f32; SLOTS]; SB];
                    fb.subbands(&pcm[g * LINES..g * LINES + LINES + 480], &mut s);
                    s
                })
                .collect();
            for (g, &blk) in blocks.iter().enumerate() {
                let max_l = if blk == Block::Short { max_short } else { max_long };
                let mut cpu = [0f32; LINES];
                fb.mdct_cut(&sbs[g], &sbs[g + 1], blk, max_l, &mut cpu);
                cpu[max_l..].fill(0.0);
                let gpu = &gpu_out[(g * 2 + ch) * LINES..(g * 2 + ch + 1) * LINES];
                for i in 0..LINES {
                    assert!((cpu[i] - gpu[i]).abs() < 1e-5, "ch={ch} g={g} blk={blk:?} i={i}: {} vs {}", cpu[i], gpu[i]);
                }
            }
        }
    }
}
