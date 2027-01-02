//! Choice of Huffman tables and regions, exact bit counts, and coding.

use crate::bits::BitWriter;
use crate::tables::{HUFF_BOOK, HUFF_CODE, HUFF_LEN, HUFF_SIDE, LINBITS, QUAD_CODE, QUAD_LEN};

pub const MAX_VALUE: u16 = 15 + 8191;

/// How the values of a granule are divided and coded.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Coding {
    pub big_values: usize, // pairs
    pub quads: usize,
    pub region0: u8,
    pub region1: u8,
    pub table: [u8; 3],
    pub quad_table: u8,
    pub bits: usize,
}

/// Code lengths of all books side by side, signs included: one lookup per pair.
/// Stored in SoA form (4 tables of 2 KB each) so specialized paths only touch 1 or 2 tables in L1.
/// Lanes of 16 bits hold:
/// - word 0: books 1, 2, 3, 5
/// - word 1: books 6, 7, 8, 9
/// - word 2: books 10, 11, 12, 13
/// - word 3: books 15, 16, 17 (table 24), escape count
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct Row4([u64; 4]);

#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct Row16([u16; 16]);

pub struct Packed {
    pub(crate) w: [[u64; 256]; 4],
    /// Interleaved `[pair][4]` aligned to 32 bytes for single-cache-line SIMD loads in `huffman::plan`.
    w4: [Row4; 256],
    /// Precomputed `HUFF_LEN[book][x*16 + y] + (x > 0) + (y > 0)` for fast single-table bit counting.
    pub len_sign: [[u8; 256]; 18],
    /// The lanes of `w` one by one, for the pairs 00, 01, 10 and 11 (32-byte aligned for NEON). The last lane is 0.
    small: [Row16; 4],
    /// Bits of a quad with its signs, at [v w x y as bits]: first table in the lower half, second in the upper.
    quad: [u32; 16],
}

const LANES: [[usize; 4]; 4] = [[1, 2, 3, 5], [6, 7, 8, 9], [10, 11, 12, 13], [15, 16, 17, 0]];

impl Default for Packed {
    fn default() -> Self {
        let mut w = [[0u64; 256]; 4];
        for (wi, books) in LANES.iter().enumerate() {
            for i in 0..256 {
                let signs = (i >= 16) as u64 + (i % 16 > 0) as u64;
                let mut acc = 0u64;
                for (lane, &b) in books.iter().enumerate() {
                    let n = if b > 0 {
                        HUFF_LEN[b][i] as u64 + signs
                    } else {
                        (i >= 240) as u64 + (i % 16 == 15) as u64
                    };
                    acc |= n << (16 * lane);
                }
                w[wi][i] = acc;
            }
        }
        let mut w4 = [Row4([0u64; 4]); 256];
        for i in 0..256 {
            w4[i] = Row4([w[0][i], w[1][i], w[2][i], w[3][i]]);
        }
        let mut len_sign = [[0u8; 256]; 18];
        for b in 0..18 {
            for i in 0..256 {
                let signs = (i >= 16) as u8 + (i % 16 > 0) as u8;
                len_sign[b][i] = HUFF_LEN[b][i] + signs;
            }
        }
        let mut small = [Row16([0u16; 16]); 4];
        for (p, row) in small.iter_mut().enumerate() {
            for (lane, v) in row.0.iter_mut().enumerate().take(15) {
                *v = (w[lane / 4][(p & 2) << 3 | (p & 1)] >> (16 * (lane % 4))) as u16;
            }
        }
        let quad = core::array::from_fn(|v| {
            let ones = (v as u32).count_ones();
            (QUAD_LEN[0][v] as u32 + ones) | (QUAD_LEN[1][v] as u32 + ones) << 16
        });
        Packed { w, w4, len_sign, small, quad }
    }
}

#[inline(always)]
pub(crate) fn best_from_sums(sums: &[u64; 4], m: u16) -> (u8, u32) {
    let w0 = sums[0];
    let w1 = sums[1];
    let w2 = sums[2];
    let w3 = sums[3];
    match m {
        0 => (0, 0),
        1 => {
            // candidates: [1, 2, 3, 5, 6]
            let mut b = ((w0 & 0xffff) as u32) << 8 | 1;
            b = b.min((((w0 >> 16) & 0xffff) as u32) << 8 | 2);
            b = b.min((((w0 >> 32) & 0xffff) as u32) << 8 | 3);
            b = b.min(((w0 >> 48) as u32) << 8 | 5);
            b = b.min(((w1 & 0xffff) as u32) << 8 | 6);
            (b as u8, b >> 8)
        }
        2 => {
            // candidates: [2, 3, 5, 6]
            let mut b = (((w0 >> 16) & 0xffff) as u32) << 8 | 2;
            b = b.min((((w0 >> 32) & 0xffff) as u32) << 8 | 3);
            b = b.min(((w0 >> 48) as u32) << 8 | 5);
            b = b.min(((w1 & 0xffff) as u32) << 8 | 6);
            (b as u8, b >> 8)
        }
        3 => {
            // candidates: [5, 6, 7, 8, 9]
            let mut b = ((w0 >> 48) as u32) << 8 | 5;
            b = b.min(((w1 & 0xffff) as u32) << 8 | 6);
            b = b.min((((w1 >> 16) & 0xffff) as u32) << 8 | 7);
            b = b.min((((w1 >> 32) & 0xffff) as u32) << 8 | 8);
            b = b.min(((w1 >> 48) as u32) << 8 | 9);
            (b as u8, b >> 8)
        }
        4..=5 => {
            // candidates: [7, 8, 9, 10, 11, 12]
            let mut b = (((w1 >> 16) & 0xffff) as u32) << 8 | 7;
            b = b.min((((w1 >> 32) & 0xffff) as u32) << 8 | 8);
            b = b.min(((w1 >> 48) as u32) << 8 | 9);
            b = b.min(((w2 & 0xffff) as u32) << 8 | 10);
            b = b.min((((w2 >> 16) & 0xffff) as u32) << 8 | 11);
            b = b.min((((w2 >> 32) & 0xffff) as u32) << 8 | 12);
            (b as u8, b >> 8)
        }
        6..=7 => {
            // candidates: [10, 11, 12, 13, 15]
            let mut b = ((w2 & 0xffff) as u32) << 8 | 10;
            b = b.min((((w2 >> 16) & 0xffff) as u32) << 8 | 11);
            b = b.min((((w2 >> 32) & 0xffff) as u32) << 8 | 12);
            b = b.min(((w2 >> 48) as u32) << 8 | 13);
            b = b.min(((w3 & 0xffff) as u32) << 8 | 15);
            (b as u8, b >> 8)
        }
        8..=15 => {
            // candidates: [13, 15, 16, 24]
            let mut b = ((w2 >> 48) as u32) << 8 | 13;
            b = b.min(((w3 & 0xffff) as u32) << 8 | 15);
            let esc = (w3 >> 48) as u32;
            let c16 = ((w3 >> 16) & 0xffff) as u32 + esc; // LINBITS[16] == 1
            b = b.min((c16 << 8) | 16);
            let c24 = ((w3 >> 32) & 0xffff) as u32 + 4 * esc; // LINBITS[24] == 4
            b = b.min((c24 << 8) | 24);
            (b as u8, b >> 8)
        }
        _ => {
            // candidates: [with_linbits(16, m), with_linbits(24, m)]
            const A: [u8; 14] = [16, 16, 17, 18, 19, 20, 20, 21, 21, 22, 22, 23, 23, 23];
            const B: [u8; 14] = [24, 24, 24, 24, 24, 25, 26, 27, 28, 29, 30, 30, 31, 31];
            let bits = (16 - (m - 15).leading_zeros() as usize).min(13);
            let t16 = A[bits];
            let t24 = B[bits];
            let esc = (w3 >> 48) as u32;
            let c16 = ((w3 >> 16) & 0xffff) as u32 + LINBITS[t16 as usize] as u32 * esc;
            let c24 = ((w3 >> 32) & 0xffff) as u32 + LINBITS[t24 as usize] as u32 * esc;
            if c24 < c16 { (t24, c24) } else { (t16, c16) }
        }
    }
}

/// The fewest bits that any table takes which has codes for values up to `m`: a bound from below for a band within a region,
/// where a table for larger values may be cheaper than those that `best_from_sums` tries.
#[inline(always)]
fn least_from_sums(sums: &[u64; 4], m: u16) -> u32 {
    if m == 0 {
        return 0;
    }
    if m >= 15 {
        return best_from_sums(sums, m).1;
    }
    // Mask out tables that cannot code `m` with 0xffff per 16-bit lane (lane 15 is always masked out).
    // Class by m: 1..=14 -> index into 15-entry table.
    const MASK: [[u64; 4]; 15] = [
        [0, 0, 0, 0xffff_0000_0000_0000],                                                                 // 0 (unused)
        [0, 0, 0, 0xffff_0000_0000_0000],                                                                 // 1
        [0x0000_0000_0000_ffff, 0, 0, 0xffff_0000_0000_0000],                                             // 2
        [0x0000_ffff_ffff_ffff, 0, 0, 0xffff_0000_0000_0000],                                             // 3
        [0xffff_ffff_ffff_ffff, 0x0000_0000_0000_ffff, 0, 0xffff_0000_0000_0000],                         // 4
        [0xffff_ffff_ffff_ffff, 0x0000_0000_0000_ffff, 0, 0xffff_0000_0000_0000],                         // 5
        [0xffff_ffff_ffff_ffff, 0xffff_ffff_ffff_ffff, 0, 0xffff_0000_0000_0000],                         // 6
        [0xffff_ffff_ffff_ffff, 0xffff_ffff_ffff_ffff, 0, 0xffff_0000_0000_0000],                         // 7
        [0xffff_ffff_ffff_ffff, 0xffff_ffff_ffff_ffff, 0x0000_ffff_ffff_ffff, 0xffff_0000_0000_0000],     // 8
        [0xffff_ffff_ffff_ffff, 0xffff_ffff_ffff_ffff, 0x0000_ffff_ffff_ffff, 0xffff_0000_0000_0000],     // 9
        [0xffff_ffff_ffff_ffff, 0xffff_ffff_ffff_ffff, 0x0000_ffff_ffff_ffff, 0xffff_0000_0000_0000],     // 10
        [0xffff_ffff_ffff_ffff, 0xffff_ffff_ffff_ffff, 0x0000_ffff_ffff_ffff, 0xffff_0000_0000_0000],     // 11
        [0xffff_ffff_ffff_ffff, 0xffff_ffff_ffff_ffff, 0x0000_ffff_ffff_ffff, 0xffff_0000_0000_0000],     // 12
        [0xffff_ffff_ffff_ffff, 0xffff_ffff_ffff_ffff, 0x0000_ffff_ffff_ffff, 0xffff_0000_0000_0000],     // 13
        [0xffff_ffff_ffff_ffff, 0xffff_ffff_ffff_ffff, 0x0000_ffff_ffff_ffff, 0xffff_0000_0000_0000],     // 14
    ];
    let mk = &MASK[m as usize];
    let w0 = sums[0] | mk[0];
    let w1 = sums[1] | mk[1];
    let w2 = sums[2] | mk[2];
    let w3 = sums[3] | mk[3];
    let a = [
        w0 as u16, (w0 >> 16) as u16, (w0 >> 32) as u16, (w0 >> 48) as u16,
        w1 as u16, (w1 >> 16) as u16, (w1 >> 32) as u16, (w1 >> 48) as u16,
    ];
    let b = [
        w2 as u16, (w2 >> 16) as u16, (w2 >> 32) as u16, (w2 >> 48) as u16,
        w3 as u16, (w3 >> 16) as u16, (w3 >> 32) as u16, (w3 >> 48) as u16,
    ];
    let mut mn = [0u16; 8];
    for i in 0..8 {
        mn[i] = a[i].min(b[i]);
    }
    let m0 = mn[0].min(mn[1]).min(mn[2].min(mn[3]));
    let m1 = mn[4].min(mn[5]).min(mn[6].min(mn[7]));
    m0.min(m1) as u32
}

/// Best of the 5 tables for max == 1 (tables 1, 2, 3, 5, 6 = lanes 0..5) directly on `u16` arrays.
#[inline(always)]
fn best_small_diff(a: &[u16; 16], b: &[u16; 16]) -> (u8, u32) {
    const T: [u8; 5] = [1, 2, 3, 5, 6];
    let mut bt = 1u8;
    let mut bc = (a[0] - b[0]) as u32;
    for j in 1..5 {
        let c = (a[j] - b[j]) as u32;
        if c < bc {
            bc = c;
            bt = T[j];
        }
    }
    (bt, bc)
}

impl Packed {
    #[inline(always)]
    fn sum_all_u16(&self, ix: &[u16]) -> ([u64; 4], u16) {
        let (mut a0, mut a1) = ([0u64; 2], [0u64; 2]);
        let (mut b0, mut b1) = ([0u64; 2], [0u64; 2]);
        let (mut max0, mut max1) = (0u32, 0u32);
        let w4 = &self.w4;
        let chunks = ix.chunks_exact(4);
        for c in chunks.clone() {
            let (x0, x1, x2, x3) = (c[0] as u32, c[1] as u32, c[2] as u32, c[3] as u32);
            max0 = max0.max(x0.max(x1));
            max1 = max1.max(x2.max(x3));
            let p0 = ((x0.min(15) as usize) << 4) | (x1.min(15) as usize);
            let p1 = ((x2.min(15) as usize) << 4) | (x3.min(15) as usize);
            let r0 = &w4[p0].0;
            let r1 = &w4[p1].0;
            a0[0] += r0[0];
            a0[1] += r0[1];
            a1[0] += r0[2];
            a1[1] += r0[3];
            b0[0] += r1[0];
            b0[1] += r1[1];
            b1[0] += r1[2];
            b1[1] += r1[3];
        }
        let mut max = max0.max(max1) as u16;
        let rem = chunks.remainder();
        if rem.len() >= 2 {
            let (x0, x1) = (rem[0], rem[1]);
            max = max.max(x0).max(x1);
            let p0 = ((x0.min(15) as usize) << 4) | (x1.min(15) as usize);
            let r0 = &w4[p0].0;
            a0[0] += r0[0];
            a0[1] += r0[1];
            a1[0] += r0[2];
            a1[1] += r0[3];
        }
        ([a0[0] + b0[0], a0[1] + b0[1], a1[0] + b1[0], a1[1] + b1[1]], max)
    }

    #[inline(always)]
    fn sum_pair_words_u16(ix: &[u16], t0: &[u64; 256], t1: &[u64; 256]) -> (u64, u64) {
        let (mut a0, mut b0, mut a1, mut b1) = (0u64, 0u64, 0u64, 0u64);
        let chunks = ix.chunks_exact(4);
        for c in chunks.clone() {
            let p0 = ((c[0] as usize) << 4) | (c[1] as usize);
            let p1 = ((c[2] as usize) << 4) | (c[3] as usize);
            a0 += t0[p0 & 255];
            b0 += t0[p1 & 255];
            a1 += t1[p0 & 255];
            b1 += t1[p1 & 255];
        }
        let rem = chunks.remainder();
        if rem.len() >= 2 {
            let p0 = ((rem[0] as usize) << 4) | (rem[1] as usize);
            a0 += t0[p0 & 255];
            a1 += t1[p0 & 255];
        }
        (a0 + b0, a1 + b1)
    }

    /// Best table and bit count for a slice of `u16` values (single pass).
    pub fn best_table_with_max(&self, ix: &[u16], max: u16) -> (u8, usize) {
        match max {
            0 => (0, 0),
            1..=3 => {
                let (s0, s1) = Self::sum_pair_words_u16(ix, &self.w[0], &self.w[1]);
                let (t, c) = best_from_sums(&[s0, s1, 0, 0], max);
                (t, c as usize)
            }
            4..=5 => {
                let (s1, s2) = Self::sum_pair_words_u16(ix, &self.w[1], &self.w[2]);
                let (t, c) = best_from_sums(&[0, s1, s2, 0], max);
                (t, c as usize)
            }
            6..=15 => {
                let (s2, s3) = Self::sum_pair_words_u16(ix, &self.w[2], &self.w[3]);
                let (t, c) = best_from_sums(&[0, 0, s2, s3], max);
                (t, c as usize)
            }
            _ => {
                let t3 = &self.w[3];
                let (mut a3, mut b3) = (0u64, 0u64);
                let chunks = ix.chunks_exact(4);
                for c in chunks.clone() {
                    let p0 = ((c[0].min(15) as usize) << 4) | (c[1].min(15) as usize);
                    let p1 = ((c[2].min(15) as usize) << 4) | (c[3].min(15) as usize);
                    a3 += t3[p0];
                    b3 += t3[p1];
                }
                let rem = chunks.remainder();
                if rem.len() >= 2 {
                    let p0 = ((rem[0].min(15) as usize) << 4) | (rem[1].min(15) as usize);
                    a3 += t3[p0];
                }
                let (t, c) = best_from_sums(&[0, 0, 0, a3 + b3], max);
                (t, c as usize)
            }
        }
    }

    pub fn best_table(&self, ix: &[u16]) -> (u8, usize) {
        let max = ix.iter().copied().max().unwrap_or(0);
        self.best_table_with_max(ix, max)
    }

    /// Bits of the pairs in `ix` with a table, signs included.
    #[inline]
    pub fn pair_bits(&self, ix: &[u16], table: u8) -> usize {
        if table == 0 {
            return 0;
        }
        let ls = &self.len_sign[HUFF_BOOK[table as usize] as usize];
        if table < 16 {
            let (mut a, mut b) = (0usize, 0usize);
            let chunks = ix.chunks_exact(4);
            for c in chunks.clone() {
                a += ls[((c[0] as usize) << 4 | c[1] as usize) & 255] as usize;
                b += ls[((c[2] as usize) << 4 | c[3] as usize) & 255] as usize;
            }
            let rem = chunks.remainder();
            if rem.len() >= 2 {
                a += ls[((rem[0] as usize) << 4 | rem[1] as usize) & 255] as usize;
            }
            a + b
        } else {
            let lin = LINBITS[table as usize] as usize;
            let (mut n, mut esc) = (0usize, 0usize);
            for p in ix.chunks_exact(2) {
                let (x, y) = (p[0].min(15) as usize, p[1].min(15) as usize);
                n += ls[(x << 4) | y] as usize;
                esc += (x == 15) as usize + (y == 15) as usize;
            }
            n + lin * esc
        }
    }

    /// Bits of a band next to others that use a pair table, or quads if None. Another table where that one does not do.
    pub fn bits_near(&self, ix: &[u16], table: Option<u8>) -> usize {
        if let Some(t) = table {
            let max = ix.iter().copied().max().unwrap_or(0);
            if can_code(t, max) {
                self.pair_bits(ix, t)
            } else {
                self.best_table_with_max(ix, max).1
            }
        } else {
            let mut sum = 0usize;
            let mut or_all = 0u16;
            let chunks = ix.chunks_exact(4);
            let rem = chunks.remainder();
            for q in chunks {
                let (q0, q1, q2, q3) = (q[0], q[1], q[2], q[3]);
                or_all |= q0 | q1 | q2 | q3;
                let i = (((q0 << 3) | (q1 << 2) | (q2 << 1) | q3) & 15) as usize;
                sum += (self.quad[i] & 0xffff) as usize;
            }
            if !rem.is_empty() {
                let mut i = 0usize;
                for &x in rem {
                    or_all |= x;
                    i = (i << 1) | (x as usize);
                }
                sum += (self.quad[i & 15] & 0xffff) as usize;
            }
            if or_all <= 1 {
                sum
            } else {
                let max = ix.iter().copied().max().unwrap_or(0);
                self.best_table_with_max(ix, max).1
            }
        }
    }

    /// Bits of an all-zero band of length `len` under `table`.
    #[inline(always)]
    pub fn zero_bits(&self, len: usize, table: Option<u8>) -> usize {
        match table {
            Some(0) => 0,
            Some(t) => (len / 2) * HUFF_LEN[HUFF_BOOK[t as usize] as usize][0] as usize,
            None => len.div_ceil(4) * QUAD_LEN[0][0] as usize,
        }
    }
}

/// Whether a table has codes for values up to `max`.
#[inline(always)]
pub fn can_code(table: u8, max: u16) -> bool {
    if table >= 16 {
        max < 15 + (1 << LINBITS[table as usize])
    } else {
        max < HUFF_SIDE[table as usize].max(1) as u16
    }
}

#[inline]
fn quad_bits_both(ix: &[u16]) -> (usize, usize) {
    const POP4: [u8; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];
    static Q0_BITS: [u8; 16] = {
        let mut out = [0u8; 16];
        let mut i = 0;
        while i < 16 {
            out[i] = QUAD_LEN[0][i] + POP4[i];
            i += 1;
        }
        out
    };
    let mut a = 0usize;
    let mut ones = 0usize;
    let quads = ix.len() / 4;
    for q in ix.chunks_exact(4) {
        let i = ((q[0] << 3) | (q[1] << 2) | (q[2] << 1) | q[3]) as usize & 15;
        a += Q0_BITS[i] as usize;
        ones += POP4[i] as usize;
    }
    (a, quads * 4 + ones)
}

/// Lines up to the last value that is not zero, and up to the last above 1, both rounded up to even.
fn extent(ix: &[u16; 576]) -> (usize, usize) {
    let mut end = 576usize;
    while end >= 8 {
        let s = &ix[end - 8..end];
        if (s[0] | s[1] | s[2] | s[3] | s[4] | s[5] | s[6] | s[7]) != 0 {
            break;
        }
        end -= 8;
    }
    while end > 0 && ix[end - 1] == 0 {
        end -= 1;
    }
    end = (end + 1) & !1;
    let mut lb = end;
    while lb >= 8 {
        let s = &ix[lb - 8..lb];
        if (s[0] | s[1] | s[2] | s[3] | s[4] | s[5] | s[6] | s[7]) > 1 {
            break;
        }
        lb -= 8;
    }
    while lb > 0 && ix[lb - 1] <= 1 {
        lb -= 1;
    }
    (end, (lb + 1) & !1)
}

#[inline(always)]
fn minus(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]
}

#[inline(always)]
fn plus(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

/// Bits for every table as `best_from_sums` takes them, counted from `from`.
#[inline(always)]
fn lanes(l: &[u16; 16], from: &[u16; 16]) -> [u64; 4] {
    let mut d = [0u16; 16];
    for j in 0..15 {
        d[j] = l[j] - from[j];
    }
    [
        d[0] as u64 | (d[1] as u64) << 16 | (d[2] as u64) << 32 | (d[3] as u64) << 48,
        d[4] as u64 | (d[5] as u64) << 16 | (d[6] as u64) << 32 | (d[7] as u64) << 48,
        d[8] as u64 | (d[9] as u64) << 16 | (d[10] as u64) << 32 | (d[11] as u64) << 48,
        d[12] as u64 | (d[13] as u64) << 16 | (d[14] as u64) << 32,
    ]
}

#[inline(always)]
fn lanes_zero(l: &[u16; 16]) -> [u64; 4] {
    [
        l[0] as u64 | (l[1] as u64) << 16 | (l[2] as u64) << 32 | (l[3] as u64) << 48,
        l[4] as u64 | (l[5] as u64) << 16 | (l[6] as u64) << 32 | (l[7] as u64) << 48,
        l[8] as u64 | (l[9] as u64) << 16 | (l[10] as u64) << 32 | (l[11] as u64) << 48,
        l[12] as u64 | (l[13] as u64) << 16 | (l[14] as u64) << 32,
    ]
}

#[inline(always)]
fn lower(a: &mut [u16; 16], b: &[u16; 16]) {
    for (a, b) in a.iter_mut().zip(b) {
        *a = (*a).min(*b);
    }
}

/// Normal long blocks signal region boundaries. Switched blocks use an
/// implicit split which depends on both the block type and sample rate.
#[derive(Clone, Copy)]
pub enum Regions {
    Long(&'static [usize; 23]),
    Fixed(usize),
}
/// More bits than any quads take: these do not fit.
const NEVER: u16 = 0x8000;
/// More bits than any granule takes.
const NONE: u32 = 1 << 28;
const ZERO: [u16; 16] = [0; 16];
/// The lane of each table in `Packed::small`.
const LANE: [u8; 32] = [0, 0, 1, 2, 0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 12, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14];

/// The cheapest way to code `ix`. `edges`: long band edges or a fixed split.
///
/// Values of 0 and 1 may be pairs as well, so the quads may start at any even line from the last value above 1 to behind the
/// last that is not zero. All these starts are compared, together with the regions and tables. Only the last region depends
/// on the start, and for each table the cheapest start within a range of bands is known after one pass over the values. So
/// the search of the regions is hardly longer than for one start.
pub fn plan(packed: &Packed, ix: &[u16; 576], edges: Regions) -> Coding {
    let (end, first) = extent(ix);
    if first == end {
        return plan_at(packed, ix, edges, end, end).unwrap();
    }
    // Start k is at line first + 2 k. Precompute min quad bits (quad_table is recovered once for the winner).
    let n = (end - first) / 2;
    let mut quad_min = [0u16; 290];
    let (mut v, mut next, mut after) = (0usize, 0u32, 0u32);
    let tail = &ix[first..end];
    let pq = &packed.quad;
    // Peel k = n - 1 (the only step where i + 4 > 576 is possible, when end == 576).
    let mut k = n;
    if k > 0 {
        k -= 1;
        let p = &tail[2 * k..2 * k + 2];
        v = ((p[0] as usize & 1) << 3) | ((p[1] as usize & 1) << 2);
        next = if end == 576 { (NEVER as u32) << 16 | NEVER as u32 } else { pq[v] };
        let q0 = next as u16;
        let q1 = (next >> 16) as u16;
        quad_min[k] = q0.min(q1);
    }
    for p in tail[..2 * k].rchunks_exact(2) {
        k -= 1;
        v = (v >> 2) | ((p[0] as usize & 1) << 3) | ((p[1] as usize & 1) << 2);
        (next, after) = (after + pq[v], next);
        let q0 = next as u16;
        let q1 = (next >> 16) as u16;
        quad_min[k] = q0.min(q1);
    }

    let fixed;
    let (e, most_first): (&[usize], usize) = match edges {
        Regions::Long(e) => (&e[..], 16),
        Regions::Fixed(cut) => {
            fixed = [0, cut, 576];
            (&fixed[..], 1)
        }
    };
    let all = e.len() - 1;
    // The bands below the first start, the last of them up to it. Running totals of the lanes of `Packed::w` (a granule stays
    // below 2^16 in every lane), and of the least bits of each band alone.
    let below = e.iter().position(|&x| x >= first).unwrap();
    let mut sums = [[0u64; 4]; 24];
    let mut least = [0u32; 24];
    // greatest value of a band, up to a band, and from it on
    let mut max = [0u16; 24];
    let mut max_to = [0u16; 24];
    let mut max_from = [0u16; 24];
    for b in 0..below {
        let (t, m) = packed.sum_all_u16(&ix[e[b]..e[b + 1].min(first)]);
        max[b] = m;
        max_to[b + 1] = max_to[b].max(m);
        sums[b + 1] = plus(&sums[b], &t);
        least[b + 1] = least[b] + least_from_sums(&t, m);
    }
    for b in (0..below).rev() {
        max_from[b] = max[b].max(max_from[b + 1]);
    }
    let total = sums[below];

    // The bands with starts: `low` holds the first start (or line 2 if that is line 0), `high` the last.
    // A start belongs to the band whose upper edge it may reach, as it has that many bands of pairs below it.
    let low = below.max(1) - 1;
    let high = e.iter().position(|&x| x >= end).unwrap() - 1;
    // Per band: bits of the pairs from the first start to its lower edge for every table, and how many of them are not zero;
    // the least sum of pairs and quads over its starts (NEVER or more if it has none); its first and last start; the least
    // bits of the quads from starts with nothing but zeros between the lower edge and them, and whether the whole band is such.
    let mut to_edge = [ZERO; 24];
    let mut set = [0u16; 24];
    let mut cheapest = [[u16::MAX; 16]; 24];
    let mut starts = [(0u16, 0u16); 24];
    let mut zero = [NEVER; 24];
    let mut empty = [false; 24];
    let mut pairs = ZERO;
    let (mut k, mut count) = (0, 0);
    for c in low..=high {
        to_edge[c] = pairs;
        set[c] = count;
        let last = (e[c + 1].min(end) - first) / 2;
        starts[c] = ((k + 1) as u16, last as u16);
        let mut here = [u16::MAX; 16];
        if c == low && first > 0 {
            starts[c].0 = k as u16;
            here = [quad_min[k]; 16];
        }
        let (before, mut z) = (count, NEVER);
        if k < last {
            let p_slice = &ix[first + 2 * k..first + 2 * last];
            let q_slice = &quad_min[k + 1..last + 1];
            for (pair, &q) in p_slice.chunks_exact(2).zip(q_slice) {
                let p = ((pair[0] << 1) | pair[1]) as usize & 3;
                count += (p > 0) as u16;
                let row = &packed.small[p].0;
                for j in 0..16 {
                    let s = pairs[j] + row[j];
                    pairs[j] = s;
                    let v = s + q;
                    here[j] = here[j].min(v);
                }
                let zcand = if count == before { q } else { NEVER };
                z = z.min(zcand);
            }
            k = last;
        }
        cheapest[c] = here;
        zero[c] = z;
        empty[c] = count == before;
        if c < below {
            let t = plus(&lanes(&pairs, &to_edge[c]), &minus(&total, &sums[c]));
            least[c + 1] = least[c] + least_from_sums(&t, max[c].max((count > before) as u16));
        } else if c < high {
            let mut l = u16::MAX;
            for j in 0..15 {
                l = l.min(pairs[j] - to_edge[c][j]);
            }
            least[c + 1] = least[c] + if count > before { l as u32 } else { 0 };
        }
    }
    // the same over the bands from `a` to `b`
    let zeros = |a: usize, b: usize| {
        let mut z = NEVER;
        for c in a..=b {
            z = z.min(zero[c]);
            if !empty[c] {
                break;
            }
        }
        if z < NEVER { z as u32 } else { NONE }
    };
    // a region of zeros and ones alone, from the lower edge of band `a`, with the cheapest of some starts
    let small = |cheapest: &[u16; 16], a: usize, z: u32| {
        if cheapest[0] >= NEVER {
            return (0, z);
        }
        let t = best_small_diff(cheapest, &to_edge[a]);
        if z <= t.1 { (0, z) } else { t }
    };

    // The last region from each band on, if there are two before it: its start may be in any later band.
    // With the least bits of the bands below it, and the least of these sums from each band on, for bounds.
    let mut last = [(0u8, NONE); 24];
    let mut bound = [NONE; 25];
    let mut run = [u16::MAX; 16];
    let mut z = NEVER;
    for b in (below.max(2)..=high).rev() {
        lower(&mut run, &cheapest[b]);
        z = zero[b].min(if empty[b] { z } else { NEVER });
        last[b] = small(&run, b, if z < NEVER { z as u32 } else { NONE });
        bound[b] = bound[b + 1].min(least[b] + last[b].1);
    }
    for c in &cheapest[low..below.max(2).min(high + 1)] {
        lower(&mut run, c);
    }
    let any = lanes_zero(&run);
    for b in (2..below.min(high + 1)).rev() {
        last[b] = best_from_sums(&plus(&minus(&total, &sums[b]), &any), max_from[b]);
        bound[b] = bound[b + 1].min(least[b] + last[b].1);
    }

    let mut ll = [NONE; 24];
    for b in 2..=high {
        ll[b] = least[b] + last[b].1;
    }

    // What is best: bits, tables, number of regions, bands of the first two, table of the last, the bands in which the start
    // may be.
    let mut best = (NONE, [0u8; 3], 0, 0usize, 0usize, 0u8, low, low);
    if first == 0 {
        best.0 = quad_min[0] as u32;
    }
    // Bounds from below: one table for all pairs up to the first start, and the least bits of the bands up to it.
    let one = if first > 0 { best_from_sums(&total, max_to[below]).1 } else { 0 };
    let floor = least[below.max(low)];
    // the first region up to each band, and the second with all the values above 1 that are left
    let mut firsts = [(0u8, NONE); 17];
    let mut rest = [0u32; 17];
    // three regions
    for r0 in 1..=most_first.min(high) {
        if r0 >= below {
            // the first region has all the values above 1; the others have none
            if one + bound[r0 + 1] - floor >= best.0 {
                continue;
            }
            let f = best_from_sums(&plus(&total, &lanes_zero(&to_edge[r0])), max_to[below].max((set[r0] > 0) as u16));
            firsts[r0] = f;
            let f_minus_l = f.1 - least[r0];
            for r1 in 1..=8.min(all - r0) {
                let b = r0 + r1;
                if b > high {
                    break;
                }
                if f_minus_l + ll[b] >= best.0 {
                    continue;
                }
                let mid = if set[b] == set[r0] { (0, 0) } else { best_small_diff(&to_edge[b], &to_edge[r0]) };
                let bits = f.1 + mid.1 + last[b].1;
                if bits < best.0 {
                    best = (bits, [f.0, mid.0, last[b].0], 3, r0, r1, last[b].0, b, high);
                }
            }
            continue;
        }
        if bound[r0 + 1] >= best.0 {
            continue;
        }
        let f = best_from_sums(&sums[r0], max_to[r0]);
        firsts[r0] = f;
        let f_minus_l = f.1 - least[r0];
        if f_minus_l + bound[r0 + 1] >= best.0 {
            continue;
        }
        let mut m = 0u16;
        let mut rem_sum = [0u64; 4];
        let mut have_rem = false;
        for r1 in 1..=8.min(all - r0) {
            let b = r0 + r1;
            if b > high {
                break;
            }
            m = m.max(max[b - 1]);
            let mid = if b < below {
                if f_minus_l + ll[b] >= best.0 {
                    continue;
                }
                best_from_sums(&minus(&sums[b], &sums[r0]), m)
            } else {
                // at least what the values above 1 take alone
                if !have_rem {
                    rem_sum = minus(&total, &sums[r0]);
                    have_rem = true;
                }
                if rest[r0] == 0 {
                    rest[r0] = best_from_sums(&rem_sum, max_from[r0]).1;
                }
                if f.1 + rest[r0] + ll[b] - floor >= best.0 {
                    continue;
                }
                best_from_sums(&plus(&rem_sum, &lanes_zero(&to_edge[b])), max_from[r0])
            };
            let bits = f.1 + mid.1 + last[b].1;
            if bits < best.0 {
                best = (bits, [f.0, mid.0, last[b].0], 3, r0, r1, last[b].0, b.max(low), high);
            }
        }
    }
    // two regions, of which the second may reach eight bands
    let mut run = [u16::MAX; 16];
    let mut done = low;
    for r0 in 1..=most_first.min(high) {
        let to = (r0 + 7).min(all - 1).min(high);
        if to < r0.max(low) {
            continue;
        }
        if r0 >= below {
            if one + least[r0] - floor >= best.0 {
                continue;
            }
            if firsts[r0].1 == NONE {
                firsts[r0] = best_from_sums(&plus(&total, &lanes_zero(&to_edge[r0])), max_to[below].max((set[r0] > 0) as u16));
            }
            let f = firsts[r0];
            if f.1 >= best.0 {
                continue;
            }
            let mut run = cheapest[r0];
            for c in &cheapest[r0 + 1..=to] {
                lower(&mut run, c);
            }
            let second = small(&run, r0, zeros(r0, to));
            if f.1 + second.1 < best.0 {
                best = (f.1 + second.1, [f.0, second.0, 0], 2, r0, 0, second.0, r0, to);
            }
            continue;
        }
        while done <= to {
            lower(&mut run, &cheapest[done]);
            done += 1;
        }
        if least[low] >= best.0 || run[0] >= NEVER {
            continue;
        }
        if firsts[r0].1 == NONE {
            firsts[r0] = best_from_sums(&sums[r0], max_to[r0]);
        }
        let f = firsts[r0];
        if f.1 + least[low] - least[r0] >= best.0 {
            continue;
        }
        if rest[r0] == 0 {
            rest[r0] = best_from_sums(&minus(&total, &sums[r0]), max_from[r0]).1;
        }
        if f.1 + rest[r0] >= best.0 {
            continue;
        }
        let second = best_from_sums(&plus(&minus(&total, &sums[r0]), &lanes_zero(&run)), max_from[r0]);
        if f.1 + second.1 < best.0 {
            best = (f.1 + second.1, [f.0, second.0, 0], 2, r0, 0, second.0, low, to);
        }
    }
    // one region, which may reach sixteen bands
    let to = (most_first - 1).min(high);
    if to >= low && one < best.0 {
        let mut run = cheapest[low];
        for c in &cheapest[low + 1..=to] {
            lower(&mut run, c);
        }
        let only = if first == 0 {
            small(&run, 0, zeros(0, to))
        } else if run[0] < NEVER {
            best_from_sums(&plus(&total, &lanes_zero(&run)), max_to[below])
        } else {
            (0, NONE)
        };
        if only.1 < best.0 {
            best = (only.1, [only.0, 0, 0], 1, 0, 0, only.0, low, to);
        }
    }

    // The start itself: the first of the cheapest for the table of the last region, in the first band that has such a one.
    let (bits, table, regions, r0, r1, t, from, to) = best;
    let mut at = 0;
    if regions > 0 {
        let lane = LANE[t as usize] as usize;
        let mut c = from;
        if t > 0 {
            for b in from + 1..=to {
                if cheapest[b][lane] < cheapest[c][lane] {
                    c = b;
                }
            }
        }
        let (k0, k1) = (starts[c].0 as usize, if t > 0 { starts[c].1 as usize } else { starts[to].1 as usize });
        let base = k0 - (c > low || first == 0) as usize;
        let len = &packed.small;
        let (mut sum, mut least) = (to_edge[c][lane] as u32, u32::MAX);
        for (k, &q) in quad_min.iter().enumerate().take(k1 + 1).skip(base) {
            if k >= k0 && q < NEVER && sum + (q as u32) < least {
                least = sum + q as u32;
                at = k;
            }
            if k < k1 {
                let i = first + 2 * k;
                let p = ((ix[i] << 1) | ix[i + 1]) as usize & 3;
                if t == 0 && p > 0 {
                    break;
                }
                sum += len[p].0[lane] as u32 * (t > 0) as u32;
            }
        }
    }
    let big = first + 2 * at;
    let quads = (end - big).div_ceil(4);
    let mut c = Coding { big_values: big / 2, quads, table, bits: bits as usize, ..Default::default() };
    if quads > 0 {
        let (q0, q1) = quad_bits_both(&ix[big..big + 4 * quads]);
        c.quad_table = (q1 < q0) as u8;
    }
    if big > 0 {
        // as few bands in the regions as will do
        let bands = e.iter().position(|&x| x >= big).unwrap();
        (c.region0, c.region1) = match regions {
            1 => (bands as u8 - 1, 0),
            2 => (r0 as u8 - 1, (bands - r0) as u8 - 1),
            _ => (r0 as u8 - 1, r1 as u8 - 1),
        };
    }
    c
}

/// The quads start right behind the last value above 1.
#[cfg(test)]
fn plan_first(packed: &Packed, ix: &[u16; 576], edges: Regions) -> Coding {
    plan_first_tail(packed, ix, edges).0
}

/// Like `plan`, skipping the full quad-start search when the 0/1 tail is short (`<= 24` lines).
pub fn plan_fast(packed: &Packed, ix: &[u16; 576], edges: Regions) -> Coding {
    let (end, first) = extent(ix);
    if end - first <= 24 {
        if let Some(c) = plan_at(packed, ix, edges, first, end) {
            return c;
        }
    }
    plan(packed, ix, edges)
}

/// Like `plan_first`, also returning the length `end - last_big` of the 0/1 tail.
pub fn plan_first_tail(packed: &Packed, ix: &[u16; 576], edges: Regions) -> (Coding, usize) {
    let (end, last_big) = extent(ix);
    let c = plan_at(packed, ix, edges, last_big, end).or_else(|| plan_at(packed, ix, edges, last_big + 2, end)).unwrap();
    (c, end - last_big)
}

/// Every legal start of the quads is tried; the first of the cheapest wins. Slow: the reference for `plan`.
#[cfg(test)]
fn plan_every(packed: &Packed, ix: &[u16; 576], edges: Regions) -> Coding {
    let (end, last_big) = extent(ix);
    let mut best: Option<Coding> = None;
    for big in (last_big..=end).step_by(2) {
        if let Some(c) = plan_at(packed, ix, edges, big, end) {
            if best.is_none_or(|b| c.bits < b.bits) {
                best = Some(c);
            }
        }
    }
    best.unwrap()
}

/// The cheapest regions and tables for pairs up to line `big` and quads from there to `end`. None if the quads do not fit.
#[inline(never)]
fn plan_at(packed: &Packed, ix: &[u16; 576], edges: Regions, big: usize, end: usize) -> Option<Coding> {
    let quads = (end - big).div_ceil(4);
    if big + 4 * quads > 576 {
        return None;
    }
    let tail = &ix[big..big + 4 * quads];
    let (a, b) = quad_bits_both(tail);
    let mut c = Coding { big_values: big / 2, quads, quad_table: (b < a) as u8, bits: a.min(b), ..Default::default() };
    if big == 0 {
        return Some(c);
    }
    let edges = match edges {
        Regions::Long(e) => e,
        Regions::Fixed(split) => {
            let cut = big.min(split);
            let (t0, n0) = packed.best_table(&ix[..cut]);
            let (t1, n1) = packed.best_table(&ix[cut..big]);
            c.table = [t0, t1, 0];
            c.bits += n0 + n1;
            return Some(c);
        }
    };
    // Cost of every table for every band, then try all pairs of boundaries.
    let bands = edges.iter().position(|&e| e >= big).unwrap();
    let mut max = [0u16; 22];
    let mut sums = [[0u64; 4]; 23]; // running totals; a granule stays below 2^16 in every lane
    let mut least = [0u32; 23];
    for b in 0..bands {
        let (from, to) = (edges[b], edges[b + 1].min(big));
        let (t, m) = packed.sum_all_u16(&ix[from..to]);
        max[b] = m;
        sums[b + 1] = [sums[b][0] + t[0], sums[b][1] + t[1], sums[b][2] + t[2], sums[b][3] + t[3]];
        least[b + 1] = least[b] + least_from_sums(&t, m);
    }
    let mut tail_best = [(0u8, 0u32); 23];
    let mut m_tail = 0u16;
    for a in (0..bands).rev() {
        m_tail = m_tail.max(max[a]);
        let d = [
            sums[bands][0] - sums[a][0],
            sums[bands][1] - sums[a][1],
            sums[bands][2] - sums[a][2],
            sums[bands][3] - sums[a][3],
        ];
        tail_best[a] = best_from_sums(&d, m_tail);
    }
    let mut best = u32::MAX;
    let mut m0 = 0u16;
    let max_r0 = 16.min(bands);
    for r0 in 1..=max_r0 {
        m0 = m0.max(max[r0 - 1]);
        let first = best_from_sums(&sums[r0], m0);
        if first.1 + least[bands] - least[r0] >= best {
            continue;
        }
        let max_r1 = 8.min(22 - r0);
        let mut m1 = 0u16;
        for r1 in 1..=max_r1 {
            let b = (r0 + r1).min(bands);
            if r0 + r1 - 1 < bands {
                m1 = m1.max(max[b - 1]);
            }
            let last = if b < bands { tail_best[b] } else { (0, 0) };
            if first.1 + least[b] - least[r0] + last.1 >= best {
                if b == bands {
                    break;
                }
                continue;
            }
            let mid = if r0 >= b {
                (0, 0)
            } else {
                let d = [
                    sums[b][0] - sums[r0][0],
                    sums[b][1] - sums[r0][1],
                    sums[b][2] - sums[r0][2],
                    sums[b][3] - sums[r0][3],
                ];
                best_from_sums(&d, m1)
            };
            let n = first.1 + mid.1 + last.1;
            if n < best {
                best = n;
                c.region0 = r0 as u8 - 1;
                c.region1 = r1 as u8 - 1;
                c.table = [first.0, mid.0, last.0];
            }
            if b == bands {
                break;
            }
        }
    }
    c.bits += best as usize;
    Some(c)
}

/// Write the values. `neg[i]` is `1` if `x[i]` has its sign bit set, `0` otherwise. `edges` as for `plan`.
pub fn write(w: &mut BitWriter, neg: &[u8; 576], ix: &[u16], c: &Coding, edges: Regions) {
    let big = c.big_values * 2;
    let cuts = match edges {
        Regions::Long(e) => {
            let a = c.region0 as usize + 1;
            [e[a].min(big), e[(a + c.region1 as usize + 1).min(22)].min(big), big]
        }
        Regions::Fixed(cut) => [cut.min(big), big, big],
    };
    let (mut acc, mut nbits) = w.state();
    // Real MP3 granules fit in <= 512 bytes (MAX_BITS = 4095); flush check only fires in synthetic unit tests.
    let mut buf = [0u8; 520];
    let mut blen = 0usize;
    macro_rules! put {
        ($val:expr, $bits:expr) => {{
            let b: u32 = $bits;
            acc = (acc << b) | ($val as u64);
            nbits += b;
            let flush = (nbits >= 32) as u32;
            let shift = nbits - (flush << 5);
            let word = ((acc >> shift) as u32).to_be_bytes();
            buf[blen..blen + 4].copy_from_slice(&word);
            blen += (flush as usize) << 2;
            nbits = shift;
            if blen >= 512 {
                w.bytes.extend_from_slice(&buf[..blen]);
                blen = 0;
            }
        }};
    }
    let mut i = 0;
    for (r, &cut) in cuts.iter().enumerate() {
        let t = c.table[r] as usize;
        if t == 0 {
            i = cut;
            continue;
        }
        let book = HUFF_BOOK[t] as usize;
        let codes = &HUFF_CODE[book];
        let lens = &HUFF_LEN[book];
        if t < 16 {
            for (pair, sg) in ix[i..cut].chunks_exact(2).zip(neg[i..cut].chunks_exact(2)) {
                let (a, b) = (pair[0], pair[1]);
                let k = (((a as usize) << 4) | (b as usize)) & 255;
                let sa = (a != 0) as u32;
                let sb = (b != 0) as u32;
                let mut val = codes[k] as u32;
                val = (val << sa) | (sg[0] as u32 & sa);
                val = (val << sb) | (sg[1] as u32 & sb);
                put!(val, lens[k] as u32 + sa + sb);
            }
            i = cut;
        } else {
            let lin = LINBITS[t] as u32;
            for (pair, sg) in ix[i..cut].chunks_exact(2).zip(neg[i..cut].chunks_exact(2)) {
                let (a, b) = (pair[0], pair[1]);
                let k = (((a.min(15) as usize) << 4) | (b.min(15) as usize)) & 255;
                let mut val = codes[k] as u32;
                let mut bits = lens[k] as u32;
                if a >= 15 {
                    val = (val << lin) | (a as u32 - 15);
                    bits += lin;
                }
                let sa = (a != 0) as u32;
                val = (val << sa) | (sg[0] as u32 & sa);
                bits += sa;
                put!(val, bits);
                let mut val2 = 0u32;
                let mut bits2 = 0u32;
                if b >= 15 {
                    val2 = b as u32 - 15;
                    bits2 = lin;
                }
                let sb = (b != 0) as u32;
                val2 = (val2 << sb) | (sg[1] as u32 & sb);
                bits2 += sb;
                if bits2 > 0 {
                    put!(val2, bits2);
                }
            }
            i = cut;
        }
    }
    let t = c.quad_table as usize;
    let qcodes = &QUAD_CODE[t];
    let qlens = &QUAD_LEN[t];
    let qend = big + 4 * c.quads;
    for (v, sg) in ix[big..qend].chunks_exact(4).zip(neg[big..qend].chunks_exact(4)) {
        let (v0, v1, v2, v3) = (v[0] as u32, v[1] as u32, v[2] as u32, v[3] as u32);
        let k = ((v0 << 3) | (v1 << 2) | (v2 << 1) | v3) as usize & 15;
        let mut val = qcodes[k] as u32;
        val = (val << v0) | (sg[0] as u32 & v0);
        val = (val << v1) | (sg[1] as u32 & v1);
        val = (val << v2) | (sg[2] as u32 & v2);
        val = (val << v3) | (sg[3] as u32 & v3);
        put!(val, qlens[k] as u32 + v0 + v1 + v2 + v3);
    }
    if blen > 0 {
        w.bytes.extend_from_slice(&buf[..blen]);
    }
    w.set_state(acc, nbits);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::SFB_LONG;

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((self.0 ^ self.0 >> 29).wrapping_mul(0xbf58476d1ce4e5b9) >> 20) % n as u64) as usize
        }
    }

    /// Stretches of large values, of ones of some density, and of zeros, in an order that granules have and in others.
    fn values(r: &mut Random) -> [u16; 576] {
        let mut ix = [0u16; 576];
        let kind = r.below(8);
        let mut i = 0;
        let mut most = [1usize, 2, 4, 8, 16, 40, 300, MAX_VALUE as usize + 1][r.below(8)];
        while i < 576 {
            let most_len = [3, 12, 60, 300][r.below(4)];
            let len = 1 + r.below(most_len);
            let fill = r.below(7);
            for v in ix[i..].iter_mut().take(len) {
                *v = match fill {
                    0 | 1 => 0,
                    2 => (r.below(12) == 0) as u16,
                    3 => (r.below(3) == 0) as u16,
                    4 => (r.below(4) > 0) as u16,
                    _ => r.below(most) as u16,
                }
            }
            i += len;
            if kind < 5 && r.below(3) == 0 {
                most = (most / 2).max(1);
            }
            if kind == 6 && r.below(4) == 0 {
                break;
            }
        }
        if kind == 7 {
            ix[r.below(576)..].fill(0);
        }
        ix
    }

    /// Reads what `write` wrote, from the fields that the side information carries.
    fn read(bytes: &[u8], c: &Coding, edges: Regions) -> ([i32; 576], usize) {
        let mut at = 0;
        let mut bit = || {
            at += 1;
            (bytes[(at - 1) / 8] >> (7 - (at - 1) % 8) & 1) as u32
        };
        let mut out = [0i32; 576];
        let big = c.big_values * 2;
        let cuts = match edges {
            Regions::Long(e) => [e[c.region0 as usize + 1], e[(c.region0 as usize + c.region1 as usize + 2).min(22)]],
            Regions::Fixed(cut) => [cut, 576],
        };
        let signed = |v: usize, bit: &mut dyn FnMut() -> u32| if v > 0 && bit() == 1 { -(v as i32) } else { v as i32 };
        for i in (0..big).step_by(2) {
            let t = c.table[(i >= cuts[0]) as usize + (i >= cuts[1]) as usize] as usize;
            if t == 0 {
                continue;
            }
            let book = HUFF_BOOK[t] as usize;
            let side = HUFF_SIDE[t] as usize;
            let (mut code, mut len, mut found) = (0u16, 0u8, None);
            while found.is_none() {
                code = code << 1 | bit() as u16;
                len += 1;
                assert!(len <= 19);
                found = (0..side * side).map(|v| ((v / side) << 4) | (v % side)).find(|&v| HUFF_LEN[book][v] == len && HUFF_CODE[book][v] == code);
            }
            let (mut x, mut y) = (found.unwrap() >> 4, found.unwrap() & 15);
            let more = |v: &mut usize, bit: &mut dyn FnMut() -> u32| {
                if *v == 15 {
                    *v += (0..LINBITS[t]).fold(0, |a, _| a << 1 | bit() as usize);
                }
            };
            more(&mut x, &mut bit);
            out[i] = signed(x, &mut bit);
            more(&mut y, &mut bit);
            out[i + 1] = signed(y, &mut bit);
        }
        for i in (big..big + 4 * c.quads).step_by(4) {
            let (mut code, mut len, mut found) = (0u8, 0u8, None);
            while found.is_none() {
                code = code << 1 | bit() as u8;
                len += 1;
                assert!(len <= 6);
                found = (0..16).find(|&v| QUAD_LEN[c.quad_table as usize][v] == len && QUAD_CODE[c.quad_table as usize][v] == code);
            }
            for j in 0..4 {
                out[i + j] = signed(found.unwrap() >> (3 - j) & 1, &mut bit);
            }
        }
        (out, at)
    }

    #[test]
    fn the_start_of_the_quads_is_the_best_and_the_values_come_back() {
        let packed = Packed::default();
        extern crate std; // test harness only, including no_std builds
        let env = |name: &str, or: usize| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or);
        let r = &mut Random(env("SEED", 1) as u64);
        let (mut gained, mut bits) = (0, [0usize; 2]);
        for case in 0..env("CASES", if cfg!(debug_assertions) { 3000 } else { 60_000 }) {
            let ix = values(r);
            let edges = [Regions::Long(&SFB_LONG[0]), Regions::Long(&SFB_LONG[1]), Regions::Long(&SFB_LONG[2]), Regions::Fixed(36), Regions::Fixed(54), Regions::Fixed(72), Regions::Fixed(108)][case % 7];
            let (c, every, before) = (plan(&packed, &ix, edges), plan_every(&packed, &ix, edges), plan_first(&packed, &ix, edges));
            assert_eq!(c.bits, every.bits, "case {case}: {c:?}, {every:?}");
            assert!(c.bits <= before.bits);
            gained += (c.bits < before.bits) as usize;
            bits = [bits[0] + c.bits, bits[1] + before.bits];
            let big = c.big_values * 2;
            assert!(big + 4 * c.quads <= 576 && c.big_values <= 288 && c.quad_table < 2);
            assert!(ix[big..].iter().all(|&v| v <= 1) && ix[big + 4 * c.quads..].iter().all(|&v| v == 0));
            assert!(c.table.iter().all(|&t| t != 4 && t != 14 && t < 32) && c.region0 < 16 && c.region1 < 8);
            let x: [f32; 576] = core::array::from_fn(|_| [1.0, -1.0][r.below(2)]);
            let neg: [u8; 576] = core::array::from_fn(|i| (x[i].to_bits() >> 31) as u8);
            let mut w = BitWriter::default();
            write(&mut w, &neg, &ix, &c, edges);
            assert_eq!(w.len(), c.bits, "case {case}: {c:?}");
            w.align();
            w.put(0, 32);
            let (back, used) = read(&w.bytes, &c, edges);
            assert_eq!(used, c.bits);
            for i in 0..576 {
                assert_eq!(back[i], if x[i] < 0.0 { -(ix[i] as i32) } else { ix[i] as i32 }, "case {case}, line {i}");
            }
        }
        assert!(gained > 0 && bits[0] < bits[1]);
    }
}
