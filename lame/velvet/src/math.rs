//! Elementary functions from basic arithmetic only. The standard library calls the platform's own, which
//! differ in the last digits; with these the encoder gives the same bytes everywhere.

use core::f64::consts::{FRAC_PI_2, LN_2, LOG2_E, SQRT_2};

/// IEEE-754 correctly rounded f64 square root (no_std compatible).
#[inline(always)]
pub fn sqrt64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        if x.is_nan() || x < 0.0 {
            return f64::NAN;
        }
        if x == 0.0 || x.is_infinite() {
            return x;
        }
        let bits = x.to_bits();
        let mut e = ((bits >> 52) & 0x7ff) as i32 - 1023;
        let mut m = bits & ((1u64 << 52) - 1);
        if e == -1023 {
            // subnormal
            let shift = m.leading_zeros() as i32 - 11;
            m <<= shift;
            e = -1022 - shift;
        } else {
            m |= 1u64 << 52;
        }
        if (e & 1) != 0 {
            m <<= 1;
            e -= 1;
        }
        let exp = (e >> 1) + 1023;
        // Exact integer square root of m * 2^54 (54 bits: 53 mantissa + 1 round bit)
        let target = (m as u128) << 54;
        let mut q: u128 = 0;
        let mut r: u128 = 0;
        for shift in (0..=53).rev() {
            r = (r << 2) | ((target >> (2 * shift)) & 3);
            let t = (q << 2) | 1;
            q <<= 1;
            if r >= t {
                r -= t;
                q |= 1;
            }
        }
        // q has 54 bits: top 53 bits are significand, LSB is half-ULP bit; r != 0 is sticky bit
        let sticky = r != 0;
        let round_up = (q & 1) != 0 && (sticky || (q & 2) != 0);
        let sig = (q >> 1) as u64 + round_up as u64;
        if sig >= (1u64 << 53) {
            f64::from_bits(((exp as u64 + 1) << 52) | ((sig >> 1) & ((1u64 << 52) - 1)))
        } else {
            f64::from_bits(((exp as u64) << 52) | (sig & ((1u64 << 52) - 1)))
        }
    }
}

/// Fast, accurate f32 square root (no_std compatible).
#[inline(always)]
pub fn sqrt32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        if x <= 0.0 || !x.is_finite() {
            return if x >= 0.0 { x } else { f32::NAN };
        }
        // Fast IEEE-754 initial guess + 2 Newton-Raphson iterations in f64 (exact to f32 precision).
        let guess = f32::from_bits(0x1fbd_1df5 + (x.to_bits() >> 1)) as f64;
        let xf = x as f64;
        let y = 0.5 * (guess + xf / guess);
        let y = 0.5 * (y + xf / y);
        let y = 0.5 * (y + xf / y);
        y as f32
    }
}

#[inline(always)]
pub fn floor64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.floor()
    }
    #[cfg(not(feature = "std"))]
    {
        if x.is_nan() || x.abs() >= 4_503_599_627_370_496.0 {
            return x;
        }
        let i = x as i64 as f64;
        if x < i { i - 1.0 } else { i }
    }
}

#[cfg(not(feature = "std"))]
#[inline(always)]
fn floor32(x: f32) -> f32 {
    if x.is_nan() || x.abs() >= 8_388_608.0 {
        return x;
    }
    let i = x as i32 as f32;
    if x < i { i - 1.0 } else { i }
}

#[inline(always)]
pub fn ceil32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.ceil()
    }
    #[cfg(not(feature = "std"))]
    {
        -floor32(-x)
    }
}

#[inline(always)]
pub fn ceil64(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.ceil()
    }
    #[cfg(not(feature = "std"))]
    {
        -floor64(-x)
    }
}

#[inline(always)]
pub fn round32(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.round()
    }
    #[cfg(not(feature = "std"))]
    {
        if x.is_nan() || x.abs() >= 8_388_608.0 {
            return x;
        }
        if x >= 0.0 {
            let f = floor32(x);
            if x - f >= 0.5 { f + 1.0 } else { f }
        } else {
            let c = ceil32(x);
            if c - x >= 0.5 { c - 1.0 } else { c }
        }
    }
}

/// 2^x
pub fn exp2(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    let x = x.clamp(-1000.0, 1000.0);
    let i = floor64(x + 0.5);
    let f = (x - i) * LN_2;
    let mut sum = 1.0;
    for k in (1..=14).rev() {
        sum = 1.0 + sum * f / k as f64;
    }
    f64::from_bits(((i as i64 + 1023) as u64) << 52) * sum
}

/// Logarithm to base 2 of a positive number; -1100 for 0 and below.
pub fn log2(x: f64) -> f64 {
    if x < f64::MIN_POSITIVE {
        return -1100.0;
    }
    let bits = x.to_bits();
    let mut e = (bits >> 52) as i64 - 1023;
    let mut m = f64::from_bits(bits & ((1 << 52) - 1) | 1023 << 52);
    if m > SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let mut sum = 0.0;
    for k in (0..12).rev() {
        sum = sum * s * s + 1.0 / (2 * k + 1) as f64;
    }
    e as f64 + 2.0 * s * sum * LOG2_E
}

pub fn exp(x: f64) -> f64 {
    exp2(x * LOG2_E)
}

/// x^y for x >= 0
pub fn pow(x: f64, y: f64) -> f64 {
    if x <= 0.0 {
        return if y == 0.0 { 1.0 } else { 0.0 };
    }
    exp2(y * log2(x))
}

pub fn sin(x: f64) -> f64 {
    let n = floor64(x / FRAC_PI_2 + 0.5);
    let f = x - n * FRAC_PI_2;
    let series = |first: f64, from: i32| {
        // the terms alternate in sign and step by two powers
        let (mut term, mut sum, mut k) = (first, first, from);
        while k < 22 {
            term *= -f * f / ((k + 1) * (k + 2)) as f64;
            sum += term;
            k += 2;
        }
        sum
    };
    match (n as i64).rem_euclid(4) {
        0 => series(f, 1),
        1 => series(1.0, 0),
        2 => -series(f, 1),
        _ => -series(1.0, 0),
    }
}

pub fn cos(x: f64) -> f64 {
    sin(x + FRAC_PI_2)
}

/// 10^(x / 10): a ratio of powers from decibels.
pub fn db(x: f32) -> f32 {
    exp2(x as f64 * (0.1 * core::f64::consts::LOG2_10)) as f32
}

/// The same functions for f32.
pub trait Portable {
    fn p_exp2(self) -> Self;
    fn p_log2(self) -> Self;
    fn p_pow(self, y: Self) -> Self;
}

impl Portable for f32 {
    fn p_exp2(self) -> f32 {
        exp2(self as f64) as f32
    }
    fn p_log2(self) -> f32 {
        log2(self as f64) as f32
    }
    fn p_pow(self, y: f32) -> f32 {
        pow(self as f64, y as f64) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agrees_with_the_standard_library() {
        let close = |a: f64, b: f64| assert!((a - b).abs() <= 1e-13 * b.abs().max(1.0), "{a} {b}");
        for i in -4000..4000 {
            let x = i as f64 * 0.01237;
            close(exp2(x) / x.exp2(), 1.0);
            close(sin(x), x.sin());
            close(cos(x), x.cos());
            let y = 1.0113f64.powi(i);
            close(log2(y), y.log2());
            close(pow(y, 0.73) / y.powf(0.73), 1.0);
        }
        assert_eq!((pow(0.0, 0.5), pow(0.0, 0.0), exp2(0.0), log2(1.0), sin(0.0), cos(0.0)), (0.0, 1.0, 1.0, 0.0, 0.0, 1.0));
    }
}
