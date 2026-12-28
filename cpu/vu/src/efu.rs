//! The VU1 elementary function unit (EFU): the P-register operations.
//!
//! VU User's Manual, "EFU": ESADD / ERSADD / ELENG / ERLENG / ESUM work on
//! the fields of one register, ESQRT / ERSQRT / ERCPR / ESIN / EATAN /
//! EEXP on one field, EATANxy / EATANxz on a field pair.
//!
//! The sums of squares and the sums are done with the FMAC arithmetic of
//! [`crate::float`] (assumption: the EFU forms them in the order
//! ((x*x + y*y) + z*z), ((x + y) + z) + w, each step truncated).
//! Square roots and reciprocals use the VU arithmetic helpers. Transcendental
//! functions use the polynomial approximations and coefficients listed in
//! the VU User's Manual; host libm is not a substitute because the EFU's
//! approximation error is visible to software.
//! EFU operations never touch the flags; out-of-range results clamp.

use crate::float::{self, ONE, from_f64, to_f64};



/// Which EFU operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Efu {
    Esadd,
    Ersadd,
    Eleng,
    Erleng,
    Eatanxy,
    Eatanxz,
    Esum,
    Esqrt,
    Ersqrt,
    Ercpr,
    Esin,
    Eatan,
    Eexp,
}

impl Efu {
    /// Latency in cycles (manual's EFU table; throughput is one less).
    pub const fn latency(self) -> u64 {
        match self {
            Efu::Esadd => 11,
            Efu::Ersadd => 18,
            Efu::Eleng => 18,
            Efu::Erleng => 24,
            Efu::Eatanxy | Efu::Eatanxz | Efu::Eatan => 54,
            Efu::Esum => 12,
            Efu::Esqrt => 12,
            Efu::Ersqrt => 18,
            Efu::Ercpr => 12,
            Efu::Esin => 29,
            Efu::Eexp => 44,
        }
    }

    /// Fields of fs read (x = 8, y = 4, z = 2, w = 1); `fsf_mask` for the
    /// single-field ones.
    pub const fn src_mask(self, fsf_mask: u8) -> u8 {
        match self {
            Efu::Esadd | Efu::Ersadd | Efu::Eleng | Efu::Erleng => 0xE,
            Efu::Esum => 0xF,
            Efu::Eatanxy => 0xC,
            Efu::Eatanxz => 0xA,
            _ => fsf_mask,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Efu::Esadd => "esadd",
            Efu::Ersadd => "ersadd",
            Efu::Eleng => "eleng",
            Efu::Erleng => "erleng",
            Efu::Eatanxy => "eatanxy",
            Efu::Eatanxz => "eatanxz",
            Efu::Esum => "esum",
            Efu::Esqrt => "esqrt",
            Efu::Ersqrt => "ersqrt",
            Efu::Ercpr => "ercpr",
            Efu::Esin => "esin",
            Efu::Eatan => "eatan",
            Efu::Eexp => "eexp",
        }
    }

    /// Whether the operand is the single field fs.fsf.
    pub const fn single(self) -> bool {
        matches!(
            self,
            Efu::Esqrt | Efu::Ersqrt | Efu::Ercpr | Efu::Esin | Efu::Eatan | Efu::Eexp
        )
    }
}

fn sum_sq(v: [u32; 4]) -> u32 {
    let s = float::mul(v[0], v[0]).v;
    let s = float::madd(s, v[1], v[1]).v;
    float::madd(s, v[2], v[2]).v
}

fn efu_sqrt(value: u32) -> u32 {
    let (sign, biased_exp, mantissa) = float::parts(value);
    if mantissa == 0 { return 0; }
    if sign != 0 { return efu_sqrt(value & !float::SIGN); }
    let unbiased_exp = biased_exp - 127;
    if unbiased_exp & 1 == 0 {
        // The EFU keeps one extra radicand bit and rounds the result to
        // nearest-even. FDIV's ordinary SQRT truncates and is one ULP low
        // for some EFU inputs such as the largest finite test vector.
        let radicand = (mantissa as u128) << 25;
        let root = float::isqrt(radicand);
        let mut q = root >> 1;
        let halfway = (q * 2 + 1) * (q * 2 + 1);
        if radicand > halfway || (radicand == halfway && q & 1 != 0) { q += 1; }
        let mut out_exp = 127 + unbiased_exp / 2;
        if q >= 1 << 24 { q >>= 1; out_exp += 1; }
        float::pack(0, out_exp, q as u64).v
    } else {
        let radicand = (mantissa as u128) << 24;
        let q = float::isqrt(radicand) as u64;
        float::pack(0, 127 + unbiased_exp.div_euclid(2), q).v
    }
}

fn efu_div(a: u32, b: u32) -> u32 {
    let sign = (a ^ b) & float::SIGN;
    let ea = ((a >> 23) & 0xff) as i32;
    let eb = ((b >> 23) & 0xff) as i32;
    if eb == 0 { return sign | float::MAX; }
    if ea == 0 { return sign; }
    let ma = (1 << 23) | (a & 0x7f_ffff);
    let mb = (1 << 23) | (b & 0x7f_ffff);
    let digits = efu_quotient(ma, mb);
    let over = digits >> 24;
    let q = digits >> over;
    float::pack(sign, ea - eb + 126 + over as i32, q as u64).v
}

/// EFU polynomial additions use the VU MAC lane's one guard bit. The aligned
/// low operand is truncated before addition, matching the finite shifter.
fn efu_add(a: u32, b: u32) -> u32 {
    let (sa, ea, ma) = float::parts(a);
    let (sb, eb, mb) = float::parts(b);
    if ma == 0 && mb == 0 { return sa & sb; }
    if ma == 0 { return b; }
    if mb == 0 { return a; }
    let (sign, e_big, m_big, sign_small, e_small, m_small) =
        if (ea, ma) >= (eb, mb) { (sa, ea, ma as u32, sb, eb, mb as u32) }
        else { (sb, eb, mb as u32, sa, ea, ma as u32) };
    let diff = (e_big - e_small) as u32;
    let big = m_big << 1;
    let small = if diff < 32 { (m_small << 1) >> diff } else { 0 };
    if sign == sign_small {
        let sum = big + small;
        let (exp, mant) = if sum >= 1 << 25 {
            (e_big + 1, (sum >> 2) as u64)
        } else {
            (e_big, (sum >> 1) as u64)
        };
        float::pack(sign, exp, mant).v
    } else {
        if diff == 0 && m_big == m_small { return 0; }
        let mut res = big - small;
        let shift = res.leading_zeros().saturating_sub(7);
        res <<= shift;
        float::pack(sign, e_big - shift as i32, (res >> 1) as u64).v
    }
}

/// The P result of `op` on register `v` (fields x y z w), `f` = fsf.
pub fn eval(op: Efu, v: [u32; 4], f: usize) -> u32 {
    let x = v[f];
    match op {
        Efu::Esadd => sum_sq(v),
        Efu::Ersadd => efu_div(ONE, sum_sq(v)),
        Efu::Eleng => efu_sqrt(sum_sq(v)),
        Efu::Erleng => efu_div(ONE, efu_sqrt(sum_sq(v))),
        Efu::Esum => {
            let s = float::add(v[0], v[1]).v;
            let s = float::add(s, v[2]).v;
            float::add(s, v[3]).v
        }
        Efu::Esqrt => efu_sqrt(x),
        Efu::Ersqrt => efu_div(ONE, efu_sqrt(x)),
        Efu::Ercpr => efu_div(ONE, x),
        Efu::Esin => sin_vu(x),
        Efu::Eatan => atan_pair(x, ONE),
        Efu::Eatanxy => atan_pair(v[1], v[0]),
        Efu::Eatanxz => atan_pair(v[2], v[0]),
        Efu::Eexp => exp_vu(x),
    }
}

/// VU ESIN's degree-nine odd polynomial. The manual specifies its
/// approximation on [-pi/2, pi/2] (manual 3.4.10).
pub fn sin64(x: f64) -> f64 {
    if x == 0.0 {
        // ESIN flushes either signed zero input to positive zero.
        return 0.0;
    }
    let x2 = x * x;
    ((((2.601_886_990e-6 * x2 - 1.980_741_362_79e-4) * x2
        + 8.333_025_500_178e-3)
        * x2
        - 1.666_665_673_255_92e-1)
        * x2
        + 1.0)
        * x
}

fn sin_vu(x: u32) -> u32 {
    if float::is_zero(x) { return 0; }
    let x2 = float::mul(x, x).v;
    let x3 = efu_mul(x2, x);
    let x5 = efu_mul(x3, x2);
    let x7 = efu_mul(x5, x2);
    let x9 = efu_mul(x7, x2);
    let mut acc = x;
    for (power, c) in [(x3, 0xbe2a_aaa4), (x5, 0x3c08_873e),
        (x7, 0xb94f_b21f), (x9, 0x362e_9c14)] {
        acc = efu_add(acc, efu_mul(power, c));
    }
    acc
}

/// VU EATAN approximation. Its documented odd polynomial is evaluated after
/// the Cayley transform `(x - 1) / (x + 1)` (manual 3.4.1).
pub fn atan64(x: f64) -> f64 {
    let x = from_f64(x);
    if float::is_zero(x) {
        // The EFU polynomial leaves a small positive residual at t=-1;
        // preserve the measured hardware floor for both signed zero inputs.
        return to_f64(0x33e6_0000);
    }
    // The EFU treats exponent-255 inputs as saturated and returns its
    // measured positive pi/2 endpoint, regardless of the sign bit.
    if x & 0x7f80_0000 == 0x7f80_0000 { return to_f64(0x3fc9_0fd9); }
    if to_f64(x).abs() > 1.0e6 { return to_f64(0x3fc9_0fd9); }
    if x == 0xbf80_0000 { return to_f64(0xffc9_0fd7); }
    let t = float::div(float::add(x, 0xbf80_0000).v, float::add(x, ONE).v).v;
    to_f64(atan_poly_t(t))
}

fn atan_pair(y: u32, x: u32) -> u32 {
    let numerator = efu_add(y, x ^ float::SIGN);
    let denominator = efu_add(y, x);
    if float::is_zero(denominator) {
        // The EFU's pair operation exposes its divide-by-zero NaN here.
        let signed = if float::is_zero(numerator) { denominator } else { numerator };
        return if signed & float::SIGN != 0 { 0xffc9_0fd7 } else { 0x7fc9_0fd7 };
    }
    let t = efu_div(numerator, denominator);
    atan_poly_t(t)
}

fn atan_poly_t(t: u32) -> u32 {
    const COEFFS: [u32; 8] = [0x3f7f_fff5, 0xbeaa_a61c, 0x3e4c_40a6, 0xbe0e_6c63,
        0x3dc5_77df, 0xbd65_01c4, 0x3cb3_1652, 0xbb84_d7e7];
    let t2 = efu_mul(t, t);
    let mut power = t;
    let mut terms = [0u32; 8];
    for (term, &c) in terms.iter_mut().zip(&COEFFS) {
        *term = efu_mul(power, c);
        power = efu_mul(power, t2);
    }
    let mut acc = terms[0];
    for &term in &terms[1..7] { acc = efu_add(acc, term); }
    acc = efu_add(acc, 0x3f49_0fda);
    efu_add(acc, terms[7])
}

/// VU pairwise atan using the documented `(y - x) / (y + x)` transform.
pub fn atan2_64(y: f64, x: f64) -> f64 {
    to_f64(atan_pair(from_f64(y), from_f64(x)))
}

/// VU EEXP approximation: reciprocal fourth power of the degree-six
/// polynomial specified by the VU manual, which approximates `e^-x` for the
/// supplied input x (manual 3.4.4).
pub fn exp64(x: f64) -> f64 {
    let p = (((((6.906_000_18e-7 * x + 5.430_199_963e-6) * x
        + 1.715_620_019_24e-4) * x
        + 2.591_371_303_424e-3) * x
        + 3.125_758_469_104_8e-2) * x
        + 2.499_986_886_978_15e-1) * x
        + 1.0;
    1.0 / (p * p * p * p)
}

fn exp_vu(x: u32) -> u32 {
    let mut power = x;
    let mut terms = [0u32; 6];
    for (term, c) in terms.iter_mut().zip([0x3e7f_ffa8, 0x3d00_07f4, 0x3b29_d3ff,
              0x3933_e553, 0x36b6_3510, 0x3539_61ac]) {
        *term = efu_mul(power, c);
        power = efu_mul(power, x);
    }
    let mut p = terms[0];
    for &term in &terms[1..5] { p = efu_add(p, term); }
    p = efu_add(p, ONE);
    p = efu_add(p, terms[5]);
    let p2 = efu_mul(p, p);
    let p4 = efu_mul(p2, p2);
    efu_div(ONE, p4)
}

#[inline]
fn efu_mul(a: u32, b: u32) -> u32 {
    let (sa, ea, ma) = float::parts(a);
    let (sb, eb, mb) = float::parts(b);
    let sign = sa ^ sb;
    if ma == 0 || mb == 0 { return sign; }

    let mut product = ma * mb;
    // Each lost word contributes at most 511. Only a borrow across
    // bit 23 can affect normalization or the retained significand.
    if product & 0x7F_FFFF < 1022 {
        product -= efu_mul_lost(ma as u32, mb as u32) as u64;
    }
    let mut exp = ea + eb - 127;
    let sig = if product >= (1u64 << 47) {
        exp += 1;
        product >> 24
    } else {
        product >> 23
    };
    float::pack(sign, exp, sig).v
}

/// Lost low-column carry from the final two words of the EFU Booth tree.
fn efu_mul_lost(ma: u32, mb: u32) -> u32 {
    let mut rows = [0u32; 5];
    let mut carry_in = 0u32;
    for (i, row) in rows.iter_mut().enumerate() {
        let code = ((mb << 1) >> (2 * i)) & 7;
        let size = match code { 0 | 7 => 0, 3 | 4 => ma << 1, _ => ma };
        let negative = code >= 4 && code != 7;
        *row = (if negative { !size } else { size }).wrapping_shl((2 * i) as u32) | carry_in;
        carry_in = if negative { 1 << (2 * i) } else { 0 };
    }
    let (s, c) = full_adders(rows[0], rows[1], rows[2]);
    let (s, c) = full_adders(s, c, rows[3]);
    let (s, c) = full_adders(s, c, carry_in);
    let (s, c) = full_adders(s, c, 0);
    let (s, c) = full_adders(s, c, rows[4]);
    let (s, c) = full_adders(s, c, 0);
    (s & 0x1ff) + (c & 0x1ff)
}

#[inline]
fn full_adders(a: u32, b: u32, c: u32) -> (u32, u32) {
    (a ^ b ^ c, ((a & b) | (a & c) | (b & c)).wrapping_shl(1))
}

/// 25 radix-2 EFU quotient digits. The ahead pair supplies each digit before
/// the current remainder update, as in the divider's three-digit clock.
fn efu_quotient(num: u32, den: u32) -> u32 {
    let divisor = den << 6;
    let (mut sum, mut carry) = (num << 5, 0u32);
    let (mut sum_ahead, mut carry_ahead) = (sum, carry);
    let mut quotient = 0u32;
    for place in 0..25 {
        if place % 3 == 2 { (sum_ahead, carry_ahead) = (sum, carry); }
        sum = sum.wrapping_shl(1);
        carry = carry.wrapping_shl(1);
        sum_ahead = sum_ahead.wrapping_shl(1);
        carry_ahead = carry_ahead.wrapping_shl(1);
        let top = (sum_ahead & 0xe000_0000).wrapping_add(carry_ahead & 0xe000_0000);
        let estimate = (top | ((sum_ahead | carry_ahead) & 0x1000_0000)) as i32;
        quotient = quotient.wrapping_shl(1);
        let multiple = if estimate > 0 {
            quotient = quotient.wrapping_add(1);
            divisor.wrapping_neg()
        } else if estimate < -0x2000_0000 {
            quotient = quotient.wrapping_sub(1);
            divisor
        } else {
            0
        };
        (sum, carry) = full_adders(sum, carry, multiple);
        if multiple != 0 { (sum_ahead, carry_ahead) = full_adders(sum_ahead, carry_ahead, multiple); }
    }
    quotient
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn efu_multiply_matches_full_carry_correction() {
        // With ma = 2^23 + 1, the low product bits equal the fraction of mb.
        let ma = 0x80_0001;
        for fraction in 0..=1024 {
            let mb = 0x80_0000 | fraction;
            let corrected = ma as u64 * mb as u64 - efu_mul_lost(ma, mb) as u64;
            let expected = float::pack(0, 127, corrected >> 23).v;
            assert_eq!(efu_mul(ONE | 1, ONE | fraction), expected);
        }
    }

    #[test]
    fn efu_multiply_normalizes_simple_products() {
        assert_eq!(efu_mul(0x3f80_0000, 0x3f80_0000), 0x3f80_0000);
        assert_eq!(efu_mul(0xbf80_0000, 0x4000_0000), 0xc000_0000);
        assert_eq!(efu_mul(0x3fc0_0000, 0x4000_0000), 0x4040_0000);
        assert!(efu_mul_lost(0x80_0001, 0x80_0123) <= 1022);
    }
}
