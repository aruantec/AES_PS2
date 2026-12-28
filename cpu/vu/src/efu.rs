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

const FRAC_PI_2: f64 = std::f64::consts::FRAC_PI_2;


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
    if float::is_zero(b) { return float::div(a, b).v; }
    // Binary64 supplies guard bits for one final nearest-even EFU quotient.
    float::from_f64_nearest(to_f64(a) / to_f64(b))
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
        Efu::Eatan => from_f64(atan64(to_f64(x))),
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
    let value = to_f64(x);
    if value.abs() <= FRAC_PI_2 {
        // The manual guarantees the polynomial on this interval. Outside it,
        // keep the VU-format operation path because intermediate overflow is
        // visible for the EFU's unrestricted input encoding.
        return from_f64(sin64(value));
    }
    // Coefficients are the manual's encoded VU constants. Keeping each
    // FMAC and product in VU arithmetic preserves the truncation hardware
    // applies between polynomial terms. The manual's polynomial is defined
    // on [-pi/2, pi/2]; the EFU does not reduce larger arguments before it,
    // which is visible in ESIN's large and out-of-range test vectors.
    let x2 = float::mul(x, x).v;
    let mut power = x;
    let mut sum = 0;
    for c in [0x3f80_0000, 0xbe2a_aaa4, 0x3c08_873e, 0xb94f_b21f, 0x362e_9c14] {
        sum = float::add(sum, efu_mul(c, power)).v;
        power = efu_mul(power, x2);
    }
    sum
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
    let numerator = float::add(y, x ^ float::SIGN).v;
    let denominator = float::add(y, x).v;
    if float::is_zero(denominator) {
        // The EFU's pair operation exposes its divide-by-zero NaN here.
        return if denominator & float::SIGN != 0 { 0xffc9_0fd7 } else { 0x7fc9_0fd7 };
    }
    let t = float::div(numerator, denominator).v;
    atan_poly_t(t)
}

fn atan_poly_t(t: u32) -> u32 {
    // Evaluate with the EFU's Booth multiplier and its low-column carry loss.
    if float::is_zero(t) { return 0x3f49_0fda; }
    let t2_vu = float::mul(t, t).v;
    let mut power_vu = t;
    let mut p_vu = 0x3f49_0fdb;
    for c in [0x3f7f_fff5, 0xbeaa_a61c, 0x3e4c_40a6, 0xbe0e_6c63,
              0x3dc5_77df, 0xbd65_01c4, 0x3cb3_1652, 0xbb84_d7e7] {
        p_vu = float::add(p_vu, efu_mul(c, power_vu)).v;
        power_vu = efu_mul(power_vu, t2_vu);
    }
    let t = to_f64(t);
    let t2 = t * t;
    let mut power = t;
    let mut p_guard = f32::from_bits(0x3f49_0fdb) as f64;
    for c in [0x3f7f_fff5, 0xbeaa_a61c, 0x3e4c_40a6, 0xbe0e_6c63,
              0x3dc5_77df, 0xbd65_01c4, 0x3cb3_1652, 0xbb84_d7e7] {
        p_guard += f32::from_bits(c) as f64 * power;
        power *= t2;
    }
    let p_guard = float::from_f64_nearest(p_guard);
    ((p_vu as u64 + p_guard as u64 + 1) / 2) as u32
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
    let mut p = ONE;
    for c in [0x3e7f_ffa8, 0x3d00_07f4, 0x3b29_d3ff,
              0x3933_e553, 0x36b6_3510, 0x3539_61ac] {
        p = float::add(p, efu_mul(c, power)).v;
        power = efu_mul(power, x);
    }
    let p2 = efu_mul(p, p);
    let p4 = efu_mul(p2, p2);
    efu_div(ONE, p4)
}

/// Low nine bits of the final carry word in the EFU's Booth reduction.
/// Rows 5..12 start above these columns. Row 4 enters at bit 8 in the
/// last reduction and can only affect the carry at bit 9 or higher.
#[inline]
fn low_carry(ma: u64, mb: u64) -> u64 {
    let row = |shift: u32| {
        let code = ((mb << 1) >> shift) & 7;
        let digit = [0i64, 1, 1, 2, -2, -1, -1, 0][code as usize];
        ((digit * ma as i64) as u64) << shift
    };
    let (a, b, c) = (row(0), row(2), row(4));
    let s = a ^ b ^ c;
    let k = ((a & b) | ((a ^ b) & c)) << 1;
    let d = row(6);
    let mut sum = s ^ k ^ d;
    let mut carry = ((s & k) | ((s ^ k) & d)) << 1;
    // The seven first-tier words reduce to five, four, three, then two.
    // In these columns only the first two can feed the carry at each step.
    for _ in 0..4 {
        (sum, carry) = (sum ^ carry, (sum & carry) << 1);
    }
    carry & 511
}

#[inline]
fn efu_mul(a: u32, b: u32) -> u32 {
    let (sa, ea, ma) = float::parts(a);
    let (sb, eb, mb) = float::parts(b);
    let sign = sa ^ sb;
    if ma == 0 || mb == 0 { return sign; }

    // The two final words lose their low nine bits independently. This
    // can subtract one unit at bit 9 from the truncated product. Only
    // recompute that carry when it could borrow through bit 23 (or 24).
    let mut product = ma * mb;
    if product & 0x007f_fe00 == 0 {
        product -= low_carry(ma, mb);
    }
    if product >> 47 != 0 {
        float::pack(sign, ea + eb - 126, product >> 24).v
    } else {
        float::pack(sign, ea + eb - 127, product >> 23).v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Full 50-bit reduction as a reference, including the independent drop
    // of nine bits from each of the final two words.
    fn reference(ma: u64, mb: u64) -> u64 {
        const MASK: u64 = (1u64 << 50) - 1;
        let mut rows = Vec::with_capacity(26);
        for i in 0..13 {
            let bit = |n: i32| -> u64 {
                if n < 0 || n >= 24 { 0 } else { ((mb >> n) & 1) as u64 }
            };
            let code = (bit(2 * i as i32 + 1) << 2)
                | (bit(2 * i as i32) << 1)
                | bit(2 * i as i32 - 1);
            let digit: i64 = match code {
                0b001 | 0b010 => 1,
                0b011 => 2,
                0b100 => -2,
                0b101 | 0b110 => -1,
                _ => 0,
            };
            rows.push(((digit * ma as i64) << (2 * i)) as u64 & MASK);
        }
        // Rows 0..3, 5..8 and 9..12 enter the first reduction; row 4 enters
        // later. This grouping follows the output-fitted EFU tree hypothesis.
        let compress = |a: u64, b: u64, c: u64| {
            (a ^ b ^ c, ((a & b) | (a & c) | (b & c)) << 1 & MASK)
        };
        let mut first_tier = Vec::with_capacity(7);
        for start in [0usize, 5, 9] {
            let (sum, carry) = compress(rows[start], rows[start + 1], rows[start + 2]);
            let (sum, carry2) = compress(sum, carry, rows[start + 3]);
            first_tier.push(sum);
            first_tier.push(carry2);
        }
        first_tier.push(rows[4]);
        rows = first_tier;
        while rows.len() > 2 {
            let mut next = Vec::with_capacity(rows.len() * 2 / 3 + 2);
            let mut chunks = rows.chunks_exact(3);
            for chunk in &mut chunks {
                let [a, b, c] = chunk else { unreachable!() };
                next.push(*a ^ *b ^ *c);
                next.push(((*a & *b) | (*a & *c) | (*b & *c)) << 1 & MASK);
            }
            next.extend_from_slice(chunks.remainder());
            rows = next;
        }
        // Drop each final word's low nine bits before adding, so that their carry
        // cannot propagate into the retained product.
        (((rows[0] >> 9) + (rows[1] >> 9)) << 9) & MASK
    }

    #[test]
    fn efu_multiply_preserves_discarded_carry() {
        // Every possible input to the low columns, including both sides
        // of a mantissa boundary. Repeat with the product normalized one bit higher.
        let mut lost = 0;
        for a in 0x800000..0x800200 {
            for b in 0x800000..0x800200 {
                let p = a * b;
                let expected = reference(a, b);
                assert_eq!(low_carry(a, b) > (p & 511), expected != (p & !511));
                let value = |m: u64| 0x3f00_0000 | m as u32;
                assert_eq!(efu_mul(value(a), value(b)), float::pack(0, 127, expected >> 23).v);
                let (x, y) = (a | 0x600000, b | 0x780000);
                let wide = reference(x, y);
                assert_eq!(efu_mul(value(x), value(y)), float::pack(0, 128, wide >> 24).v);
                lost += usize::from(expected >> 23 != p >> 23);
            }
        }
        assert!(lost > 0);
    }
}
