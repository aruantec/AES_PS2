//! PS2 single-precision arithmetic, done on the bit patterns.
//!
//! VU User's Manual, "Floating-Point Operations": the format is IEEE 754
//! single precision without the special values. An exponent field of 0 is
//! zero (a denormal reads as zero of its sign), an exponent field of 255 is
//! an ordinary number (0x7FFF_FFFF is the largest magnitude, about
//! 2^128), there is no NaN and no infinity. Results round toward zero
//! (truncation). A result above the largest magnitude becomes the largest
//! magnitude of its sign and raises O; a result below the smallest normal
//! becomes zero of its sign and raises U.
//!
//! Everything here is integer arithmetic, so every host computes the same
//! bits whatever its float environment (denormal modes, x87, FMA).

pub const SIGN: u32 = 0x8000_0000;
/// The largest magnitude, a normal number on the PS2.
pub const MAX: u32 = 0x7FFF_FFFF;
pub const ONE: u32 = 0x3F80_0000;

/// One field's result with its overflow / underflow outcome.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FRes {
    pub v: u32,
    pub o: bool,
    pub u: bool,
}

impl FRes {
    pub const fn plain(v: u32) -> Self {
        Self {
            v,
            o: false,
            u: false,
        }
    }
    /// Z flag: the (flushed) result is zero. An underflow therefore sets
    /// Z together with U (assumption: the manual defines Z on the result
    /// value, and the flushed value is zero).
    pub fn z(&self) -> bool {
        self.v & MAX == 0
    }
    /// S flag: the result's sign bit (assumption: also for a -0 that comes
    /// from an underflow of a negative value).
    pub fn s(&self) -> bool {
        self.v & SIGN != 0
    }
}

/// Splits a value into sign bit, biased exponent and 24-bit mantissa with
/// the hidden bit. Zero and denormals give mantissa 0.
#[inline]
pub fn parts(x: u32) -> (u32, i32, u64) {
    let s = x & SIGN;
    let e = ((x >> 23) & 0xFF) as i32;
    if e == 0 {
        (s, 0, 0)
    } else {
        (s, e, ((x & 0x7F_FFFF) | 0x80_0000) as u64)
    }
}

/// Zero or denormal (both read as zero).
#[inline]
pub fn is_zero(x: u32) -> bool {
    x & 0x7F80_0000 == 0
}

/// Builds a result from a sign, a biased exponent and a mantissa whose
/// hidden bit is bit 23, clamping out-of-range exponents.
#[inline]
pub fn pack(s: u32, e: i32, mant: u64) -> FRes {
    if e > 255 {
        FRes {
            v: s | MAX,
            o: true,
            u: false,
        }
    } else if e < 1 {
        FRes {
            v: s,
            o: false,
            u: true,
        }
    } else {
        FRes::plain(s | (e as u32) << 23 | (mant as u32 & 0x7F_FFFF))
    }
}

/// Alignment of the smaller addend, with selectable treatment for bits
/// shifted beyond the retained precision.
#[inline]
fn align_smaller(m: u64, d: u32, drop_shifted_bits: bool) -> u64 {
    // 24 mantissa bits plus 39 guard bits leave the top bit for carry.
    let lo = m << 39;
    if d >= 63 {
        if drop_shifted_bits { 0 } else { 1 }
    } else {
        let v = lo >> d;
        if !drop_shifted_bits && v << d != lo { v | 1 } else { v }
    }
}

pub fn add(a: u32, b: u32) -> FRes {
    add_impl(a, b, false)
}

/// EE scalar ADD/SUB discard the smaller operand's shifted-out bits at the
/// adder boundary; other PS2 arithmetic paths retain the sticky bit.
pub fn add_no_sticky(a: u32, b: u32) -> FRes {
    add_impl(a, b, true)
}

fn add_impl(a: u32, b: u32, drop_shifted_bits: bool) -> FRes {
    let (sa, ea, ma) = parts(a);
    let (sb, eb, mb) = parts(b);
    if ma == 0 && mb == 0 {
        // (+0)+(+0) = +0, (-0)+(-0) = -0, mixed = +0 (round toward zero).
        return FRes::plain(sa & sb);
    }
    if ma == 0 {
        return FRes::plain(b);
    }
    if mb == 0 {
        return FRes::plain(a);
    }
    let (s, e_hi, m_hi, e_lo, m_lo) = if (ea, ma) >= (eb, mb) {
        (sa, ea, ma, eb, mb)
    } else {
        (sb, eb, mb, ea, ma)
    };
    let big = m_hi << 39;
    let small = align_smaller(m_lo, (e_hi - e_lo) as u32, drop_shifted_bits);
    let m = if sa == sb { big + small } else { big - small };
    if m == 0 {
        // Exact cancellation gives +0 in round-toward-zero.
        return FRes::plain(0);
    }
    let p = 63 - m.leading_zeros() as i32;
    let mant = m >> (p - 23);
    pack(s, e_hi + (p - 62), mant)
}

/// `ADDi` to the last bit. The adder lines the smaller operand up with one
/// bit below the larger one's last and has no place for the rest, nor any
/// memory of it: what is shifted out further is gone before the sum, and
/// from 25 binary places on nothing of the operand is left. The sum itself
/// truncates. Games compute keys for their packed data with it.
pub fn add_immediate(a: u32, b: u32) -> FRes {
    let (ea, eb) = (parts(a).1, parts(b).1);
    let below = |x: u32, d: i32| match d {
        ..=1 => x,
        2..=24 => x & (u32::MAX << (d - 1)),
        _ => x & SIGN,
    };
    add(below(a, eb - ea), below(b, ea - eb))
}

/// Converts an exact f64 sum to the VU format with round-to-nearest-even.
/// Integer conversion makes this independent of the JIT's MXCSR mode.
pub(crate) fn from_f64_nearest(v: f64) -> u32 {
    let bits = v.to_bits();
    let sign = ((bits >> 32) as u32) & SIGN;
    let ef = ((bits >> 52) & 0x7FF) as i32;
    if ef == 0 { return sign; }
    if ef == 0x7FF { return sign | MAX; }
    let mut e = ef - 1023 + 127;
    let mantissa = (bits & ((1u64 << 52) - 1)) | (1u64 << 52);
    let mut retained = mantissa >> 29;
    let discarded = mantissa & ((1u64 << 29) - 1);
    let halfway = 1u64 << 28;
    if discarded > halfway || (discarded == halfway && retained & 1 != 0) {
        retained += 1;
    }
    if retained == 1 << 24 {
        retained >>= 1;
        e += 1;
    }
    pack(sign, e, retained).v
}

#[inline]
pub fn sub(a: u32, b: u32) -> FRes {
    add(a, b ^ SIGN)
}

pub fn sub_no_sticky(a: u32, b: u32) -> FRes {
    add_no_sticky(a, b ^ SIGN)
}

#[inline]
pub fn mul(a: u32, b: u32) -> FRes {
    let (sa, ea, ma) = parts(a);
    let (sb, eb, mb) = parts(b);
    let s = sa ^ sb;
    if ma == 0 || mb == 0 {
        return FRes::plain(s);
    }
    let m = ma * mb;
    if m >> 47 != 0 {
        pack(s, ea + eb - 126, m >> 24)
    } else {
        pack(s, ea + eb - 127, m >> 23)
    }
}

/// `acc + a * b` as the VU does it: the product is truncated first, then
/// added. Assumption: O / U report an overflow / underflow of either step.
pub fn madd(acc: u32, a: u32, b: u32) -> FRes {
    let p = mul(a, b);
    let r = add(acc, p.v);
    FRes {
        v: r.v,
        o: r.o || p.o,
        u: r.u || p.u,
    }
}

/// `acc - a * b`, same two steps as [`madd`].
pub fn msub(acc: u32, a: u32, b: u32) -> FRes {
    let p = mul(a, b);
    let r = add(acc, p.v ^ SIGN);
    FRes {
        v: r.v,
        o: r.o || p.o,
        u: r.u || p.u,
    }
}

/// Ordering key for MAX / MINI / CLIP: sign-magnitude order on the raw
/// bits, so 0x7FFF_FFFF is the largest value and -0 < +0. Assumption:
/// MAX / MINI compare and return the raw bit patterns (denormals are not
/// flushed by these two).
#[inline]
fn key(x: u32) -> i64 {
    let m = (x & MAX) as i64;
    if x & SIGN != 0 { -m - 1 } else { m }
}

pub fn max(a: u32, b: u32) -> u32 {
    if key(a) >= key(b) { a } else { b }
}

pub fn min(a: u32, b: u32) -> u32 {
    if key(a) <= key(b) { a } else { b }
}

/// Magnitude with denormals read as zero.
#[inline]
pub fn mag(x: u32) -> u32 {
    if is_zero(x) { 0 } else { x & MAX }
}

/// FTOIn: float to fixed point with `n` fraction bits, truncated toward
/// zero, saturated to the 32-bit range.
pub fn ftoi(x: u32, n: u32) -> u32 {
    let (s, e, m) = parts(x);
    if m == 0 {
        return 0;
    }
    let shift = e - 150 + n as i32;
    let magn: u64 = if shift >= 0 {
        if shift >= 40 { u64::MAX } else { m << shift }
    } else if -shift >= 64 {
        0
    } else {
        m >> -shift
    };
    if s != 0 {
        if magn >= 1 << 31 {
            0x8000_0000
        } else {
            (magn as i64).wrapping_neg() as u32
        }
    } else if magn >= 1 << 31 {
        0x7FFF_FFFF
    } else {
        magn as u32
    }
}

/// ITOFn: signed fixed point with `n` fraction bits to float, truncated.
pub fn itof(x: u32, n: u32) -> u32 {
    let v = x as i32 as i64;
    if v == 0 {
        return 0;
    }
    let s = if v < 0 { SIGN } else { 0 };
    let m = v.unsigned_abs();
    let p = 63 - m.leading_zeros() as i32;
    let mant = if p >= 23 {
        m >> (p - 23)
    } else {
        m << (23 - p)
    };
    pack(s, 127 + p - n as i32, mant).v
}

/// FDIV result: the value and the status I / D outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Div {
    pub v: u32,
    pub invalid: bool,
    pub div0: bool,
}

/// DIV: `a / b`, truncated. Divisor zero: D (or I for 0/0) and the
/// largest magnitude with the quotient's sign. An out-of-range quotient
/// clamps silently (assumption: FDIV raises only I and D).
pub fn div(a: u32, b: u32) -> Div {
    let (sa, ea, ma) = parts(a);
    let (sb, eb, mb) = parts(b);
    let s = sa ^ sb;
    if mb == 0 {
        return Div {
            v: s | MAX,
            invalid: ma == 0,
            div0: ma != 0,
        };
    }
    if ma == 0 {
        return Div {
            v: s,
            invalid: false,
            div0: false,
        };
    }
    // Normalized mantissas give a ratio in (0.5, 2). Choose the
    // shift before division so the truncated quotient has 24 bits.
    let adjust = u32::from(ma < mb);
    let q = (ma << (23 + adjust)) / mb;
    let v = pack(s, ea - eb + 127 - adjust as i32, q).v;
    Div {
        v,
        invalid: false,
        div0: false,
    }
}

/// The scaled SQRT and RSQRT radicands fit in 53 bits. Use the host
/// square root for a candidate and certify the floor with integer math.
/// The fallback also covers callers with arbitrary 128-bit arguments.
#[inline]
pub fn isqrt(n: u128) -> u128 {
    if n <= 1 << 53 {
        let v=n as u64;
        let r=(v as f64).sqrt() as u64;
        if r*r<=v && (r+1)*(r+1)>v { return r as u128; }
    }
    n.isqrt()
}

#[test]
fn scaled_square_roots_at_rounding_boundaries() {
    for r in [1u128, 2, 4095, 1<<23, (1<<24)-1, 1<<26, 94906265, 1<<32, u64::MAX as u128] {
        for v in [r*r-1,r*r,r*r+1] { assert_eq!(isqrt(v), v.isqrt()); }
    }
    let mut x=1u64;
    for _ in 0..32768 {
        x=x.wrapping_mul(6364136223846793005).wrapping_add(1);
        let v=(x>>11) as u128;
        assert_eq!(isqrt(v),v.isqrt());
    }
}

/// SQRT: `sqrt(|b|)`, truncated; a negative operand raises I.
/// Assumption: sqrt(-0) = +0 without I.
pub fn sqrt(b: u32) -> Div {
    let (sb, eb, mb) = parts(b);
    if mb == 0 {
        return Div {
            v: 0,
            invalid: false,
            div0: false,
        };
    }
    let t = eb - 150;
    let k = if (t - 23) & 1 == 0 { 23 } else { 24 };
    let r = isqrt((mb as u128) << k) as u64;
    let v = pack(0, 150 + (t - k) / 2, r).v;
    Div {
        v,
        invalid: sb != 0,
        div0: false,
    }
}

/// RSQRT: `a / sqrt(|b|)`, truncated. A negative divisor raises I (the
/// magnitude is used), a zero divisor raises D and gives the largest
/// magnitude with a's sign (assumption: also for 0 / sqrt(0), D not I).
pub fn rsqrt(a: u32, b: u32) -> Div {
    let (sa, ea, ma) = parts(a);
    let (sb, eb, mb) = parts(b);
    let invalid = sb != 0 && mb != 0;
    if mb == 0 {
        return Div {
            v: sa | MAX,
            invalid: false,
            div0: true,
        };
    }
    if ma == 0 {
        return Div {
            v: sa,
            invalid,
            div0: false,
        };
    }
    let ea_u = ea - 150;
    let eb_u = eb - 150;
    let (mbp, bp) = if eb_u & 1 != 0 {
        (mb << 1, eb_u - 1)
    } else {
        (mb, eb_u)
    };
    let (e, mant) = root_quotient(ma, mbp);
    let v = pack(sa, e + ea_u - bp / 2 + 127, mant).v;
    Div {
        v,
        invalid,
        div0: false,
    }
}

/// `a / sqrt(b)` of a 24-bit and a 25-bit integer: the exponent of its
/// leading bit and its first 24 bits. The host's result, rounded twice, is
/// off by less than 2 units of its 53rd bit: its first 24 bits are the exact
/// ones unless the other 29 are that close to a carry or a borrow.
#[inline]
fn root_quotient(a: u64, b: u64) -> (i32, u64) {
    let bits = (a as f64 / (b as f64).sqrt()).to_bits();
    if (4..(1 << 29) - 4).contains(&(bits & ((1 << 29) - 1))) {
        return ((bits >> 52) as i32 - 1023, (bits >> 29 & 0x7F_FFFF) | 0x80_0000);
    }
    root_quotient_exact(a, b)
}

#[cold]
fn root_quotient_exact(a: u64, b: u64) -> (i32, u64) {
    const K: i32 = 14;
    let x = isqrt((((a as u128) * (a as u128)) << (2 * K)) / b as u128);
    let p = 127 - x.leading_zeros() as i32;
    (p - K, (x >> (p - 23)) as u64)
}

#[test]
fn root_quotients_equal_the_integer_ones() {
    let check = |a: u64, b: u64| assert_eq!(root_quotient(a, b), root_quotient_exact(a, b), "{a} {b}");
    // Perfect squares and their neighbours: on and beside the boundaries.
    for r in (2897..5792u64).step_by(7) {
        for b in [r * r - 1, r * r, r * r + 1] {
            for a in [1 << 23, (1 << 23) + 1, 3 << 22, r << 11, (r << 11) + 1, (1 << 24) - 1] {
                if (1 << 23..1 << 25).contains(&b) && (1 << 23..1 << 24).contains(&a) { check(a, b); }
            }
        }
    }
    let mut x = 1u64;
    for _ in 0..400_000 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
        check(1 << 23 | x >> 41, (1 << 23 | (x >> 17 & 0x7F_FFFF)) << (x >> 16 & 1));
    }
}

/// Exact conversion to f64 (every PS2 value, 2^128 included, fits).
pub fn to_f64(x: u32) -> f64 {
    let (s, e, m) = parts(x);
    if m == 0 {
        return if s != 0 { -0.0 } else { 0.0 };
    }
    let bits = ((s as u64) << 32) | (((e - 127 + 1023) as u64) << 52) | ((m & 0x7F_FFFF) << 29);
    f64::from_bits(bits)
}

/// f64 to PS2 float, truncated, clamped to the PS2 range.
pub fn from_f64(v: f64) -> u32 {
    let bits = v.to_bits();
    let s = ((bits >> 32) as u32) & SIGN;
    let ef = ((bits >> 52) & 0x7FF) as i32;
    if ef == 0 {
        return s;
    }
    if ef == 0x7FF {
        // Infinity (NaN never reaches here): the largest magnitude.
        return s | MAX;
    }
    let mant = ((bits >> 29) & 0x7F_FFFF) | 0x80_0000;
    pack(s, ef - 1023 + 127, mant).v
}
