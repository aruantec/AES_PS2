//! The MMI (multimedia) instructions: 128-bit parallel operations on
//! bytes, halfwords, words and doublewords, the parallel multiply / divide
//! group on HI / LO / HI1 / LO1, PLZCW, PMFHL / PMTHL, QFSRV.
//!
//! Lane i of a 128-bit value is bits [i*w, i*w + w); "lower" lanes are the
//! low-order ones. Pipeline timing: parallel multiplies / divides use
//! both pipelines.

use crate::exec::{DIV_LATENCY, MULT_LATENCY, PB, div_s32, div_u32};
use crate::{Ee, Inst, Op};

#[inline]
pub(crate) fn w(x: u128, i: usize) -> u32 {
    (x >> (32 * i)) as u32
}
#[inline]
pub(crate) fn h(x: u128, i: usize) -> u16 {
    (x >> (16 * i)) as u16
}
#[inline]
pub(crate) fn b(x: u128, i: usize) -> u8 {
    (x >> (8 * i)) as u8
}
#[inline]
fn d(x: u128, i: usize) -> u64 {
    (x >> (64 * i)) as u64
}
pub(crate) fn from_w(v: [u32; 4]) -> u128 {
    v.iter().rev().fold(0u128, |a, &x| a << 32 | x as u128)
}
pub(crate) fn from_h(v: [u16; 8]) -> u128 {
    v.iter().rev().fold(0u128, |a, &x| a << 16 | x as u128)
}
pub(crate) fn from_b(v: [u8; 16]) -> u128 {
    v.iter().rev().fold(0u128, |a, &x| a << 8 | x as u128)
}
fn from_d(lo: u64, hi: u64) -> u128 {
    (hi as u128) << 64 | lo as u128
}
fn mapw(s: u128, t: u128, f: impl Fn(u32, u32) -> u32) -> u128 {
    from_w(std::array::from_fn(|i| f(w(s, i), w(t, i))))
}
fn maph(s: u128, t: u128, f: impl Fn(u16, u16) -> u16) -> u128 {
    from_h(std::array::from_fn(|i| f(h(s, i), h(t, i))))
}
fn mapb(s: u128, t: u128, f: impl Fn(u8, u8) -> u8) -> u128 {
    from_b(std::array::from_fn(|i| f(b(s, i), b(t, i))))
}
#[inline]
fn mask32(c: bool) -> u32 {
    if c { u32::MAX } else { 0 }
}
#[inline]
fn mask16(c: bool) -> u16 {
    if c { u16::MAX } else { 0 }
}
#[inline]
fn mask8(c: bool) -> u8 {
    if c { u8::MAX } else { 0 }
}
#[inline]
fn sat16(v: i32) -> u16 {
    v.clamp(i16::MIN as i32, i16::MAX as i32) as i16 as u16
}
#[inline]
fn sat32(v: i64) -> u32 {
    v.clamp(i32::MIN as i64, i32::MAX as i64) as i32 as u32
}
#[inline]
fn sx(v: u32) -> u64 {
    v as i32 as i64 as u64
}

/// PLZCW lane: leading bits equal to the sign bit, minus one.
#[inline]
pub(crate) fn lzcw(v: u32) -> u32 {
    let x = if v & 0x8000_0000 != 0 { !v } else { v };
    x.leading_zeros() - 1
}

impl Ee {
    /// MMI parallel operations (everything under opcode 0x1C that is not
    /// MADD / MULT1 / DIV1 / MFHI1.. — those run in `exec.rs`). Returns
    /// cycles.
    pub(crate) fn mmi(&mut self, i: &Inst) -> u32 {
        let rs = i.rs as usize;
        let rt = i.rt as usize;
        let rd = i.rd as usize;
        let s = self.r.gpr[rs];
        let t = self.r.gpr[rt];
        let sa = i.sa as u32;
        use Op::*;
        let v: u128 = match i.op {
            // ---- shifts by immediate ----
            Psllh => maph(t, 0, |x, _| x << (sa & 15)),
            Psrlh => maph(t, 0, |x, _| x >> (sa & 15)),
            Psrah => maph(t, 0, |x, _| ((x as i16) >> (sa & 15)) as u16),
            Psllw => mapw(t, 0, |x, _| x << sa),
            Psrlw => mapw(t, 0, |x, _| x >> sa),
            Psraw => mapw(t, 0, |x, _| ((x as i32) >> sa) as u32),
            // Variable word shifts: words 0 and 2 of rt by words 0 / 2 of
            // rs, results sign-extended into doublewords 0 / 1.
            Psllvw | Psrlvw | Psravw => {
                let f = |x: u32, n: u32| -> u64 {
                    let n = n & 31;
                    sx(match i.op {
                        Psllvw => x << n,
                        Psrlvw => x >> n,
                        _ => ((x as i32) >> n) as u32,
                    })
                };
                from_d(f(w(t, 0), w(s, 0)), f(w(t, 2), w(s, 2)))
            }

            // ---- add / subtract ----
            Paddw => mapw(s, t, u32::wrapping_add),
            Psubw => mapw(s, t, u32::wrapping_sub),
            Paddh => maph(s, t, u16::wrapping_add),
            Psubh => maph(s, t, u16::wrapping_sub),
            Paddb => mapb(s, t, u8::wrapping_add),
            Psubb => mapb(s, t, u8::wrapping_sub),
            Paddsw => mapw(s, t, |x, y| (x as i32).saturating_add(y as i32) as u32),
            Psubsw => mapw(s, t, |x, y| (x as i32).saturating_sub(y as i32) as u32),
            Paddsh => maph(s, t, |x, y| (x as i16).saturating_add(y as i16) as u16),
            Psubsh => maph(s, t, |x, y| (x as i16).saturating_sub(y as i16) as u16),
            Paddsb => mapb(s, t, |x, y| (x as i8).saturating_add(y as i8) as u8),
            Psubsb => mapb(s, t, |x, y| (x as i8).saturating_sub(y as i8) as u8),
            Padduw => mapw(s, t, u32::saturating_add),
            Psubuw => mapw(s, t, u32::saturating_sub),
            Padduh => maph(s, t, u16::saturating_add),
            Psubuh => maph(s, t, u16::saturating_sub),
            Paddub => mapb(s, t, u8::saturating_add),
            Psubub => mapb(s, t, u8::saturating_sub),
            // Lower four halfwords subtract, upper four add.
            Padsbh => from_h(std::array::from_fn(|k| {
                if k < 4 {
                    h(s, k).wrapping_sub(h(t, k))
                } else {
                    h(s, k).wrapping_add(h(t, k))
                }
            })),

            // ---- compare / min / max / abs ----
            Pcgtw => mapw(s, t, |x, y| mask32(x as i32 > y as i32)),
            Pcgth => maph(s, t, |x, y| mask16(x as i16 > y as i16)),
            Pcgtb => mapb(s, t, |x, y| mask8(x as i8 > y as i8)),
            Pceqw => mapw(s, t, |x, y| mask32(x == y)),
            Pceqh => maph(s, t, |x, y| mask16(x == y)),
            Pceqb => mapb(s, t, |x, y| mask8(x == y)),
            Pmaxw => mapw(s, t, |x, y| (x as i32).max(y as i32) as u32),
            Pminw => mapw(s, t, |x, y| (x as i32).min(y as i32) as u32),
            Pmaxh => maph(s, t, |x, y| (x as i16).max(y as i16) as u16),
            Pminh => maph(s, t, |x, y| (x as i16).min(y as i16) as u16),
            // The most negative value saturates to the most positive.
            Pabsw => mapw(t, 0, |x, _| (x as i32).saturating_abs() as u32),
            Pabsh => maph(t, 0, |x, _| (x as i16).saturating_abs() as u16),

            // ---- logic ----
            Pand => s & t,
            Por => s | t,
            Pxor => s ^ t,
            Pnor => !(s | t),

            // ---- extend / pack / interleave ----
            Pextlw => from_w([w(t, 0), w(s, 0), w(t, 1), w(s, 1)]),
            Pextuw => from_w([w(t, 2), w(s, 2), w(t, 3), w(s, 3)]),
            Pextlh => from_h(std::array::from_fn(|k| {
                if k & 1 == 0 { h(t, k / 2) } else { h(s, k / 2) }
            })),
            Pextuh => from_h(std::array::from_fn(|k| {
                if k & 1 == 0 {
                    h(t, 4 + k / 2)
                } else {
                    h(s, 4 + k / 2)
                }
            })),
            Pextlb => from_b(std::array::from_fn(|k| {
                if k & 1 == 0 { b(t, k / 2) } else { b(s, k / 2) }
            })),
            Pextub => from_b(std::array::from_fn(|k| {
                if k & 1 == 0 {
                    b(t, 8 + k / 2)
                } else {
                    b(s, 8 + k / 2)
                }
            })),
            Ppacw => from_w([w(t, 0), w(t, 2), w(s, 0), w(s, 2)]),
            Ppach => from_h(std::array::from_fn(|k| {
                if k < 4 {
                    h(t, 2 * k)
                } else {
                    h(s, 2 * (k - 4))
                }
            })),
            Ppacb => from_b(std::array::from_fn(|k| {
                if k < 8 {
                    b(t, 2 * k)
                } else {
                    b(s, 2 * (k - 8))
                }
            })),
            // 1-5-5-5 halfword in each word -> 8-8-8-8 (fields in the top
            // bits of each byte, alpha in bit 31).
            Pext5 => mapw(t, 0, |x, _| {
                (x & 0x1F) << 3
                    | ((x >> 5) & 0x1F) << 11
                    | ((x >> 10) & 0x1F) << 19
                    | ((x >> 15) & 1) << 31
            }),
            Ppac5 => mapw(t, 0, |x, _| {
                (x >> 3) & 0x1F
                    | ((x >> 11) & 0x1F) << 5
                    | ((x >> 19) & 0x1F) << 10
                    | (x >> 31) << 15
            }),
            Pinth => from_h(std::array::from_fn(|k| {
                if k & 1 == 0 {
                    h(t, k / 2)
                } else {
                    h(s, 4 + k / 2)
                }
            })),
            Pinteh => from_h(std::array::from_fn(|k| {
                if k & 1 == 0 { h(t, k) } else { h(s, k - 1) }
            })),
            Pcpyld => from_d(d(t, 0), d(s, 0)),
            Pcpyud => from_d(d(s, 1), d(t, 1)),
            Pcpyh => from_h(std::array::from_fn(|k| h(t, k & 4))),
            Pexeh => from_h([
                h(t, 2),
                h(t, 1),
                h(t, 0),
                h(t, 3),
                h(t, 6),
                h(t, 5),
                h(t, 4),
                h(t, 7),
            ]),
            Prevh => from_h([
                h(t, 3),
                h(t, 2),
                h(t, 1),
                h(t, 0),
                h(t, 7),
                h(t, 6),
                h(t, 5),
                h(t, 4),
            ]),
            Pexch => from_h([
                h(t, 0),
                h(t, 2),
                h(t, 1),
                h(t, 3),
                h(t, 4),
                h(t, 6),
                h(t, 5),
                h(t, 7),
            ]),
            Pexew => from_w([w(t, 2), w(t, 1), w(t, 0), w(t, 3)]),
            Pexcw => from_w([w(t, 0), w(t, 2), w(t, 1), w(t, 3)]),
            Prot3w => from_w([w(t, 1), w(t, 2), w(t, 0), w(t, 3)]),

            // ---- funnel shift: (rs:rt) >> SA bits, low 128 bits ----
            // Assumption: SA values above 127 use their low 7 bits.
            Qfsrv => {
                let n = (self.r.sa & 15) * 8;
                if n == 0 {
                    t
                } else {
                    (t >> n) | (s << (128 - n))
                }
            }

            // ---- PLZCW: words 0 and 1 of rs; assumption: rd bits
            // 127:64 unchanged.
            Plzcw => {
                let lo = lzcw(w(s, 0)) as u64 | (lzcw(w(s, 1)) as u64) << 32;
                self.r.set_gpr64(rd, lo);
                return 1;
            }

            // ---- HI / LO group ----
            _ => return self.mmi_hilo(i, s, t),
        };
        self.r.set_gpr128(rd, v);
        1
    }

    fn mmi_hilo(&mut self, i: &Inst, s: u128, t: u128) -> u32 {
        let rd = i.rd as usize;
        let wait = self.pipe_wait(PB);
        let (lo, hi) = (self.r.lo, self.r.hi);
        use Op::*;
        let mut lat = MULT_LATENCY;
        match i.op {
            Pmfhi => self.r.set_gpr128(rd, hi),
            Pmflo => self.r.set_gpr128(rd, lo),
            Pmthi => self.r.hi = s,
            Pmtlo => self.r.lo = s,
            Pmfhl => {
                let v = match i.sa {
                    // LW: lower words of each doubleword of LO / HI.
                    0 => from_w([w(lo, 0), w(hi, 0), w(lo, 2), w(hi, 2)]),
                    // UW: upper words.
                    1 => from_w([w(lo, 1), w(hi, 1), w(lo, 3), w(hi, 3)]),
                    // SLW: HI:LO lower words as a 64-bit value, saturated to
                    // 32 bits, sign-extended to 64.
                    2 => {
                        let f = |k: usize| {
                            sx(sat32(((w(hi, k) as u64) << 32 | w(lo, k) as u64) as i64))
                        };
                        from_d(f(0), f(2))
                    }
                    // LH: lower halfwords of each word.
                    3 => from_h([
                        h(lo, 0),
                        h(lo, 2),
                        h(hi, 0),
                        h(hi, 2),
                        h(lo, 4),
                        h(lo, 6),
                        h(hi, 4),
                        h(hi, 6),
                    ]),
                    // SH: each word saturated to a signed halfword.
                    _ => from_h([
                        sat16(w(lo, 0) as i32),
                        sat16(w(lo, 1) as i32),
                        sat16(w(hi, 0) as i32),
                        sat16(w(hi, 1) as i32),
                        sat16(w(lo, 2) as i32),
                        sat16(w(lo, 3) as i32),
                        sat16(w(hi, 2) as i32),
                        sat16(w(hi, 3) as i32),
                    ]),
                };
                self.r.set_gpr128(rd, v);
            }
            // PMTHL.LW: words 0 / 2 of LO and HI from rs, words 1 / 3
            // unchanged.
            Pmthl => {
                let m = 0xFFFF_FFFFu128 | 0xFFFF_FFFFu128 << 64;
                self.r.lo = (lo & !m) | from_w([w(s, 0), 0, w(s, 2), 0]);
                self.r.hi = (hi & !m) | from_w([w(s, 1), 0, w(s, 3), 0]);
            }
            Pmultw | Pmultuw | Pmaddw | Pmadduw | Pmsubw => {
                let mut outd = [0u64; 2];
                for k in 0..2 {
                    let (x, y) = (w(s, 2 * k), w(t, 2 * k));
                    let prod = if i.op == Pmultuw || i.op == Pmadduw {
                        (x as u64) * (y as u64)
                    } else {
                        (x as i32 as i64).wrapping_mul(y as i32 as i64) as u64
                    };
                    let acc = (w(hi, 2 * k) as u64) << 32 | w(lo, 2 * k) as u64;
                    let v = match i.op {
                        Pmaddw | Pmadduw => acc.wrapping_add(prod),
                        Pmsubw => acc.wrapping_sub(prod),
                        _ => prod,
                    };
                    outd[k] = v;
                    self.hilo_set(k, v as u32, (v >> 32) as u32);
                }
                self.r.set_gpr128(rd, from_d(outd[0], outd[1]));
            }
            Pdivw | Pdivuw => {
                for k in 0..2 {
                    let (x, y) = (w(s, 2 * k), w(t, 2 * k));
                    let (q, r) = if i.op == Pdivw {
                        div_s32(x as i32, y as i32)
                    } else {
                        div_u32(x, y)
                    };
                    self.hilo_set(k, q, r);
                }
                lat = DIV_LATENCY;
            }
            // PDIVBW: each word of rs by halfword 0 of rt; quotients in LO's
            // words, remainders (sign-extended halfwords) in HI's.
            // Assumption: a zero divisor / i32::MIN by -1 follow DIV's
            // results.
            Pdivbw => {
                let dv = h(t, 0) as i16 as i32;
                let mut q = [0u32; 4];
                let mut r = [0u32; 4];
                for k in 0..4 {
                    let (qq, rr) = div_s32(w(s, k) as i32, dv);
                    q[k] = qq;
                    // DIV's zero-divisor remainder is the full dividend; the
                    // EE keeps that word in HI instead of narrowing it.
                    r[k] = rr as u32;
                }
                self.r.lo = from_w(q);
                self.r.hi = from_w(r);
                lat = DIV_LATENCY;
            }
            // Halfword multiplies: product k lands in
            // LO.w0, LO.w1, HI.w0, HI.w1, LO.w2, LO.w3, HI.w2, HI.w3.
            Pmulth | Pmaddh | Pmsubh => {
                let mut l = [w(lo, 0), w(lo, 1), w(lo, 2), w(lo, 3)];
                let mut hh = [w(hi, 0), w(hi, 1), w(hi, 2), w(hi, 3)];
                for k in 0..8 {
                    let p = (h(s, k) as i16 as i32).wrapping_mul(h(t, k) as i16 as i32) as u32;
                    let (arr, idx) = match k {
                        0 => (&mut l, 0),
                        1 => (&mut l, 1),
                        2 => (&mut hh, 0),
                        3 => (&mut hh, 1),
                        4 => (&mut l, 2),
                        5 => (&mut l, 3),
                        6 => (&mut hh, 2),
                        _ => (&mut hh, 3),
                    };
                    arr[idx] = match i.op {
                        Pmaddh => arr[idx].wrapping_add(p),
                        Pmsubh => arr[idx].wrapping_sub(p),
                        _ => p,
                    };
                }
                self.r.lo = from_w(l);
                self.r.hi = from_w(hh);
                self.r.set_gpr128(rd, from_w([l[0], hh[0], l[2], hh[2]]));
            }
            // Horizontal: pair sums (PHMADH) / odd minus even (PHMSBH) in
            // LO.w0, HI.w0, LO.w2, HI.w2; the unused words are cleared by
            // the instruction rather than retaining the old HILO contents.
            Phmadh | Phmsbh => {
                let mut l = [0; 4];
                let mut hh = [0; 4];
                let pr = |k: usize| (h(s, k) as i16 as i32).wrapping_mul(h(t, k) as i16 as i32);
                let f = |k: usize| -> u32 {
                    if i.op == Phmadh {
                        pr(k + 1).wrapping_add(pr(k)) as u32
                    } else {
                        pr(k + 1).wrapping_sub(pr(k)) as u32
                    }
                };
                l[0] = f(0);
                // Both horizontal forms preserve a companion value in each
                // accumulator's high word: PHMADH keeps the odd product,
                // while PHMSBH stores its one's complement.
                let companion = |k: usize| {
                    let product = pr(k) as u32;
                    if i.op == Phmadh { product } else { !product }
                };
                l[1] = companion(1);
                hh[0] = f(2);
                hh[1] = companion(3);
                l[2] = f(4);
                l[3] = companion(5);
                hh[2] = f(6);
                hh[3] = companion(7);
                self.r.lo = from_w(l);
                self.r.hi = from_w(hh);
                self.r.set_gpr128(rd, from_w([l[0], hh[0], l[2], hh[2]]));
            }
            _ => unreachable!("{:?}", i.op),
        }
        if matches!(i.op, Pmfhi | Pmflo | Pmthi | Pmtlo | Pmfhl | Pmthl) {
            return 1 + wait;
        }
        self.pipe_busy(PB, wait, lat);
        1 + wait
    }
}
