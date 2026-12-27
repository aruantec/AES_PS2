//! Tests drawn from the VU User's Manual's instruction descriptions and
//! tables (formats, latencies, flags).

use crate::float::{self, FRes, MAX, ONE, SIGN};
use crate::*;

#[cfg(target_arch="x86_64")]
#[test]
fn checkpoint_masks_include_complete_groups_and_boundary_lanes() {
    let mut vu = Vu::new(1);
    let mut spare = Vu::new(1);
    let mut touch = Touch::new();
    spare.cycle = 73;
    vu.cycle = 91;
    for (q, at) in touch.written.iter_mut().enumerate() {
        *at = if q < 129 || q >= 960 || q % 17 == 0 { 73 } else { 72 };
        vu.data[q * 16..][..16].fill(42);
    }
    let log = spare.late.as_deref().unwrap().as_ptr();
    vu.late.as_mut().unwrap()[0] = [9, 17];
    vu.checkpoint_onto(&mut spare, &touch, std::iter::once(510..515));
    assert_eq!(spare.late.as_deref().unwrap().as_ptr(), log);
    assert_eq!(spare.late.as_ref().unwrap()[0], [9, 17]);
    for (q, v) in spare.data.chunks_exact(16).enumerate() {
        let copied = touch.written[q] >= 73 || (510..515).contains(&q);
        assert_eq!(v, &[if copied {42} else {0};16]);
    }
    assert_eq!(spare.cycle, 91);
    assert_eq!(written_since(&touch.written, 0), [u64::MAX; 16]);
}

// ---- a small assembler ---------------------------------------------------

const X: u32 = 8;
const Y: u32 = 4;
const Z: u32 = 2;
const W: u32 = 1;
const XYZW: u32 = 15;
const NOPU: u32 = 0x0000_02FF;
const NOPL: u32 = 0x8000_033C;

fn f(x: f32) -> u32 {
    x.to_bits()
}

#[test]
fn checkpoint_onto_matches_full_copy_for_sparse_and_dense_writes() {
    let save = |vu: &Vu| {
        let mut w = aruan_snap::Writer::new();
        vu.save(&mut w);
        w.buf
    };
    for dirty in [0, 1, 64, 255, 256, 512, 1024] {
        let mut checkpoint = Vu::new(1);
        checkpoint.cycle = 100;
        let mut source = checkpoint.clone();
        for q in 0..dirty {
            source.data[q * 16..q * 16 + 16].fill((q as u8).wrapping_add(1));
        }
        // These writes are represented by landed ranges, not VU touch clocks.
        source.data[900 * 16..904 * 16].fill(0xA5);
        let mut touch = Touch::new();
        for q in 0..dirty {
            touch.written[q] = 100 + q as u64;
        }
        let mut incremental = source.clone();
        let mut got = checkpoint.clone();
        let mut full = source.clone();
        let mut expected = checkpoint;
        full.checkpoint_into(&mut expected);
        incremental.checkpoint_onto(&mut got, &touch, [900..904].into_iter());
        assert_eq!(save(&got), save(&expected), "dirty quadwords: {dirty}");
    }
}

fn up(op: u32, dest: u32, ft: u32, fs: u32, fd: u32) -> u32 {
    dest << 21 | ft << 16 | fs << 11 | fd << 6 | op
}
fn ups(code: u32, dest: u32, ft: u32, fs: u32) -> u32 {
    dest << 21 | ft << 16 | fs << 11 | (code >> 2) << 6 | 0x3C | (code & 3)
}
fn add(d: u32, fd: u32, fs: u32, ft: u32) -> u32 {
    up(0x28, d, ft, fs, fd)
}
fn sub(d: u32, fd: u32, fs: u32, ft: u32) -> u32 {
    up(0x2C, d, ft, fs, fd)
}
fn mul(d: u32, fd: u32, fs: u32, ft: u32) -> u32 {
    up(0x2A, d, ft, fs, fd)
}
fn madd(d: u32, fd: u32, fs: u32, ft: u32) -> u32 {
    up(0x29, d, ft, fs, fd)
}
fn msub(d: u32, fd: u32, fs: u32, ft: u32) -> u32 {
    up(0x2D, d, ft, fs, fd)
}
fn addbc(bc: u32, d: u32, fd: u32, fs: u32, ft: u32) -> u32 {
    up(bc, d, ft, fs, fd)
}
fn mulq(d: u32, fd: u32, fs: u32) -> u32 {
    up(0x1C, d, 0, fs, fd)
}
fn muli(d: u32, fd: u32, fs: u32) -> u32 {
    up(0x1E, d, 0, fs, fd)
}
fn mula(d: u32, fs: u32, ft: u32) -> u32 {
    ups(0x2A, d, ft, fs)
}
fn clipw(fs: u32, ft: u32) -> u32 {
    ups(0x1F, 0xE, ft, fs)
}

fn li(op: u32, dest: u32, t: u32, s: u32, imm: i32) -> u32 {
    op << 25 | dest << 21 | t << 16 | s << 11 | (imm as u32 & 0x7FF)
}
fn lx(code: u32, dest: u32, ft: u32, fs: u32) -> u32 {
    0x40 << 25 | dest << 21 | ft << 16 | fs << 11 | (code >> 2) << 6 | 0x3C | (code & 3)
}
fn lr(funct: u32, it: u32, is: u32, id: u32) -> u32 {
    0x40 << 25 | it << 16 | is << 11 | id << 6 | funct
}
fn lq(d: u32, ft: u32, is: u32, imm: i32) -> u32 {
    li(0x00, d, ft, is, imm)
}
fn sq(d: u32, fs: u32, it: u32, imm: i32) -> u32 {
    li(0x01, d, it, fs, imm)
}
fn ilw(d: u32, it: u32, is: u32, imm: i32) -> u32 {
    li(0x04, d, it, is, imm)
}
fn isw(d: u32, it: u32, is: u32, imm: i32) -> u32 {
    li(0x05, d, it, is, imm)
}
fn iaddiu(it: u32, is: u32, imm: u32) -> u32 {
    0x08 << 25 | ((imm >> 11) & 0xF) << 21 | it << 16 | is << 11 | (imm & 0x7FF)
}
fn isubiu(it: u32, is: u32, imm: u32) -> u32 {
    iaddiu(it, is, imm) | 1 << 25
}
fn iadd(id: u32, is: u32, it: u32) -> u32 {
    lr(0x30, it, is, id)
}
fn imm12op(op: u32, it: u32, imm: u32) -> u32 {
    op << 25 | ((imm >> 11) & 1) << 21 | it << 16 | (imm & 0x7FF)
}
fn b(imm: i32) -> u32 {
    li(0x20, 0, 0, 0, imm)
}
fn ibne(it: u32, is: u32, imm: i32) -> u32 {
    li(0x29, 0, it, is, imm)
}
fn mv(d: u32, ft: u32, fs: u32) -> u32 {
    lx(0x30, d, ft, fs)
}
fn div(fs: u32, fsf: u32, ft: u32, ftf: u32) -> u32 {
    lx(0x38, ftf << 2 | fsf, ft, fs)
}
fn sqrt_(ft: u32, ftf: u32) -> u32 {
    lx(0x39, ftf << 2, ft, 0)
}
fn rsqrt(fs: u32, fsf: u32, ft: u32, ftf: u32) -> u32 {
    lx(0x3A, ftf << 2 | fsf, ft, fs)
}
fn waitq() -> u32 {
    lx(0x3B, 0, 0, 0)
}
fn efu(code: u32, fs: u32, fsf: u32) -> u32 {
    lx(code, fsf, 0, fs)
}
fn waitp() -> u32 {
    lx(0x7B, 0, 0, 0)
}
fn mfp(d: u32, ft: u32) -> u32 {
    lx(0x64, d, ft, 0)
}
fn fm(op: u32, it: u32, is: u32) -> u32 {
    op << 25 | it << 16 | is << 11
}

fn load(vu: &mut Vu, prog: &[(u32, u32)]) {
    for (k, &(u, l)) in prog.iter().enumerate() {
        vu.micro[k * 8..k * 8 + 4].copy_from_slice(&l.to_le_bytes());
        vu.micro[k * 8 + 4..k * 8 + 8].copy_from_slice(&u.to_le_bytes());
    }
}

/// Loads `prog` at 0, runs it to its end, returns the stop reason.
fn exec(vu: &mut Vu, prog: &[(u32, u32)]) -> VuStop {
    load(vu, prog);
    vu.start(0);
    vu.run(100_000, &mut NullHost)
}

/// The program followed by an E-bit pair and its delay slot.
fn with_end(prog: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut p = prog.to_vec();
    p.push((NOPU | E_BIT, NOPL));
    p.push((NOPU, NOPL));
    p
}

fn vu1() -> Vu {
    Vu::new(1)
}

// ---- float arithmetic -----------------------------------------------------

/// Deterministic pseudo-random values for table-style sweeps.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    /// A normal value with biased exponent in [lo, hi].
    fn float(&mut self, lo: u32, hi: u32) -> u32 {
        let r = self.next();
        let e = lo + r % (hi - lo + 1);
        (r & SIGN) | e << 23 | (self.next() & 0x7F_FFFF)
    }
}

#[test]
fn add_is_exact_then_truncated() {
    assert_eq!(float::add(f(1.0), f(2.0)).v, f(3.0));
    // 1 + 2^-24: the exact sum truncates back to 1.0.
    assert_eq!(float::add(f(1.0), f(2f32.powi(-24))).v, f(1.0));
    // 1 - 2^-40: truncation toward zero gives the value just below 1.
    assert_eq!(float::add(f(1.0), f(-(2f32.powi(-40)))).v, 0x3F7F_FFFF);
    // Exponent gaps up to 28: the f64 sum is exact, so it is the reference.
    let mut g = Lcg(1);
    for _ in 0..20000 {
        let a = g.float(100, 160);
        let d = g.next() % 29;
        let eb = ((a >> 23) & 0xFF).saturating_sub(d).max(1);
        let bb = (g.next() & SIGN) | eb << 23 | (g.next() & 0x7F_FFFF);
        let exact = float::to_f64(a) + float::to_f64(bb);
        assert_eq!(
            float::add(a, bb).v,
            float::from_f64(exact),
            "{a:08x} + {bb:08x}"
        );
    }
}

#[test]
fn add_immediate_forgets_what_it_shifts_out() {
    let i = |a, b| (float::add_immediate(a, b).v, float::add_immediate(b, a).v);
    // 29 places apart: nothing is left of the smaller one (Valkyrie
    // Profile 2 checks it), while the exact sum truncates to one less.
    assert_eq!(i(0xB3E2_A618, 0x4254_6666), (0x4254_6666, 0x4254_6666));
    // 25 places; 24, where one bit is left of 1.5 of them.
    assert_eq!(i(float::ONE, 0xB300_0000), (float::ONE, float::ONE));
    assert_eq!(i(float::ONE, 0xB3C0_0000), (0x3F7F_FFFF, 0x3F7F_FFFF));
    // The sum is not rounded up.
    assert_eq!(i(float::ONE, 0x33C0_0000), (float::ONE, float::ONE));
    // Neighbours add exactly.
    assert_eq!(i(f(1.5), f(-0.75)), (f(0.75), f(0.75)));
}

#[test]
fn add_zero_signs_and_cancellation() {
    assert_eq!(float::add(f(1.5), f(-1.5)).v, 0, "x - x = +0");
    assert_eq!(float::add(SIGN, SIGN).v, SIGN, "-0 + -0 = -0");
    assert_eq!(float::add(SIGN, 0).v, 0, "-0 + +0 = +0");
    assert_eq!(float::sub(f(5.0), f(3.0)).v, f(2.0));
}

#[test]
fn denormals_read_as_zero_of_their_sign() {
    let den = 0x0000_1234;
    let nden = 0x8000_1234;
    assert_eq!(float::mul(den, f(2.0)).v, 0);
    assert_eq!(float::mul(nden, f(2.0)).v, SIGN);
    assert_eq!(float::add(den, f(1.0)).v, f(1.0));
    assert!(float::mul(den, f(2.0)).z());
    assert!(!float::mul(den, f(2.0)).u, "a zero operand is no underflow");
    assert_eq!(float::ftoi(den, 0), 0);
}

#[test]
fn max_exponent_is_a_normal_number() {
    // 0x7F800000 is 2^128, not infinity.
    assert_eq!(float::mul(0x7F80_0000, f(0.5)).v, 0x7F00_0000);
    assert_eq!(float::mul(MAX, f(0.5)).v, 0x7F7F_FFFF);
    assert_eq!(float::add(0x7F80_0000, f(1.0)).v, 0x7F80_0000);
    // No NaN: 0x7FFFFFFF - 0x7FFFFFFF is zero.
    assert_eq!(float::sub(MAX, MAX).v, 0);
}

#[test]
fn overflow_clamps_to_max_with_o() {
    let r = float::mul(MAX, f(2.0));
    assert_eq!(
        r,
        FRes {
            v: MAX,
            o: true,
            u: false
        }
    );
    let r = float::mul(MAX, f(-2.0));
    assert_eq!(r.v, 0xFFFF_FFFF);
    assert!(r.o && r.s());
    let r = float::add(MAX, MAX);
    assert_eq!(r.v, MAX);
    assert!(r.o);
}

#[test]
fn underflow_flushes_to_zero_with_u() {
    let tiny = 0x0080_0000; // smallest normal
    let r = float::mul(tiny, f(0.5));
    assert_eq!(r.v, 0);
    assert!(r.u && r.z());
    let r = float::mul(tiny, f(-0.5));
    assert_eq!(r.v, SIGN);
    assert!(r.u && r.z() && r.s());
    // Subtraction landing below the smallest normal.
    let r = float::sub(0x0080_0001, 0x0080_0000);
    assert!(r.u && r.z());
}

#[test]
fn mul_truncates() {
    let mut g = Lcg(2);
    for _ in 0..20000 {
        let a = g.float(64, 190);
        let b = g.float(64, 190);
        let exact = float::to_f64(a) * float::to_f64(b);
        assert_eq!(
            float::mul(a, b).v,
            float::from_f64(exact),
            "{a:08x} * {b:08x}"
        );
    }
    // 1.1 * 1.1 = 1.21000001...: RN would round up, RZ truncates.
    assert_eq!(float::mul(f(1.1), f(1.1)).v, 0x3F9A_E148);
}

#[test]
fn div_sqrt_rsqrt_truncate() {
    assert_eq!(
        float::div(f(1.0), f(3.0)).v,
        0x3EAA_AAAA,
        "RN would give ...AB"
    );
    assert_eq!(float::sqrt(f(2.0)).v, 0x3FB5_04F3);
    assert_eq!(float::sqrt(f(16.0)).v, f(4.0));
    assert_eq!(float::rsqrt(f(1.0), f(4.0)).v, f(0.5));
    assert_eq!(float::rsqrt(f(3.0), f(9.0)).v, f(1.0));
    assert_eq!(float::rsqrt(f(1.0), f(2.0)).v, 0x3F35_04F3);
    let mut g = Lcg(3);
    for _ in 0..20000 {
        let a = g.float(64, 190);
        let b = g.float(64, 190);
        let q = float::to_f64(a) / float::to_f64(b);
        assert_eq!(float::div(a, b).v, float::from_f64(q), "{a:08x} / {b:08x}");
        let bp = b & !SIGN;
        assert_eq!(float::sqrt(bp).v, float::from_f64(float::to_f64(bp).sqrt()));
        // rsqrt against f64 (two roundings there): within one unit.
        let r = float::rsqrt(a, bp).v as i64;
        let rf = float::from_f64(float::to_f64(a) / float::to_f64(bp).sqrt()) as i64;
        assert!((r - rf).abs() <= 1, "{a:08x} / sqrt {bp:08x}");
    }
}

#[test]
fn divide_by_zero_and_invalid() {
    let d = float::div(f(1.0), 0);
    assert_eq!((d.v, d.invalid, d.div0), (MAX, false, true));
    let d = float::div(f(-1.0), 0);
    assert_eq!(d.v, 0xFFFF_FFFF);
    let d = float::div(0, 0);
    assert_eq!((d.v, d.invalid, d.div0), (MAX, true, false));
    let d = float::sqrt(f(-4.0));
    assert_eq!((d.v, d.invalid), (f(2.0), true));
    let d = float::rsqrt(f(1.0), f(-4.0));
    assert_eq!((d.v, d.invalid), (f(0.5), true));
    let d = float::rsqrt(f(-1.0), 0);
    assert_eq!((d.v, d.div0), (0xFFFF_FFFF, true));
}

#[test]
fn ftoi_truncates_and_saturates() {
    assert_eq!(float::ftoi(f(1.5), 0), 1);
    assert_eq!(float::ftoi(f(-1.5), 0), (-1i32) as u32);
    assert_eq!(float::ftoi(f(1.5), 4), 24);
    assert_eq!(float::ftoi(f(0.5), 12), 2048);
    assert_eq!(float::ftoi(f(-0.25), 15), (-8192i32) as u32);
    assert_eq!(float::ftoi(f(3e9), 0), 0x7FFF_FFFF);
    assert_eq!(float::ftoi(f(-3e9), 0), 0x8000_0000);
    assert_eq!(float::ftoi(MAX, 15), 0x7FFF_FFFF);
    assert_eq!(float::ftoi(f(0.9), 0), 0);
}

#[test]
fn itof_truncates() {
    assert_eq!(float::itof(1, 0), f(1.0));
    assert_eq!(float::itof(16, 4), f(1.0));
    assert_eq!(float::itof(4096, 12), f(1.0));
    assert_eq!(float::itof(-32768i32 as u32, 15), f(-1.0));
    assert_eq!(float::itof(-3i32 as u32, 0), f(-3.0));
    assert_eq!(
        float::itof(0x7FFF_FFFF, 0),
        0x4EFF_FFFF,
        "RN would give 2^31"
    );
    assert_eq!(float::itof(0x8000_0000, 0), 0xCF00_0000);
    assert_eq!(float::itof(0, 4), 0);
}

#[test]
fn max_min_order() {
    assert_eq!(float::max(f(1.0), f(2.0)), f(2.0));
    assert_eq!(float::min(f(1.0), f(-2.0)), f(-2.0));
    assert_eq!(float::max(MAX, 0x7F80_0000), MAX);
    assert_eq!(float::min(0xFFFF_FFFF, f(-1.0)), 0xFFFF_FFFF);
    assert_eq!(float::max(SIGN, 0), 0, "-0 < +0");
}

// ---- upper instructions -------------------------------------------------

#[test]
fn upper_arith_forms() {
    let mut vu = vu1();
    vu.vf[1] = [f(1.0), f(2.0), f(3.0), f(4.0)];
    vu.vf[2] = [f(10.0), f(20.0), f(30.0), f(40.0)];
    vu.q = f(0.5);
    vu.i = f(3.0);
    let prog = with_end(&[
        (add(XYZW, 3, 1, 2), NOPL),
        (addbc(3, XYZW, 4, 1, 2), NOPL), // ADDw: + vf2.w
        (mulq(X | Z, 5, 1), NOPL),
        (muli(Y, 6, 1), NOPL),
        (sub(XYZW, 7, 2, 1), NOPL),
        (up(0x2B, XYZW, 1, 2, 8), NOPL), // MAX vf8 = max(vf2, vf1)
        (up(0x2F, XYZW, 1, 2, 9), NOPL), // MINI
        (ups(0x1D, XYZW, 10, 7), NOPL),  // ABS (vf7 not ready: stalls)
    ]);
    exec(&mut vu, &prog);
    assert_eq!(vu.vf[3], [f(11.0), f(22.0), f(33.0), f(44.0)]);
    assert_eq!(vu.vf[4], [f(41.0), f(42.0), f(43.0), f(44.0)]);
    assert_eq!(vu.vf[5], [f(0.5), 0, f(1.5), 0]);
    assert_eq!(vu.vf[6], [0, f(6.0), 0, 0]);
    assert_eq!(vu.vf[7], [f(9.0), f(18.0), f(27.0), f(36.0)]);
    assert_eq!(vu.vf[8], vu.vf[2]);
    assert_eq!(vu.vf[9], vu.vf[1]);
    assert_eq!(vu.vf[10], vu.vf[7]);
}

#[test]
fn acc_madd_msub_chain() {
    let mut vu = vu1();
    vu.vf[1] = [f(2.0); 4];
    vu.vf[2] = [f(3.0); 4];
    let prog = with_end(&[
        (mula(X, 1, 2), NOPL),
        (madd(X, 3, 1, 2), NOPL),
        (msub(X, 4, 1, 2), NOPL),
        (ups(0x29, X, 2, 1), NOPL), // MADDA: acc += 6
        (madd(X, 5, 1, 2), NOPL),
    ]);
    exec(&mut vu, &prog);
    assert_eq!(vu.vf[3][0], f(12.0));
    assert_eq!(vu.vf[4][0], 0);
    assert_eq!(vu.acc[0], f(12.0));
    assert_eq!(vu.vf[5][0], f(18.0));
}

#[test]
fn opmula_opmsub_cross_product() {
    let mut vu = vu1();
    vu.vf[1] = [f(1.0), f(2.0), f(3.0), 0];
    vu.vf[2] = [f(4.0), f(5.0), f(6.0), 0];
    let prog = with_end(&[(ups(0x2E, 0xE, 2, 1), NOPL), (up(0x2E, 0xE, 1, 2, 3), NOPL)]);
    exec(&mut vu, &prog);
    assert_eq!(vu.acc[..3], [f(12.0), f(12.0), f(5.0)]);
    assert_eq!(vu.vf[3], [f(-3.0), f(6.0), f(-3.0), 0]);
}

#[test]
fn ftoi_itof_instructions() {
    let mut vu = vu1();
    vu.vf[1] = [f(1.5), f(-2.75), f(100.0), f(0.0625)];
    let prog = with_end(&[
        (ups(0x15, XYZW, 2, 1), NOPL), // FTOI4
        (ups(0x11, XYZW, 3, 2), NOPL), // ITOF4 back
        (ups(0x14, XYZW, 4, 1), NOPL), // FTOI0
        (ups(0x13, X, 5, 0), NOPL),    // ITOF15 of VF0.x
    ]);
    exec(&mut vu, &prog);
    assert_eq!(vu.vf[2], [24, (-44i32) as u32, 1600, 1]);
    assert_eq!(vu.vf[3], vu.vf[1]);
    assert_eq!(vu.vf[4], [1, (-2i32) as u32, 100, 0]);
    assert_eq!(vu.vf[5][0], 0);
}

#[test]
fn vf0_is_read_only() {
    let mut vu = vu1();
    vu.vf[1] = [f(5.0); 4];
    let prog = with_end(&[
        (add(XYZW, 0, 1, 1), mv(XYZW, 0, 1)),
        (add(XYZW, 2, 0, 0), NOPL),
    ]);
    exec(&mut vu, &prog);
    assert_eq!(vu.vf[0], [0, 0, 0, ONE]);
    assert_eq!(vu.vf[2], [0, 0, 0, f(2.0)]);
}

// ---- flags -----------------------------------------------------------------

#[test]
fn mac_flags_per_field() {
    let mut vu = vu1();
    // x: 0, y: negative, z: overflow, w: underflow (only x y z w in dest).
    vu.vf[1] = [0, f(-1.0), MAX, 0x0080_0000];
    vu.vf[2] = [f(1.0), f(1.0), f(2.0), f(0.5)];
    exec(&mut vu, &with_end(&[(mul(XYZW, 3, 1, 2), NOPL)]));
    // Z: x (bit 3) and w (bit 0, underflow); S: y (bit 6); U: w (bit 8);
    // O: z (bit 13).
    assert_eq!(vu.mac, 0x8 | 0x1 | 0x40 | 0x100 | 0x2000);
    assert_eq!(vu.status & 0x3F, 0xF);
    assert_eq!(vu.status >> 6, 0xF, "sticky copies");
    // Only the dest fields report; MAX / MINI leave the flags alone.
    exec(
        &mut vu,
        &with_end(&[(mul(Y, 3, 1, 2), NOPL), (up(0x2B, XYZW, 2, 1, 4), NOPL)]),
    );
    assert_eq!(vu.mac, 0x40);
    assert_eq!(vu.status, 0x2 | 0xF << 6, "S now, all sticky kept");
}

#[test]
fn flags_become_visible_after_four_cycles() {
    let mut vu = vu1();
    vu.vi[1] = 0xFFFF;
    let fmand = |it| fm(0x1A, it, 1);
    let prog = with_end(&[
        (add(X, 2, 0, 0), NOPL), // x = 0: Zx
        (NOPU, fmand(2)),
        (NOPU, fmand(3)),
        (NOPU, fmand(4)),
        (NOPU, fmand(5)),
    ]);
    exec(&mut vu, &prog);
    assert_eq!(vu.vi[2..6], [0, 0, 0, 0x8]);
}

#[test]
fn status_sticky_and_fs_instructions() {
    let mut vu = vu1();
    vu.vf[1] = [MAX, f(1.0), 0, 0];
    vu.vf[2] = [f(2.0), f(1.0), 0, 0];
    let n4 = [(NOPU, NOPL); 4];
    let mut prog = vec![(mul(X, 3, 1, 2), NOPL)]; // overflow
    prog.extend_from_slice(&n4);
    prog.push((mul(Y, 3, 1, 2), imm12op(0x16, 2, 0xFFF))); // FSAND: O + OS
    prog.extend_from_slice(&n4);
    prog.push((NOPU, imm12op(0x16, 3, 0xFFF))); // FSAND after the clean mul
    prog.push((NOPU, imm12op(0x14, 4, 0x200))); // FSEQ: only OS
    prog.push((NOPU, imm12op(0x17, 5, 0x001))); // FSOR
    prog.push((NOPU, imm12op(0x15, 0, 0x000))); // FSSET: clear sticky
    prog.push((NOPU, imm12op(0x16, 6, 0xFFF)));
    exec(&mut vu, &with_end(&prog));
    assert_eq!(vu.vi[2], 0x8 | 0x200);
    assert_eq!(vu.vi[3], 0x200);
    assert_eq!(vu.vi[4], 1);
    assert_eq!(vu.vi[5], 0x201);
    assert_eq!(vu.vi[6], 0);
}

#[test]
fn fm_instructions() {
    let mut vu = vu1();
    vu.vf[1] = [f(-1.0), f(1.0), 0, 0];
    vu.vi[1] = 0x00F0;
    vu.vi[2] = 0x0080;
    let mut prog = vec![(add(X | Y, 3, 1, 0), NOPL)]; // S on x: mac 0x80
    prog.extend_from_slice(&[(NOPU, NOPL); 4]);
    prog.push((NOPU, fm(0x1A, 4, 1))); // FMAND
    prog.push((NOPU, fm(0x1B, 5, 1))); // FMOR
    prog.push((NOPU, fm(0x18, 6, 2))); // FMEQ
    exec(&mut vu, &with_end(&prog));
    assert_eq!(vu.vi[4], 0x80);
    assert_eq!(vu.vi[5], 0xF0);
    assert_eq!(vu.vi[6], 1);
}

#[test]
fn clip_shifts_the_24_bit_history() {
    let mut vu = vu1();
    vu.vf[1] = [f(2.0), f(-2.0), f(0.5), f(-1.0)];
    vu.vf[2] = [0, 0, f(-3.0), f(1.0)];
    vu.vf[3] = [f(1.0), f(-1.0), f(1.0), f(1.0)]; // on the boundary: no bits
    let prog = with_end(&[(clipw(1, 1), NOPL)]);
    exec(&mut vu, &prog);
    assert_eq!(vu.clip, 0x09, "+x and -y");
    exec(&mut vu, &with_end(&[(clipw(2, 1), NOPL)]));
    assert_eq!(vu.clip, 0x09 << 6 | 0x20);
    exec(
        &mut vu,
        &with_end(&[
            (clipw(3, 3), NOPL),
            (clipw(1, 1), NOPL),
            (clipw(2, 1), NOPL),
        ]),
    );
    // Five judgements: the first one has left the 24 bits.
    assert_eq!(vu.clip, (0x20 << 18) | (0 << 12) | (0x09 << 6) | 0x20);
}

#[test]
fn fc_instructions() {
    let mut vu = vu1();
    let prog = with_end(&[
        (NOPU, li(0x11, 0, 0, 0, 0) | 0x41), // FCSET 0x41
        (NOPU, li(0x10, 0, 0, 0, 0) | 0x41), // FCEQ
        (NOPU, iadd(2, 1, 0)),
        (NOPU, li(0x12, 0, 0, 0, 0) | 0x100), // FCAND
        (NOPU, iadd(3, 1, 0)),
        (NOPU, (0x13 << 25) | 0xFF_FFBE), // FCOR
        (NOPU, iadd(4, 1, 0)),
        (NOPU, 0x1C << 25 | 5 << 16), // FCGET
    ]);
    exec(&mut vu, &prog);
    assert_eq!(vu.vi[2..6], [1, 0, 1, 0x41]);
}

#[test]
fn clip_flag_has_flag_latency() {
    let mut vu = vu1();
    vu.vf[1] = [f(2.0), 0, 0, f(1.0)];
    let fcget = |it: u32| 0x1C << 25 | it << 16;
    let prog = with_end(&[
        (clipw(1, 1), NOPL),
        (NOPU, fcget(2)),
        (NOPU, NOPL),
        (NOPU, NOPL),
        (NOPU, fcget(3)),
    ]);
    exec(&mut vu, &prog);
    assert_eq!(vu.vi[2], 0);
    assert_eq!(vu.vi[3], 1);
}

// ---- pipeline ----------------------------------------------------------------

#[test]
fn fmac_hazard_stalls_three_cycles() {
    let mut vu = vu1();
    vu.vf[2] = [f(1.0); 4];
    exec(
        &mut vu,
        &with_end(&[(add(XYZW, 1, 2, 2), NOPL), (add(XYZW, 3, 1, 1), NOPL)]),
    );
    assert_eq!(vu.cycle, 4 + 3);
    assert_eq!(vu.vf[3], [f(4.0); 4]);
    // Independent: one pair per cycle.
    let mut vu = vu1();
    exec(
        &mut vu,
        &with_end(&[(add(XYZW, 1, 2, 2), NOPL), (add(XYZW, 3, 2, 2), NOPL)]),
    );
    assert_eq!(vu.cycle, 4);
}

#[test]
fn hazard_is_per_field() {
    let mut vu = vu1();
    exec(
        &mut vu,
        &with_end(&[(add(X, 1, 2, 2), NOPL), (add(Y, 3, 1, 1), NOPL)]),
    );
    assert_eq!(vu.cycle, 4);
    let mut vu = vu1();
    // Broadcast of the pending field stalls.
    exec(
        &mut vu,
        &with_end(&[(add(X, 1, 2, 2), NOPL), (addbc(0, Y, 3, 2, 1), NOPL)]),
    );
    assert_eq!(vu.cycle, 7);
}

#[test]
fn hazard_distance_counts_down() {
    for gap in 0..5u64 {
        let mut vu = vu1();
        let mut prog = vec![(add(XYZW, 1, 2, 2), NOPL)];
        for _ in 0..gap {
            prog.push((NOPU, NOPL));
        }
        prog.push((add(XYZW, 3, 1, 1), NOPL));
        exec(&mut vu, &with_end(&prog));
        let stall = 3u64.saturating_sub(gap);
        assert_eq!(vu.cycle, gap + 4 + stall, "gap {gap}");
    }
}

#[test]
fn lower_reads_and_loads_stall_too() {
    let mut vu = vu1();
    exec(
        &mut vu,
        &with_end(&[(add(XYZW, 1, 2, 2), NOPL), (NOPU, sq(XYZW, 1, 0, 0))]),
    );
    assert_eq!(vu.cycle, 7);
    let mut vu = vu1();
    exec(
        &mut vu,
        &with_end(&[(NOPU, lq(XYZW, 1, 0, 0)), (add(XYZW, 3, 1, 1), NOPL)]),
    );
    assert_eq!(vu.cycle, 7);
}

#[test]
fn pair_reads_before_writes_and_upper_wins() {
    let mut vu = vu1();
    vu.vf[1] = [f(1.0), f(1.0), 0, 0];
    vu.vf[2] = [f(2.0), f(6.0), 0, 0];
    // Swap x through both pipes in one pair.
    exec(&mut vu, &with_end(&[(add(X, 1, 2, 0), mv(X, 2, 1))]));
    assert_eq!(vu.vf[1][0], f(2.0));
    assert_eq!(vu.vf[2][0], f(1.0));
    // Same destination: the upper result wins for x, the lower y lands.
    let mut vu = vu1();
    vu.vf[2] = [f(5.0), f(6.0), 0, 0];
    exec(
        &mut vu,
        &with_end(&[(addbc(3, X, 1, 0, 0), mv(X | Y, 1, 2))]),
    );
    assert_eq!(vu.vf[1][..2], [f(1.0), f(6.0)]);
}

#[test]
fn div_q_latency_is_seven() {
    let mut vu = vu1();
    vu.vf[1] = [f(1.0), 0, 0, 0];
    vu.vf[3] = [f(2.0), 0, 0, 0];
    vu.q = f(5.0);
    let mut prog = vec![(NOPU, div(1, 0, 3, 0))];
    prog.extend_from_slice(&[(NOPU, NOPL); 5]);
    prog.push((mulq(X, 4, 1), NOPL)); // cycle 6: old Q
    prog.push((mulq(X, 5, 1), NOPL)); // cycle 7: new Q
    exec(&mut vu, &with_end(&prog));
    assert_eq!(vu.vf[4][0], f(5.0));
    assert_eq!(vu.vf[5][0], f(0.5));
}

#[test]
fn waitq_stalls_until_q() {
    let mut vu = vu1();
    vu.vf[1] = [f(1.0), 0, 0, f(9.0)];
    exec(
        &mut vu,
        &with_end(&[(NOPU, sqrt_(1, 3)), (mulq(X, 4, 1), waitq())]),
    );
    assert_eq!(vu.vf[4][0], f(3.0));
    assert_eq!(vu.cycle, 7 + 1 + 2);
    let mut vu = vu1();
    vu.vf[1] = [f(1.0), 0, 0, f(4.0)];
    exec(
        &mut vu,
        &with_end(&[(NOPU, rsqrt(1, 0, 1, 3)), (mulq(X, 4, 1), waitq())]),
    );
    assert_eq!(vu.vf[4][0], f(0.5));
    assert_eq!(vu.cycle, 13 + 1 + 2);
}

#[test]
fn second_fdiv_waits_for_the_first() {
    let mut vu = vu1();
    vu.vf[1] = [f(1.0), f(4.0), 0, 0];
    exec(
        &mut vu,
        &with_end(&[(NOPU, div(1, 0, 1, 1)), (NOPU, div(1, 1, 1, 0))]),
    );
    assert_eq!(vu.cycle, 7 + 1 + 2);
    assert_eq!(vu.q, f(4.0));
}

#[test]
fn fdiv_status_d_and_i() {
    let mut vu = vu1();
    vu.vf[1] = [f(1.0), 0, 0, 0];
    exec(
        &mut vu,
        &with_end(&[(NOPU, div(1, 0, 1, 1)), (NOPU, waitq())]),
    );
    assert_eq!(vu.q, MAX);
    assert_eq!(vu.status, 0x20 | 0x800, "D + DS");
    exec(
        &mut vu,
        &with_end(&[(NOPU, div(1, 1, 1, 1)), (NOPU, waitq())]),
    );
    assert_eq!(vu.status, 0x10 | 0x400 | 0x800, "I now, DS kept");
    exec(
        &mut vu,
        &with_end(&[(NOPU, div(1, 0, 1, 0)), (NOPU, waitq())]),
    );
    assert_eq!(vu.status & 0x30, 0, "a clean divide clears I / D");
    assert_eq!(vu.status & 0xC00, 0xC00);
    vu.vf[2] = [f(-4.0), 0, 0, 0];
    exec(&mut vu, &with_end(&[(NOPU, sqrt_(2, 0)), (NOPU, waitq())]));
    assert_eq!(vu.q, f(2.0));
    assert_eq!(vu.status & 0x30, 0x10);
}

#[test]
fn efu_latency_waitp_and_mfp() {
    let mut vu = vu1();
    vu.vf[1] = [f(16.0), 0, 0, 0];
    vu.p = f(7.0);
    let prog = with_end(&[
        (NOPU, efu(0x78, 1, 0)), // ESQRT
        (NOPU, mfp(X, 2)),       // old P
        (NOPU, waitp()),
        (NOPU, mfp(X, 3)),
    ]);
    exec(&mut vu, &prog);
    assert_eq!(vu.vf[2][0], f(7.0));
    assert_eq!(vu.vf[3][0], f(4.0));
    // ESQRT issued at 0, WAITP issues at 12, MFP at 13, E pair 14-15.
    assert_eq!(vu.cycle, 16);
}

#[test]
fn efu_throughput_is_latency_minus_one() {
    let mut vu = vu1();
    vu.vf[1] = [f(4.0), 0, 0, 0];
    exec(
        &mut vu,
        &with_end(&[(NOPU, efu(0x7A, 1, 0)), (NOPU, efu(0x7A, 1, 0))]),
    );
    // ERCPR latency 12: the second issues at 11.
    assert_eq!(vu.cycle, 11 + 1 + 2);
    assert_eq!(vu.p, f(0.25));
}

#[test]
fn efu_results() {
    let mut vu = vu1();
    let run1 = |vu: &mut Vu, code: u32, v: [u32; 4], fsf: u32| {
        vu.vf[1] = v;
        exec(vu, &with_end(&[(NOPU, efu(code, 1, fsf)), (NOPU, waitp())]));
        vu.p
    };
    let v123 = [f(1.0), f(2.0), f(3.0), f(4.0)];
    assert_eq!(run1(&mut vu, 0x70, v123, 0), f(14.0), "ESADD");
    assert_eq!(
        run1(&mut vu, 0x71, v123, 0),
        f(1.0 / 14.0),
        "ERSADD"
    );
    let v345 = [f(3.0), f(4.0), 0, 0];
    assert_eq!(run1(&mut vu, 0x72, v345, 0), f(5.0), "ELENG");
    assert_eq!(
        run1(&mut vu, 0x73, v345, 0),
        f(0.2),
        "ERLENG"
    );
    assert_eq!(run1(&mut vu, 0x76, v123, 0), f(10.0), "ESUM");
    assert_eq!(run1(&mut vu, 0x78, v123, 3), f(2.0), "ESQRT of w");
    assert_eq!(run1(&mut vu, 0x79, v123, 3), f(0.5), "ERSQRT");
    assert_eq!(run1(&mut vu, 0x7A, v123, 1), f(0.5), "ERCPR");
    let pio2 = f(std::f32::consts::FRAC_PI_2);
    assert_eq!(
        run1(&mut vu, 0x7C, [pio2, 0, 0, 0], 0),
        ONE,
        "ESIN(pi/2) to the nearest"
    );
    assert_eq!(run1(&mut vu, 0x7C, [0, 0, 0, 0], 0), 0, "ESIN(0)");
    assert_eq!(
        run1(&mut vu, 0x7D, [ONE, 0, 0, 0], 0),
        0x3F49_0FDA,
        "EATAN(1) = pi/4 truncated"
    );
    assert_eq!(
        run1(&mut vu, 0x74, [ONE, ONE, 0, 0], 0),
        0x3F49_0FDA,
        "EATANxy"
    );
    assert_eq!(
        run1(&mut vu, 0x75, [ONE, 0, ONE, 0], 0),
        0x3F49_0FDA,
        "EATANxz"
    );
    assert_eq!(run1(&mut vu, 0x7E, [0, 0, 0, 0], 0), ONE, "EEXP(0)");
    // Against the host's libm over the ranges the manual gives for the
    // approximations: sine within a quarter turn, arctangent from 0 to 1,
    // the exponential from 0 on (reference only).
    let mut worst = [0f64; 3];
    for k in 1..200 {
        let x = k as f32 * 0.005;
        for (n, (code, want)) in [
            (0x7C, (x as f64 * 1.5).sin()),
            (0x7D, (x as f64).atan()),
            (0x7E, (-(x as f64)).exp()),
        ]
        .into_iter()
        .enumerate()
        {
            let input = if n == 0 { x * 1.5 } else { x };
            let got = f32::from_bits(run1(&mut vu, code, [f(input), 0, 0, 0], 0)) as f64;
            worst[n] = worst[n].max((got - want).abs());
        }
    }
    assert!(
        worst[0] < 2.0e-7 && worst[1] < 2.0e-7 && worst[2] < 2.0e-6,
        "sin, atan, exp off by {worst:?}"
    );
}

#[test]
fn efu_is_absent_on_vu0() {
    let mut vu = Vu::new(0);
    vu.vf[1] = [f(4.0), 0, 0, 0];
    exec(
        &mut vu,
        &with_end(&[(NOPU, efu(0x78, 1, 0)), (NOPU, waitp())]),
    );
    assert_eq!(vu.p, 0);
}

// ---- lower: integer, memory, branches ----------------------------------------

#[test]
fn integer_ops() {
    let mut vu = vu1();
    let prog = with_end(&[
        (NOPU, iaddiu(1, 0, 0x7FFF)),
        (NOPU, iaddiu(2, 0, 0x0F0F)),
        (NOPU, iadd(3, 1, 2)),
        (NOPU, lr(0x31, 2, 1, 4)),    // ISUB vi4 = vi1 - vi2
        (NOPU, lr(0x32, 2, 2, 0x1F)), // IADDI vi2 += -1
        (NOPU, lr(0x34, 2, 1, 5)),    // IAND
        (NOPU, lr(0x35, 2, 1, 6)),    // IOR
        (NOPU, isubiu(7, 0, 1)),
        (NOPU, iaddiu(0, 0, 5)), // VI0 stays 0
    ]);
    exec(&mut vu, &prog);
    assert_eq!(vu.vi[1], 0x7FFF);
    assert_eq!(vu.vi[2], 0x0F0E);
    assert_eq!(vu.vi[3], 0x7FFFu16.wrapping_add(0x0F0F));
    assert_eq!(vu.vi[4], 0x7FFF - 0x0F0F);
    assert_eq!(vu.vi[5], 0x0F0E);
    assert_eq!(vu.vi[6], 0x7FFF);
    assert_eq!(vu.vi[7], 0xFFFF);
    assert_eq!(vu.vi[0], 0);
}

#[test]
fn load_store_with_offsets_masks_and_wrap() {
    let mut vu = vu1();
    vu.vf[1] = [1, 2, 3, 4];
    vu.vi[2] = 0x10;
    let prog = with_end(&[
        (NOPU, sq(XYZW, 1, 2, 3)),     // [0x13] = vf1
        (NOPU, sq(Y | W, 1, 2, -1)),   // [0x0F].yw
        (NOPU, lq(X | Z, 3, 2, 3)),    // vf3.xz = [0x13]
        (NOPU, sq(XYZW, 1, 0, 0x400)), // 1024 wraps to 0 on VU1? (imm11 is -1024)
    ]);
    exec(&mut vu, &prog);
    let rd = |vu: &Vu, q: usize| {
        [0, 1, 2, 3].map(|k| {
            u32::from_le_bytes(
                vu.data[q * 16 + 4 * k..q * 16 + 4 * k + 4]
                    .try_into()
                    .unwrap(),
            )
        })
    };
    assert_eq!(rd(&vu, 0x13), [1, 2, 3, 4]);
    assert_eq!(rd(&vu, 0x0F), [0, 2, 0, 4]);
    assert_eq!(vu.vf[3], [1, 0, 3, 0]);
    // VI0 + (-1024) wraps to quadword 1024 - 1024 = 0 of 1024.
    assert_eq!(rd(&vu, 0), [1, 2, 3, 4]);
    // VU0's 4 KiB wrap at 256 quadwords.
    let mut v0 = Vu::new(0);
    v0.vf[1] = [9, 9, 9, 9];
    v0.vi[2] = 0x105;
    exec(&mut v0, &with_end(&[(NOPU, sq(X, 1, 2, 0))]));
    assert_eq!(rd(&v0, 5)[0], 9);
}

#[test]
fn lqi_sqi_lqd_sqd_move_the_pointer() {
    let mut vu = vu1();
    vu.vf[1] = [1, 1, 1, 1];
    vu.vf[2] = [2, 2, 2, 2];
    vu.vi[1] = 10;
    let prog = with_end(&[
        (NOPU, lx(0x35, XYZW, 1, 1)), // SQI vf1, (vi1++)
        (NOPU, lx(0x35, XYZW, 1, 2)), // SQI vf2, (vi1++)
        (NOPU, lx(0x36, XYZW, 3, 1)), // LQD vf3, (--vi1)
        (NOPU, lx(0x37, XYZW, 1, 2)), // SQD vf2, (--vi1)   -> [10] = vf2
        (NOPU, lx(0x34, XYZW, 4, 1)), // LQI vf4, (vi1++)
    ]);
    exec(&mut vu, &prog);
    assert_eq!(vu.vf[3], [2; 4]);
    assert_eq!(vu.vf[4], [2; 4]);
    assert_eq!(vu.vi[1], 11);
}

#[test]
fn integer_loads_and_stores() {
    let mut vu = vu1();
    vu.vi[1] = 0xBEEF;
    vu.vi[2] = 4;
    let prog = with_end(&[
        (NOPU, isw(Y | W, 1, 2, 1)), // [5].yw = 0xBEEF
        (NOPU, ilw(Y, 3, 2, 1)),     // vi3 = [5].y
        (NOPU, ilw(X, 4, 2, 1)),     // vi4 = [5].x = 0
        (NOPU, lx(0x3F, Z, 1, 2)),   // ISWR.z vi1, (vi2)
        (NOPU, lx(0x3E, Z, 5, 2)),   // ILWR.z vi5, (vi2)
    ]);
    exec(&mut vu, &prog);
    assert_eq!(vu.vi[3], 0xBEEF);
    assert_eq!(vu.vi[4], 0);
    assert_eq!(vu.vi[5], 0xBEEF);
    let w = u32::from_le_bytes(vu.data[5 * 16 + 4..5 * 16 + 8].try_into().unwrap());
    assert_eq!(w, 0xBEEF, "stored zero-extended");
}

#[test]
fn move_mr32_mfir_mtir() {
    let mut vu = vu1();
    vu.vf[1] = [1, 2, 3, 4];
    vu.vi[1] = 0xFFFE;
    let prog = with_end(&[
        (NOPU, mv(XYZW, 2, 1)),
        (NOPU, lx(0x31, XYZW, 3, 1)),  // MR32
        (NOPU, lx(0x3D, X | W, 4, 1)), // MFIR vf4.xw = -2
        (NOPU, lx(0x3C, 2, 5, 1)),     // MTIR vi5 = vf1.z
    ]);
    exec(&mut vu, &prog);
    assert_eq!(vu.vf[2], [1, 2, 3, 4]);
    assert_eq!(vu.vf[3], [2, 3, 4, 1]);
    assert_eq!(vu.vf[4], [0xFFFF_FFFE, 0, 0, 0xFFFF_FFFE]);
    assert_eq!(vu.vi[5], 3);
}

#[test]
fn branch_delay_slot_and_e_bit() {
    let mut vu = vu1();
    let one = |r| iaddiu(r, 0, 1);
    let prog = [
        (NOPU, iaddiu(1, 0, 5)),
        (NOPU, b(2)),   // -> pair 4
        (NOPU, one(2)), // delay slot runs
        (NOPU, one(3)), // skipped
        (NOPU | E_BIT, one(4)),
        (NOPU, one(5)), // E delay slot runs
        (NOPU, one(6)), // not run
    ];
    assert_eq!(exec(&mut vu, &prog), VuStop::Ended);
    assert_eq!(vu.vi[1..7], [5, 1, 0, 1, 1, 0]);
    assert_eq!(vu.tpc, 6);
    assert!(!vu.running());
    assert_eq!(vu.run(100, &mut NullHost), VuStop::Idle);
}

#[test]
fn branch_after_back_to_back_loads_sees_the_pointer_before_the_run() {
    let mut vu = vu1();
    vu.vi[1] = 9;
    vu.vi[2] = 9;
    let prog = with_end(&[
        (NOPU, lx(0x34, XYZW, 4, 1)),
        (NOPU, lx(0x34, XYZW, 5, 1)),
        (NOPU, ibne(1, 2, 2)),
        (NOPU, NOPL),
        (NOPU, iaddiu(3, 1, 0)),
    ]);
    load(&mut vu, &prog);
    vu.start(0);
    vu.run(2, &mut NullHost);
    let mut saved = aruan_snap::Writer::new();
    vu.save(&mut saved);
    let mut restored = vu1();
    restored.load(&mut aruan_snap::Reader::new(&saved.buf)).unwrap();
    for state in [&mut vu, &mut restored] {
        assert_eq!(state.run(20, &mut NullHost), VuStop::Ended);
        assert_eq!(state.vi[1], 11);
        assert_eq!(state.vi[3], 11);
    }
}

#[test]
fn loop_with_ibne() {
    let mut vu = vu1();
    let prog = with_end(&[
        (NOPU, iaddiu(1, 0, 3)),
        (NOPU, isubiu(1, 1, 1)),
        (NOPU, ibne(1, 0, -2)),
        (NOPU, iaddiu(2, 2, 1)), // delay slot, every pass
    ]);
    exec(&mut vu, &prog);
    assert_eq!(vu.vi[1], 0);
    assert_eq!(vu.vi[2], 3);
}

#[test]
fn conditional_branches() {
    let cases: [(u32, i16, bool); 13] = [
        (0x2C, -1, true),
        (0x2C, 0, false),
        (0x2D, 1, true),
        (0x2D, 0, false),
        (0x2E, 0, true),
        (0x2E, -5, true),
        (0x2E, 1, false),
        (0x2F, 0, true),
        (0x2F, -1, false),
        (0x28, 7, true), // IBEQ vi1, vi2 (vi2 = 7)
        (0x28, 6, false),
        (0x29, 6, true),
        (0x29, 7, false),
    ];
    for (op, v, taken) in cases {
        let mut vu = vu1();
        vu.vi[1] = v as u16;
        vu.vi[2] = 7;
        let br = li(op, 0, 2, 1, 3);
        let prog = [
            (NOPU, br),
            (NOPU, NOPL),
            (NOPU | E_BIT, iaddiu(3, 0, 1)),
            (NOPU, NOPL),
            (NOPU | E_BIT, iaddiu(4, 0, 1)),
            (NOPU, NOPL),
        ];
        exec(&mut vu, &prog);
        assert_eq!(
            (vu.vi[3], vu.vi[4]),
            if taken { (0, 1) } else { (1, 0) },
            "op {op:x} v {v}"
        );
    }
}

#[test]
fn bal_jr_jalr() {
    let mut vu = vu1();
    let prog = [
        (NOPU, li(0x21, 0, 15, 0, 3)), // BAL vi15, +3 -> 4
        (NOPU, NOPL),
        (NOPU | E_BIT, iaddiu(3, 0, 7)),
        (NOPU, NOPL),
        (NOPU, iaddiu(4, 0, 9)),
        (NOPU, li(0x24, 0, 0, 15, 0)), // JR vi15
        (NOPU, NOPL),
    ];
    assert_eq!(exec(&mut vu, &prog), VuStop::Ended);
    assert_eq!((vu.vi[15], vu.vi[3], vu.vi[4]), (2, 7, 9));
    let mut vu = vu1();
    vu.vi[1] = 4;
    let prog = [
        (NOPU, li(0x25, 0, 14, 1, 0)), // JALR vi14, vi1
        (NOPU, NOPL),
        (NOPU | E_BIT, NOPL),
        (NOPU, NOPL),
        (NOPU, li(0x24, 0, 0, 14, 0)),
        (NOPU, NOPL),
    ];
    assert_eq!(exec(&mut vu, &prog), VuStop::Ended);
    assert_eq!(vu.vi[14], 2);
    assert_eq!(vu.tpc, 4, "ended after 2 + its slot 3");
}

#[test]
fn i_bit_loads_i_for_the_next_pair() {
    let mut vu = vu1();
    vu.vf[1] = [ONE; 4];
    vu.i = f(3.0);
    let prog = with_end(&[(muli(X, 2, 1) | I_BIT, f(2.0)), (muli(X, 3, 1), NOPL)]);
    exec(&mut vu, &prog);
    assert_eq!(vu.vf[2][0], f(3.0));
    assert_eq!(vu.vf[3][0], f(2.0));
    assert_eq!(vu.i, f(2.0));
}

#[test]
fn d_and_t_bits_break_only_when_enabled() {
    let mut vu = vu1();
    let prog = with_end(&[
        (NOPU | D_BIT, iaddiu(1, 0, 1)),
        (NOPU | T_BIT, iaddiu(2, 0, 1)),
    ]);
    assert_eq!(exec(&mut vu, &prog), VuStop::Ended);
    let mut vu = vu1();
    vu.de = true;
    vu.te = true;
    assert_eq!(exec(&mut vu, &prog), VuStop::DBit);
    assert_eq!((vu.tpc, vu.vi[1], vu.running()), (1, 1, false));
    vu.resume();
    assert_eq!(vu.run(100, &mut NullHost), VuStop::TBit);
    assert_eq!((vu.tpc, vu.vi[2]), (2, 1));
    vu.resume();
    assert_eq!(vu.run(100, &mut NullHost), VuStop::Ended);
}

#[test]
fn m_bit_sets_sync() {
    let mut vu = Vu::new(0);
    exec(&mut vu, &with_end(&[(NOPU | M_BIT, NOPL)]));
    assert!(vu.m_sync);
}

#[test]
fn budget_stops_between_pairs() {
    let mut vu = vu1();
    load(
        &mut vu,
        &with_end(&[(NOPU, iaddiu(1, 0, 1)), (NOPU, iaddiu(2, 0, 1))]),
    );
    vu.start(0);
    assert_eq!(vu.run(1, &mut NullHost), VuStop::Budget);
    assert_eq!((vu.vi[1], vu.vi[2], vu.tpc), (1, 0, 1));
    assert_eq!(vu.run(1000, &mut NullHost), VuStop::Ended);
    assert_eq!(vu.vi[2], 1);
}

#[test]
fn rnext_rget_rinit_rxor() {
    let mut vu = vu1();
    vu.vf[1] = [0x1234_5678, 0, 0, 0];
    let prog = with_end(&[
        (NOPU, lx(0x42, 0, 0, 1)), // RINIT R, vf1x
        (NOPU, lx(0x41, X, 2, 0)), // RGET
        (NOPU, lx(0x40, X, 3, 0)), // RNEXT
        (NOPU, lx(0x43, 0, 0, 1)), // RXOR
    ]);
    exec(&mut vu, &prog);
    assert_eq!(vu.vf[2][0], 0x3F80_0000 | (0x1234_5678 & 0x7F_FFFF));
    assert_eq!(vu.vf[3][0], rnext_step(vu.vf[2][0]));
    assert_eq!(
        vu.r,
        0x3F80_0000 | ((vu.vf[3][0] ^ 0x1234_5678) & 0x7F_FFFF)
    );
    // The generator's period is 2^23 - 1 and stays in [1, 2).
    let start = rnext_step(ONE | 1);
    let mut r = start;
    let mut n = 0u32;
    loop {
        r = rnext_step(r);
        n += 1;
        assert_eq!(r & 0xFF80_0000, ONE);
        if r == start {
            break;
        }
    }
    assert_eq!(n, (1 << 23) - 1);
}

#[test]
fn xtop_xitop_and_xgkick() {
    struct Gif(Vec<(u16, u32)>);
    impl VuHost for Gif {
        fn xgkick(&mut self, data: &[u8], q: u16) {
            let o = q as usize * 16;
            self.0
                .push((q, u32::from_le_bytes(data[o..o + 4].try_into().unwrap())));
        }
        fn vu1_read(&mut self, _: u16) -> [u32; 4] {
            [0; 4]
        }
        fn vu1_write(&mut self, _: u16, _: [u32; 4]) {}
    }
    let mut vu = vu1();
    vu.top = 0x1234;
    vu.itop = 0x0567;
    vu.vi[1] = 0x405; // wraps to 5
    vu.data[5 * 16..5 * 16 + 4].copy_from_slice(&0xCAFEu32.to_le_bytes());
    load(
        &mut vu,
        &with_end(&[
            (NOPU, lx(0x68, 0, 2, 0)),
            (NOPU, lx(0x69, 0, 3, 0)),
            (NOPU, lx(0x6C, 0, 0, 1)),
        ]),
    );
    vu.start(0);
    let mut g = Gif(vec![]);
    assert_eq!(vu.run(100, &mut g), VuStop::Ended);
    assert_eq!((vu.vi[2], vu.vi[3]), (0x234, 0x167));
    assert_eq!(g.0, vec![(5, 0xCAFE)]);
    // A transfer can straddle a scheduler deadline or a savestate.
    // SQ in the next pair supplies the final word, the later SQ is too late.
    load(&mut vu, &with_end(&[
        (NOPU, lx(0x6C, 0, 0, 1)),
        (NOPU, sq(15, 2, 0, 5)),
        (NOPU, sq(15, 0, 0, 5)),
    ]));
    vu.vf[2][0] = 0xBEEF;
    vu.start(0);
    assert_eq!(vu.run(1, &mut g), VuStop::Budget);
    assert_eq!(g.0.len(), 1);
    let mut saved = aruan_snap::Writer::new();
    vu.save(&mut saved);
    let mut restored = vu1();
    restored.load(&mut aruan_snap::Reader::new(&saved.buf)).unwrap();
    restored.vi[1] = 0;
    assert_eq!(restored.run(100, &mut g), VuStop::Ended);
    assert_eq!(g.0, vec![(5, 0xCAFE), (5, 0xBEEF)]);
    let mut v0 = Vu::new(0);
    v0.itop = 0x1FF;
    exec(
        &mut v0,
        &with_end(&[(NOPU, lx(0x69, 0, 3, 0)), (NOPU, lx(0x68, 0, 2, 0))]),
    );
    assert_eq!((v0.vi[3], v0.vi[2]), (0xFF, 0));
}

struct Vu1Host(Vu);
impl VuHost for Vu1Host {
    fn xgkick(&mut self, _: &[u8], _: u16) {}
    fn vu1_read(&mut self, q: u16) -> [u32; 4] {
        self.0.reg_read(q)
    }
    fn vu1_write(&mut self, q: u16, v: [u32; 4]) {
        self.0.reg_write(q, v)
    }
}

#[test]
fn vu0_sees_vu1_registers_at_0x4000() {
    let mut h = Vu1Host(vu1());
    h.0.vf[3] = [1, 2, 3, 4];
    h.0.vi[5] = 77;
    h.0.status = 0x41;
    let mut v0 = Vu::new(0);
    v0.vf[1] = [9, 8, 7, 6];
    v0.vi[1] = 0x400;
    load(
        &mut v0,
        &with_end(&[
            (NOPU, lq(XYZW, 2, 1, 3)),    // VU1 VF03
            (NOPU, sq(Y, 1, 1, 7)),       // VU1 VF07.y = 8
            (NOPU, ilw(X, 3, 1, 0x25)),   // VU1 VI05
            (NOPU, isw(X, 1, 1, 0x26)),   // VU1 VI06 = 0x400
            (NOPU, lq(XYZW, 4, 1, 0x30)), // VU1 status
        ]),
    );
    v0.start(0);
    assert_eq!(v0.run(100, &mut h), VuStop::Ended);
    assert_eq!(v0.vf[2], [1, 2, 3, 4]);
    assert_eq!(h.0.vf[7], [0, 8, 0, 0]);
    assert_eq!(v0.vi[3], 77);
    assert_eq!(h.0.vi[6], 0x400);
    assert_eq!(v0.vf[4][0], 0x41);
}

#[test]
fn reg_window_map() {
    let mut vu = vu1();
    vu.q = 1;
    vu.i = 2;
    vu.p = 3;
    vu.r = ONE | 4;
    vu.clip = 5;
    vu.mac = 6;
    vu.tpc = 7;
    let rd = |vu: &Vu, n: u16| vu.reg_read(0x400 + n)[0];
    assert_eq!(
        [rd(&vu, 0x32), rd(&vu, 0x31), rd(&vu, 0x34), rd(&vu, 0x35)],
        [5, 6, 4, 2]
    );
    assert_eq!([rd(&vu, 0x36), rd(&vu, 0x37), rd(&vu, 0x3A)], [1, 3, 7]);
    assert_eq!(vu.reg_read(0x400), [0, 0, 0, ONE]);
    vu.reg_write(0x400, [1; 4]);
    vu.reg_write(0x420, [1; 4]);
    vu.reg_write(0x437, [9, 0, 0, 0]);
    vu.reg_write(0x431, [9, 0, 0, 0]);
    assert_eq!(
        (vu.vf[0], vu.vi[0], vu.p, vu.mac),
        ([0, 0, 0, ONE], 0, 9, 6)
    );
}

// ---- macro mode ----------------------------------------------------------------

fn cop2(low: u32) -> u32 {
    0x12 << 26 | 1 << 25 | low
}

#[test]
fn macro_fmac_and_stalls() {
    let mut vu = Vu::new(0);
    vu.vf[1] = [f(1.0); 4];
    assert_eq!(vu.macro_op(cop2(add(XYZW, 2, 1, 1))), 1);
    assert_eq!(
        vu.macro_op(cop2(add(XYZW, 3, 2, 2))),
        4,
        "1 + 3 stall cycles"
    );
    assert_eq!(vu.vf[3], [f(4.0); 4]);
    vu.macro_op(cop2(add(XYZW, 4, 3, 3)));
    vu.idle(10);
    assert_eq!(
        vu.macro_op(cop2(add(XYZW, 5, 4, 4))),
        1,
        "the EE spent the latency elsewhere"
    );
    // The second table: VMULA / VMADD / VCLIP / VNOP / VFTOI.
    vu.vf[6] = [f(2.0), 0, 0, f(1.0)];
    vu.macro_op(cop2(mula(X, 1, 1)));
    vu.macro_op(cop2(clipw(6, 6)));
    assert_eq!(vu.macro_op(cop2(NOPU)), 1);
    assert_eq!(vu.cfc2(18), 1);
    assert_eq!(vu.acc[0], ONE);
}

#[test]
fn macro_lower_ops() {
    let mut vu = Vu::new(0);
    let viadd = cop2(lr(0x30, 2, 1, 3) & 0x01FF_FFFF);
    vu.vi[1] = 5;
    vu.vi[2] = 6;
    vu.macro_op(viadd);
    assert_eq!(vu.vi[3], 11);
    vu.macro_op(cop2(lr(0x32, 4, 3, 0x1E) & 0x01FF_FFFF)); // VIADDI vi4 = vi3 - 2
    assert_eq!(vu.vi[4], 9);
    vu.macro_op(cop2(lr(0x34, 2, 1, 5) & 0x01FF_FFFF));
    vu.macro_op(cop2(lr(0x35, 2, 1, 6) & 0x01FF_FFFF));
    vu.macro_op(cop2(lr(0x31, 2, 1, 7) & 0x01FF_FFFF));
    assert_eq!(vu.vi[5..8], [4, 7, 0xFFFF]);
    vu.vf[1] = [1, 2, 3, 4];
    vu.macro_op(cop2(lx(0x30, XYZW, 2, 1) & 0x01FF_FFFF)); // VMOVE
    vu.macro_op(cop2(lx(0x31, XYZW, 3, 1) & 0x01FF_FFFF)); // VMR32
    assert_eq!(vu.vf[2], [1, 2, 3, 4]);
    assert_eq!(vu.vf[3], [2, 3, 4, 1]);
    vu.vi[8] = 3;
    vu.macro_op(cop2(lx(0x35, XYZW, 8, 1) & 0x01FF_FFFF)); // VSQI vf1, (vi8++)
    vu.macro_op(cop2(lx(0x36, XYZW, 9, 8) & 0x01FF_FFFF)); // VLQD vf9, (--vi8)
    assert_eq!((vu.vf[9], vu.vi[8]), ([1, 2, 3, 4], 3));
    vu.macro_op(cop2(lx(0x3F, X, 5, 8) & 0x01FF_FFFF)); // VISWR.x vi5, (vi8)
    vu.macro_op(cop2(lx(0x3E, X, 10, 8) & 0x01FF_FFFF)); // VILWR.x vi10, (vi8)
    assert_eq!(vu.vi[10], 4);
}

#[test]
fn macro_div_waitq_and_q_reads() {
    let mut vu = Vu::new(0);
    vu.vf[1] = [f(1.0), f(4.0), 0, 0];
    assert_eq!(vu.macro_op(cop2(div(1, 0, 1, 1) & 0x01FF_FFFF)), 1);
    vu.macro_op(cop2(mulq(X, 2, 1)));
    assert_eq!(vu.vf[2][0], 0, "Q not there yet");
    assert_eq!(vu.cfc2(22), f(0.25), "CFC2 waits for it");
    assert_eq!(vu.macro_op(cop2(waitq() & 0x01FF_FFFF)), 6);
    vu.macro_op(cop2(mulq(X, 3, 1)));
    assert_eq!(vu.vf[3][0], f(0.25));
}

#[test]
fn macro_vcallms_and_vcallmsr() {
    let mut vu = Vu::new(0);
    assert_eq!(vu.macro_op(cop2(5 << 6 | 0x38)), 1);
    assert!(vu.running());
    assert_eq!(vu.tpc, 5);
    vu.force_break();
    vu.ctc2(27, 9);
    vu.macro_op(cop2(0x39));
    assert_eq!((vu.running(), vu.tpc), (true, 9));
    // Starting runs the program in micro mode.
    vu.force_break();
    load(&mut vu, &with_end(&[(NOPU, iaddiu(1, 0, 42))]));
    vu.macro_op(cop2(0x38));
    assert_eq!(vu.run(100, &mut NullHost), VuStop::Ended);
    assert_eq!(vu.cfc2(1), 42);
}

#[test]
fn macro_ignores_other_words() {
    let mut vu = Vu::new(0);
    let before = vu.vf;
    assert_eq!(vu.macro_op(0x4800_0000), 1, "CO clear");
    assert_eq!(
        vu.macro_op(cop2(lx(0x6C, 0, 0, 1) & 0x01FF_FFFF)),
        1,
        "XGKICK has no macro form"
    );
    assert_eq!(vu.macro_op(0), 1);
    assert_eq!(vu.vf, before);
}

#[test]
fn cfc2_ctc2_registers() {
    let mut vu = Vu::new(0);
    vu.ctc2(0, 5);
    vu.ctc2(3, 0x12345);
    assert_eq!((vu.cfc2(0), vu.cfc2(3)), (0, 0x2345));
    vu.ctc2(16, 0xFFF);
    assert_eq!(vu.cfc2(16), 0xFC0, "only sticky bits are writable");
    vu.ctc2(17, 0xFFFF);
    assert_eq!(vu.cfc2(17), 0, "MAC is read only");
    vu.ctc2(18, 0xFFFF_FFFF);
    assert_eq!(vu.cfc2(18), 0xFF_FFFF);
    vu.ctc2(20, 0xFFFF_FFFF);
    assert_eq!(vu.cfc2(20), 0x7F_FFFF, "the fraction alone is read");
    vu.ctc2(21, f(1.5));
    vu.ctc2(22, f(2.5));
    assert_eq!((vu.cfc2(21), vu.cfc2(22)), (f(1.5), f(2.5)));
    vu.ctc2(26, 7);
    assert_eq!(vu.cfc2(26), 0, "TPC is read only");
    vu.ctc2(27, 0x1_0010);
    assert_eq!(vu.cfc2(27), 0x10);
    // Two of the numbers without a register read a fixed pattern, whatever
    // is written to them.
    vu.ctc2(19, 1);
    vu.ctc2(24, 1);
    assert_eq!((vu.cfc2(19), vu.cfc2(24)), (0x2E30, 0x0C0C));
    for r in [23, 25, 28, 29, 30, 31] {
        assert_eq!(vu.cfc2(r), 0);
    }
}

// ---- system ----------------------------------------------------------------------

#[test]
fn savestate_keeps_the_pipeline() {
    let mut a = vu1();
    a.vf[1] = [f(1.0), f(3.0), f(16.0), f(2.0)];
    let prog = with_end(&[
        (add(XYZW, 2, 1, 1), div(1, 0, 1, 1)),
        (NOPU, efu(0x78, 1, 2)),
        (mul(XYZW, 3, 2, 2), NOPL),
        (mulq(XYZW, 4, 1), waitq()),
        (NOPU, waitp()),
        (NOPU, mfp(XYZW, 5)),
        (NOPU, b(1)),
        (NOPU, iaddiu(1, 0, 3)),
        (NOPU, iaddiu(2, 0, 3)),
    ]);
    load(&mut a, &prog);
    a.start(0);
    assert_eq!(a.run(2, &mut NullHost), VuStop::Budget);
    let mut w = aruan_snap::Writer::new();
    a.save(&mut w);
    let mut b = vu1();
    b.load(&mut aruan_snap::Reader::new(&w.buf)).unwrap();
    assert_eq!(a.run(1000, &mut NullHost), VuStop::Ended);
    assert_eq!(b.run(1000, &mut NullHost), VuStop::Ended);
    let (mut wa, mut wb) = (aruan_snap::Writer::new(), aruan_snap::Writer::new());
    a.save(&mut wa);
    b.save(&mut wb);
    assert_eq!(wa.buf, wb.buf);
    let q3 = float::div(f(1.0), f(3.0)).v;
    assert_eq!(a.vf[4], a.vf[1].map(|x| float::mul(x, q3).v));
    assert_eq!(a.vf[5], [f(4.0); 4]);
    // Wrong unit and truncation are refused.
    let mut v0 = Vu::new(0);
    assert!(v0.load(&mut aruan_snap::Reader::new(&w.buf)).is_err());
    assert!(b.load(&mut aruan_snap::Reader::new(&w.buf[..100])).is_err());
}

#[test]
fn reset_clears_registers_keeps_memory() {
    let mut vu = vu1();
    vu.vf[3] = [1; 4];
    vu.vi[3] = 3;
    vu.status = 0xFFF;
    vu.data[0] = 0xAA;
    vu.micro[0] = 0xBB;
    vu.start(4);
    vu.reset();
    assert_eq!(vu.vf[3], [0; 4]);
    assert_eq!(vu.vf[0], [0, 0, 0, ONE]);
    assert_eq!((vu.vi[3], vu.status, vu.running()), (0, 0, false));
    assert_eq!((vu.data[0], vu.micro[0]), (0xAA, 0xBB));
    assert_eq!((vu.micro.len(), Vu::new(0).micro.len()), (16384, 4096));
}

#[test]
fn disassembly() {
    assert_eq!(
        disasm_upper(add(XYZW, 1, 2, 3)),
        "ADD.xyzw VF01, VF02, VF03"
    );
    assert_eq!(
        disasm_upper(addbc(3, X | Y, 1, 2, 3) | E_BIT),
        "ADDw.xy VF01, VF02, VF03w [E]"
    );
    assert_eq!(disasm_upper(mula(Z, 4, 5)), "MULA.z ACC, VF04, VF05");
    assert_eq!(disasm_upper(clipw(1, 2)), "CLIPw.xyz VF01, VF02w");
    assert_eq!(disasm_upper(NOPU), "NOP");
    assert_eq!(disasm_lower(NOPL), "NOP");
    assert_eq!(disasm_lower(lq(XYZW, 1, 2, -3)), "LQ.xyzw VF01, -3(VI02)");
    assert_eq!(disasm_lower(div(1, 0, 2, 3)), "DIV Q, VF01x, VF02w");
    assert_eq!(disasm_lower(ibne(1, 2, -4)), "IBNE VI01, VI02, -4");
    assert_eq!(disasm_lower(efu(0x7C, 3, 1)), "ESIN P, VF03y");
    assert_eq!(disasm_lower(waitq()), "WAITQ");
    assert!(disasm_pair(NOPU | I_BIT, f(1.0)).ends_with("LOI 0x3f800000"));
}

#[test]
fn decoder_covers_the_whole_upper_table() {
    // Every defined upper opcode decodes; the reserved ones don't.
    let mut defined = 0;
    for op in 0..0x40u32 {
        if !matches!(decode_upper(op), Upper::Invalid(_)) {
            defined += 1;
        }
    }
    assert_eq!(
        defined,
        0x30 + 4,
        "0x00-0x2F plus the four second-table selectors"
    );
    let mut second = 0;
    for code in 0..0x80u32 {
        let w = (code >> 2) << 6 | 0x3C | (code & 3);
        if !matches!(decode_upper(w), Upper::Invalid(_)) {
            second += 1;
        }
    }
    assert_eq!(second, 0x2F, "0x00-0x2F except 0x2B");
}

#[cfg(target_arch="x86_64")]
#[test]
fn avx2_partial_results_preserve_mxcsr_with_signalling_nan_lanes() {
    if !std::is_x86_feature_detected!("avx2") { return; }
    use std::arch::asm;
    let mode = 0x5f84u32; // Round up, all exceptions masked, divide-by-zero sticky.
    for op in [Fmac::Add, Fmac::Sub, Fmac::Mul, Fmac::Madd, Fmac::Msub] {
        for active in [0x3f80_0123, 0x7fff_ffff, 0x0080_0000, 0x8000_0000] {
            let a = [active, 0x7f80_0001, 0xff80_0010, active];
            let b = [0xbf80_0678, 0, 0, 0x3f00_0001];
            let (mut host, mut after) = (0u32, 0u32);
            // SAFETY: AVX2 was detected. Restore the caller's environment
            // before doing any comparisons or calling assertion machinery.
            let packed = unsafe {
                asm!("stmxcsr [{h}]", "ldmxcsr [{m}]", h = in(reg) &mut host,
                    m = in(reg) &mode, options(nostack, preserves_flags));
                let result = packed_fmac_avx2(op, a, b, a, 9);
                asm!("stmxcsr [{a}]", "ldmxcsr [{h}]", a = in(reg) &mut after,
                    h = in(reg) &host, options(nostack, preserves_flags));
                result
            };
            assert_eq!(after, mode);
            let (vals, flags) = packed.unwrap();
            let (exact, mac) = unsafe { exact_avx2(op, a, b, a, 9) }.unwrap();
            assert_eq!((vals[0], vals[3], flags), (exact[0], exact[3], mac));
        }
    }
}

#[cfg(target_arch="x86_64")]
#[test]
fn packed_fmac_matches_integer_model() {
    if MathBackend::host() == MathBackend::Scalar { return; }
    let mut vu = Vu::new(0);
    let mut seed = 49u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        if seed & 15 == 0 { seed & SIGN }
        else { (seed & 0x807fffff) | (80 + (seed >> 23) % 96) << 23 }
    };
    for _ in 0..2000 {
        vu.vf[1] = std::array::from_fn(|_| random());
        vu.vf[2] = std::array::from_fn(|_| random());
        vu.acc = std::array::from_fn(|_| random());
        for op in [Fmac::Add,Fmac::Sub,Fmac::Mul,Fmac::Madd,Fmac::Msub] {
            for dest in 1..=15 {
                let up = Upper::Arith {op,src:Src::Ft,acc:false,dest,fd:3,fs:1,ft:2};
                vu.packed_math=false;
                let scalar=vu.upper_compute(&up);
                // Inactive lanes can contain values outside the SIMD range.
                let mut a = vu.vf[1];
                for k in 0..4 {
                    if dest & fbit(k) == 0 { a[k as usize] = 0xff800000; }
                }
                let (v,flags) = packed_result(op,a,vu.vf[2],vu.acc,dest).unwrap();
                assert_eq!(scalar.mac,Some(flags));
                for k in 0..4 {
                    if dest & fbit(k) != 0 { assert_eq!(v[k as usize],scalar.vals[k as usize]); }
                }
            }
        }
    }
}

/// Every operand class goes through the packed path now (the exact
/// double-precision form takes what the single-precision one refuses):
/// zeros, denormals, tiny and huge exponents, exponent 255, overflow and
/// underflow. Same values and MAC flags as the integer model.
#[cfg(target_arch="x86_64")]
#[test]
fn packed_math_matches_integer_model_for_every_operand_class() {
    if MathBackend::host() == MathBackend::Scalar { return; }
    let mut vu = Vu::new(1);
    let mut seed = 0x2545_F491u32;
    let mut random = || {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        let exp = match seed % 7 { 0 => 0, 1 => 255, 2 => seed >> 25, 3 => 128 + (seed >> 25), _ => (seed >> 24) & 255 };
        (seed & 0x807f_ffff) | exp << 23
    };
    for _ in 0..5000 {
        vu.vf[1] = std::array::from_fn(|_| random());
        vu.vf[2] = std::array::from_fn(|_| random());
        vu.acc = std::array::from_fn(|_| random());
        for op in [Fmac::Add,Fmac::Sub,Fmac::Mul,Fmac::Madd,Fmac::Msub] {
            for (src, dest) in [(Src::Ft, 15), (Src::Ft, 9), (Src::Bc(2), 14), (Src::Ft, 1)] {
                let up = Upper::Arith {op,src,acc:false,dest,fd:3,fs:1,ft:2};
                let packed = vu.upper_compute(&up);
                vu.packed_math = false;
                let scalar = vu.upper_compute(&up);
                vu.packed_math = true;
                assert_eq!(packed.mac, scalar.mac, "{op:?} {:08X?} {:08X?} acc {:08X?}", vu.vf[1], vu.vf[2], vu.acc);
                for k in 0..4 {
                    if dest & fbit(k) != 0 { assert_eq!(packed.vals[k as usize], scalar.vals[k as usize], "{op:?} lane {k}"); }
                }
            }
        }
    }
}

#[cfg(target_arch="x86_64")]
#[test]
fn cross_products_preserve_flags_and_masked_lanes() {
    let mut vu=Vu::new(1);
    let mut seed=19273u32;
    let mut lane=|| {
        seed=seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed&0x807fffff)|((90+(seed>>24)%72)<<23)
    };
    for _ in 0..2048 {
        vu.vf[1]=std::array::from_fn(|_|lane());
        vu.vf[2]=std::array::from_fn(|_|lane());
        vu.acc=std::array::from_fn(|_|lane());
        vu.acc[3]=0xffff_ffff;
        for up in [Upper::Opmula{fs:1,ft:2},Upper::Opmsub{fd:3,fs:1,ft:2}] {
            let actual=vu.upper_compute(&up);
            let packed=vu.packed_math;
            vu.packed_math=false;
            let reference=vu.upper_compute(&up);
            vu.packed_math=packed;
            assert_eq!(actual.mask,14);
            assert_eq!(actual.mac,reference.mac);
            assert_eq!(actual.vals[..3],reference.vals[..3]);
        }
    }
}

#[test]
fn predecoded_macro_stream_matches_vu_pipeline() {
    let mut a = Vu::new(0);
    let mut b = Vu::new(0);
    for reg in 1..32 {
        a.vf[reg] = [reg as u32, 0x3f800000, 0x40000000, 0xbf800000];
    }
    b.vf = a.vf;
    for mask in [15, 7, 8, 1] {
        for code in 0..132u32 {
            let bits = if code < 64 { code } else { 60 + (code & 3) + ((code - 64) / 4 << 6) };
            let raw = 0x4a000000 | (mask << 21) | (3 << 16) | (2 << 11) | bits;
            let Some(op) = decode_macro(raw) else { continue };
            assert_eq!(a.issue_macro(&op), b.macro_op(raw));
            assert_eq!(a.vf, b.vf);
            assert_eq!(a.acc, b.acc);
            assert_eq!(a.vf_ready, b.vf_ready);
            assert_eq!(a.drained_view(), b.drained_view());
        }
    }
}

/// Retiring an issue log in one pass (`land_records`) against landing
/// each record in order: plain sign / zero records, full MAC records and
/// CLIP records mixed, some still in flight, from any MAC / status / CLIP.
#[test]
fn issue_log_retires_like_landing_each_record_in_order() {
    let mut seed = 0x1234_5678_9ABC_DEF1u64;
    let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
    for _ in 0..20_000 {
        let mut v = Vu::new(1);
        v.mac = next() as u16;
        v.status = next() as u16 & 0xFFF;
        v.clip = next() as u32 & 0xFF_FFFF;
        let start = next() % 1000;
        let mut issue = start;
        let records: Vec<[u64; 2]> = (0..next() % 40).map(|_| {
            issue += 1 + next() % 3;
            let r = next();
            let masks = match r % 4 {
                0 => 0x1_0000 | (r >> 8) & 0xFFFF,
                1 => 0x100 | (r >> 8) & 63,
                _ => (r >> 8) & 0xFF,
            };
            [issue, masks]
        }).collect();
        let through = issue.saturating_sub(next() % 6);
        let mut want = v.clone();
        let end = through + 1;
        for &[at, m] in &records {
            let (kind, val) = if m & 0x1_0000 != 0 { (EV_MAC, m as u32 & 0xFFFF) }
                else if m & 256 != 0 { (EV_CLIP, m as u32 & 63) }
                else { (EV_MAC, (m as u8).reverse_bits() as u32) };
            let ev = FlagEv { due: at + FLAG_LATENCY, kind, val };
            if ev.due < end { apply_ev(&mut want.mac, &mut want.status, &mut want.clip, ev); }
            else { want.flag_q.push_back(ev); }
        }
        want.cycle = through;
        let mut packed = v.clone();
        let short:Vec<_> = records.iter().map(|&[at,bits]| [at as u32,bits as u32]).collect();
        packed.retire_packed(&short,through);
        v.retire_arithmetic(&records, through);
        assert_eq!((packed.mac,packed.status,packed.clip),(v.mac,v.status,v.clip));
        assert!(packed.flag_q.iter().map(|e|(e.due,e.kind,e.val))
            .eq(v.flag_q.iter().map(|e|(e.due,e.kind,e.val))));
        assert_eq!((v.mac, v.status, v.clip, v.cycle), (want.mac, want.status, want.clip, want.cycle), "{records:x?} through {through}");
        assert_eq!(v.flag_q.iter().map(|e| (e.due, e.kind, e.val)).collect::<Vec<_>>(),
            want.flag_q.iter().map(|e| (e.due, e.kind, e.val)).collect::<Vec<_>>());
    }
}

/// Compiled VU code issues DIV and SQRT on IEEE normal operands (exponents
/// 1..254) as the host operation rounded toward zero, and takes the exact
/// path for every other operand and for host results that are zero,
/// denormal or the largest magnitude. That shortcut holds only if the VU's
/// truncated quotient and root equal the host result on that domain, flags
/// included (D never; I for SQRT of a negative radicand).
#[cfg(target_arch = "x86_64")]
#[test]
fn division_and_root_of_normals_equal_the_host_rounding_toward_zero() {
    use std::arch::x86_64::*;
    if MathBackend::host() != MathBackend::Avx512 {
        return;
    }
    #[target_feature(enable = "avx512f")]
    fn host(a: u32, b: u32, root: bool) -> u32 {
        if std::arch::is_x86_feature_detected!("avx512f") {
            #[target_feature(enable = "avx512f")]
            fn wide(a: u32, b: u32, root: bool) -> u32 {
                const RZ: i32 = _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC;
                let x = _mm_castsi128_ps(_mm_cvtsi32_si128(a as i32));
                let y = _mm_castsi128_ps(_mm_cvtsi32_si128(b as i32));
                let r = if root { _mm_sqrt_round_ss::<RZ>(x, y) } else { _mm_div_round_ss::<RZ>(x, y) };
                _mm_cvtsi128_si32(_mm_castps_si128(r)) as u32
            }
            wide(a, b, root)
        } else {
            unsafe {
                let x = _mm_cvtsi32_si128(a as i32);
                let y = _mm_cvtsi32_si128(b as i32);
                let r: __m128i;
                if root {
                    round_toward_zero!("vsqrtss {r}, {y}, {y}";
                        y = in(xmm_reg) y, r = lateout(xmm_reg) r);
                } else {
                    round_toward_zero!("vdivss {r}, {x}, {y}";
                        x = in(xmm_reg) x, y = in(xmm_reg) y, r = lateout(xmm_reg) r);
                }
                _mm_cvtsi128_si32(r) as u32
            }
        }
    }
    let usable = |v: u32| (1..=254).contains(&((v >> 23) & 255)) && v & 0x7FFF_FFFF != 0x7F7F_FFFF;
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // Exponents over the whole normal range, biased to the ends where the
    // quotient leaves it; mantissas biased to all-zero / all-one patterns.
    let normal = |r: u64| {
        let e = match r % 4 {
            0 => 1 + (r >> 8) as u32 % 254,
            1 => 1 + (r >> 8) as u32 % 24,
            2 => 231 + (r >> 8) as u32 % 24,
            _ => 100 + (r >> 8) as u32 % 56,
        };
        let m = match (r >> 16) % 4 {
            0 => 0,
            1 => 0x7F_FFFF,
            _ => (r >> 24) as u32 & 0x7F_FFFF,
        };
        ((r >> 63) as u32) << 31 | e << 23 | m
    };
    let (mut divs, mut roots) = (0u32, 0u32);
    for _ in 0..1_000_000 {
        let (a, b) = (normal(next()), normal(next()));
        // SAFETY: AVX-512F was detected above.
        let q = unsafe { host(a, b, false) };
        if usable(q) {
            let d = float::div(a, b);
            assert_eq!((d.v, d.invalid, d.div0), (q, false, false), "{a:08x} / {b:08x}");
            divs += 1;
        }
        let r = unsafe { host(0, b & !SIGN, true) };
        if usable(r) {
            let s = float::sqrt(b);
            assert_eq!((s.v, s.invalid, s.div0), (r, b & SIGN != 0, false), "sqrt {b:08x}");
            roots += 1;
        }
    }
    assert!(divs > 500_000 && roots == 1_000_000, "{divs} {roots}");
}
