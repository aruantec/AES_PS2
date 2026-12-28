//! Tests from the EE Core manuals' instruction descriptions and tables.

use crate::mmi::{from_b, from_h, from_w};
use crate::*;
use std::collections::HashMap;

// ---------------------------------------------------------------- harness

type Hook = Box<dyn FnMut(&mut EeRegs) -> bool>;

#[derive(Default)]
struct Bus {
    pages: HashMap<u32, Box<[u8; 4096]>>,
    int0: bool,
    int1: bool,
    cpcond: bool,
    vf: [u128; 32],
    vi: [u32; 32],
    busy: u32,
    ops: Vec<u32>,
    bc2: bool,
    hook: Option<Hook>,
    writes: u32,
}

impl Bus {
    fn rd(&mut self, a: u32, n: u32) -> u128 {
        let mut v = 0u128;
        for k in 0..n {
            let x = a + k;
            let b = self
                .pages
                .get(&(x >> 12))
                .map_or(0, |p| p[(x & 0xFFF) as usize]);
            v |= (b as u128) << (8 * k);
        }
        v
    }
    fn wr(&mut self, a: u32, n: u32, v: u128) {
        self.writes += 1;
        self.poke(a, n, v);
    }
    fn poke(&mut self, a: u32, n: u32, v: u128) {
        for k in 0..n {
            let x = a + k;
            let p = self
                .pages
                .entry(x >> 12)
                .or_insert_with(|| Box::new([0; 4096]));
            p[(x & 0xFFF) as usize] = (v >> (8 * k)) as u8;
        }
    }
}

impl EeBus for Bus {
    fn read8(&mut self, a: u32) -> u8 {
        self.rd(a, 1) as u8
    }
    fn read16(&mut self, a: u32) -> u16 {
        self.rd(a, 2) as u16
    }
    fn read32(&mut self, a: u32) -> u32 {
        self.rd(a, 4) as u32
    }
    fn read64(&mut self, a: u32) -> u64 {
        self.rd(a, 8) as u64
    }
    fn read128(&mut self, a: u32) -> u128 {
        self.rd(a, 16)
    }
    fn write8(&mut self, a: u32, v: u8) {
        self.wr(a, 1, v as u128)
    }
    fn write16(&mut self, a: u32, v: u16) {
        self.wr(a, 2, v as u128)
    }
    fn write32(&mut self, a: u32, v: u32) {
        self.wr(a, 4, v as u128)
    }
    fn write64(&mut self, a: u32, v: u64) {
        self.wr(a, 8, v as u128)
    }
    fn write128(&mut self, a: u32, v: u128) {
        self.wr(a, 16, v)
    }
    fn interrupts(&mut self) -> (bool, bool) {
        (self.int0, self.int1)
    }
    fn cpcond0(&mut self) -> bool {
        self.cpcond
    }
    fn cop2_op(&mut self, op: u32) -> u32 {
        self.ops.push(op);
        3
    }
    fn cop2_busy(&mut self) -> bool {
        if self.busy > 0 {
            self.busy -= 1;
            true
        } else {
            false
        }
    }
    fn qmfc2(&mut self, r: u32) -> u128 {
        self.vf[r as usize]
    }
    fn qmtc2(&mut self, r: u32, v: u128) {
        self.vf[r as usize] = v
    }
    fn cfc2(&mut self, r: u32) -> u32 {
        self.vi[r as usize]
    }
    fn ctc2(&mut self, r: u32, v: u32) {
        self.vi[r as usize] = v
    }
    fn bc2(&mut self) -> bool {
        self.bc2
    }
    fn hle(&mut self, cpu: &mut EeRegs, _scratchpad: &mut [u8]) -> bool {
        match self.hook.as_mut() {
            Some(h) => h(cpu),
            None => false,
        }
    }
}

struct M {
    ee: Ee,
    bus: Bus,
}

const CODE: u32 = 0x8000_1000;
const DATA: u32 = 0x8000_2000;

fn phys(va: u32) -> u32 {
    va & 0x1FFF_FFFF
}

impl M {
    fn new() -> M {
        let mut ee = Ee::new();
        ee.cop0[reg::STATUS] = status::CU0 | status::CU1 | status::CU2;
        ee.refresh();
        ee.jump(CODE);
        M {
            ee,
            bus: Bus::default(),
        }
    }
    /// Places `w` at pc (through the current translation) and steps once.
    fn x(&mut self, w: u32) -> u32 {
        let (a, spr) = self.ee.translate(self.ee.pc).expect("pc maps");
        assert!(!spr);
        self.bus.poke(a, 4, w as u128);
        self.ee.step(&mut self.bus)
    }
    fn g(&self, r: usize) -> u64 {
        self.ee.gpr[r] as u64
    }
    fn set(&mut self, r: usize, v: u64) {
        self.ee.set_gpr64(r, v);
    }
    fn set128(&mut self, r: usize, v: u128) {
        self.ee.gpr[r] = v;
    }
    fn code(&self) -> u32 {
        (self.ee.cop0[reg::CAUSE] >> 2) & 31
    }
    fn st(&mut self, v: u32) {
        self.ee.cop0[reg::STATUS] = v;
        self.ee.refresh();
    }
    fn mem32(&mut self, va: u32) -> u32 {
        self.bus.rd(phys(va), 4) as u32
    }
    fn mem64(&mut self, va: u32) -> u64 {
        self.bus.rd(phys(va), 8) as u64
    }
}

// ---------------------------------------------------------------- encoders

fn sp(funct: u32, rs: u32, rt: u32, rd: u32, sa: u32) -> u32 {
    rs << 21 | rt << 16 | rd << 11 | sa << 6 | funct
}
fn im(op: u32, rs: u32, rt: u32, imm: i32) -> u32 {
    op << 26 | rs << 21 | rt << 16 | (imm as u32 & 0xFFFF)
}
fn ri(rt: u32, rs: u32, imm: i32) -> u32 {
    im(1, rs, rt, imm)
}
fn mmi(funct: u32, rs: u32, rt: u32, rd: u32, sa: u32) -> u32 {
    0x1C << 26 | sp(funct, rs, rt, rd, sa)
}
fn cop0(rs: u32, rt: u32, rd: u32, low: u32) -> u32 {
    0x10 << 26 | rs << 21 | rt << 16 | rd << 11 | low
}
fn c0(funct: u32) -> u32 {
    0x10 << 26 | 0x10 << 21 | funct
}
fn fs(funct: u32, ft: u32, fsr: u32, fd: u32) -> u32 {
    0x11 << 26 | 0x10 << 21 | ft << 16 | fsr << 11 | fd << 6 | funct
}
fn cop1(rs: u32, rt: u32, fsr: u32) -> u32 {
    0x11 << 26 | rs << 21 | rt << 16 | fsr << 11
}
fn cop2(rs: u32, rt: u32, rd: u32, i: u32) -> u32 {
    0x12 << 26 | rs << 21 | rt << 16 | rd << 11 | i
}

const NOP: u32 = 0;
const T0: u32 = 8;
const T1: u32 = 9;
const T2: u32 = 10;
const T3: u32 = 11;
const V0: u32 = 2;
const RA: u32 = 31;

fn addiu(rt: u32, rs: u32, imm: i32) -> u32 {
    im(0x09, rs, rt, imm)
}
fn lw(rt: u32, base: u32, off: i32) -> u32 {
    im(0x23, base, rt, off)
}
fn sw(rt: u32, base: u32, off: i32) -> u32 {
    im(0x2B, base, rt, off)
}
fn mtc0(rt: u32, rd: u32) -> u32 {
    cop0(4, rt, rd, 0)
}
fn mfc0(rt: u32, rd: u32) -> u32 {
    cop0(0, rt, rd, 0)
}
const SYSCALL: u32 = 0x0C;

fn sx(v: u32) -> u64 {
    v as i32 as i64 as u64
}

// ---------------------------------------------------------------- reset

#[test]
fn reset_state_is_documented() {
    let ee = Ee::new();
    assert_eq!(ee.pc, RESET_VECTOR);
    assert_eq!(ee.next_pc, RESET_VECTOR + 4);
    assert_eq!(ee.cop0[reg::STATUS], status::BEV | status::ERL);
    assert_eq!(ee.cop0[reg::RANDOM], 47);
    assert_eq!(ee.cop0[reg::PRID], PRID_VALUE);
    assert_eq!(ee.fcr0, FCR0_VALUE);
    assert!(ee.kernel_mode());
    // With ERL, kuseg is unmapped (physical = virtual).
    assert_eq!(ee.translate(0x0000_1234), Some((0x1234, false)));
    assert_eq!(ee.translate(0xBFC0_0000), Some((0x1FC0_0000, false)));
    assert_eq!(ee.translate(0x8000_0010), Some((0x10, false)));
}

#[test]
fn reset_fetches_from_the_boot_rom() {
    let mut ee = Ee::new();
    let mut bus = Bus::default();
    bus.poke(0x1FC0_0000, 4, addiu(T0, 0, 0x55) as u128);
    ee.step(&mut bus);
    assert_eq!(ee.gpr[8], 0x55);
    assert_eq!(ee.pc, 0xBFC0_0004);
}

// ---------------------------------------------------------------- integer

#[test]
fn alu_32bit_results_sign_extend() {
    let mut m = M::new();
    m.set(9, 0x7FFF_FFFF);
    m.set(10, 1);
    m.x(sp(0x21, T1, T2, T0, 0)); // addu
    assert_eq!(m.g(8), 0xFFFF_FFFF_8000_0000);
    m.x(sp(0x23, 0, T2, T0, 0)); // subu 0 - 1
    assert_eq!(m.g(8), u64::MAX);
    m.x(addiu(T0, 0, -2));
    assert_eq!(m.g(8), sx(0xFFFF_FFFE));
    m.x(im(0x0F, 0, T0, 0x8001)); // lui
    assert_eq!(m.g(8), 0xFFFF_FFFF_8001_0000);
    m.x(im(0x0C, T0, T1, 0xFFFF)); // andi zero-extends
    assert_eq!(m.g(9), 0);
    m.set(10, 0xFFFF_FFFF_FFFF_0F0F);
    m.x(im(0x0D, T2, T1, 0xF0F0)); // ori
    assert_eq!(m.g(9), 0xFFFF_FFFF_FFFF_FFFF);
    m.x(im(0x0E, T2, T1, 0xFFFF)); // xori
    assert_eq!(m.g(9), 0xFFFF_FFFF_FFFF_F0F0);
    m.set(9, 0xF0F0);
    m.set(10, 0x0FF0);
    m.x(sp(0x24, T1, T2, T0, 0));
    assert_eq!(m.g(8), 0x00F0);
    m.x(sp(0x25, T1, T2, T0, 0));
    assert_eq!(m.g(8), 0xFFF0);
    m.x(sp(0x26, T1, T2, T0, 0));
    assert_eq!(m.g(8), 0xFF00);
    m.x(sp(0x27, T1, T2, T0, 0));
    assert_eq!(m.g(8), !0xFFF0u64);
}

#[test]
fn alu_64bit_ops() {
    let mut m = M::new();
    m.set(9, 0x0000_0001_FFFF_FFFF);
    m.set(10, 1);
    m.x(sp(0x2D, T1, T2, T0, 0)); // daddu
    assert_eq!(m.g(8), 0x0000_0002_0000_0000);
    m.x(sp(0x2F, T2, T1, T0, 0)); // dsubu
    assert_eq!(m.g(8), (1u64).wrapping_sub(0x0000_0001_FFFF_FFFF));
    m.x(sp(0x2C, T1, T2, T0, 0)); // dadd
    assert_eq!(m.g(8), 0x0000_0002_0000_0000);
    m.x(im(0x19, T1, T0, -1)); // daddiu
    assert_eq!(m.g(8), 0x0000_0001_FFFF_FFFE);
    m.x(im(0x18, T1, T0, 2)); // daddi
    assert_eq!(m.g(8), 0x0000_0002_0000_0001);
    m.x(sp(0x2E, T1, T2, T0, 0)); // dsub
    assert_eq!(m.g(8), 0x0000_0001_FFFF_FFFE);
}

#[test]
fn shifts_32_and_64() {
    let mut m = M::new();
    m.set(9, 0x0000_0000_4000_0001);
    m.x(sp(0x00, 0, T1, T0, 1)); // sll
    assert_eq!(m.g(8), 0xFFFF_FFFF_8000_0002);
    m.set(9, 0xFFFF_FFFF_8000_0000);
    m.x(sp(0x02, 0, T1, T0, 4)); // srl
    assert_eq!(m.g(8), 0x0800_0000);
    m.x(sp(0x03, 0, T1, T0, 4)); // sra
    assert_eq!(m.g(8), 0xFFFF_FFFF_F800_0000);
    m.set(10, 33); // variable 32-bit shifts use 5 bits
    m.x(sp(0x06, T2, T1, T0, 0)); // srlv by 1
    assert_eq!(m.g(8), 0x4000_0000);
    m.x(sp(0x07, T2, T1, T0, 0)); // srav by 1
    assert_eq!(m.g(8), 0xFFFF_FFFF_C000_0000);
    m.set(9, 1);
    m.x(sp(0x04, T2, T1, T0, 0)); // sllv by 1
    assert_eq!(m.g(8), 2);
    m.set(9, 0x8000_0000_0000_0001);
    m.x(sp(0x38, 0, T1, T0, 4)); // dsll
    assert_eq!(m.g(8), 0x10);
    m.x(sp(0x3A, 0, T1, T0, 4)); // dsrl
    assert_eq!(m.g(8), 0x0800_0000_0000_0000);
    m.x(sp(0x3B, 0, T1, T0, 4)); // dsra
    assert_eq!(m.g(8), 0xF800_0000_0000_0000);
    m.x(sp(0x3C, 0, T1, T0, 4)); // dsll32
    assert_eq!(m.g(8), 0x10_0000_0000);
    m.x(sp(0x3E, 0, T1, T0, 4)); // dsrl32
    assert_eq!(m.g(8), 0x0800_0000);
    m.x(sp(0x3F, 0, T1, T0, 4)); // dsra32
    assert_eq!(m.g(8), 0xFFFF_FFFF_F800_0000);
    m.set(10, 64 + 63); // 6 bits
    m.x(sp(0x14, T2, T1, T0, 0)); // dsllv by 63
    assert_eq!(m.g(8), 0x8000_0000_0000_0000);
    m.x(sp(0x16, T2, T1, T0, 0)); // dsrlv
    assert_eq!(m.g(8), 1);
    m.x(sp(0x17, T2, T1, T0, 0)); // dsrav
    assert_eq!(m.g(8), u64::MAX);
}

#[test]
fn set_on_less_than_is_64bit() {
    let mut m = M::new();
    m.set(9, 0xFFFF_FFFF_0000_0000); // negative
    m.set(10, 1);
    m.x(sp(0x2A, T1, T2, T0, 0));
    assert_eq!(m.g(8), 1);
    m.x(sp(0x2B, T1, T2, T0, 0));
    assert_eq!(m.g(8), 0);
    m.x(im(0x0A, T1, T0, 0)); // slti
    assert_eq!(m.g(8), 1);
    m.set(9, 5);
    m.x(im(0x0B, T1, T0, -1)); // sltiu compares with 0xFFFF..FFFF
    assert_eq!(m.g(8), 1);
}

#[test]
fn non_128bit_ops_keep_the_upper_half() {
    let mut m = M::new();
    m.set128(8, 0xAAAA_0000_0000_0000_0000_0000_0000_0000);
    m.x(addiu(T0, 0, 5));
    assert_eq!(m.ee.gpr[8], 0xAAAA_0000_0000_0000_0000_0000_0000_0005);
    // r0 is never written.
    m.x(addiu(0, 0, 5));
    assert_eq!(m.ee.gpr[0], 0);
}

#[test]
fn movz_movn() {
    let mut m = M::new();
    m.set(9, 0x1234_5678_9ABC_DEF0);
    m.set(10, 0);
    m.x(sp(0x0A, T1, T2, T0, 0));
    assert_eq!(m.g(8), 0x1234_5678_9ABC_DEF0);
    m.set(8, 7);
    m.x(sp(0x0B, T1, T2, T0, 0));
    assert_eq!(m.g(8), 7);
    m.set(10, 1);
    m.x(sp(0x0B, T1, T2, T0, 0));
    assert_eq!(m.g(8), 0x1234_5678_9ABC_DEF0);
}

#[test]
fn overflow_exceptions_leave_rd_and_set_epc() {
    for (w, a, b) in [
        (sp(0x20, T1, T2, T0, 0), 0x7FFF_FFFFu64, 1u64), // add
        (sp(0x22, T1, T2, T0, 0), sx(0x8000_0000), 1),   // sub
        (im(0x08, T1, T0, 1), 0x7FFF_FFFF, 0),           // addi
        (sp(0x2C, T1, T2, T0, 0), 0x7FFF_FFFF_FFFF_FFFF, 1), // dadd
        (sp(0x2E, T1, T2, T0, 0), 0x8000_0000_0000_0000, 1), // dsub
        (im(0x18, T1, T0, 1), 0x7FFF_FFFF_FFFF_FFFF, 0), // daddi
    ] {
        let mut m = M::new();
        m.set(8, 0xDEAD);
        m.set(9, a);
        m.set(10, b);
        m.x(w);
        assert_eq!(m.code(), cause::OV, "{}", disasm(w, CODE));
        assert_eq!(m.g(8), 0xDEAD);
        assert_eq!(m.ee.cop0[reg::EPC], CODE);
        assert_eq!(m.ee.pc, VEC_BASE + VEC_COMMON);
        assert!(m.ee.cop0[reg::STATUS] & status::EXL != 0);
    }
}

#[test]
fn traps() {
    // (word, rs, rt, traps?)
    let cases = [
        (sp(0x30, T1, T2, 0, 0), -1i64, -2i64, true), // tge
        (sp(0x30, T1, T2, 0, 0), -2, -1, false),
        (sp(0x31, T1, T2, 0, 0), -1, 1, true), // tgeu: 0xFFFF.. >= 1
        (sp(0x32, T1, T2, 0, 0), -2, -1, true), // tlt
        (sp(0x33, T1, T2, 0, 0), 1, -1, true), // tltu
        (sp(0x34, T1, T2, 0, 0), 5, 5, true),  // teq
        (sp(0x36, T1, T2, 0, 0), 5, 5, false), // tne
        (ri(0x08, T1, -1), 0, 0, true),        // tgei 0 >= -1
        (ri(0x09, T1, -1), 0, 0, false),       // tgeiu 0 >= 0xFFFF..
        (ri(0x0A, T1, 1), 0, 0, true),         // tlti
        (ri(0x0B, T1, -1), 0, 0, true),        // tltiu
        (ri(0x0C, T1, 0), 0, 0, true),         // teqi
        (ri(0x0E, T1, 0), 0, 0, false),        // tnei
    ];
    for (w, a, b, trap) in cases {
        let mut m = M::new();
        m.set(9, a as u64);
        m.set(10, b as u64);
        m.x(w);
        if trap {
            assert_eq!(m.code(), cause::TR, "{}", disasm(w, CODE));
            assert_eq!(m.ee.cop0[reg::EPC], CODE);
        } else {
            assert_eq!(m.ee.pc, CODE + 4, "{}", disasm(w, CODE));
        }
    }
}

#[test]
fn syscall_break_reserved() {
    let mut m = M::new();
    m.x(SYSCALL);
    assert_eq!(m.code(), cause::SYS);
    assert_eq!(m.ee.pc, 0x8000_0180);
    assert_eq!(m.ee.cop0[reg::EPC], CODE);
    let mut m = M::new();
    m.x(0x0D);
    assert_eq!(m.code(), cause::BP);
    // LL (opcode 0x30) is not part of the EE: reserved instruction.
    let mut m = M::new();
    m.x(0x30 << 26);
    assert_eq!(m.code(), cause::RI);
    assert!(!HAS_LL_SC);
    // BEV moves the common vector.
    let mut m = M::new();
    m.st(status::BEV);
    m.x(SYSCALL);
    assert_eq!(m.ee.pc, 0xBFC0_0380);
}

#[test]
fn exception_with_exl_set_keeps_epc() {
    let mut m = M::new();
    m.st(status::EXL);
    m.ee.cop0[reg::EPC] = 0x1234;
    m.x(SYSCALL);
    assert_eq!(m.ee.cop0[reg::EPC], 0x1234);
    assert_eq!(m.code(), cause::SYS);
}

// ---------------------------------------------------------------- multiply / divide

#[test]
fn mult_three_operand_and_sign_extension() {
    let mut m = M::new();
    m.set(9, 0x7FFF_FFFF);
    m.set(10, 2);
    m.x(sp(0x18, T1, T2, T0, 0)); // mult t0, t1, t2
    assert_eq!(m.ee.lo as u64, 0xFFFF_FFFF_FFFF_FFFE);
    assert_eq!(m.ee.hi as u64, 0);
    assert_eq!(m.g(8), 0xFFFF_FFFF_FFFF_FFFE);
    m.set(9, 0xFFFF_FFFF);
    m.set(10, 0xFFFF_FFFF);
    m.x(sp(0x19, T1, T2, T0, 0)); // multu
    assert_eq!(m.ee.lo as u64, 1);
    assert_eq!(m.ee.hi as u64, 0xFFFF_FFFF_FFFF_FFFE);
    assert_eq!(m.g(8), 1);
    m.x(sp(0x18, T1, T2, 0, 0)); // mult with rd = 0: r0 stays 0
    assert_eq!(m.ee.gpr[0], 0);
}

#[test]
fn div_results_including_undefined_cases() {
    let mut m = M::new();
    let mut div = |op: u32, a: i64, b: i64| {
        m.set(9, a as u64);
        m.set(10, b as u64);
        m.x(sp(op, T1, T2, 0, 0));
        (m.ee.lo as u64, m.ee.hi as u64)
    };
    assert_eq!(div(0x1A, -7, 2), (sx(-3i32 as u32), sx(-1i32 as u32)));
    assert_eq!(div(0x1A, 7, -2), (sx(-3i32 as u32), 1));
    assert_eq!(div(0x1A, 5, 0), (u64::MAX, 5));
    assert_eq!(div(0x1A, -5, 0), (1, sx(-5i32 as u32)));
    assert_eq!(div(0x1A, i32::MIN as i64, -1), (sx(0x8000_0000), 0));
    assert_eq!(div(0x1B, 0xFFFF_FFFF, 16), (0x0FFF_FFFF, 15));
    assert_eq!(div(0x1B, 7, 0), (u64::MAX, 7));
}

#[test]
fn madd_maddu() {
    let mut m = M::new();
    m.ee.lo = 0xFFFF_FFFF;
    m.ee.hi = 0;
    m.set(9, 1);
    m.set(10, 1);
    m.x(mmi(0x00, T1, T2, T0, 0)); // madd
    assert_eq!(m.ee.lo as u64, 0);
    assert_eq!(m.ee.hi as u64, 1);
    assert_eq!(m.g(8), 0);
    m.ee.lo = 0;
    m.ee.hi = 0;
    m.set(9, sx(-3i32 as u32));
    m.set(10, 4);
    m.x(mmi(0x00, T1, T2, T0, 0)); // madd -12
    assert_eq!(m.ee.lo as u64, sx(-12i32 as u32));
    assert_eq!(m.ee.hi as u64, u64::MAX);
    m.ee.lo = 0xFFFF_FFFF;
    m.ee.hi = 0xFFFF_FFFF;
    m.set(9, 1);
    m.set(10, 1);
    m.x(mmi(0x01, T1, T2, T0, 0)); // maddu: wraps to 0
    assert_eq!(m.ee.lo as u64, 0);
    assert_eq!(m.ee.hi as u64, 0);
}

#[test]
fn pipeline_one_ops_use_the_upper_halves() {
    let mut m = M::new();
    m.ee.lo = 0x1111;
    m.ee.hi = 0x2222;
    m.set(9, 3);
    m.set(10, sx(-2i32 as u32));
    m.x(mmi(0x18, T1, T2, T0, 0)); // mult1
    assert_eq!(m.ee.lo as u64, 0x1111);
    assert_eq!(m.ee.hi as u64, 0x2222);
    assert_eq!((m.ee.lo >> 64) as u64, sx(-6i32 as u32));
    assert_eq!((m.ee.hi >> 64) as u64, u64::MAX);
    assert_eq!(m.g(8), sx(-6i32 as u32));
    m.x(mmi(0x12, 0, 0, T1, 0)); // mflo1
    assert_eq!(m.g(9), sx(-6i32 as u32));
    m.x(mmi(0x10, 0, 0, T1, 0)); // mfhi1
    assert_eq!(m.g(9), u64::MAX);
    m.set(9, 0x77);
    m.x(mmi(0x11, T1, 0, 0, 0)); // mthi1
    m.x(mmi(0x13, T1, 0, 0, 0)); // mtlo1
    assert_eq!(m.ee.hi >> 64, 0x77);
    assert_eq!(m.ee.lo >> 64, 0x77);
    m.set(9, 0xFFFF_FFFF);
    m.set(10, 0x10);
    m.x(mmi(0x1B, T1, T2, 0, 0)); // divu1
    assert_eq!((m.ee.lo >> 64) as u64, 0x0FFF_FFFF);
    assert_eq!((m.ee.hi >> 64) as u64, 15);
    m.set(9, sx(-7i32 as u32));
    m.set(10, 2);
    m.x(mmi(0x1A, T1, T2, 0, 0)); // div1
    assert_eq!((m.ee.lo >> 64) as u64, sx(-3i32 as u32));
    m.ee.lo = 0xFFFF_FFFFu128 << 64;
    m.ee.hi = 0;
    m.set(9, 1);
    m.set(10, 1);
    m.x(mmi(0x20, T1, T2, T0, 0)); // madd1
    assert_eq!((m.ee.lo >> 64) as u64, 0);
    assert_eq!((m.ee.hi >> 64) as u64, 1);
    m.ee.lo = 0xFFFF_FFFFu128 << 64;
    m.ee.hi = 0xFFFF_FFFFu128 << 64;
    m.x(mmi(0x21, T1, T2, T0, 0)); // maddu1
    assert_eq!(m.ee.lo >> 64, 0);
    // Lower halves untouched by the pipeline-1 group; mfhi / mflo read
    // the lower ones.
    m.ee.lo |= 0x55;
    m.x(sp(0x12, 0, 0, T0, 0));
    assert_eq!(m.g(8), 0x55);
    m.set(9, 0x66);
    m.x(sp(0x11, T1, 0, 0, 0)); // mthi
    m.x(sp(0x10, 0, 0, T0, 0)); // mfhi
    assert_eq!(m.g(8), 0x66);
}

#[test]
fn hi_lo_reads_stall_for_multiply_and_divide() {
    let mut m = M::new();
    m.set(9, 3);
    m.set(10, 4);
    assert_eq!(m.x(sp(0x18, T1, T2, 0, 0)), 1);
    // The result is readable MULT_LATENCY cycles after the issue.
    assert_eq!(m.x(sp(0x12, 0, 0, T0, 0)) as u64, MULT_LATENCY);
    assert_eq!(m.g(8), 12);
    assert_eq!(m.x(sp(0x1A, T1, T2, 0, 0)), 1);
    assert_eq!(m.x(NOP), 1);
    assert_eq!(m.x(sp(0x10, 0, 0, T0, 0)) as u64, DIV_LATENCY - 1);
    // Pipeline 1 is independent of pipeline 0.
    assert_eq!(m.x(mmi(0x18, T1, T2, 0, 0)), 1);
    assert_eq!(m.x(sp(0x12, 0, 0, T0, 0)), 1);
    assert_eq!(m.x(mmi(0x12, 0, 0, T0, 0)) as u64, MULT_LATENCY - 1);
    // A second multiply waits for the first.
    m.x(sp(0x18, T1, T2, 0, 0));
    assert_eq!(m.x(sp(0x18, T1, T2, 0, 0)) as u64, MULT_LATENCY);
}

// ---------------------------------------------------------------- branches

#[test]
fn branch_delay_slots() {
    let mut m = M::new();
    m.x(im(0x04, 0, 0, 4)); // beq zero, zero, +4
    assert!(m.ee.in_delay);
    m.x(addiu(T0, 0, 1)); // delay slot runs
    assert_eq!(m.g(8), 1);
    assert_eq!(m.ee.pc, CODE + 4 + 16);
    assert!(!m.ee.in_delay);

    let mut m = M::new();
    m.set(8, 1);
    m.x(im(0x04, T0, 0, 4)); // not taken
    m.x(addiu(T1, 0, 2));
    assert_eq!(m.g(9), 2);
    assert_eq!(m.ee.pc, CODE + 8);

    for (w, v, taken) in [
        (im(0x05, T0, 0, 4), 1i64, true),    // bne
        (im(0x06, T0, 0, 4), 0, true),       // blez
        (im(0x07, T0, 0, 4), 0, false),      // bgtz
        (ri(0, T0, 4), -1, true),            // bltz
        (ri(1, T0, 4), -1, false),           // bgez
        (im(0x07, T0, 0, 4), 1 << 40, true), // bgtz uses 64 bits
    ] {
        let mut m = M::new();
        m.set(8, v as u64);
        m.x(w);
        m.x(NOP);
        let want = if taken { CODE + 20 } else { CODE + 8 };
        assert_eq!(m.ee.pc, want, "{}", disasm(w, CODE));
    }
}

#[test]
fn branch_likely_nullifies_the_slot_when_not_taken() {
    for (w, v) in [
        (im(0x14, T0, 0, 4), 1i64), // beql
        (im(0x15, T0, 0, 4), 0),    // bnel
        (im(0x16, T0, 0, 4), 1),    // blezl
        (im(0x17, T0, 0, 4), 0),    // bgtzl
        (ri(2, T0, 4), 0),          // bltzl
        (ri(3, T0, 4), -1),         // bgezl
    ] {
        let mut m = M::new();
        m.set(8, v as u64);
        m.x(w);
        assert_eq!(m.ee.pc, CODE + 8, "{}", disasm(w, CODE));
        assert!(!m.ee.in_delay);
    }
    // Taken: the slot runs.
    let mut m = M::new();
    m.x(im(0x14, 0, 0, 4));
    m.x(addiu(T1, 0, 9));
    assert_eq!(m.g(9), 9);
    assert_eq!(m.ee.pc, CODE + 20);
}

#[test]
fn links_and_jumps() {
    let mut m = M::new();
    m.set(8, sx(-1i32 as u32));
    m.x(ri(0x10, T0, 4)); // bltzal taken
    assert_eq!(m.g(31), sx(CODE + 8));
    m.x(NOP);
    assert_eq!(m.ee.pc, CODE + 20);

    let mut m = M::new();
    m.x(ri(0x11, T0, 4)); // bgezal (t0 = 0): taken
    m.x(NOP);
    assert_eq!(m.ee.pc, CODE + 20);
    let mut m = M::new();
    m.set(8, 1);
    m.x(ri(0x12, T0, 4)); // bltzall not taken: link anyway, slot nullified
    assert_eq!(m.g(31), sx(CODE + 8));
    assert_eq!(m.ee.pc, CODE + 8);

    let mut m = M::new();
    m.x(3 << 26 | (0x0000_3000 >> 2)); // jal 0x80003000
    assert_eq!(m.g(31), sx(CODE + 8));
    m.x(NOP);
    assert_eq!(m.ee.pc, 0x8000_3000);
    m.x(2 << 26 | (0x0000_1000 >> 2)); // j 0x80001000
    m.x(NOP);
    assert_eq!(m.ee.pc, CODE);
    m.set(9, sx(0x8000_4000));
    m.x(sp(0x09, T1, 0, T2, 0)); // jalr t2, t1
    assert_eq!(m.g(10), sx(CODE + 8));
    m.x(NOP);
    assert_eq!(m.ee.pc, 0x8000_4000);
    m.set(9, sx(0x8000_5000));
    m.x(sp(0x08, T1, 0, 0, 0)); // jr
    m.x(NOP);
    assert_eq!(m.ee.pc, 0x8000_5000);
}

#[test]
fn exception_in_delay_slot_sets_bd_and_epc_at_the_branch() {
    let mut m = M::new();
    m.x(im(0x04, 0, 0, 4));
    m.x(SYSCALL);
    assert_eq!(m.code(), cause::SYS);
    assert_eq!(m.ee.cop0[reg::EPC], CODE);
    assert!(m.ee.cop0[reg::CAUSE] & cause::BD != 0);
    // BD is cleared by the next exception outside a slot.
    m.st(status::CU0);
    m.ee.jump(CODE);
    m.x(SYSCALL);
    assert!(m.ee.cop0[reg::CAUSE] & cause::BD == 0);
}

#[test]
fn misaligned_jump_target_faults_on_fetch() {
    let mut m = M::new();
    m.set(9, sx(0x8000_4002));
    m.x(sp(0x08, T1, 0, 0, 0));
    m.x(NOP);
    m.ee.step(&mut m.bus);
    assert_eq!(m.code(), cause::ADEL);
    assert_eq!(m.ee.cop0[reg::BADVADDR], 0x8000_4002);
    assert_eq!(m.ee.cop0[reg::EPC], 0x8000_4002);
}

// ---------------------------------------------------------------- loads / stores

fn mem_init(m: &mut M) {
    m.bus
        .poke(phys(DATA), 16, 0x00FF_EEDD_CCBB_AA99_8877_6655_4433_2211);
    m.set(16, sx(DATA)); // s0 = data base
}

#[test]
fn loads_sign_and_zero_extend() {
    let mut m = M::new();
    mem_init(&mut m);
    m.bus.poke(phys(DATA) + 0x20, 8, 0x8090_A0B0_C0D0_E0F0);
    let s0 = 16;
    m.x(im(0x20, s0, T0, 0x27)); // lb 0x80
    assert_eq!(m.g(8), sx(0xFFFF_FF80));
    m.x(im(0x24, s0, T0, 0x27)); // lbu
    assert_eq!(m.g(8), 0x80);
    m.x(im(0x21, s0, T0, 0x26)); // lh
    assert_eq!(m.g(8), sx(0xFFFF_8090));
    m.x(im(0x25, s0, T0, 0x26)); // lhu
    assert_eq!(m.g(8), 0x8090);
    m.x(lw(T0, s0, 0x24));
    assert_eq!(m.g(8), sx(0x8090_A0B0));
    m.x(im(0x27, s0, T0, 0x24)); // lwu
    assert_eq!(m.g(8), 0x8090_A0B0);
    m.x(im(0x37, s0, T0, 0x20)); // ld
    assert_eq!(m.g(8), 0x8090_A0B0_C0D0_E0F0);
}

#[test]
fn stores_by_size() {
    let mut m = M::new();
    mem_init(&mut m);
    m.set(8, 0x1122_3344_5566_7788);
    m.x(im(0x28, 16, T0, 0x30)); // sb
    m.x(im(0x29, 16, T0, 0x32)); // sh
    m.x(sw(T0, 16, 0x34));
    m.x(im(0x3F, 16, T0, 0x38)); // sd
    assert_eq!(m.mem32(DATA + 0x30), 0x7788_0088);
    assert_eq!(m.mem32(DATA + 0x34), 0x5566_7788);
    assert_eq!(m.mem64(DATA + 0x38), 0x1122_3344_5566_7788);
}

#[test]
fn address_errors() {
    for (w, code) in [
        (lw(T0, 16, 1), cause::ADEL),
        (im(0x21, 16, T0, 1), cause::ADEL),
        (im(0x37, 16, T0, 4), cause::ADEL),
        (sw(T0, 16, 2), cause::ADES),
        (im(0x29, 16, T0, 3), cause::ADES),
        (im(0x3F, 16, T0, 4), cause::ADES),
    ] {
        let mut m = M::new();
        mem_init(&mut m);
        m.set(8, 0xAB);
        m.x(w);
        assert_eq!(m.code(), code, "{}", disasm(w, CODE));
        let off = w & 0xFFFF;
        assert_eq!(m.ee.cop0[reg::BADVADDR], DATA + off);
        assert_eq!(m.ee.cop0[reg::EPC], CODE);
    }
}

#[test]
fn lq_sq_ignore_the_low_four_bits() {
    let mut m = M::new();
    mem_init(&mut m);
    m.x(im(0x1E, 16, T0, 0x0B)); // lq from DATA+0xB -> DATA
    assert_eq!(m.ee.gpr[8], 0x00FF_EEDD_CCBB_AA99_8877_6655_4433_2211);
    m.set128(9, 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10);
    m.x(im(0x1F, 16, T1, 0x1F)); // sq to DATA+0x10
    assert_eq!(
        m.bus.rd(phys(DATA) + 0x10, 16),
        0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10
    );
}

#[test]
fn lwl_lwr_every_offset() {
    let rt = 0xFFFF_FFFF_A0B0_C0D0u64;
    let lwl = [0x11B0_C0D0u32, 0x2211_C0D0, 0x3322_11D0, 0x4433_2211];
    let lwr = [
        0x0000_0000_4433_2211u64,
        0xFFFF_FFFF_A044_3322,
        0xFFFF_FFFF_A0B0_4433,
        0xFFFF_FFFF_A0B0_C044,
    ];
    for b in 0..4 {
        let mut m = M::new();
        mem_init(&mut m);
        m.set(8, rt);
        m.x(im(0x22, 16, T0, b));
        assert_eq!(m.g(8), sx(lwl[b as usize]), "lwl {b}");
        m.set(8, rt);
        m.x(im(0x26, 16, T0, b));
        assert_eq!(m.g(8), lwr[b as usize], "lwr {b}");
    }
    // The usual unaligned-word idiom: lwr at a, lwl at a + 3.
    let mut m = M::new();
    mem_init(&mut m);
    m.x(im(0x26, 16, T0, 1));
    m.x(im(0x22, 16, T0, 4));
    assert_eq!(m.g(8), 0x5544_3322);
}

#[test]
fn ldl_ldr_every_offset() {
    let rt = 0x0102_0304_0506_0708u64;
    let d = 0x8877_6655_4433_2211u64;
    for b in 0..8u32 {
        let mut m = M::new();
        mem_init(&mut m);
        m.set(8, rt);
        m.x(im(0x1A, 16, T0, b as i32));
        let sh = (7 - b) * 8;
        let want = if sh == 0 {
            d
        } else {
            (rt & ((1u64 << sh) - 1)) | (d << sh)
        };
        assert_eq!(m.g(8), want, "ldl {b}");
        m.set(8, rt);
        m.x(im(0x1B, 16, T0, b as i32));
        let want = if b == 0 {
            d
        } else {
            (rt & !(u64::MAX >> (b * 8))) | (d >> (b * 8))
        };
        assert_eq!(m.g(8), want, "ldr {b}");
    }
    // Spot values from the byte pictures.
    let mut m = M::new();
    mem_init(&mut m);
    m.set(8, rt);
    m.x(im(0x1A, 16, T0, 0));
    assert_eq!(m.g(8), 0x1102_0304_0506_0708);
    m.set(8, rt);
    m.x(im(0x1A, 16, T0, 3));
    assert_eq!(m.g(8), 0x4433_2211_0506_0708);
    m.set(8, rt);
    m.x(im(0x1B, 16, T0, 1));
    assert_eq!(m.g(8), 0x0188_7766_5544_3322);
    m.set(8, rt);
    m.x(im(0x1B, 16, T0, 7));
    assert_eq!(m.g(8), 0x0102_0304_0506_0788);
}

#[test]
fn swl_swr_every_offset() {
    let swl = [0xA1A2_A311u32, 0xA1A2_1122, 0xA111_2233, 0x1122_3344];
    let swr = [0x1122_3344u32, 0x2233_44A4, 0x3344_A3A4, 0x44A2_A3A4];
    for b in 0..4 {
        let mut m = M::new();
        mem_init(&mut m);
        m.bus.poke(phys(DATA), 4, 0xA1A2_A3A4);
        m.set(8, 0x1122_3344);
        m.x(im(0x2A, 16, T0, b));
        assert_eq!(m.mem32(DATA), swl[b as usize], "swl {b}");
        m.bus.poke(phys(DATA), 4, 0xA1A2_A3A4);
        m.x(im(0x2E, 16, T0, b));
        assert_eq!(m.mem32(DATA), swr[b as usize], "swr {b}");
    }
}

#[test]
fn sdl_sdr() {
    let mem = 0xA1A2_A3A4_A5A6_A7A8u64;
    let rt = 0x1122_3344_5566_7788u64;
    let mut m = M::new();
    mem_init(&mut m);
    m.set(8, rt);
    let run = |m: &mut M, op: u32, b: i32| {
        m.bus.poke(phys(DATA), 8, mem as u128);
        m.x(im(op, 16, T0, b));
        m.mem64(DATA)
    };
    assert_eq!(run(&mut m, 0x2C, 0), 0xA1A2_A3A4_A5A6_A711);
    assert_eq!(run(&mut m, 0x2C, 3), 0xA1A2_A3A4_1122_3344);
    assert_eq!(run(&mut m, 0x2C, 7), rt);
    assert_eq!(run(&mut m, 0x2D, 0), rt);
    assert_eq!(run(&mut m, 0x2D, 5), 0x6677_88A4_A5A6_A7A8);
    assert_eq!(run(&mut m, 0x2D, 7), 0x88A2_A3A4_A5A6_A7A8);
    // Every offset of the sdl / sdr pair rebuilds an unaligned store.
    for b in 1..8 {
        m.bus.poke(phys(DATA), 16, 0);
        m.x(im(0x2C, 16, T0, b + 7));
        m.x(im(0x2D, 16, T0, b));
        assert_eq!(
            m.bus.rd(phys(DATA) + b as u32, 8) as u64,
            rt,
            "unaligned at {b}"
        );
    }
}

// ---------------------------------------------------------------- MMI

fn p(m: &mut M, w: u32, s: u128, t: u128) -> u128 {
    m.set128(9, s);
    m.set128(10, t);
    m.x(w);
    m.ee.gpr[8]
}
fn mmi0(sub: u32) -> u32 {
    mmi(0x08, T1, T2, T0, sub)
}
fn mmi1(sub: u32) -> u32 {
    mmi(0x28, T1, T2, T0, sub)
}
fn mmi2(sub: u32) -> u32 {
    mmi(0x09, T1, T2, T0, sub)
}
fn mmi3(sub: u32) -> u32 {
    mmi(0x29, T1, T2, T0, sub)
}

#[test]
fn mmi_word_arithmetic() {
    let mut m = M::new();
    let s = from_w([1, 0xFFFF_FFFF, 0x7FFF_FFFF, 5]);
    let t = from_w([2, 1, 1, 0xFFFF_FFFB]);
    assert_eq!(p(&mut m, mmi0(0), s, t), from_w([3, 0, 0x8000_0000, 0])); // paddw
    assert_eq!(
        p(&mut m, mmi0(1), s, t),
        from_w([0xFFFF_FFFF, 0xFFFF_FFFE, 0x7FFF_FFFE, 10])
    ); // psubw
    assert_eq!(p(&mut m, mmi0(16), s, t), from_w([3, 0, 0x7FFF_FFFF, 0])); // paddsw
    let s2 = from_w([0x8000_0000, 0x7FFF_FFFF, 5, 0]);
    let t2 = from_w([1, 0xFFFF_FFFF, 7, 0x8000_0000]);
    assert_eq!(
        p(&mut m, mmi0(17), s2, t2),
        from_w([0x8000_0000, 0x7FFF_FFFF, 0xFFFF_FFFE, 0x7FFF_FFFF])
    ); // psubsw
    assert_eq!(
        p(
            &mut m,
            mmi1(16),
            from_w([0xFFFF_FFFF, 1, 0x8000_0000, 0]),
            from_w([1, 2, 0x8000_0000, 0])
        ),
        from_w([0xFFFF_FFFF, 3, 0xFFFF_FFFF, 0])
    ); // padduw
    assert_eq!(
        p(
            &mut m,
            mmi1(17),
            from_w([1, 5, 0, 0xFFFF_FFFF]),
            from_w([2, 5, 1, 1])
        ),
        from_w([0, 0, 0, 0xFFFF_FFFE])
    ); // psubuw
    let s3 = from_w([1, 0xFFFF_FFFF, 5, 0x8000_0000]);
    let t3 = from_w([0, 0, 5, 0x7FFF_FFFF]);
    assert_eq!(p(&mut m, mmi0(2), s3, t3), from_w([u32::MAX, 0, 0, 0])); // pcgtw
    assert_eq!(p(&mut m, mmi1(2), s3, t3), from_w([0, 0, u32::MAX, 0])); // pceqw
    assert_eq!(p(&mut m, mmi0(3), s3, t3), from_w([1, 0, 5, 0x7FFF_FFFF])); // pmaxw
    assert_eq!(
        p(&mut m, mmi1(3), s3, t3),
        from_w([0, 0xFFFF_FFFF, 5, 0x8000_0000])
    ); // pminw
    assert_eq!(
        p(&mut m, mmi1(1), 0, from_w([0x8000_0000, 0xFFFF_FFFF, 5, 0])),
        from_w([0x7FFF_FFFF, 1, 5, 0])
    ); // pabsw
}

#[test]
fn mmi_halfword_arithmetic() {
    let mut m = M::new();
    let s = from_h([0x7FFF, 0xFFFF, 1, 2, 3, 4, 5, 0x8000]);
    let t = from_h([1, 1, 1, 1, 1, 1, 1, 0x8000]);
    assert_eq!(
        p(&mut m, mmi0(4), s, t),
        from_h([0x8000, 0, 2, 3, 4, 5, 6, 0])
    ); // paddh
    assert_eq!(
        p(&mut m, mmi0(20), s, t),
        from_h([0x7FFF, 0, 2, 3, 4, 5, 6, 0x8000])
    ); // paddsh
    assert_eq!(
        p(&mut m, mmi0(5), s, t),
        from_h([0x7FFE, 0xFFFE, 0, 1, 2, 3, 4, 0])
    ); // psubh
    let s2 = from_h([0x8000, 0x7FFF, 0, 0, 0, 0, 0, 0]);
    let t2 = from_h([1, 0xFFFF, 0, 0, 0, 0, 0, 0]);
    assert_eq!(
        p(&mut m, mmi0(21), s2, t2),
        from_h([0x8000, 0x7FFF, 0, 0, 0, 0, 0, 0])
    ); // psubsh
    assert_eq!(
        p(
            &mut m,
            mmi1(20),
            from_h([0xFFFF, 1, 0, 0, 0, 0, 0, 0]),
            from_h([2, 2, 0, 0, 0, 0, 0, 0])
        ),
        from_h([0xFFFF, 3, 0, 0, 0, 0, 0, 0])
    ); // padduh
    assert_eq!(
        p(
            &mut m,
            mmi1(21),
            from_h([1, 5, 0, 0, 0, 0, 0, 0]),
            from_h([2, 1, 0, 0, 0, 0, 0, 0])
        ),
        from_h([0, 4, 0, 0, 0, 0, 0, 0])
    ); // psubuh
    let s3 = from_h([1, 0xFFFF, 3, 3, 0, 0, 0, 0]);
    let t3 = from_h([0, 0, 3, 4, 0, 0, 0, 0]);
    assert_eq!(
        p(&mut m, mmi0(6), s3, t3),
        from_h([0xFFFF, 0, 0, 0, 0, 0, 0, 0])
    ); // pcgth
    assert_eq!(
        p(&mut m, mmi1(6), s3, t3),
        from_h([0, 0, 0xFFFF, 0, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF])
    ); // pceqh
    assert_eq!(p(&mut m, mmi0(7), s3, t3), from_h([1, 0, 3, 4, 0, 0, 0, 0])); // pmaxh
    assert_eq!(
        p(&mut m, mmi1(7), s3, t3),
        from_h([0, 0xFFFF, 3, 3, 0, 0, 0, 0])
    ); // pminh
    assert_eq!(
        p(
            &mut m,
            mmi1(5),
            0,
            from_h([0x8000, 0xFFFE, 3, 0, 0, 0, 0, 0x7FFF])
        ),
        from_h([0x7FFF, 2, 3, 0, 0, 0, 0, 0x7FFF])
    ); // pabsh
    assert_eq!(
        p(
            &mut m,
            mmi1(4),
            from_h([10; 8]),
            from_h([1, 2, 3, 4, 5, 6, 7, 8])
        ),
        from_h([9, 8, 7, 6, 15, 16, 17, 18])
    ); // padsbh
}

#[test]
fn mmi_byte_arithmetic() {
    let mut m = M::new();
    let r = |v0: u8, v1: u8| {
        let mut a = [0u8; 16];
        a[0] = v0;
        a[1] = v1;
        from_b(a)
    };
    let (s, t) = (r(0xFF, 0x7F), r(1, 1));
    assert_eq!(p(&mut m, mmi0(8), s, t), r(0, 0x80)); // paddb
    assert_eq!(p(&mut m, mmi0(24), s, t), r(0, 0x7F)); // paddsb
    assert_eq!(p(&mut m, mmi1(24), s, t), r(0xFF, 0x80)); // paddub
    assert_eq!(p(&mut m, mmi0(9), s, t), r(0xFE, 0x7E)); // psubb
    assert_eq!(p(&mut m, mmi0(25), r(0x80, 1), r(1, 2)), r(0x80, 0xFF)); // psubsb
    assert_eq!(p(&mut m, mmi1(25), r(1, 5), r(2, 1)), r(0, 4)); // psubub
    let mut ones = [0xFFu8; 16];
    ones[0] = 0;
    ones[1] = 0;
    // Lanes 2.. compare 0 with 0.
    assert_eq!(p(&mut m, mmi1(10), r(1, 0x80), r(0, 0x7F)), from_b(ones)); // pceqb
    assert_eq!(p(&mut m, mmi0(10), r(1, 0x80), r(0, 0x7F)), r(0xFF, 0)); // pcgtb
}

fn lanes_w(base: u32) -> u128 {
    from_w([base, base + 1, base + 2, base + 3])
}
fn lanes_h(base: u16) -> u128 {
    from_h(std::array::from_fn(|k| base + k as u16))
}
fn lanes_b(base: u8) -> u128 {
    from_b(std::array::from_fn(|k| base + k as u8))
}

#[test]
fn mmi_extend_pack_interleave() {
    let mut m = M::new();
    let (sw, tw) = (lanes_w(0xA0), lanes_w(0xB0));
    assert_eq!(
        p(&mut m, mmi0(18), sw, tw),
        from_w([0xB0, 0xA0, 0xB1, 0xA1])
    ); // pextlw
    assert_eq!(
        p(&mut m, mmi1(18), sw, tw),
        from_w([0xB2, 0xA2, 0xB3, 0xA3])
    ); // pextuw
    assert_eq!(
        p(&mut m, mmi0(19), sw, tw),
        from_w([0xB0, 0xB2, 0xA0, 0xA2])
    ); // ppacw
    let (sh, th) = (lanes_h(0xA0), lanes_h(0xB0));
    assert_eq!(
        p(&mut m, mmi0(22), sh, th),
        from_h([0xB0, 0xA0, 0xB1, 0xA1, 0xB2, 0xA2, 0xB3, 0xA3])
    ); // pextlh
    assert_eq!(
        p(&mut m, mmi1(22), sh, th),
        from_h([0xB4, 0xA4, 0xB5, 0xA5, 0xB6, 0xA6, 0xB7, 0xA7])
    ); // pextuh
    assert_eq!(
        p(&mut m, mmi0(23), sh, th),
        from_h([0xB0, 0xB2, 0xB4, 0xB6, 0xA0, 0xA2, 0xA4, 0xA6])
    ); // ppach
    assert_eq!(
        p(&mut m, mmi2(10), sh, th),
        from_h([0xB0, 0xA4, 0xB1, 0xA5, 0xB2, 0xA6, 0xB3, 0xA7])
    ); // pinth
    assert_eq!(
        p(&mut m, mmi3(10), sh, th),
        from_h([0xB0, 0xA0, 0xB2, 0xA2, 0xB4, 0xA4, 0xB6, 0xA6])
    ); // pinteh
    let (sb, tb) = (lanes_b(0xA0), lanes_b(0xB0));
    let inter = |t0: u8, s0: u8| {
        from_b(std::array::from_fn(|k| {
            let i = k as u8 / 2;
            if k % 2 == 0 { t0 + i } else { s0 + i }
        }))
    };
    assert_eq!(p(&mut m, mmi0(26), sb, tb), inter(0xB0, 0xA0)); // pextlb
    assert_eq!(p(&mut m, mmi1(26), sb, tb), inter(0xB8, 0xA8)); // pextub
    assert_eq!(
        p(&mut m, mmi0(27), sb, tb),
        from_b(std::array::from_fn(|k| {
            let k = k as u8;
            if k < 8 {
                0xB0 + 2 * k
            } else {
                0xA0 + 2 * (k - 8)
            }
        }))
    ); // ppacb
    let s = from_w([1, 2, 3, 4]);
    let t = from_w([5, 6, 7, 8]);
    assert_eq!(p(&mut m, mmi2(14), s, t), from_w([5, 6, 1, 2])); // pcpyld
    assert_eq!(p(&mut m, mmi3(14), s, t), from_w([3, 4, 7, 8])); // pcpyud
}

#[test]
fn mmi_rearrange_one_source() {
    let mut m = M::new();
    let th = lanes_h(0xB0);
    let h = |a: [u16; 8]| from_h(a.map(|x| 0xB0 + x));
    assert_eq!(p(&mut m, mmi3(27), 0, th), h([0, 0, 0, 0, 4, 4, 4, 4])); // pcpyh
    assert_eq!(p(&mut m, mmi2(26), 0, th), h([2, 1, 0, 3, 6, 5, 4, 7])); // pexeh
    assert_eq!(p(&mut m, mmi2(27), 0, th), h([3, 2, 1, 0, 7, 6, 5, 4])); // prevh
    assert_eq!(p(&mut m, mmi3(26), 0, th), h([0, 2, 1, 3, 4, 6, 5, 7])); // pexch
    let tw = lanes_w(0xB0);
    let w = |a: [u32; 4]| from_w(a.map(|x| 0xB0 + x));
    assert_eq!(p(&mut m, mmi2(30), 0, tw), w([2, 1, 0, 3])); // pexew
    assert_eq!(p(&mut m, mmi3(30), 0, tw), w([0, 2, 1, 3])); // pexcw
    assert_eq!(p(&mut m, mmi2(31), 0, tw), w([1, 2, 0, 3])); // prot3w
}

#[test]
fn pext5_ppac5() {
    let mut m = M::new();
    let t = from_w([0xFFFF_F815, 0, 0x0000_7FFF, 0x0000_8000]);
    assert_eq!(
        p(&mut m, mmi0(30), 0, t),
        from_w([0x80F0_00A8, 0, 0x00F8_F8F8, 0x8000_0000])
    );
    let t = from_w([0x80F8_00A8, 0x1234_5678, 0xFFFF_FFFF, 0]);
    assert_eq!(
        p(&mut m, mmi0(31), 0, t),
        from_w([0xFC15, 0x194F, 0xFFFF, 0])
    );
}

#[test]
fn mmi_logic() {
    let mut m = M::new();
    let s = 0xF0F0u128 << 100 | 0xFF00;
    let t = 0xFF00u128 << 100 | 0x0FF0;
    assert_eq!(p(&mut m, mmi2(18), s, t), s & t);
    assert_eq!(p(&mut m, mmi3(18), s, t), s | t);
    assert_eq!(p(&mut m, mmi2(19), s, t), s ^ t);
    assert_eq!(p(&mut m, mmi3(19), s, t), !(s | t));
}

#[test]
fn mmi_shifts() {
    let mut m = M::new();
    let t = from_h([0x8001; 8]);
    assert_eq!(
        p(&mut m, mmi(0x34, 0, T2, T0, 1), 0, t),
        from_h([0x0002; 8])
    ); // psllh
    assert_eq!(
        p(&mut m, mmi(0x36, 0, T2, T0, 4), 0, t),
        from_h([0x0800; 8])
    ); // psrlh
    assert_eq!(
        p(&mut m, mmi(0x37, 0, T2, T0, 4), 0, t),
        from_h([0xF800; 8])
    ); // psrah
    let t = from_w([0x8000_0001; 4]);
    assert_eq!(p(&mut m, mmi(0x3C, 0, T2, T0, 4), 0, t), from_w([0x10; 4])); // psllw
    assert_eq!(
        p(&mut m, mmi(0x3E, 0, T2, T0, 4), 0, t),
        from_w([0x0800_0000; 4])
    ); // psrlw
    assert_eq!(
        p(&mut m, mmi(0x3F, 0, T2, T0, 4), 0, t),
        from_w([0xF800_0000; 4])
    ); // psraw
    // Variable forms: words 0 / 2, results sign-extended to doublewords.
    let s = from_w([31, 0, 33, 0]);
    let t = from_w([1, 0, 0x8000_0000, 0]);
    assert_eq!(p(&mut m, mmi2(2), s, t), 0xFFFF_FFFF_8000_0000u128); // psllvw
    let s = from_w([4, 0, 4, 0]);
    let t = from_w([0x8000_0000, 0, 0x8000_0000, 0]);
    assert_eq!(
        p(&mut m, mmi2(3), s, t),
        0x0800_0000u128 | 0x0800_0000u128 << 64
    ); // psrlvw
    assert_eq!(
        p(&mut m, mmi3(3), s, t),
        0xFFFF_FFFF_F800_0000u128 | 0xFFFF_FFFF_F800_0000u128 << 64
    ); // psravw
}

#[test]
fn plzcw_counts_leading_sign_bits() {
    let mut m = M::new();
    for (v, n) in [
        (1u32, 30u32),
        (0xFFFF_FFFF, 31),
        (0x7FFF_FFFF, 0),
        (0x8000_0000, 0),
        (0, 31),
        (0xFFFF_0000, 15),
        (0x0000_FFFF, 15),
    ] {
        m.set128(8, 0xEEEE << 100);
        m.set128(9, from_w([v, v, 0, 0]));
        m.x(mmi(0x04, T1, 0, T0, 0));
        assert_eq!(m.ee.gpr[8], (0xEEEE << 100) | from_w([n, n, 0, 0]), "{v:x}");
    }
}

#[test]
fn qfsrv_and_the_sa_register() {
    let mut m = M::new();
    let s = lanes_b(0x10);
    let t = lanes_b(0x00);
    m.set(12, 3);
    m.x(ri(0x18, 12, 0)); // mtsab t4, 0 -> 3 bytes
    m.x(sp(0x28, 0, 0, T3, 0)); // mfsa
    assert_eq!(m.g(11), 3);
    assert_eq!(p(&mut m, mmi1(27), s, t), lanes_b(3)); // bytes 3..18
    m.set(12, 0x13);
    m.x(ri(0x18, 12, 0x10)); // (0x13 ^ 0x10) & 15 = 3 bytes
    assert_eq!(m.ee.sa, 3);
    m.set(12, 1);
    m.x(ri(0x19, 12, 0)); // mtsah 1 halfword
    assert_eq!(p(&mut m, mmi1(27), s, t), lanes_b(2));
    m.set(12, 0);
    m.x(sp(0x29, 12, 0, 0, 0)); // mtsa 0
    assert_eq!(p(&mut m, mmi1(27), s, t), t);
    m.set(12, 8);
    m.x(sp(0x29, 12, 0, 0, 0));
    assert_eq!(p(&mut m, mmi1(27), s, t), lanes_b(8));
}

#[test]
fn parallel_word_multiply_divide() {
    let mut m = M::new();
    let s = from_w([3, 0, 0x10000, 0]);
    let t = from_w([0xFFFF_FFFE, 0, 0x10000, 0]);
    let r = p(&mut m, mmi2(12), s, t); // pmultw
    assert_eq!(r, 0xFFFF_FFFF_FFFF_FFFAu128 | 0x1_0000_0000u128 << 64);
    assert_eq!(m.ee.lo, 0xFFFF_FFFF_FFFF_FFFAu128);
    assert_eq!(m.ee.hi, 0xFFFF_FFFF_FFFF_FFFFu128 | 1u128 << 64);
    let r = p(
        &mut m,
        mmi3(12),
        from_w([0xFFFF_FFFF, 0, 0, 0]),
        from_w([2, 0, 0, 0]),
    ); // pmultuw
    assert_eq!(r as u64, 0x1_FFFF_FFFE);
    assert_eq!(m.ee.lo as u64, 0xFFFF_FFFF_FFFF_FFFE);
    assert_eq!(m.ee.hi as u64, 1);
    m.ee.lo = from_w([5, 0, 0xFFFF_FFFF, 0]);
    m.ee.hi = 0;
    let r = p(&mut m, mmi2(0), from_w([2, 0, 1, 0]), from_w([3, 0, 1, 0])); // pmaddw
    assert_eq!(r, 11u128 | 0x1_0000_0000u128 << 64);
    assert_eq!(m.ee.lo, 11);
    assert_eq!(m.ee.hi, 1u128 << 64);
    m.ee.lo = 0;
    m.ee.hi = 0;
    let r = p(&mut m, mmi2(4), from_w([2, 0, 0, 0]), from_w([3, 0, 0, 0])); // pmsubw
    assert_eq!(r as u64, sx(-6i32 as u32));
    m.ee.lo = from_w([0xFFFF_FFFF, 0, 0, 0]);
    m.ee.hi = 0;
    let r = p(&mut m, mmi3(0), from_w([1, 0, 0, 0]), from_w([1, 0, 0, 0])); // pmadduw
    assert_eq!(r as u64, 0x1_0000_0000);
    p(
        &mut m,
        mmi2(13),
        from_w([7, 0, (-7i32) as u32, 0]),
        from_w([(-2i32) as u32, 0, 0, 0]),
    ); // pdivw
    assert_eq!(m.ee.lo, sx(-3i32 as u32) as u128 | 1u128 << 64);
    assert_eq!(m.ee.hi, 1u128 | (sx(-7i32 as u32) as u128) << 64);
    p(
        &mut m,
        mmi3(13),
        from_w([0xFFFF_FFFF, 0, 9, 0]),
        from_w([16, 0, 4, 0]),
    ); // pdivuw
    assert_eq!(m.ee.lo, 0x0FFF_FFFFu128 | 2u128 << 64);
    assert_eq!(m.ee.hi, 15u128 | 1u128 << 64);
    p(
        &mut m,
        mmi2(29),
        from_w([100, (-100i32) as u32, 7, 0x8000_0000]),
        from_h([7, 0, 0, 0, 0, 0, 0, 0]),
    ); // pdivbw
    assert_eq!(
        m.ee.lo,
        from_w([14, (-14i32) as u32, 1, (-306_783_378i32) as u32])
    );
    assert_eq!(m.ee.hi, from_w([2, 0xFFFF_FFFE, 0, 0xFFFF_FFFE]));
}

#[test]
fn parallel_halfword_multiply() {
    let mut m = M::new();
    let s = from_h([1, 2, 3, 4, 5, 6, 7, 0xFFFF]);
    let t = from_h([10, 10, 10, 10, 10, 10, 10, 0x7FFF]);
    let r = p(&mut m, mmi2(28), s, t); // pmulth
    assert_eq!(m.ee.lo, from_w([10, 20, 50, 60]));
    assert_eq!(m.ee.hi, from_w([30, 40, 70, 0xFFFF_8001]));
    assert_eq!(r, from_w([10, 30, 50, 70]));
    m.ee.lo = from_w([1; 4]);
    m.ee.hi = from_w([2; 4]);
    let r = p(&mut m, mmi2(16), s, t); // pmaddh
    assert_eq!(m.ee.lo, from_w([11, 21, 51, 61]));
    assert_eq!(m.ee.hi, from_w([32, 42, 72, 0xFFFF_8003]));
    assert_eq!(r, from_w([11, 32, 51, 72]));
    m.ee.lo = 0;
    m.ee.hi = 0;
    let r = p(&mut m, mmi2(20), s, t); // pmsubh
    let neg = |v: i32| (-v) as u32;
    assert_eq!(r, from_w([neg(10), neg(30), neg(50), neg(70)]));
    assert_eq!(m.ee.hi, from_w([neg(30), neg(40), neg(70), 32767]));
    m.ee.lo = from_w([9; 4]);
    m.ee.hi = from_w([9; 4]);
    let r = p(&mut m, mmi2(17), s, t); // phmadh
    assert_eq!(r, from_w([30, 70, 110, 0xFFFF_8047]));
    assert_eq!(m.ee.lo, from_w([30, 20, 110, 60])); // odd words: the odd products
    assert_eq!(m.ee.hi, from_w([70, 40, 0xFFFF_8047, 0xFFFF_8001]));
    let r = p(&mut m, mmi2(21), s, t); // phmsbh
    assert_eq!(r, from_w([10, 10, 10, 0xFFFF_7FBB]));
}

#[test]
fn pmfhl_every_format_and_pmthl() {
    let mut m = M::new();
    m.ee.lo = from_w([0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888]);
    m.ee.hi = from_w([0x9999_AAAA, 0xBBBB_CCCC, 0xDDDD_EEEE, 0xFFFF_0000]);
    let f = |m: &mut M, fmt: u32| {
        m.x(mmi(0x30, 0, 0, T0, fmt));
        m.ee.gpr[8]
    };
    assert_eq!(
        f(&mut m, 0),
        from_w([0x1111_2222, 0x9999_AAAA, 0x5555_6666, 0xDDDD_EEEE])
    );
    assert_eq!(
        f(&mut m, 1),
        from_w([0x3333_4444, 0xBBBB_CCCC, 0x7777_8888, 0xFFFF_0000])
    );
    assert_eq!(
        f(&mut m, 3),
        from_h([
            0x2222, 0x4444, 0xAAAA, 0xCCCC, 0x6666, 0x8888, 0xEEEE, 0x0000
        ])
    );
    // SLW: HI:LO words saturated to 32 bits.
    m.ee.lo = from_w([0, 0, 0x8000_0000, 0]);
    m.ee.hi = from_w([1, 0, 0xFFFF_FFFF, 0]);
    assert_eq!(
        f(&mut m, 2),
        0x7FFF_FFFFu128 | 0xFFFF_FFFF_8000_0000u128 << 64
    );
    m.ee.lo = from_w([5, 0, 0x7FFF_FFFF, 0]);
    m.ee.hi = from_w([0, 0, 0xFFFF_FFFF, 0]);
    assert_eq!(f(&mut m, 2), 5u128 | 0xFFFF_FFFF_8000_0000u128 << 64);
    // SH: every word saturated to a halfword.
    m.ee.lo = from_w([0x1234, 0x12345, 0xFFFF_FFFF, 0x7FFF]);
    m.ee.hi = from_w([0xFFFF_8000, 0xFFFF_0000, 0, 0x8000_0000]);
    assert_eq!(
        f(&mut m, 4),
        from_h([0x1234, 0x7FFF, 0x8000, 0x8000, 0xFFFF, 0x7FFF, 0, 0x8000])
    );
    m.ee.lo = from_w([9; 4]);
    m.ee.hi = from_w([9; 4]);
    m.set128(9, from_w([1, 2, 3, 4]));
    m.x(mmi(0x31, T1, 0, 0, 0)); // pmthl.lw
    assert_eq!(m.ee.lo, from_w([1, 9, 3, 9]));
    assert_eq!(m.ee.hi, from_w([2, 9, 4, 9]));
    m.x(mmi2(8)); // pmfhi
    assert_eq!(m.ee.gpr[8], m.ee.hi);
    m.x(mmi2(9)); // pmflo
    assert_eq!(m.ee.gpr[8], m.ee.lo);
    m.set128(9, 0xABCD << 90);
    m.x(mmi(0x29, T1, 0, 0, 8)); // pmthi
    m.x(mmi(0x29, T1, 0, 0, 9)); // pmtlo
    assert_eq!(m.ee.hi, 0xABCD << 90);
    assert_eq!(m.ee.lo, 0xABCD << 90);
}

#[test]
fn every_mmi_sub_op_decodes_to_its_manual_name() {
    let tables: [(u32, [&str; 32]); 4] = [
        (
            0x08,
            [
                "paddw", "psubw", "pcgtw", "pmaxw", "paddh", "psubh", "pcgth", "pmaxh", "paddb",
                "psubb", "pcgtb", "", "", "", "", "", "paddsw", "psubsw", "pextlw", "ppacw",
                "paddsh", "psubsh", "pextlh", "ppach", "paddsb", "psubsb", "pextlb", "ppacb", "",
                "", "pext5", "ppac5",
            ],
        ),
        (
            0x28,
            [
                "", "pabsw", "pceqw", "pminw", "padsbh", "pabsh", "pceqh", "pminh", "", "",
                "pceqb", "", "", "", "", "", "padduw", "psubuw", "pextuw", "", "padduh", "psubuh",
                "pextuh", "", "paddub", "psubub", "pextub", "qfsrv", "", "", "", "",
            ],
        ),
        (
            0x09,
            [
                "pmaddw", "", "psllvw", "psrlvw", "pmsubw", "", "", "", "pmfhi", "pmflo", "pinth",
                "", "pmultw", "pdivw", "pcpyld", "", "pmaddh", "phmadh", "pand", "pxor", "pmsubh",
                "phmsbh", "", "", "", "", "pexeh", "prevh", "pmulth", "pdivbw", "pexew", "prot3w",
            ],
        ),
        (
            0x29,
            [
                "pmadduw", "", "", "psravw", "", "", "", "", "pmthi", "pmtlo", "pinteh", "",
                "pmultuw", "pdivuw", "pcpyud", "", "", "", "por", "pnor", "", "", "", "", "", "",
                "pexch", "pcpyh", "", "", "pexcw", "",
            ],
        ),
    ];
    for (funct, names) in tables {
        for (sub, want) in names.iter().enumerate() {
            let op = decode(mmi(funct, 1, 2, 3, sub as u32)).op;
            if want.is_empty() {
                assert_eq!(op, Op::Invalid, "{funct:x}/{sub}");
            } else {
                assert_eq!(op.name(), *want, "{funct:x}/{sub}");
            }
        }
    }
    // Undefined MMI encodings raise Reserved Instruction.
    let mut m = M::new();
    m.x(mmi(0x08, 1, 2, 3, 11));
    assert_eq!(m.code(), cause::RI);
}

// ---------------------------------------------------------------- FPU

const F1: u32 = 0x3F80_0000;
const F2: u32 = 0x4000_0000;
const F3: u32 = 0x4040_0000;
const F4: u32 = 0x4080_0000;
const F6: u32 = 0x40C0_0000;
const F9: u32 = 0x4110_0000;
const FM1: u32 = 0xBF80_0000;
const FHALF: u32 = 0x3F00_0000;
const F1_5: u32 = 0x3FC0_0000;

fn fop(m: &mut M, funct: u32, a: u32, b: u32) -> u32 {
    m.ee.fpr[1] = a;
    m.ee.fpr[2] = b;
    m.x(fs(funct, 2, 1, 3));
    m.ee.fpr[3]
}

/// FCR31 without the two bits that always read 1.
fn flags(m: &M) -> u32 {
    m.ee.fcr31 & !FCR31_RESET
}

#[test]
fn fpu_basic_arithmetic() {
    let mut m = M::new();
    assert_eq!(fop(&mut m, 0x00, F1, F2), F3);
    assert_eq!(fop(&mut m, 0x01, F1, F2), FM1);
    assert_eq!(fop(&mut m, 0x02, F2, F3), F6);
    assert_eq!(fop(&mut m, 0x03, F6, F4), F1_5);
    assert_eq!(fop(&mut m, 0x04, 0, F9), F3); // sqrt.s fd, ft
    assert_eq!(fop(&mut m, 0x16, F6, F9), F2); // rsqrt.s
    assert_eq!(fop(&mut m, 0x16, F1, F4), FHALF);
    assert_eq!(fop(&mut m, 0x28, FM1, F1), F1); // max
    assert_eq!(fop(&mut m, 0x29, FM1, F1), FM1); // min
    assert_eq!(flags(&m), 0);
}

#[test]
fn fpu_overflow_underflow_and_sticky_flags() {
    let mut m = M::new();
    assert_eq!(fop(&mut m, 0x02, 0x7F00_0000, 0x7F00_0000), 0x7FFF_FFFF);
    assert_eq!(flags(&m), fcr::O | fcr::SO);
    fop(&mut m, 0x00, F1, F2);
    assert_eq!(flags(&m), fcr::SO, "O cleared, SO sticky");
    assert_eq!(fop(&mut m, 0x02, 0x0080_0000, FHALF), 0);
    assert_eq!(flags(&m), fcr::U | fcr::SU | fcr::SO);
    assert_eq!(fop(&mut m, 0x02, 0x8080_0000, FHALF), 0x8000_0000);
    // Negative overflow clamps to the largest negative magnitude.
    // (exponent 255 is an ordinary number: -max-ish * 2 still fits)
    assert_eq!(fop(&mut m, 0x00, 0xFF7F_FFFF, 0xFF7F_FFFF), 0xFFFF_FFFF);
    assert!(m.ee.fcr31 & fcr::O == 0);
    assert_eq!(fop(&mut m, 0x00, 0xFFFF_FFFF, 0xFFFF_FFFF), 0xFFFF_FFFF);
    assert!(m.ee.fcr31 & fcr::O != 0);
    // Divide flags are a separate class: an add leaves them.
    m.ee.fcr31 = 0;
    assert_eq!(fop(&mut m, 0x03, F1, 0), 0x7FFF_FFFF);
    assert_eq!(flags(&m), fcr::D | fcr::SD);
    assert_eq!(fop(&mut m, 0x03, FM1, 0), 0xFFFF_FFFF);
    fop(&mut m, 0x00, F1, F2);
    assert_eq!(flags(&m), fcr::D | fcr::SD);
    fop(&mut m, 0x03, 0, 0);
    assert_eq!(flags(&m), fcr::I | fcr::SI | fcr::SD);
    assert_eq!(fop(&mut m, 0x04, 0, 0xC080_0000), F2); // sqrt(-4): |b|, I
    assert_eq!(flags(&m), fcr::I | fcr::SI | fcr::SD);
    fop(&mut m, 0x03, F1, F1);
    assert_eq!(flags(&m), fcr::SI | fcr::SD);
}

#[test]
fn fpu_accumulator_forms() {
    let mut m = M::new();
    m.ee.fpr[1] = F1;
    m.ee.fpr[2] = F2;
    m.ee.fpr[4] = F3;
    m.x(fs(0x18, 2, 1, 0)); // adda.s f1, f2
    assert_eq!(m.ee.acc, F3);
    m.x(fs(0x1C, 4, 2, 5)); // madd.s f5 = acc + f2 * f4 = 3 + 6
    assert_eq!(m.ee.fpr[5], F9);
    m.x(fs(0x1D, 4, 2, 5)); // msub.s f5 = 3 - 6
    assert_eq!(m.ee.fpr[5], 0xC040_0000);
    m.x(fs(0x1E, 4, 2, 0)); // madda: acc = 3 + 6
    assert_eq!(m.ee.acc, F9);
    m.x(fs(0x1F, 4, 2, 0)); // msuba: acc = 9 - 6
    assert_eq!(m.ee.acc, F3);
    m.x(fs(0x1A, 4, 2, 0)); // mula: acc = 6
    assert_eq!(m.ee.acc, F6);
    m.x(fs(0x19, 2, 1, 0)); // suba: acc = 1 - 2
    assert_eq!(m.ee.acc, FM1);
    // ACC overflow raises O like the other forms.
    m.ee.fpr[6] = 0x7F00_0000;
    m.x(fs(0x1A, 6, 6, 0));
    assert_eq!(m.ee.acc, 0x7FFF_FFFF);
    assert!(m.ee.fcr31 & fcr::SO != 0);
}

#[test]
fn fpu_abs_neg_mov_leave_flags() {
    let mut m = M::new();
    m.ee.fcr31 = fcr::O | fcr::SO | fcr::U;
    assert_eq!(fop(&mut m, 0x05, FM1, 0), F1);
    assert_eq!(fop(&mut m, 0x07, F1, 0), FM1);
    assert_eq!(fop(&mut m, 0x06, 0x1234_5678, 0), 0x1234_5678);
    assert_eq!(fop(&mut m, 0x05, 0xFFFF_FFFF, 0), 0x7FFF_FFFF);
    assert_eq!(flags(&m), fcr::O | fcr::SO | fcr::U);
}

#[test]
fn fpu_conversions() {
    let mut m = M::new();
    let cvtw = |m: &mut M, v: u32| fop(m, 0x24, v, 0);
    assert_eq!(cvtw(&mut m, F1_5), 1);
    assert_eq!(cvtw(&mut m, 0xBFC0_0000), 0xFFFF_FFFF);
    assert_eq!(cvtw(&mut m, 0x4F00_0000), 0x7FFF_FFFF); // 2^31 saturates
    assert_eq!(cvtw(&mut m, 0xCF00_0000), 0x8000_0000);
    assert_eq!(cvtw(&mut m, 0x7FFF_FFFF), 0x7FFF_FFFF);
    assert_eq!(cvtw(&mut m, 0xCF32_D05E), 0x8000_0000);
    assert_eq!(cvtw(&mut m, 0x0000_0001), 0); // denormal reads as zero
    let cvts = |m: &mut M, v: u32| {
        m.ee.fpr[1] = v;
        m.x(0x11 << 26 | 0x14 << 21 | 1 << 11 | 3 << 6 | 0x20);
        m.ee.fpr[3]
    };
    assert_eq!(cvts(&mut m, 3), F3);
    assert_eq!(cvts(&mut m, 0xFFFF_FFFF), FM1);
    assert_eq!(cvts(&mut m, 0x7FFF_FFFF), 0x4EFF_FFFF); // truncated
    assert_eq!(cvts(&mut m, 0), 0);
    assert_eq!(flags(&m), 0);
}

#[test]
fn fpu_compare() {
    let mut m = M::new();
    let c = |m: &mut M, funct: u32, a: u32, b: u32| {
        fop(m, funct, a, b);
        m.ee.fcr31 & fcr::C != 0
    };
    assert!(c(&mut m, 0x32, 0, 0x8000_0000)); // +0 == -0
    assert!(c(&mut m, 0x32, 0x0000_0001, 0)); // denormal == 0
    assert!(!c(&mut m, 0x32, F1, F2));
    assert!(c(&mut m, 0x34, FM1, F1));
    assert!(!c(&mut m, 0x34, F1, F1));
    assert!(c(&mut m, 0x36, F1, F1));
    assert!(!c(&mut m, 0x36, F2, F1));
    assert!(c(&mut m, 0x34, 0x7F00_0000, 0x7F80_0000)); // exponent 255 is a number
    assert!(c(&mut m, 0x34, 0xFF80_0000, 0xFF00_0000));
    assert!(!c(&mut m, 0x30, F1, F1)); // c.f
    assert_eq!(flags(&m) & !fcr::C, 0, "compares set no other flag");
}

#[test]
fn fpu_branches() {
    for (rt, c, taken, nullified) in [
        (1u32, true, true, false),
        (0, true, false, false),
        (0, false, true, false),
        (3, false, false, true), // bc1tl not taken
        (2, true, false, true),  // bc1fl not taken
        (3, true, true, false),  // bc1tl taken
    ] {
        let mut m = M::new();
        m.ee.fcr31 = if c { fcr::C } else { 0 };
        m.x(cop1(8, rt, 0) | 4);
        if nullified {
            assert_eq!(m.ee.pc, CODE + 8);
            continue;
        }
        m.x(NOP);
        let want = if taken { CODE + 20 } else { CODE + 8 };
        assert_eq!(m.ee.pc, want, "rt {rt} c {c}");
    }
}

#[test]
fn fpu_moves_and_control() {
    let mut m = M::new();
    m.ee.fpr[5] = FM1;
    m.x(cop1(0, T0, 5)); // mfc1
    assert_eq!(m.g(8), sx(FM1));
    m.set(9, 0x1234_5678);
    m.x(cop1(4, T1, 6)); // mtc1
    assert_eq!(m.ee.fpr[6], 0x1234_5678);
    m.x(cop1(2, T0, 0)); // cfc1 fcr0
    assert_eq!(m.g(8), FCR0_VALUE as u64);
    m.set(9, 0xFFFF_FFFF);
    m.x(cop1(6, T1, 31)); // ctc1
    assert_eq!(flags(&m), fcr::WRITABLE);
    m.x(cop1(2, T0, 31));
    assert_eq!(m.g(8), sx(fcr::WRITABLE | FCR31_RESET));
    mem_init(&mut m);
    m.x(im(0x31, 16, 7, 4)); // lwc1 f7
    assert_eq!(m.ee.fpr[7], 0x8877_6655);
    m.x(im(0x39, 16, 7, 0x40)); // swc1
    assert_eq!(m.mem32(DATA + 0x40), 0x8877_6655);
}

#[test]
fn fpu_unusable_without_cu1() {
    let mut m = M::new();
    m.st(status::CU0);
    m.x(fs(0, 2, 1, 3));
    assert_eq!(m.code(), cause::CPU);
    assert_eq!((m.ee.cop0[reg::CAUSE] >> 28) & 3, 1);
    let mut m = M::new();
    m.st(0);
    m.x(im(0x31, 0, 1, 0));
    assert_eq!(m.code(), cause::CPU);
}

#[test]
fn fpu_divider_latency() {
    let mut m = M::new();
    m.ee.fpr[1] = F6;
    m.ee.fpr[2] = F2;
    assert_eq!(m.x(fs(0x03, 2, 1, 3)), 1); // div.s f3
    assert_eq!(m.x(fs(0x00, 2, 1, 4)), 1); // an independent add runs on
    assert_eq!(m.x(cop1(0, T0, 3)) as u64, FDIV_CYCLES - 1); // mfc1 f3 waits
    assert_eq!(m.g(8), F3 as u64);
    m.x(fs(0x04, 2, 0, 3)); // sqrt
    assert_eq!(m.x(fs(0x16, 2, 1, 5)) as u64, FSQRT_CYCLES); // the next divide waits
}

// ---------------------------------------------------------------- COP0

#[test]
fn cop0_moves_and_masks() {
    let mut m = M::new();
    m.set(9, 0xFFFF_FFFF);
    for (r, want) in [
        (reg::INDEX, 0x3Fu32),
        (reg::ENTRYLO0, ENTRYLO0_BITS),
        (reg::ENTRYLO1, ENTRYLO1_BITS),
        (reg::PAGEMASK, PAGEMASK_BITS),
        (reg::ENTRYHI, ENTRYHI_BITS),
        (reg::EPC, 0xFFFF_FFFF),
        (reg::ERROREPC, 0xFFFF_FFFF),
        (reg::TAGLO, 0xFFFF_FFFF),
    ] {
        m.x(mtc0(T1, r as u32));
        m.x(mfc0(T0, r as u32));
        assert_eq!(m.g(8), sx(want), "cop0 {r}");
    }
    // Read-only registers.
    m.x(mtc0(T1, reg::PRID as u32));
    m.x(mfc0(T0, reg::PRID as u32));
    assert_eq!(m.g(8), PRID_VALUE as u64);
    let ca = m.ee.cop0[reg::CAUSE];
    m.x(mtc0(T1, reg::CAUSE as u32));
    assert_eq!(m.ee.cop0[reg::CAUSE], ca);
    // Wired resets Random.
    m.set(9, 5);
    m.x(mtc0(T1, reg::WIRED as u32));
    m.x(mfc0(T0, reg::RANDOM as u32));
    assert!(m.g(8) >= 5 && m.g(8) <= 47);
    m.set(9, 0xFFFF_FFFF);
    m.x(mtc0(T1, reg::STATUS as u32));
    assert_eq!(m.ee.cop0[reg::STATUS], status::WRITABLE);
}

#[test]
fn random_counts_down_between_wired_and_47() {
    let mut m = M::new();
    m.set(9, 40);
    m.x(mtc0(T1, reg::WIRED as u32));
    let mut seen = Vec::new();
    for _ in 0..20 {
        m.x(NOP);
        seen.push(m.ee.cop0[reg::RANDOM]);
    }
    assert!(seen.iter().all(|&r| (40..=47).contains(&r)));
    assert!(seen.contains(&40) && seen.contains(&47));
}

#[test]
fn count_compare_raises_ip7_and_compare_write_clears_it() {
    let mut m = M::new();
    m.ee.cop0[reg::COUNT] = 0;
    m.ee.cop0[reg::COMPARE] = 5;
    for _ in 0..4 {
        m.x(NOP);
    }
    assert_eq!(m.ee.cop0[reg::COUNT], 4);
    assert!(m.ee.cop0[reg::CAUSE] & cause::IP7 == 0);
    m.x(NOP);
    assert!(m.ee.cop0[reg::CAUSE] & cause::IP7 != 0);
    m.set(9, 100);
    m.x(mtc0(T1, reg::COMPARE as u32));
    assert!(m.ee.cop0[reg::CAUSE] & cause::IP7 == 0);
    // A multi-cycle instruction crossing Compare also hits it.
    m.ee.cop0[reg::COUNT] = 95;
    m.set(10, 1);
    m.x(sp(0x1A, T1, T2, 0, 0));
    m.x(sp(0x12, 0, 0, T0, 0)); // 37-cycle stall crosses 100
    assert!(m.ee.cop0[reg::CAUSE] & cause::IP7 != 0);
}

fn irq_machine(st: u32) -> M {
    let mut m = M::new();
    m.st(st | status::CU0 | status::CU1 | status::CU2);
    m
}

#[test]
fn interrupt_gating() {
    let on = status::IE | status::EIE | status::IM2 | status::IM3 | status::IM7;
    for (st, int0, int1, ip7, taken) in [
        (on, true, false, false, true),
        (on, false, true, false, true),
        (on, false, false, true, true),
        (on & !status::IE, true, true, true, false),
        (on & !status::EIE, true, true, true, false),
        (on | status::EXL, true, true, true, false),
        (on | status::ERL, true, true, true, false),
        (on & !status::IM2, true, false, false, false),
        (on & !status::IM3, false, true, false, false),
        (on & !status::IM7, false, false, true, false),
        (on, false, false, false, false),
    ] {
        let mut m = irq_machine(st);
        m.bus.int0 = int0;
        m.bus.int1 = int1;
        if ip7 {
            m.ee.cop0[reg::CAUSE] |= cause::IP7;
        }
        let pc = m.ee.pc;
        m.x(addiu(T0, 0, 1));
        if taken {
            assert_eq!(m.ee.pc, VEC_BASE + VEC_INTERRUPT, "{st:x}");
            assert_eq!(m.code(), cause::INT);
            assert_eq!(m.ee.cop0[reg::EPC], pc);
            assert_eq!(m.g(8), 0, "the instruction did not run");
            assert_eq!(m.ee.cop0[reg::CAUSE] & cause::IP2 != 0, int0);
            assert_eq!(m.ee.cop0[reg::CAUSE] & cause::IP3 != 0, int1);
        } else {
            assert_eq!(m.g(8), 1, "{st:x}");
        }
    }
    // BEV vector.
    let mut m = irq_machine(on | status::BEV);
    m.bus.int0 = true;
    m.x(NOP);
    assert_eq!(m.ee.pc, 0xBFC0_0400);
}

#[test]
fn interrupt_in_a_delay_slot_points_epc_at_the_branch() {
    let mut m = irq_machine(status::IE | status::EIE | status::IM2);
    m.x(im(0x04, 0, 0, 4));
    m.bus.int0 = true;
    m.ee.step(&mut m.bus);
    assert_eq!(m.ee.cop0[reg::EPC], CODE);
    assert!(m.ee.cop0[reg::CAUSE] & cause::BD != 0);
}

#[test]
fn eret_uses_erl_before_exl() {
    let mut m = M::new();
    m.st(status::ERL | status::EXL | status::CU0);
    m.ee.cop0[reg::ERROREPC] = 0x8000_3000;
    m.ee.cop0[reg::EPC] = 0x8000_4000;
    m.x(c0(0x18));
    assert_eq!(m.ee.pc, 0x8000_3000);
    assert!(!m.ee.in_delay, "eret has no delay slot");
    assert_eq!(
        m.ee.cop0[reg::STATUS] & (status::ERL | status::EXL),
        status::EXL
    );
    m.x(c0(0x18));
    assert_eq!(m.ee.pc, 0x8000_4000);
    assert_eq!(m.ee.cop0[reg::STATUS] & (status::ERL | status::EXL), 0);
}

/// Maps the kuseg page pair containing `va` to `pa` (global, valid,
/// dirty).
fn map(m: &mut M, idx: usize, va: u32, pa: u32) {
    m.ee.tlb[idx] = TlbEntry {
        mask: 0,
        hi: va & !0x1FFF,
        lo0: (pa >> 12) << 6 | 6,
        lo1: (pa >> 12) << 6 | 6,
        g: true,
    };
    m.ee.refresh();
}

#[test]
fn user_and_supervisor_address_checks() {
    let mut m = M::new();
    map(&mut m, 0, 0x0001_0000, 0x0001_0000);
    m.ee.jump(0x0001_0000);
    m.st(status::KSU_USER | status::CU1);
    assert!(!m.ee.kernel_mode());
    m.set(9, sx(DATA));
    m.x(lw(T0, T1, 0));
    assert_eq!(m.code(), cause::ADEL);
    assert_eq!(m.ee.cop0[reg::BADVADDR], DATA);
    // COP0 in user mode without CU0.
    m.ee.jump(0x0001_0000);
    m.st(status::KSU_USER);
    m.x(mfc0(T0, reg::STATUS as u32));
    assert_eq!(m.code(), cause::CPU);
    assert_eq!((m.ee.cop0[reg::CAUSE] >> 28) & 3, 0);
    // With CU0 it works.
    m.ee.jump(0x0001_0000);
    m.st(status::KSU_USER | status::CU0);
    m.x(mfc0(T0, reg::STATUS as u32));
    assert_eq!(m.g(8), (status::KSU_USER | status::CU0) as u64);
    // Supervisor reaches sseg (through the TLB: refill) but not kseg0.
    m.ee.jump(0x0001_0000);
    m.st(status::KSU_SUPERVISOR);
    m.set(9, sx(0xC000_0000));
    m.x(lw(T0, T1, 0));
    assert_eq!(m.code(), cause::TLBL);
    m.ee.jump(0x0001_0000);
    m.st(status::KSU_SUPERVISOR);
    m.set(9, sx(0x8000_0000));
    m.x(lw(T0, T1, 0));
    assert_eq!(m.code(), cause::ADEL);
}

#[test]
fn ei_di_follow_kernel_mode_and_edi() {
    let mut m = M::new();
    m.x(c0(0x38));
    assert!(m.ee.cop0[reg::STATUS] & status::EIE != 0);
    m.x(c0(0x39));
    assert!(m.ee.cop0[reg::STATUS] & status::EIE == 0);
    map(&mut m, 0, 0x0001_0000, 0x0001_0000);
    m.ee.jump(0x0001_0000);
    m.st(status::KSU_USER);
    m.x(c0(0x38));
    assert!(
        m.ee.cop0[reg::STATUS] & status::EIE == 0,
        "ignored in user mode"
    );
    assert_eq!(m.ee.pc, 0x0001_0004, "no exception");
    m.st(status::KSU_USER | status::EDI);
    m.x(c0(0x38));
    assert!(m.ee.cop0[reg::STATUS] & status::EIE != 0);
}

// ---------------------------------------------------------------- TLB

fn tlbwi(m: &mut M, idx: u32, mask: u32, hi: u32, lo0: u32, lo1: u32) {
    m.ee.cop0[reg::INDEX] = idx;
    m.ee.cop0[reg::PAGEMASK] = mask;
    m.ee.cop0[reg::ENTRYHI] = hi;
    m.ee.cop0[reg::ENTRYLO0] = lo0;
    m.ee.cop0[reg::ENTRYLO1] = lo1;
    m.x(c0(0x02));
    m.ee.cop0[reg::ENTRYHI] = hi & 0xFF; // keep the ASID current
    m.ee.refresh();
}

const V: u32 = 2;
const D: u32 = 4;
const G: u32 = 1;

#[test]
fn tlb_translates_even_and_odd_pages() {
    let mut m = M::new();
    tlbwi(
        &mut m,
        1,
        0,
        0x0040_0000 | 5,
        0x100 << 6 | V | D,
        0x200 << 6 | V,
    );
    m.bus.poke(0x10_0010, 4, 0x1111_1111);
    m.bus.poke(0x20_0010, 4, 0x2222_2222);
    m.set(9, 0x0040_0010);
    m.x(lw(T0, T1, 0));
    assert_eq!(m.g(8), 0x1111_1111);
    m.x(lw(T0, T1, 0x1000));
    assert_eq!(m.g(8), 0x2222_2222);
    m.set(8, 0x77);
    m.x(sw(T0, T1, 0));
    assert_eq!(m.bus.rd(0x10_0010, 4), 0x77);
    // Odd page not dirty: TLB modified.
    m.x(sw(T0, T1, 0x1000));
    assert_eq!(m.code(), cause::MOD);
    assert_eq!(m.ee.pc, VEC_BASE + VEC_COMMON);
    assert_eq!(m.ee.cop0[reg::BADVADDR], 0x0040_1010);
    assert_eq!(m.ee.cop0[reg::ENTRYHI], 0x0040_0000 | 5);
    assert_eq!(
        m.ee.cop0[reg::CONTEXT] & 0x007F_FFF0,
        (0x0040_1010 >> 13) << 4
    );
}

#[test]
fn tlb_refill_vs_invalid_vectors() {
    let mut m = M::new();
    tlbwi(
        &mut m,
        1,
        0,
        0x0040_0000 | 5,
        0x100 << 6 | V | D,
        0x200 << 6,
    );
    // Another ASID: no match -> refill vector.
    m.set(9, 6);
    m.x(mtc0(T1, reg::ENTRYHI as u32));
    m.set(9, 0x0040_0010);
    m.x(lw(T0, T1, 0));
    assert_eq!(m.code(), cause::TLBL);
    assert_eq!(m.ee.pc, VEC_BASE + VEC_REFILL);
    assert_eq!(
        m.ee.cop0[reg::ENTRYHI],
        0x0040_0000 | 6,
        "VPN2 set, ASID kept"
    );
    // Refill while EXL is set goes to the common vector.
    m.ee.jump(CODE);
    m.x(lw(T0, T1, 0));
    assert_eq!(m.ee.pc, VEC_BASE + VEC_COMMON);
    // Store miss: TLBS.
    let mut m = M::new();
    m.set(9, 0x0050_0000);
    m.x(sw(T0, T1, 0));
    assert_eq!(m.code(), cause::TLBS);
    assert_eq!(m.ee.pc, VEC_BASE + VEC_REFILL);
    // Matched but V = 0: TLB invalid, common vector.
    let mut m = M::new();
    tlbwi(
        &mut m,
        1,
        0,
        0x0040_0000 | 5,
        0x100 << 6 | V | D,
        0x200 << 6,
    );
    m.set(9, 0x0040_1010);
    m.x(lw(T0, T1, 0));
    assert_eq!(m.code(), cause::TLBL);
    assert_eq!(m.ee.pc, VEC_BASE + VEC_COMMON);
    // BEV moves the refill vector too.
    let mut m = M::new();
    m.st(status::BEV | status::CU0);
    m.set(9, 0x0050_0000);
    m.x(lw(T0, T1, 0));
    assert_eq!(m.ee.pc, 0xBFC0_0200);
}

#[test]
fn tlbr_tlbp_tlbwr() {
    let mut m = M::new();
    tlbwi(
        &mut m,
        7,
        0x6000,
        0x0080_0000 | 3,
        0x100 << 6 | V | D | G,
        0x104 << 6 | V | G,
    );
    m.ee.cop0[reg::INDEX] = 7;
    m.x(c0(0x01)); // tlbr
    assert_eq!(m.ee.cop0[reg::PAGEMASK], 0x6000);
    assert_eq!(m.ee.cop0[reg::ENTRYHI], 0x0080_0000 | 3);
    assert_eq!(m.ee.cop0[reg::ENTRYLO0], 0x100 << 6 | V | D | G);
    assert_eq!(m.ee.cop0[reg::ENTRYLO1], 0x104 << 6 | V | G);
    // G only when both halves had it.
    tlbwi(
        &mut m,
        8,
        0,
        0x00A0_0000,
        0x300 << 6 | V | G,
        0x301 << 6 | V,
    );
    m.ee.cop0[reg::INDEX] = 8;
    m.x(c0(0x01));
    assert_eq!(m.ee.cop0[reg::ENTRYLO0] & G, 0);
    // tlbp hit / miss.
    m.ee.cop0[reg::ENTRYHI] = 0x0080_4000 | 9; // inside the 16 KiB pair, G entry
    m.x(c0(0x08));
    assert_eq!(m.ee.cop0[reg::INDEX], 7);
    m.ee.cop0[reg::ENTRYHI] = 0x00A0_0000 | 1; // not global, wrong ASID
    m.x(c0(0x08));
    assert!(m.ee.cop0[reg::INDEX] & 0x8000_0000 != 0);
    // tlbwr writes the entry Random points at.
    m.ee.cop0[reg::ENTRYHI] = 0x00C0_0000;
    m.ee.cop0[reg::PAGEMASK] = 0;
    m.ee.cop0[reg::ENTRYLO0] = 0x400 << 6 | V | D | G;
    m.ee.cop0[reg::ENTRYLO1] = G;
    let r = m.ee.cop0[reg::RANDOM] as usize;
    m.x(c0(0x06));
    assert_eq!(m.ee.tlb[r].hi, 0x00C0_0000);
    assert_eq!(m.ee.translate(0x00C0_0123), Some((0x40_0123, false)));
}

#[test]
fn tlb_page_sizes() {
    let mut m = M::new();
    // 16 KiB pages.
    tlbwi(
        &mut m,
        0,
        0x6000,
        0x0080_0000,
        0x100 << 6 | V | G,
        0x200 << 6 | V | G,
    );
    assert_eq!(m.ee.translate(0x0080_3FF0), Some((0x10_3FF0, false)));
    assert_eq!(m.ee.translate(0x0080_4010), Some((0x20_0010, false)));
    assert_eq!(m.ee.translate(0x0080_8000), None);
    // 1 MiB pages.
    tlbwi(
        &mut m,
        1,
        0x1F_E000,
        0x0100_0000,
        0x200 << 6 | V | G,
        0x300 << 6 | V | G,
    );
    assert_eq!(m.ee.translate(0x010A_BCDE), Some((0x2A_BCDE, false)));
    assert_eq!(m.ee.translate(0x011A_BCDE), Some((0x3A_BCDE, false)));
    // 16 MiB pages, in kseg3 (kernel).
    tlbwi(
        &mut m,
        2,
        0x1FF_E000,
        0xE000_0000,
        0x1000 << 6 | V | G,
        0x2000 << 6 | V | G,
    );
    assert_eq!(m.ee.translate(0xE0FF_FFFC), Some((0x01FF_FFFC, false)));
    assert_eq!(m.ee.translate(0xE100_0000), Some((0x0200_0000, false)));
}

#[test]
fn tlb_asid_matching() {
    let mut m = M::new();
    tlbwi(
        &mut m,
        0,
        0,
        0x0040_0000 | 5,
        0x100 << 6 | V,
        0x101 << 6 | V,
    );
    assert!(m.ee.translate(0x0040_0000).is_some());
    m.set(9, 4);
    m.x(mtc0(T1, reg::ENTRYHI as u32));
    assert!(
        m.ee.translate(0x0040_0000).is_none(),
        "an ASID change rebuilds the map"
    );
    m.set(9, 5);
    m.x(mtc0(T1, reg::ENTRYHI as u32));
    assert!(m.ee.translate(0x0040_0000).is_some());
}

#[test]
fn scratchpad_through_the_s_bit() {
    let mut m = M::new();
    tlbwi(&mut m, 0, 0x6000, 0x7000_0000, 0x8000_0000 | V | D | G, G);
    m.set(9, sx(0x7000_0000));
    m.set(8, 0xCAFE_BABE);
    let before = m.bus.writes;
    m.x(sw(T0, T1, 0x10));
    assert_eq!(m.bus.writes, before, "the scratchpad never reaches the bus");
    assert_eq!(&m.ee.scratchpad[0x10..0x14], &0xCAFE_BABEu32.to_le_bytes());
    m.x(lw(T2, T1, 0x10));
    assert_eq!(m.g(10), sx(0xCAFE_BABE));
    m.set128(11, 0x0123_4567_89AB_CDEF_0011_2233_4455_6677);
    m.x(im(0x1F, T1, T3, 0x3FF0)); // sq at the end of the 16 KiB
    m.x(im(0x1E, T1, T0, 0x3FF0));
    assert_eq!(m.ee.gpr[8], 0x0123_4567_89AB_CDEF_0011_2233_4455_6677);
    assert_eq!(m.ee.translate(0x7000_3FF0), Some((0x3FF0, true)));
    m.ee.scratchpad[0x20] = 0x5A;
    m.x(im(0x24, T1, T0, 0x20));
    assert_eq!(m.g(8), 0x5A);
    // Unaligned partial stores into the scratchpad.
    m.set(8, 0x1122_3344);
    m.x(im(0x2E, T1, T0, 0x31)); // swr at byte 1
    assert_eq!(&m.ee.scratchpad[0x30..0x34], &[0, 0x44, 0x33, 0x22]);
    assert_eq!(m.bus.writes, before);
}

#[test]
fn scratchpad_entry_maps_16k_with_page_mask_zero() {
    // The boot ROM writes the S entry with PageMask 0 and then keeps its
    // stack at 0x7000_3FE0: the entry covers the whole 16 KiB.
    let mut m = M::new();
    tlbwi(&mut m, 0, 0, 0x7000_0000, 0x8000_0000 | V | D | G, V | D | G);
    assert_eq!(m.ee.translate(0x7000_3FE0), Some((0x3FE0, true)));
    assert_eq!(m.ee.translate(0x7000_2000), Some((0x2000, true)));
    assert!(m.ee.translate(0x7000_4000).is_none());
}

#[test]
fn erl_makes_kuseg_unmapped() {
    let mut m = M::new();
    m.bus.poke(0x3000, 4, 0x1357_9BDF);
    m.set(9, 0x3000);
    m.x(lw(T0, T1, 0));
    assert_eq!(m.code(), cause::TLBL);
    let mut m = M::new();
    m.bus.poke(0x3000, 4, 0x1357_9BDF);
    m.st(status::ERL | status::CU0);
    m.set(9, 0x3000);
    m.x(lw(T0, T1, 0));
    assert_eq!(m.g(8), 0x1357_9BDF);
    // ERET clears ERL and the mapping goes away again.
    m.ee.cop0[reg::ERROREPC] = CODE;
    m.x(c0(0x18));
    assert!(m.ee.translate(0x3000).is_none());
}

/// Each value of Status.ERL has a page table of its own: through any order
/// of ERL and ASID changes and TLB writes the one in use is the one a fresh
/// CPU derives, and going back to a table still good does not build it again.
#[test]
fn page_tables_per_erl_match_a_fresh_translation() {
    let mut m = M::new();
    let mut x = 0x9E37_79B9u32;
    let mut next = || { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x };
    let sample = |ee: &Ee| (0..1 << 20).step_by(61).chain(0..64).chain(0xC0000..0xC0040)
        .map(|p| ee.pages[p]).collect::<Vec<_>>();
    for step in 0..120 {
        match next() % 4 {
            0 => {
                let global = if next() % 2 == 0 { G } else { 0 };
                let base = [0, 0xC000_0000][next() as usize % 2];
                tlbwi(&mut m, next() % 4, [0, 0x6000][next() as usize % 2], base | next() % 8 << 15 | next() % 3,
                    next() % 64 << 6 | V | D | global, next() % 64 << 6 | V | global);
            }
            1 => {
                m.ee.cop0[reg::ENTRYHI] = next() % 3;
                m.ee.sync_map();
            }
            _ => {
                m.ee.cop0[reg::STATUS] ^= status::ERL;
                m.ee.sync_map();
            }
        }
        let mut fresh = Ee::new();
        fresh.cop0 = m.ee.cop0;
        fresh.tlb = m.ee.tlb;
        fresh.refresh();
        assert!(sample(&m.ee) == sample(&fresh), "step {step}");
    }
    // Marks on both tables stay while ERL flips.
    m.ee.sync_map();
    for _ in 0..3 {
        m.ee.pages[5] ^= 1 << 20;
        let marked = m.ee.pages[5];
        for _ in 0..2 {
            m.ee.cop0[reg::STATUS] ^= status::ERL;
            m.ee.sync_map();
        }
        assert_eq!(m.ee.pages[5], marked);
        m.ee.cop0[reg::STATUS] ^= status::ERL;
        m.ee.sync_map();
    }
}

// ---------------------------------------------------------------- level 2

#[test]
fn native_budget_observes_cycle_counter_deadlines_and_modes() {
    let mut m = M::new();
    m.ee.perf = [0x8008_003e, 0x7fff_fffc, 9];
    assert_eq!(m.ee.block_budget(false,false,100),4);
    assert_eq!(m.ee.native_cp0(reg::PERF,1,3),Some(0x7fff_ffff));
    assert_eq!(m.ee.native_cp0(reg::PERF,3,3),Some(9));
    m.ee.retire_block(4,0x8000_0040);
    assert_eq!(m.ee.perf[1],0x8000_0000);
    assert_eq!(m.ee.block_budget(false,false,100),0);
    m.x(NOP);
    assert_eq!(m.ee.pc,VEC_BASE+VEC_COUNTER);

    let mut m = M::new();
    m.ee.perf = [pccr::CTE | pccr::K1 | 1 << pccr::EVENT1_SHIFT, 0, u32::MAX];
    assert_eq!(m.ee.block_budget(false,false,100),100);
    assert_eq!(m.ee.native_cp0(reg::PERF,3,3),Some(2));
    m.ee.perf[0] = pccr::CTE | pccr::K0 | (12 << pccr::EVENT0_SHIFT);
    assert_eq!(m.ee.block_budget(false,false,100),0);
    m.ee.perf[0] = pccr::CTE | pccr::U0 | (12 << pccr::EVENT0_SHIFT);
    assert_eq!(m.ee.block_budget(false,false,100),100);
}

#[test]
fn performance_counter_overflow_is_a_level_two_exception() {
    let mut m = M::new();
    m.ee.perf[0] = pccr::CTE | pccr::K0 | 1 << pccr::EVENT0_SHIFT; // cycles in kernel
    m.ee.perf[1] = 0x7FFF_FFFE;
    m.x(NOP);
    assert_eq!(m.ee.perf[1], 0x7FFF_FFFF);
    m.x(NOP);
    assert_eq!(m.ee.perf[1], 0x8000_0000);
    let pc = m.ee.pc;
    m.x(addiu(T0, 0, 1));
    assert_eq!(m.g(8), 0);
    assert_eq!(m.ee.pc, VEC_BASE + VEC_COUNTER);
    assert_eq!(m.ee.cop0[reg::ERROREPC], pc);
    assert!(m.ee.cop0[reg::STATUS] & status::ERL != 0);
    assert_eq!((m.ee.cop0[reg::CAUSE] >> 16) & 7, cause::EXC2_COUNTER);
    // DEV moves the level-2 base.
    let mut m = M::new();
    m.st(status::DEV | status::CU0);
    m.ee.perf[0] = pccr::CTE | pccr::K0 | 1 << pccr::EVENT0_SHIFT;
    m.ee.perf[1] = 0x7FFF_FFFF;
    m.x(NOP);
    m.x(NOP);
    assert_eq!(m.ee.pc, 0xBFC0_0280);
}

#[test]
fn performance_counter_events_and_mode_gating() {
    let mut m = M::new();
    // counter 0: instructions completed in kernel; counter 1: stores, kernel
    m.ee.perf[0] =
        pccr::CTE | pccr::K0 | 12 << pccr::EVENT0_SHIFT | pccr::K1 | 15 << pccr::EVENT1_SHIFT;
    m.x(NOP);
    m.set(9, sx(DATA));
    m.x(sw(0, T1, 0));
    m.x(sw(0, T1, 4));
    assert_eq!(m.ee.perf[1], 3);
    assert_eq!(m.ee.perf[2], 2);
    // Not counted in kernel mode once K0 is cleared; CTE off stops both.
    m.ee.perf[0] &= !pccr::K0;
    m.x(NOP);
    assert_eq!(m.ee.perf[1], 3);
    m.ee.perf[0] &= !pccr::CTE;
    m.x(sw(0, T1, 8));
    assert_eq!(m.ee.perf[2], 2);
    // MTPS / MTPC / MFPC.
    m.set(9, (pccr::CTE | pccr::K0 | 1 << pccr::EVENT0_SHIFT) as u64);
    m.x(cop0(4, T1, 25, 0)); // mtps
    assert_eq!(m.ee.perf[0], pccr::CTE | pccr::K0 | 1 << pccr::EVENT0_SHIFT);
    m.set(9, 100);
    m.x(cop0(4, T1, 25, 3)); // mtpc pcr1
    m.x(cop0(0, T0, 25, 3)); // mfpc pcr1
    assert_eq!(m.g(8), 100);
    m.x(cop0(0, T0, 25, 1)); // mfpc pcr0 counts cycles
    assert!(m.g(8) > 3);
}

#[test]
fn debug_registers_are_storage() {
    let mut m = M::new();
    for sel in [0u32, 2, 3, 4, 5, 6, 7] {
        m.set(9, 0x1000 + sel as u64);
        m.x(cop0(4, T1, 24, sel));
    }
    for sel in [0u32, 2, 3, 4, 5, 6, 7] {
        m.x(cop0(0, T0, 24, sel));
        assert_eq!(m.g(8), 0x1000 + sel as u64);
    }
    assert_eq!(disasm(cop0(0, T0, 24, 2), 0), "mfiab t0");
    assert_eq!(disasm(cop0(4, T0, 24, 7), 0), "mtdvbm t0");
}

// ---------------------------------------------------------------- COP2 / BC0

#[test]
fn stalled_vu_interlock_respects_counter_deadline() {
    let mut m = M::new();
    m.bus.busy = 1;
    m.ee.perf = [0x8008_003e, 0x7fff_ff80, 9];
    let op = decode(cop2(1, T0, 3, 1));
    let end = m.ee.cycles + 1024;
    assert_eq!(m.ee.execute_until(&mut m.bus, &op, end), 128);
    assert_eq!(m.ee.pc, CODE);
    assert_eq!(m.ee.perf[1], 0x8000_0000);
    m.x(NOP);
    assert_eq!(m.ee.pc, VEC_BASE + VEC_COUNTER);
}

#[test]
fn cop2_transfers_and_interlock() {
    let mut m = M::new();
    m.bus.vf[3] = 0xAAAA_BBBB_CCCC_DDDD_1111_2222_3333_4444;
    m.bus.busy = 3;
    // QMFC2.I waits while VU0 runs: pc does not move.
    for _ in 0..3 {
        assert_eq!(m.x(cop2(1, T0, 3, 1)), STALL_CYCLES);
        assert_eq!(m.ee.pc, CODE);
    }
    m.x(cop2(1, T0, 3, 1));
    assert_eq!(m.ee.gpr[8], 0xAAAA_BBBB_CCCC_DDDD_1111_2222_3333_4444);
    // QMFC2.NI does not wait.
    m.bus.busy = 5;
    m.x(cop2(1, T1, 3, 0));
    assert_eq!(m.ee.gpr[9], m.bus.vf[3]);
    m.bus.busy = 0;
    m.set128(10, 0x1234 << 70);
    m.x(cop2(5, T2, 4, 0)); // qmtc2
    assert_eq!(m.bus.vf[4], 0x1234 << 70);
    m.set(10, 0xFFFF_8000);
    m.x(cop2(6, T2, 5, 1)); // ctc2
    assert_eq!(m.bus.vi[5], 0xFFFF_8000);
    m.x(cop2(2, T0, 5, 1)); // cfc2: sign-extended
    assert_eq!(m.g(8), sx(0xFFFF_8000));
    // A macro operation waits while busy, then goes to the bus.
    let op = 0x12 << 26 | 1 << 25 | 0x1234;
    m.bus.busy = 1;
    assert_eq!(m.x(op), STALL_CYCLES);
    assert!(m.bus.ops.is_empty());
    assert_eq!(m.x(op), 3);
    assert_eq!(m.bus.ops, vec![op]);
    // lqc2 / sqc2
    mem_init(&mut m);
    m.x(im(0x36, 16, 6, 0x08));
    assert_eq!(m.bus.vf[6], 0x00FF_EEDD_CCBB_AA99_8877_6655_4433_2211);
    m.x(im(0x3E, 16, 6, 0x10));
    assert_eq!(m.bus.rd(phys(DATA) + 0x10, 16), m.bus.vf[6]);
    // bc2t
    m.bus.bc2 = true;
    let pc = m.ee.pc;
    m.x(cop2(8, 1, 0, 4));
    m.x(NOP);
    assert_eq!(m.ee.pc, pc + 20);
}

#[test]
fn cop2_unusable_without_cu2() {
    let mut m = M::new();
    m.st(status::CU0);
    m.x(cop2(1, T0, 3, 0));
    assert_eq!(m.code(), cause::CPU);
    assert_eq!((m.ee.cop0[reg::CAUSE] >> 28) & 3, 2);
}

#[test]
fn bc0_tests_cpcond0() {
    for (rt, cond, target) in [
        (1u32, true, 20u32),
        (1, false, 8),
        (0, false, 20),
        (3, false, 8),
    ] {
        let mut m = M::new();
        m.bus.cpcond = cond;
        m.x(cop0(8, rt, 0, 4));
        if m.ee.in_delay {
            m.x(NOP);
        }
        assert_eq!(m.ee.pc, CODE + target, "rt {rt} cond {cond}");
    }
}

#[test]
fn sync_pref_cache() {
    let mut m = M::new();
    m.ee.cop0[reg::TAGLO] = 0x55;
    m.ee.cop0[reg::TAGHI] = 0x66;
    m.x(0x0F); // sync.l
    m.x(0x0F | 1 << 10); // sync.p
    m.x(im(0x33, 0, 0, 0)); // pref
    m.x(im(0x2F, 0, 0x1A, 0)); // cache DHIN: no effect
    assert_eq!(m.ee.cop0[reg::TAGLO], 0x55);
    m.x(im(0x2F, 0, 0x10, 0)); // DXLTG: an empty line
    assert_eq!(m.ee.cop0[reg::TAGLO], 0);
    assert_eq!(m.ee.cop0[reg::TAGHI], 0);
    assert_eq!(m.ee.pc, CODE + 20);
    // CACHE needs COP0.
    map(&mut m, 0, 0x0001_0000, 0x0001_0000);
    m.ee.jump(0x0001_0000);
    m.st(status::KSU_USER);
    m.x(im(0x2F, 0, 0x1A, 0));
    assert_eq!(m.code(), cause::CPU);
}

// ---------------------------------------------------------------- HLE

#[test]
fn hle_hook_replaces_the_instruction() {
    let mut m = M::new();
    m.set(31, sx(0x8000_5000));
    m.bus.hook = Some(Box::new(|cpu: &mut EeRegs| {
        if cpu.pc == CODE {
            cpu.set_gpr64(2, 42);
            let ra = cpu.gpr32(31);
            cpu.jump(ra);
            true
        } else {
            false
        }
    }));
    assert_eq!(m.x(addiu(V0, 0, 99)), HLE_CYCLES);
    assert_eq!(m.g(2), 42);
    assert_eq!(m.ee.pc, 0x8000_5000);
    m.x(addiu(T0, 0, 1)); // ordinary instructions still run
    assert_eq!(m.g(8), 1);
}

#[test]
fn hle_can_intercept_syscalls_at_the_vector() {
    let mut m = M::new();
    m.bus.hook = Some(Box::new(|cpu: &mut EeRegs| {
        let code = (cpu.cop0[reg::CAUSE] >> 2) & 31;
        if cpu.pc == VEC_BASE + VEC_COMMON && code == cause::SYS {
            cpu.set_gpr64(2, cpu.gpr64(3) * 2); // the "kernel call"
            cpu.cop0[reg::STATUS] &= !status::EXL;
            let epc = cpu.cop0[reg::EPC];
            cpu.jump(epc + 4);
            true
        } else {
            false
        }
    }));
    m.set(3, 21);
    m.x(SYSCALL);
    assert_eq!(m.ee.pc, VEC_BASE + VEC_COMMON);
    m.ee.step(&mut m.bus);
    assert_eq!(m.g(2), 42);
    assert_eq!(m.ee.pc, CODE + 4);
    assert_eq!(m.ee.cop0[reg::STATUS] & status::EXL, 0);
}

#[test]
fn hle_mode_changes_take_effect() {
    // The hook drops to user mode; the next kernel-only access faults.
    let mut m = M::new();
    map(&mut m, 0, 0x0001_0000, 0x0001_0000);
    m.bus.hook = Some(Box::new(|cpu: &mut EeRegs| {
        if cpu.pc == CODE {
            cpu.cop0[reg::STATUS] = status::KSU_USER;
            cpu.jump(0x0001_0000);
            true
        } else {
            false
        }
    }));
    m.x(NOP);
    m.set(9, sx(DATA));
    m.x(lw(T0, T1, 0));
    assert_eq!(m.code(), cause::ADEL);
}

// ---------------------------------------------------------------- run / state

fn loop_program(m: &mut M) {
    // t0 accumulates 100 + 99 + .. + 1, with a store and a 3-operand
    // multiply per round; the delay slot is an MMI op; then SYSCALL.
    let prog = [
        addiu(T0, 0, 0),
        addiu(T1, 0, 100),
        sp(0x2D, T0, T1, T0, 0), // daddu t0, t0, t1
        sp(0x18, T0, T1, T2, 0), // mult t2, t0, t1
        sw(T2, 16, 0),
        addiu(T1, T1, -1),
        im(0x05, T1, 0, -5),       // bne t1, zero, loop
        mmi(0x08, T0, T2, T3, 18), // pextlw (delay slot)
        SYSCALL,
    ];
    for (k, w) in prog.iter().enumerate() {
        m.bus.poke(phys(CODE) + 4 * k as u32, 4, *w as u128);
    }
    // The common vector spins in place.
    m.bus.poke(0x180, 4, im(0x04, 0, 0, -1) as u128);
    m.set(16, sx(DATA));
}

#[test]
fn run_spends_the_budget() {
    let mut m = M::new();
    loop_program(&mut m);
    let spent = m.ee.run(&mut m.bus, 50);
    assert!(spent >= 50);
    assert_eq!(m.ee.cycles, spent);
}

#[test]
fn two_machines_run_identically() {
    let mut a = M::new();
    let mut b = M::new();
    loop_program(&mut a);
    loop_program(&mut b);
    a.ee.run(&mut a.bus, 2000);
    b.ee.run(&mut b.bus, 2000);
    assert_eq!(a.ee.gpr, b.ee.gpr);
    assert_eq!(a.ee.cycles, b.ee.cycles);
    assert_eq!(a.ee.cop0, b.ee.cop0);
    assert_eq!(a.g(8), (1..=100u64).sum::<u64>());
    assert_eq!(a.code(), cause::SYS);
}

#[test]
fn savestate_round_trip_and_refusals() {
    let mut a = M::new();
    loop_program(&mut a);
    tlbwi(&mut a, 3, 0x6000, 0x7000_0000, 0x8000_0000 | V | D | G, G);
    a.ee.scratchpad[100] = 9;
    a.ee.run(&mut a.bus, 300);
    let mut w = aruan_snap::Writer::new();
    a.ee.save(&mut w);
    let mut b = M::new();
    b.bus.pages = a.bus.pages.clone();
    b.ee.load(&mut aruan_snap::Reader::new(&w.buf)).unwrap();
    assert_eq!(
        b.ee.translate(0x7000_0010),
        Some((0x10, true)),
        "tables rebuilt"
    );
    assert_eq!(b.ee.scratchpad[100], 9);
    a.ee.run(&mut a.bus, 2000);
    b.ee.run(&mut b.bus, 2000);
    assert_eq!(a.ee.gpr, b.ee.gpr);
    assert_eq!(a.ee.hi, b.ee.hi);
    assert_eq!(a.ee.lo, b.ee.lo);
    assert_eq!(a.ee.cop0, b.ee.cop0);
    assert_eq!(a.ee.cycles, b.ee.cycles);
    // Wrong magic, wrong version, truncated: refused, CPU unchanged.
    let pc = b.ee.pc;
    let mut bad = w.buf.clone();
    bad[0] ^= 1;
    assert!(b.ee.load(&mut aruan_snap::Reader::new(&bad)).is_err());
    let mut bad = w.buf.clone();
    bad[8] = 99;
    assert!(b.ee.load(&mut aruan_snap::Reader::new(&bad)).is_err());
    assert!(
        b.ee.load(&mut aruan_snap::Reader::new(&w.buf[..w.buf.len() / 2]))
            .is_err()
    );
    assert_eq!(b.ee.pc, pc);
}

// ---------------------------------------------------------------- disasm

#[test]
fn disassembly() {
    let cases: &[(u32, u32, &str)] = &[
        (0, 0, "nop"),
        (addiu(29, 29, -16), 0, "addiu sp, sp, -16"),
        (lw(T0, 29, 8), 0, "lw t0, 8(sp)"),
        (im(0x1E, 4, 5, 0x10), 0, "lq a1, 16(a0)"),
        (im(0x04, T0, T1, 3), 0x8000_0000, "beq t0, t1, 0x80000010"),
        (3 << 26 | 0x40, 0x8000_0000, "jal 0x80000100"),
        (sp(0x09, RA, 0, 31, 0), 0, "jalr ra"),
        (sp(0x18, T1, T2, T0, 0), 0, "mult t0, t1, t2"),
        (sp(0x18, T1, T2, 0, 0), 0, "mult t1, t2"),
        (mmi(0x30, 0, 0, T0, 2), 0, "pmfhl.slw t0"),
        (mmi(0x31, T1, 0, 0, 0), 0, "pmthl.lw t1"),
        (mmi1(16), 0, "padduw t0, t1, t2"),
        (mmi(0x34, 0, T2, T0, 3), 0, "psllh t0, t2, 3"),
        (mmi2(2), 0, "psllvw t0, t2, t1"),
        (cop2(1, T0, 3, 1), 0, "qmfc2.i t0, vf3"),
        (cop2(6, T0, 3, 0), 0, "ctc2.ni t0, vi3"),
        (im(0x36, 4, 7, 32), 0, "lqc2 vf7, 32(a0)"),
        (mfc0(T0, 12), 0, "mfc0 t0, Status"),
        (cop0(4, T0, 25, 0), 0, "mtps t0, 0"),
        (cop0(0, T0, 25, 3), 0, "mfpc t0, 1"),
        (fs(0x32, 2, 1, 0), 0, "c.eq.s $f1, $f2"),
        (fs(0x1C, 3, 2, 1), 0, "madd.s $f1, $f2, $f3"),
        (fs(0x04, 2, 0, 1), 0, "sqrt.s $f1, $f2"),
        (cop1(0, T0, 4), 0, "mfc1 t0, $f4"),
        (cop1(6, T0, 31), 0, "ctc1 t0, $fcr31"),
        (c0(0x18), 0, "eret"),
        (c0(0x38), 0, "ei"),
        (c0(0x02), 0, "tlbwi"),
        (ri(0x18, T0, 3), 0, "mtsab t0, 0x3"),
        (0x0F, 0, "sync.l"),
        (0x0F | 1 << 10, 0, "sync.p"),
        (im(0x2F, 4, 0x14, 0), 0, "cache 0x14, 0(a0)"),
        (SYSCALL, 0, "syscall"),
        (0x30 << 26, 0, ".word 0xc0000000"),
        (0x12 << 26 | 1 << 25 | 0x2FF, 0, "cop2 0x00002ff"),
        (im(0x0D, 0, T0, 0xFFFF), 0, "ori t0, zero, 0xffff"),
    ];
    for &(w, pc, want) in cases {
        assert_eq!(disasm(w, pc), want, "{w:08x}");
    }
}

#[test]
fn every_op_disassembles_with_its_name() {
    // Sweep the main opcode, SPECIAL, REGIMM and MMI spaces: every word
    // decodes and disassembles; the text starts with the mnemonic.
    let mut words = Vec::new();
    for op in 0..64u32 {
        words.push(op << 26 | 0x0123_4567);
    }
    for f in 0..64u32 {
        words.push(sp(f, 1, 2, 3, 4));
        words.push(mmi(f, 1, 2, 3, 4));
    }
    for rt in 0..32u32 {
        words.push(ri(rt, 1, 4));
    }
    for w in words {
        let i = decode(w);
        let text = disasm(w, 0x8000_0000);
        if i.op == Op::Invalid {
            assert!(text.starts_with(".word"), "{w:08x}: {text}");
        } else if !matches!(i.op, Op::Mfc0 | Op::Mtc0 | Op::Sync) && w != 0 {
            assert!(text.starts_with(i.op.name()), "{w:08x}: {text}");
        }
    }
}
