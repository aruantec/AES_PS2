//! Kernel tests: small EE programs (hand-assembled, packed into ELF
//! files) booted with `Ps2::load_elf` / `Ps2::load` on the HLE kernel and
//! IOP. The helpers here are shared with the IOP HLE tests.

use super::*;
use crate::Ps2;

#[test]
fn debugger_install_is_confined_to_the_known_us_call_site() {
    let mut p = Ps2::new();
    let mut k = Kernel::new();
    let sp = 0x01ff_ff40;
    p.ee.set_gpr32(29, sp);
    p.ee.set_gpr32(31, 0x0046_3038);
    p.ee.set_gpr32(4, 13);
    p.ee.set_gpr32(5, 0x8046_2f60);
    Kernel::wr32(&mut Game { bus: &mut p.bus, spr: &mut p.ee.scratchpad[..] }, sp, 0x0029_7da8);
    k.boot_args = vec![r"cdrom0:\OTHER.ELF;1".into()];
    k.syscall(14, &mut p.ee.r, &mut Game { bus: &mut p.bus, spr: &mut p.ee.scratchpad[..] });
    assert_eq!(p.ee.gpr32(29), sp);
    assert_eq!(p.ee.gpr32(2), 0);
    k.boot_args[0] = r"cdrom0:\SLUS_200.24;1".into();
    p.ee.set_gpr32(31, 0x0046_3040);
    k.syscall(14, &mut p.ee.r, &mut Game { bus: &mut p.bus, spr: &mut p.ee.scratchpad[..] });
    assert_eq!(p.ee.gpr32(29), sp);
    p.ee.set_gpr32(31, 0x0046_3038);
    k.syscall(14, &mut p.ee.r, &mut Game { bus: &mut p.bus, spr: &mut p.ee.scratchpad[..] });
    assert_eq!(p.ee.gpr32(29), sp + 16);
    assert_eq!(p.ee.gpr32(2), 1);
    assert_eq!(p.ee.pc, 0x0029_7da8);
}

#[test]
fn debugger_install_matches_relocated_pal_calls_only_with_a_valid_frame() {
    let mut p = Ps2::new();
    let mut k = Kernel::new();
    let sp = 0x01ff_ff40;
    p.ee.set_gpr32(4, 13);
    p.ee.set_gpr32(5, 0x8047_1f60);
    for id in ["SLES_507.71", "sles_507.72", "SLES_508.15", "SLES_507.73", "SLUS_200.24"] {
        k.boot_args = vec![format!(r"cdrom0:\{id};1")];
        for (ra, caller, valid) in [
            (0x471f88, 0x2a8000, false),
            (0x472038, 0x2a8001, false),
            (0x472038, 0x80001000, false),
            (0x472038, 0x2a8000, id != "SLES_507.73" && id != "SLUS_200.24"),
        ] {
            p.ee.set_gpr32(29, sp);
            p.ee.set_gpr32(31, ra);
            Kernel::wr32(&mut Game { bus: &mut p.bus, spr: &mut p.ee.scratchpad[..] }, sp, caller);
            k.syscall(14, &mut p.ee.r, &mut Game { bus: &mut p.bus, spr: &mut p.ee.scratchpad[..] });
            assert_eq!(p.ee.gpr32(29), if valid { sp + 16 } else { sp }, "{id}");
            if valid {
                assert_eq!(p.ee.gpr32(2), 1);
                assert_eq!(p.ee.gpr32(31), caller);
                assert_eq!(p.ee.pc, caller);
            }
        }
    }
}

// ---- EE assembler -----------------------------------------------------------

pub(crate) const V0: u32 = 2;
pub(crate) const V1: u32 = 3;
pub(crate) const A0: u32 = 4;
pub(crate) const A1: u32 = 5;
pub(crate) const A2: u32 = 6;
pub(crate) const A3: u32 = 7;
pub(crate) const T0: u32 = 8;
pub(crate) const T1: u32 = 9;
pub(crate) const T2: u32 = 10;
pub(crate) const S0: u32 = 16;
pub(crate) const S1: u32 = 17;
pub(crate) const S2: u32 = 18;
pub(crate) const S3: u32 = 19;
pub(crate) const RA: u32 = 31;

pub(crate) struct Asm {
    pub code: Vec<u32>,
}

impl Asm {
    pub fn new() -> Self {
        Asm { code: Vec::new() }
    }
    pub fn i(&mut self, op: u32, rs: u32, rt: u32, imm: i32) {
        self.code
            .push(op << 26 | rs << 21 | rt << 16 | (imm as u32 & 0xFFFF));
    }
    pub fn r(&mut self, rs: u32, rt: u32, rd: u32, sa: u32, funct: u32) {
        self.code
            .push(rs << 21 | rt << 16 | rd << 11 | sa << 6 | funct);
    }
    pub fn li(&mut self, rt: u32, v: u32) {
        self.i(0x0F, 0, rt, (v >> 16) as i32);
        self.i(0x0D, rt, rt, (v & 0xFFFF) as i32);
    }
    pub fn mov(&mut self, rd: u32, rs: u32) {
        self.r(rs, 0, rd, 0, 0x21);
    }
    pub fn sw(&mut self, rt: u32, base: u32, off: i32) {
        self.i(0x2B, base, rt, off);
    }
    pub fn lw(&mut self, rt: u32, base: u32, off: i32) {
        self.i(0x23, base, rt, off);
    }
    pub fn lq(&mut self, rt: u32, base: u32, off: i32) {
        self.i(0x1E, base, rt, off);
    }
    pub fn sq(&mut self, rt: u32, base: u32, off: i32) {
        self.i(0x1F, base, rt, off);
    }
    pub fn addiu(&mut self, rt: u32, rs: u32, imm: i32) {
        self.i(0x09, rs, rt, imm);
    }
    pub fn here(&self) -> usize {
        self.code.len()
    }
    /// Branch (BEQ 4 / BNE 5) to instruction index `to`, NOP delay slot.
    pub fn br(&mut self, op: u32, rs: u32, rt: u32, to: usize) {
        let off = to as i32 - (self.here() as i32 + 1);
        self.i(op, rs, rt, off);
        self.code.push(0);
    }
    /// `b .`
    pub fn spin(&mut self) {
        let h = self.here();
        self.br(4, 0, 0, h);
    }
    pub fn jr(&mut self, rs: u32) {
        self.r(rs, 0, 0, 0, 8);
        self.code.push(0);
    }
    pub fn sys(&mut self, n: i32) {
        self.li(V1, n as u32);
        self.code.push(0xC);
    }
    /// Appends register `v` to the log at [`LOG`] (count at +0, entries
    /// from +4). Uses t0-t2.
    pub fn log(&mut self, v: u32) {
        self.li(T0, LOG);
        self.lw(T1, T0, 0);
        self.r(0, T1, T2, 2, 0); // sll t2, t1, 2
        self.r(T2, T0, T2, 0, 0x21); // addu t2, t2, t0
        self.sw(v, T2, 4);
        self.addiu(T1, T1, 1);
        self.sw(T1, T0, 0);
    }
    pub fn log_imm(&mut self, v: u32) {
        self.li(S3, v);
        self.log(S3);
    }
    pub fn bytes(&self) -> Vec<u8> {
        self.code.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
}

pub(crate) const BASE: u32 = 0x0010_0000;
pub(crate) const LOG: u32 = 0x0020_0000;
pub(crate) const PARAM: u32 = 0x0021_0000;
pub(crate) const STACKS: u32 = 0x0030_0000;

/// An executable: one PT_LOAD segment from [`BASE`] holding the routines
/// at their addresses (+ `bss` zero bytes), entry = the first one.
pub(crate) fn elf(parts: &[(u32, &Asm)], bss: u32) -> Vec<u8> {
    let end = parts
        .iter()
        .map(|(a, p)| a + 4 * p.code.len() as u32)
        .max()
        .unwrap();
    let mut img = vec![0u8; (end - BASE) as usize];
    for (a, p) in parts {
        let o = (a - BASE) as usize;
        let b = p.bytes();
        img[o..o + b.len()].copy_from_slice(&b);
    }
    let mut f = vec![0u8; 0x100];
    f[..4].copy_from_slice(b"\x7FELF");
    f[4] = 1;
    f[5] = 1;
    f[6] = 1;
    f[16..18].copy_from_slice(&2u16.to_le_bytes());
    f[18..20].copy_from_slice(&8u16.to_le_bytes());
    f[20..24].copy_from_slice(&1u32.to_le_bytes());
    f[24..28].copy_from_slice(&parts[0].0.to_le_bytes());
    f[28..32].copy_from_slice(&52u32.to_le_bytes());
    f[40..42].copy_from_slice(&52u16.to_le_bytes());
    f[42..44].copy_from_slice(&32u16.to_le_bytes());
    f[44..46].copy_from_slice(&1u16.to_le_bytes());
    let ph = [
        1u32,
        0x100,
        BASE,
        BASE,
        img.len() as u32,
        img.len() as u32 + bss,
        7,
        16,
    ];
    for (i, v) in ph.iter().enumerate() {
        f[52 + 4 * i..56 + 4 * i].copy_from_slice(&v.to_le_bytes());
    }
    f.extend(img);
    f
}

// ---- synthetic disc -------------------------------------------------------------

fn dir_record(name: &[u8], lba: u32, size: u32, dir: bool) -> Vec<u8> {
    let mut len = 33 + name.len();
    if len % 2 == 1 {
        len += 1;
    }
    let mut r = vec![0u8; len];
    r[0] = len as u8;
    r[2..6].copy_from_slice(&lba.to_le_bytes());
    r[6..10].copy_from_slice(&lba.to_be_bytes());
    r[10..14].copy_from_slice(&size.to_le_bytes());
    r[14..18].copy_from_slice(&size.to_be_bytes());
    r[25] = if dir { 2 } else { 0 };
    r[32] = name.len() as u8;
    r[33..].iter_mut().zip(name).for_each(|(d, s)| *d = *s);
    r
}

/// A temporary 2048-byte-sector ISO 9660 image with the given root files
/// (each from its own sector, LBA 24 on); removed on drop.
pub(crate) struct TempIso {
    pub path: std::path::PathBuf,
    /// (name, first LBA) of every file.
    pub lbas: Vec<(String, u32)>,
}

impl Drop for TempIso {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

pub(crate) fn temp_iso(tag: &str, files: &[(&str, Vec<u8>)]) -> TempIso {
    let mut lba = 24u32;
    let mut place = Vec::new();
    for (n, d) in files {
        place.push((n.to_string(), lba, d.len() as u32));
        lba += (d.len() as u32).div_ceil(2048).max(1);
    }
    let sectors = lba + 8;
    let mut img = vec![0u8; sectors as usize * 2048];
    let mut pvd = vec![0u8; 2048];
    pvd[0] = 1;
    pvd[1..6].copy_from_slice(b"CD001");
    pvd[6] = 1;
    pvd[80..84].copy_from_slice(&sectors.to_le_bytes());
    pvd[84..88].copy_from_slice(&sectors.to_be_bytes());
    pvd[156..190].copy_from_slice(&dir_record(&[0], 20, 2048, true)[..34]);
    img[16 * 2048..17 * 2048].copy_from_slice(&pvd);
    img[17 * 2048..17 * 2048 + 7].copy_from_slice(b"\xFFCD001\x01");
    let mut root = Vec::new();
    root.extend(dir_record(&[0], 20, 2048, true));
    root.extend(dir_record(&[1], 20, 2048, true));
    for (n, l, s) in &place {
        root.extend(dir_record(format!("{n};1").as_bytes(), *l, *s, false));
    }
    img[20 * 2048..20 * 2048 + root.len()].copy_from_slice(&root);
    for ((_, d), (_, l, _)) in files.iter().zip(&place) {
        let o = *l as usize * 2048;
        img[o..o + d.len()].copy_from_slice(d);
    }
    let path = std::env::temp_dir().join(format!("aruanps2-{}-{tag}.iso", std::process::id()));
    std::fs::write(&path, &img).unwrap();
    TempIso {
        path,
        lbas: place.into_iter().map(|(n, l, _)| (n, l)).collect(),
    }
}

// ---- helpers ---------------------------------------------------------------

pub(crate) fn rd(p: &Ps2, a: u32) -> u32 {
    u32::from_le_bytes(p.bus.ram[a as usize..a as usize + 4].try_into().unwrap())
}

pub(crate) fn wr(p: &mut Ps2, a: u32, v: u32) {
    p.bus.ram[a as usize..a as usize + 4].copy_from_slice(&v.to_le_bytes());
}

pub(crate) fn log_of(p: &Ps2) -> Vec<u32> {
    let n = rd(p, LOG).min(64);
    (0..n).map(|i| rd(p, LOG + 4 + 4 * i)).collect()
}

pub(crate) fn halted(p: &Ps2) -> bool {
    p.debug_report().contains("HALTED")
}

/// CreateThread parameters at `at`: function, stack (4 KiB), priority.
fn thread_param(a: &mut Asm, at: u32, func: u32, stack: u32, prio: u32) {
    a.li(T0, at);
    a.sw(0, T0, 0);
    a.li(T1, func);
    a.sw(T1, T0, 4);
    a.li(T1, stack);
    a.sw(T1, T0, 8);
    a.li(T1, 0x1000);
    a.sw(T1, T0, 12);
    a.sw(0, T0, 16);
    a.li(T1, prio);
    a.sw(T1, T0, 20);
    a.sw(T1, T0, 24);
}

/// A thread function: logs its argument, returns (= ExitThread).
fn log_arg_fn() -> Asm {
    let mut f = Asm::new();
    f.log(A0);
    f.jr(RA);
    f
}

// ---- tests ------------------------------------------------------------------

#[test]
fn threads_run_in_priority_order() {
    let f = log_arg_fn();
    let fa = BASE + 0x1000;
    let mut m = Asm::new();
    thread_param(&mut m, PARAM, fa, STACKS, 10);
    m.li(A0, PARAM);
    m.sys(0x20);
    m.mov(S0, V0);
    thread_param(&mut m, PARAM, fa, STACKS + 0x1000, 5);
    m.li(A0, PARAM);
    m.sys(0x20);
    m.mov(S1, V0);
    m.mov(A0, S0);
    m.li(A1, 0xA);
    m.sys(0x22);
    m.mov(A0, S1);
    m.li(A1, 0xB);
    m.sys(0x22);
    // Main (priority 0) keeps running until it lowers itself.
    m.log_imm(0xC);
    m.li(A0, 0);
    m.li(A1, 20);
    m.sys(0x29);
    m.log_imm(0xD);
    m.spin();
    let mut p = Ps2::load_elf(&elf(&[(BASE, &m), (fa, &f)], 0)).unwrap();
    p.run_frame();
    assert!(!halted(&p), "{}", p.debug_report());
    assert_eq!(log_of(&p), vec![0xC, 0xB, 0xA, 0xD]);
}

#[test]
fn kernel_calls_use_the_ee_clock_once_and_respect_user_handlers() {
    let mut bus = Bus::new();
    let mut kernel = Kernel::new();
    kernel.semas[1] = Some(Sema { count: 1, max: 1, ..Default::default() });
    bus.hle = Some(Box::new(kernel));
    let mut ee = Ee::new();
    let call = |ee: &mut Ee, bus: &mut Bus, num: i32, id: u32, cost: u32| {
        ee.jump(K_VEC_COMMON);
        ee.set_gpr32(3, num as u32);
        ee.set_gpr32(4, id);
        ee.cop0[reg::EPC] = BASE;
        ee.cop0[reg::CAUSE] = cause::SYS << 2;
        ee.cop0[reg::STATUS] = STATUS_GAME | status::EXL;
        ee.cop0[reg::COUNT] = u32::MAX - 64;
        ee.cop0[reg::COMPARE] = 4;
        let before = ee.cycles;
        assert_eq!(ee.step(bus), cost, "call {num:#x}");
        assert_eq!(ee.cycles - before, cost as u64);
        assert_eq!(ee.cop0[reg::COUNT], (u32::MAX - 64).wrapping_add(cost));
        assert_eq!(ee.cop0[reg::CAUSE] & cause::IP7 != 0, cost >= 69);
        ee.gpr32(2) as i32
    };
    assert_eq!(call(&mut ee, &mut bus, 0x44, 1, 129), 1);
    assert_eq!(call(&mut ee, &mut bus, -0x46, 1, 129), -1);
    assert_eq!(call(&mut ee, &mut bus, 0x42, 1, 129), 1);
    assert_eq!(call(&mut ee, &mut bus, 0x45, 1, 129), 1);
    assert_eq!(call(&mut ee, &mut bus, 0x45, 1, 129), -1);
    assert_eq!(call(&mut ee, &mut bus, -0x43, 1, 129), 1);
    assert_eq!(call(&mut ee, &mut bus, 0x44, 99999, 129), -1);
    // Every call takes time, also one that only asks: Virtua Fighter 4
    // polls ReferSemaStatus in a loop until the next interrupt.
    assert_eq!(call(&mut ee, &mut bus, 0x47, 99999, 129), -1);
    // Uncached destination crossing a page, queried twice without consuming.
    ee.set_gpr32(5, 0x2001_0ff8);
    for num in [0x47, -0x48] {
        assert_eq!(call(&mut ee, &mut bus, num, 1, 129), 1);
        assert_eq!(std::array::from_fn(|i| bus.read32(0x10ff8 + 4 * i as u32)), [1, 1, 0, 0, 0, 0]);
    }
    bus.write32(K_SYSTAB + 4 * 0x47, BASE + 0x100);
    call(&mut ee, &mut bus, 0x47, 1, 1);
    assert_eq!(ee.pc, BASE + 0x100);
    assert_eq!(call(&mut ee, &mut bus, 0x01, 1, 129), 0);
    bus.write32(K_SYSTAB + 4 * 0x44, BASE + 0x100);
    call(&mut ee, &mut bus, 0x44, 1, 1);
    assert_eq!(ee.pc, BASE + 0x100);
}

#[test]
fn only_a_saved_scratchpad_gif_timeout_resumes_the_stopped_thread() {
    use crate::dmac::*;
    use crate::machine::gif::PATH2_QUEUE_QW;
    for (v, delay) in [(0, false), (0x400, true), (0x400, false)] {
        let mut p = Ps2::new();
        let mut k = Kernel::new();
        k.start_main(&mut p.ee, 0x100000, 0, Vec::new());
        p.ee.cop0[reg::EPC] = 0x100080;
        p.ee.cop0[reg::CAUSE] = cause::BP << 2;
        k.exception(&mut p.ee.r, &mut Game { bus: &mut p.bus, spr: &mut p.ee.scratchpad[..] });
        p.set_hle(Box::new(k));
        let b = &mut p.bus;
        b.dmac.write(D_CTRL, CTRL_DMAE);
        b.dmac.write(CH_BASE[CH_GIF] + MADR, 0x8000_0060);
        b.dmac.write(CH_BASE[CH_VIF1] + QWC, 8);
        b.dmac.write(CH_BASE[CH_VIF1] + CHCR, CHCR_DIR | CHCR_STR | CHCR_TTE | MOD_CHAIN << 2);
        b.vif1.code = 0x5000_0005;
        let direct = [0x800F, 0x1000_0000, 0xE, 0];
        b.gif.p3.push_back([0x780, v, 0, 0]);
        b.gif.p3.push_slice(&[[0; 4]; 11]);
        b.gif.service(&mut b.gs);
        b.gif.p2.push_back(direct);
        b.gif.p2.push_slice(&[[0; 4]; PATH2_QUEUE_QW - 1]);
        if delay { p.ee.cop0[reg::CAUSE] |= cause::BD; }
        let saved = p.save_state();
        p.load_state(&saved).unwrap();
        assert_eq!(p.bus.gif.p2.as_slice()[0], direct);
        assert!(p.bus.dmac.ch[CH_VIF1].running());
        if v == 0 || delay {
            assert_eq!(p.ee.pc, K_HALT);
            assert_eq!(p.bus.gif.owner, 3);
        } else {
            assert_eq!(p.ee.pc, 0x100084);
            assert_eq!(p.bus.gif.owner, 0);
            assert_eq!(p.ee.cop0[reg::STATUS], STATUS_GAME);
        }
    }
}

#[test]
fn ee_surplus_signals_are_consumed_by_separate_waits() {
    let mut k = Kernel::new();
    let mut bus = Bus::new();
    let mut cpu = Ee::new();
    k.semas[4] = Some(Sema { count: 0, max: 1, ..Default::default() });
    cpu.set_gpr32(4, 4);
    for num in [0x42, -0x43] {
        k.syscall(num, &mut cpu, &mut Game { bus: &mut bus, spr: &mut [0; 16384] });
    }
    let s = k.semas[4].as_ref().unwrap();
    assert_eq!((s.count, s.max), (2, 1));
    for num in [0x44, 0x44] {
        k.syscall(num, &mut cpu, &mut Game { bus: &mut bus, spr: &mut [0; 16384] });
        assert_eq!(cpu.gpr32(2), 4);
    }
    k.syscall(0x45, &mut cpu, &mut Game { bus: &mut bus, spr: &mut [0; 16384] });
    assert_eq!(cpu.gpr32(2), u32::MAX);
}

#[test]
fn semaphores_block_and_wake_with_preemption() {
    // Thread T (priority 10): log 2, SignalSema, log 4, exit.
    let mut t = Asm::new();
    t.mov(S0, A0);
    t.log_imm(2);
    t.mov(A0, S0);
    t.sys(0x42);
    t.log_imm(4);
    t.jr(RA);
    let ta = BASE + 0x1000;
    let mut m = Asm::new();
    m.li(T0, PARAM + 0x100);
    m.sw(0, T0, 0); // count
    m.li(T1, 1);
    m.sw(T1, T0, 4); // max
    m.sw(0, T0, 8); // init 0
    m.li(A0, PARAM + 0x100);
    m.sys(0x40);
    m.mov(S2, V0);
    thread_param(&mut m, PARAM, ta, STACKS, 10);
    m.li(A0, PARAM);
    m.sys(0x20);
    m.mov(A0, V0);
    m.mov(A1, S2);
    m.sys(0x22);
    m.log_imm(1);
    m.mov(A0, S2);
    m.sys(0x44); // blocks: T runs
    m.mov(S1, V0);
    m.log(S1); // WaitSema returns the id
    m.sys(0x32); // SleepThread: T finishes
    m.log_imm(5);
    m.spin();
    let mut p = Ps2::load_elf(&elf(&[(BASE, &m), (ta, &t)], 0)).unwrap();
    p.run_frame();
    let l = log_of(&p);
    // 1; T logs 2 and signals; main (priority 0) preempts at once and
    // logs the sema id; main sleeps, T logs 4 and exits; 5 never comes.
    assert_eq!(l.len(), 4, "{l:X?}");
    assert_eq!([l[0], l[1], l[3]], [1, 2, 4]);
    assert!(l[2] >= 1, "WaitSema returned {}", l[2] as i32);
}

/// What the thread services answer, as measured on a console BIOS with the
/// same calls. Regression (Devil May Cry 2): with 0 for a successful
/// ResumeThread the movie player never woke its decoder.
#[test]
fn thread_services_answer_like_the_console() {
    // T stores its argument, then every result of SleepThread.
    let mut t = Asm::new();
    t.log(A0);
    for _ in 0..4 {
        t.sys(0x32);
        t.mov(S3, V0);
        t.log(S3);
    }
    t.jr(RA);
    let ta = BASE + 0x2000;
    let mut m = Asm::new();
    m.li(A0, 0);
    m.li(A1, 5);
    m.sys(0x29);
    m.sys(0x2F);
    m.mov(S3, V0);
    m.log(S3);
    thread_param(&mut m, PARAM, ta, STACKS, 40);
    m.li(A0, PARAM);
    m.sys(0x20);
    m.mov(S2, V0);
    m.log(S2);
    // (service; thread: 0 = T, 1 = own, 2 = id 0, 3 = id 300; argument;
    // result; what T logs before that result is).
    const TID: i32 = 1000;
    const ME: i32 = 1001;
    let calls: &[(u32, u32, u32, i32, &[i32])] = &[
        (0x39, 0, 0, -1, &[]),
        (0x37, 0, 0, -1, &[]),
        (0x33, 0, 0, -1, &[]),
        (0x35, 0, 0, 0, &[]),
        (0x2D, 0, 0, TID, &[]),
        (0x25, 0, 0, -1, &[]),
        (0x29, 0, 41, -1, &[]),
        (0x22, 0, 7, TID, &[]),
        (0x22, 0, 7, -1, &[]),
        (0x37, 0, 0, TID, &[]),
        (0x37, 0, 0, -1, &[]),
        (0x39, 0, 0, TID, &[]),
        (0x39, 0, 0, -1, &[]),
        (0x33, 0, 0, TID, &[]),
        (0x35, 0, 0, 1, &[]),
        (0x35, 0, 0, 0, &[]),
        (0x29, 0, 2, 40, &[7]),
        (0x39, 0, 0, -1, &[]),
        (0x37, 0, 0, TID, &[]),
        (0x33, 0, 0, TID, &[]),
        (0x39, 0, 0, TID, &[TID]),
        (0x33, 0, 0, TID, &[TID]),
        (0x2D, 0, 0, TID, &[-1]),
        (0x21, 0, 0, -1, &[]),
        (0x25, 0, 0, TID, &[]),
        (0x25, 0, 0, -1, &[]),
        (0x22, 0, 9, TID, &[]), // back at its first priority, 40
        (0x25, 0, 0, TID, &[]),
        (0x21, 0, 0, TID, &[]),
        (0x21, 0, 0, -1, &[]),
        (0x30, 0, 0, 0, &[]),
        (0x22, 0, 0, -1, &[]),
        (0x35, 0, 0, 0, &[]),
        (0x2D, 0, 0, -1, &[]),
        (0x30, 3, 0, -1, &[]),
        (0x35, 3, 0, -1, &[]),
        (0x33, 1, 0, -1, &[]),
        (0x34, 1, 0, -1, &[]),
        (0x33, 2, 0, -1, &[]),
        (0x37, 1, 0, ME, &[]),
        (0x37, 2, 0, -1, &[]),
        (0x39, 1, 0, ME, &[]),
        (0x25, 1, 0, -1, &[]),
        (0x2D, 1, 0, ME, &[]),
        (0x29, 1, 128, -1, &[]),
        (0x29, 2, 6, 5, &[]),
    ];
    for &(n, who, arg, ..) in calls {
        match who {
            0 => m.mov(A0, S2),
            1 => m.mov(A0, S3),
            2 => m.li(A0, 0),
            _ => m.li(A0, 300),
        }
        m.li(A1, arg);
        m.sys(n as i32);
        m.mov(S1, V0);
        m.log(S1);
    }
    for prio in [6, 200] {
        m.li(A0, prio);
        m.sys(0x2B);
        m.mov(S1, V0);
        m.log(S1);
    }
    m.spin();
    let mut p = Ps2::load_elf(&elf(&[(BASE, &m), (ta, &t)], 0)).unwrap();
    p.run_frame();
    assert!(!halted(&p), "{}", p.debug_report());
    let l = log_of(&p);
    let mut want = vec![l[0] as i32, l[1] as i32];
    let id = |v: i32| match v { TID => l[1] as i32, ME => l[0] as i32, v => v };
    for (.., result, before) in calls {
        want.extend(before.iter().map(|&v| id(v)));
        want.push(id(*result));
    }
    want.extend([6, -1]);
    assert_eq!(l.iter().map(|&v| v as i32).collect::<Vec<_>>(), want);
}

#[test]
fn full_128_bit_context_survives_a_thread_switch() {
    const VAL: u32 = 0x0022_0000;
    const OTHER: u32 = 0x0022_0010;
    const OUT: u32 = 0x0022_0020;
    let mut t = Asm::new();
    t.li(T0, OTHER);
    t.lq(S3, T0, 0);
    t.sys(0x42); // SignalSema(a0)
    t.jr(RA);
    let ta = BASE + 0x1000;
    let mut m = Asm::new();
    m.li(T0, PARAM + 0x100);
    m.sw(0, T0, 8);
    m.li(T1, 1);
    m.sw(T1, T0, 4);
    m.li(A0, PARAM + 0x100);
    m.sys(0x40);
    m.mov(S2, V0);
    thread_param(&mut m, PARAM, ta, STACKS, 10);
    m.li(A0, PARAM);
    m.sys(0x20);
    m.mov(A0, V0);
    m.mov(A1, S2);
    m.sys(0x22);
    m.li(T0, VAL);
    m.lq(S3, T0, 0);
    m.mov(A0, S2);
    m.sys(0x44);
    m.li(T0, OUT);
    m.sq(S3, T0, 0);
    m.spin();
    let mut p = Ps2::load_elf(&elf(&[(BASE, &m), (ta, &t)], 0)).unwrap();
    let val = 0x1111_2222_3333_4444_5555_6666_7777_8888u128;
    for (a, v) in [(VAL, val), (OTHER, 0xDEADu128)] {
        p.bus.ram[a as usize..a as usize + 16].copy_from_slice(&v.to_le_bytes());
    }
    p.run_frame();
    let out = u128::from_le_bytes(
        p.bus.ram[OUT as usize..OUT as usize + 16]
            .try_into()
            .unwrap(),
    );
    assert_eq!(out, val);
}

/// Handler: counts calls at `at`, keeps its cause / argument.
fn counting_handler(at: u32) -> Asm {
    let mut h = Asm::new();
    h.li(T0, at);
    h.lw(T1, T0, 0);
    h.addiu(T1, T1, 1);
    h.sw(T1, T0, 0);
    h.sw(A0, T0, 4);
    h.sw(A1, T0, 8);
    h.li(V0, 0);
    h.jr(RA);
    h
}

#[test]
fn temporary_vblank_callback_returns_delivery_to_existing_client() {
    let mut m = Asm::new();
    for _ in 0..2 {
        m.li(A0, 2);
        m.li(A1, BASE + 0x1000);
        m.li(A2, 0);
        m.sys(0x10);
        m.mov(S0, V0);
        m.sys(0x14);
    }
    m.sys(0x15);
    m.mov(A1, S0);
    m.sys(0x11);
    m.log(V0);
    m.sys(0x14);
    m.log(V0);
    m.spin();
    let mut p = Ps2::load_elf(&elf(&[(BASE, &m)], 0)).unwrap();
    p.run_cycles(10_000);
    assert_eq!(log_of(&p), vec![0, 0], "remaining callback already enabled");
}

#[test]
fn a_sif_packet_is_taken_when_the_game_sends_it() {
    // Cold Fear refills its packet buffer right after sceSifSetDma.
    let mut bus = Bus::new();
    let mut k = Kernel::new();
    let send = |k: &mut Kernel, bus: &mut Bus, value: u32, size: u32| {
        bus.write32(0x10_0010, value);
        for (i, v) in [0x10_0010, 0x1000, size, 0].into_iter().enumerate() {
            bus.write32(0x10_1000 + 4 * i as u32, v);
        }
        assert_ne!(k.sif_set_dma(&mut Game { bus, spr: &mut [0; 16384] }, 0x10_1000, 1), 0);
    };
    send(&mut k, &mut bus, 1, 0x60);
    send(&mut k, &mut bus, 2, 0x60);
    bus.write32(0x10_0010, 3);
    let first = bus.read32(K_SIF1_RING + 4);
    assert_eq!(bus.read32(first), 1, "the running list");
    let second = k.sif_queue[0].items[0][0];
    assert_eq!(bus.read32(second), 2, "the list behind it");
    // Larger data stays where it is.
    send(&mut k, &mut bus, 4, 0x90);
    assert_eq!(k.sif_queue[1].items[0][0], 0x10_0010);
}

#[test]
fn a_waiting_sif_block_keeps_the_channel_stopped() {
    // The IOP's next packet lands on the same command buffer: the channel
    // may only take it once the last one has been seen.
    let cr = dmac::CH_BASE[dmac::CH_SIF0] + dmac::CHCR;
    for waiting in [false, true] {
        let mut bus = Bus::new();
        let mut k = Kernel::new();
        let mut ee = Ee::new();
        k.irq = Some(Irq { ch5_restart: true, ..Default::default() });
        bus.dmac.stat = (waiting as u32) << dmac::CH_SIF0;
        k.next_call(&mut ee, &mut bus);
        assert_eq!(bus.hw_read32(cr) & dmac::CHCR_STR != 0, !waiting);
    }
}

#[test]
fn a_handler_stack_is_plain_memory_to_the_dmac() {
    // Cold Fear writes its V-blank handler's stack pointer to D2_MADR.
    let mut h = Asm::new();
    h.log(29); // sp
    h.li(V0, 0);
    h.jr(RA);
    let ha = BASE + 0x1000;
    let mut m = Asm::new();
    m.li(A0, 2);
    m.li(A1, ha);
    m.li(A2, 0);
    m.li(A3, 0);
    m.sys(0x10);
    m.li(A0, 2);
    m.sys(0x14);
    m.spin();
    let mut p = Ps2::load_elf(&elf(&[(BASE, &m), (ha, &h)], 0)).unwrap();
    p.run_frame();
    p.run_cycles(10_000);
    let sp = log_of(&p);
    assert_eq!(sp, vec![K_INT_STACK]);
    assert!(sp[0] < BASE && sp[0] & 15 == 0);
}

#[test]
fn intc_handlers_run_on_the_ee_for_every_vblank() {
    const CNT: u32 = 0x0023_0000;
    let h = counting_handler(CNT);
    let ha = BASE + 0x1000;
    let mut m = Asm::new();
    m.li(A0, 2); // INTC_VBLANK_S
    m.li(A1, ha);
    m.li(A2, 0);
    m.li(A3, 0x55);
    m.sys(0x10);
    m.li(A0, 2);
    m.sys(0x14);
    m.mov(S0, V0);
    m.log(S0);
    m.spin();
    let mut p = Ps2::load_elf(&elf(&[(BASE, &m), (ha, &h)], 0)).unwrap();
    for _ in 0..3 {
        p.run_frame();
    }
    // The handler of the third VBON runs right after run_frame returns.
    p.run_cycles(10_000);
    assert_eq!(log_of(&p), vec![1], "_EnableIntc reports a change");
    assert_eq!(rd(&p, CNT), 3);
    assert_eq!(rd(&p, CNT + 4), 2);
    assert_eq!(rd(&p, CNT + 8), 0x55);
    assert_eq!(p.bus.intc.events & (1 << 2), 0, "the kernel took VBON");
    assert_ne!(
        p.bus.intc.stat & (1 << 2),
        0,
        "I_STAT is left to the game"
    );
}

#[test]
fn a_game_can_poll_vbon_while_its_vbon_handler_runs() {
    // Measured (Silent Hill 2, Cold Fear): with a VBON handler installed
    // and interrupts on, the game clears VBON in I_STAT and polls it.
    const CNT: u32 = 0x0023_0000;
    let h = counting_handler(CNT);
    let ha = BASE + 0x1000;
    let mut m = Asm::new();
    m.li(A0, 2);
    m.li(A1, ha);
    m.li(A2, 0);
    m.li(A3, 0);
    m.sys(0x10);
    m.li(A0, 2);
    m.sys(0x14);
    m.li(T0, 0xB000_F000);
    m.li(T1, 4);
    m.sw(T1, T0, 0); // clear VBON
    let top = m.here();
    m.lw(T2, T0, 0);
    m.i(0x0C, T2, T2, 4); // andi t2, t2, 4
    m.br(4, T2, 0, top); // beq t2, zero, top
    m.log_imm(0x77);
    m.spin();
    let mut p = Ps2::load_elf(&elf(&[(BASE, &m), (ha, &h)], 0)).unwrap();
    p.run_frame();
    p.run_frame();
    p.run_cycles(10_000);
    assert!(!halted(&p), "{}", p.debug_report());
    assert_eq!(log_of(&p), vec![0x77], "the poll saw VBON");
    assert!(rd(&p, CNT) >= 1, "and the handler ran");
}

#[test]
fn alarm_wakes_a_sleeping_thread() {
    // Callback: logs its alarm id, iWakeupThread(1), returns.
    let mut cb = Asm::new();
    cb.log(A0);
    cb.li(A0, 1);
    cb.sys(-0x34);
    cb.jr(RA);
    let ca = BASE + 0x1000;
    let mut m = Asm::new();
    m.li(A0, 20); // H-lines
    m.li(A1, ca);
    m.li(A2, 0);
    m.sys(0x18);
    m.sys(0x32);
    m.log_imm(0x77);
    m.spin();
    let mut p = Ps2::load_elf(&elf(&[(BASE, &m), (ca, &cb)], 0)).unwrap();
    p.run_cycles(10 * ALARM_LINE_CYCLES);
    assert_eq!(log_of(&p), Vec::<u32>::new(), "not due yet");
    p.run_cycles(20 * ALARM_LINE_CYCLES);
    let l = log_of(&p);
    assert_eq!(l.len(), 2, "{l:X?}");
    assert!(l[0] >= 1, "alarm id");
    assert_eq!(l[1], 0x77);
}

#[test]
fn set_syscall_installs_handlers_in_the_table_games_find_in_kernel_memory() {
    // A replacement syscall 0x5A: returns a0 + 0x1234.
    let mut h = Asm::new();
    h.addiu(V0, A0, 0x1234);
    h.jr(RA);
    let ha = BASE + 0x1000;
    let hb = BASE + 0x1100;
    let mut m = Asm::new();
    m.li(A0, 0x5A);
    m.li(A1, ha);
    m.sys(0x74);
    m.li(A0, 1);
    m.sys(0x5A);
    m.mov(S0, V0);
    m.log(S0);
    // An alarm number is installed like any other.
    m.li(A0, 0x18);
    m.li(A1, ha);
    m.sys(0x74);
    // The measured search: install a function as syscall 0x83, then read
    // kernel memory word by word from 0x8000_0000 until it shows up.
    m.li(A0, 0x83);
    m.li(A1, hb);
    m.sys(0x74);
    m.li(T0, 0x8000_0000);
    let top = m.here();
    m.lw(T1, T0, 0);
    m.addiu(T0, T0, 4);
    m.li(T2, hb);
    m.br(5, T1, T2, top); // bne t1, t2, top
    m.addiu(T0, T0, -4);
    m.mov(S0, T0);
    m.log(S0);
    m.spin();
    let mut p = Ps2::load_elf(&elf(&[(BASE, &m), (ha, &h)], 0)).unwrap();
    p.run_frame();
    assert!(!halted(&p), "{}", p.debug_report());
    assert_eq!(rd(&p, K_SYSTAB + 4 * 0x5A), ha);
    assert_eq!(rd(&p, K_SYSTAB + 4 * 0x18), ha);
    assert_eq!(rd(&p, K_SYSTAB + 4 * 0x20), 0, "built-in calls hold 0");
    assert_eq!(
        log_of(&p),
        vec![0x1235, 0x8000_0000 | (K_SYSTAB + 4 * 0x83)]
    );
}

#[test]
fn timer3_interrupts_call_the_installed_alarm_dispatcher() {
    // The games' alarm code: SetSyscall(T3_DISPATCH_SLOT, f), then timer 3
    // on H-BLANKs with a compare interrupt. The kernel owns the TIM3 line
    // and calls `f` like an INTC handler (measured: Virtua Fighter 4).
    const CNT: u32 = 0x0023_0000;
    let h = counting_handler(CNT);
    let ha = BASE + 0x1000;
    let t3 = 0xB000_0000 | (crate::timer::T_BASE + 3 * crate::timer::T_STRIDE);
    let mut m = Asm::new();
    m.li(A0, T3_DISPATCH_SLOT);
    m.li(A1, ha);
    m.sys(0x74);
    m.li(T0, t3);
    m.li(T1, 20);
    m.sw(T1, T0, crate::timer::T_COMP as i32);
    m.li(T1, 3 | crate::timer::ZRET | crate::timer::CUE | crate::timer::CMPE);
    m.sw(T1, T0, crate::timer::T_MODE as i32);
    m.spin();
    let mut p = Ps2::load_elf(&elf(&[(BASE, &m), (ha, &h)], 0)).unwrap();
    p.run_frame();
    p.run_frame();
    assert!(!halted(&p), "{}", p.debug_report());
    assert_ne!(p.bus.intc.mask & 1 << intc::INT_TIM3, 0, "TIM3 unmasked");
    assert!(rd(&p, CNT) >= 10, "dispatcher calls: {}", rd(&p, CNT));
    assert_eq!(rd(&p, CNT + 4), intc::INT_TIM3, "a0 = the cause");
}

#[test]
fn installed_syscalls_run_in_kernel_mode_for_user_mode_callers() {
    // An installed handler in kseg0, called from user mode (the games'
    // alarm callbacks run in user mode and end with such a syscall,
    // measured: Virtua Fighter 4). The caller's mode comes back after.
    let mut h = Asm::new();
    h.addiu(V0, A0, 0x1234);
    h.jr(RA);
    let ha = BASE + 0x1000;
    let mut m = Asm::new();
    m.li(A0, 0x5A);
    m.li(A1, 0x8000_0000 | ha);
    m.sys(0x74);
    m.code.push(0x4000_0000 | T0 << 16 | 12 << 11); // mfc0 t0, Status
    m.i(0x0D, T0, T0, status::KSU_USER as i32); // ori t0, t0, KSU_USER
    m.code.push(0x4080_0000 | T0 << 16 | 12 << 11); // mtc0 t0, Status
    m.li(A0, 1);
    m.sys(0x5A);
    m.mov(S0, V0);
    m.log(S0);
    m.code.push(0x4000_0000 | S0 << 16 | 12 << 11); // mfc0 s0, Status
    m.i(0x0C, S0, S0, status::KSU as i32); // andi s0, s0, KSU
    m.log(S0);
    m.spin();
    let mut p = Ps2::load_elf(&elf(&[(BASE, &m), (ha, &h)], 0)).unwrap();
    p.run_frame();
    assert!(!halted(&p), "{}", p.debug_report());
    assert_eq!(log_of(&p), vec![0x1235, status::KSU_USER]);
}

#[test]
fn set_vsync_flag_writes_once_at_the_next_vblank() {
    // Games point SetVSyncFlag at locals of the function that waits; a
    // write at a later V-blank lands in whatever frame uses that stack
    // memory then (measured: Virtua Fighter 4, Contra).
    let mut m = Asm::new();
    m.li(A0, PARAM);
    m.li(A1, PARAM + 8);
    m.sys(0x73);
    m.spin();
    let mut p = Ps2::load_elf(&elf(&[(BASE, &m)], 0)).unwrap();
    p.run_frame();
    assert_eq!(rd(&p, PARAM), 1, "flag set at the V-blank");
    p.bus.write32(PARAM, 0x55);
    p.bus.write32(PARAM + 8, 0x66);
    p.run_frame();
    p.run_frame();
    assert_eq!(rd(&p, PARAM), 0x55, "no write at later V-blanks");
    assert_eq!(rd(&p, PARAM + 8), 0x66);
}

#[test]
fn the_tlb_maps_the_documented_segments() {
    let mut m = Asm::new();
    m.li(T0, 0x2024_0000); // uncached view of RAM
    m.li(T1, 0xABCD);
    m.sw(T1, T0, 0);
    m.li(T0, 0x7000_0000); // scratchpad
    m.sw(T1, T0, 0x10);
    m.lw(S0, T0, 0x10);
    m.log(S0);
    m.spin();
    let mut p = Ps2::load_elf(&elf(&[(BASE, &m)], 0)).unwrap();
    p.run_frame();
    assert!(!halted(&p), "{}", p.debug_report());
    assert_eq!(rd(&p, 0x0024_0000), 0xABCD);
    assert_eq!(&p.ee.scratchpad[0x10..0x14], &0xABCDu32.to_le_bytes());
    assert_eq!(log_of(&p), vec![0xABCD]);
}

#[test]
fn a_fault_halts_with_a_report() {
    let mut m = Asm::new();
    m.li(T0, 0x0300_0000); // past the mapped RAM: TLB refill
    m.lw(T1, T0, 0);
    m.spin();
    let mut p = Ps2::load_elf(&elf(&[(BASE, &m)], 0)).unwrap();
    p.run_frame();
    let r = p.debug_report();
    assert!(r.contains("HALTED") && r.contains("03000000"), "{r}");
}

/// Main + thread + VBON handler: a busy little system for the
/// determinism / savestate tests. Two threads of equal priority take
/// turns (RotateThreadReadyQueue) bumping their counters.
fn busy_system() -> Vec<u8> {
    const CNT: u32 = 0x0023_0000;
    let h = counting_handler(CNT);
    let ha = BASE + 0x1000;
    let mut t = Asm::new();
    t.li(S0, 0x0023_0100);
    let lp = t.here();
    t.lw(T1, S0, 0);
    t.addiu(T1, T1, 1);
    t.sw(T1, S0, 0);
    t.li(A0, 3);
    t.sys(0x2B);
    t.br(4, 0, 0, lp);
    let ta = BASE + 0x2000;
    let mut m = Asm::new();
    m.li(A0, 2);
    m.li(A1, ha);
    m.li(A2, 0);
    m.li(A3, 0);
    m.sys(0x10);
    m.li(A0, 2);
    m.sys(0x14);
    thread_param(&mut m, PARAM, ta, STACKS, 3);
    m.li(A0, PARAM);
    m.sys(0x20);
    m.mov(A0, V0);
    m.li(A1, 0);
    m.sys(0x22);
    m.li(A0, 0);
    m.li(A1, 3);
    m.sys(0x29);
    m.li(S0, 0x0023_0200);
    let lp = m.here();
    m.lw(T1, S0, 0);
    m.addiu(T1, T1, 1);
    m.sw(T1, S0, 0);
    m.li(A0, 3);
    m.sys(0x2B);
    m.br(4, 0, 0, lp);
    elf(&[(BASE, &m), (ha, &h), (ta, &t)], 0)
}

#[test]
fn two_machines_with_the_kernel_run_identically() {
    let e = busy_system();
    let mut a = Ps2::load_elf(&e).unwrap();
    let mut b = Ps2::load_elf(&e).unwrap();
    for _ in 0..4 {
        a.run_frame();
        b.run_frame();
    }
    assert!(
        rd(&a, 0x0023_0100) > 10 && rd(&a, 0x0023_0200) > 10,
        "both threads ran"
    );
    assert!(rd(&a, 0x0023_0000) >= 3, "the handler ran");
    assert!(a.save_state() == b.save_state());
}

#[test]
fn savestate_round_trip_mid_thread() {
    let e = busy_system();
    let mut a = Ps2::load_elf(&e).unwrap();
    a.run_frame();
    a.run_cycles(123_457); // somewhere inside a thread
    let s = a.save_state();
    let mut b = Ps2::load_elf(&e).unwrap();
    b.load_state(&s).unwrap();
    assert!(b.save_state() == s);
    for _ in 0..3 {
        a.run_frame();
        b.run_frame();
    }
    assert!(a.save_state() == b.save_state());
    assert!(rd(&b, 0x0023_0000) >= 3);
}

#[test]
fn kernel_state_refuses_garbage() {
    let k = Kernel::new();
    let mut w = Writer::new();
    k.save(&mut w);
    let mut k2 = Kernel::new();
    assert!(k2.load(&mut Reader::new(&w.buf)).is_ok());
    let mut bad = w.buf.clone();
    bad[0] ^= 0xFF;
    assert!(Kernel::new().load(&mut Reader::new(&bad)).is_err());
    assert!(
        Kernel::new()
            .load(&mut Reader::new(&w.buf[..w.buf.len() / 2]))
            .is_err()
    );
}

// ---- booting from a disc ------------------------------------------------------

/// Main: logs a0 at the entry, then argc and the first word of argv[0]
/// from SetupThread's argument block, then
/// LoadExecPS2("cdrom0:\SECOND.ELF;1").
fn first_elf() -> Vec<u8> {
    const ARGS: u32 = 0x0024_0000;
    let mut m = Asm::new();
    m.mov(S0, A0);
    m.log(S0);
    m.li(A0, 0);
    m.li(A1, 0xFFFF_FFFF);
    m.li(A2, 0x1_0000);
    m.li(A3, ARGS);
    m.li(T0, 0);
    m.sys(0x3C);
    m.li(S0, ARGS);
    m.lw(S1, S0, 0);
    m.log(S1);
    m.lw(S1, S0, 4);
    m.lw(S1, S1, 0);
    m.log(S1);
    m.li(A0, BASE + 0x1000);
    m.li(A1, 0);
    m.li(A2, 0);
    m.sys(0x06);
    m.spin();
    let mut path = Asm::new();
    for c in b"cdrom0:\\SECOND.ELF;1\0\0\0\0".chunks(4) {
        path.code.push(u32::from_le_bytes(c.try_into().unwrap()));
    }
    elf(&[(BASE, &m), (BASE + 0x1000, &path)], 0)
}

/// Logs 0x5EC0; linked at 0x0040_0000.
fn second_elf() -> Vec<u8> {
    let mut m = Asm::new();
    m.log_imm(0x5EC0);
    m.spin();
    let mut e = elf(&[(BASE, &m)], 0);
    let v = 0x0040_0000u32;
    e[24..28].copy_from_slice(&v.to_le_bytes());
    e[52 + 8..52 + 12].copy_from_slice(&v.to_le_bytes());
    e[52 + 12..52 + 16].copy_from_slice(&v.to_le_bytes());
    e
}

#[cfg(target_arch="x86_64")]
#[test]
fn boot_boundary_elf_invalidates_only_loaded_pages() {
    let mut p=Ps2::new();
    let mut program=Asm::new();
    program.code.push(0x2402000a);
    let at=BASE as usize;
    p.bus.ram[at..at+8193].fill(0xff);
    let pages=[BASE,BASE+4096,BASE+8192].map(|pa|p.bus.ram.protect(pa));
    p.boot_hle(&elf(&[(BASE,&program)],4093),"host:test.elf").unwrap();
    assert_eq!(&p.bus.ram[at..at+4],&0x2402000au32.to_le_bytes());
    assert!(p.bus.ram[at+4..at+4097].iter().all(|&b|b==0));
    assert_eq!(p.bus.ram[at+4097],0xff);
    assert_ne!(pages[0],p.bus.ram.protect(BASE));
    assert_ne!(pages[1],p.bus.ram.protect(BASE+4096));
    assert_eq!(pages[2],p.bus.ram.protect(BASE+8192));
}

#[test]
fn disc_boot_reads_system_cnf_and_load_exec_runs_the_next_program() {
    let cnf = b"BOOT2 = cdrom0:\\FIRST.ELF;1\r\nVER = 1.00\r\nVMODE = NTSC\r\n".to_vec();
    let iso = temp_iso(
        "boot",
        &[
            ("SYSTEM.CNF", cnf),
            ("FIRST.ELF", first_elf()),
            ("SECOND.ELF", second_elf()),
        ],
    );
    let mut p = Ps2::load(&iso.path).unwrap();
    for _ in 0..3 {
        p.run_frame();
    }
    assert!(!halted(&p), "{}", p.debug_report());
    let l = log_of(&p);
    assert_eq!(l.len(), 4, "{l:X?}\n{}", p.debug_report());
    assert_eq!(l[0], 0, "a0 at the entry");
    assert_eq!(l[1], 1, "argc");
    assert_eq!(
        l[2],
        u32::from_le_bytes(*b"cdro"),
        "argv[0] = the boot path"
    );
    assert_eq!(l[3], 0x5EC0, "the second program ran");
    assert!(p.debug_report().contains("exec cdrom0:\\SECOND.ELF;1"));
}

#[test]
fn bad_boot_media_are_refused() {
    let iso = temp_iso("nocnf", &[("README.TXT", b"x".to_vec())]);
    assert!(Ps2::load(&iso.path).is_err());
    assert!(Ps2::load_elf(b"not an elf").is_err());
}

#[test]
fn bios_dir_is_a_temp_folder_under_tests() {
    let d = crate::boot::bios_dir();
    assert!(d.starts_with(std::env::temp_dir()), "{d:?}");
}

/// An executable that sets the video mode with SetGsCrt, the display
/// registers, and draws a 32 x 32 sprite at (100, 50) through GIF DMA
/// (PATH3) from a packet in its own data.
fn drawing_elf() -> Vec<u8> {
    use crate::gs;
    let packet_at = BASE + 0x3000;
    let xyz = |x: u64, y: u64| (x * 16) | (y * 16) << 16;
    let regs: Vec<(u8, u64)> = vec![
        (gs::FRAME_1, 10 << 16),
        (gs::SCISSOR_1, 639 << 16 | 447 << 48),
        (gs::TEST_1, (1 << 16) | (1 << 17)),
        (gs::ZBUF_1, 0x100 | 1 << 32),
        (gs::XYOFFSET_1, 0),
        (gs::PRIM, gs::PRIM_SPRITE as u64),
        (
            gs::RGBAQ,
            0x8000_0000 | (0x80 << 16 | 0x40 << 8 | 0x20) as u64,
        ),
        (gs::XYZ2, xyz(100, 50)),
        (gs::XYZ2, xyz(132, 82)),
    ];
    let mut pk = Asm::new();
    let tag = regs.len() as u64 | 1 << 15 | 1u64 << 60;
    pk.code.extend([tag as u32, (tag >> 32) as u32, 0xE, 0]);
    for (r, v) in &regs {
        pk.code.extend([*v as u32, (*v >> 32) as u32, *r as u32, 0]);
    }
    let qwc = pk.code.len() as u32 / 4;
    let mut m = Asm::new();
    m.li(A0, 1);
    m.li(A1, 2);
    m.li(A2, 0);
    m.sys(0x02); // SetGsCrt(interlace, NTSC, field)
    m.li(T1, 0xB200_0000);
    m.li(T0, 0xFF25);
    m.sw(T0, T1, 0x00); // PMODE
    m.li(T0, 10 << 9);
    m.sw(T0, T1, 0x70); // DISPFB1: FBW 10
    m.li(T0, 3 << 23);
    m.sw(T0, T1, 0x80); // DISPLAY1 low: MAGH 3
    m.li(T0, 2559 | 447 << 12);
    m.sw(T0, T1, 0x84); // DISPLAY1 high
    m.li(T1, 0xB000_A000); // GIF DMA channel
    m.li(T0, packet_at);
    m.sw(T0, T1, 0x10);
    m.li(T0, qwc);
    m.sw(T0, T1, 0x20);
    m.li(T0, 0x101);
    m.sw(T0, T1, 0x00);
    m.spin();
    elf(&[(BASE, &m), (packet_at, &pk)], 0)
}

#[test]
fn a_booted_elf_draws_through_the_gs() {
    let mut p = Ps2::load_elf(&drawing_elf()).unwrap();
    p.run_frame();
    p.run_frame();
    assert!(!halted(&p), "{}", p.debug_report());
    assert_eq!(p.bus.gs.smode1 >> 13 & 3, 2, "SetGsCrt: NTSC");
    assert_eq!(p.bus.gs.smode2 & 1, 1, "SetGsCrt: interlaced");
    let (fb, w, _) = p.framebuffer();
    let px = |x: usize, y: usize| fb[y * w + x];
    assert_eq!(px(100, 50), 0x0020_4080);
    assert_eq!(px(131, 81), 0x0020_4080);
    assert_eq!(px(99, 50), 0);
    assert_eq!(fb.iter().filter(|&&c| c == 0x0020_4080).count(), 32 * 32);
}

#[test]
fn set_vector_handlers_are_recorded_and_return_0() {
    // `void` in ps2sdk kernel.h: v0 = 0, the registration is recorded.
    let mut m = Asm::new();
    m.li(A0, 13);
    m.li(A1, 0x0012_3450);
    m.sys(0x0E);
    m.mov(S0, V0);
    m.log(S0);
    m.li(A0, 13);
    m.li(A1, 0x0012_3460);
    m.sys(0x0E);
    m.mov(S0, V0);
    m.log(S0);
    m.spin();
    let mut p = Ps2::load_elf(&elf(&[(BASE, &m)], 0)).unwrap();
    p.run_frame();
    assert_eq!(log_of(&p), vec![0, 0]);
    assert!(p.debug_report().contains("SetV*Handler 0xe(0xd, 00123460)"));
}

#[test]
fn a_trap_halts_even_with_a_common_handler_recorded() {
    let mut h = Asm::new();
    h.log_imm(0x77);
    h.spin();
    let ha = BASE + 0x1000;
    let mut m = Asm::new();
    m.li(A0, 13);
    m.li(A1, ha);
    m.sys(0x0E);
    m.code.push(0x0000_0034); // teq zero, zero
    m.log_imm(0x99);
    m.spin();
    let mut p = Ps2::load_elf(&elf(&[(BASE, &m), (ha, &h)], 0)).unwrap();
    p.run_frame();
    let r = p.debug_report();
    assert!(r.contains("HALTED") && r.contains("exception 13"), "{r}");
    assert_eq!(log_of(&p), Vec::<u32>::new());
}

#[test]
fn the_thread_table_visits_live_slots_in_id_order() {
    let mut k = Kernel::new();
    let ready = |prio, seq| Thread { status: THS_READY, prio, seq, ..Default::default() };
    for (id, prio, seq) in [(255, 3, 1), (70, 3, 1), (200, 3, 1), (1, 9, 0), (64, 3, 2)] {
        k.threads.put(id, ready(prio, seq));
    }
    assert_eq!(k.threads.ids().collect::<Vec<_>>(), vec![1, 64, 70, 200, 255]);
    // Same priority and queue position: the lowest id wins, across words.
    assert_eq!(k.pick(), Some(70));
    k.threads.remove(70);
    assert_eq!(k.pick(), Some(200));
    assert_eq!(k.threads.free_from(2), Some(2));
    assert_eq!(k.threads.free_from(64), Some(65));
    k.threads.remove(200);
    k.threads.remove(255);
    assert_eq!(k.pick(), Some(64));
    assert_eq!(k.threads.iter().map(|(i, t)| (i, t.prio)).collect::<Vec<_>>(), vec![(1, 9), (64, 3)]);
    k.threads.clear();
    assert_eq!(k.threads.ids().count(), 0);
    assert_eq!(k.pick(), None);
}

/// RotateThreadReadyQueue is served by a short path (`quick_yield`).
/// It must leave the CPU and the kernel exactly as the general path
/// does: return value, return address, the switch to the next thread
/// with both contexts, the queue order, and the cases it must leave to
/// the general path (a handler the game installed).
#[test]
fn a_yield_matches_the_general_system_call_path() {
    // (call number, in an interrupt, a game handler installed)
    for (num, in_irq, installed) in [
        (0x2B, false, false),
        (0x2C, false, false),
        (-0x2C, false, false),
        (0x2B, true, false),
        (0x2B, false, true),
    ] {
        let mut k = Kernel::new();
        let ctx = |base: u128| Ctx {
            gpr: std::array::from_fn(|i| if i == 0 { 0 } else { base * 0x1_0000 + i as u128 }),
            hi: base << 70,
            lo: base << 3,
            pc: 0x0010_0000 + base as u32 * 0x100,
            fpr: std::array::from_fn(|i| base as u32 * 1000 + i as u32),
            ..Default::default()
        };
        let thread = |status, prio, seq, base| Thread { status, prio, seq, ctx: ctx(base), ..Default::default() };
        k.threads.put(1, thread(THS_READY, 3, 2, 1));
        k.threads.put(2, thread(THS_RUN, 3, 1, 2));
        k.threads.put(4, thread(THS_READY, 3, 3, 4));
        k.threads.put(7, thread(THS_READY, 1, 0, 7));
        k.threads.get_mut(7).unwrap().status = THS_WAIT;
        k.current = Some(2);
        k.seq = 3;
        if in_irq {
            k.irq = Some(Irq::default());
        }
        let mut cpu = Ee::new().r.clone();
        ctx(9).put(&mut cpu);
        cpu.gpr[3] = num as i64 as u64 as u128;
        cpu.gpr[4] = 3;
        cpu.cop0[reg::CAUSE] = cause::SYS << 2;
        cpu.cop0[reg::EPC] = 0x0012_3450;
        cpu.cop0[reg::STATUS] = STATUS_GAME | status::EXL;
        cpu.jump(K_VEC_COMMON);
        let (mut bus, mut bus_ref) = (Bus::new(), Bus::new());
        if installed {
            for b in [&mut bus, &mut bus_ref] {
                b.write32(K_SYSTAB + 4 * 0x2B, 0x8001_2000);
            }
        }
        let (mut kr, mut cr) = (k.clone(), cpu.clone());
        let (mut spr, mut spr_ref) = ([0; 0x4000], [0; 0x4000]);
        assert!(k.ee_step(&mut cpu, &mut bus, &mut spr));
        kr.exception(&mut cr, &mut Game { bus: &mut bus_ref, spr: &mut spr_ref });
        let what = format!("call {num:#x} irq {in_irq} installed {installed}");
        assert_eq!(cpu.gpr, cr.gpr, "{what}");
        assert_eq!((cpu.hi, cpu.lo, cpu.sa, cpu.fpr, cpu.acc, cpu.fcr31), (cr.hi, cr.lo, cr.sa, cr.fpr, cr.acc, cr.fcr31), "{what}");
        assert_eq!((cpu.pc, cpu.next_pc, cpu.in_delay, cpu.cop0), (cr.pc, cr.next_pc, cr.in_delay, cr.cop0), "{what}");
        assert_eq!((k.current, k.seq, k.syscalls), (kr.current, kr.seq, kr.syscalls), "{what}");
        assert_eq!(k.usys_stack, kr.usys_stack, "{what}");
        assert_eq!(k.irq, kr.irq, "{what}");
        // The caller pays for the call, and for the switch if there is one.
        let cost = if installed { 0 } else if in_irq { 128 } else { 268 };
        assert_eq!((bus.hle_service, bus_ref.hle_service), (cost, cost), "{what}");
        let all = |k: &Kernel| k.threads.iter().map(|(i, t)| (i, t.clone())).collect::<Vec<_>>();
        assert_eq!(all(&k), all(&kr), "{what}");
        if !in_irq && !installed {
            // The caller went to the back: thread 1 runs, the caller's
            // context waits with v0 = the priority and the return address.
            assert_eq!(k.current, Some(1), "{what}");
            assert_eq!(cpu.pc, 0x0010_0100, "{what}");
            let saved = &k.threads.get(2).unwrap().ctx;
            assert_eq!((saved.pc, saved.gpr[2], saved.status), (0x0012_3454, 3, STATUS_GAME), "{what}");
        }
        if installed {
            assert_eq!(cpu.pc, 0x8001_2000, "{what}");
        }
    }
}

/// The yield's single scan (`rotate_and_pick`) against the rotation and
/// the pick done one after the other, on tables of many shapes: several
/// priorities, equal queue places (the lower id goes first), states that
/// cannot run, ids across the bitmask words, no thread of the rotated
/// priority, the rotated thread alone.
#[test]
fn one_scan_yield_matches_rotate_then_pick() {
    let states = [THS_READY, THS_RUN, THS_WAIT, THS_SUSPEND, THS_READY];
    let mut x = 0x2545_f491u32;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        x
    };
    for case in 0..3000 {
        let mut k = Kernel::new();
        for _ in 0..1 + case % 7 {
            let r = next();
            k.threads.put(r as usize % MAX_THREADS, Thread {
                status: states[(r >> 8) as usize % states.len()],
                prio: (r >> 12) % 3,
                seq: ((r >> 16) % 4) as u64,
                ..Default::default()
            });
        }
        k.seq = 10;
        for prio in 0..4 {
            let (mut a, mut b) = (k.clone(), k.clone());
            a.rotate(prio);
            let want = a.pick();
            assert_eq!(b.rotate_and_pick(prio), want, "case {case} prio {prio}");
            let all = |k: &Kernel| k.threads.iter().map(|(i, t)| (i, t.seq)).collect::<Vec<_>>();
            assert_eq!(all(&b), all(&a), "case {case} prio {prio}");
            assert_eq!(b.seq, a.seq);
        }
    }
}

/// An idle kernel is stepped over in one go: interrupts still arrive at the
/// very cycle they do step by step, and the whole machine ends up the same.
#[test]
fn idling_in_one_go_equals_idling_step_by_step() {
    let run = |fast: bool| {
        // The V-blank handler logs when it runs; the main thread sleeps.
        let mut h = Asm::new();
        h.code.push(0x10 << 26 | S0 << 16 | 9 << 11); // mfc0 s0, Count
        h.log(S0);
        h.li(V0, 0);
        h.jr(RA);
        let mut m = Asm::new();
        m.li(A0, 2);
        m.li(A1, BASE + 0x1000);
        m.li(A2, 0);
        m.sys(0x10);
        m.li(A0, 2);
        m.sys(0x14);
        m.sys(0x32);
        m.spin();
        let mut p = Ps2::load_elf(&elf(&[(BASE, &m), (BASE + 0x1000, &h)], 0)).unwrap();
        p.set_recompilers(fast);
        for _ in 0..5 { p.run_frame(); }
        (log_of(&p), p.save_state())
    };
    let ((times, fast), (slow_times, slow)) = (run(true), run(false));
    assert!(times.len() >= 4, "{times:x?}");
    assert_eq!(times, slow_times);
    assert!(fast == slow);
}

/// The kernel works in the caller's address space, and a game may have its
/// stack in the scratchpad: lists and results of calls lie there as well as
/// in memory (Jak and Daxter sends its first level's requests from there).
#[test]
fn calls_reach_the_scratchpad() {
    let mut bus = Bus::new();
    let mut spr = vec![0u8; 16384];
    let mut k = Kernel::new();
    let mut cpu = Ee::new();
    // A transfer list on the stack, its data beside it.
    for (at, v) in [(0x100, 0x7000_0200), (0x104, 0x1000), (0x108, 16), (0x200, 0xcafe)] {
        spr[at..at + 4].copy_from_slice(&u32::to_le_bytes(v));
    }
    let game = &mut Game { bus: &mut bus, spr: &mut spr };
    assert_ne!(k.sif_set_dma(game, 0x7000_0100, 1), 0);
    let tag = [game.rd32(K_SIF1_RING), game.rd32(K_SIF1_RING + 4), game.rd32(K_SIF1_RING + 8) & 0xff_ffff];
    assert_eq!((tag[0] & 0xffff, tag[2]), (1, 0x1000));
    let sent = if tag[1] >> 31 != 0 { 0x7000_0000 | tag[1] & 0x3ff0 } else { tag[1] };
    assert_eq!(game.rd32(sent), 0xcafe);
    // ReferSemaStatus writes its answer there.
    k.semas[4] = Some(Sema { count: 3, max: 7, ..Default::default() });
    cpu.set_gpr32(4, 4);
    cpu.set_gpr32(5, 0x7000_0300);
    k.syscall(0x47, &mut cpu, game);
    assert_eq!((game.rd32(0x7000_0300), game.rd32(0x7000_0304)), (3, 7));
    assert_eq!(bus.read32(0x300), 0, "not in memory at the offset");
}
