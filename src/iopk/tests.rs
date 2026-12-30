//! Tests of the built-in IOP kernel with hand-assembled IRX modules run on
//! the IOP CPU.

use super::*;
use crate::elf::{R_MIPS_26, R_MIPS_HI16, R_MIPS_LO16};
use crate::pad::Pad;
use crate::sif::Sif;

// ---- a tiny MIPS I assembler and IRX builder ------------------------------

const ZERO: u32 = 0;
const V0: u32 = 2;
const A0: u32 = 4;
const A1: u32 = 5;
const A2: u32 = 6;
const A3: u32 = 7;
const T0: u32 = 8;
const T1: u32 = 9;
const S0: u32 = 16;
const SP: u32 = 29;
const RA: u32 = 31;

/// Where the module's data area starts (image offset).
const DATA: u32 = 0x800;
/// Image size: text below DATA, data from DATA.
const IMAGE: u32 = 0xA00;

struct Asm {
    w: Vec<u32>,
    relocs: Vec<(u32, u8)>,
    /// (library, [(function number)]) import tables, in order.
    stubs: Vec<(String, u32, u32)>,
}

impl Asm {
    fn new() -> Asm {
        Asm {
            w: Vec::new(),
            relocs: Vec::new(),
            stubs: Vec::new(),
        }
    }
    fn at(&self) -> u32 {
        4 * self.w.len() as u32
    }
    fn i(&mut self, v: u32) {
        self.w.push(v);
    }
    /// An import table for `lib` with the listed function numbers; returns
    /// nothing (stubs found by `stub`).
    fn imports(&mut self, lib: &str, fnos: &[u32]) {
        self.i(loader::IMPORT_MAGIC);
        self.i(0);
        self.i(0x0101);
        let mut n = [0u8; 8];
        n[..lib.len()].copy_from_slice(lib.as_bytes());
        self.i(u32::from_le_bytes(n[..4].try_into().unwrap()));
        self.i(u32::from_le_bytes(n[4..].try_into().unwrap()));
        for &f in fnos {
            self.stubs.push((lib.to_string(), f, self.at()));
            self.i(0x03E0_0008);
            self.i(0x2400_0000 | f);
        }
        self.i(0);
        self.i(0);
    }
    fn stub(&self, lib: &str, f: u32) -> u32 {
        self.stubs
            .iter()
            .find(|s| s.0 == lib && s.1 == f)
            .unwrap()
            .2
    }
    fn addiu(&mut self, rt: u32, rs: u32, imm: i32) {
        self.i(0x2400_0000 | rs << 21 | rt << 16 | (imm as u32 & 0xFFFF));
    }
    fn li(&mut self, rt: u32, v: u32) {
        self.i(0x3C00_0000 | rt << 16 | v >> 16);
        self.i(0x3400_0000 | rt << 21 | rt << 16 | (v & 0xFFFF));
    }
    /// rt = image address `off` (relocated).
    fn la(&mut self, rt: u32, off: u32) {
        let hi = (off.wrapping_add(0x8000) >> 16) & 0xFFFF;
        self.relocs.push((self.at(), R_MIPS_HI16));
        self.i(0x3C00_0000 | rt << 16 | hi);
        self.relocs.push((self.at(), R_MIPS_LO16));
        self.i(0x2400_0000 | rt << 21 | rt << 16 | (off & 0xFFFF));
    }
    fn sw(&mut self, rt: u32, base: u32, off: i32) {
        self.i(0xAC00_0000 | base << 21 | rt << 16 | (off as u32 & 0xFFFF));
    }
    fn lw(&mut self, rt: u32, base: u32, off: i32) {
        self.i(0x8C00_0000 | base << 21 | rt << 16 | (off as u32 & 0xFFFF));
        self.i(0);
    }
    fn addu(&mut self, rd: u32, rs: u32, rt: u32) {
        self.i(rs << 21 | rt << 16 | rd << 11 | 0x21);
    }
    fn sll(&mut self, rd: u32, rt: u32, sa: u32) {
        self.i(rt << 16 | rd << 11 | sa << 6);
    }
    fn jal(&mut self, off: u32) {
        self.relocs.push((self.at(), R_MIPS_26));
        self.i(0x0C00_0000 | off >> 2);
        self.i(0);
    }
    /// Calls import `lib` #f.
    fn call(&mut self, lib: &str, f: u32) {
        let s = self.stub(lib, f);
        self.jal(s);
    }
    fn jr(&mut self, rs: u32) {
        self.i(rs << 21 | 8);
        self.i(0);
    }
    fn beq_back(&mut self, rs: u32, rt: u32, target: u32) {
        let off = (target as i32 - (self.at() as i32 + 4)) / 4;
        self.i(0x1000_0000 | rs << 21 | rt << 16 | (off as u32 & 0xFFFF));
        self.i(0);
    }
    fn prologue(&mut self) {
        self.addiu(SP, SP, -32);
        self.sw(RA, SP, 28);
        self.sw(S0, SP, 24);
    }
    fn epilogue(&mut self) {
        self.lw(S0, SP, 24);
        self.lw(RA, SP, 28);
        self.addiu(SP, SP, 32);
        self.jr(RA);
    }
    /// The image + relocations as an IRX file named `name`.
    fn irx(&self, name: &str, entry: u32) -> Vec<u8> {
        assert!(self.at() <= DATA, "code overflows into the data area");
        let mut img: Vec<u8> = self.w.iter().flat_map(|v| v.to_le_bytes()).collect();
        img.resize(IMAGE as usize, 0);
        build_irx(name, &img, &self.relocs, entry)
    }
}

/// An ELF of type IRX with `.iopmod`, `.text` (the whole image) and a
/// `.rel.text` section.
fn build_irx(name: &str, img: &[u8], relocs: &[(u32, u8)], entry: u32) -> Vec<u8> {
    let mut iopmod = Vec::new();
    for v in [u32::MAX, entry, 0, img.len() as u32, 0, 0] {
        iopmod.extend_from_slice(&v.to_le_bytes());
    }
    iopmod.extend_from_slice(&0x0101u16.to_le_bytes());
    iopmod.extend_from_slice(name.as_bytes());
    iopmod.push(0);
    let rel: Vec<u8> = relocs
        .iter()
        .flat_map(|&(o, t)| [o.to_le_bytes(), (t as u32).to_le_bytes()].concat())
        .collect();
    // name, type, flags, addr, data
    let secs: Vec<(&str, u32, u32, u32, &[u8])> = vec![
        (".iopmod", 0x7000_0080, 0, 0, &iopmod),
        (".text", 1, 6, 0, img),
        (".rel.text", 9, 0, 0, &rel),
    ];
    let mut b = vec![0u8; 52];
    b[..4].copy_from_slice(b"\x7FELF");
    b[4] = 1;
    b[5] = 1;
    b[6] = 1;
    b[16..18].copy_from_slice(&crate::elf::ET_IRX.to_le_bytes());
    b[18..20].copy_from_slice(&8u16.to_le_bytes());
    b[20..24].copy_from_slice(&1u32.to_le_bytes());
    b[24..28].copy_from_slice(&entry.to_le_bytes());
    b[40..42].copy_from_slice(&52u16.to_le_bytes());
    b[46..48].copy_from_slice(&40u16.to_le_bytes());
    let mut strtab = vec![0u8];
    let mut hdrs: Vec<[u32; 10]> = vec![[0; 10]];
    for (n, kind, flags, addr, data) in &secs {
        let no = strtab.len() as u32;
        strtab.extend_from_slice(n.as_bytes());
        strtab.push(0);
        while b.len() % 4 != 0 {
            b.push(0);
        }
        let off = b.len() as u32;
        b.extend_from_slice(data);
        let link_info = if *kind == 9 { 2 } else { 0 };
        hdrs.push([
            no,
            *kind,
            *flags,
            *addr,
            off,
            data.len() as u32,
            0,
            link_info,
            4,
            if *kind == 9 { 8 } else { 0 },
        ]);
    }
    let no = strtab.len() as u32;
    strtab.extend_from_slice(b".shstrtab\0");
    let off = b.len() as u32;
    b.extend_from_slice(&strtab);
    hdrs.push([no, 3, 0, 0, off, strtab.len() as u32, 0, 0, 1, 0]);
    while b.len() % 4 != 0 {
        b.push(0);
    }
    let shoff = b.len() as u32;
    for h in &hdrs {
        for v in h {
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    b[32..36].copy_from_slice(&shoff.to_le_bytes());
    b[48..50].copy_from_slice(&(hdrs.len() as u16).to_le_bytes());
    b[50..52].copy_from_slice(&((hdrs.len() - 1) as u16).to_le_bytes());
    b
}

// Function numbers (ps2sdk export tables).
const CREATE_THREAD: u32 = 4;
const START_THREAD: u32 = 6;
const DELAY_THREAD: u32 = 33;
const CREATE_SEMA: u32 = 4;
const SIGNAL_SEMA: u32 = 6;
const WAIT_SEMA: u32 = 8;
const CREATE_EVF: u32 = 4;
const SET_EVF: u32 = 6;
const WAIT_EVF: u32 = 10;
const CREATE_MBX: u32 = 4;
const SEND_MBX: u32 = 6;
const RECEIVE_MBX: u32 = 8;
const REGISTER_INTR: u32 = 4;
const ENABLE_INTR: u32 = 6;
const REGISTER_LIB: u32 = 6;
const SIF_REGISTER_RPC: u32 = 17;
const SIF_SET_RPC_QUEUE: u32 = 19;
const SIF_RPC_LOOP: u32 = 22;
const SD_SET_PARAM: u32 = 5;
const SD_SET_ADDR: u32 = 9;
const CD_READ: u32 = 6;
const CD_SYNC: u32 = 11;
const CD_GET_READ_POS: u32 = 44;
const SECR_AUTH_CARD: u32 = 6;

/// Data area layout: +0 log count, +4.. log entries, +0x80 scratch.
const LOG: u32 = DATA;
const SCRATCH: u32 = DATA + 0x80;

/// `append(a0)`: log[count++] = a0 (a leaf routine at the current offset).
fn emit_append(a: &mut Asm) -> u32 {
    let f = a.at();
    a.la(T1, LOG);
    a.lw(T0, T1, 0);
    a.sll(V0, T0, 2);
    a.addu(V0, V0, T1);
    a.sw(A0, V0, 4);
    a.addiu(T0, T0, 1);
    a.sw(T0, T1, 0);
    a.jr(RA);
    f
}

/// CreateThread(&param at SCRATCH + slot*0x20) with entry `func`, priority
/// `prio`; the id ends in s0. StartThread(s0, arg).
fn emit_spawn(a: &mut Asm, func: u32, prio: u32, slot: u32, arg: u32) {
    let p = SCRATCH + slot * 0x20;
    a.la(A0, p);
    a.li(T0, 0x0200_0000);
    a.sw(T0, A0, 0);
    a.sw(ZERO, A0, 4);
    a.la(T0, func);
    a.sw(T0, A0, 8);
    a.li(T0, 0x800);
    a.sw(T0, A0, 12);
    a.li(T0, prio);
    a.sw(T0, A0, 16);
    a.call("thbase", CREATE_THREAD);
    a.addu(S0, V0, ZERO);
    a.addu(A0, S0, ZERO);
    a.li(A1, arg);
    a.call("thbase", START_THREAD);
}

/// A thread that appends its argument and returns.
fn emit_append_thread(a: &mut Asm, append: u32) -> u32 {
    let f = a.at();
    a.prologue();
    a.jal(append);
    a.epilogue();
    f
}

struct Rig {
    k: IopKernel,
    sif: Sif,
    pads: [Pad; 2],
    cd: crate::cdvd::Cdvd,
    disc: Option<crate::disc::Disc>,
    out: Vec<u32>,
}

impl Rig {
    fn new() -> Rig {
        Rig {
            k: IopKernel::new(),
            sif: Sif::new(),
            pads: [Pad::new(), Pad::new()],
            cd: crate::cdvd::Cdvd::default(),
            disc: None,
            out: Vec::new(),
        }
    }

    /// Runs `cycles` IOP cycles in machine-sized slices, collecting SIF0.
    fn run(&mut self, cycles: u64) {
        let end = self.k.cycles() + cycles;
        while self.k.cycles() < end {
            let until = (self.k.cycles() + 16).min(end);
            let mut ctx = IopCtx {
                ee_ram: &[],
                sif: &mut self.sif,
                rom: &[],
                rom1: &[],
                rom2: &[],
                cdvd: Some(&mut self.cd),
                disc: self.disc.as_mut(),
                pads: &mut self.pads,
            };
            self.k.run(until, &mut ctx);
            self.out.extend(self.sif.fifo0.drain(..));
        }
    }

    /// Words the EE receives at `addr`: from a DMA block, else from the
    /// EE kernel's fix-up mailbox (short / unaligned data).
    fn ee_words(&self, addr: u32) -> Option<Vec<u32>> {
        let bl = self.blocks();
        if let Some(b) = bl.iter().find(|b| b.0 == addr) {
            return Some(b.2.clone());
        }
        let m = bl.iter().find(|b| b.0 == crate::kernel::K_PATCH)?;
        for i in 0..m.2[0] as usize {
            let e = 4 + 8 * i;
            if m.2[e] == addr {
                let n = (m.2[e + 1] as usize).div_ceil(4);
                return Some(m.2[e + 4..e + 4 + n].to_vec());
            }
        }
        None
    }

    /// Loads and starts a module as an EE LoadModule would.
    fn start(&mut self, irx: &[u8]) -> u32 {
        let id = self
            .k
            .load_module_bytes(irx, "host:test.irx", None)
            .expect("load");
        self.k
            .start_module_for_ee(id, &[], vec![0; 10], 0)
            .expect("start");
        id
    }

    fn base(&self, id: u32) -> u32 {
        self.k.k.modules.iter().find(|m| m.id == id).unwrap().base
    }

    fn log(&self, id: u32) -> Vec<u32> {
        let b = self.base(id);
        let n = self.k.r32(b + LOG);
        (0..n.min(32))
            .map(|i| self.k.r32(b + LOG + 4 + 4 * i))
            .collect()
    }

    /// An EE -> IOP block as the EE kernel sends it.
    fn send(&mut self, addr: u32, words: &[u32]) {
        let n = words.len().div_ceil(4) * 4;
        self.sif
            .fifo1
            .extend([0, 0, addr | crate::iop_bus::SIF_TAG_END, n as u32]);
        self.sif.fifo1.extend(words.iter().copied());
        self.sif
            .fifo1
            .extend(std::iter::repeat_n(0, n - words.len()));
    }

    /// SIF0 blocks sent so far: (EE address, irq, words).
    fn blocks(&self) -> Vec<(u32, bool, Vec<u32>)> {
        let mut v = Vec::new();
        let mut i = 0;
        while i + 4 <= self.out.len() {
            let qwc = (self.out[i] & 0xFFFF) as usize;
            let d = self.out[i + 4..(i + 4 + 4 * qwc).min(self.out.len())].to_vec();
            v.push((self.out[i + 1], self.out[i] >> 31 != 0, d));
            i += 4 + 4 * qwc;
        }
        v
    }
}

const EE_BUF: u32 = 0x0010_0000;

/// INIT_CMD from the EE (its receive buffer).
fn ee_init(r: &mut Rig) {
    r.send(
        CMD_BUF,
        &[
            0x20,
            0,
            crate::iop_hle::SIF_CMD_INIT_CMD,
            0,
            EE_BUF,
            0,
            0,
            0,
        ],
    );
}

// ---- loading / linking --------------------------------------------------------

#[test]
fn linked_import_preserves_the_link_during_a_delayed_ra_load() {
    let mut a = Asm::new();
    a.imports("sysclib", &[27]); // strlen
    let entry = a.at();
    a.addiu(SP, SP, -24);
    a.sw(RA, SP, 16);
    a.la(A0, LOG);
    a.call("sysclib", 27);
    *a.w.last_mut().unwrap() = 0x8FBF_0010; // lw ra, 16(sp) in the JAL delay slot
    a.addiu(V0, ZERO, 42);
    a.addiu(SP, SP, 24);
    a.jr(RA);

    let mut r = Rig::new();
    let id = r.start(&a.irx("linkra", entry));
    r.run(1000);
    let module = &r.k.k.modules[r.k.module_ix(id).unwrap()];
    assert_eq!(module.result, 42);
}

#[test]
fn irx_loads_relocates_and_links_imports() {
    let mut a = Asm::new();
    a.imports("sysclib", &[27]);
    a.imports("nosuchlb", &[5]);
    let entry = a.at();
    a.la(V0, LOG);
    a.jr(RA);
    let irx = a.irx("linktest", entry);
    let mut r = Rig::new();
    let id =
        r.k.load_module_bytes(&irx, "cdrom0:\\LINK.IRX", None)
            .unwrap();
    let base = r.base(id);
    assert!(base >= HEAP_BASE);
    let lib = LIBS.iter().position(|l| l.0 == "sysclib").unwrap() as u32;
    let strlen = TRAP_BASE + lib * TRAP_LIB_STRIDE + 4 * 27;
    assert_eq!(
        r.k.r32(base + a.stub("sysclib", 27)),
        j_insn(strlen),
        "built-in import linked"
    );
    assert_eq!(
        r.k.r32(base + a.stub("sysclib", 27) + 4),
        0x2400_0000 | 27,
        "number kept"
    );
    assert_eq!(
        r.k.r32(base + a.stub("nosuchlb", 5)),
        j_insn(UNRES_BASE),
        "unknown import to a trap"
    );
    // la V0, LOG relocated: lui / addiu give base + LOG.
    let lui = r.k.r32(base + entry);
    let addiu = r.k.r32(base + entry + 4);
    let v = (lui << 16).wrapping_add(addiu as u16 as i16 as i32 as u32);
    assert_eq!(v, base + LOG);
    assert_eq!(
        r.k.k.modules.iter().find(|m| m.id == id).unwrap().entry,
        base + entry
    );
}

#[test]
fn kernel_modules_from_the_disc_are_not_run() {
    let mut a = Asm::new();
    a.i(loader::EXPORT_MAGIC);
    a.i(0);
    a.i(0x0101);
    a.i(u32::from_le_bytes(*b"sifc"));
    a.i(u32::from_le_bytes(*b"md\0\0"));
    a.i(0);
    let entry = a.at();
    a.jr(RA);
    let irx = a.irx("SIF_cmd", entry);
    let mut r = Rig::new();
    let id =
        r.k.load_module_bytes(&irx, "cdrom0:\\SIFCMD2.IRX", None)
            .unwrap();
    let m = r.k.k.modules.iter().find(|m| m.id == id).unwrap();
    assert!(
        m.builtin,
        "a module exporting sifcmd stays the built-in one"
    );
    assert!(
        r.k.k.blocks.iter().all(|b| b.addr == r.k.k.cd.bounce),
        "nothing loaded (only the kernel's disc buffer is allocated)"
    );
}

// ---- threads ------------------------------------------------------------------

#[test]
fn fresh_thread_stack_respects_fill_attributes() {
    let mut r = Rig::new();
    const SIZE: usize = 0x450; // Valid stack with padding in the allocator's final block.
    let create = |r: &mut Rig, attr, size| {
        r.k.create_thread(0x0200_0000 | attr, 0, 0x20000, size, 40, 0)
    };
    assert_eq!(create(&mut r, 0, 0x12f), Err(KE_ILLEGAL_STACKSIZE));
    assert_eq!(create(&mut r, 1, 0x400), Err(KE_ILLEGAL_ATTR));
    for (attr, expected) in [(0, 0xFF), (TH_NO_FILLSTACK, 0x35), (TH_CLEAR_STACK, 0)] {
        let id = create(&mut r, attr, SIZE as u32).unwrap();
        let i = r.k.thread_ix(id).unwrap();
        let base = r.k.k.threads[i].stack as usize;
        let ram = &mut r.k.iop.hw.ram;
        assert!(ram[base..base + SIZE].iter().all(|&b| b == expected));
        assert_eq!(ram[base + SIZE], 0);
        ram[base..base + SIZE].fill(0x35);
        r.k.k.threads.remove(i);
        r.k.free(base as u32);
    }
    // Cold Fear's sound library asks for less than 0x400 bytes.
    assert!(create(&mut r, 0, 0x130).is_ok());
}

#[test]
fn threads_run_by_priority() {
    let mut a = Asm::new();
    a.imports("thbase", &[CREATE_THREAD, START_THREAD]);
    let append = emit_append(&mut a);
    let th = emit_append_thread(&mut a, append);
    let entry = a.at();
    a.prologue();
    emit_spawn(&mut a, th, 40, 0, 0x40);
    emit_spawn(&mut a, th, 20, 1, 0x20);
    emit_spawn(&mut a, th, 30, 2, 0x30);
    a.li(A0, 0x08);
    a.jal(append);
    a.li(V0, 0);
    a.epilogue();
    let mut r = Rig::new();
    let id = r.start(&a.irx("prio", entry));
    r.run(20_000);
    assert_eq!(r.log(id), vec![0x08, 0x20, 0x30, 0x40]);
    assert!(
        r.k.k.threads.iter().all(|t| t.status == THS_DORMANT),
        "all threads ended"
    );
}

#[test]
fn semaphore_signal_preempts_lower_priority() {
    let mut a = Asm::new();
    a.imports("thbase", &[CREATE_THREAD, START_THREAD]);
    a.imports("thsemap", &[CREATE_SEMA, SIGNAL_SEMA, WAIT_SEMA]);
    let append = emit_append(&mut a);
    // Waiter (prio 10): WaitSema(sema); append(1).
    let waiter = a.at();
    a.prologue();
    a.la(T0, SCRATCH + 0x60);
    a.lw(A0, T0, 0);
    a.call("thsemap", WAIT_SEMA);
    a.li(A0, 1);
    a.jal(append);
    a.epilogue();
    // Signaller (prio 20): append(0x10); SignalSema; append(2).
    let signaller = a.at();
    a.prologue();
    a.li(A0, 0x10);
    a.jal(append);
    a.la(T0, SCRATCH + 0x60);
    a.lw(A0, T0, 0);
    a.call("thsemap", SIGNAL_SEMA);
    a.li(A0, 2);
    a.jal(append);
    a.epilogue();
    let entry = a.at();
    a.prologue();
    a.la(A0, SCRATCH + 0x40);
    a.sw(ZERO, A0, 0);
    a.sw(ZERO, A0, 4);
    a.sw(ZERO, A0, 8);
    a.li(T0, 1);
    a.sw(T0, A0, 12);
    a.call("thsemap", CREATE_SEMA);
    a.la(T0, SCRATCH + 0x60);
    a.sw(V0, T0, 0);
    emit_spawn(&mut a, waiter, 10, 0, 0);
    emit_spawn(&mut a, signaller, 20, 1, 0);
    a.li(V0, 0);
    a.epilogue();
    let mut r = Rig::new();
    let id = r.start(&a.irx("sema", entry));
    r.run(20_000);
    assert_eq!(
        r.log(id),
        vec![0x10, 1, 2],
        "the waiter preempts the signaller at once"
    );
}

#[test]
fn event_flag_and_message_box_wake_their_waiters() {
    let mut a = Asm::new();
    a.imports("thbase", &[CREATE_THREAD, START_THREAD]);
    a.imports("thevent", &[CREATE_EVF, SET_EVF, WAIT_EVF]);
    a.imports("thmsgbx", &[CREATE_MBX, SEND_MBX, RECEIVE_MBX]);
    let append = emit_append(&mut a);
    // Evf waiter: WaitEventFlag(evf, 0x6, AND, &res); append(res).
    let ew = a.at();
    a.prologue();
    a.la(T0, SCRATCH + 0x60);
    a.lw(A0, T0, 0);
    a.li(A1, 6);
    a.li(A2, 0);
    a.la(A3, SCRATCH + 0x70);
    a.call("thevent", WAIT_EVF);
    a.la(T0, SCRATCH + 0x70);
    a.lw(A0, T0, 0);
    a.jal(append);
    a.epilogue();
    // Mbx receiver: ReceiveMbx(&msg, mbx); append(msg[1]).
    let mr = a.at();
    a.prologue();
    a.la(A0, SCRATCH + 0x74);
    a.la(T0, SCRATCH + 0x64);
    a.lw(A1, T0, 0);
    a.call("thmsgbx", RECEIVE_MBX);
    a.la(T0, SCRATCH + 0x74);
    a.lw(T1, T0, 0);
    a.lw(A0, T1, 8);
    a.jal(append);
    a.epilogue();
    // Driver (prio 30): set 2 (no wake), set 4 (wake), send message.
    let drv = a.at();
    a.prologue();
    a.la(T0, SCRATCH + 0x60);
    a.lw(A0, T0, 0);
    a.li(A1, 2);
    a.call("thevent", SET_EVF);
    a.li(A0, 0xD1);
    a.jal(append);
    a.la(T0, SCRATCH + 0x60);
    a.lw(A0, T0, 0);
    a.li(A1, 4);
    a.call("thevent", SET_EVF);
    a.la(T0, SCRATCH + 0x64);
    a.lw(A0, T0, 0);
    a.la(A1, SCRATCH + 0x78 - 8);
    a.li(T0, 0x77);
    a.sw(T0, A1, 8);
    a.call("thmsgbx", SEND_MBX);
    a.li(A0, 0xD2);
    a.jal(append);
    a.epilogue();
    let entry = a.at();
    a.prologue();
    a.la(A0, SCRATCH + 0x40);
    a.sw(ZERO, A0, 0);
    a.sw(ZERO, A0, 4);
    a.sw(ZERO, A0, 8);
    a.call("thevent", CREATE_EVF);
    a.la(T0, SCRATCH + 0x60);
    a.sw(V0, T0, 0);
    a.la(A0, SCRATCH + 0x40);
    a.call("thmsgbx", CREATE_MBX);
    a.la(T0, SCRATCH + 0x64);
    a.sw(V0, T0, 0);
    emit_spawn(&mut a, ew, 10, 0, 0);
    emit_spawn(&mut a, mr, 11, 1, 0);
    emit_spawn(&mut a, drv, 30, 2, 0);
    a.li(V0, 0);
    a.epilogue();
    let mut r = Rig::new();
    let id = r.start(&a.irx("evfmbx", entry));
    r.run(40_000);
    assert_eq!(r.log(id), vec![0xD1, 6, 0x77, 0xD2]);
}

#[test]
fn delay_thread_wakes_after_its_time() {
    let mut a = Asm::new();
    a.imports("thbase", &[CREATE_THREAD, START_THREAD, DELAY_THREAD]);
    let append = emit_append(&mut a);
    let th = a.at();
    a.prologue();
    a.li(A0, 1000);
    a.call("thbase", DELAY_THREAD);
    a.li(A0, 0x5A);
    a.jal(append);
    a.epilogue();
    let entry = a.at();
    a.prologue();
    emit_spawn(&mut a, th, 20, 0, 0);
    a.li(V0, 0);
    a.epilogue();
    let mut r = Rig::new();
    let id = r.start(&a.irx("delay", entry));
    r.run(30_000);
    assert!(r.log(id).is_empty(), "1 ms has not passed");
    r.run(20_000);
    assert_eq!(r.log(id), vec![0x5A]);
}

// ---- interrupts ------------------------------------------------------------------

#[test]
fn interrupt_handlers_run_on_their_line() {
    let mut a = Asm::new();
    a.imports("intrman", &[REGISTER_INTR, ENABLE_INTR]);
    let append = emit_append(&mut a);
    let handler = a.at();
    a.prologue();
    a.jal(append);
    a.li(V0, 1);
    a.epilogue();
    let entry = a.at();
    a.prologue();
    a.li(A0, crate::iop_bus::IOP_INT_RTC5);
    a.li(A1, 1);
    a.la(A2, handler);
    a.li(A3, 0x99);
    a.call("intrman", REGISTER_INTR);
    a.li(A0, crate::iop_bus::IOP_INT_RTC5);
    a.call("intrman", ENABLE_INTR);
    a.li(V0, 0);
    a.epilogue();
    let mut r = Rig::new();
    let id = r.start(&a.irx("intr", entry));
    r.run(5_000);
    assert!(r.log(id).is_empty());
    r.k.iop.hw.intc.raise(crate::iop_bus::IOP_INT_RTC5);
    r.run(2_000);
    assert_eq!(
        r.log(id),
        vec![0x99],
        "handler called once with its argument"
    );
    assert_eq!(
        r.k.iop.hw.intc.stat & 1 << crate::iop_bus::IOP_INT_RTC5,
        0,
        "line acknowledged"
    );
    // A real timer: timer 5 reaching its target raises the line.
    let t = &mut r.k.iop.hw.timers[5];
    t.count = 0;
    t.target = 100;
    t.mode = crate::iop_bus::TM_IRQ_TARGET | crate::iop_bus::TM_NOREQ;
    r.run(2_000);
    assert_eq!(r.log(id), vec![0x99, 0x99]);
}

/// Regression: SetupHardTimer(id, source, mode, prescale) takes the
/// prescale in its fourth argument and TC_SYSCLOCK (1) is the internal
/// clock: Dororo's sound driver (compare 0x2D0, prescale 256 = 5 ms) was
/// woken 256x too often and starved every lower-priority thread.
#[test]
fn hard_timers_count_with_their_prescale() {
    let mut a = Asm::new();
    a.imports("timrman", &[4, 20, 22, 23]);
    let append = emit_append(&mut a);
    let handler = a.at();
    a.prologue();
    a.jal(append);
    a.li(V0, 0x10);
    a.epilogue();
    let entry = a.at();
    a.prologue();
    a.li(A0, 1);
    a.li(A1, 32);
    a.li(A2, 256);
    a.call("timrman", 4);
    a.addu(S0, V0, ZERO);
    a.addu(A0, S0, ZERO);
    a.li(A1, 1);
    a.li(A2, 0);
    a.li(A3, 256);
    a.call("timrman", 22);
    a.addu(A0, S0, ZERO);
    a.li(A1, 0x10);
    a.la(A2, handler);
    a.li(A3, 0x7E);
    a.call("timrman", 20);
    a.addu(A0, S0, ZERO);
    a.call("timrman", 23);
    a.li(V0, 0);
    a.epilogue();
    let mut r = Rig::new();
    let id = r.start(&a.irx("timer", entry));
    r.run(0x10 * 256 - 400);
    assert!(
        r.log(id).is_empty(),
        "compare 0x10 at 1/256 is 4096 cycles away"
    );
    r.run(1_000);
    assert_eq!(r.log(id), vec![0x7E]);
    r.run(0x10 * 256);
    assert_eq!(r.log(id), vec![0x7E, 0x7E], "periodic");
}

// ---- libraries between modules ----------------------------------------------

#[test]
fn library_exports_link_between_modules() {
    // Module 1 exports "testlib" with function 4 = append(a0).
    let mut a = Asm::new();
    a.imports("loadcore", &[REGISTER_LIB]);
    let append = emit_append(&mut a);
    let table = a.at();
    a.i(loader::EXPORT_MAGIC);
    a.i(0);
    a.i(0x0101);
    a.i(u32::from_le_bytes(*b"test"));
    a.i(u32::from_le_bytes(*b"lib\0"));
    for _ in 0..4 {
        a.i(0);
    }
    // Function pointer 4 (relocated R_MIPS_32): the append routine.
    let fp = a.at();
    a.relocs.push((fp, crate::elf::R_MIPS_32));
    a.i(append);
    // A zero word would end the table: patch slots 0-3 to non-zero.
    for k in 0..4 {
        a.w[(table / 4 + 5 + k) as usize] = append;
        a.relocs.push((table + 20 + 4 * k, crate::elf::R_MIPS_32));
    }
    a.i(0);
    let entry = a.at();
    a.prologue();
    a.la(A0, table);
    a.call("loadcore", REGISTER_LIB);
    a.li(V0, 0);
    a.epilogue();
    let mut r = Rig::new();
    let m1 = r.start(&a.irx("exporter", entry));
    r.run(5_000);
    assert_eq!(r.k.k.libs.len(), 1);
    assert_eq!(r.k.k.libs[0].name, "testlib");
    // Module 2 imports testlib #4 and calls it with 0x1234.
    let mut b = Asm::new();
    b.imports("testlib", &[4]);
    let entry = b.at();
    b.prologue();
    b.li(A0, 0x1234);
    b.call("testlib", 4);
    b.li(V0, 0);
    b.epilogue();
    let m2 = r.start(&b.irx("importer", entry));
    let b2 = r.base(m2);
    assert_eq!(
        r.k.r32(b2 + b.stub("testlib", 4)),
        j_insn(r.base(m1) + append),
        "linked to the export"
    );
    r.run(5_000);
    assert_eq!(r.log(m1), vec![0x1234], "module 2 ran module 1's function");
}

// ---- SIF RPC ---------------------------------------------------------------------

/// A module serving RPC 0x00C0FFEE: its function adds 1 to the first word
/// of the receive buffer and returns the buffer.
fn rpc_module() -> Vec<u8> {
    let mut a = Asm::new();
    a.imports("thbase", &[CREATE_THREAD, START_THREAD]);
    a.imports(
        "sifcmd",
        &[SIF_REGISTER_RPC, SIF_SET_RPC_QUEUE, SIF_RPC_LOOP],
    );
    let func = a.at();
    a.lw(T0, A1, 0);
    a.addiu(T0, T0, 1);
    a.sw(T0, A1, 0);
    a.addu(V0, A1, ZERO);
    a.jr(RA);
    // Server thread: queue, register, loop.
    let th = a.at();
    a.prologue();
    a.addiu(SP, SP, -32);
    a.la(A0, SCRATCH + 0x100);
    a.li(A1, 0);
    a.call("sifcmd", SIF_SET_RPC_QUEUE);
    a.la(A0, SCRATCH + 0x40);
    a.li(A1, 0x00C0_FFEE);
    a.la(A2, func);
    a.la(A3, SCRATCH + 0x140);
    a.sw(ZERO, SP, 16);
    a.sw(ZERO, SP, 20);
    a.la(T0, SCRATCH + 0x100);
    a.sw(T0, SP, 24);
    a.call("sifcmd", SIF_REGISTER_RPC);
    a.la(A0, SCRATCH + 0x100);
    a.call("sifcmd", SIF_RPC_LOOP);
    a.addiu(SP, SP, 32);
    a.epilogue();
    let entry = a.at();
    a.prologue();
    emit_spawn(&mut a, th, 30, 6, 0);
    a.li(V0, 0);
    a.epilogue();
    a.irx("rpcsrv", entry)
}

#[test]
fn sif_rpc_round_trip_with_a_module_server() {
    let mut r = Rig::new();
    ee_init(&mut r);
    r.run(100);
    let id = r.start(&rpc_module());
    r.run(10_000);
    let base = r.base(id);
    // Bind.
    r.send(
        CMD_BUF,
        &[
            0x24,
            0,
            crate::iop_hle::SIF_CMD_RPC_BIND,
            0,
            7,
            0x1234,
            1,
            0xCD00,
            0x00C0_FFEE,
        ],
    );
    r.run(RPC_LATENCY + 200);
    let bl = r.blocks();
    let (addr, irq, p) = bl.last().unwrap().clone();
    assert_eq!((addr, irq), (EE_BUF, true));
    assert_eq!(p[2], crate::iop_hle::SIF_CMD_RPC_END);
    assert_eq!(p[8], crate::iop_hle::SIF_CMD_RPC_BIND);
    assert_eq!(p[9], base + SCRATCH + 0x40, "sd");
    assert_eq!(p[10], base + SCRATCH + 0x140, "buf");
    let (sd, buf) = (p[9], p[10]);
    // Call: send data to buf, then the call packet (recv at EE 0x200000).
    r.out.clear();
    r.send(buf, &[41, 0, 0, 0]);
    r.send(
        CMD_BUF,
        &[
            0x38,
            0,
            crate::iop_hle::SIF_CMD_RPC_CALL,
            0,
            8,
            0x1234,
            2,
            0xCD00,
            3,
            16,
            0x20_0000,
            16,
            0,
            sd,
        ],
    );
    r.run(5_000);
    let bl = r.blocks();
    assert_eq!(bl.len(), 2, "reply data then the end packet");
    assert_eq!(bl[0].0, 0x20_0000);
    assert_eq!(bl[0].2[0], 42, "the module's function ran");
    assert_eq!(bl[1].2[8], crate::iop_hle::SIF_CMD_RPC_CALL);
    assert_eq!(bl[1].2[4..8], [8, 0x1234, 2, 0xCD00]);
    // The server thread waits in its loop again; a second call works.
    r.out.clear();
    r.send(buf, &[99, 0, 0, 0]);
    r.send(
        CMD_BUF,
        &[
            0x38,
            0,
            crate::iop_hle::SIF_CMD_RPC_CALL,
            0,
            9,
            0x1234,
            3,
            0xCD00,
            3,
            16,
            0x20_0000,
            16,
            0,
            sd,
        ],
    );
    r.run(5_000);
    assert_eq!(r.blocks()[0].2[0], 100);

    // Two calls share one receive buffer in the same FIFO burst. Each
    // must read its own argument and release only its own packet.
    r.out.clear();
    for i in 0..2 {
        let pkt = 0x2021_0000 + 64 * i;
        r.send(buf, &[17 + i, 0, 0, 0]);
        r.send(
            CMD_BUF,
            &[
                0x40, 0, crate::iop_hle::SIF_CMD_RPC_CALL, 0,
                0x20005 + (i << 16), pkt, 4 + i, 0xCD00,
                3, 16, 0x20_0000 + 16 * i, 16, 0, sd,
            ],
        );
    }
    r.run(5_000);
    let bl = r.blocks();
    assert_eq!(bl.len(), 4);
    assert_eq!(bl[0].2[0], 18);
    assert_eq!(bl[1], (0x21_0010, false, vec![0x20004, 0x2021_0000, 0, 0xCD00]));
    assert_eq!(bl[2].2[0], 19);
    assert_eq!(bl[3], (0x21_0050, false, vec![0x30004, 0x2021_0040, 0, 0xCD00]));
}

/// Regression: a server thread that polls sceSifGetNextRequest and sleeps
/// (Final Fantasy X's sound driver) must be woken when a call arrives; it
/// slept forever and the EE waited for the answer.
#[test]
fn rpc_queue_thread_is_woken_for_get_next_request_servers() {
    let mut a = Asm::new();
    a.imports("thbase", &[CREATE_THREAD, START_THREAD, 20, 24]);
    a.imports("sifcmd", &[SIF_REGISTER_RPC, SIF_SET_RPC_QUEUE, 20, 21]);
    let func = a.at();
    a.lw(T0, A1, 0);
    a.addiu(T0, T0, 5);
    a.sw(T0, A1, 0);
    a.addu(V0, A1, ZERO);
    a.jr(RA);
    let th = a.at();
    a.prologue();
    a.addiu(SP, SP, -32);
    a.call("thbase", 20);
    a.la(A0, SCRATCH + 0x100);
    a.addu(A1, V0, ZERO);
    a.call("sifcmd", SIF_SET_RPC_QUEUE);
    a.la(A0, SCRATCH + 0x40);
    a.li(A1, 0x00C0_FFEE);
    a.la(A2, func);
    a.la(A3, SCRATCH + 0x140);
    a.sw(ZERO, SP, 16);
    a.sw(ZERO, SP, 20);
    a.la(T0, SCRATCH + 0x100);
    a.sw(T0, SP, 24);
    a.call("sifcmd", SIF_REGISTER_RPC);
    let top = a.at();
    a.la(A0, SCRATCH + 0x100);
    a.call("sifcmd", 20);
    a.addu(A0, V0, ZERO);
    // No request: sleep, then look again.
    a.i(0x1400_0000 | A0 << 21 | 5);
    a.i(0);
    a.call("thbase", 24);
    a.beq_back(ZERO, ZERO, top);
    a.call("sifcmd", 21);
    a.beq_back(ZERO, ZERO, top);
    let entry = a.at();
    a.prologue();
    emit_spawn(&mut a, th, 30, 6, 0);
    a.li(V0, 0);
    a.epilogue();
    let mut r = Rig::new();
    ee_init(&mut r);
    let id = r.start(&a.irx("pollsrv", entry));
    r.run(10_000);
    let base = r.base(id);
    let sd = base + SCRATCH + 0x40;
    let buf = base + SCRATCH + 0x140;
    for (n, v) in [(1u32, 10u32), (2, 20)] {
        r.out.clear();
        r.send(buf, &[v, 0, 0, 0]);
        r.send(
            CMD_BUF,
            &[
                0x38,
                0,
                crate::iop_hle::SIF_CMD_RPC_CALL,
                0,
                n,
                0,
                n,
                0xCD00,
                1,
                16,
                0x20_0000,
                16,
                0,
                sd,
            ],
        );
        r.run(5_000);
        assert_eq!(r.ee_words(0x20_0000).expect("answer")[0], v + 5, "call {n}");
    }
}

#[test]
fn unregistered_servers_bind_as_zero_and_rom_services_are_built_in() {
    let mut r = Rig::new();
    ee_init(&mut r);
    r.send(
        CMD_BUF,
        &[
            0x24,
            0,
            crate::iop_hle::SIF_CMD_RPC_BIND,
            0,
            1,
            0,
            0,
            0xAB00,
            0x0000_DEB1,
        ],
    );
    r.send(
        CMD_BUF,
        &[
            0x24,
            0,
            crate::iop_hle::SIF_CMD_RPC_BIND,
            0,
            2,
            0,
            0,
            0xAC00,
            0x8000_0100,
        ],
    );
    r.run(RPC_LATENCY * 3);
    let packets: Vec<Vec<u32>> = r
        .blocks()
        .into_iter()
        .filter(|b| b.0 == EE_BUF)
        .map(|b| b.2)
        .collect();
    assert_eq!(packets.len(), 2);
    let unknown = packets.iter().find(|p| p[7] == 0xAB00).unwrap();
    assert_eq!(unknown[9], 0, "no server yet: the client binds again later");
    let pad = packets.iter().find(|p| p[7] == 0xAC00).unwrap();
    assert_eq!(
        Some(pad[9]),
        sifk::BUILTIN_SIDS
            .iter()
            .position(|&s| s == 0x8000_0100)
            .map(|i| KSD_BASE + 0x40 * i as u32),
        "pad server answered by the built-in padman"
    );
}

#[test]
fn loadfile_rpc_loads_and_starts_a_module_from_iop_memory() {
    let mut r = Rig::new();
    ee_init(&mut r);
    // The EE put the IRX into IOP memory (iopheap + SIF DMA).
    let mut a = Asm::new();
    let append = emit_append(&mut a);
    let entry = a.at();
    a.prologue();
    a.li(A0, 0xBEEF);
    a.jal(append);
    a.li(V0, 0);
    a.epilogue();
    let irx = a.irx("bufmod", entry);
    let at = r.k.alloc(0, irx.len() as u32, 0);
    r.k.wbytes(at, &irx);
    r.send(
        CMD_BUF,
        &[
            0x24,
            0,
            crate::iop_hle::SIF_CMD_RPC_BIND,
            0,
            1,
            0,
            0,
            0xAB00,
            sifk::SID_LOADFILE,
        ],
    );
    r.run(RPC_LATENCY + 200);
    let p = r.blocks().last().unwrap().2.clone();
    let (sd, buf) = (p[9], p[10]);
    r.out.clear();
    r.send(buf, &[at, 0, 0, 0]);
    r.send(
        CMD_BUF,
        &[
            0x38,
            0,
            crate::iop_hle::SIF_CMD_RPC_CALL,
            0,
            2,
            0,
            0,
            0xAB00,
            6,
            16,
            0x30_0000,
            8,
            0,
            sd,
        ],
    );
    r.run(RPC_LATENCY + 20_000);
    let data = r.ee_words(0x30_0000).expect("reply data");
    let id = data[0];
    assert!(id as i32 > 0, "module id");
    assert_eq!(data[1], 0, "RESIDENT_END");
    assert_eq!(r.log(id), vec![0xBEEF], "its start routine ran on the IOP");
}

/// Games reach the memory functions of the IOP kernel through the heap server
/// too, beside its own three. One got no buffer for its sound data and tried
/// for ever.
#[test]
fn the_heap_server_answers_the_kernel_memory_functions() {
    let mut r = Rig::new();
    ee_init(&mut r);
    r.send(CMD_BUF, &[0x24, 0, crate::iop_hle::SIF_CMD_RPC_BIND, 0, 1, 0, 0, 0xAB00, 0x8000_0003]);
    r.run(RPC_LATENCY + 200);
    let p = r.blocks().last().unwrap().2.clone();
    let (sd, buf) = (p[9], p[10]);
    let call = |r: &mut Rig, function: u32, args: [u32; 3]| {
        r.out.clear();
        r.send(buf, &[args[0], args[1], args[2], 0]);
        r.send(CMD_BUF, &[0x38, 0, crate::iop_hle::SIF_CMD_RPC_CALL, 0, 2, 0, 0, 0xAB00, function, 16, 0x30_0000, 4, 0, sd]);
        r.run(RPC_LATENCY + 20_000);
        r.ee_words(0x30_0000).expect("reply data")[0]
    };
    let before = call(&mut r, 8, [0; 3]);
    let at = call(&mut r, 4, [0x5_8000, 0, 0]);
    assert!(at != 0 && at & 0xFF == 0, "a block of the size asked for: {at:#x}");
    assert_eq!(call(&mut r, 8, [0; 3]), before - 0x5_8000);
    assert!(call(&mut r, 7, [0; 3]) <= before - 0x5_8000);
    assert_eq!(call(&mut r, 9, [at + 0x1234, 0, 0]), at);
    assert_eq!(call(&mut r, 10, [at, 0, 0]), 0x5_8000);
    assert_eq!(call(&mut r, 5, [at, 0, 0]), 0);
    assert_eq!(call(&mut r, 8, [0; 3]), before);
    assert_eq!(call(&mut r, 6, [0; 3]), 0x20_0000);
}

// ---- devices --------------------------------------------------------------------

#[test]
fn libsd_calls_reach_the_spu2_registers() {
    let mut a = Asm::new();
    a.imports("libsd", &[4, SD_SET_PARAM, SD_SET_ADDR]);
    let entry = a.at();
    a.prologue();
    a.li(A0, 0);
    a.call("libsd", 4);
    // Core 1, voice 3 pitch = 0x1234.
    a.li(A0, 1 | 3 << 1 | 2 << 8);
    a.li(A1, 0x1234);
    a.call("libsd", SD_SET_PARAM);
    // Core 0, voice 2 start address = byte 0x24680.
    a.li(A0, 2 << 1 | 0x20 << 8);
    a.li(A1, 0x24680);
    a.call("libsd", SD_SET_ADDR);
    a.li(V0, 0);
    a.epilogue();
    let mut r = Rig::new();
    r.start(&a.irx("sdtest", entry));
    r.run(10_000);
    let s = &mut r.k.iop.hw.spu2.0;
    assert_eq!(
        s.read16(0x400 + 3 * 0x10 + 4),
        0x1234,
        "PITCH of core 1 voice 3"
    );
    assert_eq!(
        s.read16(0x1C0 + 2 * 0xC),
        0x1,
        "SSA high (halfword address 0x12340)"
    );
    assert_eq!(s.read16(0x1C0 + 2 * 0xC + 2), 0x2340);
}

/// sceSetSliceDMA + sceStartDMA program and start an IOP DMA channel the
/// way a disc SIO2MAN drives channels 11 / 12.
#[test]
fn dmacman_slices_start_the_channel() {
    let mut a = Asm::new();
    a.imports("dmacman", &[28, 32]);
    let entry = a.at();
    a.prologue();
    a.addiu(SP, SP, -32);
    a.li(A0, 4);
    a.li(A1, 0x5000);
    a.li(A2, 0x10);
    a.li(A3, 2);
    a.li(T0, 1);
    a.sw(T0, SP, 16);
    a.call("dmacman", 28);
    a.li(A0, 4);
    a.call("dmacman", 32);
    a.addiu(SP, SP, 32);
    a.li(V0, 0);
    a.epilogue();
    let mut r = Rig::new();
    r.start(&a.irx("dmatest", entry));
    r.run(5_000);
    let ch = &r.k.iop.hw.dma.ch[crate::iop_bus::IOP_CH_SPU0];
    assert_eq!(
        ch.chcr & crate::iop_bus::IOP_CHCR_START,
        0,
        "the SPU2 channel ran to completion"
    );
    assert_eq!(ch.madr, 0x5000 + 4 * 0x20);
}

/// Regression: intrman numbers DMA channels 7-12 from 0x28 (0x27 is the
/// DMA bus error, ps2sdk `intrman.h`). Contra's disc LIBSD registered its
/// SPU2 core 1 transfer handler on 0x28 and enabled 0x28: the kernel took
/// that for channel 8, so the channel 7 completion was never flagged nor
/// handled, its sound thread waited for the transfer forever and the
/// game sat on "NOW LOADING...".
#[test]
fn dma_channel_7_completion_reaches_the_handler_of_line_0x28() {
    for ch in 0..13 {
        assert_eq!(intr_line_dma(dma_intr_line(ch)), Some(ch));
    }
    assert_eq!(dma_intr_line(4), 0x24);
    assert_eq!(dma_intr_line(7), 0x28);
    assert_eq!(dma_intr_line(12), 0x2D);
    assert_eq!(intr_line_dma(0x27), None, "bus error line");
    let mut a = Asm::new();
    a.imports("intrman", &[REGISTER_INTR, ENABLE_INTR]);
    a.imports("dmacman", &[28, 32]);
    let append = emit_append(&mut a);
    let handler = a.at();
    a.prologue();
    a.jal(append);
    a.li(V0, 1);
    a.epilogue();
    let entry = a.at();
    a.prologue();
    a.addiu(SP, SP, -32);
    for (line, arg) in [(0x27, 0x27), (0x28, 0x77)] {
        a.li(A0, line);
        a.li(A1, 1);
        a.la(A2, handler);
        a.li(A3, arg);
        a.call("intrman", REGISTER_INTR);
        a.li(A0, line);
        a.call("intrman", ENABLE_INTR);
    }
    // SPU2 core 1 (channel 7): 2 blocks of 0x10 words from 0x5000.
    a.li(A0, crate::iop_bus::IOP_CH_SPU1 as u32);
    a.li(A1, 0x5000);
    a.li(A2, 0x10);
    a.li(A3, 2);
    a.li(T0, 1);
    a.sw(T0, SP, 16);
    a.call("dmacman", 28);
    a.li(A0, crate::iop_bus::IOP_CH_SPU1 as u32);
    a.call("dmacman", 32);
    a.addiu(SP, SP, 32);
    a.li(V0, 0);
    a.epilogue();
    let mut r = Rig::new();
    let id = r.start(&a.irx("dma7", entry));
    r.run(20_000);
    let d = &r.k.iop.hw.dma;
    assert_eq!(d.ch[crate::iop_bus::IOP_CH_SPU1].chcr & crate::iop_bus::IOP_CHCR_START, 0, "channel 7 ran");
    assert_ne!(d.dicr2 & 1 << 16, 0, "EnableIntr(0x28) enables channel 7");
    assert_eq!(d.dicr2 & 1 << 17, 0, "not channel 8");
    assert_eq!(r.log(id), vec![0x77], "the handler of 0x28 ran once, the bus error one never");
}

/// A plain image of `sectors` 2048-byte sectors (sector n filled with n).
fn temp_disc(name: &str, sectors: u32) -> crate::disc::Disc {
    let dir = std::env::temp_dir().join(format!("aruanps2-iopk-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("disc.iso");
    let mut b = Vec::new();
    for s in 0..sectors {
        b.extend(std::iter::repeat_n(s as u8, 2048));
    }
    std::fs::write(&p, &b).unwrap();
    let d = crate::disc::Disc::open(&p).expect("disc");
    let _ = std::fs::remove_dir_all(&dir);
    d
}

#[test]
fn cdvdman_seek_is_exclusive_and_reports_completion_without_data_dma() {
    const SEEK: u32 = 7;
    const CALLBACK: u32 = 37;
    let mut a = Asm::new();
    a.imports("cdvdman", &[SEEK, CALLBACK]);
    let append = emit_append(&mut a);
    let entry = a.at();
    a.prologue();
    a.la(A0, append);
    a.call("cdvdman", CALLBACK);
    for sector in [50, 20] {
        a.li(A0, sector);
        a.call("cdvdman", SEEK);
        a.addu(A0, V0, ZERO);
        a.jal(append);
    }
    a.li(V0, 0);
    a.epilogue();
    let mut r = Rig::new();
    r.disc = Some(temp_disc("seek", 64));
    let id = r.start(&a.irx("seek", entry));
    r.run(10_000);
    assert_eq!(r.log(id), vec![1, 0]);
    assert!(r.k.k.cd.busy);
    r.run(crate::cdvd::SEEK_CYCLES + crate::cdvd::SPIN_UP_CYCLES);
    assert_eq!(r.log(id), vec![1, 0, 4]);
    assert_eq!(r.k.k.cd.next_lba, 50);
    assert!(!r.k.k.cd.busy);
    assert_eq!(r.k.k.cd.reads, 0);
}

#[test]
fn cdvdman_reads_sectors_with_the_drive_timing() {
    let mut a = Asm::new();
    a.imports("thbase", &[CREATE_THREAD, START_THREAD]);
    a.imports("cdvdman", &[CD_READ, CD_SYNC]);
    let append = emit_append(&mut a);
    let th = a.at();
    a.prologue();
    a.li(A0, 20);
    a.li(A1, 2);
    a.li(A2, 0x0019_0000);
    a.la(A3, SCRATCH + 0x90);
    a.call("cdvdman", CD_READ);
    a.addu(A0, V0, ZERO);
    a.jal(append);
    a.li(A0, 0);
    a.call("cdvdman", CD_SYNC);
    a.li(A0, 0xCD);
    a.jal(append);
    a.epilogue();
    let entry = a.at();
    a.prologue();
    emit_spawn(&mut a, th, 20, 0, 0);
    a.li(V0, 0);
    a.epilogue();
    let mut r = Rig::new();
    r.disc = Some(temp_disc("cd", 64));
    let id = r.start(&a.irx("cdtest", entry));
    r.run(10_000);
    assert_eq!(
        r.log(id),
        vec![1],
        "read started, the thread waits in sceCdSync"
    );
    assert_eq!(r.k.r8(0x0019_0000), 0, "no data before the drive delivers");
    r.run(crate::cdvd::SEEK_CYCLES + 2 * IOP_HZ * 2048 / crate::cdvd::CD_RATE);
    assert_eq!(r.log(id), vec![1, 0xCD]);
    assert_eq!(r.k.r8(0x0019_0000), 20);
    assert_eq!(r.k.r8(0x0019_0000 + 2048), 21);
}

/// Whole sectors for an address that channel 3 cannot name.
#[test]
fn whole_sectors_reach_an_odd_address() {
    const TO: u32 = 0x0019_0003;
    let mut a = Asm::new();
    a.imports("cdvdman", &[CD_READ]);
    let entry = a.at();
    a.prologue();
    a.li(A0, 20);
    a.li(A1, 2);
    a.li(A2, TO);
    a.la(A3, SCRATCH + 0x90);
    a.call("cdvdman", CD_READ);
    a.li(V0, 0);
    a.epilogue();
    let mut r = Rig::new();
    r.disc = Some(temp_disc("odd", 64));
    r.k.w32(TO & !3, 0xEEEE_EEEE);
    r.k.w32(TO + 4096 & !3, 0xEEEE_EEEE);
    r.start(&a.irx("oddtest", entry));
    r.run(10_000 + crate::cdvd::SEEK_CYCLES + 2 * IOP_HZ * 2048 / crate::cdvd::CD_RATE);
    assert!(!r.k.k.cd.busy);
    let got: Vec<u8> = (0..4100).map(|i| r.k.r8((TO & !3) + i)).collect();
    assert_eq!(got[..3], [0xEE; 3], "nothing below the buffer");
    assert!(got[3..2051].iter().all(|&b| b == 20));
    assert!(got[2051..4099].iter().all(|&b| b == 21));
    assert_eq!(got[4099], 0xEE, "nothing behind it");
}

#[test]
fn cdvdman_tells_how_far_a_running_read_is() {
    // A thread reads three sectors and logs sceCdGetReadPos every 100 us.
    let mut a = Asm::new();
    a.imports("thbase", &[CREATE_THREAD, START_THREAD, DELAY_THREAD]);
    a.imports("cdvdman", &[CD_READ, CD_GET_READ_POS]);
    let append = emit_append(&mut a);
    let th = a.at();
    a.prologue();
    a.li(A0, 20);
    a.li(A1, 3);
    a.li(A2, 0x0019_0000);
    a.la(A3, SCRATCH + 0x90);
    a.call("cdvdman", CD_READ);
    let again = a.at();
    a.call("cdvdman", CD_GET_READ_POS);
    a.addu(A0, V0, ZERO);
    a.jal(append);
    a.li(A0, 100);
    a.call("thbase", DELAY_THREAD);
    a.beq_back(ZERO, ZERO, again);
    let entry = a.at();
    a.prologue();
    emit_spawn(&mut a, th, 20, 0, 0);
    a.li(V0, 0);
    a.epilogue();
    let mut r = Rig::new();
    r.disc = Some(temp_disc("pos", 64));
    let id = r.start(&a.irx("cdpos", entry));
    // Past the seek, with the counter of the log reset now and then.
    let mut seen = Vec::new();
    let at = r.base(id) + LOG;
    for _ in 0..(crate::cdvd::SEEK_CYCLES + 4 * IOP_HZ * 2048 / crate::cdvd::CD_RATE) / 50_000 + 1 {
        r.run(50_000);
        seen.extend(r.log(id));
        r.k.w32(at, 0);
    }
    assert!(seen.is_sorted_by(|a, b| a <= b || *b == 0), "{seen:?}");
    seen.dedup();
    assert_eq!(seen, [0, 2048, 4096, 0], "bytes in the buffer, 0 once it is over");
}

#[test]
fn a_card_passes_its_authentication_when_it_is_in() {
    let mut a = Asm::new();
    a.imports("secrman", &[SECR_AUTH_CARD]);
    let append = emit_append(&mut a);
    let entry = a.at();
    a.prologue();
    for (port, slot) in [(2, 0), (3, 0), (2, 1), (0, 0)] {
        a.li(A0, port);
        a.li(A1, slot);
        a.li(A2, 0);
        a.call("secrman", SECR_AUTH_CARD);
        a.addu(A0, V0, ZERO);
        a.jal(append);
    }
    a.li(V0, 1);
    a.epilogue();
    let mut r = Rig::new();
    let card = crate::memcard::Card::formatted(Default::default());
    r.k.iop.hw.sio2.insert_card(0, card);
    let id = r.start(&a.irx("auth", entry));
    r.run(10_000);
    assert_eq!(r.log(id), [1, 0, 0, 0]);
}

#[test]
fn a_waiting_disc_read_leaves_the_cpu_on_native_blocks() {
    // A module that starts a read and then only counts.
    let mut a = Asm::new();
    a.imports("cdvdman", &[CD_READ]);
    let entry = a.at();
    a.prologue();
    a.li(A0, 7);
    a.li(A1, 3);
    a.li(A2, 0x0018_0000);
    a.li(A3, 0);
    a.call("cdvdman", CD_READ);
    let again = a.at();
    a.addiu(S0, S0, 1);
    a.beq_back(ZERO, ZERO, again);
    let mut r = Rig::new();
    r.disc = Some(temp_disc("park", 32));
    r.start(&a.irx("park", entry));
    r.run(20_000);
    let ch = |r: &Rig| r.k.iop.hw.dma.ch[crate::iop_bus::IOP_CH_CDVD].chcr & crate::iop_bus::IOP_CHCR_START;
    assert_ne!(ch(&r), 0, "channel 3 waits for the drive");
    let mut ctx = IopCtx {
        ee_ram: &[],
        sif: &mut r.sif,
        rom: &[],
        rom1: &[],
        rom2: &[],
        cdvd: Some(&mut r.cd),
        disc: r.disc.as_mut(),
        pads: &mut r.pads,
    };
    assert!(r.k.iop.hw.dma_busy(), "looked at again in the next slice");
    assert!(r.k.iop.hw.dma_park(&mut ctx) && !r.k.iop.hw.dma_busy(), "but not within one");
    r.k.iop.hw.dma_unpark();
    r.run(crate::cdvd::SEEK_CYCLES + 4 * IOP_HZ * 2048 / crate::cdvd::CD_RATE);
    assert_eq!(ch(&r), 0);
    assert_eq!(r.k.r8(0x0018_0000 + 2 * 2048), 9);
}

#[test]
fn cdvdman_reads_go_through_the_drive_registers_and_channel_3() {
    let mut a = Asm::new();
    a.imports("cdvdman", &[CD_READ]);
    let entry = a.at();
    a.prologue();
    a.li(A0, 7);
    a.li(A1, 3);
    a.li(A2, 0x0018_0000);
    a.li(A3, 0);
    a.call("cdvdman", CD_READ);
    a.li(V0, 1);
    a.epilogue();
    let mut r = Rig::new();
    r.disc = Some(temp_disc("hw", 32));
    r.start(&a.irx("cdhw", entry));
    r.run(crate::cdvd::SEEK_CYCLES + 4 * IOP_HZ * 2048 / crate::cdvd::CD_RATE);
    assert_eq!(r.cd.ncmd, crate::cdvd::N_READ_CD, "ReadCd issued on the drive");
    let ch = &r.k.iop.hw.dma.ch[crate::iop_bus::IOP_CH_CDVD];
    assert_eq!(ch.madr, 0x0018_0000 + 3 * 2048, "channel 3 moved the sectors");
    assert_eq!(r.k.r8(0x0018_0000 + 2 * 2048), 9);
    assert!(r.k.k.cd.read.is_none() && !r.k.k.cd.busy);
    assert_eq!(r.k.k.cd.reads, 3);
}

/// `n` bytes the EE received at `addr` (DMA blocks and fix-up mailbox
/// entries, later ones over earlier ones).
fn ee_bytes(r: &Rig, addr: u32, n: u32) -> Vec<u8> {
    let mut m = std::collections::BTreeMap::new();
    // The kernel applies the fix-up mailbox at the channel's interrupt; a
    // second mailbox before that replaces the first.
    let mut mailbox: Option<Vec<u32>> = None;
    for (to, irq, words) in r.blocks() {
        if to == crate::kernel::K_PATCH {
            mailbox = Some(words);
        } else {
            for (i, v) in words.iter().flat_map(|w| w.to_le_bytes()).enumerate() {
                m.insert(to + i as u32, v);
            }
        }
        if irq && let Some(b) = mailbox.take() {
            for e in b[4..].chunks_exact(8).take(b[0] as usize) {
                let d = e[4..].iter().flat_map(|w| w.to_le_bytes());
                for (k, v) in d.take(e[1] as usize).enumerate() {
                    m.insert(e[0] + k as u32, v);
                }
            }
        }
    }
    (addr..addr + n)
        .map(|a| *m.get(&a).expect("byte received"))
        .collect()
}

/// Binds `sid` and returns its server descriptor.
fn bind(r: &mut Rig, sid: u32) -> u32 {
    r.out.clear();
    r.send(
        CMD_BUF,
        &[0x24, 0, crate::iop_hle::SIF_CMD_RPC_BIND, 0, 1, 0, 0, 0xB000, sid],
    );
    r.run(RPC_LATENCY + 200);
    let p = r.blocks().last().unwrap().2.clone();
    assert_eq!(p[8], crate::iop_hle::SIF_CMD_RPC_BIND);
    p[9]
}

/// An RPC call (send words to the server's buffer) answered into EE
/// 0x300000 (`rsize` bytes).
fn call(r: &mut Rig, sd: u32, fno: u32, send: &[u32], rsize: u32) {
    let kbuf = KBUF_BASE + KBUF_SIZE * ((sd - KSD_BASE) / 0x40).min(sifk::BUILTIN_BUFS - 1);
    r.out.clear();
    r.send(kbuf, send);
    r.send(
        CMD_BUF,
        &[
            0x38,
            0,
            crate::iop_hle::SIF_CMD_RPC_CALL,
            0,
            2,
            0,
            0,
            0xB100,
            fno,
            4 * send.len() as u32,
            0x30_0000,
            rsize,
            0,
            sd,
        ],
    );
}

#[test]
fn cdvdfsv_reads_into_ee_memory_through_the_drive() {
    let mut r = Rig::new();
    r.disc = Some(temp_disc("fsv", 64));
    ee_init(&mut r);
    r.run(100);
    let sd = bind(&mut r, crate::iop_hle::SID_CD_NCMD);
    assert!((KSD_BASE..KBUF_BASE).contains(&sd), "built-in server");
    // N command 1: lbn 40, 2 sectors, EE 0x100040, mode 0, no remainder.
    call(&mut r, sd, 1, &[40, 2, 0x0010_0040, 0, 0, 0x0011_0000], 4);
    r.run(RPC_LATENCY);
    assert!(
        r.blocks().iter().all(|b| b.0 != EE_BUF),
        "no answer before the drive delivered"
    );
    r.run(crate::cdvd::SEEK_CYCLES + 3 * IOP_HZ * 2048 / crate::cdvd::CD_RATE);
    let bl = r.blocks();
    let data: Vec<u8> = bl
        .iter()
        .filter(|b| (0x10_0040..0x10_1040).contains(&b.0))
        .flat_map(|b| b.2.iter().flat_map(|w| w.to_le_bytes()))
        .collect();
    assert_eq!(data.len(), 4096);
    assert_eq!(r.ee_words(0x0011_0000).unwrap()[0], 4096);
    assert!(data[..2048].iter().all(|&v| v == 40) && data[2048..].iter().all(|&v| v == 41));
    let end = bl.iter().rposition(|b| b.0 == EE_BUF).expect("answer");
    assert!(
        bl[..end].iter().any(|b| b.0 == 0x10_0040),
        "the data goes out before the answer"
    );
    assert_eq!(bl[end].2[8], crate::iop_hle::SIF_CMD_RPC_CALL);
    assert_eq!(r.ee_words(0x30_0000).unwrap()[0], 1);
    assert_eq!(r.cd.ncmd, crate::cdvd::N_READ_CD);
}

#[test]
fn direct_iop_stream_replies_after_dma_without_an_optical_seek_pause() {
    let mut r = Rig::new();
    r.disc = Some(temp_disc("stream_dma", 300));
    ee_init(&mut r);
    r.run(100);
    let sd = bind(&mut r, crate::iop_hle::SID_CD_NCMD);
    call(&mut r, sd, 0x0D, &[40, 256, 0x0008_0000], 4);
    r.run(RPC_LATENCY);
    assert!(r.blocks().iter().all(|b| b.0 != EE_BUF));
    r.run(IOP_HZ / 120);
    assert_eq!(r.k.r8(0x0008_0000),40);
    assert_eq!(r.k.r8(0x000f_ffff),39);
    assert!(!r.cd.reading());
    assert_eq!(r.ee_words(0x30_0000).unwrap()[0],1);
}

#[test]
fn cdvdfsv_iop_reads_land_in_iop_memory() {
    let mut r = Rig::new();
    r.disc = Some(temp_disc("fsviop", 32));
    ee_init(&mut r);
    r.run(100);
    let sd = bind(&mut r, crate::iop_hle::SID_CD_NCMD);
    call(&mut r, sd, 0x0D, &[12, 1, 0x0017_0000], 4);
    r.run(crate::cdvd::SEEK_CYCLES + 2 * IOP_HZ * 2048 / crate::cdvd::CD_RATE + RPC_LATENCY);
    assert_eq!(r.k.r8(0x0017_0000), 12);
    assert_eq!(r.k.r8(0x0017_07FF), 12);
    assert_eq!(r.ee_words(0x30_0000).unwrap()[0], 1);
}

#[test]
fn fileio_version_follows_iop_reboot() {
    let mut r = Rig::new();
    ee_init(&mut r);
    r.run(100);
    let sd = bind(&mut r, crate::iop_hle::SID_FILEIO);
    r.k.k.reboots.push("rom0:UDNL cdrom0:\\IOPRP22.IMG;1".into());
    call(&mut r, sd, 0xff, &[0x0020_0000], 4);
    r.run(RPC_LATENCY + 200);
    assert_eq!(ee_bytes(&r, 0x30_0000, 4), b"2200");
}

#[test]
fn extended_fileio_signals_only_after_the_read_and_preserves_short_requests() {
    let mut r = Rig::new();
    r.disc = Some(temp_disc("fio_ext", 16));
    ee_init(&mut r);
    r.run(100);
    let sd = bind(&mut r, crate::iop_hle::SID_FILEIO);
    let fd = r.k.file_slot(File { lba: 3, size: 8192, pos: 0, dev: 0 });
    let result = 0x0011_0014;
    let mail = crate::kernel::K_FILEIO;
    let check = |r: &Rig, value: u32| {
        assert_eq!(ee_bytes(r, 0x30_0000, 4), 1u32.to_le_bytes());
        assert_eq!(ee_bytes(r, result, 4), value.to_le_bytes());
        assert_eq!(ee_bytes(r, mail, 4), crate::kernel::MAIL_MAGIC.to_le_bytes());
        assert_eq!(ee_bytes(r, mail + 4, 4), 10u32.to_le_bytes());
    };
    call(&mut r, sd, 4, &[10, result, 4, fd, 32, 0], 4);
    r.run(RPC_LATENCY + 200);
    check(&r, 32);
    // Devil May Cry 2's library sends one unused word more.
    call(&mut r, sd, 4, &[10, result, 4, fd, 0, 2, 0], 4);
    r.run(RPC_LATENCY + 200);
    check(&r, 8192);
    call(&mut r, sd, 4, &[10, result, 4, fd, 32, 0, 0], 4);
    r.run(RPC_LATENCY + 200);
    check(&r, 32);
    call(&mut r, sd, 2, &[10, result, 4, fd, 0x20_0000, 128, 0xdead_beef], 4);
    r.run(RPC_LATENCY + 200);
    assert!(!r.blocks().iter().any(|b| b.0 == mail));
    r.run(crate::cdvd::SEEK_CYCLES + 2 * IOP_HZ * 2048 / crate::cdvd::CD_RATE + RPC_LATENCY);
    check(&r, 128);
    assert_eq!(ee_bytes(&r, 0x20_0000, 128), vec![3; 128]);
    // Eight bytes to an unaligned address: only the fix-up mailbox carries
    // them, and the result word uses that mailbox too.
    call(&mut r, sd, 2, &[10, result, 4, fd, 0x20_0008, 8, 0xdead_beef], 4);
    r.run(crate::cdvd::SEEK_CYCLES + 2 * IOP_HZ * 2048 / crate::cdvd::CD_RATE + RPC_LATENCY);
    check(&r, 8);
    assert_eq!(ee_bytes(&r, 0x20_0008, 8), vec![3; 8]);
    call(&mut r, sd, 1, &[10, result, 4, fd], 4);
    r.run(RPC_LATENCY + 200);
    check(&r, 0);
    call(&mut r, sd, 1, &[fd], 4);
    r.run(RPC_LATENCY + 200);
    assert_eq!(ee_bytes(&r, 0x30_0000, 4), (-9i32).to_le_bytes());
    assert!(!r.blocks().iter().any(|b| b.0 == mail));
}

#[test]
fn extended_fileio_devctl_completes_with_the_result_and_signals() {
    // FFX probes "hdd0:" with fileio function 23 (devctl) in the iomanX
    // extended shape: semaphore, EE result address, 4, then the device
    // path. The answer must land in the result word, send the fileio
    // mail and name the semaphore, like any extended call — a plain RPC
    // answer of -1 leaves the caller waiting on the semaphore forever.
    let mut r = Rig::new();
    ee_init(&mut r);
    r.run(100);
    let sd = bind(&mut r, crate::iop_hle::SID_FILEIO);
    let result = 0x0011_0020;
    let mail = crate::kernel::K_FILEIO;
    let mut send = vec![0u32; 512];
    send[0] = 17; // the caller's semaphore, 0x11
    send[1] = result;
    send[2] = 4;
    send[3] = u32::from_le_bytes(*b"hdd0");
    send[4] = u32::from_le_bytes(*b":\0\0\0");
    call(&mut r, sd, 23, &send, 4);
    r.run(RPC_LATENCY + 200);
    assert_eq!(ee_bytes(&r, 0x30_0000, 4), 1u32.to_le_bytes(), "completion accepted");
    assert_eq!(ee_bytes(&r, result, 4), (-1i32).to_le_bytes(), "no such device");
    assert_eq!(ee_bytes(&r, mail, 4), crate::kernel::MAIL_MAGIC.to_le_bytes());
    assert_eq!(ee_bytes(&r, mail + 4, 4), 17u32.to_le_bytes());
    // A request without the completion header keeps the plain answer.
    call(&mut r, sd, 23, &[0, 0, 0, 0], 4);
    r.run(RPC_LATENCY + 200);
    assert_eq!(ee_bytes(&r, 0x30_0000, 4), (-1i32).to_le_bytes());
    assert!(!r.blocks().iter().any(|b| b.0 == mail));
}

#[test]
fn fileio_reads_a_file_through_the_drive() {
    // A disc with one file is not needed: fileio's reads use the same
    // path as cdvdfsv's; an unknown device answers -19 (no device).
    let mut r = Rig::new();
    r.disc = Some(temp_disc("fio", 16));
    ee_init(&mut r);
    r.run(100);
    let sd = bind(&mut r, crate::iop_hle::SID_FILEIO);
    let mut send = vec![0u32; 65];
    send[1] = u32::from_le_bytes(*b"none");
    send[2] = u32::from_le_bytes(*b":a\0\0");
    call(&mut r, sd, 0, &send, 4);
    r.run(RPC_LATENCY + 200);
    assert_eq!(ee_bytes(&r, 0x30_0000, 4), (-19i32).to_le_bytes());
    // Read on a file opened by hand: 100 bytes from offset 2040.
    let fd = r.k.file_slot(File {
        lba: 3,
        size: 8192,
        pos: 2040,
        dev: 0,
    });
    call(&mut r, sd, 2, &[fd, 0x0020_0003, 100, 0], 4);
    r.run(crate::cdvd::SEEK_CYCLES + 3 * IOP_HZ * 2048 / crate::cdvd::CD_RATE + RPC_LATENCY);
    assert_eq!(ee_bytes(&r, 0x30_0000, 4), 100u32.to_le_bytes());
    // The aligned middle comes as DMA blocks, the edges through the EE
    // kernel's fix-up mailbox.
    let bytes = ee_bytes(&r, 0x20_0003, 100);
    assert!(bytes[..8].iter().all(|&v| v == 3), "sector 3's last bytes");
    assert!(bytes[8..].iter().all(|&v| v == 4), "then sector 4");
}

/// A function that appends `v` (and, when `arg` is Some, the argument
/// register first) and returns `ret` (`None` = that argument).
fn emit_logger(a: &mut Asm, append: u32, v: Option<u32>, arg: Option<u32>, ret: Option<u32>) -> u32 {
    let f = a.at();
    a.prologue();
    if let Some(r) = arg {
        a.addu(S0, r, ZERO);
        a.addu(A0, r, ZERO);
        a.jal(append);
    }
    if let Some(v) = v {
        a.li(A0, v);
        a.jal(append);
    }
    match ret {
        Some(r) => a.li(V0, r),
        None => a.addu(V0, S0, ZERO),
    }
    a.epilogue();
    f
}

#[test]
fn ioman_calls_reach_the_driver_a_module_added() {
    const IOMAN_OPEN: u32 = 4;
    const IOMAN_CLOSE: u32 = 5;
    const IOMAN_READ: u32 = 6;
    const ADD_DRV: u32 = 20;
    let mut a = Asm::new();
    a.imports("ioman", &[IOMAN_OPEN, IOMAN_CLOSE, IOMAN_READ, ADD_DRV]);
    let append = emit_append(&mut a);
    let init = emit_logger(&mut a, append, Some(0x1), None, Some(0));
    let open = emit_logger(&mut a, append, None, Some(A2), Some(0));
    let read = emit_logger(&mut a, append, None, Some(A2), None);
    let close = emit_logger(&mut a, append, Some(0xC), None, Some(0));
    let dev = SCRATCH + 0x100;
    let name = SCRATCH + 0x140;
    let ops = SCRATCH + 0x180;
    let entry = a.at();
    a.prologue();
    // iop_device_t { name, type, version, desc, ops } and its ops table.
    a.la(T1, dev);
    a.la(T0, name);
    a.sw(T0, T1, 0);
    a.la(T0, ops);
    a.sw(T0, T1, 16);
    a.la(T1, name);
    a.li(T0, u32::from_le_bytes(*b"tst\0"));
    a.sw(T0, T1, 0);
    a.li(T0, u32::from_le_bytes(*b"tst0"));
    a.sw(T0, T1, 8);
    a.li(T0, u32::from_le_bytes(*b":abc"));
    a.sw(T0, T1, 12);
    a.sw(ZERO, T1, 16);
    a.la(T1, ops);
    for (i, f) in [(0, init), (3, open), (4, close), (5, read)] {
        a.la(T0, f);
        a.sw(T0, T1, 4 * i);
    }
    a.la(A0, dev);
    a.call("ioman", ADD_DRV);
    a.addu(A0, V0, ZERO);
    a.jal(append);
    a.la(A0, name + 8);
    a.li(A1, 5);
    a.call("ioman", IOMAN_OPEN);
    a.sw(V0, SP, 16);
    a.addu(A0, V0, ZERO);
    a.jal(append);
    a.lw(A0, SP, 16);
    a.la(A1, SCRATCH + 0x1C0);
    a.li(A2, 77);
    a.call("ioman", IOMAN_READ);
    a.addu(A0, V0, ZERO);
    a.jal(append);
    a.lw(A0, SP, 16);
    a.call("ioman", IOMAN_CLOSE);
    a.addu(A0, V0, ZERO);
    a.jal(append);
    a.li(V0, 1);
    a.epilogue();
    let mut r = Rig::new();
    let id = r.start(&a.irx("devdrv", entry));
    r.run(50_000);
    assert_eq!(r.log(id), vec![1, 0, 5, 3, 77, 77, 0xC, 0]);
    assert!(r.k.k.files.iter().all(|f| f.is_none()), "closed");
    let kf = KFILE_BASE;
    assert_eq!(r.k.r32(kf), 5, "iop_file_t mode");
    assert_eq!(r.k.r32(kf + 8), r.base(id) + dev, "iop_file_t device");
}

#[test]
fn iop_code_calls_an_ee_server() {
    const BIND: u32 = 15;
    const CALL: u32 = 16;
    let mut a = Asm::new();
    a.imports("sifcmd", &[BIND, CALL]);
    a.imports("thbase", &[CREATE_THREAD, START_THREAD]);
    let append = emit_append(&mut a);
    let cd = SCRATCH + 0x100;
    let th = a.at();
    a.prologue();
    a.addiu(SP, SP, -48);
    a.la(A0, cd);
    a.li(A1, 0x0001_2345);
    a.li(A2, 0);
    a.call("sifcmd", BIND);
    a.la(T0, cd);
    a.lw(A0, T0, 36);
    a.jal(append);
    // CallRpc(cd, 5, 0, send, 8, recv, 16, 0, 0).
    a.la(A0, cd);
    a.li(A1, 5);
    a.li(A2, 0);
    a.la(A3, SCRATCH + 0x140);
    a.li(T0, 8);
    a.sw(T0, SP, 16);
    a.la(T0, SCRATCH + 0x160);
    a.sw(T0, SP, 20);
    a.li(T0, 16);
    a.sw(T0, SP, 24);
    a.sw(ZERO, SP, 28);
    a.sw(ZERO, SP, 32);
    a.call("sifcmd", CALL);
    a.la(T0, SCRATCH + 0x160);
    a.lw(A0, T0, 0);
    a.jal(append);
    a.addiu(SP, SP, 48);
    a.epilogue();
    let entry = a.at();
    a.prologue();
    a.la(T1, SCRATCH + 0x140);
    a.li(T0, 0x5151);
    a.sw(T0, T1, 0);
    emit_spawn(&mut a, th, 20, 0, 0);
    a.li(V0, 1);
    a.epilogue();
    let mut r = Rig::new();
    ee_init(&mut r);
    r.run(100);
    let id = r.start(&a.irx("rpcclient", entry));
    r.run(10_000);
    let base = r.base(id);
    let bl = r.blocks();
    let bind = bl.iter().find(|b| b.0 == EE_BUF).expect("bind sent").2.clone();
    assert_eq!(bind[2], crate::iop_hle::SIF_CMD_RPC_BIND);
    assert_eq!((bind[7], bind[8]), (base + cd, 0x0001_2345));
    assert!(r.log(id).is_empty(), "the thread waits for the EE");
    // The EE's answer: server 0xE5E0, buffer 0xEB00.
    let end = |cid: u32| {
        [
            0x30,
            0,
            crate::iop_hle::SIF_CMD_RPC_END,
            0,
            0,
            0,
            bind[6],
            base + cd,
            cid,
            0xE5E0,
            0xEB00,
            0,
        ]
    };
    r.out.clear();
    r.send(CMD_BUF, &end(crate::iop_hle::SIF_CMD_RPC_BIND));
    r.run(10_000);
    assert_eq!(r.log(id), vec![0xE5E0]);
    let bl = r.blocks();
    assert_eq!(r.ee_words(0xEB00).expect("send data")[0], 0x5151);
    let call = bl.iter().find(|b| b.0 == EE_BUF).expect("call sent").2.clone();
    assert_eq!(call[2], crate::iop_hle::SIF_CMD_RPC_CALL);
    assert_eq!(call[12], 1, "a blocking client must request RPC_END");
    assert_eq!((call[8], call[9], call[10], call[11], call[13]), (5, 8, base + SCRATCH + 0x160, 16, 0xE5E0));
    // The EE sends the answer data to the IOP, then RPC_END.
    r.send(base + SCRATCH + 0x160, &[0xAAAA, 0, 0, 0]);
    r.send(CMD_BUF, &end(crate::iop_hle::SIF_CMD_RPC_CALL));
    r.run(10_000);
    assert_eq!(r.log(id), vec![0xE5E0, 0xAAAA]);
}

#[test]
fn builtin_padman_polls_the_pad_through_sio2_every_vblank() {
    let mut r = Rig::new();
    ee_init(&mut r);
    r.run(100);
    let sd = bind(&mut r, 0x8000_0100);
    // padPortOpen (old padman: command 0x80000100): port 0, slot 0, area
    // 0x200000.
    let mut send = vec![0u32; 32];
    send[0] = 0x8000_0100;
    send[4] = 0x0020_0000;
    call(&mut r, sd, 1, &send, 128);
    r.run(RPC_LATENCY + 200);
    assert_eq!(ee_bytes(&r, 0x30_0000 + 12, 4), 1u32.to_le_bytes(), "open succeeded");
    r.pads[0].set_state(0xFFFF & !(1 << 14), 0x80, 0x80, 0x80, 0x80, [0; 12]);
    r.out.clear();
    r.k.vblank(true);
    r.run(100);
    // Frame 1 goes to the second half of the area.
    let b = ee_bytes(&r, 0x0020_0040, 64);
    assert_eq!(u32::from_le_bytes(b[..4].try_into().unwrap()), 1, "frame");
    assert_eq!(b[4], 6, "state STABLE");
    assert_eq!(b[9], 0x41, "digital pad id");
    assert_eq!(u16::from_le_bytes([b[10], b[11]]), 0xFFFF & !(1 << 14), "buttons");
    let s3 = r.k.iop.hw.sio2.send3[0];
    assert_eq!((s3 & 3, (s3 >> 18) & 0x1FF), (0, 21), "the poll went out on SIO2 port 0");
    assert!(!r.k.iop.hw.sio2.irq, "no SIO2 interrupt for built-in exchanges");
}

#[test]
fn mcserv_reports_a_formatted_ps2_card_over_sif() {
    let mut r = Rig::new();
    r.k.iop.hw.sio2.insert_card(0, crate::memcard::Card::formatted(Default::default()));
    ee_init(&mut r);
    r.run(100);
    let sd = bind(&mut r, crate::iop_hle::SID_MC);
    call(&mut r, sd, 0xfe, &[0; 12], 12);
    r.run(RPC_LATENCY + 200);
    assert_eq!(ee_bytes(&r, 0x30_0000, 4), [0; 4]);
    call(&mut r, sd, 1, &[0,0,0,1,1,1,0,0x310000], 4);
    r.run(RPC_LATENCY + 300);
    // libmc.h: the first call sees a newly inserted formatted card (-1).
    assert_eq!(ee_bytes(&r, 0x30_0000, 4), (-1i32).to_le_bytes());
    let info = ee_bytes(&r, 0x310000, 148);
    assert_eq!(info[0], 2);
    assert!(u32::from_le_bytes(info[4..8].try_into().unwrap()) > 8000);
    assert_eq!(info[144], 1);
}

#[test]
fn mcserv_reports_one_slot_per_port_regardless_of_card_presence() {
    let mut r = Rig::new();
    r.k.iop.hw.sio2.insert_card(0, crate::memcard::Card::formatted(Default::default()));
    ee_init(&mut r);
    r.run(100);
    let sd = bind(&mut r, crate::iop_hle::SID_MC);
    for port in 0..2 {
        let mut args = [0; 12];
        args[1] = port;
        call(&mut r, sd, 0x15, &args, 4);
        r.run(RPC_LATENCY + 300);
        assert_eq!(ee_bytes(&r, 0x30_0000, 4), 1u32.to_le_bytes());
    }
}

#[test]
fn builtin_mcserv_probes_the_card_slot_through_sio2() {
    let mut r = Rig::new();
    ee_init(&mut r);
    r.run(100);
    let sd = bind(&mut r, crate::iop_hle::SID_MC);
    call(&mut r, sd, 0xFE, &[0; 4], 12);
    r.run(RPC_LATENCY + 200);
    assert_eq!(ee_bytes(&r, 0x30_0000, 4), [0; 4], "mcInit: 0");
    call(&mut r, sd, 1, &[0, 0, 0, 0], 4);
    r.run(RPC_LATENCY + 200);
    assert_eq!(
        ee_bytes(&r, 0x30_0000, 4),
        crate::iop_hle::MC_NO_CARD.to_le_bytes(),
        "no card"
    );
    let s3 = r.k.iop.hw.sio2.send3[0];
    assert_eq!(s3 & 3, 2, "the probe went to memory card port 2");
}

#[test]
fn both_disc_ready_endpoints_return_drive_state_through_sif() {
    for sid in [0x8000_059a, 0x8000_059c] {
        for (inserted, busy, expected) in [(false, false, 6u32), (true, false, 2), (true, true, 6)] {
            let mut r = Rig::new();
            if inserted {
                r.disc = Some(temp_disc("disc_ready", 80));
            }
            ee_init(&mut r);
            r.run(100);
            let sd = bind(&mut r, sid);
            assert_ne!(sd, 0);
            if busy {
                let reader = bind(&mut r, crate::iop_hle::SID_CD_NCMD);
                call(&mut r, reader, 1, &[50, 1, 0x0010_0040, 0, 0], 4);
                r.run(100);
                assert!(r.k.k.cd.read.is_some());
            }
            call(&mut r, sd, 0, &[0], 4);
            r.run(RPC_LATENCY + 200);
            assert_eq!(ee_bytes(&r, 0x30_0000, 4), expected.to_le_bytes(), "sid {sid:x}");
        }
    }
}

/// Regression (Maximo): the EE's sceCdSt* stream polls stat until
/// sectors are buffered; an answer that never grew kept it waiting
/// forever with no picture.
#[test]
fn cdvdfsv_stream_fills_its_ring_through_the_drive() {
    let mut r = Rig::new();
    r.disc = Some(temp_disc("stream", 80));
    ee_init(&mut r);
    r.run(100);
    let sd = bind(&mut r, crate::iop_hle::SID_CD_NCMD);
    let stream = |r: &mut Rig, words: [u32; 5]| -> u32 {
        call(r, sd, 9, &words, 4);
        r.run(RPC_LATENCY + 200);
        u32::from_le_bytes(ee_bytes(r, 0x30_0000, 4).try_into().unwrap())
    };
    // init: 8-sector ring at IOP 0x160000; start at lbn 50.
    assert_eq!(stream(&mut r, [8, 2, 0x0016_0000, 5, 0]), 1);
    assert_eq!(stream(&mut r, [50, 0, 0, 1, 0]), 1);
    r.run(crate::cdvd::SEEK_CYCLES + 10 * IOP_HZ * 2048 / crate::cdvd::CD_RATE);
    assert_eq!(stream(&mut r, [0, 0, 0, 6, 0]), 8, "ring full");
    // read 3 sectors to EE 0x200000.
    assert_eq!(stream(&mut r, [0, 3, 0x0020_0000, 2, 0]), 3);
    let b = ee_bytes(&r, 0x20_0000, 3 * 2048);
    assert!(b[..2048].iter().all(|&v| v == 50) && b[2 * 2048..].iter().all(|&v| v == 52));
    assert_eq!(stream(&mut r, [0, 0, 0, 6, 0]), 5);
    r.run(4 * IOP_HZ * 2048 / crate::cdvd::CD_RATE);
    assert_eq!(stream(&mut r, [0, 0, 0, 6, 0]), 8, "refilled after the read");
    // The ring wraps: 8 sectors from 53 on.
    assert_eq!(stream(&mut r, [0, 8, 0x0020_0000, 2, 0]), 8);
    let b = ee_bytes(&r, 0x20_0000, 8 * 2048);
    assert!((0..8).all(|i| b[i * 2048] == 53 + i as u8));
}

// ---- determinism / savestates ------------------------------------------------------

/// A module whose thread loops: DelayThread(100 us), append(counter++).
fn ticker() -> Vec<u8> {
    let mut a = Asm::new();
    a.imports("thbase", &[CREATE_THREAD, START_THREAD, DELAY_THREAD]);
    let append = emit_append(&mut a);
    let th = a.at();
    a.prologue();
    a.li(S0, 0);
    let top = a.at();
    a.li(A0, 100);
    a.call("thbase", DELAY_THREAD);
    a.addiu(S0, S0, 1);
    a.addu(A0, S0, ZERO);
    a.jal(append);
    a.la(T0, LOG);
    a.lw(T0, T0, 0);
    a.addiu(T0, T0, -30);
    // Stop after 30 entries (the log holds 32).
    a.i(0x1C00_0000 | T0 << 21 | 3);
    a.i(0);
    a.beq_back(ZERO, ZERO, top);
    a.epilogue();
    let entry = a.at();
    a.prologue();
    emit_spawn(&mut a, th, 20, 0, 0);
    a.li(V0, 0);
    a.epilogue();
    a.irx("ticker", entry)
}

fn state(k: &IopKernel) -> Vec<u8> {
    let mut w = Writer::new();
    k.save(&mut w);
    w.buf
}

#[cfg(target_arch="x86_64")]
#[test]
fn sleeping_kernel_preserves_sample_deadlines_and_wakes_for_sbus() {
    let mut a = Rig::new();
    let mut b = Rig::new();
    a.run(16);
    b.run(16);
    assert!(b.k.idle_cycles() > 16);
    let mut ctx = IopCtx {
        ee_ram: &[],
        sif: &mut b.sif, rom: &[], rom1: &[], rom2: &[],
        cdvd: Some(&mut b.cd), disc: None, pads: &mut b.pads,
    };
    for n in 2..=301 {
        if n == 122 {
            a.sif.sbus_to_iop = true;
            ctx.sif.sbus_to_iop = true;
        }
        a.run(16);
        b.k.run_scheduled(n * 16, &mut ctx);
        if n == 2 { assert_eq!(b.k.iop.hw.now, 16); }
        if n == 122 { assert!(!ctx.sif.sbus_to_iop); }
        assert_eq!(a.k.iop.hw.spu2.0.samples(), b.k.iop.hw.spu2.0.samples());
    }
    b.k.flush_scheduled();
    assert_eq!(state(&a.k), state(&b.k));
    b.k.vblank(true);
    assert_eq!(b.k.idle_cycles(), 0);
}

#[test]
fn two_kernels_run_identically() {
    let mut x = Rig::new();
    let mut y = Rig::new();
    let ix = x.start(&ticker());
    x.run(300_000);
    y.run(1);
    let iy = y.start(&ticker());
    y.run(299_999);
    assert_eq!(ix, iy);
    assert!(x.log(ix).len() > 20);
    assert_eq!(state(&x.k), state(&y.k));
}

#[test]
fn savestates_round_trip_with_threads_mid_run() {
    let mut a = Rig::new();
    let id = a.start(&ticker());
    a.run(37_777);
    let before = a.log(id).len();
    assert!(before > 0 && before < 20);
    let s = state(&a.k);
    let mut b = Rig::new();
    b.k.load(&mut Reader::new(&s)).unwrap();
    assert_eq!(state(&b.k), s, "loaded state saves back identically");
    a.run(200_000);
    b.run(200_000);
    assert_eq!(a.log(id), b.log(id));
    assert_eq!(state(&a.k), state(&b.k));
    let mut c = Rig::new();
    assert!(
        c.k.load(&mut Reader::new(&[1, 2, 3, 4, 5, 6, 7, 8]))
            .is_err(),
        "foreign data refused"
    );
}

#[test]
fn iop_reset_comes_back_after_its_time() {
    let mut r = Rig::new();
    ee_init(&mut r);
    r.sif.smflg = 0x7_0000;
    let mut p = vec![0x60, 0, crate::iop_hle::SIF_CMD_RESET_CMD, 0, 9, 0];
    let arg = b"rom0:UDNL\0\0\0";
    p.extend(
        arg.chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap())),
    );
    r.send(CMD_BUF, &p);
    r.run(100);
    assert_eq!(r.sif.smflg & 0x7_0000, 0, "SIF flags down while rebooting");
    assert_eq!(r.k.k.reboots, vec!["rom0:UDNL".to_string()]);
    r.run(REBOOT_CYCLES);
    assert_eq!(r.sif.smflg & 0x7_0000, 0x7_0000);
    assert_eq!(r.sif.smcom, CMD_BUF);
}

#[test]
fn mode_follows_the_environment_switch() {
    // Without PS2_IOP the default given wins.
    if std::env::var_os("PS2_IOP").is_none() {
        assert_eq!(IopMode::from_env_or(IopMode::Hle), IopMode::Hle);
        assert_eq!(IopMode::from_env_or(IopMode::Modules), IopMode::Modules);
    }
}

#[test]
fn memory_below_the_exception_vector_reads_zero() {
    // Measured on Dororo's CRI ADX driver: a NULL pointer read at start-up
    // is used as a loop count; anything but zero there runs the loop past
    // the module.
    let mut a = Asm::new();
    let append = emit_append(&mut a);
    let entry = a.at();
    a.prologue();
    a.lw(A0, ZERO, 0);
    a.jal(append);
    a.lw(A0, ZERO, 0x40);
    a.jal(append);
    a.lw(A0, ZERO, 0x7C);
    a.jal(append);
    a.li(V0, 1);
    a.epilogue();
    let mut r = Rig::new();
    let id = r.start(&a.irx("nullread", entry));
    r.run(20_000);
    assert_eq!(r.log(id), vec![0, 0, 0]);
}

/// A new thread's registers come from a context below its stack pointer that
/// stays there: Cold Fear's sound thread takes a variable from it.
#[test]
fn a_started_thread_has_its_context_below_the_stack_pointer() {
    let mut r = Rig::new();
    let id = r.k.create_thread(0x0200_0000, 0, 0x20000, 0x800, 40, 0x1234).unwrap();
    let i = r.k.thread_ix(id).unwrap();
    r.k.start_thread(i, 5, 6);
    r.k.lay_context(i);
    let sp = r.k.k.threads[i].ctx.gpr[29];
    let word = |o: u32| r.k.r32(sp - 0x98 + o);
    assert_eq!([word(0x10), word(0x14), word(0x70), word(0x74), word(0x8c)], [5, 6, 0x1234, sp, 0x20000]);
    assert_eq!([word(0x20), word(0x40), word(0x60)], [0; 3], "not the fill pattern");
}

/// The bytes of cache lines a buffer shares with other data are not DMA's:
/// the EE may write there while the read runs.
#[test]
fn a_read_sends_the_bytes_of_shared_cache_lines_apart() {
    let mut r = Rig::new();
    r.disc = Some(temp_disc("shared_lines", 16));
    ee_init(&mut r);
    r.run(100);
    let sd = bind(&mut r, crate::iop_hle::SID_FILEIO);
    let fd = r.k.file_slot(File { lba: 3, size: 8192, pos: 0, dev: 0 });
    for (at, n, dma) in [(0x20_0010, 0x100, Some((0x20_0040, 0xc0))), (0x20_0000, 0x80, Some((0x20_0000, 0x80))),
        (0x20_0040, 0x68, Some((0x20_0040, 0x40))), (0x20_0010, 0x20, None), (0x20_0034, 0x20, None)] {
        r.out.clear();
        call(&mut r, sd, 2, &[10, 0x0011_0014, 4, fd, at, n, 0], 4);
        r.run(crate::cdvd::SEEK_CYCLES + 2 * IOP_HZ * 2048 / crate::cdvd::CD_RATE + RPC_LATENCY);
        let sent: Vec<_> = r.blocks().iter().filter(|b| b.0 >> 20 == 2 && b.0 != crate::kernel::K_PATCH)
            .map(|b| (b.0, 4 * b.2.len() as u32)).collect();
        assert_eq!(sent, dma.into_iter().collect::<Vec<_>>(), "{n:#x} bytes to {at:#x}");
        assert_eq!(ee_bytes(&r, at, n).len(), n as usize);
    }
}
