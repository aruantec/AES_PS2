//! The EE kernel in Rust: the system calls games make (numbers and
//! semantics from the public ps2sdk `kernel.h` / `syscallnr.h`), thread
//! scheduling, semaphores, interrupt dispatch to the game's own INTC /
//! DMAC handlers, alarms, and the EE side of the SIF DMA services.
//!
//! # How it runs
//!
//! [`Kernel`] is an [`EeHle`] hook. Game code runs on the emulated EE in
//! kernel mode (KSU = 0) with the TLB set up like the documented PS2
//! kernel memory map ([`setup_tlb`]). A SYSCALL takes the normal
//! exception to the common vector 0x8000_0180; the hook there reads the
//! call number from v1 (negative = the interrupt-context variant), runs
//! the call in Rust and returns to EPC + 4 with the result in v0, or
//! switches threads. An interrupt arrives at 0x8000_0200: the kernel
//! saves the interrupted context, acknowledges the pending INTC / DMAC
//! causes and calls the registered handlers one after the other ON THE
//! EE (they are game code): `a0` = cause, `a1` = the handler's argument,
//! `a2` = the interrupted PC, `gp` = the gp at registration, `sp` = the
//! kernel interrupt stack, `ra` = [`K_RET_HANDLER`] (a hooked address).
//! Handlers run with Status.IE = 0, so an `ei` in them (ps2sdk's
//! `ExitHandler`) can not nest interrupts. After the last handler the
//! interrupted thread resumes, or a higher-priority thread made ready
//! by the handlers. Alarms (SetAlarm) are delivered the same way when
//! their time has come and interrupts are enabled.
//!
//! Every piece of state lives in [`Kernel`] (saved by `EeHle::save`) or
//! in emulated RAM; nothing depends on host time.
//!
//! # Kernel memory (physical, below the game's 1 MiB load address)
//!
//! | address        | what                                               |
//! |----------------|----------------------------------------------------|
//! | 0x0000_0000    | exception vectors (hooked, never executed)         |
//! | 0x0000_1000    | return / idle / halt trampolines (hooked)          |
//! | 0x0000_4000    | syscall table (512 words, see [`K_SYSTAB`])        |
//! | 0x0001_0000    | SIF1 DMA tag ring (4096 quadwords)                 |
//! | 0x0002_0000    | SIF0 fix-up mailbox ([`K_PATCH`])                  |
//! | 0x0002_1000    | kernel reply mailbox ([`K_MAIL`])                  |
//! | 0x0002_2000    | kernel command packet ([`K_CMD`])                  |
//! | 0x0002_4000    | small SIF1 sources ([`K_SIF1_COPY`])               |
//! | 0x0003_0000    | the kernel's own stack ([`K_STACK`])               |
//! | 0x0008_0000    | handler stack ([`K_INT_STACK`])                    |
//!
//! # SIF
//!
//! `sceSifSetDma` builds a SIF1 source chain in the tag ring (one `ref`
//! tag per transfer, `refe` last; the upper half of each tag quadword
//! carries the IOP address and word count, END on the last block) and
//! starts DMAC channel 6 with TTE. Lists called while one runs wait in a
//! queue, started in order. The kernel keeps channel 5 (SIF0) receiving
//! in destination-chain mode and restarts it after each block ending in
//! an `end` tag, once the game's DMAC handlers have seen it. Before those
//! handlers run it applies the SIF0 fix-up mailbox ([`K_PATCH`]): byte
//! writes the IOP side could not deliver by quadword DMA (unaligned
//! edges of a destination). Both sides of that mailbox are this crate's
//! own (the IOP side is HLE): it is not a hardware or Sony format.

use std::collections::{BTreeMap, VecDeque};

use aruan_snap::{Reader, Writer};
use aruanps2_ee::{Ee, EeBus, EeRegs, TlbEntry, cause, reg, status};

use crate::bus::Bus;
use crate::dmac;
use crate::hle::{EeHle, PlainCall};
use crate::intc;

#[cfg(test)]
pub(crate) mod tests;

// ---- kernel addresses ---------------------------------------------------

pub const K_VEC_REFILL: u32 = 0x8000_0000;
pub const K_VEC_COUNTER: u32 = 0x8000_0080;
pub const K_VEC_DEBUG: u32 = 0x8000_0100;
pub const K_VEC_COMMON: u32 = 0x8000_0180;
pub const K_VEC_INT: u32 = 0x8000_0200;
/// A game handler (INTC / DMAC / alarm) returns here.
pub const K_RET_HANDLER: u32 = 0x8000_1000;
/// A thread's function returns here (= ExitThread).
pub const K_RET_THREAD: u32 = 0x8000_1010;
/// The idle loop (no thread ready).
pub const K_IDLE: u32 = 0x8000_1020;
/// A syscall handler installed with SetSyscall returns here.
pub const K_RET_USYS: u32 = 0x8000_1030;
/// The EE stops here after Exit / a fatal exception.
pub const K_HALT: u32 = 0x8000_1040;
/// A step at either address takes this and the step's own cycle.
const IDLE_CYCLES: u64 = 127;
/// The syscall table (512 words, kseg0 0x8000_4000): word `n` holds the
/// handler address SetSyscall installed for call `n` (ps2sdk `kernel.h`:
/// `SetSyscall(num, handler)`, `GetSyscallHandler(num)`), 0 for the
/// kernel's own calls. Every SYSCALL reads it.
///
/// Measured: most games (Cold Fear, Contra, Crash, Devil May Cry 2, Cars,
/// God of War II, Neo Contra, King Kong, Rogue Galaxy, Shinobido, Virtua
/// Fighter 4) install one of their own functions with
/// `SetSyscall(0x83, f)` and then read kernel memory word by word from
/// physical 0 upwards until a word equals `f`; with the table here the
/// read stops at `K_SYSTAB + 4 * 0x83`. Without the handler address in
/// kernel memory the read runs to 0x0200_0000 and takes a TLB miss (Cold
/// Fear, God of War II). Assumption: the address 0x4000 and the 512
/// entries (SetSyscall numbers up to 0x12C were seen) are this kernel's
/// choice; nothing measured depends on them beyond lying in the range
/// read.
pub const K_SYSTAB: u32 = 0x0000_4000;
pub const SYSCALLS: u32 = 512;
/// The table slot that holds the timer 3 (alarm) interrupt dispatcher.
/// ps2sdk `kernel.h` documents INTC_TIM3 as reserved by the kernel for
/// alarms and `syscallnr.h` names call 8 `ResumeT3IntrDispatch` ("used by
/// alarm update"); the games' own alarm code (Virtua Fighter 4, ...)
/// installs SetSyscall 0xFC-0xFF, 8 and this slot together and programs
/// timer 3 (H-BLANK clock, compare interrupt). Measured: with the kernel
/// calling this slot's function on a TIM3 interrupt like an INTC handler
/// (`a0` = 12, ra = the handler return), that code runs the alarm
/// callback, which ends with syscall -8, and returns to the handler
/// return; Virtua Fighter 4 waits for that callback (its sleep is
/// SetAlarm + WaitSema) and never draws without it. Assumption: the slot
/// is checked at every TIM3 interrupt; the kernel unmasks TIM3 itself
/// when the slot is installed (the line is the kernel's).
pub const T3_DISPATCH_SLOT: u32 = 0x12C;
pub const K_SIF1_RING: u32 = 0x0001_0000;
pub const K_SIF1_RING_QW: u32 = 4096;
/// Small sources of SIF1 lists, taken when the game calls: the DMAC reads
/// such a packet within a fraction of a microsecond of the call, but here
/// it is served at the next service point, and later still behind another
/// list. Cold Fear sends its sound commands from one buffer and fills in
/// the next as soon as the call returns. [`SIF1_COPY_ITEMS`] slots of
/// [`SIF1_COPY_MAX`] bytes for each of the last [`SIF1_COPY_LISTS`] lists.
pub const K_SIF1_COPY: u32 = 0x0002_4000;
const SIF1_COPY_MAX: u32 = 128;
const SIF1_COPY_ITEMS: u32 = 8;
const SIF1_COPY_LISTS: u32 = 48;
/// SIF0 fix-up mailbox: word 0 = entry count; entries of 32 bytes from
/// +16 (EE physical address, byte count <= 16, 8 bytes padding, 16 data
/// bytes).
pub const K_PATCH: u32 = 0x0002_0000;
pub const K_PATCH_MAX: usize = 120;
/// Kernel reply mailbox (the IOP side writes [`MAIL_MAGIC`], then the
/// result words).
pub const K_MAIL: u32 = 0x0002_1000;
/// HLE-only FILEIO completion delivered with the SIF0 reply.
pub const K_FILEIO: u32 = K_MAIL + 16;
pub const MAIL_MAGIC: u32 = 0x4C49_414D;
/// The kernel's own command packets to the IOP side.
pub const K_CMD: u32 = 0x0002_2000;
/// The stack pointer a handler starts with, as observed under a real BIOS.
/// It is a plain physical address: Cold Fear's V-blank handler builds a GIF
/// packet on its stack and writes the pointer to D2_MADR, where bit 31
/// would select the scratchpad.
pub const K_INT_STACK: u32 = 0x0008_1FC0;
/// The installed timer 3 dispatcher ([`CALL_T3`]) is kernel code: it runs
/// alarm callbacks as handlers, on the handler stack, so its own frame has
/// to lie elsewhere (Cold Fear's first alarm halted on a shared stack).
pub const K_STACK: u32 = 0x8003_FFF0;
/// Private SIF command id (HLE only, both sides this crate's): load an
/// executable from the disc for LoadExecPS2. Packet: header, then the
/// path, NUL-terminated. Reply (to [`K_MAIL`]): magic, status (0 = ok,
/// else negative), entry point, gp.
pub const KCMD_EXEC: u32 = 0x8000_0040;

/// EE main memory size reported by GetMemorySize.
pub const MEM_SIZE: u32 = 32 << 20;

/// Assumption: H-sync period used to turn alarm times (H-lines) into EE
/// cycles: the NTSC line, 294.912 MHz * 286 / 4.5 MHz.
pub const ALARM_LINE_CYCLES: u64 = 18_743;
/// Assumption: the main thread created by ExecPS2 runs at priority 0
/// (the highest); threads start with sp = the top of their stack rounded
/// down to 16 bytes.
pub const MAIN_PRIORITY: u32 = 0;
pub const MAX_THREADS: usize = 256;

/// The thread slots by id. Occupied slots are tracked in a bitmask, so
/// the scheduler's scans visit live threads only, in id order (the same
/// order and tie-breaking as a scan of every slot).
#[derive(Clone)]
pub struct ThreadTable {
    slots: Vec<Option<Thread>>,
    live: [u64; MAX_THREADS / 64],
}

impl Default for ThreadTable {
    fn default() -> Self {
        Self { slots: vec![None; MAX_THREADS], live: [0; MAX_THREADS / 64] }
    }
}

impl ThreadTable {
    pub fn get(&self, id: usize) -> Option<&Thread> {
        self.slots.get(id).and_then(|t| t.as_ref())
    }

    pub fn get_mut(&mut self, id: usize) -> Option<&mut Thread> {
        self.slots.get_mut(id).and_then(|t| t.as_mut())
    }

    pub fn put(&mut self, id: usize, t: Thread) {
        self.slots[id] = Some(t);
        self.live[id / 64] |= 1 << (id % 64);
    }

    pub fn remove(&mut self, id: usize) {
        if id < MAX_THREADS {
            self.slots[id] = None;
            self.live[id / 64] &= !(1 << (id % 64));
        }
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// The first free id at or above `from`.
    pub fn free_from(&self, from: usize) -> Option<usize> {
        (from..MAX_THREADS).find(|&i| self.live[i / 64] & (1 << (i % 64)) == 0)
    }

    /// Occupied ids, ascending.
    pub fn ids(&self) -> LiveIds {
        LiveIds { live: self.live, word: 0 }
    }

    /// Live threads with their ids, ascending.
    pub fn iter(&self) -> impl Iterator<Item = (usize, &Thread)> {
        self.ids().map(|i| (i, self.slots[i].as_ref().unwrap()))
    }
}

/// The ids of a [`ThreadTable`]'s occupied slots, ascending: a plain loop
/// over the bitmask words (the scheduler scans them on every yield).
pub struct LiveIds {
    live: [u64; MAX_THREADS / 64],
    word: usize,
}

impl Iterator for LiveIds {
    type Item = usize;
    #[inline]
    fn next(&mut self) -> Option<usize> {
        while self.word < self.live.len() {
            let bits = self.live[self.word];
            if bits != 0 {
                self.live[self.word] = bits & (bits - 1);
                return Some(self.word * 64 + bits.trailing_zeros() as usize);
            }
            self.word += 1;
        }
        None
    }
}
pub const MAX_SEMAS: usize = 256;
/// Assumption: a handler returning a negative value ends the chain of
/// handlers for that cause (the others still run otherwise).
pub const NEGATIVE_RETURN_STOPS_CHAIN: bool = true;
/// Assumption (OSD settings, no BIOS): English, 4:3, RGB / composite,
/// config version 1, time zone 0. ConfigParam bit fields (ps2sdk
/// `osd_config.h`): spdif 0, screenType 2:1, videoOutput 3,
/// japLanguage 4, ps1drv 12:5, version 15:13, language 20:16,
/// timezone 31:21.
pub const OSD_CONFIG: u32 = (1 << 4) | (1 << 13) | (1 << 16);

// SIF register ids (ps2sdk sifdma.h).
pub const SIF_REG_MAINADDR: u32 = 1;
pub const SIF_REG_SUBADDR: u32 = 2;
pub const SIF_REG_MSFLAG: u32 = 3;
pub const SIF_REG_SMFLAG: u32 = 4;
pub const SIF_REG_ID_SYSTEM: u32 = 0x8000_0000;
pub const SIF_DMA_INT_O: u32 = 0x4;

// Thread states (kernel.h).
pub const THS_RUN: u32 = 0x01;
pub const THS_READY: u32 = 0x02;
pub const THS_WAIT: u32 = 0x04;
pub const THS_SUSPEND: u32 = 0x08;
pub const THS_DORMANT: u32 = 0x10;
pub const TSW_NONE: u32 = 0;
pub const TSW_SLEEP: u32 = 1;
pub const TSW_SEMA: u32 = 2;

/// Status for game code: kernel mode, interrupts on (IE, EIE, INT0,
/// INT1), COP0 / FPU / VU0 usable.
pub const STATUS_GAME: u32 =
    status::IE | status::EIE | status::IM2 | status::IM3 | status::CU0 | status::CU1 | status::CU2;
/// Status while a handler runs: IE off (no nesting).
pub const STATUS_HANDLER: u32 = STATUS_GAME & !status::IE;

// ---- memory map (TLB) -----------------------------------------------------

/// Sets up the TLB like the PS2 kernel's documented memory map (EE
/// User's Manual memory map; public PS2 memory map descriptions):
///
/// | virtual                  | physical      | attribute            |
/// |--------------------------|---------------|----------------------|
/// | 0x7000_0000 (16 KiB)     | scratchpad    | S bit                |
/// | 0x1000_0000 (64 KiB)     | registers     | uncached             |
/// | 0x1100_0000 (64 KiB)     | VU memory     | uncached             |
/// | 0x1200_0000 (64 KiB)     | GS registers  | uncached             |
/// | 0x0000_0000 (2 x 16 MiB) | main memory   | cached               |
/// | 0x2000_0000 (2 x 16 MiB) | main memory   | uncached             |
/// | 0x3000_0000 (2 x 16 MiB) | main memory   | uncached accelerated |
/// | 0x1FC0_0000 (4 MiB)      | boot ROM      | uncached             |
///
/// Entries are global and wired; the rest of the TLB is cleared. The CPU
/// then runs game code in kernel mode ([`STATUS_GAME`]).
pub fn setup_tlb(ee: &mut Ee) {
    const V: u32 = 1 << 1;
    const D: u32 = 1 << 2;
    const UNC: u32 = 2 << 3;
    const CACHED: u32 = 3 << 3;
    const UCA: u32 = 7 << 3;
    const S: u32 = 1 << 31;
    let lo = |pa: u32, c: u32| ((pa >> 12) << 6) | c | D | V;
    let m16k = 0x0000_6000;
    let m64k = 0x0001_E000;
    let m4m = 0x007F_E000;
    let m16m = 0x01FF_E000;
    let entries = [
        // Keep the null page readable for the exception-handler table, but
        // read-only. A store there exercises the kernel's TLB store handler.
        (0, 0, lo(0, CACHED) & !D, lo(0x1000, CACHED)),
        (m16k, 0x7000_0000, S | D | V, 0),
        (m64k, 0x1000_0000, lo(0x1000_0000, UNC), 0),
        (m64k, 0x1100_0000, lo(0x1100_0000, UNC), 0),
        (m64k, 0x1200_0000, lo(0x1200_0000, UNC), 0),
        (m16m, 0x0000_0000, lo(0, CACHED), lo(0x0100_0000, CACHED)),
        (m16m, 0x2000_0000, lo(0, UNC), lo(0x0100_0000, UNC)),
        (m16m, 0x3000_0000, lo(0, UCA), lo(0x0100_0000, UCA)),
        (m4m, 0x1F80_0000, 0, lo(0x1FC0_0000, UNC)),
    ];
    ee.tlb = [TlbEntry::default(); aruanps2_ee::TLB_ENTRIES];
    for (i, &(mask, hi, lo0, lo1)) in entries.iter().enumerate() {
        ee.tlb[i] = TlbEntry {
            mask,
            hi,
            lo0,
            lo1,
            g: true,
        };
    }
    ee.cop0[reg::WIRED] = entries.len() as u32;
    ee.cop0[reg::STATUS] = STATUS_GAME;
    ee.cop0[reg::ENTRYHI] = 0;
    ee.refresh();
}

/// Virtual -> physical for the kernel's own accesses to game memory,
/// following [`setup_tlb`] and kseg0 / kseg1. `None` for the scratchpad
/// and unmapped addresses.
pub fn phys(va: u32) -> Option<u32> {
    match va {
        0x0000_0000..=0x01FF_FFFF => Some(va),
        0x2000_0000..=0x21FF_FFFF => Some(va - 0x2000_0000),
        0x3000_0000..=0x31FF_FFFF => Some(va - 0x3000_0000),
        0x1000_0000..=0x1200_FFFF | 0x1FC0_0000..=0x1FFF_FFFF => Some(va),
        0x8000_0000..=0xBFFF_FFFF => Some(va & 0x1FFF_FFFF),
        _ => None,
    }
}

/// The machine as a game's thread sees it: with the scratchpad, which is part
/// of the CPU and not on the bus. Games run threads on stacks there and pass
/// the kernel lists and results on them (measured: Jak and Daxter's transfer
/// lists for the IOP).
pub struct Game<'a> {
    pub bus: &'a mut Bus,
    pub spr: &'a mut [u8],
}

impl std::ops::Deref for Game<'_> {
    type Target = Bus;
    fn deref(&self) -> &Bus { self.bus }
}

impl std::ops::DerefMut for Game<'_> {
    fn deref_mut(&mut self) -> &mut Bus { self.bus }
}

impl Game<'_> {
    fn spr(&mut self, va: u32, n: usize) -> Option<&mut [u8]> {
        if !(0x7000_0000..0x7000_4000).contains(&va) { return None; }
        let at = (va & 0x3FFF) as usize;
        self.spr.get_mut(at..at + n)
    }
    fn rd32(&mut self, va: u32) -> u32 {
        let va = va & !3;
        if let Some(m) = self.spr(va, 4) { return u32::from_le_bytes((&*m).try_into().unwrap()); }
        phys(va).map_or(0, |a| self.bus.read32(a))
    }
    fn wr32(&mut self, va: u32, v: u32) {
        let va = va & !3;
        if let Some(m) = self.spr(va, 4) {
            m.copy_from_slice(&v.to_le_bytes());
        } else if let Some(a) = phys(va) {
            self.bus.write32(a, v);
        }
    }
    fn rd8(&mut self, va: u32) -> Option<u8> {
        if let Some(m) = self.spr(va, 1) { return Some(m[0]); }
        phys(va).map(|a| self.bus.read8(a))
    }
    fn wr8(&mut self, va: u32, v: u8) {
        if let Some(m) = self.spr(va, 1) {
            m[0] = v;
        } else if let Some(a) = phys(va) {
            self.bus.write8(a, v);
        }
    }
}

/// An address the DMAC can use for `va` (scratchpad = SPR bit + offset).
pub fn dma_addr(va: u32) -> u32 {
    if (0x7000_0000..0x7000_4000).contains(&va) {
        0x8000_0000 | (va & 0x3FFF)
    } else {
        phys(va).unwrap_or(va) & 0x01FF_FFFF
    }
}

// ---- state ------------------------------------------------------------------

/// A saved CPU context (the full 128-bit register file).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ctx {
    pub gpr: [u128; 32],
    pub hi: u128,
    pub lo: u128,
    pub sa: u32,
    pub pc: u32,
    pub fpr: [u32; 32],
    pub acc: u32,
    pub fcr31: u32,
    pub status: u32,
}

impl Default for Ctx {
    fn default() -> Self {
        Ctx {
            gpr: [0; 32],
            hi: 0,
            lo: 0,
            sa: 0,
            pc: 0,
            fpr: [0; 32],
            acc: 0,
            fcr31: 0,
            status: STATUS_GAME,
        }
    }
}

impl Ctx {
    pub fn take(cpu: &EeRegs, pc: u32) -> Ctx {
        Ctx {
            gpr: cpu.gpr,
            hi: cpu.hi,
            lo: cpu.lo,
            sa: cpu.sa,
            pc,
            fpr: cpu.fpr,
            acc: cpu.acc,
            fcr31: cpu.fcr31,
            status: cpu.cop0[reg::STATUS] & !(status::EXL | status::ERL),
        }
    }
    /// [`Ctx::take`] written in place: a thread switch saves straight
    /// into the thread's own context, without a temporary copy.
    pub fn store(&mut self, cpu: &EeRegs, pc: u32) {
        self.gpr = cpu.gpr;
        self.hi = cpu.hi;
        self.lo = cpu.lo;
        self.sa = cpu.sa;
        self.pc = pc;
        self.fpr = cpu.fpr;
        self.acc = cpu.acc;
        self.fcr31 = cpu.fcr31;
        self.status = cpu.cop0[reg::STATUS] & !(status::EXL | status::ERL);
    }
    pub fn put(&self, cpu: &mut EeRegs) {
        cpu.gpr = self.gpr;
        cpu.gpr[0] = 0;
        cpu.hi = self.hi;
        cpu.lo = self.lo;
        cpu.sa = self.sa;
        cpu.fpr = self.fpr;
        cpu.acc = self.acc;
        cpu.fcr31 = self.fcr31;
        cpu.cop0[reg::STATUS] = self.status & !(status::EXL | status::ERL);
        cpu.jump(self.pc);
    }
    fn save(&self, w: &mut Writer) {
        for g in self.gpr.iter().chain([&self.hi, &self.lo]) {
            w.u64(*g as u64);
            w.u64((*g >> 64) as u64);
        }
        w.u32(self.sa);
        w.u32(self.pc);
        w.u32s(&self.fpr);
        w.u32(self.acc);
        w.u32(self.fcr31);
        w.u32(self.status);
    }
    fn load(r: &mut Reader) -> Result<Ctx, String> {
        let mut c = Ctx::default();
        let mut q = || -> Result<u128, String> { Ok(r.u64()? as u128 | (r.u64()? as u128) << 64) };
        for g in c.gpr.iter_mut() {
            *g = q()?;
        }
        c.hi = q()?;
        c.lo = q()?;
        c.sa = r.u32()?;
        c.pc = r.u32()?;
        let f = r.u32s()?;
        if f.len() != 32 {
            return Err("kernel: bad context".into());
        }
        c.fpr.copy_from_slice(&f);
        c.acc = r.u32()?;
        c.fcr31 = r.u32()?;
        c.status = r.u32()?;
        Ok(c)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Thread {
    pub status: u32,
    pub wait: u32,
    pub wait_id: u32,
    pub func: u32,
    pub stack: u32,
    pub stack_size: u32,
    pub gp: u32,
    pub init_prio: u32,
    pub prio: u32,
    pub attr: u32,
    pub option: u32,
    pub wakeups: u32,
    /// Order in the ready queue of its priority (smaller = earlier).
    pub seq: u64,
    pub ctx: Ctx,
}

impl Thread {
    /// The thread ends: DORMANT, with the priority it was created with.
    fn retire(&mut self) {
        self.status = THS_DORMANT;
        self.wait = TSW_NONE;
        self.wait_id = 0;
        self.prio = self.init_prio;
        self.wakeups = 0;
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sema {
    pub count: i32,
    pub max: i32,
    pub init: i32,
    pub attr: u32,
    pub option: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Handler {
    pub cause: u32,
    pub id: u32,
    pub func: u32,
    pub arg: u32,
    pub gp: u32,
    pub enabled: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Alarm {
    pub id: u32,
    pub due: u64,
    pub time: u32,
    pub func: u32,
    pub arg: u32,
    pub gp: u32,
}

/// One handler call queued by the interrupt dispatch.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Call {
    /// 0 = INTC, 1 = DMAC, 2 = alarm, 3 = SBUS, [`CALL_T3`] = the timer 3
    /// dispatcher a game installed ([`T3_DISPATCH_SLOT`]).
    pub kind: u32,
    pub cause: u32,
    pub func: u32,
    pub a: [u32; 3],
    pub gp: u32,
}

/// `Call::kind` of the installed timer 3 dispatcher.
pub const CALL_T3: u32 = 4;

impl Call {
    fn save(&self, w: &mut Writer) {
        w.u32s(&[
            self.kind, self.cause, self.func, self.a[0], self.a[1], self.a[2], self.gp,
        ]);
    }
    fn load(r: &mut Reader) -> Result<Call, String> {
        let f = r.u32s()?;
        if f.len() != 7 {
            return Err("kernel: bad state".into());
        }
        Ok(Call {
            kind: f[0],
            cause: f[1],
            func: f[2],
            a: [f[3], f[4], f[5]],
            gp: f[6],
        })
    }
}

/// An interrupt being dispatched.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Irq {
    pub saved: Ctx,
    pub calls: VecDeque<Call>,
    pub current: Option<Call>,
    pub ch5_restart: bool,
}

/// A SIF1 transfer list waiting to start.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SifList {
    pub id: u32,
    /// (source, IOP destination, bytes, attr)
    pub items: Vec<[u32; 4]>,
}

#[derive(Clone)]
pub struct Kernel {
    pub threads: ThreadTable,
    pub current: Option<usize>,
    pub seq: u64,
    pub semas: Vec<Option<Sema>>,
    pub intc: Vec<Handler>,
    pub dmac: Vec<Handler>,
    pub sbus: BTreeMap<u32, u32>,
    /// SetV*Handler registrations: (call number << 8 | cause) -> handler.
    pub vhandlers: BTreeMap<u32, u32>,
    pub next_handler: u32,
    pub alarms: Vec<Alarm>,
    pub next_alarm: u32,
    pub irq: Option<Irq>,
    /// Return frames of SetSyscall handlers: (pc, ra, status).
    pub usys_stack: Vec<[u32; 3]>,
    pub sif_queue: VecDeque<SifList>,
    pub sif_active: u32,
    pub sif_done: u32,
    pub sif_next: u32,
    pub sif_ring: u32,
    pub sif_sregs: [u32; 32],
    pub gs_imr: u64,
    pub vsync_flag: [u32; 2],
    pub heap_end: u32,
    pub osd: u32,
    pub boot_args: Vec<String>,
    pub exec_pending: bool,
    pub halted: Option<String>,
    pub next_poll: u64,
    pub syscalls: u64,
    pub log: VecDeque<String>,
    pub unknown: BTreeMap<i32, u32>,
    /// Debug only (`PS2_KTRACE` set): print every syscall to stderr. Not
    /// machine state.
    pub trace: bool,
}

const LOG_LINES: usize = 64;
/// The EE's time for a kernel call served here: an estimate of the
/// dispatch, the operation and the return together.
const SERVICE_CYCLES: u32 = 128;
/// More for changing threads: at least 70 registers (the GPRs, HI and LO
/// as quadwords, the FPU's) stored and as many loaded, one a cycle.
const SWITCH_CYCLES: u32 = 140;

fn yield_cycles(switched: bool) -> u32 {
    SERVICE_CYCLES + if switched { SWITCH_CYCLES } else { 0 }
}
pub const KERNEL_STATE_VERSION: u32 = 3;

impl Default for Kernel {
    fn default() -> Self {
        Self::new()
    }
}

fn neg1() -> u128 {
    u64::MAX as u128
}

impl Kernel {
    pub fn new() -> Kernel {
        Kernel {
            threads: ThreadTable::default(),
            current: None,
            seq: 0,
            semas: vec![None; MAX_SEMAS],
            intc: Vec::new(),
            dmac: Vec::new(),
            sbus: BTreeMap::new(),
            vhandlers: BTreeMap::new(),
            next_handler: 1,
            alarms: Vec::new(),
            next_alarm: 1,
            irq: None,
            usys_stack: Vec::new(),
            sif_queue: VecDeque::new(),
            sif_active: 0,
            sif_done: 0,
            sif_next: 1,
            sif_ring: 0,
            sif_sregs: [0; 32],
            gs_imr: 0x7F00,
            vsync_flag: [0; 2],
            heap_end: 0,
            osd: OSD_CONFIG,
            boot_args: Vec::new(),
            exec_pending: false,
            halted: None,
            next_poll: u64::MAX,
            syscalls: 0,
            log: VecDeque::new(),
            unknown: BTreeMap::new(),
            trace: std::env::var_os("PS2_KTRACE").is_some(),
        }
    }

    /// Power-on set-up of the kernel side of the machine: vector /
    /// trampoline words, DMAC enabled, SIF0 receiving.
    pub fn install(&mut self, bus: &mut Bus) {
        bus.intc.per_event = true;
        for a in [
            K_VEC_REFILL,
            K_VEC_COUNTER,
            K_VEC_DEBUG,
            K_VEC_COMMON,
            K_VEC_INT,
            K_RET_HANDLER,
            K_RET_THREAD,
            K_IDLE,
            K_RET_USYS,
            K_HALT,
        ] {
            bus.write32(a & 0x1FFF_FFFF, 0);
        }
        for n in 0..SYSCALLS {
            bus.write32(K_SYSTAB + 4 * n, 0);
        }
        bus.hw_write32(dmac::D_CTRL, dmac::CTRL_DMAE);
        sif0_start(bus);
    }

    /// Starts `entry` as the main thread (ExecPS2 semantics): thread 1,
    /// `gp`, `sp` = top of memory, `a0` = `a1` = 0; the arguments reach
    /// the program through SetupThread's argument block. Every other
    /// thread, handler and alarm is dropped.
    ///
    /// Measured: the entry code of Cold Fear and Dororo reads the word at
    /// `a0 + 4` when a0 is not 0 (with a0 = argc = 1 Cold Fear faults
    /// reading address 5) and starts normally with a0 = 0. Assumption:
    /// a0 = 0 (no argument block in registers).
    pub fn start_main(
        &mut self,
        cpu: &mut EeRegs,
        entry: u32,
        gp: u32,
        args: Vec<String>,
    ) {
        self.threads.clear();
        self.intc.clear();
        self.dmac.clear();
        self.alarms.clear();
        self.irq = None;
        self.usys_stack.clear();
        self.exec_pending = false;
        self.halted = None;
        self.boot_args = args;
        let mut ctx = Ctx {
            pc: entry,
            ..Default::default()
        };
        ctx.gpr[28] = gp as u128;
        ctx.gpr[29] = (MEM_SIZE - 0x10) as u128;
        ctx.gpr[31] = K_RET_THREAD as u128;
        self.seq += 1;
        self.threads.put(1, Thread {
            status: THS_RUN,
            func: entry,
            stack: MEM_SIZE - 0x10_000,
            stack_size: 0x10_000,
            gp,
            init_prio: MAIN_PRIORITY,
            prio: MAIN_PRIORITY,
            seq: self.seq,
            ctx: ctx.clone(),
            ..Default::default()
        });
        self.current = Some(1);
        ctx.put(cpu);
    }

    /// Writes the argument block `{argc; argv[16]; payload[256]}` at
    /// physical `at`; returns (argc, argv address).
    fn write_args(&self, bus: &mut Bus, at: u32) -> (u32, u32) {
        let n = self.boot_args.len().min(16) as u32;
        bus.write32(at, n);
        let mut p = at + 4 + 64;
        let end = at + 4 + 64 + 256;
        let mut written = 0;
        for (i, a) in self.boot_args.iter().take(16).enumerate() {
            let b = a.as_bytes();
            if p + b.len() as u32 + 1 > end {
                break;
            }
            bus.write32(at + 4 + 4 * i as u32, p);
            for &c in b {
                bus.write8(p, c);
                p += 1;
            }
            bus.write8(p, 0);
            p += 1;
            written += 1;
        }
        bus.write32(at, written);
        (written, at + 4)
    }

    fn note(&mut self, s: String) {
        if self.log.len() >= LOG_LINES {
            self.log.pop_front();
        }
        self.log.push_back(s);
    }

    fn halt(&mut self, cpu: &mut EeRegs, why: String) {
        self.note(format!("halt: {why}"));
        self.halted = Some(why);
        self.current = None;
        self.irq = None;
        cpu.cop0[reg::STATUS] = STATUS_GAME & !(status::IE | status::EIE);
        cpu.jump(K_HALT);
    }

    // ---- memory helpers ---------------------------------------------------

    fn rd32(bus: &mut Game, va: u32) -> u32 { bus.rd32(va) }
    fn wr32(bus: &mut Game, va: u32, v: u32) { bus.wr32(va, v) }
    fn rd_str(bus: &mut Game, va: u32, max: usize) -> String {
        let mut s = Vec::new();
        for i in 0..max as u32 {
            let Some(c) = bus.rd8(va.wrapping_add(i)) else {
                break;
            };
            if c == 0 {
                break;
            }
            s.push(c);
        }
        String::from_utf8_lossy(&s).into_owned()
    }

    // ---- scheduling -------------------------------------------------------

    fn thread(&mut self, id: u32) -> Option<&mut Thread> {
        self.threads.get_mut(id as usize)
    }

    /// The thread id a call means (0 = the calling thread).
    fn tid(&self, id: u32) -> u32 {
        if id == 0 {
            self.current.unwrap_or(0) as u32
        } else {
            id
        }
    }

    /// Ends a wait / start: READY (or SUSPEND if suspended) at the back
    /// of its priority's queue.
    fn make_ready(&mut self, id: usize) {
        self.seq += 1;
        if let Some(t) = self.threads.get_mut(id) {
            t.status = if t.status & THS_SUSPEND != 0 {
                THS_SUSPEND
            } else {
                THS_READY
            };
            t.wait = TSW_NONE;
            t.wait_id = 0;
            t.seq = self.seq;
        }
    }

    /// The thread that should run: the ready / running thread with the
    /// best (lowest) priority, earliest in its queue.
    pub fn pick(&self) -> Option<usize> {
        let mut best: Option<(u32, u64, usize)> = None;
        for (i, t) in self.threads.iter() {
            if t.status != THS_READY && t.status != THS_RUN {
                continue;
            }
            let k = (t.prio, t.seq, i);
            if best.is_none_or(|b| k < b) {
                best = Some(k);
            }
        }
        best.map(|b| b.2)
    }

    /// Switches to the thread [`Kernel::pick`] chooses when it is not the
    /// one running. `cpu` holds the running thread's state (ready to
    /// resume); it is saved into that thread first.
    fn schedule(&mut self, cpu: &mut EeRegs) {
        let next = self.pick();
        self.switch_to(cpu, next);
    }

    /// [`Kernel::schedule`] with the pick already made.
    fn switch_to(&mut self, cpu: &mut EeRegs, next: Option<usize>) {
        if next == self.current && next.is_some() {
            return;
        }
        if let Some(cur) = self.current
            && let Some(t) = self.threads.get_mut(cur)
        {
            t.ctx.store(cpu, cpu.pc);
            if t.status == THS_RUN {
                t.status = THS_READY;
            }
        }
        self.current = next;
        match next {
            Some(n) => {
                let t = self.threads.get_mut(n).unwrap();
                t.status = THS_RUN;
                t.ctx.put(cpu);
            }
            None => {
                cpu.cop0[reg::STATUS] = STATUS_GAME;
                cpu.jump(K_IDLE);
            }
        }
    }

    // ---- polling (alarms, SIF queue, exec) ----------------------------------

    fn update_poll(&mut self, now: u64) {
        let mut p = u64::MAX;
        for a in &self.alarms {
            p = p.min(a.due);
        }
        if !self.sif_queue.is_empty() || self.sif_active != 0 || self.exec_pending {
            p = p.min(now + 256);
        }
        self.next_poll = p;
    }

    fn poll(&mut self, cpu: &mut EeRegs, bus: &mut Bus) -> bool {
        let now = cpu.cycles;
        self.sif_pump(bus);
        if self.exec_pending && self.check_exec(cpu, bus) {
            self.update_poll(now);
            return true;
        }
        let st = cpu.cop0[reg::STATUS];
        let need = status::IE | status::EIE | status::IM2;
        let open = st & need == need
            && st & (status::EXL | status::ERL) == 0
            && !cpu.in_delay
            && self.irq.is_none()
            && self.halted.is_none();
        let mut handled = false;
        if open && let Some(i) = self.alarms.iter().position(|a| a.due <= now) {
            let a = self.alarms.remove(i);
            let pc = cpu.pc;
            self.enter_irq(cpu, pc);
            let irq = self.irq.as_mut().unwrap();
            irq.calls.push_back(Call {
                kind: 2,
                cause: a.id,
                func: a.func,
                a: [a.id, a.time & 0xFFFF, a.arg],
                gp: a.gp,
            });
            self.next_call(cpu, bus);
            handled = true;
        }
        self.update_poll(now);
        if !handled && self.alarms.iter().any(|a| a.due <= now) {
            self.next_poll = now + 64;
        }
        handled
    }

    /// Starts the next queued SIF1 list when channel 6 is free.
    fn sif_pump(&mut self, bus: &mut Bus) {
        if bus.dmac.ch[dmac::CH_SIF1].running() {
            return;
        }
        if self.sif_active != 0 {
            self.sif_done = self.sif_active;
            self.sif_active = 0;
        }
        let Some(l) = self.sif_queue.pop_front() else {
            return;
        };
        let n = l.items.len() as u32;
        if self.sif_ring + n > K_SIF1_RING_QW {
            self.sif_ring = 0;
        }
        let base = K_SIF1_RING + self.sif_ring * 16;
        for (i, it) in l.items.iter().enumerate() {
            let [src, dst, size, attr] = *it;
            let last = i as u32 + 1 == n;
            let qwc = size.div_ceil(16);
            let id = if last { dmac::TAG_REFE } else { dmac::TAG_REF };
            let mut w2 = dst & 0x00FF_FFFF;
            if last {
                w2 |= crate::iop_bus::SIF_TAG_END;
            }
            if attr & SIF_DMA_INT_O != 0 && last {
                w2 |= crate::iop_bus::SIF_TAG_IRQ;
            }
            let a = base + 16 * i as u32;
            bus.write32(a, qwc | id << 28);
            bus.write32(a + 4, dma_addr(src));
            bus.write32(a + 8, w2);
            bus.write32(a + 12, size.div_ceil(4));
        }
        self.sif_ring += n;
        let c = dmac::CH_BASE[dmac::CH_SIF1];
        bus.hw_write32(c + dmac::QWC, 0);
        bus.hw_write32(c + dmac::TADR, base);
        bus.hw_write32(
            c + dmac::CHCR,
            dmac::CHCR_DIR | dmac::MOD_CHAIN << 2 | dmac::CHCR_TTE | dmac::CHCR_STR,
        );
        self.sif_active = l.id;
    }

    // ---- interrupts -------------------------------------------------------

    fn enter_irq(&mut self, cpu: &EeRegs, resume_pc: u32) {
        self.irq = Some(Irq {
            saved: Ctx::take(cpu, resume_pc),
            ..Default::default()
        });
    }

    /// Exception vector 0x200: INT0 (INTC) / INT1 (DMAC).
    fn interrupt(&mut self, cpu: &mut EeRegs, bus: &mut Bus) {
        let epc = cpu.cop0[reg::EPC];
        if self.irq.is_some() {
            // Not reachable (IE is off in handlers): resume as is.
            cpu.cop0[reg::STATUS] &= !status::EXL;
            cpu.jump(epc);
            return;
        }
        self.enter_irq(cpu, epc);
        let mut calls = VecDeque::new();
        let mut ch5 = false;
        let pend = bus.intc.pending();
        for c in 0..15 {
            if pend & (1 << c) == 0 {
                continue;
            }
            if bus.intc.per_event {
                bus.intc.events &= !(1 << c);
            } else {
                bus.hw_write32(intc::I_STAT, 1 << c);
            }
            if c == intc::INT_SBUS {
                for (&k, &f) in &self.sbus {
                    calls.push_back(Call {
                        kind: 3,
                        cause: k,
                        func: f,
                        a: [k, 0, epc],
                        gp: cpu.gpr32(28),
                    });
                }
            }
            if c == intc::INT_TIM3 {
                let f = bus.read32(K_SYSTAB + 4 * T3_DISPATCH_SLOT);
                if f != 0 {
                    calls.push_back(Call {
                        kind: CALL_T3,
                        cause: c,
                        func: f,
                        a: [c, 0, epc],
                        gp: cpu.gpr32(28),
                    });
                }
            }
            for h in self.intc.iter().filter(|h| h.cause == c && h.enabled) {
                calls.push_back(Call {
                    kind: 0,
                    cause: c,
                    func: h.func,
                    a: [c, h.arg, epc],
                    gp: h.gp,
                });
            }
        }
        if bus.dmac.int1() {
            let s = bus.dmac.stat;
            let mut causes = Vec::new();
            for c in 0..10u32 {
                if s & (1 << c) != 0 && s & (1 << (16 + c)) != 0 {
                    causes.push(c);
                }
            }
            for bit in 13..16u32 {
                if s & (1 << bit) != 0 {
                    causes.push(bit);
                }
            }
            for &c in &causes {
                bus.hw_write32(dmac::D_STAT, 1 << c);
                if c == dmac::CH_SIF0 as u32 {
                    apply_patches(bus);
                    if bus.read32(K_FILEIO) == MAIL_MAGIC {
                        bus.write32(K_FILEIO, 0);
                        let id = bus.read32(K_FILEIO + 4);
                        if self.sema(id).is_some() { self.signal_sema(id); }
                    }
                    ch5 = true;
                }
                for h in self.dmac.iter().filter(|h| h.cause == c && h.enabled) {
                    calls.push_back(Call {
                        kind: 1,
                        cause: c,
                        func: h.func,
                        a: [c, h.arg, epc],
                        gp: h.gp,
                    });
                }
            }
        }
        let irq = self.irq.as_mut().unwrap();
        irq.calls = calls;
        irq.ch5_restart = ch5;
        self.next_call(cpu, bus);
    }

    /// Runs the next queued handler, or ends the interrupt.
    fn next_call(&mut self, cpu: &mut EeRegs, bus: &mut Bus) {
        let irq = self.irq.as_mut().unwrap();
        if let Some(c) = irq.calls.pop_front() {
            cpu.gpr[4] = c.a[0] as u128;
            cpu.gpr[5] = c.a[1] as u128;
            cpu.gpr[6] = c.a[2] as u128;
            cpu.gpr[28] = c.gp as u128;
            let sp = if c.kind == CALL_T3 { K_STACK } else { K_INT_STACK };
            cpu.gpr[29] = sp as u128;
            cpu.gpr[31] = K_RET_HANDLER as u128;
            cpu.cop0[reg::STATUS] = STATUS_HANDLER;
            cpu.jump(c.func);
            irq.current = Some(c);
            return;
        }
        let irq = self.irq.take().unwrap();
        // The game's own handler usually starts the channel again itself. A
        // block that came in since then waits in the one command buffer for
        // its interrupt (measured: Virtua Fighter 4 loses the answer to a
        // disc call to the next packet and loads forever).
        if irq.ch5_restart && bus.dmac.stat & (1 << dmac::CH_SIF0) == 0 {
            sif0_start(bus);
        }
        irq.saved.put(cpu);
        if self.halted.is_none() {
            self.schedule(cpu);
        }
    }

    fn handler_returned(&mut self, cpu: &mut EeRegs, bus: &mut Bus) {
        let Some(irq) = self.irq.as_mut() else {
            self.halt(cpu, "handler return outside an interrupt".into());
            return;
        };
        let ret = cpu.gpr32(2) as i32;
        if let Some(c) = irq.current.take()
            && NEGATIVE_RETURN_STOPS_CHAIN
            && ret < 0
            && c.kind < 2
        {
            irq.calls
                .retain(|x| !(x.kind == c.kind && x.cause == c.cause));
        }
        self.next_call(cpu, bus);
    }

    // ---- syscalls ---------------------------------------------------------

    /// RotateThreadReadyQueue: the first ready / running thread of `prio`
    /// goes to the back of its priority's queue.
    fn rotate(&mut self, prio: u32) {
        self.seq += 1;
        let seq = self.seq;
        let first = self
            .threads
            .iter()
            .filter(|(_, t)| t.prio == prio && (t.status == THS_READY || t.status == THS_RUN))
            .min_by_key(|(_, t)| t.seq)
            .map(|(i, _)| i);
        if let Some(i) = first {
            self.threads.get_mut(i).unwrap().seq = seq;
        }
    }

    /// [`Kernel::rotate`] followed by [`Kernel::pick`], in one scan of the
    /// threads. The rotation moves one thread back, so the pick is the
    /// best ready thread unless that was the moved one; then it is the
    /// better of the second best and the moved thread with its new place.
    fn rotate_and_pick(&mut self, prio: u32) -> Option<usize> {
        self.seq += 1;
        let seq = self.seq;
        let mut best: Option<(u32, u64, usize)> = None;
        let mut second: Option<(u32, u64, usize)> = None;
        let mut first: Option<(u64, usize)> = None;
        for (i, t) in self.threads.iter() {
            if t.status != THS_READY && t.status != THS_RUN {
                continue;
            }
            let k = (t.prio, t.seq, i);
            if best.is_none_or(|b| k < b) {
                second = best;
                best = Some(k);
            } else if second.is_none_or(|s| k < s) {
                second = Some(k);
            }
            if t.prio == prio && first.is_none_or(|(s, _)| t.seq < s) {
                first = Some((t.seq, i));
            }
        }
        let Some((_, moved)) = first else {
            return best.map(|b| b.2);
        };
        self.threads.get_mut(moved).unwrap().seq = seq;
        match best {
            Some(b) if b.2 == moved => {
                let back = (prio, seq, moved);
                Some(second.map_or(back, |s| s.min(back)).2)
            }
            b => b.map(|b| b.2),
        }
    }

    /// RotateThreadReadyQueue and ReferSemaStatus (including interrupt
    /// variants) run tens of thousands of times per field in busy loops.
    /// Serve them here with the same steps as
    /// [`Kernel::exception`] followed by [`Kernel::syscall`], without the
    /// general path's large frames. False = not such a call (or a game
    /// installed its own handler for it): take the general path.
    #[inline(never)]
    fn quick_poll(&mut self, cpu: &mut EeRegs, bus: &mut Game) -> bool {
        let n = (cpu.gpr32(3) as i32).unsigned_abs();
        if (cpu.cop0[reg::CAUSE] & cause::EXCCODE) >> 2 != cause::SYS
            || !matches!(n, 0x2B | 0x2C | 0x47 | 0x48)
            || self.trace
            || bus.read32(K_SYSTAB + 4 * n) != 0
        {
            return false;
        }
        self.syscalls += 1;
        cpu.cop0[reg::STATUS] &= !status::EXL;
        cpu.jump(cpu.cop0[reg::EPC].wrapping_add(4));
        if matches!(n, 0x47 | 0x48) {
            let result = self.refer_sema(bus, cpu.gpr32(4), cpu.gpr32(5));
            Self::ret(cpu, result);
            bus.hle_service = SERVICE_CYCLES;
            return true;
        }
        let prio = cpu.gpr32(4);
        let caller = self.current;
        Self::ret(cpu, if prio < 128 { prio as i32 } else { -1 });
        if prio >= 128 {
            // No such queue.
        } else if self.irq.is_none() {
            let next = self.rotate_and_pick(prio);
            self.switch_to(cpu, next);
        } else {
            self.rotate(prio);
        }
        bus.hle_service = yield_cycles(caller != self.current);
        true
    }

    fn exception(&mut self, cpu: &mut EeRegs, bus: &mut Game) {
        let code = (cpu.cop0[reg::CAUSE] & cause::EXCCODE) >> 2;
        let epc = cpu.cop0[reg::EPC];
        let vtlb_kind = match code {
            cause::TLBL => Some(cause::TLBL),
            cause::TLBS | cause::MOD => Some(cause::TLBS),
            _ => None,
        };
        if let Some(kind) = vtlb_kind
            && let Some(handler) = self.vhandlers.get(&(0x0D00 | kind)).copied()
            && handler != 0
        {
            cpu.jump(handler);
            return;
        }
        if code != cause::SYS {
            let why = format!(
                "exception {code} at {epc:08X} (word {:08X}, BadVAddr {:08X}, thread {:?})",
                Self::rd32(bus, epc),
                cpu.cop0[reg::BADVADDR],
                self.current
            );
            self.halt(cpu, why);
            return;
        }
        let num = cpu.gpr32(3) as i32;
        self.syscalls += 1;
        // Return path first: EXL off, pc after the SYSCALL.
        cpu.cop0[reg::STATUS] &= !status::EXL;
        cpu.jump(epc.wrapping_add(4));
        let slot = num.unsigned_abs() & (SYSCALLS - 1);
        let h = bus.read32(K_SYSTAB + 4 * slot);
        if num.unsigned_abs() < SYSCALLS && h != 0 {
            if self.trace {
                eprintln!(
                    "user sys {num:#x} -> {h:08X} ({:08X} {:08X} {:08X} {:08X}) ra {:08X}",
                    cpu.gpr32(4),
                    cpu.gpr32(5),
                    cpu.gpr32(6),
                    cpu.gpr32(7),
                    cpu.gpr32(31)
                );
            }
            self.usys_stack
                .push([cpu.pc, cpu.gpr32(31), cpu.cop0[reg::STATUS]]);
            // A syscall handler runs in kernel mode (an exception sets EXL,
            // EE Core manual), whatever mode the caller had: the games'
            // alarm callbacks run in user mode and end with a syscall
            // whose installed handler lives in kseg0 (measured: Virtua
            // Fighter 4). The caller's Status comes back on return.
            cpu.cop0[reg::STATUS] &= !status::KSU;
            cpu.gpr[31] = K_RET_USYS as u128;
            cpu.jump(h);
            return;
        }
        // The exception entry and HLE slot are charged separately by the EE.
        // Every call goes through the same dispatch: a game that asks for a
        // semaphore's status until it changes (measured: Virtua Fighter 4,
        // 316k times per field without this) does so at a kernel's pace.
        let caller = self.current;
        self.syscall(num, cpu, bus);
        if self.halted.is_none() && !self.exec_pending {
            bus.hle_service = yield_cycles(caller != self.current);
        }
    }

    fn ret(cpu: &mut EeRegs, v: i32) {
        cpu.set_gpr32(2, v as u32);
    }

    /// Signal a validated semaphore. Returns whether a waiter woke.
    fn signal_sema(&mut self, id: u32) -> bool {
        // Wake the first waiter (best priority, then FIFO).
        let waiter = self
            .threads
            .iter()
            .filter(|(_, t)| {
                t.status & THS_WAIT != 0 && t.wait == TSW_SEMA && t.wait_id == id
            })
            .min_by_key(|(i, t)| (t.prio, t.seq, *i))
            .map(|(i, _)| i);
        match waiter {
            Some(i) => {
                self.make_ready(i);
                true
            }
            None => {
                let s = self.sema(id).unwrap();
                // The retail EE kernel reports max_count but does not
                // discard surplus signals. A later wait can consume each
                // one, even when both were signalled by the same thread.
                s.count = s.count.saturating_add(1);
                false
            }
        }
    }

    /// Blood Omen 2 calls the SN debugger installer from main. The
    /// built-in kernel has no matching debugger extension. At the observed
    /// trap-handler registration, complete that installer at its caller.
    /// No guest instructions or kernel memory are replaced.
    fn finish_debugger_install(&self, cpu: &mut EeRegs, bus: &mut Game) -> bool {
        let handler = cpu.gpr32(5);
        let ra = cpu.gpr32(31);
        if cpu.gpr32(4) != 13 || handler & 3 != 0
            || !(0x8010_0000..0x8000_0000 + MEM_SIZE).contains(&handler)
            || ra != handler - 0x8000_0000 + 0xd8 || ra >= MEM_SIZE
        {
            return false;
        }
        let Some(boot) = self.boot_args.first() else { return false };
        let product = boot.rsplit(['\\', '/', ':']).next().unwrap_or("").trim_end_matches(";1");
        let sp = cpu.gpr32(29);
        if sp > MEM_SIZE - 16 || sp & 15 != 0 {
            return false;
        }
        // Keep the measured US addresses exact. Localized executables can
        // move the installer and main independently. Require the same trap
        // registration offset and a valid earlier return site on the stack.
        let caller = Self::rd32(bus, sp);
        if product.eq_ignore_ascii_case("SLUS_200.24") {
            if handler != 0x8046_2f60 || caller != 0x0029_7da8 {
                return false;
            }
        } else if !["SLES_507.71", "SLES_507.72", "SLES_508.15"].iter()
            .any(|id| product.eq_ignore_ascii_case(id))
            || caller & 3 != 0 || !(0x0010_0000..handler - 0x8000_0000).contains(&caller)
        {
            return false;
        }
        cpu.set_gpr32(29, sp + 16);
        cpu.set_gpr32(31, caller);
        cpu.jump(caller);
        Self::ret(cpu, 1);
        true
    }

    /// Runs syscall `num` (negative = interrupt-context variant) with the
    /// CPU already set up to return after the SYSCALL.
    pub fn syscall(&mut self, num: i32, cpu: &mut EeRegs, bus: &mut Game) {
        let a = [
            cpu.gpr32(4),
            cpu.gpr32(5),
            cpu.gpr32(6),
            cpu.gpr32(7),
            cpu.gpr32(8),
        ];
        let n = num.unsigned_abs();
        let in_irq = self.irq.is_some();
        if self.trace {
            eprintln!(
                "sys {num:#x} ({:08X} {:08X} {:08X} {:08X}) pc {:08X} ra {:08X} thread {:?} irq {in_irq}",
                a[0],
                a[1],
                a[2],
                a[3],
                cpu.pc,
                cpu.gpr32(31),
                self.current
            );
        }
        let mut resched = false;
        let r: i32 = match n {
            0x01 => 0,
            0x02 => {
                set_gs_crt(bus, a[0], a[1], a[2]);
                0
            }
            0x04 | 0x7B => {
                let why = if n == 4 {
                    format!("Exit({})", a[0] as i32)
                } else {
                    "ExecOSD".to_string()
                };
                self.halt(cpu, why);
                return;
            }
            0x06 => {
                let path = Self::rd_str(bus, a[0], 256);
                let mut args = vec![path.clone()];
                for i in 0..(a[1] as i32).clamp(0, 15) as u32 {
                    let p = Self::rd32(bus, a[2] + 4 * i);
                    args.push(Self::rd_str(bus, p, 256));
                }
                self.load_exec(cpu, bus, path, args);
                return;
            }
            0x07 => {
                let mut args = Vec::new();
                for i in 0..(a[2] as i32).clamp(0, 16) as u32 {
                    let p = Self::rd32(bus, a[3] + 4 * i);
                    args.push(Self::rd_str(bus, p, 256));
                }
                self.note(format!("ExecPS2({:08X})", a[0]));
                self.start_main(cpu, a[0], a[1], args);
                return;
            }
            0x0A => {
                self.sbus.insert(a[0], a[1]);
                a[0] as i32
            }
            0x0B => {
                self.sbus.remove(&a[0]);
                0
            }
            0x0C => {
                bus.sif.sbus_to_iop = true;
                0
            }
            0x0E if num == 14 && !in_irq && self.finish_debugger_install(cpu, bus) => return,
            0x0D..=0x0F => {
                // SetVTLBRefillHandler / SetVCommonHandler /
                // SetVInterruptHandler (number, handler): `void` in ps2sdk
                // `kernel.h`. Assumption: recorded only (the report lists
                // them), v0 = 0; the exceptions they name still stop the
                // EE with a report line.
                self.vhandlers.insert(n << 8 | (a[0] & 0xFF), a[1]);
                self.note(format!("SetV*Handler {n:#x}({:#x}, {:08X})", a[0], a[1]));
                0
            }
            0x10 | 0x12 => {
                let id = self.next_handler;
                self.next_handler += 1;
                let h = Handler {
                    cause: a[0],
                    id,
                    func: a[1],
                    arg: a[3],
                    gp: cpu.gpr32(28),
                    enabled: true,
                };
                let list = if n == 0x10 {
                    &mut self.intc
                } else {
                    &mut self.dmac
                };
                // The SDK's `next` selects the list position: -1 appends,
                // zero prepends for this cause, and an ID inserts before it.
                let pos = match a[2] as i32 {
                    -1 => list.iter().rposition(|x| x.cause == a[0]).map_or(list.len(), |i| i + 1),
                    0 => list.iter().position(|x| x.cause == a[0]).unwrap_or(list.len()),
                    _ => list.iter().position(|x| x.id == a[2]).unwrap_or(list.len()),
                };
                list.insert(pos, h);
                id as i32
            }
            0x11 | 0x13 => {
                let list = if n == 0x11 {
                    &mut self.intc
                } else {
                    &mut self.dmac
                };
                let before = list.len();
                list.retain(|h| !(h.cause == a[0] && h.id == a[1]));
                // A temporary VBlank client masks the line while unlinking.
                // Resume delivery to the kernel's remaining frame callbacks.
                let removed = list.len() < before;
                if removed && n == 0x11 && a[0] == 2 && list.iter().any(|h| h.cause == 2 && h.enabled)
                    && bus.intc.mask & 4 == 0
                {
                    bus.hw_write32(intc::I_MASK, 4);
                }
                if removed { 0 } else { -1 }
            }
            0x14 | 0x1A | 0x15 | 0x1B => {
                let on = n == 0x14 || n == 0x1A;
                let bit = 1u32 << (a[0] & 15);
                let set = bus.intc.mask & bit != 0;
                if set != on {
                    bus.hw_write32(intc::I_MASK, bit);
                    1
                } else {
                    0
                }
            }
            0x16 | 0x1C | 0x17 | 0x1D => {
                let on = n == 0x16 || n == 0x1C;
                let bit = 1u32 << (16 + (a[0] & 15));
                let set = bus.dmac.stat & bit != 0;
                if set != on {
                    bus.hw_write32(dmac::D_STAT, bit);
                    1
                } else {
                    0
                }
            }
            0x18 | 0x1E | 0xFC | 0xFD => {
                let id = self.next_alarm;
                self.next_alarm += 1;
                self.alarms.push(Alarm {
                    id,
                    due: cpu.cycles + (a[0] & 0xFFFF).max(1) as u64 * ALARM_LINE_CYCLES * bus.pace.rate,
                    time: a[0] & 0xFFFF,
                    func: a[1],
                    arg: a[2],
                    gp: cpu.gpr32(28),
                });
                self.update_poll(cpu.cycles);
                id as i32
            }
            0x19 | 0x1F | 0xFE | 0xFF => {
                let before = self.alarms.len();
                self.alarms.retain(|x| x.id != a[0]);
                if self.alarms.len() < before { 0 } else { -1 }
            }
            // The thread services answer with the thread's id when they
            // succeed. Middleware tests that (CRI's movie player wakes its
            // decoder only if ResumeThread returned the decoder's id). All
            // results below were measured with a test program of our own on
            // a console BIOS, the interrupt forms from a thread.
            0x20 => self.create_thread(bus, a[0]),
            0x21 => match self.thread(a[0]) {
                Some(t) if t.status == THS_DORMANT => {
                    self.threads.remove(a[0] as usize);
                    a[0] as i32
                }
                _ => -1,
            },
            0x22 => {
                let id = a[0];
                match self.thread(id) {
                    Some(t) if t.status == THS_DORMANT => {
                        let mut c = Ctx {
                            pc: t.func,
                            ..Default::default()
                        };
                        c.gpr[4] = a[1] as u128;
                        c.gpr[28] = t.gp as u128;
                        c.gpr[29] = (t.stack.wrapping_add(t.stack_size) & !0xF) as u128;
                        c.gpr[31] = K_RET_THREAD as u128;
                        t.ctx = c;
                        t.prio = t.init_prio;
                        t.wakeups = 0;
                        t.status = 0;
                        self.make_ready(id as usize);
                        resched = true;
                        id as i32
                    }
                    _ => -1,
                }
            }
            0x23 | 0x24 => {
                if in_irq {
                    -1
                } else {
                    if let Some(cur) = self.current {
                        if n == 0x24 {
                            self.threads.remove(cur);
                        } else if let Some(t) = self.threads.get_mut(cur) {
                            t.retire();
                        }
                        self.current = None;
                    }
                    self.schedule(cpu);
                    return;
                }
            }
            0x25 | 0x26 => {
                let id = a[0];
                if Some(id as usize) == self.current {
                    -1
                } else {
                    match self.thread(id) {
                        Some(t) if t.status != THS_DORMANT => {
                            t.retire();
                            resched = true;
                            id as i32
                        }
                        _ => -1,
                    }
                }
            }
            0x27 | 0x28 => 0,
            0x29 | 0x2A => {
                let id = self.tid(a[0]);
                match self.thread(id) {
                    Some(t) if a[1] < 128 && t.status != THS_DORMANT => {
                        let old = t.prio;
                        t.prio = a[1];
                        resched = true;
                        old as i32
                    }
                    _ => -1,
                }
            }
            0x2B | 0x2C if a[0] < 128 => {
                self.rotate(a[0]);
                resched = true;
                a[0] as i32
            }
            0x2B | 0x2C => -1,
            0x2D | 0x2E => {
                let id = a[0];
                match self.thread(id) {
                    Some(t) if t.status & THS_WAIT != 0 => {
                        t.ctx.gpr[2] = neg1();
                        self.make_ready(id as usize);
                        resched = true;
                        id as i32
                    }
                    // Nothing to release is no error.
                    Some(_) => id as i32,
                    None => -1,
                }
            }
            0x2F => self.current.unwrap_or(0) as i32,
            0x30 | 0x31 => {
                let id = self.tid(a[0]);
                match self.thread(id).cloned() {
                    Some(t) => {
                        if a[1] != 0 {
                            let f = [
                                t.status,
                                t.func,
                                t.stack,
                                t.stack_size,
                                t.gp,
                                t.init_prio,
                                t.prio,
                                t.attr,
                                t.option,
                                t.wait,
                                t.wait_id,
                                t.wakeups,
                            ];
                            for (i, v) in f.iter().enumerate() {
                                Self::wr32(bus, a[1] + 4 * i as u32, *v);
                            }
                        }
                        // A self-suspended thread can observe its suspended
                        // state once; the kernel then resumes it when no peer
                        // is runnable, as the EE scheduler does in this case.
                        if id as usize == self.current.unwrap_or(usize::MAX)
                            && t.status & THS_SUSPEND != 0
                            && let Some(current) = self.threads.get_mut(id as usize)
                        {
                            current.status = THS_RUN;
                        }
                        t.status as i32
                    }
                    // An id without a thread has status 0.
                    None if (id as usize) < MAX_THREADS => {
                        if a[1] != 0 { Self::wr32(bus, a[1], 0); }
                        0
                    }
                    None => -1,
                }
            }
            0x32 => {
                let cur = self.current.unwrap_or(0);
                match self.threads.get_mut(cur) {
                    Some(t) if !in_irq => {
                        if t.wakeups > 0 {
                            t.wakeups -= 1;
                            cur as i32
                        } else {
                            t.status = THS_WAIT;
                            t.wait = TSW_SLEEP;
                            Self::ret(cpu, cur as i32);
                            self.current_blocks(cpu);
                            return;
                        }
                    }
                    _ => -1,
                }
            }
            0x33 | 0x34 => {
                // The running thread cannot be woken, not even by a handler:
                // libkernel hands that case to a thread of its own.
                let id = a[0];
                let running = self.current == Some(id as usize);
                match self.thread(id) {
                    Some(t) if t.status & THS_WAIT != 0 && t.wait == TSW_SLEEP => {
                        self.make_ready(id as usize);
                        resched = true;
                        id as i32
                    }
                    Some(t) if t.status != THS_DORMANT && !running => {
                        t.wakeups += 1;
                        id as i32
                    }
                    _ => -1,
                }
            }
            0x35 | 0x36 => {
                let id = self.tid(a[0]);
                match self.thread(id) {
                    Some(t) => std::mem::take(&mut t.wakeups) as i32,
                    None if (id as usize) < MAX_THREADS => 0,
                    None => -1,
                }
            }
            0x37 | 0x38 => {
                let id = a[0];
                let own = n == 0x37 && self.current == Some(id as usize);
                match self.thread(id) {
                    Some(t) if t.status & (THS_DORMANT | THS_SUSPEND) == 0 => {
                        // A thread may suspend itself; rescheduling lets a
                        // different runnable thread resume it later.
                        t.status |= THS_SUSPEND;
                        t.status &= !(THS_READY | THS_RUN);
                        // With no peer ready, self-suspend returns into the
                        // guest so it can observe status before idle resumes it.
                        resched = !own;
                        id as i32
                    }
                    _ => -1,
                }
            }
            0x39 | 0x3A => {
                let id = a[0];
                match self.thread(id) {
                    Some(t) if t.status & THS_SUSPEND != 0 => {
                        t.status &= !THS_SUSPEND;
                        if t.status == 0 {
                            self.make_ready(id as usize);
                        }
                        resched = true;
                        id as i32
                    }
                    _ => -1,
                }
            }
            0x3C => self.setup_thread(bus, a),
            0x3D => {
                let end = if a[1] as i32 == -1 {
                    self.current
                        .and_then(|c| self.threads.get(c))
                        .map(|t| t.stack)
                        .unwrap_or(MEM_SIZE)
                } else {
                    a[0].wrapping_add(a[1])
                };
                self.heap_end = end;
                end as i32
            }
            0x3E => self.heap_end as i32,
            0x40 => {
                let init = Self::rd32(bus, a[0] + 8) as i32;
                let max = Self::rd32(bus, a[0] + 4) as i32;
                match (1..MAX_SEMAS).find(|&i| self.semas[i].is_none()) {
                    Some(i) if init >= 0 => {
                        self.semas[i] = Some(Sema {
                            count: init,
                            max,
                            init,
                            attr: Self::rd32(bus, a[0] + 16),
                            option: Self::rd32(bus, a[0] + 20),
                        });
                        i as i32
                    }
                    _ => -1,
                }
            }
            0x41 | 0x49 => {
                let id = a[0];
                if self.sema(id).is_none() {
                    -1
                } else {
                    self.semas[id as usize] = None;
                    for i in self.threads.ids() {
                        if let Some(t) = self.threads.get_mut(i)
                            && t.status & THS_WAIT != 0
                            && t.wait == TSW_SEMA
                            && t.wait_id == id
                        {
                            t.ctx.gpr[2] = neg1();
                            self.make_ready(i);
                            resched = true;
                        }
                    }
                    id as i32
                }
            }
            0x42 | 0x43 => {
                let id = a[0];
                if self.sema(id).is_none() {
                    -1
                } else {
                    resched = self.signal_sema(id);
                    id as i32
                }
            }
            0x44 => {
                let id = a[0];
                let cur = self.current;
                match self.sema(id) {
                    None => -1,
                    Some(s) if s.count > 0 => {
                        s.count -= 1;
                        id as i32
                    }
                    Some(_) if in_irq || cur.is_none() => -1,
                    Some(_) => {
                        let cur = cur.unwrap();
                        self.seq += 1;
                        let seq = self.seq;
                        let t = self.threads.get_mut(cur).unwrap();
                        t.status = THS_WAIT;
                        t.wait = TSW_SEMA;
                        t.wait_id = id;
                        t.seq = seq;
                        Self::ret(cpu, id as i32);
                        self.current_blocks(cpu);
                        return;
                    }
                }
            }
            0x45 | 0x46 => match self.sema(a[0]) {
                Some(s) if s.count > 0 => {
                    s.count -= 1;
                    a[0] as i32
                }
                _ => -1,
            },
            0x47 | 0x48 => self.refer_sema(bus, a[0], a[1]),
            0x4A => {
                self.osd = Self::rd32(bus, a[0]);
                0
            }
            0x4B => {
                Self::wr32(bus, a[0], self.osd);
                0
            }
            0x6E => 0,
            0x6F => {
                for i in 0..a[1].min(0x1000) {
                    bus.wr8(a[0].wrapping_add(i), 0);
                }
                0
            }
            0x4C..=0x4F => 0,
            0x5C..=0x5F => {
                let on = n == 0x5C || n == 0x5E;
                let list = if n <= 0x5D {
                    &mut self.intc
                } else {
                    &mut self.dmac
                };
                match list.iter_mut().find(|h| h.cause == a[0] && h.id == a[1]) {
                    Some(h) => {
                        h.enabled = on;
                        0
                    }
                    None => -1,
                }
            }
            // FlushCache: 0 writes the data cache back, 1 / 3 invalidate
            // it (ps2sdk WRITEBACK_DCACHE / INVALIDATE_DCACHE /
            // INVALIDATE_CACHE), 2 is the instruction cache.
            0x64 if a[0] == 0 => {
                bus.bus.dcache.now = bus.bus.clock();
                bus.bus.dcache.write_back_all(&bus.bus.ram);
                0
            }
            0x64 if a[0] & 1 != 0 => {
                bus.bus.dcache.now = bus.bus.clock();
                bus.bus.dcache.invalidate_all(&mut bus.bus.ram);
                0
            }
            0x60..=0x62 | 0x64 | 0x66 | 0x68 | 0x6A | 0x75 | 0x82 | 0x85 | 0x86 | 0x7D | 0x80 => 0,
            0x63 | 0x67 => cpu.cop0[(a[0] & 31) as usize] as i32,
            0x6B => {
                self.sif_queue.clear();
                0
            }
            0x70 => self.gs_imr as i32,
            0x71 => {
                self.gs_imr = a[0] as u64;
                bus.gs.priv_write(crate::gs::regs::P_IMR, a[0] as u64);
                0
            }
            0x73 => {
                self.vsync_flag = [a[0], a[1]];
                0
            }
            0x74 => {
                self.note(format!("SetSyscall({:#x}, {:08X})", a[0], a[1]));
                // Every number is installed as asked (0 = back to the
                // kernel's own call).
                bus.write32(K_SYSTAB + 4 * (a[0] & (SYSCALLS - 1)), a[1]);
                let t3 = 1 << intc::INT_TIM3;
                if a[0] == T3_DISPATCH_SLOT && a[1] != 0 && bus.intc.mask & t3 == 0 {
                    // I_MASK writes toggle.
                    bus.hw_write32(intc::I_MASK, t3);
                }
                0
            }
            0x76 => {
                self.sif_pump(bus);
                let id = a[0];
                if id == 0 || id <= self.sif_done {
                    -1
                } else if id == self.sif_active {
                    0
                } else {
                    1
                }
            }
            0x77 => self.sif_set_dma(bus, a[0], a[1]),
            0x78 => {
                sif0_start(bus);
                0
            }
            0x79 => {
                self.sif_set_reg(bus, a[0], a[1]);
                0
            }
            0x7A => self.sif_get_reg(bus, a[0]) as i32,
            0x7C => {
                if self.trace {
                    let w: Vec<u32> = (0..8).map(|i| Self::rd32(bus, a[1] + 4 * i)).collect();
                    let txt: Vec<String> = w.iter().map(|&p| Self::rd_str(bus, p, 120)).collect();
                    eprintln!("  deci2 {:08X?} {:?}", w, txt);
                }
                -1
            }
            0x7E => 0,
            0x7F => MEM_SIZE as i32,
            _ => {
                *self.unknown.entry(num).or_insert(0) += 1;
                self.note(format!("unknown syscall {num:#x}"));
                0
            }
        };
        Self::ret(cpu, r);
        if resched && !in_irq {
            self.schedule(cpu);
        }
    }

    /// The calling thread just blocked (its state is in `cpu`, set up to
    /// return): save it and run something else.
    fn current_blocks(&mut self, cpu: &mut EeRegs) {
        if let Some(cur) = self.current
            && let Some(t) = self.threads.get_mut(cur)
        {
            t.ctx.store(cpu, cpu.pc);
        }
        self.current = None;
        self.schedule(cpu);
    }

    fn refer_sema(&self, bus: &mut Game, id: u32, dest: u32) -> i32 {
        let Some(Some(s)) = self.semas.get(id as usize) else { return -1 };
        if dest == 0 { return id as i32; }
        let waiting = self.threads.iter().filter(|(_, t)| {
            t.status & THS_WAIT != 0 && t.wait == TSW_SEMA && t.wait_id == id
        }).count() as u32;
        let words = [s.count as u32, s.max as u32, s.init as u32, waiting, s.attr, s.option];
        // One contiguous RAM write with the usual dirty-page tracking.
        // Preserve word-by-word translation at the end of RAM and for MMIO.
        if let Some(pa) = phys(dest & !3) && pa <= MEM_SIZE - 24 {
            let bytes = words.map(u32::to_le_bytes);
            bus.ram_write(pa, bytes.as_flattened());
        } else {
            for (i, word) in words.into_iter().enumerate() {
                Self::wr32(bus, dest.wrapping_add(4 * i as u32), word);
            }
        }
        id as i32
    }

    fn sema(&mut self, id: u32) -> Option<&mut Sema> {
        self.semas.get_mut(id as usize).and_then(|s| s.as_mut())
    }

    fn create_thread(&mut self, bus: &mut Game, p: u32) -> i32 {
        let f: Vec<u32> = (0..9).map(|i| Self::rd32(bus, p + 4 * i)).collect();
        let Some(id) = self.threads.free_from(2) else {
            return -1;
        };
        let prio = f[5].min(127);
        self.threads.put(id, Thread {
            status: THS_DORMANT,
            func: f[1],
            stack: f[2],
            stack_size: f[3],
            gp: f[4],
            init_prio: prio,
            prio,
            attr: f[7],
            option: f[8],
            ..Default::default()
        });
        id as i32
    }

    /// SetupThread(gp, stack, stack_size, args, root): the calling
    /// thread's stack (`stack` = -1: at the top of memory), the argument
    /// block at `args` filled with the boot arguments; returns the stack
    /// pointer (the stack's top).
    fn setup_thread(&mut self, bus: &mut Bus, a: [u32; 5]) -> i32 {
        let size = a[2];
        let (base, top) = if a[1] as i32 == -1 {
            (MEM_SIZE - size, MEM_SIZE)
        } else {
            (a[1], a[1].wrapping_add(size))
        };
        if let Some(c) = self.current
            && let Some(t) = self.threads.get_mut(c)
        {
            t.stack = base;
            t.stack_size = size;
            t.gp = a[0];
        }
        if a[3] != 0
            && let Some(pa) = phys(a[3])
        {
            let (argc, _) = self.write_args(bus, pa);
            // argv pointers must be addresses in the game's own map.
            for i in 0..argc {
                let at = pa + 4 + 4 * i;
                let v = bus.read32(at);
                bus.write32(at, v.wrapping_sub(pa).wrapping_add(a[3]));
            }
        }
        (top & !0xF) as i32
    }

    fn sif_set_dma(&mut self, bus: &mut Game, list: u32, n: u32) -> i32 {
        if n == 0 || n > 32 {
            return 0;
        }
        let id = self.sif_next;
        let mut items = Vec::new();
        for i in 0..n {
            let p = list + 16 * i;
            let mut item = [
                Self::rd32(bus, p),
                Self::rd32(bus, p + 4),
                Self::rd32(bus, p + 8),
                Self::rd32(bus, p + 12),
            ];
            let src = item[0] & !15;
            let dma = dma_addr(src);
            if i < SIF1_COPY_ITEMS && item[2] <= SIF1_COPY_MAX
                && (dma & 0x8000_0000 != 0 || dma + SIF1_COPY_MAX <= crate::bus::RAM_MASK + 1) {
                let slot = id % SIF1_COPY_LISTS * SIF1_COPY_ITEMS + i;
                let copy = K_SIF1_COPY + slot * SIF1_COPY_MAX;
                for o in (0..item[2].div_ceil(16) * 16).step_by(4) {
                    // A source outside the memory map wraps as for the DMAC.
                    let v = if dma & 0x8000_0000 != 0 { bus.rd32(src + o) } else { bus.read32(dma + o) };
                    bus.write32(copy + o, v);
                }
                item[0] = copy;
            }
            items.push(item);
        }
        self.sif_next = self.sif_next.wrapping_add(1).max(1);
        self.sif_queue.push_back(SifList { id, items });
        self.sif_pump(bus);
        self.next_poll = self.next_poll.min(bus.now + 64);
        id as i32
    }

    fn sif_reg_offset(r: u32) -> Option<u32> {
        use crate::sif::*;
        Some(match r {
            SIF_REG_MAINADDR => SIF_MSCOM,
            SIF_REG_SUBADDR => SIF_SMCOM,
            SIF_REG_MSFLAG => SIF_MSFLG,
            SIF_REG_SMFLAG => SIF_SMFLG,
            _ => return None,
        })
    }

    fn sif_set_reg(&mut self, bus: &mut Bus, r: u32, v: u32) {
        match Self::sif_reg_offset(r) {
            Some(o) => bus.hw_write32(crate::sif::EE_SIF_BASE + o, v),
            None if r & SIF_REG_ID_SYSTEM != 0 => self.sif_sregs[(r & 31) as usize] = v,
            None => {}
        }
    }

    fn sif_get_reg(&mut self, bus: &mut Bus, r: u32) -> u32 {
        match Self::sif_reg_offset(r) {
            Some(o) => bus.hw_read32(crate::sif::EE_SIF_BASE + o),
            None if r & SIF_REG_ID_SYSTEM != 0 => self.sif_sregs[(r & 31) as usize],
            None => 0,
        }
    }

    /// LoadExecPS2: everything stops; the IOP side is asked (private
    /// command [`KCMD_EXEC`]) to load the file into memory, then the
    /// kernel starts it ([`Kernel::check_exec`]).
    fn load_exec(&mut self, cpu: &mut EeRegs, bus: &mut Bus, path: String, args: Vec<String>) {
        self.note(format!("LoadExecPS2({path})"));
        self.threads.clear();
        self.current = None;
        self.intc.clear();
        self.dmac.clear();
        self.alarms.clear();
        self.irq = None;
        bus.intc.mask = 0;
        bus.dmac.stat &= !dmac::STAT_CIM;
        self.boot_args = args;
        let b = path.as_bytes();
        let plen = b.len().min(95);
        let len = 16 + plen as u32 + 1;
        bus.write32(K_CMD, len);
        bus.write32(K_CMD + 4, 0);
        bus.write32(K_CMD + 8, KCMD_EXEC);
        bus.write32(K_CMD + 12, 0);
        for i in 0..96usize {
            let c = if i < plen { b[i] } else { 0 };
            bus.write8(K_CMD + 16 + i as u32, c);
        }
        bus.write32(K_MAIL, 0);
        let iop_buf = bus.sif.smcom;
        let id = self.sif_next;
        self.sif_next = self.sif_next.wrapping_add(1).max(1);
        self.sif_queue.push_back(SifList {
            id,
            items: vec![[
                0x8000_0000 | K_CMD,
                iop_buf,
                len.div_ceil(16) * 16,
                SIF_DMA_INT_O,
            ]],
        });
        self.exec_pending = true;
        cpu.cop0[reg::STATUS] = STATUS_GAME & !status::IE;
        cpu.jump(K_IDLE);
        self.sif_pump(bus);
        self.update_poll(cpu.cycles);
    }

    fn check_exec(&mut self, cpu: &mut EeRegs, bus: &mut Bus) -> bool {
        if bus.read32(K_MAIL) != MAIL_MAGIC {
            return false;
        }
        let st = bus.read32(K_MAIL + 4) as i32;
        let entry = bus.read32(K_MAIL + 8);
        let gp = bus.read32(K_MAIL + 12);
        bus.write32(K_MAIL, 0);
        bus.hw_write32(dmac::D_STAT, 1 << dmac::CH_SIF0);
        sif0_start(bus);
        self.exec_pending = false;
        if st < 0 {
            let p = self.boot_args.first().cloned().unwrap_or_default();
            self.halt(cpu, format!("LoadExecPS2: {p} could not be loaded ({st})"));
            return true;
        }
        let args = std::mem::take(&mut self.boot_args);
        self.note(format!(
            "exec {} at {entry:08X}",
            args.first().cloned().unwrap_or_default()
        ));
        self.start_main(cpu, entry, gp, args);
        true
    }

    /// Lines with the recent kernel events (for reports and tests).
    pub fn recent(&self) -> Vec<String> {
        self.log.iter().cloned().collect()
    }
}

/// Keeps SIF0 (DMAC channel 5) receiving: destination chain, tag
/// interrupts on.
pub fn sif0_start(bus: &mut Bus) {
    if bus.dmac.ch[dmac::CH_SIF0].running() {
        return;
    }
    let c = dmac::CH_BASE[dmac::CH_SIF0];
    bus.hw_write32(c + dmac::QWC, 0);
    bus.hw_write32(
        c + dmac::CHCR,
        dmac::MOD_CHAIN << 2 | dmac::CHCR_TIE | dmac::CHCR_STR,
    );
}

/// Applies the SIF0 fix-up mailbox ([`K_PATCH`]) and empties it.
pub fn apply_patches(bus: &mut Bus) {
    let n = (bus.read32(K_PATCH) as usize).min(K_PATCH_MAX);
    for i in 0..n {
        let e = K_PATCH + 16 + 32 * i as u32;
        let addr = bus.read32(e);
        let len = bus.read32(e + 4).min(16);
        for k in 0..len {
            let v = bus.read8(e + 16 + k);
            let o = addr.wrapping_add(k) & crate::bus::RAM_MASK;
            bus.dcache.sif0_edge(o, v, &bus.ram);
            bus.write8(o, v);
        }
    }
    bus.write32(K_PATCH, 0);
}

/// SetGsCrt(interlace, mode, ffmd): the video mode registers the
/// machine reads (SMODE1.CMOD: 2 = NTSC, 3 = PAL; SMODE2 INT / FFMD).
/// Assumption: other SMODE1 / SYNC bits stay as they are; modes other
/// than PAL (VESA / DTV) run on NTSC timing.
pub fn set_gs_crt(bus: &mut Bus, interlace: u32, mode: u32, ffmd: u32) {
    use crate::gs::regs::{P_SMODE1, P_SMODE2};
    let cmod: u64 = if mode == 3 { 3 } else { 2 };
    let s1 = (bus.gs.smode1 & !(3 << 13)) | cmod << 13;
    bus.gs.priv_write(P_SMODE1, s1);
    bus.gs
        .priv_write(P_SMODE2, (interlace & 1) as u64 | ((ffmd & 1) as u64) << 1);
}

impl Kernel {
    /// The kernel's own addresses (exception vectors, return trampolines,
    /// idle): everything [`EeHle::ee_step`] does not serve inline.
    #[inline(never)]
    fn kernel_entry(&mut self, pc: u32, cpu: &mut EeRegs, bus: &mut Game) -> bool {
        match pc {
            K_VEC_COMMON => self.exception(cpu, bus),
            K_VEC_INT => self.interrupt(cpu, bus),
            K_VEC_REFILL => {
                let code = (cpu.cop0[reg::CAUSE] & cause::EXCCODE) >> 2;
                let handler = self.vhandlers.get(&(0x0D00 | code)).copied().unwrap_or(0);
                if matches!(code, cause::TLBL | cause::TLBS) && handler != 0 {
                    // Refill handlers run from the refill vector with EXL
                    // still set. They own the EPC update and return with ERET.
                    cpu.jump(handler);
                } else {
                    let why = format!(
                        "exception vector {pc:08X} (EPC {:08X}, word {:08X}, BadVAddr {:08X})",
                        cpu.cop0[reg::EPC],
                        Self::rd32(bus, cpu.cop0[reg::EPC]),
                        cpu.cop0[reg::BADVADDR]
                    );
                    self.halt(cpu, why);
                }
            }
            K_VEC_COUNTER | K_VEC_DEBUG => {
                let why = format!(
                    "exception vector {pc:08X} (EPC {:08X}, word {:08X}, BadVAddr {:08X})",
                    cpu.cop0[reg::EPC],
                    Self::rd32(bus, cpu.cop0[reg::EPC]),
                    cpu.cop0[reg::BADVADDR]
                );
                self.halt(cpu, why);
            }
            K_RET_HANDLER => self.handler_returned(cpu, bus),
            K_RET_THREAD => self.syscall(0x23, cpu, bus),
            K_RET_USYS => match self.usys_stack.pop() {
                Some([rpc, ra, st]) => {
                    cpu.set_gpr32(31, ra);
                    cpu.cop0[reg::STATUS] = st;
                    cpu.jump(rpc);
                }
                None => self.halt(cpu, "syscall handler return without a call".into()),
            },
            K_IDLE | K_HALT => {
                // Nothing to run: let time pass until an interrupt.
                cpu.cycles += IDLE_CYCLES;
                if cpu.cycles >= self.next_poll {
                    self.poll(cpu, bus);
                }
            }
            _ => return false,
        }
        true
    }

    #[inline(never)]
    fn poll_now(&mut self, cpu: &mut EeRegs, bus: &mut Bus) -> bool {
        self.poll(cpu, bus)
    }
}

impl EeHle for Kernel {
    fn block_budget(&self, cpu: &EeRegs) -> u64 {
        if cpu.pc & 0xFFFF_E000 == 0x8000_0000 {
            0
        } else {
            self.next_poll.saturating_sub(cpu.cycles)
        }
    }

    fn idle_steps(&self, cpu: &EeRegs, end: u64) -> (u64, u32) {
        if !matches!(cpu.pc, K_IDLE | K_HALT) { return (0, 0); }
        // A step begins before `end` and polls once its cycles are over.
        let left = end.min(self.next_poll.saturating_sub(IDLE_CYCLES)).saturating_sub(cpu.cycles);
        (left.div_ceil(IDLE_CYCLES + 1), IDLE_CYCLES as u32)
    }

    fn plain_call(&self, num: i32, arg: u32, moved: i32) -> Option<PlainCall> {
        if self.trace || self.irq.is_some() || self.halted.is_some() || self.exec_pending { return None; }
        let count = || Some(self.semas.get(arg as usize)?.as_ref()?.count.saturating_add(moved));
        let waited = || self.threads.iter()
            .any(|(_, t)| t.status & THS_WAIT != 0 && t.wait == TSW_SEMA && t.wait_id == arg);
        let (result, count) = match num {
            0x2F => (self.current.unwrap_or(0) as i32, None),
            0x42 if count()? < i32::MAX && !waited() => (arg as i32, Some(1)),
            0x44 | 0x45 if count()? > 0 => (arg as i32, Some(-1)),
            0x45 => (-1, Some(0)),
            _ => return None,
        };
        Some(PlainCall { result, count, cycles: SERVICE_CYCLES, handler: K_SYSTAB + 4 * num as u32 })
    }

    fn made_plain_calls(&mut self, calls: u64, counts: &[(u32, i32)]) {
        self.syscalls += calls;
        for &(id, by) in counts {
            if let Some(s) = self.sema(id) { s.count += by; }
        }
    }

    // Called before every interpreted instruction: the common cases stay
    // small here, the kernel's own entry points live out of line.
    fn ee_step(&mut self, cpu: &mut EeRegs, bus: &mut Bus, scratchpad: &mut [u8]) -> bool {
        let pc = cpu.pc;
        if pc & 0xFFFF_E000 != 0x8000_0000 {
            if cpu.cycles >= self.next_poll {
                return self.poll_now(cpu, bus);
            }
            return false;
        }
        let bus = &mut Game { bus, spr: scratchpad };
        if pc == K_VEC_COMMON && self.quick_poll(cpu, bus) {
            return true;
        }
        self.kernel_entry(pc, cpu, bus)
    }

    fn vblank(&mut self, bus: &mut Bus, scratchpad: &mut [u8]) {
        let bus = &mut Game { bus, spr: scratchpad };
        if self.vsync_flag[0] != 0 {
            // One V-blank per SetVSyncFlag: the games point it at locals
            // of the function that waits (measured: Virtua Fighter 4 and
            // Contra lose their saved return addresses to later writes,
            // `jr ra` to 1, when the kernel keeps writing every V-blank).
            let f = std::mem::take(&mut self.vsync_flag);
            Self::wr32(bus, f[0], 1);
            let csr = bus.gs.csr;
            Self::wr32(bus, f[1] & !7, csr as u32);
            Self::wr32(bus, (f[1] & !7) + 4, (csr >> 32) as u32);
        }
        // A finished SIF0 block nobody will take (channel 5 interrupt
        // masked): keep the channel receiving.
        let s = bus.dmac.stat;
        let ch = dmac::CH_SIF0 as u32;
        if s & (1 << ch) != 0
            && s & (1 << (16 + ch)) == 0
            && self.irq.is_none()
            && !self.exec_pending
        {
            apply_patches(bus);
            bus.hw_write32(dmac::D_STAT, 1 << ch);
            sif0_start(bus);
        }
    }

    fn save(&self, w: &mut Writer) {
        w.u32(KERNEL_STATE_VERSION);
        let live: Vec<(usize, &Thread)> = self
            .threads
            .iter()
            .collect();
        w.u32(live.len() as u32);
        for (i, t) in live {
            w.u32(i as u32);
            w.u32s(&[
                t.status,
                t.wait,
                t.wait_id,
                t.func,
                t.stack,
                t.stack_size,
                t.gp,
                t.init_prio,
                t.prio,
                t.attr,
                t.option,
                t.wakeups,
            ]);
            w.u64(t.seq);
            t.ctx.save(w);
        }
        w.opt(self.current);
        w.u64(self.seq);
        let semas: Vec<(usize, &Sema)> = self
            .semas
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.as_ref().map(|s| (i, s)))
            .collect();
        w.u32(semas.len() as u32);
        for (i, s) in semas {
            w.u32(i as u32);
            w.i32s(&[s.count, s.max, s.init]);
            w.u32(s.attr);
            w.u32(s.option);
        }
        for list in [&self.intc, &self.dmac] {
            w.u32(list.len() as u32);
            for h in list {
                w.u32s(&[h.cause, h.id, h.func, h.arg, h.gp]);
                w.bool(h.enabled);
            }
        }
        w.u32(self.sbus.len() as u32);
        for (&k, &v) in &self.sbus {
            w.u32(k);
            w.u32(v);
        }
        w.u32(self.vhandlers.len() as u32);
        for (&k, &v) in &self.vhandlers {
            w.u32(k);
            w.u32(v);
        }
        w.u32(self.next_handler);
        w.u32(self.alarms.len() as u32);
        for a in &self.alarms {
            w.u32s(&[a.id, a.time, a.func, a.arg, a.gp]);
            w.u64(a.due);
        }
        w.u32(self.next_alarm);
        match &self.irq {
            Some(irq) => {
                w.bool(true);
                irq.saved.save(w);
                w.u32(irq.calls.len() as u32);
                for c in &irq.calls {
                    c.save(w);
                }
                match &irq.current {
                    Some(c) => {
                        w.bool(true);
                        c.save(w);
                    }
                    None => w.bool(false),
                }
                w.bool(irq.ch5_restart);
            }
            None => w.bool(false),
        }
        w.u32(self.usys_stack.len() as u32);
        for f in &self.usys_stack {
            w.u32s(f);
        }
        w.u32(self.sif_queue.len() as u32);
        for l in &self.sif_queue {
            w.u32(l.id);
            w.u32s(&l.items.iter().flatten().copied().collect::<Vec<_>>());
        }
        w.u32s(&[self.sif_active, self.sif_done, self.sif_next, self.sif_ring]);
        w.u32s(&self.sif_sregs);
        w.u64(self.gs_imr);
        w.u32s(&self.vsync_flag);
        w.u32(self.heap_end);
        w.u32(self.osd);
        w.u32(self.boot_args.len() as u32);
        for a in &self.boot_args {
            w.bytes(a.as_bytes());
        }
        w.bool(self.exec_pending);
        match &self.halted {
            Some(h) => {
                w.bool(true);
                w.bytes(h.as_bytes());
            }
            None => w.bool(false),
        }
        w.u64(self.next_poll);
        w.u64(self.syscalls);
        w.u32(self.log.len() as u32);
        for l in &self.log {
            w.bytes(l.as_bytes());
        }
        w.u32(self.unknown.len() as u32);
        for (&k, &v) in &self.unknown {
            w.i32(k);
            w.u32(v);
        }
    }

    fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        if r.u32()? != KERNEL_STATE_VERSION {
            return Err("kernel state version not supported".into());
        }
        let bad = || "kernel: bad state".to_string();
        let text = |r: &mut Reader| -> Result<String, String> {
            Ok(String::from_utf8_lossy(&r.bytes()?).into_owned())
        };
        let mut k = Kernel::new();
        for _ in 0..r.u32()? {
            let i = r.u32()? as usize;
            let f = r.u32s()?;
            if i >= MAX_THREADS || f.len() != 12 {
                return Err(bad());
            }
            let seq = r.u64()?;
            let ctx = Ctx::load(r)?;
            k.threads.put(i, Thread {
                status: f[0],
                wait: f[1],
                wait_id: f[2],
                func: f[3],
                stack: f[4],
                stack_size: f[5],
                gp: f[6],
                init_prio: f[7],
                prio: f[8],
                attr: f[9],
                option: f[10],
                wakeups: f[11],
                seq,
                ctx,
            });
        }
        k.current = r.opt()?;
        if k.current.is_some_and(|c| c >= MAX_THREADS) {
            return Err(bad());
        }
        k.seq = r.u64()?;
        for _ in 0..r.u32()? {
            let i = r.u32()? as usize;
            let v = r.i32s()?;
            if i >= MAX_SEMAS || v.len() != 3 {
                return Err(bad());
            }
            k.semas[i] = Some(Sema {
                count: v[0],
                max: v[1],
                init: v[2],
                attr: r.u32()?,
                option: r.u32()?,
            });
        }
        for which in 0..2 {
            let n = r.u32()?;
            if n > 4096 {
                return Err(bad());
            }
            let mut list = Vec::new();
            for _ in 0..n {
                let f = r.u32s()?;
                if f.len() != 5 {
                    return Err(bad());
                }
                list.push(Handler {
                    cause: f[0],
                    id: f[1],
                    func: f[2],
                    arg: f[3],
                    gp: f[4],
                    enabled: r.bool()?,
                });
            }
            if which == 0 {
                k.intc = list;
            } else {
                k.dmac = list;
            }
        }
        let n = r.u32()?;
        if n > 4096 {
            return Err(bad());
        }
        for _ in 0..n {
            let a = r.u32()?;
            k.sbus.insert(a, r.u32()?);
        }
        let n = r.u32()?;
        if n > 4096 {
            return Err(bad());
        }
        for _ in 0..n {
            let a = r.u32()?;
            k.vhandlers.insert(a, r.u32()?);
        }
        k.next_handler = r.u32()?;
        let n = r.u32()?;
        if n > 4096 {
            return Err(bad());
        }
        for _ in 0..n {
            let f = r.u32s()?;
            if f.len() != 5 {
                return Err(bad());
            }
            k.alarms.push(Alarm {
                id: f[0],
                time: f[1],
                func: f[2],
                arg: f[3],
                gp: f[4],
                due: r.u64()?,
            });
        }
        k.next_alarm = r.u32()?;
        if r.bool()? {
            let saved = Ctx::load(r)?;
            let n = r.u32()?;
            if n > 4096 {
                return Err(bad());
            }
            let mut calls = VecDeque::new();
            for _ in 0..n {
                calls.push_back(Call::load(r)?);
            }
            let current = if r.bool()? {
                Some(Call::load(r)?)
            } else {
                None
            };
            k.irq = Some(Irq {
                saved,
                calls,
                current,
                ch5_restart: r.bool()?,
            });
        }
        let n = r.u32()?;
        if n > 4096 {
            return Err(bad());
        }
        for _ in 0..n {
            let f = r.u32s()?;
            if f.len() != 3 {
                return Err(bad());
            }
            k.usys_stack.push([f[0], f[1], f[2]]);
        }
        let n = r.u32()?;
        if n > 1 << 16 {
            return Err(bad());
        }
        for _ in 0..n {
            let id = r.u32()?;
            let f = r.u32s()?;
            if f.len() % 4 != 0 {
                return Err(bad());
            }
            let items = f.chunks(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
            k.sif_queue.push_back(SifList { id, items });
        }
        let f = r.u32s()?;
        if f.len() != 4 {
            return Err(bad());
        }
        [k.sif_active, k.sif_done, k.sif_next, k.sif_ring] = [f[0], f[1], f[2], f[3]];
        let f = r.u32s()?;
        if f.len() != 32 {
            return Err(bad());
        }
        k.sif_sregs.copy_from_slice(&f);
        k.gs_imr = r.u64()?;
        let f = r.u32s()?;
        if f.len() != 2 {
            return Err(bad());
        }
        k.vsync_flag = [f[0], f[1]];
        k.heap_end = r.u32()?;
        k.osd = r.u32()?;
        let n = r.u32()?;
        if n > 64 {
            return Err(bad());
        }
        for _ in 0..n {
            k.boot_args.push(text(r)?);
        }
        k.exec_pending = r.bool()?;
        k.halted = if r.bool()? { Some(text(r)?) } else { None };
        k.next_poll = r.u64()?;
        k.syscalls = r.u64()?;
        let n = r.u32()?;
        if n as usize > LOG_LINES {
            return Err(bad());
        }
        for _ in 0..n {
            k.log.push_back(text(r)?);
        }
        let n = r.u32()?;
        if n > 1 << 16 {
            return Err(bad());
        }
        for _ in 0..n {
            let a = r.i32()?;
            k.unknown.insert(a, r.u32()?);
        }
        k.trace = self.trace;
        *self = k;
        Ok(())
    }

    fn after_load(&mut self, cpu: &mut EeRegs, bus: &mut Bus) {
        use crate::dmac::{CH_GIF, CH_VIF1, CHCR_TTE};
        // A timeout BREAK in an old state left the running thread's
        // registers in place. Never step over ordinary traps, a branch
        // delay slot or a live transfer that could still complete.
        let cause = cpu.cop0[reg::CAUSE];
        let gif = &bus.dmac.ch[CH_GIF];
        let vif = &bus.dmac.ch[CH_VIF1];
        if cpu.pc != K_HALT || self.halted.is_none() || self.current.is_some()
            || cause & (cause::BD | cause::EXCCODE) != cause::BP << 2
            || gif.running() || gif.madr & 0x8000_0000 == 0 || gif.qwc != 0
            || !vif.running() || vif.qwc == 0 || vif.chcr & CHCR_TTE == 0
            || bus.vif1.code >> 24 != 0x50
        {
            return;
        }
        let mut running = self.threads.iter().filter(|(_, t)| t.status == THS_RUN);
        let Some((id, _)) = running.next() else { return };
        if running.next().is_some() || !bus.gif.recover_scratch_tail((gif.madr & 0x3ff0) / 16) {
            return;
        }
        self.current = Some(id);
        self.halted = None;
        cpu.cop0[reg::STATUS] = STATUS_GAME;
        let resume = cpu.cop0[reg::EPC].wrapping_add(4);
        cpu.jump(resume);
    }

    fn clone_box(&self) -> Box<dyn EeHle> {
        Box::new(self.clone())
    }

    fn report(&self) -> String {
        let mut s = String::new();
        if let Some(h) = &self.halted {
            s += &format!("kernel: HALTED: {h}\n");
        }
        s += &format!(
            "kernel: {} syscalls, current thread {:?}, in interrupt {}, exec pending {}\n",
            self.syscalls,
            self.current,
            self.irq.is_some(),
            self.exec_pending
        );
        for (i, t) in self.threads.iter() {
            {
                s += &format!(
                    "  thread {i}: status {:#x} wait {} id {} prio {} pc {:08X} func {:08X}\n",
                    t.status, t.wait, t.wait_id, t.prio, t.ctx.pc, t.func
                );
            }
        }
        s += &format!(
            "  handlers: intc {:?} dmac {:?}, alarms {}\n",
            self.intc
                .iter()
                .map(|h| format!(
                    "{}@{:08X}{}",
                    h.cause,
                    h.func,
                    if h.enabled { "" } else { " off" }
                ))
                .collect::<Vec<_>>(),
            self.dmac
                .iter()
                .map(|h| format!(
                    "{}@{:08X}{}",
                    h.cause,
                    h.func,
                    if h.enabled { "" } else { " off" }
                ))
                .collect::<Vec<_>>(),
            self.alarms.len()
        );
        if !self.unknown.is_empty() {
            s += &format!("  unknown syscalls: {:?}\n", self.unknown);
        }
        for l in &self.log {
            s += &format!("  {l}\n");
        }
        s
    }
}
