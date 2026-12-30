//! Emotion Engine core (Toshiba TX79 / R5900) interpreter, written from the
//! EE Core User's Manual and the EE Core Instruction Set Manual.
//!
//! What is here: the 128-bit GPR file with HI / LO / HI1 / LO1 and SA, the
//! MIPS III / IV integer subset the EE implements (64-bit ops, LDL / LDR /
//! SDL / SDR, LQ / SQ), the EE additions (3-operand MULT, MADD, pipeline 1,
//! the whole MMI space), COP0 (TLB with the scratchpad S bit, level-1 and
//! level-2 exceptions, interrupts, Count / Compare, performance counters,
//! debug registers as storage), the COP1 FPU (PS2 float arithmetic done
//! in integers, ACC, FCR31 flags) and the COP2 transfers / macro hand-off
//! to the system through [`EeBus`].
//!
//! # Execution model
//!
//! [`Ee::step`] runs one instruction and returns its cycles;
//! [`Ee::run`] loops until a cycle budget is spent. Decoding
//! ([`decode()`]) is separate from execution ([`Ee::execute`]) so a block
//! cache / recompiler can be added in [`Ee::run`] later. `pc` is the
//! instruction about to run, `next_pc` the one after it (a taken branch
//! writes the target there, so the delay slot at `pc` runs first),
//! `in_delay` says the instruction at `pc` is a branch delay slot.
//!
//! # Memory
//!
//! Virtual addresses are translated inside the crate through a 4 KiB page
//! table (one `u32` per page, 4 MiB) rebuilt on TLB writes, ASID changes
//! and Status.ERL changes; kseg0 / kseg1 map straight to `va & 0x1FFF_FFFF`.
//! Scratchpad pages (TLB S bit) are served from [`Ee::scratchpad`] and
//! never reach the bus. Everything else goes to [`EeBus`] as a PHYSICAL
//! address. Caches are not modelled ([`CACHES_MODELLED`]).
//!
//! # HLE hook
//!
//! Before each instruction (after interrupts are checked) the CPU calls
//! [`EeBus::hle`] with its register file [`EeRegs`]. Returning `true`
//! means "handled": the instruction at `pc` is NOT executed, the hook is
//! expected to have changed `pc` / `next_pc` / registers (for a kernel
//! call: results in v0 / v1, `pc = ra` or `pc = EPC + 4`, EXL cleared;
//! [`EeRegs::jump`] sets `pc` without a pending delay slot). The CPU then
//! re-derives its translation state from Status / EntryHi (so the hook
//! may change modes) and charges [`HLE_CYCLES`] plus service time. SYSCALL raises the
//! normal exception (ExcCode 8) and jumps to the common vector
//! (0x8000_0180, or 0xBFC0_0380 with BEV): a system that implements the
//! kernel in Rust hooks that vector address (or places any magic word
//! there and hooks it) and reads Cause.ExcCode / EPC from the registers.
//! The same works for the interrupt vector (0x8000_0200) and the others.
//! The hook does not see TLB entries or the scratchpad; those stay
//! reachable through [`Ee`] between steps.
//!
//! # COP2 interlock
//!
//! QMFC2.I / CFC2.I / QMTC2.I / CTC2.I and every COP2 macro operation
//! (CO bit, including VCALLMS / VCALLMSR) wait while VU0 runs a micro
//! program ([`EeBus::cop2_busy`]). Then the instruction does NOT complete:
//! `step` returns [`STALL_CYCLES`] without advancing `pc`, so the caller
//! runs VU0 and calls `step` again, which retries the same instruction.

mod cop0;
mod decode;
mod disasm;
mod exec;
mod fpu;
mod mmi;
#[cfg(test)]
mod tests;
mod tlb;

pub use cop0::{
    CONFIG_RESET, CONFIG_WRITABLE, PRID_VALUE, VEC_BASE, VEC_BASE_BEV, VEC_COMMON, VEC_COUNTER,
    VEC_DEBUG, VEC_INTERRUPT, VEC_REFILL, cause, pccr, reg, status,
};
pub use decode::{Form, Inst, Op, decode};
pub use disasm::disasm;
pub use exec::{DIV_LATENCY, HAS_LL_SC, LWR_PARTIAL_SIGN_EXTENDS, MULT_LATENCY};
pub use fpu::fcr;
pub use fpu::{FCR0_VALUE, FCR31_RESET, FDIV_CYCLES, FRSQRT_CYCLES, FSQRT_CYCLES};
pub use tlb::{ENTRYHI_BITS, ENTRYLO0_BITS, ENTRYLO1_BITS, PAGEMASK_BITS};
pub use tlb::{P_U, TLB_ENTRIES, TlbEntry};

use aruan_snap::{Reader, Writer};

/// Size of the scratchpad RAM.
pub const SCRATCHPAD_SIZE: usize = 16 * 1024;

/// Assumption: the data and instruction caches are not modelled. Every
/// access goes straight to memory, so cached / uncached / uncached
/// accelerated mappings behave the same and the CACHE instruction only
/// has the register side effects described at [`Op::Cache`]'s handling
/// (index loads return an invalid line: TagLo = TagHi = 0).
pub const CACHES_MODELLED: bool = false;

/// Cycles charged for an instruction slot handled by [`EeBus::hle`].
pub const HLE_CYCLES: u32 = 1;
/// Cycles charged for a step that stalls on a busy VU0 (COP2 interlock).
pub const STALL_CYCLES: u32 = 1;
/// Assumption: taking an exception costs one cycle (the manual gives no
/// figure for the exception entry itself).
pub const EXCEPTION_CYCLES: u32 = 1;

/// Reset vector.
pub const RESET_VECTOR: u32 = 0xBFC0_0000;

/// The system side of the EE: physical memory, interrupt lines, the
/// DMAC's CPCOND0 line, COP2 (VU0) and the HLE hook.
///
/// Every address is PHYSICAL (translation happens in the CPU). Accesses
/// are naturally aligned (the CPU raises address errors for unaligned
/// ones; LQ / SQ / LQC2 / SQC2 clear the low four bits).
pub trait EeBus {
    fn read8(&mut self, addr: u32) -> u8;
    fn read16(&mut self, addr: u32) -> u16;
    fn read32(&mut self, addr: u32) -> u32;
    /// Separate instruction fetches from data watchpoints.
    fn fetch32(&mut self, addr: u32) -> u32 { self.read32(addr) }
    fn read64(&mut self, addr: u32) -> u64;
    fn read128(&mut self, addr: u32) -> u128;
    fn write8(&mut self, addr: u32, v: u8);
    fn write16(&mut self, addr: u32, v: u16);
    fn write32(&mut self, addr: u32, v: u32);
    fn write64(&mut self, addr: u32, v: u64);
    fn write128(&mut self, addr: u32, v: u128);
    /// A data-cache write-back / invalidate CACHE op (DXWBIN 0x14, DXIN
    /// 0x16, DHWBIN 0x18, DHIN 0x1A, DHWOIN 0x1C): `addr` is the PHYSICAL
    /// address for the hit ops, the virtual address (set / way bits) for
    /// the index ops. The cache itself is not modelled; a system can use
    /// this to keep DMA coherent with the EE's stores. Default: nothing.
    fn cache_op(&mut self, _op: u32, _addr: u32) {}
    /// RAM pages where the data cache and the memory under it differ. Only
    /// there does an access past the cache ([`P_U`]) ask the next two.
    fn apart(&self) -> &[u32] { &[] }
    /// Memory under a cached line, for a load past the cache of at most a
    /// quadword; `false`: there is nothing but what the EE sees.
    fn load_under(&mut self, _addr: u32, _out: &mut [u8]) -> bool { false }
    /// The same for a store.
    fn store_under(&mut self, _addr: u32, _v: &[u8]) -> bool { false }
    /// (INT0, INT1) levels: INT0 from the INTC -> Cause.IP2, INT1 from
    /// the DMAC -> Cause.IP3. Polled before every instruction.
    fn interrupts(&mut self) -> (bool, bool) {
        (false, false)
    }
    /// CPCOND0 (DMAC), tested by BC0F / BC0T.
    fn cpcond0(&mut self) -> bool {
        false
    }
    /// A COP2 macro operation (the whole word); returns its cycles.
    fn cop2_op(&mut self, _op: u32) -> u32 {
        1
    }
    /// VU0 is running a micro program (interlock for the .I forms and
    /// every macro operation).
    fn cop2_busy(&mut self) -> bool {
        false
    }
    fn qmfc2(&mut self, _reg: u32) -> u128 {
        0
    }
    fn qmtc2(&mut self, _reg: u32, _v: u128) {}
    fn cfc2(&mut self, _reg: u32) -> u32 {
        0
    }
    fn ctc2(&mut self, _reg: u32, _v: u32) {}
    /// COP2 condition for BC2F / BC2T.
    fn bc2(&mut self) -> bool {
        false
    }
    /// HLE hook, called before the instruction at `cpu.pc` runs. Return
    /// `true` when the hook has handled it (the instruction is skipped;
    /// `pc` / registers must have been updated by the hook).
    fn hle(&mut self, _cpu: &mut EeRegs, _scratchpad: &mut [u8]) -> bool {
        false
    }
    /// Extra service time, consumed once after a successful HLE hook.
    fn take_hle_cycles(&mut self) -> u32 {
        0
    }
}

/// The architectural register file, split out of [`Ee`] so the HLE hook
/// can read and change it. [`Ee`] derefs to it (`ee.gpr`, `ee.pc`, ...).
#[derive(Clone)]
pub struct EeRegs {
    /// 128-bit GPRs; r0 reads zero (never written).
    pub gpr: [u128; 32],
    /// HI (bits 63:0) and HI1 (bits 127:64).
    pub hi: u128,
    /// LO (bits 63:0) and LO1 (bits 127:64).
    pub lo: u128,
    /// Shift amount register (QFSRV), in bits.
    pub sa: u32,
    pub pc: u32,
    pub next_pc: u32,
    /// The instruction at `pc` is in a branch delay slot.
    pub in_delay: bool,
    /// COP0 registers by number ([`reg`]). Registers 24 (debug) and 25
    /// (performance) live in `dbg` / `perf`.
    pub cop0: [u32; 32],
    /// BPC, (unused), IAB, IABM, DAB, DABM, DVB, DVBM: the MFBPC.. MTDVBM
    /// selector (instruction bits 2:0) indexes this array.
    pub dbg: [u32; 8],
    /// PCCR, PCR0, PCR1.
    pub perf: [u32; 3],
    pub fpr: [u32; 32],
    /// FPU accumulator.
    pub acc: u32,
    pub fcr0: u32,
    pub fcr31: u32,
    /// Elapsed CPU cycles.
    pub cycles: u64,
}

impl EeRegs {
    /// Lower 64 bits of a GPR.
    #[inline]
    pub fn gpr64(&self, r: usize) -> u64 {
        self.gpr[r] as u64
    }
    /// Lower 32 bits of a GPR.
    #[inline]
    pub fn gpr32(&self, r: usize) -> u32 {
        self.gpr[r] as u32
    }
    /// Writes the lower 64 bits of a GPR. Assumption: non-128-bit
    /// instructions leave bits 127:64 unchanged (the manual describes the
    /// 64-bit instructions as operating on bits 63:0 of the GPR only).
    #[inline]
    pub fn set_gpr64(&mut self, r: usize, v: u64) {
        if r != 0 {
            let x = &mut self.gpr[r];
            *x = (*x & !(u64::MAX as u128)) | v as u128;
        }
    }
    /// Writes a 32-bit result, sign-extended to 64 bits.
    #[inline]
    pub fn set_gpr32(&mut self, r: usize, v: u32) {
        self.set_gpr64(r, v as i32 as i64 as u64);
    }
    /// Writes all 128 bits of a GPR.
    #[inline]
    pub fn set_gpr128(&mut self, r: usize, v: u128) {
        if r != 0 {
            self.gpr[r] = v;
        }
    }
    /// `pc = target` with no delay slot pending.
    pub fn jump(&mut self, target: u32) {
        self.pc = target;
        self.next_pc = target.wrapping_add(4);
        self.in_delay = false;
    }
}

/// The CPU.
pub struct Ee {
    pub r: EeRegs,
    pub tlb: [TlbEntry; TLB_ENTRIES],
    pub scratchpad: Box<[u8; SCRATCHPAD_SIZE]>,
    /// 4 KiB page table, see `tlb.rs`.
    pages: Box<[u32]>,
    // Interpreter escapes from a native block tend to revisit the same
    // few operations. Key by the freshly fetched word so remaps and code
    // writes never require a separate decode invalidation pass.
    decoded: Box<[Inst]>,
    /// Pages of kuseg / kseg2 / kseg3 currently filled in `pages`.
    mapped: Vec<u32>,
    map_asid: u32,
    map_erl: bool,
    map_id: u64,
    tlb_dirty: bool,
    /// The page table for the other value of Status.ERL, once needed.
    other_erl: Option<Box<tlb::PageTable>>,
    /// Segments (va >> 29) the current mode may access.
    seg_ok: u8,
    /// Cycle at which pipeline 0 / 1 (HI/LO, HI1/LO1) results are ready.
    pipe_ready: [u64; 2],
    /// Cycle at which the FPU divider (DIV / SQRT / RSQRT) is done and
    /// the register it writes (32 = none).
    fdiv_ready: u64,
    fdiv_reg: u8,
    /// A performance counter overflowed (level-2 counter exception due).
    perf_irq: bool,
}

impl std::ops::Deref for Ee {
    type Target = EeRegs;
    fn deref(&self) -> &EeRegs {
        &self.r
    }
}
impl std::ops::DerefMut for Ee {
    fn deref_mut(&mut self) -> &mut EeRegs {
        &mut self.r
    }
}

impl Default for Ee {
    fn default() -> Self {
        Self::new()
    }
}

/// Where a translated access goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Loc {
    Bus(u32),
    Spr(usize),
}

/// Why an instruction did not complete normally.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Exc {
    Int,
    Mod(u32),
    TlbL {
        va: u32,
        refill: bool,
    },
    TlbS {
        va: u32,
        refill: bool,
    },
    AdEL(u32),
    AdES(u32),
    Sys,
    Bp,
    Ri,
    CpU(u32),
    Ov,
    Tr,
    /// Level-2 performance counter exception.
    Counter,
    /// Not an exception: the instruction waits (COP2 interlock).
    Stall,
}

pub(crate) type R<T> = Result<T, Exc>;

impl Ee {
    pub fn new() -> Self {
        let scratchpad: Box<[u8; SCRATCHPAD_SIZE]> = vec![0u8; SCRATCHPAD_SIZE]
            .into_boxed_slice()
            .try_into()
            .unwrap();
        let mut ee = Ee {
            r: EeRegs {
                gpr: [0; 32],
                hi: 0,
                lo: 0,
                sa: 0,
                pc: 0,
                next_pc: 0,
                in_delay: false,
                cop0: [0; 32],
                dbg: [0; 8],
                perf: [0; 3],
                fpr: [0; 32],
                acc: 0,
                fcr0: 0,
                fcr31: 0,
                cycles: 0,
            },
            tlb: [TlbEntry::default(); TLB_ENTRIES],
            scratchpad,
            pages: vec![0u32; 1 << 20].into_boxed_slice(),
            decoded: vec![decode(0);1024].into_boxed_slice(),
            mapped: Vec::new(),
            map_asid: 0,
            map_erl: false,
            map_id: 0,
            tlb_dirty: true,
            other_erl: None,
            seg_ok: 0,
            pipe_ready: [0; 2],
            fdiv_ready: 0,
            fdiv_reg: 32,
            perf_irq: false,
        };
        ee.init_fixed_pages();
        ee.reset();
        ee
    }

    /// Cold reset: every register to its documented reset value (zero
    /// where the manual says "undefined"), `pc` = 0xBFC0_0000, Status =
    /// BEV | ERL (kernel mode, interrupts off), Random = 47, the TLB
    /// cleared, cycles = 0. The scratchpad is cleared too (its contents
    /// are undefined after reset; zero keeps machines identical).
    pub fn reset(&mut self) {
        let r = &mut self.r;
        r.gpr = [0; 32];
        r.hi = 0;
        r.lo = 0;
        r.sa = 0;
        r.cop0 = [0; 32];
        r.dbg = [0; 8];
        r.perf = [0; 3];
        r.fpr = [0; 32];
        r.acc = 0;
        r.fcr0 = fpu::FCR0_VALUE;
        r.fcr31 = fpu::FCR31_RESET;
        r.cycles = 0;
        r.cop0[reg::STATUS] = status::BEV | status::ERL;
        r.cop0[reg::RANDOM] = (TLB_ENTRIES - 1) as u32;
        r.cop0[reg::PRID] = cop0::PRID_VALUE;
        r.cop0[reg::CONFIG] = cop0::CONFIG_RESET;
        r.jump(RESET_VECTOR);
        self.tlb = [TlbEntry::default(); TLB_ENTRIES];
        self.scratchpad.fill(0);
        self.pipe_ready = [0; 2];
        self.fdiv_ready = 0;
        self.fdiv_reg = 32;
        self.perf_irq = false;
        self.tlb_dirty = true;
        self.sync_map();
    }

    /// Re-derives the translation state (access mode, page table) after
    /// `cop0` / `tlb` were changed directly instead of through
    /// instructions (tests, HLE set-up, debuggers).
    pub fn refresh(&mut self) {
        self.tlb_dirty = true;
        self.sync_map();
    }

    /// Runs one instruction (or takes one exception / interrupt, or one
    /// HLE slot, or one COP2 interlock stall) and returns its cycles.
    pub fn step<B: EeBus>(&mut self, bus: &mut B) -> u32 {
        self.step_until(bus, 0)
    }

    /// When the caller already knows how long VU0 stays busy, wait up
    /// to that deadline or the next counter IRQ on a COP2 interlock.
    pub fn step_until<B: EeBus>(&mut self, bus: &mut B, deadline: u64) -> u32 {
        let cost = self.try_step(bus);
        if cost != 0 { return cost; }
        let wait = self.interlock_budget(deadline);
        self.wait_cop2(wait)
    }

    /// Like step, except a busy COP2 returns zero with the instruction
    /// still pending. The scheduler can now run VU0 to its actual stop.
    pub fn try_step<B: EeBus>(&mut self, bus: &mut B) -> u32 {
        let (i0, i1) = bus.interrupts();
        let mut c = self.r.cop0[reg::CAUSE] & !(cause::IP2 | cause::IP3);
        if i0 {
            c |= cause::IP2;
        }
        if i1 {
            c |= cause::IP3;
        }
        self.r.cop0[reg::CAUSE] = c;
        let cur = self.r.pc;
        let delay = self.r.in_delay;
        if self.perf_irq && self.r.cop0[reg::STATUS] & status::ERL == 0 {
            self.perf_irq = false;
            self.raise(Exc::Counter, cur, delay);
            return self.tick(EXCEPTION_CYCLES, None);
        }
        if self.irq_pending() {
            self.raise(Exc::Int, cur, delay);
            return self.tick(EXCEPTION_CYCLES, None);
        }
        if bus.hle(&mut self.r, &mut self.scratchpad[..]) {
            self.r.gpr[0] = 0;
            self.sync_map();
            return self.tick(HLE_CYCLES + bus.take_hle_cycles(), None);
        }
        let raw = match self.fetch(bus, cur) {
            Ok(w) => w,
            Err(e) => {
                self.raise(e, cur, delay);
                return self.tick(EXCEPTION_CYCLES, None);
            }
        };
        let slot = &mut self.decoded[((cur >> 2) & 1023) as usize];
        if slot.raw != raw { *slot = decode(raw); }
        let inst = *slot;
        self.try_execute(bus, &inst)
    }

    /// An independent operation can issue while the divider is busy.
    /// The caller passes the registers checked by the interpreter and
    /// the cycles already issued in this unretired chain.
    #[inline]
    pub fn block_fpu_available(&self, dependencies: u32, issued: u32) -> bool {
        self.cop0[reg::STATUS] & status::CU1 != 0
            && (self.cycles + issued as u64 >= self.fdiv_ready
                || self.fdiv_reg >= 32 || dependencies & (1 << self.fdiv_reg) == 0)
    }

    /// Index of the first consumer and its interlock cost in a native
    /// block. A missing use (u8::MAX) does not consume a pending result.
    /// The caller checks CU1 before entering and commits only on issue.
    #[inline]
    pub fn block_fpu_wait(&self, first: &[u8; 32], issued: u32) -> (u32, u32) {
        let start = self.cycles + issued as u64;
        if self.fdiv_ready <= start || self.fdiv_reg >= 32 {
            return (0, 0);
        }
        let index = first[self.fdiv_reg as usize];
        if index == u8::MAX { return (0, 0); }
        (index as u32, self.fdiv_ready.saturating_sub(start + index as u64) as u32)
    }

    /// Retire a nonzero interlock just as a single FPU instruction would.
    #[inline]
    pub fn retire_fpu_wait(&mut self) {
        self.fdiv_ready = 0;
        self.fdiv_reg = 32;
    }

    /// COP0 instructions are allowed (kernel mode or Status.CU0): native
    /// blocks holding CACHE run only then.
    #[inline]
    pub fn native_cop0_usable(&self) -> bool {
        self.cop0_usable()
    }

    /// Only issue unit-cost native FPU transfers when no divider result is pending.
    #[inline]
    pub fn block_fpu_ready(&self) -> bool {
        self.cop0[reg::STATUS] & status::CU1 != 0 && self.cycles >= self.fdiv_ready
    }

    /// Absolute issue clocks for the two integer pipelines. Native chains
    /// reserve them on a local copy and publish them on return.
    #[inline]
    pub fn native_hilo_clocks(&mut self) -> &mut [u64; 2] {
        &mut self.pipe_ready
    }

    /// Read-only translation table and segment mask for native RAM guards.
    #[inline(always)]
    pub fn native_mapping(&self) -> (&[u32],u8) {
        const _: () = assert!(tlb::P_R == 1 && tlb::P_W == 2 && tlb::P_S == 4);
        (&self.pages,self.seg_ok)
    }

    /// Single page-table lookup for native accesses. Return bus addresses
    /// unchanged for the MMIO slow path. No architectural fault state is
    /// updated here: failed guards retry through the ordinary instruction.
    #[inline(always)]
    pub fn native_address(&self, va: u32, write: bool) -> Option<(u32,bool)> {
        // Direct cached and uncached kernel aliases never consult a TLB.
        if (va >> 30) == 2 && self.seg_ok == 0xff {
            return Some((va & 0x1fff_ffff,false));
        }
        let pte = self.pages[(va >> 12) as usize];
        let need = tlb::P_R | (write as u32 * tlb::P_W);
        if pte & need != need || self.seg_ok & (1 << (va >> 29)) == 0 { return None; }
        let pa = (pte & !4095) | (va & 4095);
        let spr = pte & tlb::P_S != 0;
        Some((if spr { pa & (SCRATCHPAD_SIZE as u32 - 1) } else { pa },spr))
    }

    /// Forward a CP0 read into a validated straight-line block. COUNT
    /// advances within the chain. RANDOM requires individual retirement.
    pub fn native_cp0(&self, rd:usize, word:u32, elapsed:u32)->Option<u32> {
        if !self.cop0_usable() || rd==reg::RANDOM { return None; }
        let value=self.mfc0(rd,word);
        let ticking = rd == reg::COUNT || (rd == reg::PERF && word & 1 != 0
            && self.perf[0] & pccr::CTE != 0 && self.perf_event(((word >> 1) & 1) as usize) == 1);
        Some(if ticking {value.wrapping_add(elapsed)} else {value})
    }

    /// The caller has checked every guard including the code allocation.
    /// Charge an in-block HI/LO dependency only when the whole block
    /// still fits. Failed reservations must leave the pipeline unchanged.
    #[inline]
    pub fn reserve_native_hilo(&mut self, pipe: usize, elapsed: u32, latency: u64,
                               slack: u32) -> Option<u32> {
        let issue = self.r.cycles + elapsed as u64;
        let wait = self.pipe_ready[pipe].saturating_sub(issue);
        if wait > slack as u64 { return None; }
        if latency != 0 { self.pipe_ready[pipe] = issue + wait + latency; }
        Some(wait as u32)
    }

    pub fn reserve_hilo(&mut self, pipe: usize, elapsed: u32, multiply: bool) -> bool {
        self.reserve_native_hilo(pipe, elapsed, if multiply { MULT_LATENCY } else { 0 }, 0).is_some()
    }

    /// Translate without side effects before entering a native block.
    #[inline]
    pub fn block_data_address(&self, va: u32, write: bool) -> Option<(u32, bool)> {
        match self.xlate(va, write).ok()? {
            Loc::Bus(a) => Some((a, false)),
            Loc::Spr(o) => Some((o as u32, true)),
        }
    }

    pub fn block_ram_address(&self, va: u32, write: bool) -> Option<u32> {
        match self.xlate(va, write).ok()? {
            Loc::Bus(a) => Some(a),
            Loc::Spr(_) => None,
        }
    }

    /// No performance counter runs or has an exception due.
    pub fn quiet(&self) -> bool {
        !self.perf_irq && self.r.perf[0] & pccr::CTE == 0
    }

    /// Shows the interrupt lines in Cause, as every instruction does before
    /// it issues; true when an enabled interrupt is pending.
    #[inline]
    pub fn sample_lines(&mut self, int0: bool, int1: bool) -> bool {
        let c = &mut self.r.cop0[reg::CAUSE];
        *c = (*c & !(cause::IP2 | cause::IP3))
            | if int0 { cause::IP2 } else { 0 }
            | if int1 { cause::IP3 } else { 0 };
        self.irq_pending()
    }

    /// Bound a straight-line block by the next timer event. Its instructions
    /// must each take one cycle and leave the interrupt inputs unchanged.
    #[inline]
    pub fn block_budget(&mut self, int0: bool, int1: bool, limit: u64) -> u32 {
        if self.perf_irq || self.in_delay
            || self.next_pc != self.pc.wrapping_add(4) || self.pc & 3 != 0 {
            return 0;
        }
        let c = &mut self.r.cop0;
        c[reg::CAUSE] = (c[reg::CAUSE] & !(cause::IP2 | cause::IP3))
            | if int0 { cause::IP2 } else { 0 }
            | if int1 { cause::IP3 } else { 0 };
        if self.irq_pending() { return 0; }
        let limit = if self.perf[0] & pccr::CTE != 0 { self.perf_budget(limit) } else { limit };
        let until = self.cop0[reg::COMPARE].wrapping_sub(self.cop0[reg::COUNT]);
        limit.min(if until == 0 { u64::MAX } else { until as u64 }).min(65535) as u32
    }

    /// Resume a branch whose delay slot landed at a service boundary.
    /// The caller validates the fetch and HLE deadline. Only non-faulting
    /// integer ops can run here, with normal interrupt and counter timing.
    #[inline]
    pub fn native_delay(&mut self, word: u32, int0: bool, int1: bool) -> bool {
        if !self.in_delay || self.perf_irq { return false; }
        let c = &mut self.r.cop0;
        c[reg::CAUSE] = (c[reg::CAUSE] & !(cause::IP2 | cause::IP3))
            | if int0 { cause::IP2 } else { 0 }
            | if int1 { cause::IP3 } else { 0 };
        if self.irq_pending() { return false; }
        let rs = (word >> 21 & 31) as usize;
        let rt = (word >> 16 & 31) as usize;
        let op = match word >> 26 {
            0 if word == 0 => Op::Sll,
            9 => {
                let value = self.gpr32(rs).wrapping_add(word as i16 as u32);
                self.r.set_gpr32(rt, value);
                Op::Addiu
            }
            13 => {
                let value = self.gpr64(rs) | (word & 65535) as u64;
                self.r.set_gpr64(rt, value);
                Op::Ori
            }
            15 if rs == 0 => {
                self.r.set_gpr32(rt, word << 16);
                Op::Lui
            }
            _ => return false,
        };
        let target = self.next_pc;
        self.r.jump(target);
        self.tick(1, Some((op, true)));
        true
    }

    /// Handle a control edge between translated blocks. The caller has
    /// validated fetch, IRQ and kernel deadlines and excluded delay slots.
    /// CP0 writes can change address translation and interrupt delivery,
    /// so the next block must establish a new budget and mapping.
    #[inline]
    pub fn native_control(&mut self, word: u32, nop_delay: bool, condition: bool, budget: u32) -> bool {
        if budget == 0 { return false; }
        let pc = self.pc;
        let next = pc.wrapping_add(4);
        match word >> 26 {
            0 if word & 63 == 0x0c => {
                self.raise(Exc::Sys, pc, false);
                self.tick(EXCEPTION_CYCLES, None);
                return true;
            }
            0 if word & 63 == 0x0f || word == 0 => (),
            9 => {
                let v = self.gpr32((word >> 21 & 31) as usize).wrapping_add(word as i16 as u32);
                self.r.set_gpr32((word >> 16 & 31) as usize, v);
            }
            16 if self.cop0_usable() => match word >> 21 & 31 {
                4 => {
                    let v = self.gpr32((word >> 16 & 31) as usize);
                    self.mtc0((word >> 11 & 31) as usize, word, v);
                    self.r.jump(next);
                    self.tick(1, Some((Op::Mtc0, false)));
                    return true;
                }
                16 if word == 0x42000018 => {
                    self.eret();
                    self.tick(1, Some((Op::Eret, false)));
                    return true;
                }
                // EI / DI: an enabled interrupt is taken before the next
                // block, whose budget checks the pending lines again.
                16 if word == 0x42000038 || word == 0x42000039 => {
                    let (on, op) = if word & 1 == 0 { (true, Op::Ei) } else { (false, Op::Di) };
                    self.set_eie(on);
                    self.r.jump(next);
                    self.tick(1, Some((op, false)));
                    return true;
                }
                // A BC0 polling loop sees the same DMA condition until the
                // next service point. Only retire whole branch/NOP pairs.
                8 if nop_delay && budget >= 2 && word >> 18 & 7 == 0 => {
                    let taken = condition == (word & 0x10000 != 0);
                    let dest = next.wrapping_add((word as i16 as u32) << 2);
                    let issued = if taken && dest == pc { budget & !1 }
                        else if !taken && word & 0x20000 != 0 { 1 } else { 2 };
                    self.retire_block(issued, if taken {dest} else {next.wrapping_add(4)});
                    return true;
                }
                _ => return false,
            },
            _ => return false,
        }
        self.r.jump(next);
        self.tick(1, Some((Op::Addiu, false)));
        true
    }

    /// Retire the unit-cost instructions of a block, including Random wrap.
    #[inline]
    pub fn retire_block(&mut self, count: u32, target: u32) {
        self.retire_timed_block(count, count, target);
    }

    /// Pipeline waits advance Count but do not retire extra instructions.
    #[inline]
    pub fn retire_timed_block(&mut self, count: u32, cycles: u32, target: u32) {
        let c = &mut self.r.cop0;
        let wired = c[reg::WIRED] & 63;
        let top = TLB_ENTRIES as u32 - 1;
        let rnd = c[reg::RANDOM];
        let first = if rnd > top || rnd <= wired { 1 } else { rnd - wired + 1 };
        c[reg::RANDOM] = if count < first { rnd - count }
            else { top - (count - first) % (top.saturating_sub(wired) + 1) };
        self.tick(cycles, None);
        self.r.jump(target);
    }

    /// The registers right after the SYSCALL at `pc`, outside of a delay
    /// slot: at the handler. Its cycle is not counted here.
    pub fn enter_syscall(&mut self, pc: u32) {
        self.raise(Exc::Sys, pc, false);
    }

    /// COP0 after such a call and the return from it.
    pub fn note_syscall(&mut self, pc: u32) {
        let c = &mut self.r.cop0;
        c[reg::EPC] = pc;
        c[reg::CAUSE] = c[reg::CAUSE] & !(cause::EXCCODE | cause::CE | cause::BD) | cause::SYS << 2;
    }

    /// Executes an already fetched and decoded instruction located at
    /// `pc` (the entry point a block cache uses; interrupts and the HLE
    /// hook are [`Ee::step`]'s job). Returns its cycles.
    pub fn execute<B: EeBus>(&mut self, bus: &mut B, inst: &Inst) -> u32 {
        self.execute_until(bus, inst, 0)
    }

    fn execute_until<B: EeBus>(&mut self, bus: &mut B, inst: &Inst, deadline: u64) -> u32 {
        let cost = self.try_execute(bus, inst);
        if cost != 0 { return cost; }
        let wait = self.interlock_budget(deadline);
        self.wait_cop2(wait)
    }

    /// Bound a COP2 stall by the next timer or performance interrupt.
    pub fn interlock_budget(&self, deadline: u64) -> u32 {
        let mut wait = deadline.saturating_sub(self.cycles).min(65535) as u32;
        let compare = self.cop0[reg::COMPARE].wrapping_sub(self.cop0[reg::COUNT]);
        if compare != 0 { wait = wait.min(compare); }
        if self.perf[0] & pccr::CTE != 0 {
            wait = self.perf_budget(wait as u64) as u32;
        }
        wait.max(STALL_CYCLES)
    }

    /// Retire elapsed stall cycles without advancing PC or retiring an
    /// instruction. The caller bounds this by interlock_budget.
    /// `steps` hooked steps in one go, each of `extra` cycles and its own
    /// one, that change nothing else. `false`: something could happen in
    /// between, nothing was done. The interrupt lines are sampled first.
    pub fn idle(&mut self, steps: u64, extra: u32, int0: bool, int1: bool) -> bool {
        let to_compare = self.cop0[reg::COMPARE].wrapping_sub(self.cop0[reg::COUNT].wrapping_add(1));
        if self.sample_lines(int0, int1) || self.perf_irq || self.perf[0] & pccr::CTE != 0
            || steps > to_compare as u64 { return false; }
        self.r.cycles += steps * extra as u64;
        self.tick(steps as u32, None);
        true
    }

    pub fn wait_cop2(&mut self, cycles: u32) -> u32 {
        self.tick(cycles, None)
    }

    fn try_execute<B: EeBus>(&mut self, bus: &mut B, inst: &Inst) -> u32 {
        let cur = self.r.pc;
        let delay = self.r.in_delay;
        let saved_next = self.r.next_pc;
        self.r.pc = saved_next;
        self.r.next_pc = saved_next.wrapping_add(4);
        self.r.in_delay = false;
        match self.exec(bus, inst, cur, delay) {
            Ok(c) => self.tick(c, Some((inst.op, delay))),
            Err(Exc::Stall) => {
                self.r.pc = cur;
                self.r.next_pc = saved_next;
                self.r.in_delay = delay;
                0
            }
            Err(e) => {
                self.raise(e, cur, delay);
                self.tick(EXCEPTION_CYCLES, None)
            }
        }
    }

    /// Runs until at least `cycles` cycles have elapsed; returns the
    /// cycles actually run (block dispatch goes here later).
    pub fn run<B: EeBus>(&mut self, bus: &mut B, cycles: u64) -> u64 {
        let start = self.r.cycles;
        while self.r.cycles - start < cycles {
            self.step(bus);
        }
        self.r.cycles - start
    }

    /// Advances time: cycles, Count (IP7 on Count == Compare), Random,
    /// the performance counters. `done` = (op, was in a delay slot) for
    /// an instruction that completed.
    fn tick(&mut self, cycles: u32, done: Option<(Op, bool)>) -> u32 {
        self.r.cycles += cycles as u64;
        let c0 = &mut self.r.cop0;
        let old = c0[reg::COUNT];
        let to_compare = c0[reg::COMPARE].wrapping_sub(old.wrapping_add(1));
        if to_compare < cycles {
            c0[reg::CAUSE] |= cause::IP7;
        }
        c0[reg::COUNT] = old.wrapping_add(cycles);
        if done.is_some() {
            let wired = c0[reg::WIRED] & 0x3F;
            let rnd = c0[reg::RANDOM];
            c0[reg::RANDOM] = if rnd <= wired || rnd as usize >= TLB_ENTRIES {
                (TLB_ENTRIES - 1) as u32
            } else {
                rnd - 1
            };
        }
        if self.r.perf[0] & pccr::CTE != 0 {
            self.perf_count(cycles, done);
        }
        cycles
    }

    // ---- translation and memory ----

    #[inline]
    pub(crate) fn xlate(&self, va: u32, store: bool) -> R<Loc> {
        if self.seg_ok & (1 << (va >> 29)) == 0 {
            return Err(if store { Exc::AdES(va) } else { Exc::AdEL(va) });
        }
        let e = self.pages[(va >> 12) as usize];
        if e & tlb::P_R == 0 {
            let refill = e & tlb::P_INV == 0;
            return Err(if store {
                Exc::TlbS { va, refill }
            } else {
                Exc::TlbL { va, refill }
            });
        }
        if store && e & tlb::P_W == 0 {
            return Err(Exc::Mod(va));
        }
        let a = (e & !0xFFF) | (va & 0xFFF);
        Ok(if e & tlb::P_S != 0 {
            Loc::Spr(a as usize & (SCRATCHPAD_SIZE - 1))
        } else {
            Loc::Bus(a)
        })
    }

    /// Loads and stores at `va` go past the data cache.
    #[inline]
    pub fn past_cache(&self, va: u32) -> bool { self.pages[(va >> 12) as usize] & tlb::P_U != 0 }

    /// Memory at `va`, where the bus tells it from what the cache shows.
    #[inline]
    pub(crate) fn under<B: EeBus, const N: usize>(&self, bus: &mut B, va: u32, a: u32) -> Option<[u8; N]> {
        if bus.apart().is_empty() || !self.past_cache(va) { return None; }
        let mut v = [0; N];
        bus.load_under(a, &mut v).then_some(v)
    }

    /// Translates a virtual address the way a data load in the current
    /// mode would, without side effects: `Some((address, is_scratchpad))`
    /// (a scratchpad offset when `is_scratchpad`).
    #[inline]
    pub fn translate(&self, va: u32) -> Option<(u32, bool)> {
        match self.xlate(va, false) {
            Ok(Loc::Bus(a)) => Some((a, false)),
            Ok(Loc::Spr(o)) => Some((o as u32, true)),
            Err(_) => None,
        }
    }

    fn fetch<B: EeBus>(&mut self, bus: &mut B, va: u32) -> R<u32> {
        if va & 3 != 0 {
            return Err(Exc::AdEL(va));
        }
        Ok(match self.xlate(va, false)? {
            Loc::Bus(a) => bus.fetch32(a),
            Loc::Spr(o) => u32::from_le_bytes(from(&self.scratchpad[o..o + 4])),
        })
    }

    /// Reads a word at a virtual address (debugger / HLE helper); `None`
    /// when it does not translate in the current mode.
    pub fn peek32<B: EeBus>(&mut self, bus: &mut B, va: u32) -> Option<u32> {
        self.vload::<B, 4>(bus, va & !3)
            .ok()
            .map(u32::from_le_bytes)
    }

    /// Loads N bytes (N a power of two); unaligned = AdEL.
    #[inline]
    pub(crate) fn vload<B: EeBus, const N: usize>(&mut self, bus: &mut B, va: u32) -> R<[u8; N]> {
        if va as usize & (N - 1) != 0 {
            return Err(Exc::AdEL(va));
        }
        Ok(match self.xlate(va, false)? {
            Loc::Bus(a) if let Some(v) = self.under(bus, va, a) => v,
            Loc::Bus(a) => match N {
                1 => from(&[bus.read8(a)]),
                2 => from(&bus.read16(a).to_le_bytes()),
                4 => from(&bus.read32(a).to_le_bytes()),
                8 => from(&bus.read64(a).to_le_bytes()),
                _ => from(&bus.read128(a).to_le_bytes()),
            },
            Loc::Spr(o) => from(&self.scratchpad[o..o + N]),
        })
    }

    /// Stores N bytes (N a power of two); unaligned = AdES.
    #[inline]
    pub(crate) fn vstore<B: EeBus, const N: usize>(
        &mut self,
        bus: &mut B,
        va: u32,
        v: [u8; N],
    ) -> R<()> {
        if va as usize & (N - 1) != 0 {
            return Err(Exc::AdES(va));
        }
        match self.xlate(va, true)? {
            Loc::Bus(a) if !bus.apart().is_empty() && self.past_cache(va) && bus.store_under(a, &v) => {}
            Loc::Bus(a) => match N {
                1 => bus.write8(a, v[0]),
                2 => bus.write16(a, u16::from_le_bytes(from(&v))),
                4 => bus.write32(a, u32::from_le_bytes(from(&v))),
                8 => bus.write64(a, u64::from_le_bytes(from(&v))),
                _ => bus.write128(a, u128::from_le_bytes(from(&v))),
            },
            Loc::Spr(o) => self.scratchpad[o..o + N].copy_from_slice(&v),
        }
        Ok(())
    }

    // ---- savestates ----

    /// Serializes the whole CPU (registers, TLB, scratchpad, timing).
    pub fn save(&self, w: &mut Writer) {
        w.u64(STATE_MAGIC);
        w.u32(STATE_VERSION);
        let r = &self.r;
        for &g in &r.gpr {
            u128w(w, g);
        }
        u128w(w, r.hi);
        u128w(w, r.lo);
        w.u32(r.sa);
        w.u32(r.pc);
        w.u32(r.next_pc);
        w.bool(r.in_delay);
        w.u32s(&r.cop0);
        w.u32s(&r.dbg);
        w.u32s(&r.perf);
        w.u32s(&r.fpr);
        w.u32(r.acc);
        w.u32(r.fcr0);
        w.u32(r.fcr31);
        w.u64(r.cycles);
        for e in &self.tlb {
            w.u32(e.mask);
            w.u32(e.hi);
            w.u32(e.lo0);
            w.u32(e.lo1);
            w.bool(e.g);
        }
        w.bytes(&self.scratchpad[..]);
        w.u64(self.pipe_ready[0]);
        w.u64(self.pipe_ready[1]);
        w.u64(self.fdiv_ready);
        w.u8(self.fdiv_reg);
        w.bool(self.perf_irq);
    }

    /// Restores a state written by [`Ee::save`]; a wrong magic / version
    /// or a truncated state is refused and leaves the CPU unchanged.
    /// Lookup tables are rebuilt afterwards.
    pub fn load(&mut self, rd: &mut Reader) -> Result<(), String> {
        if rd.u64()? != STATE_MAGIC {
            return Err("not an EE core state".into());
        }
        let v = rd.u32()?;
        if v != STATE_VERSION {
            return Err(format!("EE core state version {v} is not supported"));
        }
        let mut r = self.r.clone();
        for g in r.gpr.iter_mut() {
            *g = u128r(rd)?;
        }
        r.gpr[0] = 0;
        r.hi = u128r(rd)?;
        r.lo = u128r(rd)?;
        r.sa = rd.u32()?;
        r.pc = rd.u32()?;
        r.next_pc = rd.u32()?;
        r.in_delay = rd.bool()?;
        u32s_into(rd, &mut r.cop0)?;
        u32s_into(rd, &mut r.dbg)?;
        u32s_into(rd, &mut r.perf)?;
        u32s_into(rd, &mut r.fpr)?;
        r.acc = rd.u32()?;
        r.fcr0 = rd.u32()?;
        r.fcr31 = rd.u32()?;
        r.cycles = rd.u64()?;
        let mut tlb = [TlbEntry::default(); TLB_ENTRIES];
        for e in tlb.iter_mut() {
            e.mask = rd.u32()?;
            e.hi = rd.u32()?;
            e.lo0 = rd.u32()?;
            e.lo1 = rd.u32()?;
            e.g = rd.bool()?;
        }
        let mut spr = vec![0u8; SCRATCHPAD_SIZE];
        rd.bytes_into(&mut spr)?;
        let p0 = rd.u64()?;
        let p1 = rd.u64()?;
        let fr = rd.u64()?;
        let freg = rd.u8()?;
        let pirq = rd.bool()?;
        self.r = r;
        self.tlb = tlb;
        self.scratchpad.copy_from_slice(&spr);
        self.pipe_ready = [p0, p1];
        self.fdiv_ready = fr;
        self.fdiv_reg = freg.min(32);
        self.perf_irq = pirq;
        self.tlb_dirty = true;
        self.sync_map();
        Ok(())
    }
}

/// "AEECORE1" read as a little-endian u64.
pub const STATE_MAGIC: u64 = u64::from_le_bytes(*b"AEECORE1");
pub const STATE_VERSION: u32 = 1;

fn u128w(w: &mut Writer, v: u128) {
    w.u64(v as u64);
    w.u64((v >> 64) as u64);
}
fn u128r(r: &mut Reader) -> Result<u128, String> {
    let lo = r.u64()? as u128;
    let hi = r.u64()? as u128;
    Ok(lo | hi << 64)
}

#[inline]
pub(crate) fn from<const N: usize>(s: &[u8]) -> [u8; N] {
    let mut a = [0u8; N];
    a.copy_from_slice(&s[..N]);
    a
}

fn u32s_into(r: &mut Reader, dst: &mut [u32]) -> Result<(), String> {
    let v = r.u32s()?;
    if v.len() != dst.len() {
        return Err("savestate size mismatch".into());
    }
    dst.copy_from_slice(&v);
    Ok(())
}
