//! High-level emulation hook point for the EE side (the kernel / BIOS
//! services games call) — empty for now: the next step fills it.
//!
//! # Interface
//!
//! [`Bus`] implements `aruanps2_ee::EeBus`; its `hle` method (called by
//! the CPU before every instruction, after interrupts were taken) calls
//! [`EeHle::ee_step`] on the hook installed with
//! `Ps2::set_hle(Box<dyn EeHle>)`. With no hook installed the CPU runs
//! the boot ROM image (a real BIOS from `Ps2::set_bios`, or whatever ROM
//! image the HLE layer installs there).
//!
//! `ee_step` gets the CPU's architectural registers and the whole EE-side
//! machine ([`Bus`]: RAM, ROM, every peripheral, the SIF). Returning
//! `true` means "handled": the instruction at `cpu.pc` is skipped and the
//! hook must have moved `pc` (`cpu.jump(addr)`), set results (v0 / v1)
//! and, for an exception return, cleared Status.EXL itself. A syscall is
//! seen as an exception: the CPU jumps to the common vector (0x8000_0180,
//! 0xBFC0_0380 with BEV) with Cause.ExcCode = 8 and EPC at the SYSCALL;
//! hook that vector address. Interrupts arrive at 0x8000_0200 the same
//! way. The TLB and the scratchpad are not reachable from the hook (they
//! live in `Ee`): set them up through `Ps2::ee` between frames.
//!
//! The IOP side has its own hook point: `crate::iop_bus::IopSide` (run
//! the real IOP CPU with [`crate::iop_bus::RealIop`], or replace it with
//! an RPC-level implementation).
//!
//! Hooks are part of the machine: their state goes into savestates
//! ([`EeHle::save`] / [`EeHle::load`]) and a load works on a copy
//! ([`EeHle::clone_box`]) so a refused state leaves the machine unchanged.
//! Hooks must be deterministic (no host time, no globals).

use aruan_snap::{Reader, Writer};
use aruanps2_ee::EeRegs;

use crate::bus::Bus;

/// A system call that only returns a value or counts a semaphore, see
/// [`EeHle::plain_call`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlainCall {
    pub result: i32,
    /// What it adds to the count of the semaphore in its first argument.
    pub count: Option<i32>,
    /// Service time, as [`Bus`] charges it.
    pub cycles: u32,
    /// The word of main memory that is zero as long as the game has no
    /// handler of its own for this call.
    pub handler: u32,
}

pub trait EeHle: Send {
    /// Called before every EE instruction; `true` = handled (see the
    /// module docs). Keep the common path cheap: compare `cpu.pc` with
    /// the few addresses you hook and return `false` otherwise.
    fn ee_step(&mut self, cpu: &mut EeRegs, bus: &mut Bus, scratchpad: &mut [u8]) -> bool;
    /// Cycles guaranteed free of hooks within the current code page.
    fn block_budget(&self, _cpu: &EeRegs) -> u64 { 0 }
    /// How many of the next steps before the clock `end` only let time pass
    /// (an idle address), and the cycles each takes on top of its own one.
    fn idle_steps(&self, _cpu: &EeRegs, _end: u64) -> (u64, u32) { (0, 0) }
    /// What the system call `num` with the first argument `arg` does now, if
    /// it is a plain one. `moved`: how far the count of the semaphore `arg`
    /// is from the one in here. For loops that are proven, not executed.
    fn plain_call(&self, _num: i32, _arg: u32, _moved: i32) -> Option<PlainCall> { None }
    /// `calls` plain calls were made and moved these semaphores' counts.
    fn made_plain_calls(&mut self, _calls: u64, _counts: &[(u32, i32)]) {}
    /// Start of each vertical blank (after the machine raised VBON).
    fn vblank(&mut self, _bus: &mut Bus, _scratchpad: &mut [u8]) {}
    fn save(&self, _w: &mut Writer) {}
    fn load(&mut self, _r: &mut Reader) -> Result<(), String> {
        Ok(())
    }
    /// One-time compatibility repairs that need the restored machine.
    fn after_load(&mut self, _cpu: &mut EeRegs, _bus: &mut Bus) {}
    fn clone_box(&self) -> Box<dyn EeHle>;
    /// Lines for `Ps2::debug_report` (recent syscalls, ...).
    fn report(&self) -> String {
        String::new()
    }
}

/// The empty hook: handles nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoHle;

impl EeHle for NoHle {
    fn ee_step(&mut self, _cpu: &mut EeRegs, _bus: &mut Bus, _scratchpad: &mut [u8]) -> bool {
        false
    }
    fn clone_box(&self) -> Box<dyn EeHle> {
        Box::new(NoHle)
    }
}
