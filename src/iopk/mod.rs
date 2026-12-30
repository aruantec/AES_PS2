//! The built-in IOP kernel: the game's own IOP modules (IRX from the disc)
//! run on the emulated IOP CPU ([`RealIop`]) over a kernel written in Rust
//! that stands in for the modules a real console keeps in its BIOS ROM.
//!
//! # How it works
//!
//! - **Built-in libraries.** Every BIOS-resident library a module can
//!   import (sysmem, loadcore, intrman, threadman's thbase / thsemap /
//!   thevent / thmsgbx / thfpool / thvpool, sysclib, stdio, vblank,
//!   timrman, dmacman, ssbusc, excepman, heaplib, ioman / iomanX, modload,
//!   sifman, sifcmd, cdvdman, libsd, ...) is a table of trap addresses in
//!   low IOP RAM ([`TRAP_BASE`], one word per function number, numbers
//!   from the public ps2sdk export tables, see [`libtab`]). The loader
//!   links an import stub (ps2sdk `irx.h`: `jr ra` + `addiu zero, zero,
//!   n`) by turning its first word into `j <trap>`; the run loop sees the
//!   CPU's `pc` reach a trap and services the call in Rust (arguments in
//!   a0-a3 and on the stack, result in v0, back to `ra`).
//! - **Disc libraries.** A module that calls `RegisterLibraryEntries`
//!   registers its export table; later imports of that library link to
//!   its function pointers, as on hardware. A library registered by a
//!   disc module replaces the built-in one for modules linked after it.
//!   Kernel-level modules (see [`loader::BUILT_IN_ONLY`]) from the disc or
//!   an IOPRP image are not run: the built-in ones stay (they are this
//!   kernel).
//! - **Threads.** A deterministic priority scheduler ([`Thread`], lower
//!   number = higher priority, FIFO within a priority) switching full IOP
//!   register contexts (incl. a pending branch delay slot). The CPU runs
//!   only the current thread; with none ready the IOP is idle and time
//!   jumps to the next event.
//! - **Interrupts.** Handlers registered through intrman (module code)
//!   are called on the IOP CPU when their INTC line is pending and the
//!   interrupted context has interrupts enabled (Status.IEc): the line is
//!   acknowledged, each handler runs on the interrupt stack with `ra` = a
//!   return trap, and the scheduler decides who runs afterwards. DMA
//!   channel interrupts are demultiplexed from DICR / DICR2 to the
//!   handlers of lines 0x20+.
//! - **SIF.** EE -> IOP blocks are taken from the SIF1 FIFO as the EE
//!   kernel sends them (IOP tag in words 2-3 of the tag quadword) into IOP
//!   RAM; command packets landing on [`CMD_BUF`] are handled by the
//!   built-in sifcmd (system commands, RPC bind / call / rdata to servers
//!   registered by modules with `sceSifRegisterRpc`, user command
//!   handlers). IOP -> EE goes through the SIF0 FIFO as EE destination-
//!   chain blocks. See `sifk.rs`.
//! - **Services kept in Rust.** The RPC services of the console's ROM
//!   modules are built in: loadfile (module loads requested by the EE),
//!   iopheap, fileio and cdvdfsv (disc reads through the CDVD registers
//!   and IOP DMA channel 3), padman / xpadman (pad exchanges through the
//!   SIO2 registers) and mcserv (card probe through SIO2). Device drivers
//!   modules add (AddDrv) get ioman's calls; IOP code can call EE servers
//!   (sceSifBindRpc / CallRpc / GetOtherData).
//!
//! Everything is deterministic (IOP cycles only) and savestated.

mod calls;
mod devs;
mod fsv;
mod padmc;
mod card_rpc;
mod libtab;
mod loader;
mod sifk;
pub(crate) mod snap;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;

use aruan_snap::{Reader, Writer};
use aruanps2_iop::{COP0_SR, SR_IEC};

use crate::iop_bus::{IOP_RAM_SIZE, IopCtx, IopSide, IopView, RealIop};
use crate::iop_hle::IopHle;
pub use padmc::PadPort;
use crate::machine::Ps2;
use snap::{Snap, snap_struct};

pub use libtab::LIBS;
pub use loader::{BUILT_IN_ONLY, find_tables};

// ---- memory layout (IOP physical addresses) ---------------------------

/// The CPU's general exception vector (kseg0 0x8000_0080).
pub const EXC_VECTOR: u32 = 0x0000_0080;
/// Assumption: IOP memory below the exception vector holds nothing a
/// module can see (zeros). Measured: Dororo's CRI ADX driver reads the word
/// at address 0 through a NULL pointer at start-up and uses it as a loop
/// count; with the trap filler there (0x03E0_0008) it ran over its own bss
/// into the next module and faulted at module + 0x4F10.
pub const LOW_ZERO_END: u32 = EXC_VECTOR;
/// Return traps for code the kernel calls.
pub const TRAP_THREAD_EXIT: u32 = 0x0000_0F00;
pub const TRAP_INTR_RET: u32 = 0x0000_0F04;
pub const TRAP_FRAME_RET: u32 = 0x0000_0F08;
pub const TRAP_MODSTART_RET: u32 = 0x0000_0F0C;
/// Built-in library traps: `TRAP_BASE + lib * TRAP_LIB_STRIDE + 4 * fno`.
pub const TRAP_BASE: u32 = 0x0000_1000;
pub const TRAP_LIB_STRIDE: u32 = 0x400;
/// Traps for imports nobody provides (yet): resolved at call time.
pub const UNRES_BASE: u32 = 0x0000_9000;
pub const UNRES_MAX: u32 = 1024;
pub const TRAP_END: u32 = UNRES_BASE + 4 * UNRES_MAX;
/// Function pointer tables of the built-in libraries (QueryLibraryEntryTable).
pub const LIB_TABLES: u32 = 0x0000_A000;
/// Kernel data: copies of user SIF command packets for their handlers.
pub const CMD_RING: u32 = 0x0001_2000;
pub const CMD_RING_SLOTS: u32 = 32;
/// Built-in RPC servers' descriptors and receive buffers.
pub const KSD_BASE: u32 = 0x0001_3000;
pub const KBUF_BASE: u32 = 0x0001_4000;
pub const KBUF_SIZE: u32 = 0x800;
/// Interrupt handler stack (top).
pub const INTR_STACK: u32 = 0x0001_DFF0;
/// `iop_file_t` structures handed to module device drivers (ps2sdk
/// `ioman.h`: mode, unit, device, privdata, then iomanX's extra fields),
/// 0x20 bytes per ioman file slot ([`MAX_FILES`]), then one for calls on
/// a path (getstat, remove, ...).
pub const KFILE_BASE: u32 = 0x0001_8800;
pub const MAX_FILES: u32 = 64;
/// The IOP's SIF command receive buffer (published in SMCOM); the same
/// address the RPC-level IOP uses, so the EE kernel's start-up state fits
/// both.
pub const CMD_BUF: u32 = crate::iop_hle::CMD_BUF;
/// First address handed out by sysmem.
pub const HEAP_BASE: u32 = 0x0002_0000;
pub const HEAP_END: u32 = IOP_RAM_SIZE as u32;
/// Assumption: sysmem hands out 256-byte units.
pub const MEM_UNIT: u32 = 256;

/// IOP clock (EE / 8).
pub const IOP_HZ: u64 = 36_864_000;
/// Assumption: cycles charged for a built-in library call (on top of the
/// `jal` / `jr` the module executes).
pub const CALL_CYCLES: u64 = 20;
/// Assumption: an IOP reboot takes 10 ms.
pub const REBOOT_CYCLES: u64 = IOP_HZ / 100;
/// Assumption: built-in RPC services answer 2000 IOP cycles (54 us) after
/// the call arrived.
pub const RPC_LATENCY: u64 = 2000;

/// intrman's interrupt number of IOP DMA channel `ch` (ps2sdk `intrman.h`,
/// `INUM_DMA_0` .. `INUM_DMA_12`): 0x20 + ch for channels 0-6; 0x27 is the
/// DMA bus error, so channels 7-12 (SPU2 core 1, DEV9, SIF0, SIF1, SIO2
/// in / out) are 0x21 + ch.
pub const fn dma_intr_line(ch: u32) -> u32 {
    if ch < 7 { 0x20 + ch } else { 0x21 + ch }
}

/// The IOP DMA channel of an intrman DMA interrupt number (none for the
/// bus error line 0x27 or a number outside 0x20-0x2D).
pub const fn intr_line_dma(line: u32) -> Option<u32> {
    match line {
        0x20..=0x26 => Some(line - 0x20),
        0x28..=0x2D => Some(line - 0x21),
        _ => None,
    }
}
/// Assumption: the thread the kernel creates to run a module's start
/// routine for an EE LoadModule request.
pub const MODSTART_PRIORITY: u32 = 8;
pub const MODSTART_STACK: u32 = 0x4000;

pub const STATE_MAGIC: u32 = 0x4B50_4F49; // "IOPK"
/// 6: serialize the built-in C library's `strtok` continuation pointer.
pub const STATE_VERSION: u32 = 6;

// Thread attributes, states and wait types (ps2sdk thbase.h).
const TH_NO_FILLSTACK: u32 = 0x0010_0000;
const TH_CLEAR_STACK: u32 = 0x0020_0000;
/// The smallest stack a thread can have. The hardware refuses 300 bytes;
/// the register context of a thread that has not run yet takes 0x130.
const MIN_STACK: u32 = 0x130;
/// Bytes of a thread's register context.
const CONTEXT_SIZE: u32 = 0x98;
pub const THS_RUN: u32 = 0x01;
pub const THS_READY: u32 = 0x02;
pub const THS_WAIT: u32 = 0x04;
pub const THS_SUSPEND: u32 = 0x08;
pub const THS_DORMANT: u32 = 0x10;

// Kernel error codes (ps2sdk kerr.h).
pub const KE_OK: i32 = 0;
pub const KE_ERROR: i32 = -1;
pub const KE_ILLEGAL_CONTEXT: i32 = -100;
pub const KE_ILLEGAL_INTRCODE: i32 = -101;
pub const KE_FOUND_HANDLER: i32 = -104;
pub const KE_NOTFOUND_HANDLER: i32 = -105;
pub const KE_NO_TIMER: i32 = -150;
pub const KE_ILLEGAL_TIMERID: i32 = -151;
pub const KE_LINKERR: i32 = -200;
pub const KE_ILLEGAL_OBJECT: i32 = -201;
pub const KE_UNKNOWN_MODULE: i32 = -202;
pub const KE_NOFILE: i32 = -203;
pub const KE_LIBRARY_FOUND: i32 = -212;
pub const KE_LIBRARY_NOTFOUND: i32 = -213;
pub const KE_NO_MEMORY: i32 = -400;
pub const KE_ILLEGAL_ENTRY: i32 = -402;
pub const KE_ILLEGAL_PRIORITY: i32 = -403;
pub const KE_ILLEGAL_ATTR: i32 = -401;
pub const KE_ILLEGAL_STACKSIZE: i32 = -404;
pub const KE_ILLEGAL_THID: i32 = -406;
pub const KE_UNKNOWN_THID: i32 = -407;
pub const KE_UNKNOWN_SEMID: i32 = -408;
pub const KE_UNKNOWN_EVFID: i32 = -409;
pub const KE_UNKNOWN_MBXID: i32 = -410;
pub const KE_UNKNOWN_VPLID: i32 = -411;
pub const KE_UNKNOWN_FPLID: i32 = -412;
pub const KE_DORMANT: i32 = -413;
pub const KE_NOT_DORMANT: i32 = -414;
pub const KE_NOT_SUSPEND: i32 = -415;
pub const KE_NOT_WAIT: i32 = -416;
pub const KE_CAN_NOT_WAIT: i32 = -417;
pub const KE_RELEASE_WAIT: i32 = -418;
pub const KE_SEMA_ZERO: i32 = -419;
pub const KE_SEMA_OVF: i32 = -420;
pub const KE_EVF_COND: i32 = -421;
pub const KE_EVF_MULTI: i32 = -422;
pub const KE_EVF_ILPAT: i32 = -423;
pub const KE_MBOX_NOMSG: i32 = -424;
pub const KE_WAIT_DELETE: i32 = -425;

const LOG_LINES: usize = 96;

/// Which IOP the BIOS-less boot uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IopMode {
    /// Built-in IOP kernel running the game's own modules ([`IopKernel`]).
    Modules,
    /// RPC-level service layer ([`IopHle`]).
    Hle,
}

impl IopMode {
    /// `PS2_IOP=modules|hle`, else `default`.
    pub fn from_env_or(default: IopMode) -> IopMode {
        match std::env::var("PS2_IOP").ok().as_deref().map(str::trim) {
            Some(s) if s.eq_ignore_ascii_case("modules") => IopMode::Modules,
            Some(s) if s.eq_ignore_ascii_case("hle") => IopMode::Hle,
            _ => default,
        }
    }
}

/// Replaces the machine's IOP side with the built-in IOP kernel, booted
/// (SIF up, the command buffer in SMCOM). Call it after the BIOS-less
/// boot (`Ps2::load` / `boot_hle`) and before the first frame.
pub fn install(ps2: &mut Ps2) {
    ps2.bus.sif.smcom = CMD_BUF;
    ps2.bus.sif.smflg |= crate::iop_hle::SIF_STAT_SIFINIT
        | crate::iop_hle::SIF_STAT_CMDINIT
        | crate::iop_hle::SIF_STAT_BOOTEND;
    ps2.set_iop_side(Box::new(IopKernel::new()));
}

/// Installs the IOP side `mode` asks for (`Hle` keeps an [`IopHle`]).
pub fn install_mode(ps2: &mut Ps2, mode: IopMode) {
    match mode {
        IopMode::Modules => install(ps2),
        IopMode::Hle => ps2.set_iop_side(Box::new(IopHle::new())),
    }
}

// ---- kernel state ---------------------------------------------------------

/// A saved CPU context.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ctx {
    pub gpr: [u32; 32],
    pub hi: u32,
    pub lo: u32,
    pub pc: u32,
    pub next_pc: u32,
    pub in_delay: bool,
    pub sr: u32,
}
snap_struct!(Ctx {
    gpr,
    hi,
    lo,
    pc,
    next_pc,
    in_delay,
    sr
});

/// What a waiting thread waits for (ps2sdk TSW_* plus kernel waits).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Wait {
    #[default]
    None,
    Sleep,
    Delay,
    Sema(u32),
    /// Event flag: id, pattern, mode, result pointer.
    Evf(u32, u32, u32, u32),
    /// Message box: id, result pointer.
    Mbx(u32, u32),
    Fpl(u32),
    /// Variable pool: id, size.
    Vpl(u32, u32),
    /// RPC queue (descriptor address).
    Rpc(u32),
    CdSync,
    /// Vertical blank start (true) / end.
    Vblank(bool),
    /// A blocking disc read (ioman / stream) of this thread.
    CdIo,
    /// An RPC this thread made to an EE server (client / receive data
    /// structure address).
    RpcClient(u32),
}

impl Wait {
    fn tsw(&self) -> (u32, u32) {
        match *self {
            Wait::Sleep => (1, 0),
            Wait::Delay => (2, 0),
            Wait::Sema(id) => (3, id),
            Wait::Evf(id, ..) => (4, id),
            Wait::Mbx(id, _) => (5, id),
            Wait::Vpl(id, _) => (6, id),
            Wait::Fpl(id) => (7, id),
            _ => (0, 0),
        }
    }
}

impl Snap for Wait {
    fn put(&self, w: &mut Writer) {
        let (t, a, b, c, d) = match *self {
            Wait::None => (0, 0, 0, 0, 0),
            Wait::Sleep => (1, 0, 0, 0, 0),
            Wait::Delay => (2, 0, 0, 0, 0),
            Wait::Sema(i) => (3, i, 0, 0, 0),
            Wait::Evf(i, p, m, r) => (4, i, p, m, r),
            Wait::Mbx(i, r) => (5, i, r, 0, 0),
            Wait::Fpl(i) => (6, i, 0, 0, 0),
            Wait::Vpl(i, s) => (7, i, s, 0, 0),
            Wait::Rpc(q) => (8, q, 0, 0, 0),
            Wait::CdSync => (9, 0, 0, 0, 0),
            Wait::Vblank(s) => (10, s as u32, 0, 0, 0),
            Wait::CdIo => (11, 0, 0, 0, 0),
            Wait::RpcClient(c) => (12, c, 0, 0, 0),
        };
        for v in [t, a, b, c, d] {
            w.u32(v);
        }
    }
    fn get(r: &mut Reader) -> Result<Self, String> {
        let t = r.u32()?;
        let (a, b, c, d) = (r.u32()?, r.u32()?, r.u32()?, r.u32()?);
        Ok(match t {
            0 => Wait::None,
            1 => Wait::Sleep,
            2 => Wait::Delay,
            3 => Wait::Sema(a),
            4 => Wait::Evf(a, b, c, d),
            5 => Wait::Mbx(a, b),
            6 => Wait::Fpl(a),
            7 => Wait::Vpl(a, b),
            8 => Wait::Rpc(a),
            9 => Wait::CdSync,
            10 => Wait::Vblank(a != 0),
            11 => Wait::CdIo,
            12 => Wait::RpcClient(a),
            _ => return Err("iopk: bad wait".into()),
        })
    }
}

/// A call the kernel made into module code in a thread's context; on
/// return the saved context comes back (with the continuation's v0).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Frame {
    /// 1 = RPC function of a server (sd = a), 2 = module start for
    /// modload (module id a, result pointer b), 3 = RPC function from
    /// sceSifExecRequest, 4 = device driver function for ioman.
    pub kind: u32,
    pub a: u32,
    pub b: u32,
    pub saved: Ctx,
}
snap_struct!(Frame { kind, a, b, saved });

pub const FRAME_RPC_LOOP: u32 = 1;
pub const FRAME_MODSTART: u32 = 2;
pub const FRAME_RPC_EXEC: u32 = 3;
/// A device driver's function called by ioman (a = operation, b = fd).
pub const FRAME_IOMAN: u32 = 4;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Thread {
    pub id: u32,
    pub attr: u32,
    pub option: u32,
    pub entry: u32,
    pub stack: u32,
    pub stack_size: u32,
    pub gp: u32,
    pub init_prio: u32,
    pub prio: u32,
    pub status: u32,
    pub wait: Wait,
    pub wakeups: u32,
    pub ctx: Ctx,
    pub seq: i64,
    pub frames: Vec<Frame>,
    /// Kernel thread running a module's start routine for the EE (module id).
    pub modstart: u32,
    pub delete_on_exit: bool,
}

impl Snap for i64 {
    fn put(&self, w: &mut Writer) {
        w.u64(*self as u64);
    }
    fn get(r: &mut Reader) -> Result<Self, String> {
        Ok(r.u64()? as i64)
    }
}

snap_struct!(Thread {
    id,
    attr,
    option,
    entry,
    stack,
    stack_size,
    gp,
    init_prio,
    prio,
    status,
    wait,
    wakeups,
    ctx,
    seq,
    frames,
    modstart,
    delete_on_exit
});

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sema {
    pub id: u32,
    pub attr: u32,
    pub option: u32,
    pub count: i32,
    pub max: i32,
    pub init: i32,
}
snap_struct!(Sema {
    id,
    attr,
    option,
    count,
    max,
    init
});

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EventFlag {
    pub id: u32,
    pub attr: u32,
    pub option: u32,
    pub bits: u32,
    pub init: u32,
}
snap_struct!(EventFlag {
    id,
    attr,
    option,
    bits,
    init
});

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Mbx {
    pub id: u32,
    pub attr: u32,
    pub option: u32,
    /// Message addresses in order.
    pub msgs: VecDeque<u32>,
}
snap_struct!(Mbx {
    id,
    attr,
    option,
    msgs
});

/// Fixed (`block` > 0) or variable (`block` = 0) memory pool.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Pool {
    pub id: u32,
    pub attr: u32,
    pub option: u32,
    pub base: u32,
    pub size: u32,
    pub block: u32,
    /// Fixed pools: free block addresses. Variable pools: used (addr, size).
    pub free: Vec<u32>,
    pub used: Vec<(u32, u32)>,
}
snap_struct!(Pool {
    id,
    attr,
    option,
    base,
    size,
    block,
    free,
    used
});

/// A memory block handed out by sysmem.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Block {
    pub addr: u32,
    pub size: u32,
}
snap_struct!(Block { addr, size });

/// A handler the kernel calls in interrupt context.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HCall {
    pub func: u32,
    pub a0: u32,
    pub a1: u32,
    pub a2: u32,
    pub gp: u32,
    /// 0 plain, 1 alarm (id in `tag`), 2 cdvdman callback.
    pub kind: u32,
    pub tag: u32,
}
snap_struct!(HCall {
    func,
    a0,
    a1,
    a2,
    gp,
    kind,
    tag
});

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IntrFrame {
    pub calls: VecDeque<HCall>,
    pub cur: Option<HCall>,
}
snap_struct!(IntrFrame { calls, cur });

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Handler {
    pub func: u32,
    pub arg: u32,
    pub gp: u32,
    pub mode: u32,
}
snap_struct!(Handler {
    func,
    arg,
    gp,
    mode
});

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VbHandler {
    pub edge: u32,
    pub prio: u32,
    pub func: u32,
    pub arg: u32,
    pub gp: u32,
}
snap_struct!(VbHandler {
    edge,
    prio,
    func,
    arg,
    gp
});

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Alarm {
    pub id: u32,
    pub func: u32,
    pub arg: u32,
    pub gp: u32,
}
snap_struct!(Alarm { id, func, arg, gp });

/// A timed kernel event.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Event {
    pub due: u64,
    pub seq: u64,
    /// 1 wake thread (id), 2 alarm (id), 3 SIF0 words, 5 reboot done.
    pub kind: u32,
    pub id: u32,
    pub words: Vec<u32>,
}
snap_struct!(Event {
    due,
    seq,
    kind,
    id,
    words
});

pub const EV_WAKE: u32 = 1;
pub const EV_ALARM: u32 = 2;
pub const EV_TX: u32 = 3;
pub const EV_REBOOT: u32 = 5;

/// A loaded module.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Module {
    pub id: u32,
    pub name: String,
    pub path: String,
    pub version: u32,
    pub base: u32,
    pub size: u32,
    pub entry: u32,
    pub gp: u32,
    /// Built-in stand-in (nothing loaded on the CPU).
    pub builtin: bool,
    /// 0 loaded, 1 starting, 2 resident, 3 not resident (memory freed).
    pub state: u32,
    pub result: u32,
}
snap_struct!(Module {
    id,
    name,
    path,
    version,
    base,
    size,
    entry,
    gp,
    builtin,
    state,
    result
});

/// A library registered by a module.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lib {
    pub name: String,
    pub version: u32,
    /// The export table's address (magic word).
    pub table: u32,
    pub fptrs: Vec<u32>,
}
snap_struct!(Lib {
    name,
    version,
    table,
    fptrs
});

/// An RPC call waiting for (or being run by) a server.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Req {
    /// Packet words 4..14 (rec_id .. sd).
    pub h: Vec<u32>,
}
snap_struct!(Req { h });

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Server {
    pub sd: u32,
    pub sid: u32,
    pub func: u32,
    pub buf: u32,
    pub cfunc: u32,
    pub cbuf: u32,
    pub qd: u32,
    pub gp: u32,
    pub pending: VecDeque<Req>,
    /// The request being run (sceSifGetNextRequest / the server loop).
    pub cur: Option<Req>,
}
snap_struct!(Server {
    sd,
    sid,
    func,
    buf,
    cfunc,
    cbuf,
    qd,
    gp,
    pending,
    cur
});

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Queue {
    pub qd: u32,
    pub thread: u32,
}
snap_struct!(Queue { qd, thread });

/// An EE LoadModule request waiting for the module's start routine.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PendingLoad {
    pub module: u32,
    /// The RPC packet words 4..14 of the call.
    pub h: Vec<u32>,
    pub fno: u32,
}
snap_struct!(PendingLoad { module, h, fno });

/// An open ioman file: a disc file of the built-in cdrom device
/// (`dev` = 0), or a file of a device a module added (`dev` = its
/// `iop_device_t`; the driver's `iop_file_t` is at [`KFILE_BASE`] + 0x20
/// x slot).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct File {
    pub lba: u32,
    pub size: u32,
    pub pos: u32,
    pub dev: u32,
}
snap_struct!(File { lba, size, pos, dev });

/// A disc read the built-in cdvdman runs through the drive: a module's
/// sceCdRead / chain entry, or a service's read (cdvdfsv, fileio, ioman).
/// The sectors go through the CDVD registers and IOP DMA channel 3, into
/// `dst` directly or through the bounce buffer, and the bytes
/// `[skip, skip + want)` of the sector stream are delivered to `dst`
/// (EE memory through SIF0 when `ee`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CdJob {
    pub lbn: u32,
    pub sectors: u32,
    pub bs: u32,
    pub skip: u32,
    pub want: u32,
    pub ee: bool,
    pub dst: u32,
    /// Sectors read / bytes delivered so far.
    pub done: u32,
    pub sent: u32,
    /// A module's own read: sceCdSync / the callback follow it.
    pub module: bool,
    /// Last entry of a module read (callback, CdSync wake).
    pub last: bool,
    /// RPC answered at the end: server id, packet words 4..14, receive
    /// data words.
    pub sid: u32,
    pub h: Vec<u32>,
    pub result: Vec<u32>,
    /// EE address of 16 bytes zeroed at the end (cdvdfsv remainder area).
    pub rem: u32,
    /// Thread woken at the end with `v0` (blocking ioman / stream reads).
    pub thread: u32,
    /// Blocking result, stream epoch or EE progress pointer for N reads.
    pub v0: u32,
    /// A fill of the cdvdfsv stream ring (`v0` = the stream's epoch).
    pub stream: bool,
}
snap_struct!(CdJob {
    lbn,
    sectors,
    bs,
    skip,
    want,
    ee,
    dst,
    done,
    sent,
    module,
    last,
    sid,
    h,
    result,
    rem,
    thread,
    v0,
    stream
});

/// cdvdman state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CdState {
    /// A module read (sceCdRead / ReadChain) is queued or running.
    pub busy: bool,
    /// Sectors in flight on the drive for `jobs.front()`: lbn, count,
    /// IOP address, block size.
    pub read: Option<(u32, u32, u32, u32)>,
    pub jobs: VecDeque<CdJob>,
    pub next_lba: u32,
    pub error: u32,
    pub callback: Option<(u32, u32)>,
    pub stream_lba: u32,
    pub stream_on: bool,
    /// cdvdfsv's stream (EE sceCdSt*): IOP ring buffer, its size in
    /// sectors, read index, sectors buffered, a fill queued, epoch (a seek
    /// drops fills still running).
    pub st_buf: u32,
    pub st_max: u32,
    pub st_rd: u32,
    pub st_avail: u32,
    pub st_fill: bool,
    pub st_epoch: u32,
    pub reads: u64,
    /// Kernel buffer for reads that do not land whole sectors in IOP
    /// memory (sysmem, allocated at boot).
    pub bounce: u32,
}
snap_struct!(CdState {
    busy,
    read,
    jobs,
    next_lba,
    error,
    callback,
    stream_lba,
    stream_on,
    st_buf,
    st_max,
    st_rd,
    st_avail,
    st_fill,
    st_epoch,
    reads,
    bounce
});

/// libsd state (built-in libsd).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SdState {
    /// Transfer interrupt handlers per channel (func, arg, gp).
    pub trans: [Option<(u32, u32, u32)>; 2],
    pub trans_cb: [Option<(u32, u32)>; 2],
    pub spu2: Option<(u32, u32, u32)>,
    pub irq_cb: Option<(u32, u32)>,
    /// Block transfer per core: IOP buffer, size (bytes), position, mode.
    pub block: [Option<(u32, u32, u32, u32)>; 2],
    pub effect: [u32; 2],
}
snap_struct!(SdState {
    trans,
    trans_cb,
    spu2,
    irq_cb,
    block,
    effect
});

/// Hardware timers handed out by timrman: (timer number, handler, gp).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HardTimer {
    pub n: u32,
    pub handler: u32,
    pub arg: u32,
    pub gp: u32,
    pub compare: u32,
}
snap_struct!(HardTimer {
    n,
    handler,
    arg,
    gp,
    compare
});

/// The whole kernel state (savestated).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ks {
    pub next_id: u32,
    pub seq: u64,
    pub front_seq: i64,
    pub ready_seq: i64,
    pub blocks: Vec<Block>,
    pub modules: Vec<Module>,
    pub libs: Vec<Lib>,
    pub unres: Vec<(String, u32)>,
    pub threads: Vec<Thread>,
    pub current: Option<u32>,
    pub dispatch_off: bool,
    pub semas: Vec<Sema>,
    pub evfs: Vec<EventFlag>,
    pub mbxs: Vec<Mbx>,
    pub pools: Vec<Pool>,
    pub intr: Vec<Option<Handler>>,
    pub frame: Option<IntrFrame>,
    pub vblank: Vec<VbHandler>,
    pub alarms: Vec<Alarm>,
    pub events: Vec<Event>,
    pub timers: Vec<HardTimer>,
    // SIF
    pub ee_buf: u32,
    pub sregs: Vec<u32>,
    pub rx: Option<(u32, u32, u32)>,
    pub tx: VecDeque<u32>,
    pub tx_sent: u64,
    pub tx_total: u64,
    pub dma_ids: Vec<(u32, u64)>,
    pub cmd_handlers: Vec<Option<(u32, u32, u32)>>,
    pub cmd_ring: u32,
    pub servers: Vec<Server>,
    pub queues: Vec<Queue>,
    /// RPCs of IOP code to EE servers still running: client (or receive
    /// data) structure address, the caller's gp for its end function.
    pub clients: Vec<(u32, u32)>,
    pub rpc_ids: u32,
    pub loads: Vec<PendingLoad>,
    pub reboot_at: Option<u64>,
    pub reboots: Vec<String>,
    pub ioprp: Vec<(String, u32)>,
    // devices
    pub files: Vec<Option<File>>,
    /// Pad ports opened through the built-in padman, and a V-blank pad
    /// update due.
    pub pads: [PadPort; 2],
    pub pad_due: bool,
    /// Devices added by modules (AddDrv): name, `iop_device_t` address.
    pub devs: Vec<(String, u32)>,
    pub cd: CdState,
    pub sd: SdState,
    pub boot_mode: Vec<u32>,
    pub halted: Option<String>,
    pub calls: u64,
}
snap_struct!(Ks {
    next_id,
    seq,
    front_seq,
    ready_seq,
    blocks,
    modules,
    libs,
    unres,
    threads,
    current,
    dispatch_off,
    semas,
    evfs,
    mbxs,
    pools,
    intr,
    frame,
    vblank,
    alarms,
    events,
    timers,
    ee_buf,
    sregs,
    rx,
    tx,
    tx_sent,
    tx_total,
    dma_ids,
    cmd_handlers,
    cmd_ring,
    servers,
    queues,
    clients,
    rpc_ids,
    loads,
    reboot_at,
    reboots,
    ioprp,
    files,
    pads,
    pad_due,
    devs,
    cd,
    sd,
    boot_mode,
    halted,
    calls
});

/// The built-in IOP kernel (an [`IopSide`]).
pub struct IopKernel {
    pub iop: RealIop,
    pub k: Ks,
    /// Continuation pointer for the C library's process-global strtok.
    strtok_cursor: u32,
    card_service: card_rpc::Service,
    /// Per port: a card answered a get-info call since it was inserted
    /// (libmc reports a newly seen card once).
    card_known: [bool; 2],
    // Derived from k.events. Keep serialized order and same-cycle sequence
    // numbers intact, but do not walk the queue on every CPU instruction.
    next_due: u64,
    /// Recent kernel events (report only, not machine state).
    pub log: VecDeque<String>,
    /// Bytes written through FILEIO descriptors 1 and 2. Host observation,
    /// intentionally excluded from savestates.
    pub stdout: Vec<u8>,
    /// Files supplied by the headless runner, keyed by lowercase `host:` path.
    pub host_files: std::collections::BTreeMap<String, Vec<u8>>,
    /// Open FILEIO descriptors backed by `host_files`.
    pub host_fds: std::collections::BTreeMap<u32, String>,
    /// Unknown / unimplemented calls by (library, function) with counts
    /// (report only).
    pub missing: std::collections::BTreeMap<(String, u32), u64>,
    /// Debug output (`PS2_IOPTRACE`: calls / loads; `PS2_IOPTTY`: module
    /// printf) — not machine state.
    trace: bool,
    tty: bool,
}

impl Clone for IopKernel {
    fn clone(&self) -> Self {
        IopKernel {
            iop: self.iop.clone(),
            k: self.k.clone(),
            strtok_cursor: self.strtok_cursor,
            card_service: self.card_service.clone(),
            card_known: self.card_known,
            next_due: self.next_due,
            log: self.log.clone(),
            stdout: self.stdout.clone(),
            host_files: self.host_files.clone(),
            host_fds: self.host_fds.clone(),
            missing: self.missing.clone(),
            trace: self.trace,
            tty: self.tty,
        }
    }
}

impl Default for IopKernel {
    fn default() -> Self {
        Self::new()
    }
}

fn rd32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

/// `j target` (the target in the same 256 MiB region).
pub fn j_insn(target: u32) -> u32 {
    0x0800_0000 | ((target >> 2) & 0x03FF_FFFF)
}

impl IopKernel {
    /// The IOP after its boot: kernel memory set up, built-in modules
    /// resident, no thread yet, SIF commands ready.
    pub fn new() -> IopKernel {
        let mut k = IopKernel {
            iop: RealIop::new(),
            k: Ks::default(),
            strtok_cursor: 0,
            card_service: Default::default(),
            card_known: [false; 2],
            next_due: u64::MAX,
            log: VecDeque::new(),
            stdout: Vec::new(),
            host_files: Default::default(),
            host_fds: Default::default(),
            missing: Default::default(),
            trace: std::env::var_os("PS2_IOPTRACE").is_some(),
            tty: std::env::var_os("PS2_IOPTTY").is_some(),
        };
        k.boot();
        k
    }

    /// Power-on / reboot state of the kernel (the clock is kept).
    fn boot(&mut self) {
        self.card_service = Default::default();
        self.card_known = [false; 2];
        self.host_fds.clear();
        let keep = (
            std::mem::take(&mut self.k.reboots),
            std::mem::take(&mut self.k.ioprp),
            self.k.ee_buf,
            self.k.seq,
        );
        self.next_due = u64::MAX;
        self.k = Ks {
            next_id: 1,
            sregs: vec![0; 32],
            intr: vec![None; 64],
            cmd_handlers: vec![None; 32],
            ..Default::default()
        };
        (self.k.reboots, self.k.ioprp, self.k.ee_buf, self.k.seq) = keep;
        self.k.cd.bounce = self.alloc(1, devs::BOUNCE_SIZE, 0);
        let hw = &mut self.iop.hw;
        // Traps: `jr ra; nop` (never executed: the run loop services them).
        // Below the exception vector nothing is placed: that memory reads
        // as zeros (`LOW_ZERO_END`).
        hw.ram[..LOW_ZERO_END as usize].fill(0);
        for a in (LOW_ZERO_END..TRAP_END).step_by(8) {
            hw.ram[a as usize..a as usize + 4].copy_from_slice(&0x03E0_0008u32.to_le_bytes());
            hw.ram[a as usize + 4..a as usize + 8].copy_from_slice(&0u32.to_le_bytes());
        }
        // Function pointer tables of the built-in libraries.
        let mut at = LIB_TABLES;
        for (i, (_, names)) in LIBS.iter().enumerate() {
            for f in 0..names.len() as u32 {
                let v = TRAP_BASE + i as u32 * TRAP_LIB_STRIDE + 4 * f;
                hw.ram[at as usize..at as usize + 4].copy_from_slice(&v.to_le_bytes());
                at += 4;
            }
            at += 4;
        }
        // Interrupts: master enable on; V-BLANK start / end for vblank.
        hw.intc.ctrl = 1;
        hw.intc.mask = 1 << crate::iop_bus::IOP_INT_VBLANK | 1 << crate::iop_bus::IOP_INT_EVBLANK;
        let c = &mut self.iop.cpu;
        c.cop0[COP0_SR] = SR_IEC;
        c.jump_to(TRAP_THREAD_EXIT);
    }

    pub(crate) fn note(&mut self, s: String) {
        if self.trace {
            eprintln!("iopk: {s}");
        }
        if self.log.len() >= LOG_LINES {
            self.log.pop_front();
        }
        self.log.push_back(s);
    }

    pub(crate) fn now(&self) -> u64 {
        self.iop.cpu.cycles
    }

    // ---- memory -------------------------------------------------------------

    fn ram_off(a: u32) -> usize {
        (a as usize) & (IOP_RAM_SIZE - 1)
    }

    pub fn r8(&self, a: u32) -> u8 {
        if (0x1F80_0000..0x1F80_0400).contains(&(a & 0x1FFF_FFFF)) {
            return self.iop.hw.spad[(a & 0x3FF) as usize];
        }
        self.iop.hw.ram[Self::ram_off(a)]
    }
    pub fn w8(&mut self, a: u32, v: u8) {
        if (0x1F80_0000..0x1F80_0400).contains(&(a & 0x1FFF_FFFF)) {
            self.iop.hw.spad[(a & 0x3FF) as usize] = v;
            return;
        }
        self.iop.hw.ram[Self::ram_off(a)] = v;
    }
    pub fn r16(&self, a: u32) -> u16 {
        self.r8(a) as u16 | (self.r8(a.wrapping_add(1)) as u16) << 8
    }
    pub fn w16(&mut self, a: u32, v: u16) {
        self.w8(a, v as u8);
        self.w8(a.wrapping_add(1), (v >> 8) as u8);
    }
    pub fn r32(&self, a: u32) -> u32 {
        if a & 3 == 0 && (a & 0x1FFF_FFFF) < 0x0080_0000 {
            return rd32(&self.iop.hw.ram, Self::ram_off(a));
        }
        self.r16(a) as u32 | (self.r16(a.wrapping_add(2)) as u32) << 16
    }
    pub fn w32(&mut self, a: u32, v: u32) {
        if a & 3 == 0 && (a & 0x1FFF_FFFF) < 0x0080_0000 {
            let o = Self::ram_off(a);
            self.iop.hw.ram[o..o + 4].copy_from_slice(&v.to_le_bytes());
            return;
        }
        self.w16(a, v as u16);
        self.w16(a.wrapping_add(2), (v >> 16) as u16);
    }
    pub fn rbytes(&self, a: u32, n: usize) -> Vec<u8> {
        (0..n as u32).map(|i| self.r8(a.wrapping_add(i))).collect()
    }
    pub fn wbytes(&mut self, a: u32, b: &[u8]) {
        for (i, &v) in b.iter().enumerate() {
            self.w8(a.wrapping_add(i as u32), v);
        }
    }
    /// A NUL-terminated string (at most `max` bytes).
    pub fn rstr(&self, a: u32, max: usize) -> String {
        let mut v = Vec::new();
        for i in 0..max as u32 {
            let c = self.r8(a.wrapping_add(i));
            if c == 0 {
                break;
            }
            v.push(c);
        }
        String::from_utf8_lossy(&v).into_owned()
    }

    // ---- sysmem -------------------------------------------------------------

    /// AllocSysMemory: mode 0 first fit from the bottom, 1 from the top,
    /// 2 at `addr`. Returns the address or 0.
    pub fn alloc(&mut self, mode: u32, size: u32, addr: u32) -> u32 {
        if size == 0 || size > HEAP_END - HEAP_BASE {
            return 0;
        }
        let size = size.saturating_add(MEM_UNIT - 1) / MEM_UNIT * MEM_UNIT;
        let fits = |k: &Ks, a: u32| {
            a >= HEAP_BASE
                && a + size <= HEAP_END
                && k.blocks
                    .iter()
                    .all(|b| a + size <= b.addr || a >= b.addr + b.size)
        };
        let at = match mode {
            2 => {
                let a = (addr & 0x1F_FFFF) / MEM_UNIT * MEM_UNIT;
                fits(&self.k, a).then_some(a)
            }
            1 => {
                let mut cands: Vec<u32> = self.k.blocks.iter().map(|b| b.addr).collect();
                cands.push(HEAP_END);
                cands.sort_unstable_by(|a, b| b.cmp(a));
                cands
                    .into_iter()
                    .filter_map(|e| e.checked_sub(size))
                    .find(|&a| fits(&self.k, a))
            }
            _ => {
                let mut cands: Vec<u32> = self.k.blocks.iter().map(|b| b.addr + b.size).collect();
                cands.push(HEAP_BASE);
                cands.sort_unstable();
                cands.into_iter().find(|&a| fits(&self.k, a))
            }
        };
        if self.trace {
            let (free, max) = (self.free_total(), self.free_max());
            eprintln!("iopk alloc {size:#x} mode {mode} -> {:#x}, {free:#x} free in all, {max:#x} in one", at.unwrap_or(0));
        }
        let Some(a) = at else { return 0 };
        let i = self.k.blocks.partition_point(|b| b.addr < a);
        self.k.blocks.insert(i, Block { addr: a, size });
        a
    }

    pub fn free(&mut self, addr: u32) -> i32 {
        let a = addr & 0x1F_FFFF;
        if self.trace {
            eprintln!("iopk free {a:#x}");
        }
        match self.k.blocks.iter().position(|b| b.addr == a) {
            Some(i) => {
                self.k.blocks.remove(i);
                KE_OK
            }
            None => -426,
        }
    }

    pub fn free_total(&self) -> u32 {
        let used: u32 = self.k.blocks.iter().map(|b| b.size).sum();
        HEAP_END - HEAP_BASE - used
    }

    pub fn free_max(&self) -> u32 {
        let mut last = HEAP_BASE;
        let mut best = 0;
        for b in &self.k.blocks {
            best = best.max(b.addr.saturating_sub(last));
            last = b.addr + b.size;
        }
        best.max(HEAP_END - last)
    }

    /// Start of the block around this address, with the top bit set if it is free.
    pub fn block_top(&self, addr: u32) -> u32 {
        let a = addr & 0x1F_FFFF;
        let block = self.k.blocks.iter().find(|b| (b.addr..b.addr + b.size).contains(&a));
        block.map_or(a | 0x8000_0000, |b| b.addr)
    }

    /// Size of the block that starts here.
    pub fn block_size(&self, addr: u32) -> u32 {
        let a = addr & 0x1F_FFFF;
        self.k.blocks.iter().find(|b| b.addr == a).map_or(0, |b| b.size)
    }

    // ---- ids / events -------------------------------------------------------

    pub(crate) fn new_id(&mut self) -> u32 {
        let id = self.k.next_id;
        self.k.next_id = self.k.next_id.wrapping_add(1).max(1);
        id
    }

    pub(crate) fn add_event(&mut self, due: u64, kind: u32, id: u32, words: Vec<u32>) {
        self.k.seq += 1;
        let seq = self.k.seq;
        self.next_due = self.next_due.min(due);
        self.k.events.push(Event {
            due,
            seq,
            kind,
            id,
            words,
        });
    }

    #[inline]
    fn next_event_due(&self) -> u64 { self.next_due }

    fn refresh_deadline(&mut self) {
        self.next_due = self.k.events.iter().map(|e| e.due).min().unwrap_or(u64::MAX);
    }

    // ---- threads / scheduling ----------------------------------------------

    pub(crate) fn thread_ix(&self, id: u32) -> Option<usize> {
        self.k.threads.iter().position(|t| t.id == id)
    }

    pub(crate) fn cur_ix(&self) -> Option<usize> {
        self.k.current.and_then(|id| self.thread_ix(id))
    }

    pub(crate) fn in_intr(&self) -> bool {
        self.k.frame.is_some()
    }

    fn take_ctx(&mut self) -> Ctx {
        let c = &mut self.iop.cpu;
        if c.load_reg != 0 {
            c.gpr[c.load_reg as usize] = c.load_val;
            c.load_reg = 0;
        }
        Ctx {
            gpr: c.gpr,
            hi: c.hi,
            lo: c.lo,
            pc: c.pc,
            next_pc: c.next_pc,
            in_delay: c.in_delay,
            sr: c.cop0[COP0_SR],
        }
    }

    fn put_ctx(&mut self, x: &Ctx) {
        let c = &mut self.iop.cpu;
        c.gpr = x.gpr;
        c.gpr[0] = 0;
        c.hi = x.hi;
        c.lo = x.lo;
        c.pc = x.pc;
        c.next_pc = x.next_pc;
        c.in_delay = x.in_delay;
        c.load_reg = 0;
        c.cop0[COP0_SR] = x.sr;
    }

    pub(crate) fn make_ready(&mut self, i: usize) {
        self.k.ready_seq += 1;
        let t = &mut self.k.threads[i];
        t.status = THS_READY;
        t.wait = Wait::None;
        t.seq = self.k.ready_seq;
    }

    /// The best ready thread (lowest priority number, then FIFO).
    fn pick(&self) -> Option<usize> {
        self.k
            .threads
            .iter()
            .enumerate()
            .filter(|(_, t)| t.status == THS_READY)
            .min_by_key(|(_, t)| (t.prio, t.seq))
            .map(|(i, _)| i)
    }

    fn load_thread(&mut self, i: usize) {
        let x = self.k.threads[i].ctx.clone();
        self.put_ctx(&x);
        self.k.threads[i].status = THS_RUN;
        self.k.current = Some(self.k.threads[i].id);
    }

    /// Picks who runs after a change (outside interrupt handlers).
    pub(crate) fn resched(&mut self) {
        if self.in_intr() {
            return;
        }
        let cur = self.cur_ix();
        let running = cur.filter(|&c| self.k.threads[c].status == THS_RUN);
        if let Some(c) = running
            && self.k.dispatch_off
        {
            let _ = c;
            return;
        }
        let best = self.pick();
        match (running, best) {
            (Some(c), Some(b)) => {
                if self.k.threads[b].prio < self.k.threads[c].prio {
                    let x = self.take_ctx();
                    self.k.front_seq -= 1;
                    let t = &mut self.k.threads[c];
                    t.ctx = x;
                    t.status = THS_READY;
                    t.seq = self.k.front_seq;
                    self.load_thread(b);
                }
            }
            (Some(_), None) => {}
            (None, Some(b)) => self.load_thread(b),
            (None, None) => {
                self.k.current = None;
                self.iop.cpu.jump_to(TRAP_THREAD_EXIT);
            }
        }
    }

    /// The current thread waits (its context resumes at the call's return
    /// address with v0 = the wake value).
    pub(crate) fn block(&mut self, w: Wait) {
        let Some(c) = self.cur_ix() else { return };
        let x = self.take_ctx();
        let t = &mut self.k.threads[c];
        t.ctx = x;
        t.status = THS_WAIT;
        t.wait = w;
        self.resched();
    }

    /// Ends a wait with `v0`.
    pub(crate) fn wake(&mut self, i: usize, v0: u32) {
        let t = &mut self.k.threads[i];
        t.ctx.gpr[2] = v0;
        if t.status == THS_WAIT | THS_SUSPEND {
            t.status = THS_SUSPEND;
            t.wait = Wait::None;
        } else {
            self.make_ready(i);
        }
        self.resched();
    }

    pub(crate) fn waiting(&self, pred: impl Fn(&Wait) -> bool) -> Vec<usize> {
        let mut v: Vec<usize> = self
            .k
            .threads
            .iter()
            .enumerate()
            .filter(|(_, t)| t.status & THS_WAIT != 0 && pred(&t.wait))
            .map(|(i, _)| i)
            .collect();
        v.sort_by_key(|&i| self.k.threads[i].seq);
        v
    }

    /// Creates a thread (DORMANT); returns its id.
    pub(crate) fn create_thread(
        &mut self,
        attr: u32,
        option: u32,
        entry: u32,
        stack_size: u32,
        prio: u32,
        gp: u32,
    ) -> Result<u32, i32> {
        if !(1..=126).contains(&prio) {
            return Err(KE_ILLEGAL_PRIORITY);
        }
        if entry & 3 != 0 {
            return Err(KE_ILLEGAL_ENTRY);
        }
        if stack_size < MIN_STACK {
            return Err(KE_ILLEGAL_STACKSIZE);
        }
        // Stack initialization flags are consumed below, before module arguments.
        if attr & !(0x0300_0008 | TH_NO_FILLSTACK | TH_CLEAR_STACK) != 0 {
            return Err(KE_ILLEGAL_ATTR);
        }
        let ss = stack_size.max(0x200).saturating_add(15) / 16 * 16;
        let stack = self.alloc(1, ss, 0);
        if stack == 0 {
            return Err(KE_NO_MEMORY);
        }
        // Fill only the requested stack, before the loader installs argv.
        // Assume an all-ones watermark for normal stacks. A fresh stack
        // backed by zeroed RAM can make a driver's first run fail.
        let bytes = &mut self.iop.hw.ram[stack as usize..(stack + ss) as usize];
        if attr & TH_CLEAR_STACK != 0 {
            bytes.fill(0);
        } else if attr & TH_NO_FILLSTACK == 0 {
            bytes.fill(0xFF);
        }
        let id = self.new_id();
        self.k.threads.push(Thread {
            id,
            attr,
            option,
            entry,
            stack,
            stack_size: ss,
            gp,
            init_prio: prio,
            // A dormant IOP thread has no current scheduling priority yet;
            // StartThread installs init_prio when it enters the ready queue.
            prio: 0,
            status: THS_DORMANT,
            ..Default::default()
        });
        Ok(id)
    }

    /// StartThread: the thread's context at its entry.
    pub(crate) fn start_thread(&mut self, i: usize, a0: u32, a1: u32) {
        let t = &mut self.k.threads[i];
        let mut x = Ctx {
            pc: t.entry,
            next_pc: t.entry.wrapping_add(4),
            sr: SR_IEC,
            ..Default::default()
        };
        x.gpr[4] = a0;
        x.gpr[5] = a1;
        x.gpr[28] = t.gp;
        x.gpr[29] = (t.stack + t.stack_size - 16) & !15;
        x.gpr[30] = x.gpr[29];
        x.gpr[31] = TRAP_THREAD_EXIT;
        t.ctx = x;
        t.prio = t.init_prio;
        t.wakeups = 0;
        t.frames.clear();
        self.make_ready(i);
    }

    /// A thread starts by loading its registers from a context right below
    /// its stack pointer, which stays there: the frames of its first
    /// functions lie on zeroes and these values, not on the fill pattern.
    /// FMOD's thread (Cold Fear) takes a variable from there that it never
    /// set and needs it to be zero.
    pub(crate) fn lay_context(&mut self, i: usize) {
        let x = &self.k.threads[i].ctx;
        let g = x.gpr;
        let pc = x.pc;
        let at = g[29] - CONTEXT_SIZE;
        for o in (0..CONTEXT_SIZE).step_by(4) { self.w32(at + o, 0); }
        // Its kind of save, A0 and A1, GP, SP, FP and RA, Status and PC.
        for (o, v) in [(0, !1), (0x10, g[4]), (0x14, g[5]), (0x70, g[28]), (0x74, g[29]),
            (0x78, g[30]), (0x7C, g[31]), (0x88, 0x404), (0x8C, pc)] {
            self.w32(at + o, v);
        }
    }

    /// The current thread ends (ExitThread / return from its entry).
    pub(crate) fn exit_current(&mut self, delete: bool) {
        let Some(c) = self.cur_ix() else { return };
        let t = &mut self.k.threads[c];
        t.status = THS_DORMANT;
        t.wait = Wait::None;
        t.frames.clear();
        let del = delete || t.delete_on_exit;
        let modstart = t.modstart;
        if del {
            let stack = t.stack;
            self.k.threads.remove(c);
            self.free(stack);
        }
        let _ = modstart;
        self.k.current = None;
        self.resched();
    }

    // ---- interrupts -----------------------------------------------------------

    fn ints_enabled(&self) -> bool {
        self.k.current.is_none() || self.iop.cpu.cop0[COP0_SR] & SR_IEC != 0
    }

    /// Runs `calls` as interrupt handlers (nothing when empty).
    pub(crate) fn enter_intr(&mut self, calls: Vec<HCall>) {
        if calls.is_empty() {
            return;
        }
        if let Some(f) = self.k.frame.as_mut() {
            f.calls.extend(calls);
            return;
        }
        if let Some(c) = self.cur_ix()
            && self.k.threads[c].status == THS_RUN
        {
            let x = self.take_ctx();
            self.k.threads[c].ctx = x;
        }
        self.k.frame = Some(IntrFrame {
            calls: calls.into(),
            cur: None,
        });
        self.next_hcall();
    }

    fn next_hcall(&mut self) {
        let Some(f) = self.k.frame.as_mut() else {
            return;
        };
        match f.calls.pop_front() {
            Some(h) => {
                f.cur = Some(h.clone());
                let c = &mut self.iop.cpu;
                c.load_reg = 0;
                c.gpr[4] = h.a0;
                c.gpr[5] = h.a1;
                c.gpr[6] = h.a2;
                c.gpr[28] = h.gp;
                c.gpr[29] = INTR_STACK;
                c.gpr[31] = TRAP_INTR_RET;
                c.cop0[COP0_SR] &= !SR_IEC;
                c.jump_to(h.func);
            }
            None => self.exit_intr(),
        }
    }

    fn exit_intr(&mut self) {
        self.k.frame = None;
        let cur = self
            .cur_ix()
            .filter(|&c| self.k.threads[c].status == THS_RUN);
        match cur {
            Some(c) => {
                let best = self.pick();
                if !self.k.dispatch_off
                    && let Some(b) = best
                    && self.k.threads[b].prio < self.k.threads[c].prio
                {
                    self.k.front_seq -= 1;
                    let t = &mut self.k.threads[c];
                    t.status = THS_READY;
                    t.seq = self.k.front_seq;
                    self.load_thread(b);
                } else {
                    self.load_thread(c);
                }
            }
            None => {
                self.k.current = None;
                self.resched();
            }
        }
    }

    /// A handler returned (v0 = its result).
    fn hcall_returned(&mut self) {
        let v0 = self.iop.cpu.gpr[2];
        let done = self.k.frame.as_mut().and_then(|f| f.cur.take());
        if let Some(h) = done
            && h.kind == 1
        {
            // Alarm: a non-zero result re-arms it that many clocks later.
            if v0 != 0 {
                let due = self.now() + v0 as u64;
                self.add_event(due, EV_ALARM, h.tag, Vec::new());
            } else {
                self.k.alarms.retain(|a| a.id != h.tag);
            }
        }
        self.next_hcall();
    }

    /// Pending interrupt lines -> handler calls (lines acknowledged).
    fn dispatch_lines(&mut self) {
        let hw = &mut self.iop.hw;
        let pend = hw.intc.stat & hw.intc.mask;
        if pend == 0 {
            return;
        }
        hw.intc.stat &= !pend;
        let mut calls = Vec::new();
        for line in 0..32u32 {
            if pend & (1 << line) == 0 {
                continue;
            }
            if line == crate::iop_bus::IOP_INT_DMA {
                self.dma_lines(&mut calls);
            }
            if let Some(h) = self.k.intr[line as usize].clone() {
                calls.push(HCall {
                    func: h.func,
                    a0: h.arg,
                    gp: h.gp,
                    ..Default::default()
                });
            }
            match line {
                crate::iop_bus::IOP_INT_VBLANK | crate::iop_bus::IOP_INT_EVBLANK => {
                    let start = line == crate::iop_bus::IOP_INT_VBLANK;
                    for i in self.waiting(|w| *w == Wait::Vblank(start)) {
                        self.wake(i, 0);
                    }
                    let mut hs: Vec<VbHandler> = self
                        .k
                        .vblank
                        .iter()
                        .filter(|h| (h.edge == 0) == start)
                        .cloned()
                        .collect();
                    hs.sort_by_key(|h| h.prio);
                    calls.extend(hs.into_iter().map(|h| HCall {
                        func: h.func,
                        a0: h.arg,
                        gp: h.gp,
                        ..Default::default()
                    }));
                }
                crate::iop_bus::IOP_INT_SPU2 => self.sd_irq(&mut calls),
                _ => {}
            }
        }
        self.enter_intr(calls);
    }

    /// DMA channel interrupts: flags in DICR / DICR2 to the handlers of
    /// the channels' intrman numbers ([`dma_intr_line`]).
    fn dma_lines(&mut self, calls: &mut Vec<HCall>) {
        let d = &mut self.iop.hw.dma;
        let f1 = (d.dicr >> 24) & 0x7F;
        let f2 = (d.dicr2 >> 24) & 0x3F;
        d.dicr &= !(f1 << 24);
        d.dicr2 &= !(f2 << 24);
        let flags = f1 | f2 << 7;
        for ch in 0..13u32 {
            if flags & (1 << ch) != 0
                && let Some(h) = self.k.intr[dma_intr_line(ch) as usize].clone()
            {
                calls.push(HCall {
                    func: h.func,
                    a0: h.arg,
                    gp: h.gp,
                    ..Default::default()
                });
            }
        }
    }

    /// Due timed events.
    fn run_events(&mut self, ctx: &mut IopCtx) {
        let now = self.now();
        if self.next_event_due() > now {
            return;
        }
        let mut due: Vec<Event> = Vec::new();
        self.k.events.retain(|e| {
            if e.due <= now {
                due.push(e.clone());
                false
            } else {
                true
            }
        });
        self.refresh_deadline();
        due.sort_by_key(|e| (e.due, e.seq));
        let mut calls = Vec::new();
        for e in due {
            match e.kind {
                EV_WAKE => {
                    if let Some(i) = self.thread_ix(e.id)
                        && self.k.threads[i].wait == Wait::Delay
                    {
                        self.wake(i, 0);
                    }
                }
                EV_ALARM => {
                    if let Some(a) = self.k.alarms.iter().find(|a| a.id == e.id) {
                        calls.push(HCall {
                            func: a.func,
                            a0: a.arg,
                            gp: a.gp,
                            kind: 1,
                            tag: a.id,
                            ..Default::default()
                        });
                    }
                }
                EV_TX => {
                    self.k.tx_total += e.words.len() as u64;
                    self.k.tx.extend(e.words);
                }
                EV_REBOOT => {
                    ctx.sif.smcom = CMD_BUF;
                    ctx.sif.smflg |= crate::iop_hle::SIF_STAT_SIFINIT
                        | crate::iop_hle::SIF_STAT_CMDINIT
                        | crate::iop_hle::SIF_STAT_BOOTEND;
                    self.k.reboot_at = None;
                }
                _ => {}
            }
        }
        self.enter_intr(calls);
    }

    // ---- the run loop -----------------------------------------------------------

    /// Services a trap address; false when `pc` is not one.
    fn trap(&mut self, ctx: &mut IopCtx) -> bool {
        let mut pc = self.iop.cpu.pc & 0x1FFF_FFFF;
        if self.iop.cpu.in_delay {
            return false;
        }
        let mut return_pc = None;
        if pc >= TRAP_END {
            // A linked HLE import replaces JR RA with J to a trap. If the
            // caller loaded RA in its delay slot, the original JR would
            // sample the link before the load lands. Preserve that return
            // PC while letting the load update the guest register.
            if self.iop.cpu.load_reg != 31 || pc & 3 != 0 || pc >= self.iop.hw.ram.len() as u32
                || self.iop.hw.intc.pending()
            {
                return false;
            }
            let jump = self.r32(pc);
            let target = (jump & 0x03FF_FFFF) << 2;
            if jump >> 26 != 2 || !(TRAP_BASE..UNRES_BASE).contains(&target)
                || self.r32(pc + 4) >> 16 != 0x2400
            {
                return false;
            }
            return_pc = Some(self.iop.cpu.gpr[31]);
            pc = target;
            self.iop.cpu.cycles += 2 * aruanps2_iop::BASE_CYCLES as u64;
        }
        {
            let c = &mut self.iop.cpu;
            if c.load_reg != 0 {
                c.gpr[c.load_reg as usize] = c.load_val;
                c.load_reg = 0;
            }
        }
        self.iop.cpu.cycles += CALL_CYCLES;
        match pc {
            EXC_VECTOR => self.exception(),
            TRAP_THREAD_EXIT => {
                if self.k.current.is_some() {
                    self.exit_current(false);
                } else {
                    // Idle: nothing runs (the loop skips time).
                    self.iop.cpu.jump_to(TRAP_THREAD_EXIT);
                }
            }
            TRAP_INTR_RET => self.hcall_returned(),
            TRAP_FRAME_RET => self.frame_returned(ctx),
            TRAP_MODSTART_RET => self.modstart_returned(ctx),
            p if p >= UNRES_BASE => self.call_unresolved((p - UNRES_BASE) / 4, ctx),
            p if p >= TRAP_BASE => {
                let lib = ((p - TRAP_BASE) / TRAP_LIB_STRIDE) as usize;
                let fno = (p - TRAP_BASE) % TRAP_LIB_STRIDE / 4;
                self.k.calls += 1;
                let ra = return_pc.unwrap_or(self.iop.cpu.gpr[31]);
                self.iop.cpu.jump_to(ra);
                self.call(lib, fno, ctx);
            }
            _ => {
                let s = format!("IOP jumped into kernel memory at {pc:08X}");
                self.fault(s);
            }
        }
        true
    }

    /// An exception the CPU took (syscall, break, address / bus errors):
    /// the faulting thread is stopped with a report line.
    fn exception(&mut self) {
        let c = &self.iop.cpu;
        let cause = c.cop0[aruanps2_iop::COP0_CAUSE];
        let epc = c.cop0[aruanps2_iop::COP0_EPC];
        let code = (cause >> 2) & 31;
        let s = format!(
            "IOP exception {code} at {epc:08X} (BadVAddr {:08X}, ra {:08X})",
            c.cop0[aruanps2_iop::COP0_BADVADDR],
            c.gpr[31]
        );
        self.fault(s);
    }

    fn fault(&mut self, s: String) {
        self.note(s.clone());
        if self.k.halted.is_none() {
            self.k.halted = Some(s);
        }
        if self.in_intr() {
            self.k.frame = None;
            self.k.current = None;
            self.resched();
            return;
        }
        if self.k.current.is_some() {
            self.exit_current(false);
        } else {
            self.iop.cpu.jump_to(TRAP_THREAD_EXIT);
        }
    }

    /// The machine-visible clock of the idle IOP advances to `t`.
    // Native RAM/register blocks cannot enqueue events or change the
    // running thread. Share the deadline until a trap or device access.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn run_native_chain(&mut self, until: u64, ctx: &mut IopCtx) -> bool {
        let due = self.next_event_due();
        let limit = until.min(due);
        if !self.iop.block(limit, ctx) { return false; }
        while self.iop.cpu.cycles < limit
            && (self.iop.cpu.pc & 0x1fff_ffff) >= TRAP_END
            && self.iop.block(limit, ctx)
        {}
        if self.iop.cpu.cycles >= due { self.run_events(ctx); }
        true
    }

    fn idle_until(&mut self, t: u64) {
        if t > self.iop.cpu.cycles {
            self.iop.cpu.cycles = t;
        }
    }

    /// An idle kernel must wake when a manual SPU2 DMA finishes.
    fn spu_dma_limit(&self, t: u64) -> u64 {
        match self.iop.hw.next_spu_dma_due() {
            Some(due) if due > self.iop.cpu.cycles => t.min(due),
            Some(_) => self.iop.cpu.cycles,
            None => t,
        }
    }

    fn idle(&self) -> bool {
        self.k.current.is_none() && !self.in_intr()
    }

    pub fn report_text(&self) -> String {
        let mut s = String::from("IOP kernel (built-in, game modules on the IOP CPU)\n");
        let c = &self.iop.cpu;
        s += &format!(
            "IOP pc {:08X} cycles {} current thread {:?} in handler {}\n",
            c.pc,
            c.cycles,
            self.k.current,
            self.in_intr()
        );
        if let Some(h) = &self.k.halted {
            s += &format!("IOP HALTED: {h}\n");
        }
        s += &format!(
            "IOP modules: {}\n",
            self.k
                .modules
                .iter()
                .map(|m| format!("{}{}", m.name, if m.builtin { "*" } else { "" }))
                .collect::<Vec<_>>()
                .join(", ")
        );
        if !self.k.reboots.is_empty() {
            s += &format!("IOP resets: {:?}\n", self.k.reboots);
        }
        s += &format!(
            "IOP libraries from modules: {}\n",
            self.k
                .libs
                .iter()
                .map(|l| l.name.clone())
                .collect::<Vec<_>>()
                .join(", ")
        );
        s += &format!(
            "IOP RPC servers: {}\n",
            self.k
                .servers
                .iter()
                .map(|v| format!("{:08X}", v.sid))
                .collect::<Vec<_>>()
                .join(" ")
        );
        for t in &self.k.threads {
            s += &format!(
                "IOP thread {} prio {} status {:#x} wait {:?} pc {:08X} entry {:08X}\n",
                t.id, t.prio, t.status, t.wait, t.ctx.pc, t.entry
            );
        }
        s += &format!(
            "IOP memory free {} KiB (largest {} KiB), {} calls, cd reads {}\n",
            self.free_total() / 1024,
            self.free_max() / 1024,
            self.k.calls,
            self.k.cd.reads
        );
        if let Some(job) = self.k.cd.jobs.front() {
            s += &format!("IOP disc request at {} sectors {}/{} sent {} bytes, active {:?}\n",
                job.lbn, job.done, job.sectors, job.sent, self.k.cd.read);
        }
        if !self.missing.is_empty() {
            s += "IOP unimplemented calls: ";
            for ((l, f), n) in &self.missing {
                s += &format!("{l}#{f} x{n}  ");
            }
            s += "\n";
        }
        for l in &self.log {
            s += &format!("  iopk: {l}\n");
        }
        s
    }
}

impl IopKernel {
    // The kernel must wake for its own work even when no hardware IRQ is due.
    #[cfg(target_arch="x86_64")]
    #[inline]
    fn sleeping(&self) -> bool {
        self.idle() && !self.k.pad_due && self.k.tx.is_empty()
            && self.k.cd.read.is_none() && self.k.sd.block.iter().all(Option::is_none)
    }
}

impl IopSide for IopKernel {
    fn take_stdout(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.stdout)
    }
    fn mount_host_file(&mut self, path: &str, bytes: Vec<u8>) -> Result<(), String> {
        let path = path.trim().to_ascii_lowercase();
        if !path.starts_with("host:") {
            return Err(format!("host file path must start with `host:`: {path}"));
        }
        self.host_files.insert(path, bytes);
        Ok(())
    }
    fn run_iop_module(&mut self, bytes: &[u8], path: &str, args: &[u8]) -> Result<(), String> {
        self.load_and_start_for_runner(bytes, path, args)
            .map_err(|e| format!("{path}: IOP module load/start error {e}"))
    }
    #[cfg(feature="observe")]
    fn observed_pc(&self) -> Option<u32> { Some(self.iop.cpu.pc) }
    #[cfg(target_arch="x86_64")]
    fn idle_cycles(&self) -> u64 {
        // Kernel events run *before* device retirement. Preserve their last
        // preceding service point even when the EE crosses multiple slices.
        if !self.sleeping() { return 0; }
        let cycles = self.next_due.saturating_sub(self.iop.cpu.cycles);
        self.iop.hardware_idle_cycles().min(cycles.saturating_sub(16))
    }

    #[cfg(target_arch="x86_64")]
    fn run_scheduled(&mut self, until: u64, ctx: &mut IopCtx) {
        if until > self.iop.cpu.cycles && until < self.next_due && self.sleeping()
            && !ctx.sif.sbus_to_iop && ctx.sif.fifo1.is_empty() && ctx.sif.fifo0.is_empty()
            && let Some(cd) = ctx.cdvd.as_deref_mut()
            && cd.quiescent() && self.iop.defer_clocks(until, cd)
        {
            self.iop.cpu.cycles = until;
            return;
        }
        self.iop.flush_clocks();
        self.run(until, ctx);
    }

    #[cfg(target_arch="x86_64")]
    fn flush_scheduled(&mut self) { self.iop.flush_clocks(); }

    fn fifo_signalling(&self) -> bool { true }

    fn run(&mut self, until: u64, ctx: &mut IopCtx) {
        if std::mem::take(&mut ctx.sif.sbus_to_iop) {
            self.iop.hw.intc.raise(crate::iop_bus::IOP_INT_SBUS);
        }
        if !ctx.sif.fifo1.is_empty() { self.sif_receive(ctx); }
        let start = self.iop.cpu.cycles;
        if self.next_due <= start { self.run_events(ctx); }
        // A sleeping CPU cannot change the hardware until an interrupt
        // or a kernel deadline. Keep the same device retirement time.
        if self.idle() && until < self.next_due && !self.iop.hw.intc.pending() {
            self.idle_until(self.spu_dma_limit(until));
        }
        // A channel that waits for the drive or for room in a SIF queue can
        // only go on after this slice: the EE and the device clocks stand
        // still inside it. It must not keep the CPU off its native blocks.
        let mut stalled = false;
        if self.iop.cpu.cycles < until && self.iop.hw.dma_busy() {
            self.iop.hw.now = self.iop.cpu.cycles;
            stalled = self.iop.hw.dma_park(ctx);
        }
        while self.iop.cpu.cycles < until {
            self.iop.hw.now = self.iop.cpu.cycles;
            if self.iop.hw.spu_dma_ready() {
                stalled = self.iop.hw.dma_park(ctx);
            }
            if self.idle() {
                let t = self.spu_dma_limit(until.min(self.next_event_due()));
                if !self.iop.hw.intc.pending() {
                    self.idle_until(t);
                }
            } else if self.trap(ctx) {
                // serviced
            } else {
                #[cfg(target_arch = "x86_64")]
                if self.run_native_chain(until, ctx) {
                    continue;
                }
                self.iop.hw.now = self.iop.cpu.cycles;
                observe!(IopPc {pc:self.iop.cpu.pc, cycle:self.iop.cpu.cycles});
                self.iop.cpu.step(&mut IopView {
                    hw: &mut self.iop.hw,
                    ctx,
                });
                self.iop.hw.now = self.iop.cpu.cycles;
            }
            if self.iop.hw.dma_busy() || self.iop.hw.spu_dma_ready() || !ctx.sif.fifo1.is_empty() {
                stalled = self.iop.hw.dma_park(ctx);
            }
            if !self.in_intr() && self.ints_enabled() && self.iop.hw.intc.pending() {
                self.dispatch_lines();
            }
            if self.iop.cpu.cycles >= self.next_event_due() {
                self.run_events(ctx);
            }
        }
        if stalled { self.iop.hw.dma_unpark(); }
        let ran = self.iop.cpu.cycles - start;
        self.iop.hw.timers_advance(ran);
        self.iop.hw.devices_advance(self.iop.cpu.cycles, ran, ctx);
        self.iop.hw.dma_run(ctx);
        if self.k.cd.read.is_some() { self.cd_poll(ctx); }
        if self.k.sd.block.iter().any(Option::is_some) { self.sd_feed(); }
        if std::mem::take(&mut self.k.pad_due) {
            self.pad_update(ctx);
        }
        if !self.k.tx.is_empty() { self.sif_flush(ctx); }
    }

    fn cycles(&self) -> u64 {
        self.iop.cpu.cycles
    }

    fn vblank(&mut self, start: bool) {
        self.iop.hw.intc.raise(if start {
            crate::iop_bus::IOP_INT_VBLANK
        } else {
            crate::iop_bus::IOP_INT_EVBLANK
        });
        if start {
            self.k.pad_due = true;
        }
    }

    fn hblank(&mut self) {
        self.iop.hw.timers_hblank();
    }

    fn save(&self, w: &mut Writer) {
        w.u32(STATE_MAGIC);
        w.u32(STATE_VERSION);
        self.iop.cpu.save(w);
        self.iop.hw.save(w);
        self.k.put(w);
        self.card_service.put(w);
        self.card_known.put(w);
        w.u32(self.strtok_cursor);
    }

    fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        let magic = r.u32()?;
        if magic != STATE_MAGIC {
            if magic == 0x3150_4F49 {
                return Err("savestate has a real IOP CPU state; boot with a BIOS".into());
            }
            return Err("savestate has no built-in IOP kernel state".into());
        }
        let version = r.u32()?;
        if !matches!(version, 2..=STATE_VERSION) {
            return Err("IOP kernel state of another version".into());
        }
        let mut n = IopKernel::new();
        n.iop.cpu.load(r)?;
        // Persistent media belongs to the live session. Restore only the
        // serial cursor and file handles, never roll the image back.
        n.iop.hw.sio2.cards = std::mem::take(&mut self.iop.hw.sio2.cards);
        n.iop.hw.load_timed(r, version >= 5)?;
        n.k = Ks::get(r)?;
        if version >= 3 { n.card_service = card_rpc::Service::get(r)?; }
        if version >= 4 { n.card_known = <[bool; 2]>::get(r)?; }
        if version >= 6 { n.strtok_cursor = r.u32()?; }
        n.refresh_deadline();
        n.trace = self.trace;
        n.tty = self.tty;
        *self = n;
        Ok(())
    }

    fn clone_box(&self) -> Box<dyn IopSide> {
        Box::new(self.clone())
    }

    fn report(&self) -> String {
        self.report_text()
    }

    fn as_real(&mut self) -> Option<&mut RealIop> {
        Some(&mut self.iop)
    }
}
