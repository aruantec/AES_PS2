//! The IOP side of the machine: its physical address map, interrupt
//! controller, DMA (incl. the SIF0 / SIF1 channels), timers, and the
//! [`IopSide`] hook that lets an RPC-level HLE replace the IOP CPU.
//!
//! IOP map (physical):
//!
//! | range                     | what                                      |
//! |---------------------------|-------------------------------------------|
//! | 0x0000_0000-0x007F_FFFF   | 2 MiB IOP RAM (mirrored, assumption)      |
//! | 0x1D00_0000-0x1D00_007F   | SIF registers (shared with the EE)        |
//! | 0x1F40_2000-0x1F40_20FF   | CDVD (stub, open item)                    |
//! | 0x1F80_0000-0x1F80_03FF   | 1 KiB scratchpad                          |
//! | 0x1F80_1070 / 74 / 78     | I_STAT / I_MASK / I_CTRL                  |
//! | 0x1F80_1080-0x1F80_10FF   | DMA ch0-6, DPCR, DICR                     |
//! | 0x1F80_1100-0x1F80_112F   | timers 0-2 (16-bit)                       |
//! | 0x1F80_1480-0x1F80_14AF   | timers 3-5 (32-bit)                       |
//! | 0x1F80_1500-0x1F80_157F   | DMA ch7-12, DPCR2, DICR2                  |
//! | 0x1F80_1600-0x1F80_16FF   | USB (stub, open item)                     |
//! | 0x1F80_8200-0x1F80_82FF   | SIO2 (stub, open item)                    |
//! | 0x1F90_0000-0x1F90_07FF   | SPU2 (stub, open item)                    |
//! | 0x1FC0_0000-0x1FFF_FFFF   | boot ROM (the EE's image)                 |
//!
//! DMA channel numbers: 2 SIF2, 3 CDVD, 4 / 7 SPU2 cores, 9 SIF0, 10
//! SIF1, 11 / 12 SIO2 in / out. Only SIF0 / SIF1 move data; any other
//! channel completes at once when started (assumption, open item).

use std::collections::BTreeMap;

use aruan_snap::{Reader, Writer};
use aruanps2_iop::{Iop, IopBus};

use crate::bios::{Side, Traffic};
use crate::cdvd::Cdvd;
use crate::disc::Disc;
use crate::pad::Pad;
use crate::sif::{self, Sif};
use crate::sio2::Sio2;
use crate::spu2::Spu2;

pub const IOP_RAM_SIZE: usize = 2 << 20;
/// Assumption: IOP RAM decodes 0x0000_0000-0x007F_FFFF (four mirrors).
pub const IOP_RAM_WINDOW: u32 = 0x0080_0000;
pub const IOP_SPAD: u32 = 0x1F80_0000;
pub const IOP_I_STAT: u32 = 0x1F80_1070;
pub const IOP_I_MASK: u32 = 0x1F80_1074;
pub const IOP_I_CTRL: u32 = 0x1F80_1078;
pub const IOP_DPCR: u32 = 0x1F80_10F0;
pub const IOP_DICR: u32 = 0x1F80_10F4;
pub const IOP_DPCR2: u32 = 0x1F80_1570;
pub const IOP_DICR2: u32 = 0x1F80_1574;

const IOP_OHCI_BASE: u32 = 0x1F80_1600;
const OHCI_HC_REVISION: u32 = IOP_OHCI_BASE;
const OHCI_HC_COMMAND_STATUS: u32 = IOP_OHCI_BASE + 0x08;
const OHCI_HCR: u32 = 1;
const OHCI_HCR_DELAY_CYCLES: u64 = 368;
const OHCI_RESET_DUE_LO: u32 = 0xFFFF_FF00;
const OHCI_RESET_DUE_HI: u32 = 0xFFFF_FF04;

/// IOP INTC lines.
pub const IOP_INT_VBLANK: u32 = 0;
pub const IOP_INT_SBUS: u32 = 1;
pub const IOP_INT_CDVD: u32 = 2;
pub const IOP_INT_DMA: u32 = 3;
pub const IOP_INT_RTC0: u32 = 4;
pub const IOP_INT_RTC1: u32 = 5;
pub const IOP_INT_RTC2: u32 = 6;
pub const IOP_INT_SIO0: u32 = 7;
pub const IOP_INT_SPU2: u32 = 9;
pub const IOP_INT_EVBLANK: u32 = 11;
pub const IOP_INT_RTC3: u32 = 14;
pub const IOP_INT_RTC4: u32 = 15;
pub const IOP_INT_RTC5: u32 = 16;
pub const IOP_INT_SIO2: u32 = 17;

/// Words of one SPU2 auto-DMA input block (256 left + 256 right samples).
pub const ADMA_BLOCK_WORDS: u32 = 256;
/// IOP cycles per 16-bit sample of a manual SPU2 DMA (PCSX2's rate).
pub const SPU_DMA_CYCLES_PER_HALF: u64 = 4;

pub const IOP_CH_SIF2: usize = 2;
pub const IOP_CH_CDVD: usize = 3;
pub const IOP_CH_SPU0: usize = 4;
pub const IOP_CH_SPU1: usize = 7;
pub const IOP_CH_SIO2_IN: usize = 11;
pub const IOP_CH_SIO2_OUT: usize = 12;
pub const IOP_CH_SIF0: usize = 9;
pub const IOP_CH_SIF1: usize = 10;
/// CHCR: transfer start / busy.
/// Channel registers of DMA channels 0-6 (MADR, BCR, CHCR at +0 / +4 /
/// +8, 0x10 per channel).
pub const IOP_DMA_BASE: u32 = 0x1F80_1080;
pub const IOP_CHCR_START: u32 = 1 << 24;
/// CHCR bit 8 in chain mode: the words after the tag go out first.
pub const IOP_CHCR_TAG_FIRST: u32 = 1 << 8;

/// The IOP-side SIF tag: word 0 IOP address (23:0) with IRQ (bit 30)
/// and END (bit 31), word 1 the data length in words. SIF0: read at
/// TADR; with CHCR bit 8 ([`IOP_CHCR_TAG_FIRST`]) words 2-3 hold the
/// EE destination-chain DMAtag that goes to the EE ahead of the data
/// (TADR advances 4 words, else 2). SIF1: words 0-1 of the quadword
/// the EE sends ahead of each block (the boot ROM's kernel sends it as
/// plain data, observed); words 2-3 are padding. Assumption: data is
/// padded to quadwords.
pub const SIF_TAG_WORDS: u32 = 4;
pub const SIF_TAG_END: u32 = 1 << 31;
pub const SIF_TAG_IRQ: u32 = 1 << 30;

pub const CDVD_BASE: u32 = 0x1F40_2000;
pub const CDVD_END: u32 = 0x1F40_20FF;
pub const SPU2_BASE: u32 = 0x1F90_0000;
pub const SPU2_END: u32 = 0x1F90_07FF;
pub const SIO2_BASE: u32 = crate::sio2::SIO2_BASE;
pub const SIO2_END: u32 = 0x1F80_82FF;

/// ROM1 / ROM2 word at `a`, if `a` is inside a present one.
fn ext_rom(ctx: &IopCtx, a: u32) -> Option<u32> {
    use crate::bios::{ROM1_BASE, ROM2_BASE};
    let (rom, base) = if (ROM2_BASE..ROM2_BASE + 0x40_0000).contains(&a) {
        (ctx.rom2, ROM2_BASE)
    } else if (ROM1_BASE..ROM2_BASE).contains(&a) {
        (ctx.rom1, ROM1_BASE)
    } else {
        return None;
    };
    let o = (a - base) as usize;
    rom.get(o..o + 4).map(rd32_slice)
}

/// Assumption: the IOP timers' external pixel clock (timer 0) runs at
/// 13.5 MHz = 375 / 1024 of the 36.864 MHz IOP clock.
pub const PIXEL_NUM: u64 = 375;
pub const PIXEL_DEN: u64 = 1024;

/// What the machine lends the IOP side while it runs.
pub struct IopCtx<'a> {
    /// Source of EE buffers sent through the virtual card service.
    pub ee_ram: &'a [u8],
    pub sif: &'a mut Sif,
    pub rom: &'a [u8],
    /// ROM1 (with the EROM inside) at 0x1E00_0000 and ROM2 at
    /// 0x1E40_0000; empty when absent.
    pub rom1: &'a [u8],
    pub rom2: &'a [u8],
    /// The CDVD drive (it lives with the EE side: the EE reads its
    /// registers too); `None` in tests without one.
    pub cdvd: Option<&'a mut Cdvd>,
    pub disc: Option<&'a mut Disc>,
    pub pads: &'a mut [Pad; 2],
}

/// The IOP half of the machine. [`RealIop`] runs the R3000A over the
/// emulated IOP hardware; an HLE implementation can answer the EE's SIF
/// traffic (RPC) itself instead.
pub trait IopSide: Send {
    /// Takes bytes written to guest stdout/stderr, when the HLE backend
    /// models those streams. Hardware-backed IOP implementations return no bytes.
    fn take_stdout(&mut self) -> Vec<u8> { Vec::new() }
    /// Mounts an in-memory file for the HLE `host:` device.
    fn mount_host_file(&mut self, _path: &str, _bytes: Vec<u8>) -> Result<(), String> {
        Err("host files are unavailable on this IOP backend".into())
    }
    /// Loads and starts one IOP module for a headless hardware test.
    fn run_iop_module(&mut self, _bytes: &[u8], _path: &str, _args: &[u8]) -> Result<(), String> {
        Err("direct IOP module startup is unavailable on this IOP backend".into())
    }
    #[cfg(feature="observe")]
    fn observed_pc(&self) -> Option<u32> { None }
    /// Runs until the IOP clock reaches `until` (IOP cycles, EE / 8).
    fn run(&mut self, until: u64, ctx: &mut IopCtx);
    /// Machine dispatch can batch local clocks on the firmware processor.
    /// Kernel-backed implementations must retain their own service hooks
    /// even when exposing an underlying processor for RAM access.
    #[cfg(target_arch="x86_64")]
    fn run_scheduled(&mut self,until:u64,ctx:&mut IopCtx) { self.run(until,ctx); }
    #[cfg(target_arch="x86_64")]
    fn flush_scheduled(&mut self) {}
    /// True only when the IOP can signal the EE through shared registers
    /// and SIF FIFOs alone, without asynchronously asserting SBUS.
    fn fifo_signalling(&self) -> bool { false }
    /// Cycles before a proven idle CPU could first observe a wakeup.
    #[cfg(target_arch="x86_64")]
    fn idle_cycles(&self) -> u64 { 0 }
    /// The IOP clock.
    fn cycles(&self) -> u64;
    /// Vertical blank start (`true`) / end (`false`).
    fn vblank(&mut self, start: bool);
    /// One H-BLANK (timers clocked by it).
    fn hblank(&mut self) {}
    fn save(&self, w: &mut Writer);
    fn load(&mut self, r: &mut Reader) -> Result<(), String>;
    /// Savestates from before manual SPU2 DMA timing. Default: same as [`Self::load`].
    fn load_legacy(&mut self, r: &mut Reader) -> Result<(), String> {
        self.load(r)
    }
    fn clone_box(&self) -> Box<dyn IopSide>;
    fn report(&self) -> String;
    /// The real IOP, when this side is one (BIOS mode, tracing).
    fn as_real(&mut self) -> Option<&mut RealIop> {
        None
    }
    /// Only a hardware DMA receiver can consume bursts between IOP ticks.
    /// Kernel implementations deliver RPCs on their own service schedule.
    fn sif1_receiving(&self) -> bool { false }
    /// Takes waiting SIF1 FIFO data into IOP memory so EE DMA can continue
    /// in the same pump. Hardware drains that FIFO with IOP DMA while the
    /// EE channel is still running.
    fn drain_sif1(&mut self, _ctx: &mut IopCtx) {}
}

// ---- interrupt controller -------------------------------------------

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IopIntc {
    pub stat: u32,
    pub mask: u32,
    pub ctrl: u32,
}

impl IopIntc {
    pub fn raise(&mut self, line: u32) {
        self.stat |= 1 << line;
    }
    pub fn pending(&self) -> bool {
        self.ctrl & 1 != 0 && self.stat & self.mask != 0
    }
}

// ---- timers ------------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IopTimer {
    pub count: u32,
    pub mode: u32,
    pub target: u32,
    frac: u64,
    fired: bool,
}

pub const TM_ZRET: u32 = 1 << 3;
pub const TM_IRQ_TARGET: u32 = 1 << 4;
pub const TM_IRQ_OVF: u32 = 1 << 5;
pub const TM_REPEAT: u32 = 1 << 6;
pub const TM_EXT: u32 = 1 << 8;
pub const TM_DIV8: u32 = 1 << 9;
pub const TM_NOREQ: u32 = 1 << 10;
pub const TM_TARGET: u32 = 1 << 11;
pub const TM_OVF: u32 = 1 << 12;

const TIMER_LINES: [u32; 6] = [
    IOP_INT_RTC0,
    IOP_INT_RTC1,
    IOP_INT_RTC2,
    IOP_INT_RTC3,
    IOP_INT_RTC4,
    IOP_INT_RTC5,
];

impl IopTimer {
    fn width_mask(n: usize) -> u64 {
        if n < 3 { 0xFFFF } else { 0xFFFF_FFFF }
    }

    /// IOP cycles per tick, or `None` when clocked by H-BLANK.
    /// Assumption: timers 4 / 5 take the prescaler in MODE 14:13 (1, 8,
    /// 16, 256); timer 2 divides by 8 with MODE bit 9.
    fn source(&self, n: usize) -> Option<(u64, u64)> {
        let ext = self.mode & TM_EXT != 0;
        match n {
            0 if ext => Some((PIXEL_DEN, PIXEL_NUM)),
            1 | 3 if ext => None,
            2 if self.mode & TM_DIV8 != 0 => Some((8, 1)),
            4 | 5 => Some(([1, 8, 16, 256][((self.mode >> 13) & 3) as usize], 1)),
            _ => Some((1, 1)),
        }
    }

    /// `ticks` counts; returns true when an interrupt fires.
    /// Assumption: IRQ is a pulse (MODE bit 10 drops to 0 and stays until
    /// MODE is read); without REPEAT only the first event interrupts.
    fn tick(&mut self, n: usize, mut ticks: u64) -> bool {
        let wm = Self::width_mask(n);
        let mut irq = false;
        while ticks > 0 {
            let c = self.count as u64 & wm;
            let t = self.target as u64 & wm;
            let to_t = if t > c { t - c } else { u64::MAX };
            let to_o = wm + 1 - c;
            let s = ticks.min(to_t).min(to_o);
            ticks -= s;
            let nc = c + s;
            if nc > wm {
                self.count = 0;
                self.mode |= TM_OVF;
                if self.mode & TM_IRQ_OVF != 0 {
                    irq |= self.fire();
                }
                continue;
            }
            self.count = nc as u32;
            if s == to_t {
                self.mode |= TM_TARGET;
                if self.mode & TM_IRQ_TARGET != 0 {
                    irq |= self.fire();
                }
                if self.mode & TM_ZRET != 0 {
                    self.count = 0;
                }
            }
        }
        irq
    }

    fn fire(&mut self) -> bool {
        if self.fired && self.mode & TM_REPEAT == 0 {
            return false;
        }
        self.fired = true;
        self.mode &= !TM_NOREQ;
        true
    }
}

// ---- DMA -----------------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IopDmaCh {
    pub madr: u32,
    pub bcr: u32,
    pub chcr: u32,
    pub tadr: u32,
    need_tag: bool,
    words_left: u32,
    end: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IopDma {
    pub ch: [IopDmaCh; 13],
    pub dpcr: u32,
    pub dicr: u32,
    pub dpcr2: u32,
    pub dicr2: u32,
    /// DMACEN / DMACINTEN and other control words at 0x1F80_1578+.
    pub extra: [u32; 2],
}

impl IopDma {
    fn ch_addr(c: usize) -> u32 {
        if c < 7 {
            0x1F80_1080 + c as u32 * 0x10
        } else {
            0x1F80_1500 + (c as u32 - 7) * 0x10
        }
    }

    fn ch_of(addr: u32) -> Option<(usize, u32)> {
        let (base, first) = match addr {
            0x1F80_1080..=0x1F80_10EF => (0x1F80_1080, 0),
            0x1F80_1500..=0x1F80_155F => (0x1F80_1500, 7),
            _ => return None,
        };
        Some((first + ((addr - base) >> 4) as usize, addr & 0xF))
    }

    /// DICR bit 31 / DICR2 flags: the master interrupt flag.
    fn master(&self) -> bool {
        let force = self.dicr & (1 << 15) != 0;
        let en = self.dicr & (1 << 23) != 0;
        let f1 = (self.dicr >> 24) & (self.dicr >> 16) & 0x7F;
        let f2 = (self.dicr2 >> 24) & (self.dicr2 >> 16) & 0x3F;
        force || (en && (f1 | f2) != 0)
    }

    /// Channel `c` finished: flag it (if enabled); true when the master
    /// interrupt rises.
    fn complete(&mut self, c: usize) -> bool {
        let before = self.master();
        self.ch[c].chcr &= !IOP_CHCR_START;
        if c < 7 {
            if self.dicr & (1 << (16 + c)) != 0 {
                self.dicr |= 1 << (24 + c);
            }
        } else if self.dicr2 & (1 << (16 + c - 7)) != 0 {
            self.dicr2 |= 1 << (24 + c - 7);
        }
        !before && self.master()
    }

    fn dicr_value(&self) -> u32 {
        (self.dicr & 0x7FFF_FFFF) | (self.master() as u32) << 31
    }
}

// ---- the hardware ----------------------------------------------------------

#[derive(Clone)]
pub struct IopHw {
    pub ram: Box<[u8]>,
    pub spad: Box<[u8]>,
    pub intc: IopIntc,
    pub dma: IopDma,
    pub timers: [IopTimer; 6],
    /// Storage behind unmodelled registers (CDVD, SPU2, SIO2, USB, ...).
    pub stub: BTreeMap<u32, u32>,
    /// A DMA channel may have work.
    dma_busy: bool,
    /// Register traffic recorder (`ps2bios` example); not machine state.
    pub trace: Option<Box<Traffic>>,
    pub sio2: Sio2,
    pub spu2: SpuSlot,
    /// The IOP clock as of the instruction being executed.
    pub now: u64,
    /// SPU2 interrupt line level last seen (the INTC latches rising
    /// edges).
    spu2_line: bool,
    /// IOP cycle at which a manual SPU2 DMA finishes. 0 = none pending.
    spu_dma_due: [u64; 2],
}

/// The SPU2 inside [`IopHw`]: cloned through its savestate (the SPU2
/// type itself is not `Clone`).
pub struct SpuSlot(pub Spu2);

impl Clone for SpuSlot {
    fn clone(&self) -> Self {
        let mut w = Writer::new();
        self.0.save(&mut w);
        let mut s = Spu2::new();
        s.load(&mut Reader::new(&w.buf)).expect("SPU2 state round trip");
        SpuSlot(s)
    }
}

impl Default for IopHw {
    fn default() -> Self {
        Self::new()
    }
}

fn rd32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

impl IopHw {
    pub fn new() -> Self {
        IopHw {
            ram: vec![0u8; IOP_RAM_SIZE].into_boxed_slice(),
            spad: vec![0u8; 1024].into_boxed_slice(),
            intc: IopIntc::default(),
            dma: IopDma::default(),
            timers: Default::default(),
            stub: BTreeMap::new(),
            dma_busy: false,
            trace: None,
            sio2: Sio2::new(),
            spu2: SpuSlot(Spu2::new()),
            now: 0,
            spu2_line: false,
            spu_dma_due: [0; 2],
        }
    }

    fn read32(&mut self, a: u32, ctx: &mut IopCtx) -> u32 {
        match a {
            0..IOP_RAM_WINDOW => rd32(&self.ram, (a as usize) & (IOP_RAM_SIZE - 1)),
            0x1D00_0000..=0x1D00_007F => ctx.sif.iop_read(a - sif::IOP_SIF_BASE),
            0x1F80_0000..=0x1F80_03FF => rd32(&self.spad, (a & 0x3FC) as usize),
            IOP_I_STAT => self.intc.stat,
            IOP_I_MASK => self.intc.mask,
            IOP_I_CTRL => std::mem::take(&mut self.intc.ctrl),
            IOP_DPCR => self.dma.dpcr,
            IOP_DICR => self.dma.dicr_value(),
            IOP_DPCR2 => self.dma.dpcr2,
            IOP_DICR2 => self.dma.dicr2,
            0x1F80_1578 | 0x1F80_157C => self.dma.extra[((a >> 2) & 1) as usize],
            0x1F80_1100..=0x1F80_112F | 0x1F80_1480..=0x1F80_14AF => self.timer_read(a),
            0x1F80_1600..=0x1F80_16FF | 0xBF80_1600..=0xBF80_16FF => {
                let reg = a & 0x1FFF_FFFF;
                if a != reg && let Some(value) = self.stub.remove(&a) {
                    self.stub.insert(reg, value);
                }
                if reg == OHCI_HC_REVISION {
                    return 0x10;
                }
                if reg == OHCI_HC_COMMAND_STATUS {
                    let has_due = self.stub.contains_key(&OHCI_RESET_DUE_LO)
                        && self.stub.contains_key(&OHCI_RESET_DUE_HI);
                    let due = self.stub.get(&OHCI_RESET_DUE_LO).copied().unwrap_or(0) as u64
                        | ((self.stub.get(&OHCI_RESET_DUE_HI).copied().unwrap_or(0) as u64) << 32);
                    let mut value = self.stub.get(&reg).copied().unwrap_or(0);
                    if value & OHCI_HCR != 0 && !has_due {
                        let due = self.now.saturating_add(OHCI_HCR_DELAY_CYCLES);
                        self.stub.insert(OHCI_RESET_DUE_LO, due as u32);
                        self.stub.insert(OHCI_RESET_DUE_HI, (due >> 32) as u32);
                    } else if has_due && self.now >= due {
                        value &= !OHCI_HCR;
                        self.stub.insert(reg, value);
                        self.stub.remove(&OHCI_RESET_DUE_LO);
                        self.stub.remove(&OHCI_RESET_DUE_HI);
                    }
                    return value;
                }
                return self.stub.get(&reg).copied().unwrap_or(0);
            }
            _ => {
                if let Some((c, r)) = IopDma::ch_of(a) {
                    let ch = &self.dma.ch[c];
                    return match r {
                        0x0 => ch.madr,
                        0x4 => ch.bcr,
                        0x8 => ch.chcr,
                        _ => ch.tadr,
                    };
                }
                if let Some(v) = self.dev_read(a, 4, ctx) {
                    return v;
                }
                if (0x1FC0_0000..0x2000_0000).contains(&a) {
                    let o = (a - 0x1FC0_0000) as usize;
                    return ctx.rom.get(o..o + 4).map_or(0, rd32_slice);
                }
                if let Some(v) = ext_rom(ctx, a) {
                    return v;
                }
                let v = self.stub.get(&a).copied().unwrap_or(0);
                if let Some(t) = self.trace.as_mut() {
                    t.reg(Side::Iop, a, false, v);
                }
                v
            }
        }
    }

    fn write32(&mut self, a: u32, v: u32, ctx: &mut IopCtx) {
        if let Some(t) = self.trace.as_mut() {
            if matches!(a, 0x1D00_0000..=0x1D00_007F)
                || IopDma::ch_of(a).is_some_and(|(_, r)| r == 8)
            {
                t.line(format!("IOP W {a:08X} {v:08X}"));
            }
        }
        match a {
            0..IOP_RAM_WINDOW => {
                let o = (a as usize) & (IOP_RAM_SIZE - 1);
                self.ram[o..o + 4].copy_from_slice(&v.to_le_bytes());
            }
            0x1D00_0000..=0x1D00_007F => ctx.sif.iop_write(a - sif::IOP_SIF_BASE, v),
            0x1F80_0000..=0x1F80_03FF => {
                let o = (a & 0x3FC) as usize;
                self.spad[o..o + 4].copy_from_slice(&v.to_le_bytes());
            }
            // Write 0 to acknowledge (bits written as 1 stay).
            IOP_I_STAT => self.intc.stat &= v,
            IOP_I_MASK => self.intc.mask = v,
            IOP_I_CTRL => self.intc.ctrl = v & 1,
            IOP_DPCR => self.dma.dpcr = v,
            // IRQ3 follows every rise of the master flag (DICR bit 31),
            // whatever raised it: a write that sets the master enable (or a
            // channel enable) while a flag is pending interrupts too.
            IOP_DICR => {
                let before = self.dma.master();
                let flags = (self.dma.dicr & 0x7F00_0000) & !(v & 0x7F00_0000);
                self.dma.dicr = (v & 0x00FF_FFFF) | flags;
                if !before && self.dma.master() {
                    self.intc.raise(IOP_INT_DMA);
                }
            }
            IOP_DPCR2 => self.dma.dpcr2 = v,
            IOP_DICR2 => {
                let before = self.dma.master();
                let flags = (self.dma.dicr2 & 0x3F00_0000) & !(v & 0x3F00_0000);
                self.dma.dicr2 = (v & 0x00FF_FFFF) | flags;
                if !before && self.dma.master() {
                    self.intc.raise(IOP_INT_DMA);
                }
            }
            0x1F80_1578 | 0x1F80_157C => self.dma.extra[((a >> 2) & 1) as usize] = v,
            0x1F80_1100..=0x1F80_112F | 0x1F80_1480..=0x1F80_14AF => self.timer_write(a, v),
            0x1F80_1600..=0x1F80_16FF | 0xBF80_1600..=0xBF80_16FF => {
                let reg = a & 0x1FFF_FFFF;
                if reg == OHCI_HC_COMMAND_STATUS && v & OHCI_HCR != 0 {
                    let due = self.now.saturating_add(OHCI_HCR_DELAY_CYCLES);
                    self.stub.insert(OHCI_RESET_DUE_LO, due as u32);
                    self.stub.insert(OHCI_RESET_DUE_HI, (due >> 32) as u32);
                }
                self.stub.insert(reg, v);
            }
            0x1FC0_0000..=0x1FFF_FFFF => {}
            _ => {
                if self.dev_write(a, v, 4, ctx) {
                    return;
                }
                if let Some((c, r)) = IopDma::ch_of(a) {
                    self.dma_busy = true;
                    let mut cancel = false;
                    let ch = &mut self.dma.ch[c];
                    match r {
                        0x0 => ch.madr = v & 0xFF_FFFF,
                        0x4 => ch.bcr = v,
                        0x8 => {
                            let was = ch.chcr & IOP_CHCR_START != 0;
                            ch.chcr = v;
                            if !was && v & IOP_CHCR_START != 0 {
                                ch.need_tag = true;
                                ch.words_left = 0;
                                ch.end = false;
                                self.dma_busy = true;
                            } else if was
                                && v & IOP_CHCR_START == 0
                                && (c == IOP_CH_SPU0 || c == IOP_CH_SPU1)
                            {
                                cancel = true;
                            }
                        }
                        _ => ch.tadr = v & 0xFF_FFFF,
                    }
                    if cancel {
                        self.cancel_spu_dma(c);
                    }
                    return;
                }
                if let Some(t) = self.trace.as_mut() {
                    t.reg(Side::Iop, a, true, v);
                }
                self.stub.insert(a, v);
            }
        }
    }

    fn timer_index(a: u32) -> usize {
        if a < 0x1F80_1480 {
            ((a - 0x1F80_1100) >> 4) as usize
        } else {
            3 + ((a - 0x1F80_1480) >> 4) as usize
        }
    }

    fn timer_read(&mut self, a: u32) -> u32 {
        let n = Self::timer_index(a);
        let t = &mut self.timers[n];
        match a & 0xF {
            0x0 => t.count,
            0x4 => {
                let m = t.mode;
                // Reading MODE clears the reached flags and re-arms IRQ.
                t.mode = (t.mode & !(TM_TARGET | TM_OVF)) | TM_NOREQ;
                m
            }
            0x8 => t.target,
            _ => 0,
        }
    }

    fn timer_write(&mut self, a: u32, v: u32) {
        let n = Self::timer_index(a);
        let wm = IopTimer::width_mask(n) as u32;
        let t = &mut self.timers[n];
        match a & 0xF {
            0x0 => t.count = v & wm,
            0x4 => {
                t.mode = (v & 0xE3FF) | TM_NOREQ;
                t.count = 0;
                t.frac = 0;
                t.fired = false;
            }
            0x8 => t.target = v & wm,
            _ => {}
        }
    }

    /// Advances the cycle-clocked timers by `cycles` IOP cycles.
    pub fn timers_advance(&mut self, cycles: u64) {
        // A fixed timer index lets the compiler specialize source,
        // prescaler and width on every short device service interval.
        self.advance_timer::<0>(cycles);
        self.advance_timer::<1>(cycles);
        self.advance_timer::<2>(cycles);
        self.advance_timer::<3>(cycles);
        self.advance_timer::<4>(cycles);
        self.advance_timer::<5>(cycles);
    }

    #[inline(always)]
    fn advance_timer<const N: usize>(&mut self, cycles: u64) {
        let n = N;
        let t = &mut self.timers[n];
        let Some((div, mul)) = t.source(n) else {
            return;
        };
        let total = t.frac + cycles * mul;
        let ticks = if div.is_power_of_two() {
            t.frac = total & (div-1);
            total >> div.trailing_zeros()
        } else {
            t.frac = total % div;
            total / div
        };
        // Only dispatch the event loop on a target or overflow edge.
        let count = t.count as u64;
        let target = t.target as u64;
        let mask = IopTimer::width_mask(n);
        if count <= mask && ticks <= mask - count
            && (target <= count || count + ticks < (target & mask)) {
            t.count += ticks as u32;
            return;
        }
        if t.tick(n, ticks) {
            self.intc.raise(TIMER_LINES[n]);
        }
    }

    pub fn timers_hblank(&mut self) {
        for n in [1usize, 3] {
            let t = &mut self.timers[n];
            if t.source(n).is_none() && t.tick(n, 1) {
                self.intc.raise(TIMER_LINES[n]);
            }
        }
    }

    /// Runs the DMA channels as far as the SIF FIFOs allow.
    #[inline]
    // With empty SIF queues a full SPU input buffer cannot accept
    // another DMA word until a sample retires. Only allow channels
    // already observed in a waiting phase, never a new transfer.
    #[cfg(target_arch="x86_64")]
    fn waiting_for_sample(&self) -> bool {
        let mut waiting = false;
        for (c, ch) in self.dma.ch.iter().enumerate() {
            if ch.chcr & IOP_CHCR_START == 0 { continue; }
            match c {
                IOP_CH_SIF1 if ch.need_tag || ch.words_left != 0 => continue,
                IOP_CH_SPU0 | IOP_CH_SPU1 => {
                    let core = usize::from(c == IOP_CH_SPU1);
                    if ch.need_tag || ch.words_left == 0 || ch.chcr & 1 == 0
                        || !self.spu2.0.adma_on(core) || self.spu2.0.adma_wants_data(core)
                    {
                        return false;
                    }
                    waiting = true;
                }
                _ => return false,
            }
        }
        waiting
    }

    /// Some channel may be able to move data.
    #[inline]
    pub(crate) fn dma_busy(&self) -> bool { self.dma_busy }

    /// Moves what can be moved and tells whether a channel still waits.
    /// Until a register write or new data the channels need no other look.
    pub(crate) fn dma_park(&mut self, ctx: &mut IopCtx) -> bool {
        self.dma_run(ctx);
        std::mem::take(&mut self.dma_busy)
    }

    /// Lets parked channels run again.
    pub(crate) fn dma_unpark(&mut self) { self.dma_busy = true; }

    pub fn dma_run(&mut self, ctx: &mut IopCtx) {
        // A stalled SIF1 receiver has already drained its FIFO. Only the EE
        // can refill it. Resume when a new word arrives, without rescanning
        // all DMA channels after every IOP instruction in the meantime.
        if !self.dma_busy && !self.spu_dma_ready() && (ctx.sif.fifo1.is_empty()
            || self.dma.ch[IOP_CH_SIF1].chcr & IOP_CHCR_START == 0) {
            return;
        }
        let mut busy = false;
        for c in 0..13 {
            if self.dma.ch[c].chcr & IOP_CHCR_START == 0 {
                continue;
            }
            let done = match c {
                IOP_CH_SIF0 => self.sif0_step(ctx.sif),
                IOP_CH_SIF1 => self.sif1_step(ctx.sif),
                IOP_CH_CDVD => self.cdvd_step(ctx),
                IOP_CH_SPU0 | IOP_CH_SPU1 => self.spu2_dma(c),
                IOP_CH_SIO2_IN => self.sio2_in(),
                IOP_CH_SIO2_OUT => self.sio2_out(),
                // Assumption (no device): other channels complete at once.
                _ => true,
            };
            if done {
                self.finish_dma(c);
            } else if c == IOP_CH_SIO2_OUT {
                // CH12 remains started, but an empty reply FIFO cannot
                // progress with time. Only a SIO2 control write produces
                // reply bytes, and device_write wakes DMA on that write.
                continue;
            } else if c == IOP_CH_SPU0 || c == IOP_CH_SPU1 {
                // An auto-DMA write waiting for room in the SPU2's input
                // buffer: only played samples (spu2_advance) or an SPU2
                // register write make room, and both wake the DMA. Polling
                // it after every IOP instruction also kept the IOP off its
                // native blocks while a movie streamed its sound.
                continue;
            } else if c != IOP_CH_SIF1 || !ctx.sif.fifo1.is_empty() {
                busy = true;
            }
        }
        self.dma_busy = busy;
    }

    /// Words a block-mode channel moves: BCR block size (words, low 16
    /// bits) x block count (high 16 bits); burst mode uses the low half
    /// only (0 = 0x10000, ps2tek). Assumption: a block count of 0 is 1.
    fn block_words(&self, c: usize) -> u32 {
        let ch = &self.dma.ch[c];
        let bs = ch.bcr & 0xFFFF;
        let bc = ch.bcr >> 16;
        if (ch.chcr >> 9) & 3 == 0 {
            if bs == 0 { 0x1_0000 } else { bs }
        } else {
            bs.max(1) * bc.max(1)
        }
    }

    /// First call after a start: how many words the transfer moves.
    fn dma_begin(&mut self, c: usize) {
        if self.dma.ch[c].need_tag {
            let n = self.block_words(c);
            let ch = &mut self.dma.ch[c];
            ch.need_tag = false;
            ch.words_left = n;
        }
    }

    fn ram_put(&mut self, a: u32, w: u32) {
        let o = (a as usize) & (IOP_RAM_SIZE - 1) & !3;
        self.ram[o..o + 4].copy_from_slice(&w.to_le_bytes());
    }

    /// CDVD -> RAM (channel 3), block by block as the drive delivers.
    fn cdvd_step(&mut self, ctx: &mut IopCtx) -> bool {
        let Some(cd) = ctx.cdvd.as_deref_mut() else {
            return true;
        };
        self.dma_begin(IOP_CH_CDVD);
        let bs = (self.dma.ch[IOP_CH_CDVD].bcr & 0xFFFF).max(1);
        let left = self.dma.ch[IOP_CH_CDVD].words_left;
        // Whole blocks that are there, and the short last one.
        let there = cd.fifo.len().min(left as usize) as u32;
        let n = if there == left { left } else { there - there % bs };
        let mut a = self.dma.ch[IOP_CH_CDVD].madr;
        for w in cd.fifo.drain(..n as usize) {
            self.ram_put(a, w);
            a = (a + 4) & 0xFF_FFFF;
        }
        let ch = &mut self.dma.ch[IOP_CH_CDVD];
        ch.madr = a;
        ch.words_left = left - n;
        ch.words_left == 0
    }

    /// True when a manual SPU2 DMA has reached its finish cycle.
    pub(crate) fn spu_dma_ready(&self) -> bool {
        self.spu_dma_due.iter().any(|&due| due != 0 && self.now >= due)
    }

    /// Earliest finish cycle of a pending manual SPU2 DMA.
    pub(crate) fn next_spu_dma_due(&self) -> Option<u64> {
        self.spu_dma_due.iter().copied().filter(|&due| due != 0).min()
    }

    fn spu_core(c: usize) -> usize {
        usize::from(c == IOP_CH_SPU1)
    }

    /// Drops a manual transfer whose start bit was cleared. No interrupt.
    fn cancel_spu_dma(&mut self, c: usize) {
        let core = Self::spu_core(c);
        if self.spu_dma_due[core] != 0 {
            self.spu_dma_due[core] = 0;
            self.spu2.0.set_manual_dma(core, false, false);
        }
    }

    /// RAM <-> SPU2 (channels 4 / 7). A manual transfer copies its samples
    /// at the start, then stays busy for 4 IOP cycles per halfword. Writes
    /// while the core's auto-DMA is on stay paced by the input buffer: the
    /// SPU2 takes those one block (512 halfwords) at a time, when it has
    /// room ([`Spu2::adma_wants_data`]); the channel completes with the last.
    fn spu2_dma(&mut self, c: usize) -> bool {
        let core = Self::spu_core(c);
        if self.spu_dma_due[core] != 0 {
            if self.now < self.spu_dma_due[core] {
                return false;
            }
            self.spu_dma_due[core] = 0;
            self.spu2.0.set_manual_dma(core, false, true);
            return true;
        }
        self.dma_begin(c);
        if self.dma.ch[c].chcr & 1 != 0 && self.spu2.0.adma_on(core) {
            while self.dma.ch[c].words_left > 0 && self.spu2.0.adma_wants_data(core) {
                let n = self.dma.ch[c].words_left.min(ADMA_BLOCK_WORDS);
                let madr = self.dma.ch[c].madr;
                let mut half = Vec::with_capacity(2 * n as usize);
                for i in 0..n {
                    let w = self.ram_word(madr + 4 * i);
                    half.push(w as u16);
                    half.push((w >> 16) as u16);
                }
                self.spu2.0.dma_write(core, &half);
                let ch = &mut self.dma.ch[c];
                ch.madr = (madr + 4 * n) & 0xFF_FFFF;
                ch.words_left -= n;
            }
            return self.dma.ch[c].words_left == 0;
        }
        let n = self.dma.ch[c].words_left as usize;
        let madr = self.dma.ch[c].madr;
        if self.dma.ch[c].chcr & 1 != 0 {
            let mut half = Vec::with_capacity(n * 2);
            for i in 0..n as u32 {
                let w = self.ram_word(madr + 4 * i);
                half.push(w as u16);
                half.push((w >> 16) as u16);
            }
            self.spu2.0.dma_write(core, &half);
        } else {
            let mut half = vec![0u16; n * 2];
            self.spu2.0.dma_read(core, &mut half);
            for i in 0..n {
                let w = half[2 * i] as u32 | (half[2 * i + 1] as u32) << 16;
                self.ram_put(madr + 4 * i as u32, w);
            }
        }
        let ch = &mut self.dma.ch[c];
        ch.madr = (madr + 4 * n as u32) & 0xFF_FFFF;
        ch.words_left = 0;
        if n == 0 {
            self.spu2.0.set_manual_dma(core, false, true);
            return true;
        }
        let halfwords = (n as u64) * 2;
        self.spu_dma_due[core] = self.now + halfwords * SPU_DMA_CYCLES_PER_HALF;
        self.spu2.0.set_manual_dma(core, true, false);
        false
    }

    /// RAM -> SIO2 (channel 11): the bytes to send, all at once.
    fn sio2_in(&mut self) -> bool {
        self.dma_begin(IOP_CH_SIO2_IN);
        let ch = &self.dma.ch[IOP_CH_SIO2_IN];
        let (madr, n) = (ch.madr, ch.words_left);
        let bytes: Vec<u8> = (0..n).flat_map(|i| self.ram_word(madr + 4 * i).to_le_bytes()).collect();
        let block = 4 * (self.dma.ch[IOP_CH_SIO2_IN].bcr & 0xFFFF).max(1) as usize;
        self.sio2.dma_in(&bytes, block);
        let ch = &mut self.dma.ch[IOP_CH_SIO2_IN];
        ch.madr = (madr + 4 * n) & 0xFF_FFFF;
        ch.words_left = 0;
        true
    }

    /// SIO2 -> RAM (channel 12), block by block as replies arrive.
    fn sio2_out(&mut self) -> bool {
        self.dma_begin(IOP_CH_SIO2_OUT);
        let bs = (self.dma.ch[IOP_CH_SIO2_OUT].bcr & 0xFFFF).max(1);
        while self.dma.ch[IOP_CH_SIO2_OUT].words_left > 0 {
            let n = bs.min(self.dma.ch[IOP_CH_SIO2_OUT].words_left);
            // The serial transfer is complete before its bytes enter the
            // FIFO. A short response still occupies one DMA block (observed
            // five-byte probes with 36-word blocks). Assume zero padding.
            // Never fabricate a reply for a block still awaiting its command.
            if self.sio2.fifo_out.is_empty() { return false; }
            let size = 4 * n as usize;
            let take = self.sio2.fifo_out.len().min(size);
            let mut bytes = self.sio2.dma_out(take).unwrap();
            bytes.resize(size, 0);
            for c in bytes.chunks_exact(4) {
                let a = self.dma.ch[IOP_CH_SIO2_OUT].madr;
                self.ram_put(a, u32::from_le_bytes(c.try_into().unwrap()));
                self.dma.ch[IOP_CH_SIO2_OUT].madr = (a + 4) & 0xFF_FFFF;
            }
            self.dma.ch[IOP_CH_SIO2_OUT].words_left -= n;
        }
        true
    }

    /// Device registers (CDVD bytes, SPU2 halfwords, SIO2 words) for an
    /// access of `size` bytes; `None` outside the devices.
    fn dev_read(&mut self, a: u32, size: u32, ctx: &mut IopCtx) -> Option<u32> {
        match a {
            CDVD_BASE..=CDVD_END => {
                let v = match ctx.cdvd.as_deref_mut() {
                    Some(cd) => cd.read8(a - CDVD_BASE, self.now) as u32,
                    None => 0,
                };
                if let Some(t) = self.trace.as_mut() {
                    t.reg(Side::Iop, a, false, v);
                }
                Some(v)
            }
            SPU2_BASE..=SPU2_END => {
                let lo = self.spu2.0.read16((a - SPU2_BASE) & !1) as u32;
                Some(if size == 4 {
                    lo | (self.spu2.0.read16((a - SPU2_BASE + 2) & !1) as u32) << 16
                } else if a & 1 != 0 {
                    lo >> 8
                } else {
                    lo
                })
            }
            SIO2_BASE..=SIO2_END => {
                let v = self.sio2.read32((a - SIO2_BASE) & !3);
                Some(v >> (8 * (a & 3)))
            }
            _ => None,
        }
    }

    fn dev_write(&mut self, a: u32, v: u32, size: u32, ctx: &mut IopCtx) -> bool {
        match a {
            CDVD_BASE..=CDVD_END => {
                let off = a - CDVD_BASE;
                let Some(cd) = ctx.cdvd.as_deref_mut() else {
                    return true;
                };
                let before = cd.log.len();
                if let Some(t) = self.trace.as_mut() {
                    if off != crate::cdvd::R_NSTAT && off != crate::cdvd::R_SSTAT {
                        t.line(format!("CDVD W {off:02X} {:02X} @{}", v as u8, self.now));
                    }
                }
                cd.write8(off, v as u8, self.now, ctx.disc.as_deref_mut());
                if let Some(t) = self.trace.as_mut() {
                    for l in cd.log.drain(before..) {
                        t.line(l);
                    }
                } else {
                    cd.log.clear();
                }
                // A read's first sector may be due at once.
                cd.set_dma_ready(self.dma.ch[IOP_CH_CDVD].chcr & IOP_CHCR_START != 0);
                cd.advance(self.now, ctx.disc.as_deref_mut());
                self.dma_busy = true;
                true
            }
            SPU2_BASE..=SPU2_END => {
                // A control write can enable or terminate auto-DMA.
                self.dma_busy = true;
                let off = a - SPU2_BASE;
                if size == 4 {
                    self.spu2.0.write16(off & !1, v as u16);
                    self.spu2.0.write16((off + 2) & !1, (v >> 16) as u16);
                } else if size == 1 {
                    // Assumption: a byte store to the SPU2 writes its
                    // halfword with the byte in its lane.
                    let sh = 8 * (off & 1);
                    self.spu2.0.write16(off & !1, ((v & 0xFF) << sh) as u16);
                } else {
                    self.spu2.0.write16(off & !1, v as u16);
                }
                true
            }
            SIO2_BASE..=SIO2_END => {
                let off = (a - SIO2_BASE) & !3;
                if let Some(t) = self.trace.as_mut() {
                    t.reg(Side::Iop, a, true, v);
                    if off >= 0x60 {
                        t.line(format!("SIO2 W {a:08X} {v:08X} ({size})"));
                    }
                }
                let before = self.sio2.log.len();
                self.sio2.write32(off, v << (8 * (a & 3)) >> (8 * (a & 3)), ctx.pads);
                if let Some(t) = self.trace.as_mut() {
                    for l in self.sio2.log.drain(before..) {
                        t.line(l);
                    }
                } else {
                    self.sio2.log.clear();
                }
                self.dma_busy = true;
                true
            }
            _ => false,
        }
    }

    /// Device time and interrupt lines, once per IOP run.
    pub fn devices_advance(&mut self, now: u64, cycles: u64, ctx: &mut IopCtx) {
        self.now = now;
        if let Some(cd) = ctx.cdvd.as_deref_mut() {
            cd.set_dma_ready(self.dma.ch[IOP_CH_CDVD].chcr & IOP_CHCR_START != 0);
            cd.advance(now, ctx.disc.as_deref_mut());
            if cd.reading() || self.dma.ch[IOP_CH_CDVD].chcr & IOP_CHCR_START != 0 {
                self.dma_busy = true;
            }
            if cd.take_irq() {
                self.intc.raise(IOP_INT_CDVD);
                if let Some(t) = self.trace.as_mut() {
                    t.line(format!("CDVD IRQ (I_STAT {:02X}) @{now}", cd.istat));
                }
            }
        }
        self.spu2_advance(cycles);
        let l = self.spu2.0.irq();
        if l && !self.spu2_line {
            self.intc.raise(IOP_INT_SPU2);
        }
        self.spu2_line = l;
        if std::mem::take(&mut self.sio2.irq) {
            self.intc.raise(IOP_INT_SIO2);
        }
    }

    /// Advances the SPU2. Played samples free room in its input buffer,
    /// so a started SPU2 channel (an auto-DMA write waiting for room) gets
    /// another DMA pass.
    pub(crate) fn spu2_advance(&mut self, cycles: u64) {
        self.spu2.0.advance(cycles);
        if [IOP_CH_SPU0, IOP_CH_SPU1].iter().any(|&c| self.dma.ch[c].chcr & IOP_CHCR_START != 0) {
            self.dma_busy = true;
        }
    }

    fn ram_word(&self, a: u32) -> u32 {
        rd32(&self.ram, (a as usize) & (IOP_RAM_SIZE - 1) & !3)
    }

    /// SIF0 (IOP -> EE); true when the chain has ended.
    fn sif0_step(&mut self, sif: &mut Sif) -> bool {
        loop {
            let ch = &self.dma.ch[IOP_CH_SIF0];
            if ch.need_tag {
                if !sif.fifo0_room(4) {
                    return false;
                }
                let t = ch.tadr;
                let w: [u32; 4] = std::array::from_fn(|i| self.ram_word(t + 4 * i as u32));
                if let Some(t) = self.trace.as_mut() {
                    t.block = (w[0] & 0xFF_FFFF, w[1]);
                    self.trace_block("IOP->EE");
                }
                let ch = &mut self.dma.ch[IOP_CH_SIF0];
                ch.madr = w[0] & 0xFF_FFFF;
                ch.words_left = (w[1] + 3) & !3;
                ch.end = w[0] & (SIF_TAG_END | SIF_TAG_IRQ) != 0;
                ch.need_tag = false;
                if ch.chcr & IOP_CHCR_TAG_FIRST != 0 {
                    ch.tadr = (t + SIF_TAG_WORDS * 4) & 0xFF_FFFF;
                    sif.fifo0.extend([w[2], w[3], 0, 0]);
                } else {
                    ch.tadr = (t + 8) & 0xFF_FFFF;
                }
                continue;
            }
            while self.dma.ch[IOP_CH_SIF0].words_left > 0 {
                if !sif.fifo0_room(1) {
                    return false;
                }
                let a = self.dma.ch[IOP_CH_SIF0].madr;
                sif.fifo0.push_back(self.ram_word(a));
                let ch = &mut self.dma.ch[IOP_CH_SIF0];
                ch.madr = (a + 4) & 0xFF_FFFF;
                ch.words_left -= 1;
            }
            let ch = &mut self.dma.ch[IOP_CH_SIF0];
            if ch.end {
                return true;
            }
            ch.need_tag = true;
        }
    }

    fn finish_dma(&mut self, c: usize) {
        if let Some(t) = self.trace.as_mut() {
            let ch = &self.dma.ch[c];
            t.line(format!(
                "IOP DMA{c} done, MADR {:06X} BCR {:08X} DICR {:08X} DICR2 {:08X}",
                ch.madr, ch.bcr, self.dma.dicr, self.dma.dicr2
            ));
        }
        if self.dma.complete(c) {
            self.intc.raise(IOP_INT_DMA);
        }
    }

    /// SIF1 (EE -> IOP); true when the chain has ended.
    fn sif1_step(&mut self, sif: &mut Sif) -> bool {
        loop {
            let ch = &mut self.dma.ch[IOP_CH_SIF1];
            if ch.need_tag {
                let Some(q) = sif.pop1_qword() else {
                    return false;
                };
                if let Some(t) = self.trace.as_mut() {
                    t.block = (q[0] & 0xFF_FFFF, q[1]);
                }
                let ch = &mut self.dma.ch[IOP_CH_SIF1];
                ch.madr = q[0] & 0xFF_FFFF;
                ch.words_left = (q[1] + 3) & !3;
                ch.end = q[0] & (SIF_TAG_END | SIF_TAG_IRQ) != 0;
                ch.need_tag = false;
                continue;
            }
            while self.dma.ch[IOP_CH_SIF1].words_left > 0 {
                let Some(w) = sif.fifo1.pop_front() else {
                    return false;
                };
                let ch = &mut self.dma.ch[IOP_CH_SIF1];
                let o = (ch.madr as usize) & (IOP_RAM_SIZE - 1) & !3;
                self.ram[o..o + 4].copy_from_slice(&w.to_le_bytes());
                let ch = &mut self.dma.ch[IOP_CH_SIF1];
                ch.madr = (ch.madr + 4) & 0xFF_FFFF;
                ch.words_left -= 1;
            }
            if self.trace.is_some() {
                self.trace_block("EE->IOP");
            }
            let ch = &mut self.dma.ch[IOP_CH_SIF1];
            if ch.end {
                return true;
            }
            ch.need_tag = true;
        }
    }

    /// Trace line with the first words of a SIF block in IOP RAM.
    fn trace_block(&mut self, dir: &str) {
        let Some(t) = self.trace.as_ref() else {
            return;
        };
        let (a, n) = t.block;
        let words: Vec<String> = (0..n.min(if n <= 128 { 72 } else { 12 }))
            .map(|i| format!("{:08X}", self.ram_word(a + 4 * i)))
            .collect();
        let line = format!("SIF {dir} {a:06X} {n} words: {}", words.join(" "));
        if let Some(t) = self.trace.as_mut() {
            t.line(line);
        }
    }

    pub fn save(&self, w: &mut Writer) {
        w.bytes(&self.ram);
        w.bytes(&self.spad);
        w.u32(self.intc.stat);
        w.u32(self.intc.mask);
        w.u32(self.intc.ctrl);
        for ch in &self.dma.ch {
            for v in [ch.madr, ch.bcr, ch.chcr, ch.tadr, ch.words_left] {
                w.u32(v);
            }
            w.bool(ch.need_tag);
            w.bool(ch.end);
        }
        for v in [
            self.dma.dpcr,
            self.dma.dicr,
            self.dma.dpcr2,
            self.dma.dicr2,
            self.dma.extra[0],
            self.dma.extra[1],
        ] {
            w.u32(v);
        }
        for t in &self.timers {
            w.u32(t.count);
            w.u32(t.mode);
            w.u32(t.target);
            w.u64(t.frac);
            w.bool(t.fired);
        }
        w.u32(self.stub.len() as u32);
        for (&k, &v) in &self.stub {
            w.u32(k);
            w.u32(v);
        }
        w.bool(self.dma_busy);
        self.sio2.save(w);
        self.spu2.0.save(w);
        w.u64(self.now);
        w.bool(self.spu2_line);
        w.u64(self.spu_dma_due[0]);
        w.u64(self.spu_dma_due[1]);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        self.load_timed(r, true)
    }

    /// `timed` is false for savestates written before manual SPU2 DMA was paced.
    pub fn load_timed(&mut self, r: &mut Reader, timed: bool) -> Result<(), String> {
        r.bytes_into(&mut self.ram)?;
        r.bytes_into(&mut self.spad)?;
        self.intc.stat = r.u32()?;
        self.intc.mask = r.u32()?;
        self.intc.ctrl = r.u32()?;
        for ch in self.dma.ch.iter_mut() {
            ch.madr = r.u32()?;
            ch.bcr = r.u32()?;
            ch.chcr = r.u32()?;
            ch.tadr = r.u32()?;
            ch.words_left = r.u32()?;
            ch.need_tag = r.bool()?;
            ch.end = r.bool()?;
        }
        self.dma.dpcr = r.u32()?;
        self.dma.dicr = r.u32()?;
        self.dma.dpcr2 = r.u32()?;
        self.dma.dicr2 = r.u32()?;
        self.dma.extra = [r.u32()?, r.u32()?];
        for t in self.timers.iter_mut() {
            t.count = r.u32()?;
            t.mode = r.u32()?;
            t.target = r.u32()?;
            t.frac = r.u64()?;
            t.fired = r.bool()?;
        }
        let n = r.u32()? as usize;
        if n > 1 << 20 {
            return Err("iop: bad register table".into());
        }
        self.stub.clear();
        for _ in 0..n {
            let k = r.u32()?;
            let v = r.u32()?;
            self.stub.insert(k, v);
        }
        self.dma_busy = r.bool()?;
        self.sio2.load(r)?;
        self.spu2.0.load(r)?;
        self.now = r.u64()?;
        self.spu2_line = r.bool()?;
        if timed {
            self.spu_dma_due = [r.u64()?, r.u64()?];
        } else {
            self.spu_dma_due = [0; 2];
        }
        Ok(())
    }
}

fn rd32_slice(b: &[u8]) -> u32 {
    u32::from_le_bytes(b.try_into().unwrap())
}

/// The bus the IOP CPU runs against for one step.
pub struct IopView<'a, 'b> {
    pub hw: &'a mut IopHw,
    pub ctx: &'a mut IopCtx<'b>,
}

impl IopBus for IopView<'_, '_> {
    fn read8(&mut self, addr: u32) -> u8 {
        if addr < IOP_RAM_WINDOW {
            return self.hw.ram[(addr as usize) & (IOP_RAM_SIZE - 1)];
        }
        if let Some(v) = self.hw.dev_read(addr, 1, self.ctx) {
            return v as u8;
        }
        let w = self.hw.read32(addr & !3, self.ctx);
        (w >> (8 * (addr & 3))) as u8
    }
    fn read16(&mut self, addr: u32) -> u16 {
        if addr >= IOP_RAM_WINDOW {
            if let Some(v) = self.hw.dev_read(addr, 2, self.ctx) {
                return v as u16;
            }
        }
        let w = self.read32(addr & !3);
        (w >> (8 * (addr & 2))) as u16
    }
    fn read32(&mut self, addr: u32) -> u32 {
        if addr < IOP_RAM_WINDOW {
            return rd32(&self.hw.ram, (addr as usize) & (IOP_RAM_SIZE - 1));
        }
        self.hw.read32(addr, self.ctx)
    }
    fn write8(&mut self, addr: u32, v: u8) {
        if addr < IOP_RAM_WINDOW {
            self.hw.ram[(addr as usize) & (IOP_RAM_SIZE - 1)] = v;
            return;
        }
        if self.hw.dev_write(addr, v as u32, 1, self.ctx) {
            return;
        }
        self.narrow_write(addr, v as u32, 1);
    }
    fn write16(&mut self, addr: u32, v: u16) {
        if addr < IOP_RAM_WINDOW {
            let o = (addr as usize) & (IOP_RAM_SIZE - 1);
            self.hw.ram[o..o + 2].copy_from_slice(&v.to_le_bytes());
            return;
        }
        if self.hw.dev_write(addr, v as u32, 2, self.ctx) {
            return;
        }
        self.narrow_write(addr, v as u32, 2);
    }
    fn write32(&mut self, addr: u32, v: u32) {
        self.hw.write32(addr, v, self.ctx);
    }
    fn irq_pending(&mut self) -> bool {
        self.hw.intc.pending()
    }
}

impl IopView<'_, '_> {
    /// Assumption: byte / halfword stores outside RAM merge into the
    /// containing word for the scratchpad, the DMA channel registers and the
    /// stub registers, and are zero-extended register writes elsewhere.
    /// DMA channel registers: measured, Contra's disc LIBSD writes BCR as
    /// two halfwords (block size, then block count) and its transfers move
    /// size x count words, so each half keeps the other.
    fn narrow_write(&mut self, addr: u32, v: u32, n: u32) {
        let a = addr & !3;
        let sh = 8 * (addr & 3);
        let m = if n == 1 { 0xFF } else { 0xFFFF } << sh;
        let merge = (0x1F80_0000..=0x1F80_03FF).contains(&a)
            || IopDma::ch_of(a).is_some()
            || !matches!(a, 0x1D00_0000..=0x1D00_007F | 0x1F80_1070..=0x1F80_1078 | 0x1F80_10F0..=0x1F80_10F4 | 0x1F80_1100..=0x1F80_112F | 0x1F80_1480..=0x1F80_14AF | 0x1F80_1570..=0x1F80_157C);
        let old = if merge {
            self.hw.read32(a, self.ctx)
        } else {
            0
        };
        self.hw.write32(a, (old & !m) | ((v << sh) & m), self.ctx);
    }
}

/// The real IOP: the R3000A interpreter over [`IopHw`].
#[derive(Clone, Default)]
pub struct RealIop {
    #[cfg(target_arch = "x86_64")]
    jit: crate::jit::Cache,
    // Only nonzero inside a machine dispatch. Timers and SPU2 are at
    // hw.now until a wake source or a public observation requires them.
    #[cfg(target_arch="x86_64")]
    wake: u64,
    pub cpu: Iop,
    pub hw: IopHw,
}

impl RealIop {
    pub(crate) fn for_boot(_firmware: bool) -> Self {
        #[cfg(target_arch = "x86_64")]
        if _firmware {
            return Self { jit: crate::jit::Cache::firmware_iop(), wake:0,
                cpu: Iop::default(), hw: IopHw::default() };
        }
        Self::new()
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(crate) fn block(&mut self, until: u64, ctx: &IopCtx) -> bool {
        if self.hw.dma_busy || self.hw.intc.pending() { return false; }
        let until = match self.hw.next_spu_dma_due() {
            Some(due) => until.min(due),
            None => until,
        };
        if self.jit.iop_run(&mut self.cpu, &mut self.hw.ram, ctx.rom, until) {
            self.hw.now = self.cpu.cycles - 1;
            return true;
        }
        false
    }

    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(target_arch="x86_64")]
    #[inline]
    pub(crate) fn flush_clocks(&mut self) {
        if self.wake!=0 {
            self.wake=0;
            let elapsed=self.cpu.cycles-self.hw.now;
            self.hw.timers_advance(elapsed);
            self.hw.spu2_advance(elapsed);
            self.hw.now=self.cpu.cycles;
        }
    }

    // Shared clock deadline for an idle hardware CPU or a sleeping kernel.
    #[cfg(target_arch="x86_64")]
    #[inline]
    pub(crate) fn hardware_idle_cycles(&self) -> u64 {
        let h=&self.hw;
        if self.wake != 0 { return self.wake.saturating_sub(self.cpu.cycles); }
        if (h.dma_busy && !h.waiting_for_sample()) || h.intc.pending() || h.trace.is_some() || h.sio2.irq
            || h.spu2.0.irq()!=h.spu2_line
            || h.dma.ch[IOP_CH_CDVD].chcr & IOP_CHCR_START != 0
        {
            return 0;
        }
        let mut left=h.spu2.0.to_sample();
        if let Some(due) = h.next_spu_dma_due() {
            left = left.min(due.saturating_sub(self.cpu.cycles));
        }
        for (n,t) in h.timers.iter().enumerate() {
            if t.mode & (TM_IRQ_TARGET|TM_IRQ_OVF)==0 {continue;}
            let Some((div,mul))=t.source(n) else {continue};
            let mask=IopTimer::width_mask(n);
            let count=t.count as u64 & mask;
            let target=t.target as u64 & mask;
            let ticks=if target>count {target-count} else {mask+1-count};
            left=left.min((ticks*div).saturating_sub(t.frac).div_ceil(mul));
        }
        left
    }

    #[cfg(target_arch="x86_64")]
    #[inline]
    pub(crate) fn defer_clocks(&mut self, until: u64, cd: &mut crate::cdvd::Cdvd) -> bool {
        if self.wake == 0 {
            let wake = self.cpu.cycles.saturating_add(self.hardware_idle_cycles());
            if until >= wake { return false; }
            self.hw.now = self.cpu.cycles;
            self.wake = wake;
        } else if until >= self.wake {
            return false;
        }
        cd.set_dma_ready(self.hw.dma.ch[IOP_CH_CDVD].chcr & IOP_CHCR_START != 0);
        cd.advance(until, None);
        true
    }

    /// While a branch spins, only advance local counters when a timer
    /// or sample could become visible. Keep the drive clock and CPU
    /// current because the EE can access both drive registers and RAM.
    #[cfg(target_arch="x86_64")]
    #[inline]
    pub(crate) fn scheduled(&mut self,until:u64,ctx:&mut IopCtx) {
        if until>self.cpu.cycles && !ctx.sif.sbus_to_iop && ctx.sif.fifo1.is_empty()
            && ctx.sif.fifo0.is_empty() && let Some(cd)=ctx.cdvd.as_deref_mut()
            && cd.quiescent() && let Some(head)=self.jit.idle_iop_head(&self.cpu,&self.hw.ram) {
            // Within a batch only the EE runs. No DMA, timer or sample
            // can signal the IOP and video edges flush the batch.
            if self.defer_clocks(until, cd) {
                crate::jit::Cache::retire_idle(&mut self.cpu,head,until);
                return;
            }
        }
        self.flush_clocks();
        self.run(until,ctx);
    }

    /// Turns the IOP's native blocks on or off.
    pub fn set_recompiler(&mut self, _on: bool) {
        #[cfg(target_arch = "x86_64")]
        self.jit.set_enabled(_on);
    }
}

impl IopSide for RealIop {
    #[cfg(feature="observe")]
    fn observed_pc(&self) -> Option<u32> { Some(self.cpu.pc) }
    fn sif1_receiving(&self) -> bool {
        self.hw.dma.ch[IOP_CH_SIF1].chcr & IOP_CHCR_START != 0
    }

    fn drain_sif1(&mut self, ctx: &mut IopCtx) {
        // An EE FIFO refill is not an IOP tick. Leave other DMA channels
        // and their wakeups to the normal scheduler.
        let hw = &mut self.hw;
        if hw.dma.ch[IOP_CH_SIF1].chcr & IOP_CHCR_START != 0
            && !ctx.sif.fifo1.is_empty()
            && hw.sif1_step(ctx.sif)
        {
            hw.finish_dma(IOP_CH_SIF1);
        }
    }

    #[cfg(target_arch="x86_64")]
    fn run_scheduled(&mut self,until:u64,ctx:&mut IopCtx) { self.scheduled(until,ctx); }
    #[cfg(target_arch="x86_64")]
    fn flush_scheduled(&mut self) { self.flush_clocks(); }

    fn fifo_signalling(&self) -> bool { true }

    #[cfg(target_arch="x86_64")]
    fn idle_cycles(&self)->u64 {
        if self.jit.idle_iop_head(&self.cpu, &self.hw.ram).is_none() { return 0; }
        self.hardware_idle_cycles()
    }

    fn run(&mut self, until: u64, ctx: &mut IopCtx) {
        if std::mem::take(&mut ctx.sif.sbus_to_iop) {
            self.hw.intc.raise(IOP_INT_SBUS);
        }
        self.hw.now = self.cpu.cycles;
        self.hw.dma_run(ctx);
        // dma_run drains every ready channel. A pending transfer can
        // progress again only on FIFO/device activity or register writes.
        // The EE and device clocks stand still inside this CPU slice.
        let mut stalled = std::mem::take(&mut self.hw.dma_busy);
        let start = self.cpu.cycles;
        while self.cpu.cycles < until {
            self.hw.now = self.cpu.cycles;
            if self.hw.spu_dma_ready() {
                self.hw.dma_run(ctx);
                stalled = std::mem::take(&mut self.hw.dma_busy);
            }
            #[cfg(target_arch = "x86_64")]
            if self.block(until, ctx) { continue; }
            self.hw.now = self.cpu.cycles;
            observe!(IopPc {pc:self.cpu.pc, cycle:self.cpu.cycles});
            self.cpu.step(&mut IopView {
                hw: &mut self.hw,
                ctx,
            });
            self.hw.now = self.cpu.cycles;
            if self.hw.dma_busy || self.hw.spu_dma_ready() {
                self.hw.dma_run(ctx);
                stalled = std::mem::take(&mut self.hw.dma_busy);
            }
        }
        self.hw.dma_busy = stalled;
        // Assumption: IOP timers and devices advance once per run (one EE
        // slice, at most QUANTUM / 8 IOP cycles), so their interrupts
        // reach the CPU up to one slice late.
        let ran = self.cpu.cycles - start;
        self.hw.timers_advance(ran);
        self.hw.devices_advance(self.cpu.cycles, ran, ctx);
        self.hw.dma_run(ctx);
    }

    fn cycles(&self) -> u64 {
        self.cpu.cycles
    }

    fn vblank(&mut self, start: bool) {
        self.hw.intc.raise(if start {
            IOP_INT_VBLANK
        } else {
            IOP_INT_EVBLANK
        });
    }

    fn hblank(&mut self) {
        self.hw.timers_hblank();
    }

    fn save(&self, w: &mut Writer) {
        self.cpu.save(w);
        self.hw.save(w);
    }

    fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        self.cpu.load(r)?;
        self.hw.load(r)
    }

    fn load_legacy(&mut self, r: &mut Reader) -> Result<(), String> {
        self.cpu.load(r)?;
        self.hw.load_timed(r, false)
    }

    fn clone_box(&self) -> Box<dyn IopSide> {
        Box::new(self.clone())
    }

    fn as_real(&mut self) -> Option<&mut RealIop> {
        Some(self)
    }

    fn report(&self) -> String {
        let c = &self.cpu;
        let mut s = format!(
            "IOP pc {:08X} next {:08X} cycles {} SR {:08X} Cause {:08X} EPC {:08X}\n",
            c.pc,
            c.next_pc,
            c.cycles,
            c.cop0[aruanps2_iop::COP0_SR],
            c.cop0[aruanps2_iop::COP0_CAUSE],
            c.cop0[aruanps2_iop::COP0_EPC]
        );
        for row in 0..8 {
            for k in 0..4 {
                let r = row * 4 + k;
                s += &format!("r{r:<2} {:08X}  ", c.gpr[r]);
            }
            s += "\n";
        }
        let h = &self.hw;
        s += &format!(
            "IOP INTC stat {:08X} mask {:08X} ctrl {:X}; DICR {:08X} DICR2 {:08X}\n",
            h.intc.stat,
            h.intc.mask,
            h.intc.ctrl,
            h.dma.dicr_value(),
            h.dma.dicr2
        );
        for (i, ch) in h.dma.ch.iter().enumerate() {
            if ch.chcr != 0 {
                s += &format!(
                    "IOP DMA{i} {:08X} MADR {:06X} BCR {:08X} CHCR {:08X} TADR {:06X}\n",
                    IopDma::ch_addr(i),
                    ch.madr,
                    ch.bcr,
                    ch.chcr,
                    ch.tadr
                );
            }
        }
        s
    }
}

#[cfg(test)]
mod device_tests {
    use super::*;
    use crate::cdvd::{self, Cdvd};
    use crate::sio2;

    fn put(ram: &mut [u8], a: u32, w: u32) {
        ram[a as usize..a as usize + 4].copy_from_slice(&w.to_le_bytes());
    }

    fn get(ram: &[u8], a: u32) -> u32 {
        u32::from_le_bytes(ram[a as usize..a as usize + 4].try_into().unwrap())
    }

    struct Rig {
        hw: IopHw,
        sif: Sif,
        pads: [Pad; 2],
        cd: Cdvd,
    }

    impl Rig {
        fn new() -> Rig {
            Rig {
                hw: IopHw::new(),
                sif: Sif::new(),
                pads: [Pad::new(), Pad::new()],
                cd: Cdvd::default(),
            }
        }
        fn with<R>(&mut self, f: impl FnOnce(&mut IopView) -> R) -> R {
            let mut ctx = IopCtx {
                ee_ram: &[],
                sif: &mut self.sif,
                rom: &[],
                rom1: &[],
                rom2: &[],
                cdvd: Some(&mut self.cd),
                disc: None,
                pads: &mut self.pads,
            };
            let mut v = IopView {
                hw: &mut self.hw,
                ctx: &mut ctx,
            };
            f(&mut v)
        }
        fn run_dma(&mut self) {
            self.with(|v| v.hw.dma_run(v.ctx));
        }
        fn advance(&mut self, now: u64, cycles: u64) {
            self.with(|v| v.hw.devices_advance(now, cycles, v.ctx));
        }
    }

    #[test]
    fn stalled_sif1_resumes_for_tag_and_payload_separately() {
        let mut r = Rig::new();
        r.with(|v| v.write32(0x1f80_1538, IOP_CHCR_START));
        r.run_dma();
        assert!(!r.hw.dma_busy);
        r.sif.fifo1.extend([0x8000 | SIF_TAG_END, 4, 0, 0]);
        r.run_dma();
        assert!(!r.hw.dma_busy);
        assert_eq!(r.hw.dma.ch[IOP_CH_SIF1].words_left, 4);
        r.sif.fifo1.extend([1, 2, 3, 4]);
        r.run_dma();
        assert_eq!(r.hw.ram_word(0x800c), 4);
        assert_eq!(r.hw.dma.ch[IOP_CH_SIF1].chcr & IOP_CHCR_START, 0);
    }

    #[test]
    fn sif0_without_bit8_sends_a_two_word_tag_and_no_ee_tag() {
        let mut r = Rig::new();
        put(&mut r.hw.ram, 0x100, 0x9000 | SIF_TAG_END);
        put(&mut r.hw.ram, 0x104, 4);
        for i in 0..4 {
            put(&mut r.hw.ram, 0x9000 + 4 * i, 0x40 + i);
        }
        r.with(|v| {
            v.write32(0x1F80_1520 + 0xC, 0x100);
            v.write32(0x1F80_1520 + 8, IOP_CHCR_START | 1);
        });
        r.run_dma();
        assert_eq!(r.sif.fifo0.iter().copied().collect::<Vec<_>>(), vec![0x40, 0x41, 0x42, 0x43]);
        assert_eq!(r.hw.dma.ch[IOP_CH_SIF0].tadr, 0x108);
    }

    #[test]
    fn cdvd_sectors_reach_iop_memory_through_channel_3() {
        let mut r = Rig::new();
        r.cd.fifo.extend(0..512u32);
        r.with(|v| {
            v.write32(IOP_DICR, 1 << 23 | 1 << (16 + IOP_CH_CDVD));
            v.write32(0x1F80_10B0, 0x2000);
            v.write32(0x1F80_10B4, 0x0010_0020);
            v.write32(0x1F80_10B8, IOP_CHCR_START | 0x200);
        });
        r.run_dma();
        assert_eq!(get(&r.hw.ram, 0x2000), 0);
        assert_eq!(get(&r.hw.ram, 0x2000 + 4 * 511), 511);
        assert_eq!(r.hw.dma.ch[IOP_CH_CDVD].chcr & IOP_CHCR_START, 0);
        assert_ne!(r.hw.intc.stat & 1 << IOP_INT_DMA, 0);
    }

    #[test]
    fn channel_3_waits_for_the_drive() {
        let mut r = Rig::new();
        r.with(|v| {
            v.write32(0x1F80_10B0, 0x2000);
            v.write32(0x1F80_10B4, 0x0002_0020);
            v.write32(0x1F80_10B8, IOP_CHCR_START | 0x200);
        });
        r.run_dma();
        assert_ne!(r.hw.dma.ch[IOP_CH_CDVD].chcr & IOP_CHCR_START, 0, "no data yet");
        r.cd.fifo.extend(1..=64u32);
        r.run_dma();
        assert_eq!(r.hw.dma.ch[IOP_CH_CDVD].chcr & IOP_CHCR_START, 0);
        assert_eq!(get(&r.hw.ram, 0x2000 + 4 * 63), 64);
    }

    #[test]
    fn cdvd_registers_and_interrupt_from_the_iop_side() {
        let mut r = Rig::new();
        let st = r.with(|v| v.read8(CDVD_BASE + cdvd::R_NSTAT));
        assert_eq!(st, cdvd::NSTAT_INIT | cdvd::NSTAT_READY);
        r.with(|v| v.write8(CDVD_BASE + cdvd::R_NCMD, cdvd::N_NOP));
        r.advance(cdvd::QUICK_CYCLES, 0);
        assert_ne!(r.hw.intc.stat & 1 << IOP_INT_CDVD, 0);
        // A second command interrupts again although the first reason is
        // still set (only acknowledged in the INTC).
        r.hw.intc.stat = 0;
        r.with(|v| v.write8(CDVD_BASE + cdvd::R_NCMD, cdvd::N_NOP));
        r.advance(2 * cdvd::QUICK_CYCLES, 0);
        assert_ne!(r.hw.intc.stat & 1 << IOP_INT_CDVD, 0);
    }

    #[test]
    fn sio2_short_reply_completes_one_dma_block_only() {
        let mut r = Rig::new();
        // Five response bytes, two pending 36-word DMA blocks. The
        // second block must wait for the next serial transfer.
        put(&mut r.hw.ram, 0x408c, 0x12345678);
        put(&mut r.hw.ram, 0x4090, 0x11223344);
        r.with(|v| {
            v.write32(SIO2_BASE + sio2::R_CTRL, 0x3bc);
            v.write32(SIO2_BASE + sio2::R_SEND3, 5 << 8 | 5 << 18);
            v.write32(SIO2_BASE + sio2::R_SEND3 + 4, 0);
            v.write32(0x1f80_1550, 0x4000);
            v.write32(0x1f80_1554, 0x0002_0024);
            v.write32(0x1f80_1558, IOP_CHCR_START | 0x200);
        });
        r.run_dma();
        assert_eq!(get(&r.hw.ram, 0x4000), 0);
        for i in 0..2 {
            r.with(|v| {
                v.write32(SIO2_BASE + sio2::R_CTRL, 0x3bc);
                for byte in [1, 0x42, 0, 0, 0] {
                    v.write32(SIO2_BASE + sio2::R_FIFOIN, byte);
                }
                v.write32(SIO2_BASE + sio2::R_CTRL, 0x3bd);
            });
            r.run_dma();
            let a = 0x4000 + i * 144;
            assert_eq!(get(&r.hw.ram, a).to_le_bytes(), [0xff, 0x41, 0x5a, 0xff]);
            assert_eq!(get(&r.hw.ram, a + 4), 0xff);
            assert_eq!(get(&r.hw.ram, a + 140), 0);
            if i == 0 { assert_eq!(get(&r.hw.ram, 0x4090), 0x11223344); }
            assert_eq!(r.hw.dma.ch[IOP_CH_SIO2_OUT].chcr & IOP_CHCR_START != 0, i == 0);
        }
    }

    #[test]
    fn sio2_through_registers_and_dma_11_12() {
        let mut r = Rig::new();
        put(&mut r.hw.ram, 0x3000, u32::from_le_bytes([0x01, 0x42, 0, 0]));
        put(&mut r.hw.ram, 0x3004, 0);
        r.with(|v| {
            v.write32(SIO2_BASE + sio2::R_CTRL, 0x3BC);
            v.write32(SIO2_BASE + sio2::R_SEND3, 5 << 8 | 5 << 18);
            v.write32(SIO2_BASE + sio2::R_SEND3 + 4, 0);
            // DMA 11: 5 bytes = 2 words (the extra bytes stay queued and
            // are cleared by the next idle CTRL write).
            v.write32(0x1F80_1540, 0x3000);
            v.write32(0x1F80_1544, 0x0001_0002);
            v.write32(0x1F80_1548, IOP_CHCR_START | 0x201);
            v.write32(0x1F80_1550, 0x4000);
            v.write32(0x1F80_1554, 0x0001_0001);
            v.write32(0x1F80_1558, IOP_CHCR_START | 0x200);
        });
        r.run_dma();
        assert_ne!(r.hw.dma.ch[IOP_CH_SIO2_OUT].chcr & IOP_CHCR_START, 0);
        assert!(!r.hw.dma_busy, "empty controller FIFO must let the IOP sleep");
        r.advance(64, 64);
        r.run_dma();
        assert_eq!(get(&r.hw.ram, 0x4000), 0);
        r.with(|v| v.write32(SIO2_BASE + sio2::R_CTRL, 0x3BD));
        assert!(r.hw.dma_busy, "the reply must wake the pending channel");
        r.run_dma();
        assert_eq!(get(&r.hw.ram, 0x4000).to_le_bytes(), [0xFF, 0x41, 0x5A, 0xFF]);
        assert_eq!(r.with(|v| v.read32(SIO2_BASE + sio2::R_RECV1)), sio2::RECV1_CONNECTED);
        r.advance(0, 0);
        assert_ne!(r.hw.intc.stat & 1 << IOP_INT_SIO2, 0);
    }

    #[test]
    fn sif1_refill_does_not_advance_concurrent_spu_dma() {
        let mut iop = RealIop::new();
        let mut sif = Sif::new();
        let mut pads = [Pad::new(), Pad::new()];
        let mut ctx = IopCtx {
            ee_ram: &[], sif: &mut sif, rom: &[], rom1: &[], rom2: &[],
            cdvd: None, disc: None, pads: &mut pads,
        };
        {
            let mut v = IopView { hw: &mut iop.hw, ctx: &mut ctx };
            v.write32(0x1F80_1538, IOP_CHCR_START);
            v.write32(0x1F80_10C0, 0x5000);
            v.write32(0x1F80_10C4, 0x0004_0010);
            v.write32(0x1F80_10C8, IOP_CHCR_START | 0x201);
        }
        ctx.sif.fifo1.extend([0x8000 | SIF_TAG_END, 4, 0, 0, 1, 2]);
        iop.drain_sif1(&mut ctx);
        assert_ne!(iop.hw.dma.ch[IOP_CH_SIF1].chcr & IOP_CHCR_START, 0);
        ctx.sif.fifo1.extend([3, 4]);
        iop.drain_sif1(&mut ctx);
        assert!(ctx.sif.fifo1.is_empty());
        assert_eq!(get(&iop.hw.ram, 0x800C), 4);
        assert_eq!(iop.hw.dma.ch[IOP_CH_SIF1].chcr & IOP_CHCR_START, 0);
        assert_eq!(iop.hw.dma.ch[IOP_CH_SPU0].madr, 0x5000);
        iop.hw.dma_run(&mut ctx);
        assert_eq!(iop.hw.dma.ch[IOP_CH_SPU0].madr, 0x5100);
    }

    #[test]
    fn spu2_dma_completes_and_flags_its_channel() {
        let mut r = Rig::new();
        r.with(|v| {
            v.write32(IOP_DICR, 1 << 23 | 1 << (16 + IOP_CH_SPU0));
            v.write32(0x1F80_10C0, 0x5000);
            v.write32(0x1F80_10C4, 0x0004_0010);
            v.write32(0x1F80_10C8, IOP_CHCR_START | 0x201);
        });
        r.run_dma();
        assert_ne!(r.hw.dma.ch[IOP_CH_SPU0].chcr & IOP_CHCR_START, 0, "still in flight");
        assert_eq!(r.hw.dma.dicr & 1 << (24 + IOP_CH_SPU0), 0);
        // 64 words = 128 halfwords, 4 cycles each.
        r.hw.now += 512;
        r.run_dma();
        assert_eq!(r.hw.dma.ch[IOP_CH_SPU0].chcr & IOP_CHCR_START, 0);
        assert_eq!(r.hw.dma.ch[IOP_CH_SPU0].madr, 0x5000 + 4 * 64);
        assert_ne!(r.hw.dma.dicr & 1 << (24 + IOP_CH_SPU0), 0);
    }

    /// Regression: the real BIOS's DMA interrupt handler clears the DICR
    /// master enable (bit 23) and sets it again to re-arm. A channel that
    /// completed in between (SIF1 receive, carrying an RPC bind) left its
    /// flag pending with no interrupt: the write that raised the master
    /// flag did not raise IRQ3, the command was never serviced and the
    /// boot hung (real BIOS + memory card, once full-size SPU2 transfers
    /// shifted the timing).
    #[test]
    fn re_enabling_dicr_with_a_pending_flag_raises_the_dma_interrupt() {
        let mut r = Rig::new();
        r.with(|v| {
            v.write32(IOP_DICR, 1 << 23 | 1 << (16 + IOP_CH_SPU0));
            v.write32(IOP_DICR2, 1 << (16 + IOP_CH_SPU1 - 7));
            // The handler's re-arm: master enable off ...
            v.write32(IOP_DICR, 1 << (16 + IOP_CH_SPU0));
            // ... while channels 4 and 7 complete.
            v.write32(0x1F80_10C0, 0x5000);
            v.write32(0x1F80_10C4, 0x0001_0010);
            v.write32(0x1F80_10C8, IOP_CHCR_START | 0x201);
            v.write32(0x1F80_1500, 0x5000);
            v.write32(0x1F80_1504, 0x0001_0010);
            v.write32(0x1F80_1508, IOP_CHCR_START | 0x201);
        });
        r.run_dma();
        // 16 words = 32 halfwords, 4 cycles each.
        r.hw.now += 128;
        r.run_dma();
        assert_ne!(r.hw.dma.dicr & 1 << (24 + IOP_CH_SPU0), 0);
        assert_ne!(r.hw.dma.dicr2 & 1 << (24 + IOP_CH_SPU1 - 7), 0);
        assert_eq!(r.hw.intc.stat & 1 << IOP_INT_DMA, 0, "masked: no interrupt yet");
        // ... then on again: the master flag rises, IRQ3 follows.
        r.with(|v| v.write32(IOP_DICR, 1 << 23 | 1 << (16 + IOP_CH_SPU0)));
        assert_ne!(r.hw.intc.stat & 1 << IOP_INT_DMA, 0);
        // Acknowledging channel 4 with channel 7 still pending keeps the
        // master flag up: no new edge.
        r.hw.intc.stat = 0;
        r.with(|v| v.write32(IOP_DICR, 1 << 23 | 1 << (16 + IOP_CH_SPU0) | 1 << (24 + IOP_CH_SPU0)));
        assert_eq!(r.hw.intc.stat & 1 << IOP_INT_DMA, 0);
        // Channel 7's flag acknowledged, then a channel enable written
        // with nothing pending: no interrupt.
        r.with(|v| {
            v.write32(IOP_DICR2, 1 << (16 + IOP_CH_SPU1 - 7) | 1 << (24 + IOP_CH_SPU1 - 7));
            v.write32(IOP_DICR, 1 << 23 | 1 << (16 + IOP_CH_SPU0));
        });
        assert_eq!(r.hw.intc.stat & 1 << IOP_INT_DMA, 0);
    }

    /// Regression: Contra's disc LIBSD writes a channel's BCR as two
    /// halfword stores (block size 0x10 to +4, block count to +6). The
    /// second store was a zero-extended word write that cleared the block
    /// size, so its sound-bank transfers moved one word per block (1/16 of
    /// the data) and the menu music played silent sound memory.
    #[test]
    fn halfword_bcr_writes_keep_both_fields_of_an_spu2_transfer() {
        let mut r = Rig::new();
        for i in 0..64u32 {
            put(&mut r.hw.ram, 0x5000 + 4 * i, 0x8001_0001u32.wrapping_mul(i + 1));
        }
        r.with(|v| {
            // Core 1 transfer address 0x1000.
            v.write16(SPU2_BASE + 0x400 + 0x1A8, 0);
            v.write16(SPU2_BASE + 0x400 + 0x1AA, 0x1000);
            v.write32(0x1F80_1500, 0x5000);
            v.write16(0x1F80_1504, 0x10);
            v.write16(0x1F80_1506, 4);
        });
        assert_eq!(r.with(|v| v.read32(0x1F80_1504)), 0x0004_0010);
        r.with(|v| {
            v.write16(0x1F80_1508, 0x201);
            v.write16(0x1F80_150A, (IOP_CHCR_START >> 16) as u16);
        });
        assert_eq!(r.hw.dma.ch[IOP_CH_SPU1].chcr, IOP_CHCR_START | 0x201);
        r.run_dma();
        r.hw.now += 512;
        r.run_dma();
        assert_eq!(r.hw.dma.ch[IOP_CH_SPU1].chcr & IOP_CHCR_START, 0);
        assert_eq!(r.hw.dma.ch[IOP_CH_SPU1].madr, 0x5000 + 4 * 64);
        let ram = r.hw.spu2.0.ram();
        for i in 0..64u32 {
            let w = 0x8001_0001u32.wrapping_mul(i + 1);
            let a = 0x1000 + 2 * i as usize;
            assert_eq!((ram[a], ram[a + 1]), (w as u16, (w >> 16) as u16), "word {i}");
        }
    }

    /// Regression: with the core's auto-DMA on, channel 4 moved a whole
    /// streaming buffer at once and completed in the same slice; a disc
    /// LIBSD restarting the transfer from its completion interrupt (Dororo)
    /// then took the DMA interrupt every slice. The SPU2 takes one block
    /// per free input half.
    #[test]
    fn auto_dma_writes_are_paced_by_the_spu2() {
        let mut r = Rig::new();
        r.with(|v| {
            v.write16(SPU2_BASE + 0x1B0, 1);
            v.write32(IOP_DICR, 1 << 23 | 1 << (16 + IOP_CH_SPU0));
            v.write32(0x1F80_10C0, 0x5000);
            // 4 blocks of 256 words.
            v.write32(0x1F80_10C4, 0x0010_0040);
            v.write32(0x1F80_10C8, IOP_CHCR_START | 0x201);
        });
        r.run_dma();
        assert_ne!(r.hw.dma.ch[IOP_CH_SPU0].chcr & IOP_CHCR_START, 0, "not all taken at once");
        assert!(r.hw.dma.ch[IOP_CH_SPU0].madr < 0x5000 + 4 * 1024);
        assert_eq!(r.hw.intc.stat & 1 << IOP_INT_DMA, 0);
        // Waiting for room is not DMA work: it must not keep the IOP on
        // per-instruction DMA polling (and off its native blocks).
        assert!(!r.hw.dma_busy, "a waiting auto-DMA is not busy");
        #[cfg(target_arch="x86_64")]
        {
            assert!(r.hw.waiting_for_sample());
            r.hw.dma.ch[IOP_CH_CDVD].chcr |= IOP_CHCR_START;
            assert!(!r.hw.waiting_for_sample());
            r.hw.dma.ch[IOP_CH_CDVD].chcr &= !IOP_CHCR_START;
        }
        // 256 samples per input half: four blocks after ~4 x 256 samples.
        for _ in 0..8 {
            let started = r.hw.dma.ch[IOP_CH_SPU0].chcr & IOP_CHCR_START != 0;
            r.hw.spu2_advance(256 * 768);
            assert_eq!(r.hw.dma_busy, started, "played samples wake a started channel");
            r.run_dma();
        }
        assert_eq!(r.hw.dma.ch[IOP_CH_SPU0].chcr & IOP_CHCR_START, 0);
        assert_eq!(r.hw.dma.ch[IOP_CH_SPU0].madr, 0x5000 + 4 * 1024);
        assert_ne!(r.hw.intc.stat & 1 << IOP_INT_DMA, 0);
    }

    #[test]
    fn manual_spu_dma_finishes_on_its_cycle() {
        let mut r = Rig::new();
        r.with(|v| {
            v.write32(IOP_DICR, 1 << 23 | 1 << (16 + IOP_CH_SPU0));
            v.write32(0x1F80_10C0, 0x5000);
            v.write32(0x1F80_10C4, 0x0001_0010);
            v.write32(0x1F80_10C8, IOP_CHCR_START | 0x201);
        });
        r.run_dma();
        let due = r.hw.now + 128;
        assert_eq!(r.hw.spu2.0.read16(0x344) & 0x480, 0x400, "bit 10 while busy");
        r.hw.now = due - 1;
        r.run_dma();
        assert_ne!(r.hw.dma.ch[IOP_CH_SPU0].chcr & IOP_CHCR_START, 0);
        assert_eq!(r.hw.dma.dicr & 1 << (24 + IOP_CH_SPU0), 0);
        assert_eq!(r.hw.intc.stat & 1 << IOP_INT_DMA, 0);
        r.hw.now = due;
        r.run_dma();
        assert_eq!(r.hw.dma.ch[IOP_CH_SPU0].chcr & IOP_CHCR_START, 0);
        assert_ne!(r.hw.dma.dicr & 1 << (24 + IOP_CH_SPU0), 0);
        assert_ne!(r.hw.intc.stat & 1 << IOP_INT_DMA, 0);
        assert_eq!(r.hw.spu2.0.read16(0x344) & 0x480, 0x80, "bit 7 when done");
    }

    #[test]
    fn clearing_spu_dma_start_raises_no_interrupt() {
        let mut r = Rig::new();
        r.with(|v| {
            v.write32(IOP_DICR, 1 << 23 | 1 << (16 + IOP_CH_SPU0));
            v.write32(0x1F80_10C0, 0x5000);
            v.write32(0x1F80_10C4, 0x0001_0010);
            v.write32(0x1F80_10C8, IOP_CHCR_START | 0x201);
        });
        r.run_dma();
        r.with(|v| v.write32(0x1F80_10C8, 0x201));
        r.hw.now += 128;
        r.run_dma();
        assert_eq!(r.hw.dma.dicr & 1 << (24 + IOP_CH_SPU0), 0);
        assert_eq!(r.hw.intc.stat & 1 << IOP_INT_DMA, 0);
        assert_eq!(r.hw.next_spu_dma_due(), None);
    }

    #[test]
    fn pending_spu_dma_survives_a_savestate() {
        let mut r = Rig::new();
        r.with(|v| {
            v.write32(0x1F80_10C0, 0x5000);
            v.write32(0x1F80_10C4, 0x0001_0010);
            v.write32(0x1F80_10C8, IOP_CHCR_START | 0x201);
        });
        r.run_dma();
        let due = r.hw.next_spu_dma_due().expect("transfer scheduled");
        let mut w = Writer::new();
        r.hw.save(&mut w);
        let mut hw = IopHw::new();
        hw.load(&mut Reader::new(&w.buf)).unwrap();
        assert_eq!(hw.next_spu_dma_due(), Some(due));
        assert_ne!(hw.dma.ch[IOP_CH_SPU0].chcr & IOP_CHCR_START, 0);
        hw.now = due;
        let mut sif = Sif::new();
        let mut pads = [Pad::new(), Pad::new()];
        let mut ctx = IopCtx {
            ee_ram: &[],
            sif: &mut sif,
            rom: &[],
            rom1: &[],
            rom2: &[],
            cdvd: None,
            disc: None,
            pads: &mut pads,
        };
        hw.dma_run(&mut ctx);
        assert_eq!(hw.dma.ch[IOP_CH_SPU0].chcr & IOP_CHCR_START, 0);
    }

    #[test]
    fn ohci_host_reset_self_clears_after_ten_microseconds() {
        let mut r = Rig::new();
        r.hw.now = 100;
        r.with(|v| {
            assert_eq!(v.read32(0x1F80_1600), 0x10);
            v.write32(0xBF80_1608, OHCI_HCR);
            assert_eq!(v.read32(OHCI_HC_COMMAND_STATUS), OHCI_HCR);
        });
        r.hw.now = 100 + OHCI_HCR_DELAY_CYCLES - 1;
        r.with(|v| assert_eq!(v.read32(0xBF80_1608), OHCI_HCR));
        r.hw.now += 1;
        r.with(|v| assert_eq!(v.read32(OHCI_HC_COMMAND_STATUS), 0));
    }

    #[test]
    fn extra_roms_are_mapped_for_the_iop() {
        let rom1 = vec![0x11u8; 16];
        let rom2 = vec![0x22u8; 16];
        let mut hw = IopHw::new();
        let mut sif = Sif::new();
        let mut pads = [Pad::new(), Pad::new()];
        let mut ctx = IopCtx {
            ee_ram: &[],
            sif: &mut sif,
            rom: &[],
            rom1: &rom1,
            rom2: &rom2,
            cdvd: None,
            disc: None,
            pads: &mut pads,
        };
        let mut v = IopView {
            hw: &mut hw,
            ctx: &mut ctx,
        };
        assert_eq!(v.read32(crate::bios::ROM1_BASE + 4), 0x1111_1111);
        assert_eq!(v.read32(crate::bios::ROM2_BASE), 0x2222_2222);
        assert_eq!(v.read32(crate::bios::ROM2_BASE + 0x100), 0, "past the image");
    }
}
