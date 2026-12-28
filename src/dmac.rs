//! EE DMA controller (EE User's Manual, DMAC chapter): ten channels with
//! CHCR / MADR / QWC / TADR / ASR0 / ASR1 / SADR, and D_CTRL, D_STAT,
//! D_PCR, D_SQWC, D_RBSR, D_RBOR, D_STADR, D_ENABLER / D_ENABLEW.
//!
//! Modes: normal; source chain (DMAtag IDs refe, cnt, next, ref, refs,
//! call, ret, end; the ASR stack; TTE; the IRQ bit with TIE); destination
//! chain (cnts, cnt, end; tags come from the peripheral); interleave
//! (scratchpad channels, D_SQWC); stall control (D_CTRL.STS / STD with
//! D_STADR); MFIFO (fromSPR fills a ring buffer D_RBOR / D_RBSR that VIF1
//! or GIF drains in chain mode, D_STAT.MEIS when it runs empty).
//!
//! Timing: [`QW_PER_BUSCLK`] quadwords per BUSCLK for the whole DMAC; the
//! channels with work share it in [`SLICE_QW`]-quadword turns in channel
//! order. The scratchpad channels are burst channels: once one has data to
//! move it keeps the bus to the end of its block. A tag read costs one
//! quadword slot.

use std::collections::VecDeque;

use aruan_snap::{Reader, Writer};

use crate::bus::{Bus, RAM_MASK};

pub const CH_VIF0: usize = 0;
pub const CH_VIF1: usize = 1;
pub const CH_GIF: usize = 2;
pub const CH_IPU_FROM: usize = 3;
pub const CH_IPU_TO: usize = 4;
pub const CH_SIF0: usize = 5;
pub const CH_SIF1: usize = 6;
pub const CH_SIF2: usize = 7;
pub const CH_SPR_FROM: usize = 8;
pub const CH_SPR_TO: usize = 9;

pub const CH_BASE: [u32; 10] = [
    0x1000_8000,
    0x1000_9000,
    0x1000_A000,
    0x1000_B000,
    0x1000_B400,
    0x1000_C000,
    0x1000_C400,
    0x1000_C800,
    0x1000_D000,
    0x1000_D400,
];
pub const CH_NAMES: [&str; 10] = [
    "VIF0", "VIF1", "GIF", "fromIPU", "toIPU", "SIF0", "SIF1", "SIF2", "fromSPR", "toSPR",
];

// Channel register offsets.
pub const CHCR: u32 = 0x00;
pub const MADR: u32 = 0x10;
pub const QWC: u32 = 0x20;
pub const TADR: u32 = 0x30;
pub const ASR0: u32 = 0x40;
pub const ASR1: u32 = 0x50;
pub const SADR: u32 = 0x80;

pub const D_CTRL: u32 = 0x1000_E000;
pub const D_STAT: u32 = 0x1000_E010;
pub const D_PCR: u32 = 0x1000_E020;
pub const D_SQWC: u32 = 0x1000_E030;
pub const D_RBSR: u32 = 0x1000_E040;
pub const D_RBOR: u32 = 0x1000_E050;
pub const D_STADR: u32 = 0x1000_E060;
pub const D_ENABLER: u32 = 0x1000_F520;
pub const D_ENABLEW: u32 = 0x1000_F590;

// CHCR bits.
pub const CHCR_DIR: u32 = 1 << 0;
pub const CHCR_MOD: u32 = 3 << 2;
pub const CHCR_ASP: u32 = 3 << 4;
pub const CHCR_TTE: u32 = 1 << 6;
pub const CHCR_TIE: u32 = 1 << 7;
pub const CHCR_STR: u32 = 1 << 8;

pub const MOD_NORMAL: u32 = 0;
pub const MOD_CHAIN: u32 = 1;
pub const MOD_INTERLEAVE: u32 = 2;

// DMAtag IDs.
pub const TAG_REFE: u32 = 0;
pub const TAG_CNT: u32 = 1;
pub const TAG_NEXT: u32 = 2;
pub const TAG_REF: u32 = 3;
pub const TAG_REFS: u32 = 4;
pub const TAG_CALL: u32 = 5;
pub const TAG_RET: u32 = 6;
pub const TAG_END: u32 = 7;
/// Destination chain: cnts is ID 0.
pub const TAG_CNTS: u32 = 0;

// D_CTRL bits.
pub const CTRL_DMAE: u32 = 1 << 0;
pub const CTRL_RELE: u32 = 1 << 1;

// D_STAT bits.
pub const STAT_CIS: u32 = 0x3FF;
pub const STAT_SIS: u32 = 1 << 13;
pub const STAT_MEIS: u32 = 1 << 14;
pub const STAT_BEIS: u32 = 1 << 15;
pub const STAT_CIM: u32 = 0x3FF << 16;
pub const STAT_SIM: u32 = 1 << 29;
pub const STAT_MEIM: u32 = 1 << 30;
const STAT_CLEAR: u32 = STAT_CIS | STAT_SIS | STAT_MEIS | STAT_BEIS;
const STAT_TOGGLE: u32 = STAT_CIM | STAT_SIM | STAT_MEIM;

// D_PCR bits.
pub const PCR_CPC: u32 = 0x3FF;
pub const PCR_CDE: u32 = 0x3FF << 16;
pub const PCR_PCE: u32 = 1 << 31;

/// D_ENABLEW / D_ENABLER: CPND holds every transfer.
pub const ENABLE_CPND: u32 = 1 << 16;

/// Assumption: the DMAC moves one quadword per BUSCLK in total (its bus
/// is 128 bits wide at BUSCLK); per-channel overheads are not modelled.
pub const QW_PER_BUSCLK: u64 = 1;
/// Quadwords a channel moves before the next channel with work gets a
/// turn. Assumption: plain rotation in channel order (the priority
/// control D_PCR.PCE only enables / disables channels here).
pub const SLICE_QW: u32 = 8;
/// Assumption: a channel enabled while QWC = 0 in normal or interleave
/// mode ends at once (nothing is transferred).
pub const NORMAL_QWC0_ENDS: bool = true;
/// Assumption: stall control (D_CTRL.STD) holds the drain channel only
/// inside `refs` blocks, until MADR < D_STADR; the source channel
/// (D_CTRL.STS) updates D_STADR in normal mode and in `cnts` blocks.
pub const STALL_ONLY_REFS: bool = true;

/// What a started channel keeps of its source at most, and the longest
/// block of which it keeps more than the tag (all of VU0's micro memory).
const KEPT_QW: usize = 512;
const KEPT_BLOCK: u32 = 256;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Phase {
    #[default]
    Off,
    Data,
    Tag,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Channel {
    pub chcr: u32,
    pub madr: u32,
    pub qwc: u32,
    pub tadr: u32,
    pub asr: [u32; 2],
    pub sadr: u32,
    pub(crate) phase: Phase,
    /// The block in progress is the last one.
    pub(crate) end_after: bool,
    /// `cnt`: the next tag follows the data (TADR = MADR at the end).
    follow: bool,
    /// The block is under stall control (`refs` drain, `cnts` / normal
    /// source).
    pub(crate) stall_ctl: bool,
    /// The data of the block in progress lies in the MFIFO ring.
    pub(crate) in_ring: bool,
    /// Interleave: quadwords of the current TQWC block.
    il: u32,
    /// A stall has already been reported in D_STAT.SIS.
    pub(crate) sis_seen: bool,
    /// The tags and short blocks still to come, as memory held them when the
    /// channel started, with their addresses (see [`Bus::keep_sources`]).
    kept: VecDeque<(u32, [u32; 4])>,
    /// Busy writes are collecting a later program in the pend_* fields.
    held: bool,
    /// A later kick arrived while this channel was still running. The live
    /// transfer keeps its registers; the queued values start when it ends.
    pending: bool,
    pend_chcr: u32,
    pend_madr: u32,
    pend_qwc: u32,
    pend_tadr: u32,
    pend_sadr: u32,
    pend_asr: [u32; 2],
}

impl Channel {
    pub fn running(&self) -> bool {
        self.chcr & CHCR_STR != 0
    }
    pub(crate) fn mode(&self) -> u32 {
        (self.chcr & CHCR_MOD) >> 2
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Dmac {
    // Derived from CHCR. Only started channels can request bus slots.
    started: u16,
    pub ch: [Channel; 10],
    pub ctrl: u32,
    pub stat: u32,
    pub pcr: u32,
    pub sqwc: u32,
    pub rbsr: u32,
    pub rbor: u32,
    pub stadr: u32,
    pub enable: u32,
    /// EE cycles not yet turned into transfer slots.
    pub frac: u64,
    /// Quadwords VIF1 already has although their bus slots are still to come
    /// (see [`Bus::feed_ahead`]).
    pub(crate) fed: u32,
    /// VIF1's data goes to the pipe (see [`Bus::walk`]): channel 1 asks for
    /// slots of its own only in the other direction.
    pub(crate) walked: bool,
}

/// Does channel `c` move data to memory (peripheral -> RAM)?
pub fn to_memory(c: usize, chcr: u32) -> bool {
    match c {
        CH_VIF1 | CH_SIF2 => chcr & CHCR_DIR == 0,
        CH_IPU_FROM | CH_SIF0 | CH_SPR_FROM => true,
        _ => false,
    }
}

impl Dmac {
    pub fn new() -> Self {
        // D_ENABLER reset value sampled during RDRAM initialization.
        Self { enable: 0x1201, ..Self::default() }
    }

    /// The channels with STR set.
    pub(crate) fn started(&self) -> u16 { self.started }

    /// INT1 to the EE core.
    #[inline]
    pub fn int1(&self) -> bool {
        let s = self.stat;
        (s & STAT_CIS) & ((s & STAT_CIM) >> 16) != 0
            || (s & STAT_SIS != 0 && s & STAT_SIM != 0)
            || (s & STAT_MEIS != 0 && s & STAT_MEIM != 0)
            || s & STAT_BEIS != 0
    }

    /// CPCOND0: every channel selected in D_PCR.CPC has its CIS set.
    pub fn cpcond0(&self) -> bool {
        (!self.pcr | self.stat) & PCR_CPC == PCR_CPC
    }

    fn sts(&self) -> Option<usize> {
        match (self.ctrl >> 4) & 3 {
            1 => Some(CH_SIF0),
            2 => Some(CH_SPR_FROM),
            3 => Some(CH_IPU_FROM),
            _ => None,
        }
    }

    fn std(&self) -> Option<usize> {
        match (self.ctrl >> 6) & 3 {
            1 => Some(CH_VIF1),
            2 => Some(CH_GIF),
            3 => Some(CH_SIF1),
            _ => None,
        }
    }

    /// The MFIFO drain channel (D_CTRL.MFD), if any.
    pub fn mfifo_drain(&self) -> Option<usize> {
        match (self.ctrl >> 2) & 3 {
            2 => Some(CH_VIF1),
            3 => Some(CH_GIF),
            _ => None,
        }
    }

    /// An address inside the MFIFO ring.
    pub fn ring(&self, a: u32) -> u32 {
        (a & self.rbsr) | self.rbor
    }

    /// The ring address of `a` and the quadwords from there to the ring's
    /// end (0: an odd ring size or a ring outside plain RAM addresses, which
    /// move one quadword at a time).
    fn ring_span(&self, a: u32) -> (u32, u32) {
        let at = self.ring(a);
        let size = self.rbsr.wrapping_add(16);
        let plain = size.is_power_of_two() && self.rbor & self.rbsr == 0 && self.rbor % 16 == 0
            && at & 0x8000_000F == 0 && !in_vu_window(at);
        (at, if plain { (size - (at & self.rbsr)) / 16 } else { 0 })
    }

    pub fn runnable(&self, c: usize) -> bool {
        self.ctrl & CTRL_DMAE != 0
            && self.enable & ENABLE_CPND == 0
            && self.ch[c].running()
            && (self.pcr & PCR_PCE == 0 || self.pcr & (1 << (16 + c)) != 0)
    }

    fn finish(&mut self, c: usize) {
        let restart = self.ch[c].pending;
        {
            let ch = &mut self.ch[c];
            ch.chcr &= !CHCR_STR;
            self.started &= !(1 << c);
            ch.phase = Phase::Off;
            self.stat |= 1 << c;
        }
        if !restart {
            self.ch[c].held = false;
        }
        if restart {
            let ch = &mut self.ch[c];
            ch.held = false;
            ch.pending = false;
            ch.chcr = ch.pend_chcr;
            ch.madr = ch.pend_madr;
            ch.qwc = ch.pend_qwc;
            ch.tadr = ch.pend_tadr;
            ch.sadr = ch.pend_sadr;
            ch.asr = ch.pend_asr;
            if ch.running() {
                self.started |= 1 << c;
                self.start(c);
            }
        }
    }

    /// A channel was enabled (STR 0 -> 1): pick up where its registers
    /// say (QWC > 0 = data first, as for a resumed chain).
    fn start(&mut self, c: usize) {
        let ch = &mut self.ch[c];
        ch.kept.clear();
        let id = (ch.chcr >> 28) & 7;
        let irq = ch.chcr >> 31 != 0;
        let tie = ch.chcr & CHCR_TIE != 0;
        let mode = ch.mode();
        let to_mem = to_memory(c, ch.chcr);
        ch.follow = false;
        ch.in_ring = false;
        ch.sis_seen = false;
        ch.il = 0;
        let chain = mode == MOD_CHAIN && !(c == CH_VIF1 && to_mem);
        if chain {
            if to_mem {
                ch.end_after = id == TAG_END || (irq && tie);
                ch.stall_ctl = id == TAG_CNTS;
            } else {
                ch.end_after = id == TAG_REFE || id == TAG_END || (irq && tie);
                ch.follow = id == TAG_CNT;
                ch.stall_ctl = id == TAG_REFS;
            }
            ch.phase = if ch.qwc > 0 { Phase::Data } else { Phase::Tag };
        } else {
            ch.end_after = true;
            ch.stall_ctl = to_mem;
            ch.phase = Phase::Data;
            if ch.qwc == 0 && NORMAL_QWC0_ENDS {
                self.finish(c);
            }
        }
    }

    pub fn read(&self, addr: u32) -> u32 {
        match addr & !0xF {
            D_CTRL => return self.ctrl,
            D_STAT => return self.stat,
            D_PCR => return self.pcr,
            D_SQWC => return self.sqwc,
            D_RBSR => return self.rbsr,
            D_RBOR => return self.rbor,
            D_STADR => return self.stadr,
            D_ENABLER | D_ENABLEW => return self.enable,
            _ => {}
        }
        let Some(c) = channel_of(addr) else { return 0 };
        let ch = &self.ch[c];
        match addr & 0xF0 {
            CHCR => ch.chcr,
            MADR => ch.madr,
            QWC => ch.qwc,
            TADR => ch.tadr,
            ASR0 => ch.asr[0],
            ASR1 => ch.asr[1],
            SADR => ch.sadr,
            _ => 0,
        }
    }

    /// Register write; true when a channel was started (the machine then
    /// services the DMAC promptly).
    pub fn write(&mut self, addr: u32, v: u32) -> bool {
        match addr & !0xF {
            D_CTRL => {
                self.ctrl = v & 0x7FF;
                return true;
            }
            D_STAT => {
                self.stat = (self.stat & !(v & STAT_CLEAR)) ^ (v & STAT_TOGGLE);
                return false;
            }
            D_PCR => {
                self.pcr = v & (PCR_CPC | PCR_CDE | PCR_PCE);
                return true;
            }
            D_SQWC => {
                self.sqwc = v & 0x00FF_00FF;
                return false;
            }
            D_RBSR => {
                self.rbsr = v & 0x7FFF_FFF0;
                return false;
            }
            D_RBOR => {
                self.rbor = v & 0x7FFF_FFF0;
                return false;
            }
            D_STADR => {
                self.stadr = v & 0x7FFF_FFF0;
                return true;
            }
            D_ENABLEW => {
                self.enable = v;
                return true;
            }
            D_ENABLER => return false,
            _ => {}
        }
        let Some(c) = channel_of(addr) else {
            return false;
        };
        let running = self.ch[c].running();
        // Address, count, and CHCR fields other than STR are writable only
        // while the channel is stopped. A second kick while STR is set is
        // held until the live transfer ends, then started with those values.
        if running {
            let ch = &mut self.ch[c];
            // A live STR write is not a second GIF kick. In particular a
            // change to TTE while the FIFO drains must not replay the tail
            // of a normal transfer as if it started with another GIFtag.
            // A separately staged address/count can still queue a transfer.
            if !ch.held && addr & 0xF0 == CHCR
                && (v == ch.chcr || c == CH_GIF && v & CHCR_STR != 0)
            {
                return false;
            }
            if !ch.held {
                ch.pend_chcr = ch.chcr;
                ch.pend_madr = ch.madr;
                ch.pend_qwc = ch.qwc;
                ch.pend_tadr = ch.tadr;
                ch.pend_sadr = ch.sadr;
                ch.pend_asr = ch.asr;
                ch.held = true;
            }
            match addr & 0xF0 {
                CHCR => {
                    if v & CHCR_STR == 0 {
                        ch.held = false;
                        ch.pending = false;
                        // The rest of the word is not taken: software stops
                        // a chain with a bare mode and direction, reads the
                        // register back and goes on with the tag it finds
                        // there (Valkyrie Profile 2's movies: without it the
                        // chain ended after the block it was stopped in).
                        ch.chcr &= !CHCR_STR;
                        self.started &= !(1 << c);
                        ch.phase = Phase::Off;
                        if c == CH_VIF1 { self.fed = 0; }
                    } else {
                        ch.pend_chcr = v;
                        ch.pending = true;
                    }
                }
                MADR if matches!(c, CH_SPR_TO | CH_SPR_FROM) => {
                    // SPR-channel MADR exposes the aligned physical address;
                    // the guest's high-bit SPR alias is stripped on readback.
                    ch.pend_madr = v & 0x7FFF_FFF0;
                }
                MADR => ch.pend_madr = v & 0xFFFF_FFF0,
                QWC => ch.pend_qwc = v & 0xFFFF,
                TADR => ch.pend_tadr = v & 0xFFFF_FFF0,
                ASR0 => ch.pend_asr[0] = v & 0xFFFF_FFF0,
                ASR1 => ch.pend_asr[1] = v & 0xFFFF_FFF0,
                SADR => ch.pend_sadr = v & 0x3FF0,
                _ => {}
            }
            return false;
        }
        let ch = &mut self.ch[c];
        match addr & 0xF0 {
            CHCR => {
                let was = ch.running();
                ch.chcr = v;
                if ch.running() { self.started |= 1 << c; } else { self.started &= !(1 << c); }
                if !was && ch.running() {
                    self.start(c);
                    return true;
                }
                if !ch.running() {
                    ch.phase = Phase::Off;
                }
            }
            MADR if matches!(c, CH_SPR_TO | CH_SPR_FROM) => ch.madr = v & 0x7FFF_FFF0,
            MADR => ch.madr = v & 0xFFFF_FFF0,
            QWC => ch.qwc = v & 0xFFFF,
            TADR => ch.tadr = v & 0xFFFF_FFF0,
            ASR0 => ch.asr[0] = v & 0xFFFF_FFF0,
            ASR1 => ch.asr[1] = v & 0xFFFF_FFF0,
            SADR => ch.sadr = v & 0x3FF0,
            _ => {}
        }
        false
    }

    pub fn save(&self, w: &mut Writer) {
        for ch in &self.ch {
            for v in [
                ch.chcr, ch.madr, ch.qwc, ch.tadr, ch.asr[0], ch.asr[1], ch.sadr,
            ] {
                w.u32(v);
            }
            w.u8(ch.phase as u8);
            w.bool(ch.end_after);
            w.bool(ch.follow);
            w.bool(ch.stall_ctl);
            w.bool(ch.in_ring);
            w.u32(ch.il);
            // Bits 1 and 2 announce a held program; states without one keep
            // the old layout.
            w.u8(ch.sis_seen as u8 | (ch.held as u8) << 1 | (ch.pending as u8) << 2
                | (!ch.kept.is_empty() as u8) << 3);
            if ch.held {
                for v in [
                    ch.pend_chcr, ch.pend_madr, ch.pend_qwc, ch.pend_tadr,
                    ch.pend_asr[0], ch.pend_asr[1], ch.pend_sadr,
                ] {
                    w.u32(v);
                }
            }
            if !ch.kept.is_empty() {
                w.u32(ch.kept.len() as u32);
                for (a, q) in &ch.kept {
                    w.u32(*a);
                    for v in q { w.u32(*v); }
                }
            }
        }
        for v in [
            self.ctrl,
            self.stat,
            self.pcr,
            self.sqwc,
            self.rbsr,
            self.rbor,
            self.stadr,
            self.enable,
        ] {
            w.u32(v);
        }
        w.u64(self.frac | (self.fed as u64) << 32);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        for ch in self.ch.iter_mut() {
            ch.chcr = r.u32()?;
            ch.madr = r.u32()?;
            ch.qwc = r.u32()? & 0xFFFF;
            ch.tadr = r.u32()?;
            ch.asr = [r.u32()?, r.u32()?];
            ch.sadr = r.u32()? & 0x3FF0;
            ch.phase = match r.u8()? {
                0 => Phase::Off,
                1 => Phase::Data,
                2 => Phase::Tag,
                _ => return Err("dmac: bad channel phase".into()),
            };
            ch.end_after = r.bool()?;
            ch.follow = r.bool()?;
            ch.stall_ctl = r.bool()?;
            ch.in_ring = r.bool()?;
            ch.il = r.u32()?;
            let flags = r.u8()?;
            ch.sis_seen = flags & 1 != 0;
            ch.held = flags & 2 != 0;
            ch.pending = ch.held && flags & 4 != 0;
            if ch.held {
                ch.pend_chcr = r.u32()?;
                ch.pend_madr = r.u32()?;
                ch.pend_qwc = r.u32()? & 0xFFFF;
                ch.pend_tadr = r.u32()?;
                ch.pend_asr = [r.u32()?, r.u32()?];
                ch.pend_sadr = r.u32()? & 0x3FF0;
            }
            ch.kept.clear();
            if flags & 8 != 0 {
                for _ in 0..r.u32()?.min(KEPT_QW as u32) {
                    ch.kept.push_back((r.u32()?, [r.u32()?, r.u32()?, r.u32()?, r.u32()?]));
                }
            }
        }
        self.ctrl = r.u32()?;
        self.stat = r.u32()?;
        self.pcr = r.u32()?;
        self.sqwc = r.u32()?;
        self.rbsr = r.u32()?;
        self.rbor = r.u32()?;
        self.stadr = r.u32()?;
        self.enable = r.u32()?;
        let frac = r.u64()?;
        (self.frac, self.fed) = (frac & 0xFFFF_FFFF, (frac >> 32) as u32);
        self.started = self.ch.iter().enumerate().fold(0, |mask, (c, ch)|
            mask | ((ch.running() as u16) << c));
        Ok(())
    }
}

/// Channel whose register block holds `addr`.
pub fn channel_of(addr: u32) -> Option<usize> {
    let base = addr & !0xFF;
    CH_BASE.iter().position(|&b| b == base)
}

// ---- the transfer engine ----------------------------------------------

fn rd_qw(b: &[u8], o: usize) -> [u32; 4] {
    std::array::from_fn(|i| u32::from_le_bytes(b[o + i * 4..o + i * 4 + 4].try_into().unwrap()))
}

fn wr_qw(b: &mut [u8], o: usize, q: [u32; 4]) {
    for (i, w) in q.iter().enumerate() {
        b[o + i * 4..o + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
}

/// A DMAC address (bit 31 clear) in the VU memory windows of the physical
/// map, 0x1100_0000-0x1100_FFFF (VU0 / VU1 micro and data memory).
pub(crate) fn in_vu_window(a: u32) -> bool {
    a & 0xFFFF_0000 == crate::bus::VU_BASE
}

impl Bus {
    /// A quadword at a DMAC address: bit 31 selects the scratchpad; the VU
    /// memory windows are VU memory, as on the EE's physical map (measured:
    /// Contra copies VU0 data memory to the scratchpad with toSPR from
    /// 0x1100_4000). Assumption: other addresses wrap into main memory.
    pub fn dma_read(&mut self, spr: &[u8], a: u32) -> [u32; 4] {
        if a & 0x8000_0000 != 0 {
            rd_qw(spr, (a & 0x3FF0) as usize)
        } else if in_vu_window(a) {
            rd_qw(&self.vu_read::<16>(a & !0xF), 0)
        } else {
            rd_qw(&self.ram, (a & RAM_MASK & !0xF) as usize)
        }
    }

    pub fn dma_write(&mut self, spr: &mut [u8], a: u32, q: [u32; 4]) {
        if a & 0x8000_0000 != 0 {
            wr_qw(spr, (a & 0x3FF0) as usize, q)
        } else if in_vu_window(a) {
            let mut b = [0u8; 16];
            wr_qw(&mut b, 0, q);
            self.vu_write(a & !0xF, &b);
        } else {
            wr_qw(self.ram.write_span((a & RAM_MASK & !0xF) as usize,16), 0, q)
        }
    }

    /// Channels of the mask `new` just started. The DMAC reads memory, not
    /// the EE's data cache: what the EE stores from now on it sees once the
    /// game writes the cache back, and a game does so when the channel is
    /// through. Our EE stores to memory at once, so a chain built in the
    /// place of the running one would come out of the two mixed (Jak and
    /// Daxter: the second of two VU0 programs never arrived). The first tags
    /// and short blocks are therefore read now, and move at their time.
    ///
    /// The scratchpad is not cached. VIF1 has its own schedule, the MFIFO
    /// and stall control follow a producer, and so do blocks another channel
    /// is still writing.
    pub(crate) fn keep_sources(&mut self, new: u16) {
        const WRITERS: u16 = 1 << CH_SPR_FROM | 1 << CH_IPU_FROM;
        if new & WRITERS != 0 {
            for ch in &mut self.dmac.ch { ch.kept.clear(); }
        }
        if self.dmac.started & WRITERS != 0 { return; }
        for c in [CH_VIF0, CH_GIF, CH_SPR_TO] {
            if new & 1 << c == 0 || self.dmac.mfifo_drain() == Some(c) || self.dmac.std() == Some(c)
                || !matches!(self.dmac.ch[c].mode(), MOD_NORMAL | MOD_CHAIN) { continue; }
            let live = self.dmac.ch[c].clone();
            let mut kept = std::mem::take(&mut self.dmac.ch[c].kept);
            let plain = |a: u32| a & 0x8000_0000 == 0 && !in_vu_window(a);
            loop {
                let ch = &mut self.dmac.ch[c];
                if ch.phase == Phase::Data {
                    if ch.qwc <= KEPT_BLOCK {
                        for i in 0..ch.qwc {
                            let a = ch.madr.wrapping_add(16 * i);
                            if !plain(a) || kept.len() == KEPT_QW { break; }
                            kept.push_back((a, rd_qw(&self.ram, (a & RAM_MASK & !0xF) as usize)));
                        }
                    }
                    if ch.end_after || ch.mode() != MOD_CHAIN { break; }
                    if ch.follow { ch.tadr = ch.madr.wrapping_add(16 * ch.qwc); }
                }
                let a = ch.tadr;
                if !plain(a) || kept.len() == KEPT_QW { break; }
                let q = rd_qw(&self.ram, (a & RAM_MASK & !0xF) as usize);
                kept.push_back((a, q));
                self.dmac.take_tag(c, q, a, false);
            }
            self.dmac.ch[c] = Channel { kept, ..live };
        }
    }

    /// The quadword channel `c` reads next, from `a`.
    fn source(&mut self, c: usize, spr: &[u8], a: u32) -> [u32; 4] {
        let kept = &mut self.dmac.ch[c].kept;
        if kept.front().is_some_and(|k| k.0 == a) { return kept.pop_front().unwrap().1; }
        self.dma_read(spr, a)
    }

    /// A running channel addresses VU1 memory: VU1 stays on the emulation
    /// thread while it moves (the parallel VU1 window lends VU1 away).
    /// Only started channels can address anything.
    pub(crate) fn dma_reaches_vu1(&self) -> bool {
        let mut active = self.dmac.started;
        while active != 0 {
            let c = active.trailing_zeros() as usize;
            active &= active - 1;
            let ch = &self.dmac.ch[c];
            if ch.running()
                && [ch.madr, ch.tadr].iter()
                    .any(|&a| a & 0x8000_0000 == 0 && a & 0xFFFF_8000 == crate::bus::VU1_MICRO)
            {
                return true;
            }
        }
        false
    }

    /// The peripheral of a memory -> peripheral channel takes a quadword.
    fn dev_ready(&self, c: usize) -> bool {
        match c {
            CH_VIF0 => self.vif0.can_accept(),
            CH_VIF1 => self.vif1.can_accept(),
            CH_GIF => self.gif.p3_can_accept(),
            CH_SIF1 => self.sif.fifo1_room(4),
            CH_IPU_TO => self.ipu.room(),
            _ => true,
        }
    }

    fn dev_push(&mut self, c: usize, spr: &mut [u8], q: [u32; 4], tag: bool) {
        match c {
            CH_VIF0 if tag => self.vif0.push_tag(q),
            CH_VIF0 => self.vif0.push(q),
            CH_VIF1 if tag => self.vif1.push_tag(q),
            CH_VIF1 => self.vif1.push(q),
            CH_GIF => self.gif.p3.push_back(q),
            CH_IPU_TO => self.ipu_push(q.iter().rev().fold(0u128, |v, &x| v << 32 | x as u128)),
            CH_SIF1 => self.sif.fifo1.extend(q),
            CH_SPR_TO => {
                let ch = &mut self.dmac.ch[CH_SPR_TO];
                wr_qw(spr, ch.sadr as usize, q);
                ch.sadr = (ch.sadr + 16) & 0x3FF0;
            }
            _ => {}
        }
    }

    fn dev_pop(&mut self, c: usize, spr: &[u8]) -> Option<[u32; 4]> {
        match c {
            CH_VIF1 => {
                // VIF1 FIFO reversed: GS local -> host data.
                let lo = self.gs.read_transfer()?;
                let hi = self.gs.read_transfer().unwrap_or(0);
                Some([lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32])
            }
            CH_SIF0 => self.sif.pop0_qword(),
            CH_SPR_FROM => {
                let ch = &mut self.dmac.ch[CH_SPR_FROM];
                let q = rd_qw(spr, ch.sadr as usize);
                ch.sadr = (ch.sadr + 16) & 0x3FF0;
                Some(q)
            }
            CH_IPU_FROM => {
                let v = self.ipu_pop()?;
                Some(std::array::from_fn(|i| (v >> (32 * i)) as u32))
            }
            _ => None,
        }
    }

    /// Assumption: TTE sends the tag quadword to VIF0 / VIF1 (upper 64
    /// bits as two VIFcodes), to SIF1 (whole quadword: its upper half
    /// carries the IOP's tag) and to toSPR (whole quadword, stored ahead
    /// of the block's data; measured: Jak and Daxter runs toSPR chains with
    /// TTE; with the tags stored its scratchpad loop stays inside the 16
    /// KiB and the game runs on, without them it reads past 0x7000_4000);
    /// other channels do not transfer tags.
    fn tte_applies(c: usize) -> bool {
        matches!(c, CH_VIF0 | CH_VIF1 | CH_SIF1 | CH_SPR_TO)
    }

    /// Runs the DMAC for `slots` quadword slots; returns the slots used.
    #[inline]
    pub(crate) fn dma_requests(&self) -> u16 {
        let mut active = self.dmac.started;
        if self.dmac.walked && !to_memory(CH_VIF1, self.dmac.ch[CH_VIF1].chcr) { active &= !(1 << CH_VIF1); }
        // A destination chain sleeps until the IOP supplies a quadword.
        // Zero-length data phases must still retire without any FIFO data.
        if active & (1 << CH_SIF0) != 0 && self.sif.fifo0.len() < 4 {
            let ch = &self.dmac.ch[CH_SIF0];
            if ch.phase == Phase::Tag || ch.qwc != 0 { active &= !(1 << CH_SIF0); }
        }
        // from-IPU sleeps while the decoder is waiting for input. Tags and
        // a finished block still run; new FIFO data clears the wait.
        if active & (1 << CH_IPU_FROM) != 0 && self.ipu.from_waiting() {
            let ch = &self.dmac.ch[CH_IPU_FROM];
            if ch.phase == Phase::Data && ch.qwc != 0 {
                active &= !(1 << CH_IPU_FROM);
            }
        }
        active
    }

    /// Limit EE run-ahead while a DMA can sample or replace shared data.
    /// This schedules a visit, never an extra bus slot. A tag can change
    /// the source, destination or length, so reconsider after fetching it.
    #[inline]
    pub(crate) fn dma_service_limit(&self, limit: u64) -> u64 {
        // VIF1 has a separate FIFO / VU1 deadline and image prefetch.
        let mut active = self.dma_requests() & !(1 << CH_VIF1);
        let v = &self.dmac.ch[CH_VIF1];
        if v.running() && (v.madr | v.tadr) & 0x8000_0000 != 0 && !self.dmac.walked {
            active |= 1 << CH_VIF1;
        }
        // A scratchpad copy keeps the bus to the end of its block (see
        // `dma_run`): what the other channels wait to do, a tag that takes
        // one slot for instance, needs no visit before that.
        if let Some(c) = [CH_SPR_FROM, CH_SPR_TO].into_iter().find(|&c| {
            let ch = &self.dmac.ch[c];
            active & 1 << c != 0 && ch.phase == Phase::Data && ch.qwc != 0 && self.dmac.runnable(c)
        }) {
            active = 1 << c;
        }
        // The slots until each of them has had its turn.
        let mut turns = 0;
        let (mut burst, mut others) = (false, false);
        while active != 0 {
            let c = active.trailing_zeros() as usize;
            active &= active - 1;
            if !self.dmac.runnable(c) { continue; }
            let ch = &self.dmac.ch[c];
            let tag = ch.phase == Phase::Tag;
            let source = if tag { ch.tadr } else { ch.madr };
            // Ordinary SIF/IPU streams use the receiver's own schedule.
            // A transfer involving the scratchpad cannot wait that long.
            if !matches!(c, CH_SPR_FROM | CH_SPR_TO | CH_GIF | CH_VIF0)
                && source & 0x8000_0000 == 0 { continue; }
            if (!tag || ch.chcr & CHCR_TTE != 0 && Self::tte_applies(c))
                && !to_memory(c, ch.chcr) && !self.dev_ready(c) { continue; }
            turns += if tag {
                1
            } else if c == CH_SPR_TO && ch.mode() == MOD_NORMAL && !ch.stall_ctl
                && source <= crate::bus::RAM_SIZE as u32 - 1024 && ch.sadr <= 0x3ff0
                && self.dmac.started & (1 << CH_SPR_FROM) == 0
            {
                // RAM -> scratchpad has burst priority in dma_run. Stop
                // at completion, at the wrap, or after at most 1 KiB.
                // Keep short turns for chains and scratchpad sources.
                let room = (0x4000 - ch.sadr) / 16;
                ch.qwc.clamp(1, room.min(64))
            } else {
                ch.qwc.clamp(1, SLICE_QW)
            };
            burst = matches!(c, CH_SPR_FROM | CH_SPR_TO) && !tag && ch.qwc != 0;
            others |= c != CH_VIF1;
        }
        if turns == 0 { return limit; }
        // Each visit begins with the lowest channel again. One that ended
        // before a scratchpad channel's turn would leave it without the
        // bus for as long as VIF1 has data.
        let v = &self.dmac.ch[CH_VIF1];
        if others && !burst && self.dma_requests() & 1 << CH_VIF1 != 0 && self.dmac.runnable(CH_VIF1)
            && !self.vif1_payload_blocked()
        {
            turns += if v.phase == Phase::Data { v.qwc.min(SLICE_QW) } else { SLICE_QW };
        }
        let cycles = (turns as u64 * crate::timer::EE_PER_BUSCLK)
            .saturating_sub(self.dmac.frac).div_ceil(QW_PER_BUSCLK);
        limit.min(cycles.max(1))
    }

    // Only the forward payload phase blocks on a full VIF1 FIFO.
    // Tags, reverse transfers and zero-length blocks still need service.
    pub(crate) fn vif1_payload_blocked(&self) -> bool {
        let ch = &self.dmac.ch[CH_VIF1];
        ch.phase == Phase::Data && ch.qwc != 0 && !ch.stall_ctl
            && !to_memory(CH_VIF1, ch.chcr)
            && !self.vif1.can_accept()
    }

    /// VIF1 waits for VU1 behind a full FIFO, and so does every other
    /// running channel for something that cannot come before that: PATH3
    /// opens its mask through VIF1, and the IPU takes no input between
    /// commands. No channel reads memory until VU1 stops.
    pub(crate) fn dma_held_by_vu1(&self) -> bool {
        // Most calls are not in this wait state. Reject those before
        // assembling the active request mask or inspecting other devices.
        if self.dmac.started & (1 << CH_VIF1) == 0
            || !self.vu1.running()
            || !self.vif1.waiting_on_vector()
            || self.vif1.can_accept()
        {
            return false;
        }

        let others = self.dma_requests() & !(1 << CH_VIF1);
        let full = |c: usize| {
            let ch = &self.dmac.ch[c];
            ch.phase == Phase::Data && ch.qwc != 0 && !self.dev_ready(c)
        };
        others & !(1 << CH_GIF | 1 << CH_IPU_TO) == 0
            && (others & 1 << CH_GIF == 0 || full(CH_GIF) && self.gif.p3_held())
            && (others & 1 << CH_IPU_TO == 0 || full(CH_IPU_TO) && !self.ipu.converting())
    }

    /// The bus brings the IPU a quadword per cycle, so a channel just started
    /// has the first bits there before the CPU is back from starting it,
    /// whatever else is on the bus. The FIFO is therefore filled ahead of the
    /// other channels, even when no slot has gone by since the last look.
    /// Movie players clear the IPU, start the channel and read IPU_CMD for the
    /// first start code without waiting for it. With the few slots of that
    /// moment gone to a GIF or VIF1 upload it read 0; the player stepped past
    /// the picture's start code, ran on into the next picture and waited for
    /// good for bits nobody was going to send (Neo Contra's floor display in
    /// the first mission).
    pub(crate) fn fill_ipu(&mut self, spr: &mut [u8]) -> u64 {
        let mut used = 0;
        while self.dmac.started & 1 << CH_IPU_TO != 0 && self.dmac.runnable(CH_IPU_TO) && self.ipu.room() {
            let n = self.ch_run(CH_IPU_TO, spr, 1);
            if n == 0 { break; }
            used += n as u64;
        }
        used
    }

    pub fn dma_run(&mut self, spr: &mut [u8], slots: u64) -> u64 {
        let mut left = slots.saturating_sub(self.fill_ipu(spr));
        while left > 0 {
            let mut any = false;
            let mut active = self.dma_requests();
            // Silent Hill 2 copies VU0's results to the scratchpad and at
            // once lets VIF0 unpack the next model over them: the copy, a
            // burst, is through before VIF0 gets the bus.
            for c in [CH_SPR_FROM, CH_SPR_TO] {
                let ch = &self.dmac.ch[c];
                if active & 1 << c == 0 || ch.phase != Phase::Data || !self.dmac.runnable(c) { continue; }
                if ch.qwc == 0 {
                    // The end of a block moves nothing and waits for no
                    // slot, however busy the bus is.
                    self.block_done(c);
                    any = true;
                    active = self.dma_requests();
                } else {
                    let n = self.ch_run(c, spr, left.min(ch.qwc as u64) as u32);
                    any |= n > 0;
                    left -= n as u64;
                    if left == 0 { return slots; }
                }
            }
            // With VIF1 alone there is no intervening channel to arbitrate.
            // Transfer up to a FIFO per turn, still charging each tag and
            // respecting the caller's slot deadline and channel stalls.
            let turn = if active == 1 << CH_VIF1 {
                crate::vif::VIF1_FIFO_QW as u32
            } else { SLICE_QW };
            while active != 0 {
                let c = active.trailing_zeros() as usize;
                active &= active - 1;
                if !self.dmac.runnable(c) {
                    continue;
                }
                let n = self.ch_run(c, spr, left.min(turn as u64) as u32);
                if n > 0 {
                    any = true;
                    left -= n as u64;
                    if left == 0 {
                        break;
                    }
                }
            }
            if !any {
                break;
            }
        }
        slots - left
    }

    /// VIF1 alone has the bus and all it moves for the next `slots` at least
    /// is texture data (DIRECT, inside an IMAGE tag) with VU1 idle: hands that
    /// over now. The transfer takes as long as ever, only nobody has to look
    /// at it every 16 quadwords. The last of them always go the ordinary way,
    /// so the block, the VIF command and the tag end at their own times.
    pub(crate) fn feed_ahead(&mut self, slots: u64) {
        let ch = &self.dmac.ch[CH_VIF1];
        if self.dmac.fed != 0 || self.dma_requests() != 1 << CH_VIF1 || !self.dmac.runnable(CH_VIF1)
            || ch.phase != Phase::Data || ch.stall_ctl || ch.in_ring || to_memory(CH_VIF1, ch.chcr)
            || ch.madr & 0x8000_0000 != 0 || self.vu1.running() || self.gs.stalled() { return; }
        const REST: u32 = crate::vif::VIF1_FIFO_QW as u32;
        let left = ch.qwc.min(self.vif1.direct_left()).min(self.gif.p2_image_left());
        let n = left.saturating_sub(REST).min(slots as u32);
        let from = (ch.madr & !15) as usize;
        let to = from + n as usize * 16;
        if n < REST || to > crate::bus::RAM_SIZE { return; }
        self.gif.p2.extend(self.ram[from..to].chunks_exact(16).map(|q| rd_qw(q, 0)));
        self.vif1.direct_done(n);
        self.gif.service(&mut self.gs);
        let ch = &mut self.dmac.ch[CH_VIF1];
        ch.sis_seen = false;
        ch.madr += n * 16;
        ch.qwc -= n;
        self.dmac.fed = n;
    }

    /// Moves up to `max` quadwords on channel `c`; returns slots used.
    pub(crate) fn ch_run(&mut self, c: usize, spr: &mut [u8], max: u32) -> u32 {
        let mut used = 0;
        if c == CH_VIF1 && self.dmac.fed != 0 {
            used = self.dmac.fed.min(max);
            self.dmac.fed -= used;
        }
        while used < max && self.dmac.ch[c].running() {
            let ch = &self.dmac.ch[c];
            let to_mem = to_memory(c, ch.chcr);
            match ch.phase {
                Phase::Off => break,
                Phase::Tag => {
                    let ok = if to_mem {
                        self.dst_tag(c, spr)
                    } else {
                        self.src_tag(c, spr)
                    };
                    if !ok {
                        break;
                    }
                    used += 1;
                }
                Phase::Data => {
                    if ch.qwc == 0 {
                        self.block_done(c);
                        continue;
                    }
                    // What was kept of the block moves one by one.
                    let kept = ch.kept.front().is_some_and(|k| k.0 == ch.madr);
                    // Forward VIF1 and GIF payloads only append to their FIFOs.
                    // Keep the channel turn, tag, FIFO and mapping boundaries.
                    // The MFIFO drain stops at the producer's fill pointer.
                    let (madr, room) = if ch.in_ring && self.dmac.mfifo_drain() == Some(c) {
                        let (at, end) = self.dmac.ring_span(ch.madr);
                        let fill = self.dmac.ring(self.dmac.ch[CH_SPR_FROM].madr);
                        let ready = fill.wrapping_sub(at) & self.dmac.rbsr;
                        (at, if at == ch.madr { end.min(ready / 16) } else { 0 })
                    } else { (ch.madr, u32::MAX) };
                    if matches!(c, CH_VIF1 | CH_GIF) && !to_mem && !ch.stall_ctl && room > 1
                        && ch.qwc > 1 && max - used > 1 && !in_vu_window(ch.madr) && !kept
                    {
                        let space = if c == CH_GIF {
                            crate::machine::gif::GIF_FIFO_QW.saturating_sub(self.gif.p3.len())
                        } else {
                            (crate::vif::VIF1_FIFO_QW * 4).saturating_sub(self.vif1.fifo.len()) / 4
                        };
                        if space == 0 { break; }
                        let (mem, offset) = if ch.madr & 0x8000_0000 != 0 {
                            (&spr[..], (ch.madr & 0x3ff0) as usize)
                        } else {
                            (&self.ram[..], (ch.madr & RAM_MASK & !15) as usize)
                        };
                        let mut n = space.min(ch.qwc.min(max - used).min(room) as usize)
                            .min((mem.len() - offset) / 16);
                        // VU memory can interrupt a mirrored RAM span.
                        if ch.madr < crate::bus::VU_BASE {
                            n = n.min(((crate::bus::VU_BASE - (ch.madr & !15)) / 16) as usize);
                        }
                        let bytes = &mem[offset..offset + n * 16];
                        if c == CH_GIF {
                            self.gif.p3.extend(bytes.chunks_exact(16).map(|q| rd_qw(q, 0)));
                        } else if cfg!(target_endian="little") && bytes.as_ptr().cast::<u32>().is_aligned() {
                            // SAFETY: an aligned, integral number of initialized
                            // words. The FIFO owns its copy before RAM is reused.
                            let words = unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<u32>(),n*4) };
                            self.vif1.fifo.push_slice(words);
                        } else {
                            self.vif1.fifo.extend(bytes.chunks_exact(4)
                                .map(|w| u32::from_le_bytes(w.try_into().unwrap())));
                        }
                        let next = madr.wrapping_add(n as u32 * 16);
                        let next = if room != u32::MAX { self.dmac.ring(next) } else { next };
                        let ch = &mut self.dmac.ch[c];
                        ch.sis_seen = false;
                        ch.madr = next;
                        ch.qwc -= n as u32;
                        used += n as u32;
                        continue;
                    }
                    // Scratchpad <-> RAM: one copy up to the end of the turn,
                    // the block, the MFIFO ring or either memory. Interleaved
                    // transfers and stall-controlled reads keep the single step.
                    #[cfg(feature = "debug")]
                    let bulk = self.ram.debug.is_none();
                    #[cfg(not(feature = "debug"))]
                    let bulk = true;
                    if bulk && matches!(c, CH_SPR_FROM | CH_SPR_TO) && ch.qwc > 1 && max - used > 1
                        && ch.mode() != MOD_INTERLEAVE && ch.madr & 0x8000_0000 == 0
                        && !in_vu_window(ch.madr) && ch.sadr & !0x3FF0 == 0
                        && (to_mem || (!ch.stall_ctl && !ch.in_ring && !kept))
                    {
                        let ring = to_mem && self.dmac.mfifo_drain().is_some();
                        let (madr, room) = if ring { self.dmac.ring_span(ch.madr) } else { (ch.madr, u32::MAX) };
                        let off = (madr & RAM_MASK & !15) as usize;
                        let at = ch.sadr as usize;
                        let mut n = (ch.qwc.min(max - used).min(room) as usize)
                            .min((self.ram.len() - off) / 16)
                            .min((spr.len() - at) / 16);
                        if madr < crate::bus::VU_BASE {
                            n = n.min(((crate::bus::VU_BASE - (madr & !15)) / 16) as usize);
                        }
                        if n > 1 {
                            if to_mem {
                                self.ram.write_span(off, n * 16).copy_from_slice(&spr[at..at + n * 16]);
                            } else {
                                spr[at..at + n * 16].copy_from_slice(&self.ram[off..off + n * 16]);
                            }
                            let is_sts = to_mem && self.dmac.sts() == Some(c);
                            let next = madr.wrapping_add(16 * n as u32);
                            let next = if ring { self.dmac.ring(next) } else { next };
                            let ch = &mut self.dmac.ch[c];
                            if !to_mem { ch.sis_seen = false; }
                            ch.sadr = (ch.sadr + 16 * n as u32) & 0x3FF0;
                            ch.madr = next;
                            ch.qwc -= n as u32;
                            if is_sts && ch.stall_ctl {
                                self.dmac.stadr = ch.madr & 0x7FFF_FFF0;
                            }
                            used += n as u32;
                            continue;
                        }
                    }
                    // IPU output to RAM: the quadwords the decoder does not
                    // react to (see Ipu::idle_output) move as one copy.
                    if bulk && c == CH_IPU_FROM && to_mem && ch.madr & 0x8000_0000 == 0 && max - used > 1
                        && !in_vu_window(ch.madr)
                    {
                        let off = (ch.madr & RAM_MASK & !15) as usize;
                        let n = self.ipu.idle_output()
                            .min(ch.qwc.min(max - used) as usize)
                            .min((self.ram.len() - off) / 16);
                        if n > 1 {
                            self.ipu.take_output(n, self.ram.write_span(off, n * 16));
                            let next = ch.madr.wrapping_add(16 * n as u32);
                            let is_sts = self.dmac.sts() == Some(c);
                            let ch = &mut self.dmac.ch[c];
                            ch.madr = next;
                            ch.qwc -= n as u32;
                            if is_sts && ch.stall_ctl {
                                self.dmac.stadr = next & 0x7FFF_FFF0;
                            }
                            used += n as u32;
                            continue;
                        }
                    }
                    let ok = if to_mem {
                        self.data_in(c, spr)
                    } else {
                        self.data_out(c, spr)
                    };
                    if !ok {
                        break;
                    }
                    used += 1;
                }
            }
        }
        used
    }

    pub(crate) fn block_done(&mut self, c: usize) {
        let mode = self.dmac.ch[c].mode();
        let chain = mode == MOD_CHAIN && !(c == CH_VIF1 && to_memory(c, self.dmac.ch[c].chcr));
        let ch = &mut self.dmac.ch[c];
        if ch.end_after || !chain {
            if ch.follow {
                ch.tadr = ch.madr;
            }
            self.dmac.finish(c);
            return;
        }
        if ch.follow {
            ch.tadr = ch.madr;
            ch.follow = false;
        }
        ch.phase = Phase::Tag;
    }

    fn step_interleave(&mut self, c: usize) {
        if !matches!(c, CH_SPR_FROM | CH_SPR_TO) || self.dmac.ch[c].mode() != MOD_INTERLEAVE {
            return;
        }
        let skip = (self.dmac.sqwc & 0xFF) * 16;
        let tq = (self.dmac.sqwc >> 16) & 0xFF;
        let ch = &mut self.dmac.ch[c];
        ch.il += 1;
        if ch.il >= tq.max(1) {
            ch.il = 0;
            ch.madr = ch.madr.wrapping_add(skip);
        }
    }

    /// One data quadword memory -> peripheral.
    pub(crate) fn data_out(&mut self, c: usize, spr: &mut [u8]) -> bool {
        let stadr = self.dmac.stadr;
        let is_std = self.dmac.std() == Some(c);
        let drain = self.dmac.mfifo_drain() == Some(c);
        // The drain reads its payload out of the MFIFO ring too: when the
        // read position reaches the producer's fill pointer (fromSPR's
        // MADR) the ring has run empty. Wait for more data instead of
        // reading stale ring contents ahead of the producer (FFX's VIF1
        // chain read ahead into an old END tag). Same MEIS report as an
        // empty tag read.
        let ring_empty = drain
            && self.dmac.ch[c].in_ring
            && self.dmac.ring(self.dmac.ch[c].madr)
                == self.dmac.ring(self.dmac.ch[CH_SPR_FROM].madr);
        let ch = &mut self.dmac.ch[c];
        if is_std && ch.stall_ctl && ch.madr & 0x7FFF_FFF0 >= stadr {
            if !ch.sis_seen {
                ch.sis_seen = true;
                self.dmac.stat |= STAT_SIS;
            }
            return false;
        }
        if ring_empty {
            self.dmac.stat |= STAT_MEIS;
            return false;
        }
        if !self.dev_ready(c) {
            return false;
        }
        let ch = &mut self.dmac.ch[c];
        ch.sis_seen = false;
        let a = ch.madr;
        let q = self.source(c, spr, a);
        let ring = drain && self.dmac.ch[c].in_ring;
        let next = a.wrapping_add(16);
        let next = if ring { self.dmac.ring(next) } else { next };
        let ch = &mut self.dmac.ch[c];
        ch.madr = next;
        ch.qwc -= 1;
        self.step_interleave(c);
        self.dev_push(c, spr, q, false);
        true
    }

    /// One data quadword peripheral -> memory.
    fn data_in(&mut self, c: usize, spr: &mut [u8]) -> bool {
        let Some(q) = self.dev_pop(c, spr) else {
            return false;
        };
        let mfifo = c == CH_SPR_FROM && self.dmac.mfifo_drain().is_some();
        let a = self.dmac.ch[c].madr;
        let a = if mfifo { self.dmac.ring(a) } else { a };
        if c != CH_SIF0 || !self.sif0_held(a, q) {
            #[cfg(feature = "debug")]
            if self.ram.debug.is_some() && a & 0x8000_0000 == 0 && !in_vu_window(a) {
                let mut bytes = [0; 16];
                wr_qw(&mut bytes, 0, q);
                self.ram.note_write((a & RAM_MASK & !15) as usize, &bytes,
                    crate::debug::Source::Dma { channel: c, madr: a });
            }
            self.dma_write(spr, a, q);
        }
        let next = a.wrapping_add(16);
        let next = if mfifo { self.dmac.ring(next) } else { next };
        let is_sts = self.dmac.sts() == Some(c);
        let ch = &mut self.dmac.ch[c];
        ch.madr = next;
        ch.qwc -= 1;
        if is_sts && ch.stall_ctl {
            self.dmac.stadr = next & 0x7FFF_FFF0;
        }
        self.step_interleave(c);
        true
    }

    /// Source chain: reads the DMAtag at TADR.
    pub(crate) fn src_tag(&mut self, c: usize, spr: &mut [u8]) -> bool {
        let drain = self.dmac.mfifo_drain() == Some(c);
        let tte = self.dmac.ch[c].chcr & CHCR_TTE != 0 && Self::tte_applies(c);
        let mut tadr = self.dmac.ch[c].tadr;
        if drain {
            tadr = self.dmac.ring(tadr);
            let fill = self.dmac.ring(self.dmac.ch[CH_SPR_FROM].madr);
            if tadr == fill {
                self.dmac.stat |= STAT_MEIS;
                return false;
            }
        }
        if tte && !self.dev_ready(c) {
            return false;
        }
        let q = self.source(c, spr, tadr);
        if tte {
            self.dev_push(c, spr, q, true);
        }
        self.dmac.take_tag(c, q, tadr, drain);
        true
    }

    /// Destination chain: the next tag comes from the peripheral.
    fn dst_tag(&mut self, c: usize, spr: &mut [u8]) -> bool {
        let Some(q) = self.dev_pop(c, spr) else {
            return false;
        };
        let ch = &mut self.dmac.ch[c];
        let id = (q[0] >> 28) & 7;
        let irq = q[0] >> 31 != 0;
        ch.chcr = (ch.chcr & 0xFFFF) | (q[0] & 0xFFFF_0000);
        ch.qwc = q[0] & 0xFFFF;
        ch.madr = q[1] & 0xFFFF_FFF0;
        ch.end_after = id == TAG_END || (irq && ch.chcr & CHCR_TIE != 0);
        ch.stall_ctl = id == TAG_CNTS;
        ch.follow = false;
        ch.in_ring = false;
        ch.phase = Phase::Data;
        true
    }
}

impl Dmac {
    /// Channel `c` read the source chain tag `q` at `tadr` (`drain`: in the
    /// MFIFO ring).
    pub(crate) fn take_tag(&mut self, c: usize, q: [u32; 4], tadr: u32, drain: bool) {
        let (rbsr, rbor) = (self.rbsr, self.rbor);
        let ring = move |a: u32| if drain { (a & rbsr) | rbor } else { a };
        let next = ring(tadr.wrapping_add(16));
        let ch = &mut self.ch[c];
        let qwc = q[0] & 0xFFFF;
        let id = (q[0] >> 28) & 7;
        let irq = q[0] >> 31 != 0;
        let addr = q[1] & 0xFFFF_FFF0;
        ch.chcr = (ch.chcr & 0xFFFF) | (q[0] & 0xFFFF_0000);
        ch.qwc = qwc;
        ch.end_after = false;
        ch.follow = false;
        ch.stall_ctl = false;
        ch.in_ring = false;
        ch.tadr = tadr;
        let following = |ch: &mut Channel| {
            ch.madr = next;
            ch.in_ring = drain;
        };
        match id {
            TAG_REFE => {
                ch.madr = addr;
                ch.tadr = next;
                ch.end_after = true;
            }
            TAG_CNT => {
                following(ch);
                ch.follow = true;
            }
            TAG_NEXT => {
                following(ch);
                ch.tadr = addr;
            }
            TAG_REF | TAG_REFS => {
                ch.madr = addr;
                ch.tadr = next;
                ch.stall_ctl = id == TAG_REFS;
            }
            TAG_CALL => {
                following(ch);
                let asp = (ch.chcr & CHCR_ASP) >> 4;
                // Assumption: a call with the stack full (ASP = 2) does
                // not push (the manual leaves it undefined).
                if asp < 2 {
                    ch.asr[asp as usize] = next.wrapping_add(qwc * 16);
                    ch.chcr = (ch.chcr & !CHCR_ASP) | (asp + 1) << 4;
                }
                ch.tadr = addr;
            }
            TAG_RET => {
                following(ch);
                let asp = (ch.chcr & CHCR_ASP) >> 4;
                if asp > 0 {
                    let a = asp - 1;
                    ch.tadr = ch.asr[a as usize];
                    ch.chcr = (ch.chcr & !CHCR_ASP) | a << 4;
                } else {
                    ch.end_after = true;
                }
            }
            _ => {
                following(ch);
                ch.end_after = true;
            }
        }
        if drain {
            ch.tadr = ring(ch.tadr);
            if ch.in_ring {
                ch.madr = ring(ch.madr);
            }
        }
        if irq && ch.chcr & CHCR_TIE != 0 {
            ch.end_after = true;
        }
        ch.phase = Phase::Data;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dma_bus() -> Bus {
        let mut b = Bus::new();
        b.dmac.write(D_CTRL, CTRL_DMAE);
        b
    }

    /// The scratchpad channels end their blocks and read their tags while
    /// VIF1 has data for every slot, though each visit begins with VIF1
    /// (Jak and Daxter waited on them for as long as a texture took).
    #[test]
    fn scratchpad_channels_get_their_turn_beside_vif1() {
        let mut b = dma_bus();
        let mut spr = vec![0u8; 0x4000];
        // VIF1 skips a long run of NOPs.
        b.dmac.ch[CH_VIF1].madr = 0x10_0000;
        b.dmac.ch[CH_VIF1].qwc = 0x4000;
        b.dmac.write(0x1000_9000, CHCR_STR | 1);
        // toSPR: a chain whose first tag ends it after two quadwords.
        b.ram[0x2000..0x2004].copy_from_slice(&(7u32 << 28 | 2).to_le_bytes());
        b.ram[0x2010..0x2014].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        b.dmac.ch[CH_SPR_TO].tadr = 0x2000;
        b.dmac.write(0x1000_D400, CHCR_STR | 1 << 2);
        // fromSPR: started without a quadword to move.
        b.dmac.write(0x1000_D000, CHCR_STR);
        let mut elapsed = 0;
        while b.dmac.ch[CH_SPR_TO].running() || b.dmac.ch[CH_SPR_FROM].running() {
            let cycles = b.dma_service_limit(4096);
            assert!(cycles >= 2, "no visit for less than a slot");
            b.dma_run(&mut spr, cycles / crate::timer::EE_PER_BUSCLK);
            b.vif1.fifo = Default::default();
            elapsed += cycles;
            assert!(elapsed < 200, "VIF1 keeps the bus");
        }
        assert_eq!(spr[..4], 0x1234_5678u32.to_le_bytes());
        assert!(b.dmac.ch[CH_VIF1].running());
    }

    /// A tag that waits behind a scratchpad copy needs no visit of its own.
    #[test]
    fn a_copy_is_not_visited_for_a_tag_behind_it() {
        let mut b = dma_bus();
        b.dmac.ch[CH_SPR_FROM].madr = 0x10_0000;
        b.dmac.ch[CH_SPR_FROM].qwc = 0x40;
        b.dmac.write(0x1000_D000, CHCR_STR);
        let alone = b.dma_service_limit(4096);
        b.dmac.ch[CH_SPR_TO].tadr = 0x2000;
        b.dmac.write(0x1000_D400, CHCR_STR | 1 << 2);
        assert_eq!(b.dma_service_limit(4096), alone);
        assert!(alone >= SLICE_QW as u64);
    }

    /// A scratchpad copy started before another channel is through before
    /// that one moves anything, in whatever portions the bus is served
    /// (Silent Hill 2 reads VU0's results while VIF0 brings the next input).
    #[test]
    fn a_scratchpad_block_keeps_the_bus() {
        for c in [CH_SPR_TO, CH_SPR_FROM] {
            let mut b = dma_bus();
            let mut spr = vec![0u8; 0x4000];
            for i in 0..240u32 {
                b.dma_write(&mut spr, crate::bus::VU0_DATA + 16 * i, [i + 1; 4]);
            }
            let mut start = |c: usize, madr: u32, qwc: u32, chcr: u32| {
                b.dmac.write(CH_BASE[c] + MADR, madr);
                b.dmac.write(CH_BASE[c] + QWC, qwc);
                b.dmac.write(CH_BASE[c] + CHCR, chcr | CHCR_STR);
            };
            start(c, if c == CH_SPR_TO { crate::bus::VU0_DATA } else { 0x10000 }, 240, 0);
            start(CH_GIF, 0x20000, 12, CHCR_DIR);
            for (turn, slots) in [7u64, 16, 1, 100, 116].into_iter().enumerate() {
                assert_eq!(b.dmac.ch[CH_GIF].qwc, 12, "turn {turn}");
                assert_eq!(b.dma_run(&mut spr, slots), slots);
            }
            assert_eq!(b.dmac.ch[c].qwc, 0);
            b.dma_run(&mut spr, 32);
            assert!(!b.dmac.ch[c].running() && !b.dmac.ch[CH_GIF].running());
            if c == CH_SPR_TO { assert_eq!(rd_qw(&spr, 239 * 16), [240; 4]); }
        }
    }

    /// A chain stopped inside a block keeps its tag in CHCR, whatever else
    /// the stopping word says, and goes on behind the block.
    #[test]
    fn a_stopped_chain_keeps_its_tag() {
        let mut b = dma_bus();
        let mut spr = vec![0u8; 0x4000];
        for (at, tag) in [(0x1000, TAG_REF << 28 | 8), (0x1010, TAG_REFE << 28 | 8)] {
            b.dma_write(&mut spr, at, [tag, 0x2000 + (at & 0x10) * 8, 0, 0]);
        }
        for i in 0..16 { b.dma_write(&mut spr, 0x2000 + 16 * i, [i, 0, 0, 0]); }
        let reg = CH_BASE[CH_GIF];
        let go = CHCR_DIR | (MOD_CHAIN << 2);
        b.dmac.write(reg + TADR, 0x1000);
        b.dmac.write(reg + CHCR, go | CHCR_STR);
        let mut got: Vec<u32> = Vec::new();
        b.dma_run(&mut spr, 4);
        got.extend(b.gif.p3.drain_rest().map(|q| q[0]));
        assert!(!got.is_empty() && got.len() < 8, "inside the first block");
        b.dmac.write(reg + CHCR, go);
        let held = b.dmac.read(reg + CHCR);
        assert_eq!(held, TAG_REF << 28 | go);
        assert_eq!(b.dma_run(&mut spr, 4), 0, "stopped");
        b.dmac.write(reg + CHCR, held | CHCR_STR);
        for _ in 0..8 {
            b.dma_run(&mut spr, 8);
            got.extend(b.gif.p3.drain_rest().map(|q| q[0]));
        }
        assert_eq!(got, (0..16).collect::<Vec<_>>());
        // At rest the whole word is taken.
        b.dmac.write(reg + CHCR, go);
        assert_eq!(b.dmac.read(reg + CHCR), go);
    }

    /// The PATH3 run into the GIF FIFO (DMA ch2) must leave the same FIFO
    /// contents, slot count and channel registers as moving one quadword
    /// per call, across FIFO refills, a scratchpad source and a RAM source
    /// that wraps at the end of memory.
    #[test]
    fn gif_fifo_bulk_matches_single_quadwords() {
        for base in [0x8000_3fc0u32, 0x4000, crate::bus::RAM_MASK - 63, crate::bus::VU_BASE - 32] {
            let run = |single: bool| {
                let mut b = dma_bus();
                let mut spr = vec![0u8; 16384];
                for i in 0..24u32 {
                    b.dma_write(&mut spr, base.wrapping_add(i * 16), [i, i + 1, i + 2, i + 3]);
                }
                b.dmac.write(CH_BASE[CH_GIF] + MADR, base);
                b.dmac.write(CH_BASE[CH_GIF] + QWC, 20);
                b.dmac.write(CH_BASE[CH_GIF] + CHCR, CHCR_STR);
                let mut moved = 0u64;
                let mut fifo = Vec::new();
                for slots in [5u64, 3, 32, 1, 8, 32, 7, 32, 2, 32] {
                    if single {
                        for _ in 0..slots {
                            let n = b.dma_run(&mut spr, 1);
                            if n == 0 { break; }
                            moved += n;
                        }
                    } else {
                        moved += b.dma_run(&mut spr, slots);
                    }
                    assert!(b.gif.p3.len() <= crate::machine::gif::GIF_FIFO_QW);
                    fifo.extend(b.gif.p3.drain_rest());
                }
                assert!(!b.dmac.ch[CH_GIF].running());
                (moved, fifo, b.dmac.clone())
            };
            let bulk = run(false);
            assert_eq!(bulk.0, 20, "base {base:08x}");
            for (i, q) in bulk.1.iter().enumerate() {
                assert_eq!(*q, [i as u32, i as u32 + 1, i as u32 + 2, i as u32 + 3]);
            }
            assert_eq!(bulk, run(true), "base {base:08x}");
        }
    }

    /// Scratchpad transfers move their quadwords in one copy where nothing
    /// can look in between. The same memory, registers and slot counts as
    /// one quadword per call: across the ends of the scratchpad, of RAM and
    /// of the MFIFO ring, next to the VU window, in chains, with a stall
    /// address to publish, and for the transfers that stay on single steps.
    #[test]
    fn scratchpad_bulk_copies_match_single_quadwords() {
        // (channel, CHCR mode, D_CTRL bits, MADR, SADR)
        let ring = 2 << 2;
        let ring_end = 0x0010_0000 + 0x400 - 48;
        let mut cases = Vec::new();
        for c in [CH_SPR_FROM, CH_SPR_TO] {
            for madr in [0x10_0000u32, 0x10_0008 & !15, crate::bus::RAM_MASK - 63, crate::bus::VU_BASE - 48, crate::bus::VU_BASE + 32] {
                for sadr in [0u32, 0x3FD0] {
                    cases.push((c, 0, 0, madr, sadr));
                    cases.push((c, MOD_INTERLEAVE, 0, madr, sadr));
                }
            }
        }
        for madr in [0x0010_0000, ring_end, 0x0010_0000 + 0x400 * 5 + 0x3C0] {
            // MFIFO, alone and with the stall source.
            cases.push((CH_SPR_FROM, 0, ring, madr, 0x100));
            cases.push((CH_SPR_FROM, 0, ring | 2 << 4, madr, 0x3FE0));
        }
        cases.push((CH_SPR_FROM, 0, 2 << 4, 0x20_0000, 0));
        cases.push((CH_SPR_FROM, MOD_CHAIN, 2 << 4, 0, 0x200));
        cases.push((CH_SPR_FROM, MOD_CHAIN, ring, 0, 0x200));
        cases.push((CH_SPR_TO, MOD_CHAIN, 0, 0, 0x3F80));
        for (c, mode, ctrl, madr, sadr) in cases {
            let label = format!("channel {c} mode {mode} ctrl {ctrl:x} madr {madr:x} sadr {sadr:x}");
            for rbsr in [0x3F0u32, 0x3D0] {
                let run = |single: bool| {
                    let mut b = dma_bus();
                    b.dmac.write(D_CTRL, CTRL_DMAE | ctrl);
                    b.dmac.write(D_RBOR, 0x0010_0000);
                    b.dmac.write(D_RBSR, rbsr);
                    b.dmac.write(D_SQWC, 3 << 16 | 2);
                    let mut spr: Vec<u8> = (0..16384u32).map(|n| (n * 13 + n / 256) as u8).collect();
                    for i in 0..0x400u32 {
                        for at in [0x10_0000, 0x20_0000, crate::bus::RAM_MASK - 0x1FFF] {
                            b.dma_write(&mut spr, at + i * 16 % 0x2000, [i, at, !i, i * 3]);
                        }
                    }
                    if mode == MOD_CHAIN {
                        let (id, at) = (TAG_CNT << 28 | 9, 0x10_0100);
                        if c == CH_SPR_FROM {
                            // CNTS, CNT and END tags out of the scratchpad.
                            for (n, (kind, count)) in [(0, 9u32), (1, 5), (7, 12)].into_iter().enumerate() {
                                let pos = sadr + 16 * [0, 10, 16][n];
                                spr[pos as usize..pos as usize + 8].copy_from_slice(
                                    &((kind as u64) << 28 | count as u64 | (at as u64 + 0x100 * n as u64) << 32).to_le_bytes());
                            }
                        } else {
                            b.dma_write(&mut spr, 0x30_0000, [id, 0, 0, 0]);
                            b.dma_write(&mut spr, 0x30_00A0, [TAG_END << 28 | 7, 0, 0, 0]);
                            b.dmac.write(CH_BASE[c] + TADR, 0x30_0000);
                        }
                    } else {
                        b.dmac.write(CH_BASE[c] + MADR, madr);
                        b.dmac.write(CH_BASE[c] + QWC, 29);
                    }
                    b.dmac.write(CH_BASE[c] + SADR, sadr);
                    b.dmac.write(CH_BASE[c] + CHCR, CHCR_STR | mode << 2);
                    let mut trace = Vec::new();
                    for slots in [5u64, 1, 3, 9, 2, 32, 64, 7] {
                        let mut moved = 0;
                        if single {
                            for _ in 0..slots {
                                let n = b.dma_run(&mut spr, 1);
                                if n == 0 { break; }
                                moved += n;
                            }
                        } else {
                            moved = b.dma_run(&mut spr, slots);
                        }
                        trace.push((moved, b.dmac.clone()));
                    }
                    assert!(!b.dmac.ch[c].running(), "{label}");
                    (trace, spr, b.ram.to_vec(), b.vu1.data.clone(), b.vu0.data.clone())
                };
                let (bulk, plain) = (run(false), run(true));
                for (n, (x, y)) in bulk.0.iter().zip(&plain.0).enumerate() { assert_eq!(x, y, "{label} turn {n}"); }
                assert!(bulk.1 == plain.1, "{label}: scratchpad");
                assert!(bulk.2 == plain.2, "{label}: RAM");
                assert!(bulk.3 == plain.3 && bulk.4 == plain.4, "{label}: VU memory");
            }
        }
    }

    /// The MFIFO drain takes a payload that is already in the ring in one
    /// copy, up to the ring's end and never past the fill pointer.
    #[test]
    fn mfifo_drain_in_bulk_matches_single_quadwords() {
        for (drain, c) in [(2u32, CH_VIF1), (3, CH_GIF)] {
            for (tag_at, fills) in [(0u32, [20u32, 6, 0]), (0x300, [9, 1, 16]), (0x3F0, [17, 2, 7]), (0x340, [11, 12, 3])] {
                for rbsr in [0x3F0u32, 0x3D0] {
                    let run = |single: bool| {
                        let mut b = dma_bus();
                        b.dmac.write(D_CTRL, CTRL_DMAE | drain << 2);
                        b.dmac.write(D_RBOR, 0x0080_0000);
                        b.dmac.write(D_RBSR, rbsr);
                        let mut spr = vec![0u8; 0x4000];
                        for i in 0..64 { b.dma_write(&mut spr, 0x0080_0000 + i * 16, [i, 1, 2, 3]); }
                        let tag_at = 0x0080_0000 | tag_at & rbsr;
                        b.dma_write(&mut spr, tag_at, [TAG_CNT << 28 | 26, 0, 0, 0]);
                        b.dmac.write(CH_BASE[c] + TADR, tag_at);
                        let mut fill = tag_at + 16;
                        b.dmac.write(CH_BASE[CH_SPR_FROM] + MADR, (fill & rbsr) | 0x0080_0000);
                        b.dmac.write(CH_BASE[c] + CHCR, CHCR_DIR | (MOD_CHAIN << 2) | CHCR_STR);
                        let mut trace = Vec::new();
                        for n in fills {
                            fill += n * 16;
                            b.dmac.write(CH_BASE[CH_SPR_FROM] + MADR, (fill & rbsr) | 0x0080_0000);
                            for slots in [3u64, 8, 1, 16, 16] {
                                let mut moved = 0;
                                if single {
                                    for _ in 0..slots {
                                        let n = b.dma_run(&mut spr, 1);
                                        if n == 0 { break; }
                                        moved += n;
                                    }
                                } else {
                                    moved = b.dma_run(&mut spr, slots);
                                }
                                let fifo = (b.gif.p3.drain_rest().collect::<Vec<_>>(), std::mem::take(&mut b.vif1.fifo).to_vec());
                                trace.push((moved, fifo, b.dmac.clone()));
                            }
                        }
                        trace
                    };
                    let (bulk, plain) = (run(false), run(true));
                    assert!(plain.iter().map(|t| t.0).sum::<u64>() > 15);
                    for (n, (x, y)) in bulk.iter().zip(&plain).enumerate() {
                        assert_eq!(x, y, "drain {c} tag {tag_at:x} ring {rbsr:x} turn {n}");
                    }
                }
            }
        }
    }

    /// The MFIFO drain reads its payload out of the ring too: a CNT block
    /// whose payload the producer has not filled yet must stall with
    /// D_STAT.MEIS instead of reading stale ring contents ahead of the
    /// producer (fromSPR's MADR is the fill pointer), and go on once the
    /// producer catches up (FFX's VIF1 chain read ahead into an old END).
    #[test]
    fn mfifo_drain_stalls_on_unproduced_payload() {
        let mut b = dma_bus();
        // MFIFO drain = VIF1 (D_CTRL.MFD = 2), a 1 MiB ring at 0x800000.
        b.dmac.write(D_CTRL, CTRL_DMAE | (2 << 2));
        b.dmac.write(D_RBOR, 0x0080_0000);
        b.dmac.write(D_RBSR, 0x000F_FFF0);
        let mut spr = vec![0u8; 0x4000];
        // A CNT tag with a two-quadword payload at 0x800000; the producer
        // has filled the tag and the first payload quadword only.
        b.dma_write(&mut spr, 0x0080_0000, [(TAG_CNT << 28) | 2, 0, 0, 0]);
        b.dma_write(
            &mut spr,
            0x0080_0010,
            [0xAAAA_0001, 0xAAAA_0002, 0xAAAA_0003, 0xAAAA_0004],
        );
        // Stale ring contents where the second payload quadword will go.
        b.dma_write(&mut spr, 0x0080_0020, [0xDEAD_BEEF; 4]);
        b.dmac.write(CH_BASE[CH_SPR_FROM] + MADR, 0x0080_0020);
        b.dmac.write(CH_BASE[CH_VIF1] + TADR, 0x0080_0000);
        b.dmac.write(
            CH_BASE[CH_VIF1] + CHCR,
            CHCR_DIR | (MOD_CHAIN << 2) | CHCR_TTE | CHCR_STR,
        );
        for _ in 0..16 {
            b.dma_run(&mut spr, 8);
        }
        let ch = &b.dmac.ch[CH_VIF1];
        assert!(ch.running(), "waiting for the rest of the payload");
        assert_eq!((ch.madr, ch.qwc), (0x0080_0020, 1));
        assert!(b.dmac.stat & STAT_MEIS != 0, "the ring ran empty");
        let fifo: Vec<u32> = b.vif1.fifo.iter().copied().collect();
        let stale = &[0xDEAD_BEEF; 4][..];
        assert!(
            !fifo.windows(4).any(|w| w == stale),
            "the drain must not read ahead of the producer"
        );
        let first = &[0xAAAA_0001, 0xAAAA_0002, 0xAAAA_0003, 0xAAAA_0004][..];
        assert!(fifo.windows(4).any(|w| w == first));
        // The producer fills the second quadword and moves its fill
        // pointer: the payload finishes and the CNT chain waits for the
        // next tag at the new fill position.
        b.dma_write(
            &mut spr,
            0x0080_0020,
            [0xBBBB_0001, 0xBBBB_0002, 0xBBBB_0003, 0xBBBB_0004],
        );
        b.dmac.write(CH_BASE[CH_SPR_FROM] + MADR, 0x0080_0030);
        for _ in 0..16 {
            b.dma_run(&mut spr, 8);
        }
        let ch = &b.dmac.ch[CH_VIF1];
        assert!(ch.running(), "the CNT chain waits for its next tag");
        assert_eq!((ch.qwc, ch.tadr, ch.madr), (0, 0x0080_0030, 0x0080_0030));
        let fifo: Vec<u32> = b.vif1.fifo.iter().copied().collect();
        let second = &[0xBBBB_0001, 0xBBBB_0002, 0xBBBB_0003, 0xBBBB_0004][..];
        assert!(fifo.windows(4).any(|w| w == second));
    }
}
