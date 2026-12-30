//! EE timers T0-T3 (EE User's Manual, Timer chapter): 16-bit counters
//! with a clock select (BUSCLK, BUSCLK/16, BUSCLK/256, H-BLANK), a gate
//! function on H-BLANK or V-BLANK, compare and overflow interrupts with
//! their write-1-to-clear flags, and the HOLD registers of T0 / T1 that
//! latch the count on an SBUS interrupt.
//!
//! Time is given in EE core cycles (BUSCLK = EE clock / 2). The machine
//! advances the timers in slices and reports gate edges and H-BLANK
//! starts at their exact time, so counting between events is exact.

use aruan_snap::{Reader, Writer};

pub const T_BASE: u32 = 0x1000_0000;
/// Distance between two timers' register blocks.
pub const T_STRIDE: u32 = 0x800;
pub const T_COUNT: u32 = 0x00;
pub const T_MODE: u32 = 0x10;
pub const T_COMP: u32 = 0x20;
pub const T_HOLD: u32 = 0x30;

// MODE bits.
pub const CLKS: u32 = 0x3;
pub const GATE: u32 = 1 << 2;
pub const GATS: u32 = 1 << 3;
pub const GATM: u32 = 0x3 << 4;
pub const ZRET: u32 = 1 << 6;
pub const CUE: u32 = 1 << 7;
pub const CMPE: u32 = 1 << 8;
pub const OVFE: u32 = 1 << 9;
pub const EQUF: u32 = 1 << 10;
pub const OVFF: u32 = 1 << 11;
/// Bits of MODE that hold settings (the flags are separate).
const MODE_SETTINGS: u32 = 0x3FF;

/// EE core cycles per BUSCLK.
pub const EE_PER_BUSCLK: u64 = 2;

/// Assumption: with ZRET the counter is cleared in the same tick it
/// reaches COMP (it counts 0 .. COMP - 1, then COMP shows as 0), so the
/// period is COMP ticks. The manual says "cleared when it equals COMP"
/// without the exact tick.
pub const ZRET_CLEARS_ON_MATCH: bool = true;

/// Assumption: in gate modes 1-3 (reset on an edge) the counter counts
/// freely before the first edge.
pub const GATE_EDGE_COUNTS_BEFORE_FIRST_EDGE: bool = true;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EeTimer {
    pub count: u32,
    /// Settings bits 9:0 and the flags EQUF / OVFF.
    pub mode: u32,
    pub comp: u32,
    pub hold: u32,
    /// EE cycles not yet turned into a tick by the prescaler.
    frac: u64,
    /// Level of the selected gate signal.
    gate_high: bool,
}

impl EeTimer {
    fn div_ee(&self) -> Option<u64> {
        match self.mode & CLKS {
            0 => Some(EE_PER_BUSCLK),
            1 => Some(EE_PER_BUSCLK * 16),
            2 => Some(EE_PER_BUSCLK * 256),
            _ => None,
        }
    }

    fn counting(&self) -> bool {
        if self.mode & CUE == 0 {
            return false;
        }
        // Gate mode 0: counts only while the gate signal is low.
        !(self.mode & GATE != 0 && self.mode & GATM == 0 && self.gate_high)
    }

    /// Adds `n` ticks; returns true when an interrupt is requested.
    fn tick(&mut self, mut n: u64) -> bool {
        let mut irq = false;
        while n > 0 {
            let c = self.count & 0xFFFF;
            let comp = self.comp & 0xFFFF;
            let to_comp = if comp > c {
                (comp - c) as u64
            } else {
                u64::MAX
            };
            let to_ovf = (0x1_0000 - c) as u64;
            let step = n.min(to_comp).min(to_ovf);
            let nc = c as u64 + step;
            n -= step;
            if nc == 0x1_0000 {
                self.count = 0;
                self.mode |= OVFF;
                if self.mode & OVFE != 0 {
                    irq = true;
                }
                if comp == 0 {
                    self.mode |= EQUF;
                    if self.mode & CMPE != 0 {
                        irq = true;
                    }
                }
                continue;
            }
            self.count = nc as u32;
            if step == to_comp {
                self.mode |= EQUF;
                if self.mode & CMPE != 0 {
                    irq = true;
                }
                if self.mode & ZRET != 0 && ZRET_CLEARS_ON_MATCH {
                    self.count = 0;
                }
            }
        }
        irq
    }

    /// The selected gate signal changed level.
    fn gate_edge(&mut self, high: bool) {
        let was = self.gate_high;
        self.gate_high = high;
        if self.mode & GATE == 0 || was == high {
            return;
        }
        let reset = match (self.mode & GATM) >> 4 {
            1 => high,
            2 => !high,
            3 => true,
            _ => false,
        };
        if reset {
            self.count = 0;
            self.frac = 0;
        }
    }
}

/// How much faster than a real one the machine computes: the EE, the vector
/// units and the DMAC. The picture, the sound, the IOP and the timers keep
/// the time of a real machine, here the "base" clock (EE cycles of a real
/// machine).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pace {
    pub rate: u64,
    /// The two clocks when the rate was set.
    ee: u64,
    base: u64,
}

impl Default for Pace {
    fn default() -> Self {
        Pace { rate: 1, ee: 0, base: 0 }
    }
}

impl Pace {
    /// The base clock at this EE clock.
    #[inline]
    pub fn base(&self, ee: u64) -> u64 {
        let ran = ee.saturating_sub(self.ee);
        self.base + if self.rate == 1 { ran } else { ran / self.rate }
    }

    /// Both clocks as they are now.
    pub fn at(rate: u64, ee: u64, base: u64) -> Self {
        Pace { rate, ee, base }
    }

    /// Another rate from this EE clock on.
    pub fn turn(&mut self, rate: u64, ee: u64) {
        *self = Pace { rate, ee, base: self.base(ee) };
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Timers {
    pub t: [EeTimer; 4],
    /// Current H-BLANK / V-BLANK levels.
    hblank: bool,
    vblank: bool,
    /// EE cycles to one of a real machine (`Pace`).
    pub rate: u64,
}

impl Default for Timers {
    fn default() -> Self {
        Timers { t: Default::default(), hblank: false, vblank: false, rate: 1 }
    }
}

impl Timers {
    pub fn new() -> Self {
        Self::default()
    }

    /// Earliest cycle at which counting could raise an interrupt. A wrap
    /// is a conservative boundary even for compare-only mode. H-BLANK
    /// ticks and gate transitions have their own video deadlines.
    pub(crate) fn interrupt_distance(&self) -> u64 {
        let mut distance = u64::MAX;
        for t in &self.t {
            if t.mode & (CMPE | OVFE) == 0 || !t.counting() { continue; }
            let Some(div) = t.div_ee().map(|d| d * self.rate) else { continue };
            let count = t.count & 0xffff;
            let comp = t.comp & 0xffff;
            let ticks = if comp > count { comp - count } else { 0x10000 - count };
            distance = distance.min((ticks as u64 * div).saturating_sub(t.frac));
        }
        distance
    }

    /// Advances every running BUSCLK-based timer by `ee_cycles`. Returns a
    /// bit mask of timers (bit n = Tn) requesting an interrupt.
    pub fn advance(&mut self, ee_cycles: u64) -> u32 {
        let mut irq = 0;
        let rate = self.rate;
        for (i, t) in self.t.iter_mut().enumerate() {
            let Some(div) = t.div_ee() else { continue };
            if !t.counting() {
                continue;
            }
            let total = t.frac + ee_cycles;
            // All EE clock dividers are powers of two.
            let ticks = if rate == 1 {
                t.frac = total & (div - 1);
                total >> div.trailing_zeros()
            } else {
                t.frac = total % (div * rate);
                total / (div * rate)
            };
            if ticks != 0 && t.tick(ticks) {
                irq |= 1 << i;
            }
        }
        irq
    }

    /// H-BLANK starts: ticks the H-BLANK-clocked timers and moves the
    /// H-BLANK gate. Returns the interrupt mask like [`Timers::advance`].
    pub fn hblank_start(&mut self) -> u32 {
        self.hblank = true;
        let mut irq = 0;
        for (i, t) in self.t.iter_mut().enumerate() {
            if t.mode & GATS == 0 {
                t.gate_edge(true);
            }
            if t.mode & CLKS == 3 && t.counting() && t.tick(1) {
                irq |= 1 << i;
            }
        }
        irq
    }

    pub fn hblank_end(&mut self) {
        self.hblank = false;
        for t in self.t.iter_mut() {
            if t.mode & GATS == 0 {
                t.gate_edge(false);
            }
        }
    }

    pub fn set_vblank(&mut self, on: bool) {
        self.vblank = on;
        for t in self.t.iter_mut() {
            if t.mode & GATS != 0 {
                t.gate_edge(on);
            }
        }
    }

    /// SBUS interrupt: T0 / T1 latch their count into HOLD.
    pub fn latch_hold(&mut self) {
        for t in self.t[..2].iter_mut() {
            t.hold = t.count & 0xFFFF;
        }
    }

    pub fn read(&self, addr: u32) -> u32 {
        let n = ((addr - T_BASE) / T_STRIDE) as usize;
        if n >= 4 {
            return 0;
        }
        let t = &self.t[n];
        match addr & 0x7F0 {
            T_COUNT => t.count & 0xFFFF,
            T_MODE => t.mode & (MODE_SETTINGS | EQUF | OVFF),
            T_COMP => t.comp & 0xFFFF,
            T_HOLD if n < 2 => t.hold & 0xFFFF,
            _ => 0,
        }
    }

    pub fn write(&mut self, addr: u32, v: u32) {
        let n = ((addr - T_BASE) / T_STRIDE) as usize;
        if n >= 4 {
            return;
        }
        let (hb, vb) = (self.hblank, self.vblank);
        let t = &mut self.t[n];
        match addr & 0x7F0 {
            T_COUNT => {
                t.count = v & 0xFFFF;
                t.frac = 0;
            }
            T_MODE => {
                let flags = (t.mode & (EQUF | OVFF)) & !(v & (EQUF | OVFF));
                t.mode = (v & MODE_SETTINGS) | flags;
                t.gate_high = if t.mode & GATS != 0 { vb } else { hb };
            }
            T_COMP => t.comp = v & 0xFFFF,
            T_HOLD if n < 2 => t.hold = v & 0xFFFF,
            _ => {}
        }
    }

    pub fn save(&self, w: &mut Writer) {
        for t in &self.t {
            w.u32(t.count);
            w.u32(t.mode);
            w.u32(t.comp);
            w.u32(t.hold);
            w.u64(t.frac);
            w.bool(t.gate_high);
        }
        w.bool(self.hblank);
        w.bool(self.vblank);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        for t in self.t.iter_mut() {
            t.count = r.u32()? & 0xFFFF;
            t.mode = r.u32()?;
            t.comp = r.u32()? & 0xFFFF;
            t.hold = r.u32()? & 0xFFFF;
            t.frac = r.u64()?;
            t.gate_high = r.bool()?;
        }
        self.hblank = r.bool()?;
        self.vblank = r.bool()?;
        Ok(())
    }
}
