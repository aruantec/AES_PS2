//! One SPU2 core: its registers, 24 voices, noise generator, mixer, reverb,
//! the manual / DMA transfer port and the auto-DMA streaming input.

use super::mem::{ADDR_MASK, SoundMem};
use super::reverb::{Reverb, ReverbRegs};
use super::voice::{Envelope, Voice, volume_tick};
use aruan_snap::{Reader, Writer};
use std::collections::VecDeque;

pub(super) const VOICES: usize = 24;

// Core-local register offsets (bytes, relative to the core's base).
pub(super) const PMON: u32 = 0x180;
pub(super) const NON: u32 = 0x184;
pub(super) const VMIXL: u32 = 0x188;
pub(super) const VMIXEL: u32 = 0x18C;
pub(super) const VMIXR: u32 = 0x190;
pub(super) const VMIXER: u32 = 0x194;
pub(super) const MMIX: u32 = 0x198;
pub(super) const ATTR: u32 = 0x19A;
pub(super) const IRQA: u32 = 0x19C;
pub(super) const KON: u32 = 0x1A0;
pub(super) const KOFF: u32 = 0x1A4;
/// Voices 16..23 of KON / KOFF.
const KON_UP: u32 = KON + 2;
const KOFF_UP: u32 = KOFF + 2;
pub(super) const TSA: u32 = 0x1A8;
pub(super) const STD: u32 = 0x1AC;
pub(super) const ADMAS: u32 = 0x1B0;
pub(super) const VADDR: u32 = 0x1C0;
pub(super) const VADDR_STRIDE: u32 = 0xC;
pub(super) const ESA: u32 = 0x2E0;
pub(super) const REV_ADDR: u32 = 0x2E4;
pub(super) const EEA: u32 = 0x33C;
pub(super) const ENDX: u32 = 0x340;
pub(super) const STATX: u32 = 0x344;

// Volume block slots (halfwords from 0x760 + core * 0x28).
pub(super) const MVOLL: usize = 0;
pub(super) const EVOLL: usize = 2;
pub(super) const AVOLL: usize = 4;
pub(super) const BVOLL: usize = 6;
pub(super) const MVOLXL: usize = 8;
pub(super) const REV_VOL: usize = 10;
const VOL_SLOTS: usize = 20;

// ATTR bits.
pub(super) const ATTR_FX: u16 = 1 << 7;
pub(super) const ATTR_IRQ: u16 = 1 << 6;
/// Assumption: bit 14 enables voice output. The SCPH-39001 sets it
/// while ramping up the startup voices on both cores.
pub(super) const ATTR_UNMUTE: u16 = 1 << 14;

// Core 0 feeds the external input of core 1. Its MMIX controls
// are independent of each core's auto-DMA (streaming) input.
pub(super) const MMIX_MINER: u16 = 1 << 0;
pub(super) const MMIX_MINEL: u16 = 1 << 1;
pub(super) const MMIX_MINR: u16 = 1 << 2;
pub(super) const MMIX_MINL: u16 = 1 << 3;
pub(super) const MMIX_SINER: u16 = 1 << 4;
pub(super) const MMIX_SINEL: u16 = 1 << 5;
pub(super) const MMIX_SINR: u16 = 1 << 6;
pub(super) const MMIX_SINL: u16 = 1 << 7;
pub(super) const MMIX_MSNDER: u16 = 1 << 8;
pub(super) const MMIX_MSNDEL: u16 = 1 << 9;
pub(super) const MMIX_MSNDR: u16 = 1 << 10;
pub(super) const MMIX_MSNDL: u16 = 1 << 11;

/// The streaming input areas (words): left at 0x2000 + core * 0x400, right
/// 0x200 words above; each is two halves of 0x100 samples.
pub(super) const INPUT_BASE: u32 = 0x2000;
pub(super) const INPUT_CORE_STRIDE: u32 = 0x400;
pub(super) const INPUT_RIGHT: u32 = 0x200;
pub(super) const INPUT_HALF: u32 = 0x100;
/// One auto-DMA block: one half of left then one half of right samples.
pub(super) const ADMA_BLOCK: usize = 2 * INPUT_HALF as usize;

#[inline]
fn sat16(v: i32) -> i32 {
    v.clamp(-0x8000, 0x7FFF)
}

pub(super) struct Core {
    idx: usize,
    /// Raw register file (halfwords, 0x000..0x400): read-back storage.
    regs: [u16; 0x200],
    /// Raw volume block.
    vregs: [u16; VOL_SLOTS],
    pub(super) voices: [Voice; VOICES],
    mvol: [Envelope; 2],
    endx: u32,
    /// Key on / off written since the last tick (applied at the next one).
    kon: u32,
    koff: u32,
    /// Internal transfer address (TSA register + words moved).
    tsa_cur: u32,
    noise: u16,
    noise_timer: i32,
    reverb: Reverb,
    /// Auto-DMA data waiting for a free input half.
    adma: VecDeque<u16>,
    /// Streaming input read position (0..0x200).
    in_pos: u32,
    /// The input half not being played has been consumed (free to fill).
    in_free: bool,
    /// A manual DMA is in flight: STATX bit 10 set, bit 7 clear.
    dma_busy: bool,
    /// The last manual DMA finished: STATX bit 7 stays set until the next one.
    dma_done: bool,
}

impl Core {
    pub fn new(idx: usize) -> Self {
        Core {
            idx,
            regs: [0; 0x200],
            vregs: [0; VOL_SLOTS],
            voices: std::array::from_fn(|_| Voice::default()),
            mvol: [Envelope::default(); 2],
            endx: 0,
            kon: 0,
            koff: 0,
            tsa_cur: 0,
            noise: 0,
            noise_timer: 0,
            reverb: Reverb::new(),
            adma: VecDeque::new(),
            in_pos: 0,
            in_free: true,
            dma_busy: false,
            dma_done: false,
        }
    }

    /// Marks a manual DMA in flight, finished, or cancelled.
    pub(super) fn set_manual_dma(&mut self, busy: bool, done: bool) {
        self.dma_busy = busy;
        self.dma_done = done && !busy;
    }

    #[inline]
    fn raw(&self, off: u32) -> u16 {
        self.regs[(off / 2) as usize]
    }

    /// A 24-voice switch. Assumption (SPU2): the lower halfword holds voices
    /// 0..15, the upper voices 16..23 (the PS1 layout).
    #[inline]
    fn mask(&self, off: u32) -> u32 {
        self.raw(off) as u32 | ((self.raw(off + 2) as u32) & 0xFF) << 16
    }

    /// A sound-memory address register pair: high halfword first.
    #[inline]
    fn addr(&self, off: u32) -> u32 {
        (((self.raw(off) as u32) << 16) | self.raw(off + 2) as u32) & ADDR_MASK
    }

    fn attr(&self) -> u16 {
        self.raw(ATTR)
    }

    fn input_base(&self) -> u32 {
        INPUT_BASE + self.idx as u32 * INPUT_CORE_STRIDE
    }

    pub fn adma_on(&self) -> bool {
        // Assumption (SPU2): any of ADMAS's two low bits turns the core's
        // auto-DMA on (libsd writes 1 << core).
        self.raw(ADMAS) & 3 != 0
    }

    pub fn adma_wants_data(&self) -> bool {
        self.adma_on() && self.in_free && self.adma.len() < ADMA_BLOCK
    }

    pub fn read(&mut self, off: u32, mem: &mut SoundMem) -> u16 {
        match off {
            0x000..0x180 => {
                let v = &self.voices[(off >> 4) as usize];
                match off & 0xF {
                    0xA => v.env.level as u16,
                    0xC => v.vol[0].level as u16,
                    0xE => v.vol[1].level as u16,
                    _ => self.raw(off),
                }
            }
            STD => {
                // Assumption (SPU2): reading the data port reads sound memory
                // at the transfer address and steps it.
                let v = mem.read(self.tsa_cur);
                self.tsa_cur = (self.tsa_cur + 1) & ADDR_MASK;
                v
            }
            VADDR..0x2E0 => {
                let rel = off - VADDR;
                let v = &self.voices[(rel / VADDR_STRIDE) as usize];
                match rel % VADDR_STRIDE {
                    4 => (v.lsa >> 16) as u16,
                    6 => v.lsa as u16,
                    8 => (v.addr >> 16) as u16,
                    0xA => v.addr as u16,
                    _ => self.raw(off),
                }
            }
            ENDX => self.endx as u16,
            0x342 => (self.endx >> 16) as u16,
            STATX => self.statx(mem),
            _ => self.raw(off),
        }
    }

    /// Assumption (SPU2): the PS1 status layout. Bit 6 = this core's IRQ flag,
    /// bits 5-0 = ATTR bits 5-0, bit 7 = ATTR bit 5 while no manual DMA has
    /// run. A manual transfer sets bit 10 and clears bit 7; finishing it
    /// sets bit 7 and clears bit 10. libsd waits on both bits.
    fn statx(&self, mem: &SoundMem) -> u16 {
        let a = self.attr();
        let mut s = (a & 0x3F) | (mem.irq_flag[self.idx] as u16) << 6 | ((a >> 5) & 1) << 7;
        if self.dma_busy {
            s = (s | 0x400) & !0x80;
        } else if self.dma_done {
            s = (s | 0x80) & !0x400;
        }
        s
    }

    pub fn write(&mut self, off: u32, v: u16, mem: &mut SoundMem) {
        self.regs[(off / 2) as usize] = v;
        match off {
            0x000..0x180 => {
                let voice = &mut self.voices[(off >> 4) as usize];
                match off & 0xF {
                    0x0 => voice.voll = v,
                    0x2 => voice.volr = v,
                    0x4 => voice.pitch = v,
                    0x6 => voice.adsr1 = v,
                    0x8 => voice.adsr2 = v,
                    0xA => voice.env.level = v as i16 as i32,
                    0xC => voice.vol[0].level = v as i16 as i32,
                    _ => voice.vol[1].level = v as i16 as i32,
                }
            }
            ATTR => {
                mem.irq_enable[self.idx] = v & ATTR_IRQ != 0;
                if v & ATTR_IRQ == 0 {
                    mem.irq_flag[self.idx] = false;
                }
            }
            0x19C | 0x19E => mem.irqa[self.idx] = self.addr(IRQA),
            KON => self.kon |= v as u32,
            KON_UP => self.kon |= (v as u32 & 0xFF) << 16,
            KOFF => self.koff |= v as u32,
            KOFF_UP => self.koff |= (v as u32 & 0xFF) << 16,
            0x1A8 | 0x1AA => self.tsa_cur = self.addr(TSA),
            STD => {
                mem.write(self.tsa_cur, v);
                self.tsa_cur = (self.tsa_cur + 1) & ADDR_MASK;
            }
            ADMAS => {
                // Assumption (SPU2): switching auto-DMA on or off drops any
                // queued data; the half not being played starts free.
                self.adma.clear();
                self.in_free = true;
            }
            VADDR..0x2E0 => {
                let rel = off - VADDR;
                let n = (rel / VADDR_STRIDE) as usize;
                let pair = off - (rel % VADDR_STRIDE) % 4;
                let a = self.addr(pair);
                match rel % VADDR_STRIDE {
                    4 | 6 => self.voices[n].lsa = a,
                    8 | 0xA => self.voices[n].nax_write = Some(a),
                    _ => {}
                }
            }
            0x2E0 | 0x2E2 => self.reverb.pos = self.addr(ESA),
            _ => {}
        }
    }

    pub fn read_vol(&self, slot: usize) -> u16 {
        match slot {
            8 => self.mvol[0].level as u16,
            9 => self.mvol[1].level as u16,
            _ => self.vregs[slot],
        }
    }

    pub fn write_vol(&mut self, slot: usize, v: u16) {
        self.vregs[slot] = v;
        if slot == MVOLXL || slot == MVOLXL + 1 {
            self.mvol[slot - MVOLXL].level = v as i16 as i32;
        }
    }

    pub fn dma_write(&mut self, data: &[u16], mem: &mut SoundMem) {
        if self.adma_on() {
            self.adma.extend(data.iter().copied());
            self.adma_fill(mem);
            return;
        }
        for &w in data {
            mem.write(self.tsa_cur, w);
            self.tsa_cur = (self.tsa_cur + 1) & ADDR_MASK;
        }
    }

    pub fn dma_read(&mut self, out: &mut [u16], mem: &mut SoundMem) {
        for o in out.iter_mut() {
            *o = mem.read(self.tsa_cur);
            self.tsa_cur = (self.tsa_cur + 1) & ADDR_MASK;
        }
    }

    /// Moves one queued auto-DMA block into the free input half.
    fn adma_fill(&mut self, mem: &mut SoundMem) {
        if !(self.adma_on() && self.in_free && self.adma.len() >= ADMA_BLOCK) {
            return;
        }
        let half = 1 - self.in_pos / INPUT_HALF;
        let left = self.input_base() + half * INPUT_HALF;
        for i in 0..ADMA_BLOCK as u32 {
            let w = self.adma.pop_front().unwrap_or(0);
            let a = if i < INPUT_HALF {
                left + i
            } else {
                left + INPUT_RIGHT + (i - INPUT_HALF)
            };
            mem.write(a, w);
        }
        self.in_free = false;
    }

    /// Noise generator, one tick (ATTR bits 13-10 shift, 9-8 step).
    fn noise_tick(&mut self) {
        let a = self.attr();
        let shift = ((a >> 10) & 0xF) as u32;
        let step = ((a >> 8) & 3) as i32 + 4;
        let l = self.noise;
        let parity = ((l >> 15) ^ (l >> 12) ^ (l >> 11) ^ (l >> 10) ^ 1) & 1;
        self.noise_timer -= step;
        if self.noise_timer < 0 {
            self.noise = (l << 1) | parity;
            self.noise_timer += 0x20000 >> shift;
            if self.noise_timer < 0 {
                self.noise_timer += 0x20000 >> shift;
            }
        }
    }

    fn reverb_regs(&self) -> ReverbRegs {
        let esa = self.addr(ESA);
        let eea = (((self.raw(EEA) as u32) & 0x3F) << 16 | 0xFFFF) & ADDR_MASK;
        let mut addr = [0u32; 22];
        for (i, a) in addr.iter_mut().enumerate() {
            *a = self.addr(REV_ADDR + 4 * i as u32);
        }
        let mut vol = [0i32; 10];
        for (i, v) in vol.iter_mut().enumerate() {
            *v = self.vregs[REV_VOL + i] as i16 as i32;
        }
        ReverbRegs {
            esa,
            eea,
            addr,
            vol,
        }
    }

    /// One 48 kHz tick. `ext` is the external input (core 0's output for
    /// core 1), `open` the same before it was cut to 16 bits. Returns this
    /// core's output both ways; the open one never comes back to the machine.
    pub fn tick(&mut self, ext: [i32; 2], open: [i32; 2], mem: &mut SoundMem) -> ([i32; 2], [i32; 2]) {
        // Key on / off written since the last tick. Assumption (SPU2): when
        // both hit a voice in one tick, the key on wins.
        if self.kon | self.koff != 0 {
            for v in 0..VOICES {
                let bit = 1u32 << v;
                if self.koff & bit != 0 {
                    self.voices[v].key_off();
                }
                if self.kon & bit != 0 {
                    let ssa = self.addr(VADDR + v as u32 * VADDR_STRIDE);
                    self.voices[v].key_on(ssa, mem);
                    self.endx &= !bit;
                }
            }
            self.kon = 0;
            self.koff = 0;
        }
        self.noise_tick();

        let pmon = self.mask(PMON);
        let non = self.mask(NON);
        let (vl, vel) = (self.mask(VMIXL), self.mask(VMIXEL));
        let (vr, ver) = (self.mask(VMIXR), self.mask(VMIXER));
        let mut dry = [0i32; 2];
        let mut wet = [0i32; 2];
        let mut prev = 0i32;
        for (n, voice) in self.voices.iter_mut().enumerate() {
            let bit = 1u32 << n;
            let raw = if non & bit != 0 {
                self.noise as i16 as i32
            } else if voice.env.level == 0 {
                // Silent whatever the sample is.
                0
            } else {
                voice.interpolate()
            };
            let out = (raw * voice.env.level) >> 15;
            voice.out = out;
            volume_tick(voice.voll, &mut voice.vol[0]);
            volume_tick(voice.volr, &mut voice.vol[1]);
            let l = (out * voice.vol[0].level) >> 15;
            let r = (out * voice.vol[1].level) >> 15;
            if vl & bit != 0 {
                dry[0] += l;
            }
            if vr & bit != 0 {
                dry[1] += r;
            }
            if vel & bit != 0 {
                wet[0] += l;
            }
            if ver & bit != 0 {
                wet[1] += r;
            }
            voice.envelope_tick();
            let m = (pmon & bit != 0 && n > 0).then_some(prev);
            if voice.advance(m, mem) {
                self.endx |= bit;
            }
            prev = out;
        }
        if self.attr() & ATTR_UNMUTE == 0 {
            dry = [0; 2];
            wet = [0; 2];
        }

        // Streaming input.
        let base = self.input_base();
        let sin_raw = [
            mem.read(base + self.in_pos) as i16 as i32,
            mem.read(base + INPUT_RIGHT + self.in_pos) as i16 as i32,
        ];
        self.in_pos = (self.in_pos + 1) % (2 * INPUT_HALF);
        if self.in_pos % INPUT_HALF == 0 {
            self.in_free = true;
            self.adma_fill(mem);
        }
        let vol = |slot: usize| self.vregs[slot] as i16 as i32;
        // Core 1 mixes core 0 through the first input gain pair.
        // The firmware drives 0x790/2 at full scale with 0x794/6 zero.
        let sin = [
            (sin_raw[0] * vol(BVOLL)) >> 15,
            (sin_raw[1] * vol(BVOLL + 1)) >> 15,
        ];
        let min = [(ext[0] * vol(AVOLL)) >> 15, (ext[1] * vol(AVOLL + 1)) >> 15];

        let mm = self.raw(MMIX);
        let pick = |bit: u16, v: i32| if mm & bit != 0 { v } else { 0 };
        let dry_l = pick(MMIX_MSNDL, dry[0]) + pick(MMIX_MINL, min[0]) + pick(MMIX_SINL, sin[0]);
        let dry_r = pick(MMIX_MSNDR, dry[1]) + pick(MMIX_MINR, min[1]) + pick(MMIX_SINR, sin[1]);
        let wet_l = pick(MMIX_MSNDEL, wet[0]) + pick(MMIX_MINEL, min[0]) + pick(MMIX_SINEL, sin[0]);
        let wet_r = pick(MMIX_MSNDER, wet[1]) + pick(MMIX_MINER, min[1]) + pick(MMIX_SINER, sin[1]);

        let min_open = [0, 1].map(|c| ((open[c] as i64 * vol(AVOLL + c) as i64) >> 15) as i32);
        let open_l = pick(MMIX_MSNDL, dry[0]) + pick(MMIX_MINL, min_open[0]) + pick(MMIX_SINL, sin[0]);
        let open_r = pick(MMIX_MSNDR, dry[1]) + pick(MMIX_MINR, min_open[1]) + pick(MMIX_SINR, sin[1]);

        let regs = self.reverb_regs();
        let fx = self.attr() & ATTR_FX != 0;
        let rev = self
            .reverb
            .tick([sat16(wet_l), sat16(wet_r)], &regs, fx, mem);
        let rev = [(rev[0] * vol(EVOLL)) >> 15, (rev[1] * vol(EVOLL + 1)) >> 15];

        volume_tick(self.vregs[MVOLL], &mut self.mvol[0]);
        volume_tick(self.vregs[MVOLL + 1], &mut self.mvol[1]);
        let full = |v: i32, c: usize| (((v + rev[c]) as i64 * self.mvol[c].level as i64) >> 15) as i32;
        (
            [
                sat16((sat16(sat16(dry_l) + rev[0]) * self.mvol[0].level) >> 15),
                sat16((sat16(sat16(dry_r) + rev[1]) * self.mvol[1].level) >> 15),
            ],
            [full(open_l, 0), full(open_r, 1)],
        )
    }

    pub fn save(&self, w: &mut Writer) {
        w.u16s(&self.regs);
        w.u16s(&self.vregs);
        for v in &self.voices {
            v.save(w);
        }
        for m in &self.mvol {
            w.i32(m.level);
            w.u32(m.counter);
        }
        w.u32(self.endx);
        w.u32(self.kon);
        w.u32(self.koff);
        w.u32(self.tsa_cur);
        w.u16(self.noise);
        w.i32(self.noise_timer);
        self.reverb.save(w);
        let q: Vec<u16> = self.adma.iter().copied().collect();
        w.u16s(&q);
        w.u32(self.in_pos);
        w.bool(self.in_free);
        w.bool(self.dma_busy);
        w.bool(self.dma_done);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        let e = |x: String| format!("spu2 core: {x}");
        r.u16s_into(&mut self.regs).map_err(e)?;
        r.u16s_into(&mut self.vregs).map_err(e)?;
        for v in self.voices.iter_mut() {
            v.load(r)?;
        }
        for m in self.mvol.iter_mut() {
            m.level = r.i32().map_err(e)?;
            m.counter = r.u32().map_err(e)?;
            if !(-0x8000..=0x7FFF).contains(&m.level) || m.counter > 0xFFFF {
                return Err("spu2 core: bad master volume".into());
            }
        }
        self.endx = r.u32().map_err(e)? & 0xFF_FFFF;
        self.kon = r.u32().map_err(e)? & 0xFF_FFFF;
        self.koff = r.u32().map_err(e)? & 0xFF_FFFF;
        self.tsa_cur = r.u32().map_err(e)? & ADDR_MASK;
        self.noise = r.u16().map_err(e)?;
        self.noise_timer = r.i32().map_err(e)?;
        self.reverb.load(r)?;
        let q = r.u16s().map_err(e)?;
        self.adma = q.into();
        self.in_pos = r.u32().map_err(e)?;
        if self.in_pos >= 2 * INPUT_HALF {
            return Err("spu2 core: bad input position".into());
        }
        self.in_free = r.bool().map_err(e)?;
        Ok(())
    }

    pub fn load_dma(&mut self, r: &mut Reader) -> Result<(), String> {
        let e = |x: String| format!("spu2 core: {x}");
        self.dma_busy = r.bool().map_err(e)?;
        self.dma_done = r.bool().map_err(e)?;
        Ok(())
    }
}
