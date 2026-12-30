//! SPU2: the IOP's sound processor. Two cores of 24 voices each share 2 MiB
//! of sound memory; core 0's output is core 1's external input and core 1
//! drives the 48 kHz stereo output.
//!
//! Register offsets are relative to 0x1F90_0000: core 0 at 0x000, core 1 at
//! 0x400 (voice parameters, switches, addresses, reverb addresses, ENDX /
//! STATX), then the two cores' volume / reverb-coefficient blocks at 0x760 +
//! core * 0x28 and the shared registers (IRQINFO, S/PDIF) from 0x7B0.

mod mem;
mod reverb;
mod tables;
mod unit;
mod voice;

#[cfg(test)]
mod tests;

use aruan_snap::{Reader, Writer};
use mem::SoundMem;
use unit::Core;

/// IOP clocks per output sample (36.864 MHz / 48 kHz).
pub const CYCLES_PER_SAMPLE: u64 = 768;

const MAGIC: &[u8] = b"AP2SPU2";
const VERSION: u32 = 2;

const VOL_BASE: u32 = 0x760;
const VOL_STRIDE: u32 = 0x28;
/// Shared registers start after the two volume blocks.
const SHARED_BASE: u32 = VOL_BASE + 2 * VOL_STRIDE; // 0x7B0
/// IRQINFO: bit 2 + core = that core's IRQA was hit.
const IRQINFO: u32 = 0x7C2;

/// Both SPU2 cores. Register offsets are relative to 0x1F90_0000.
pub struct Spu2 {
    mem: SoundMem,
    cores: [Core; 2],
    /// Shared registers 0x7B0..0x800 (S/PDIF; storage).
    shared: [u16; 0x28],
    /// IOP cycles not yet turned into samples.
    cycles: u64,
    /// Samples produced since power-on.
    ticks: u64,
    audio: Vec<i16>,
    /// The same sound before it is cut to 16 bits.
    open: Vec<i32>,
}

impl Default for Spu2 {
    fn default() -> Self {
        Self::new()
    }
}

impl Spu2 {
    pub fn new() -> Self {
        Spu2 {
            mem: SoundMem::new(),
            cores: [Core::new(0), Core::new(1)],
            shared: [0; 0x28],
            cycles: 0,
            ticks: 0,
            audio: Vec::new(),
            open: Vec::new(),
        }
    }

    pub fn read16(&mut self, off: u32) -> u16 {
        let off = off & 0x7FE;
        if off < VOL_BASE {
            let c = (off >> 10) as usize & 1;
            self.cores[c].read(off & 0x3FF, &mut self.mem)
        } else if off < SHARED_BASE {
            let rel = off - VOL_BASE;
            let c = (rel / VOL_STRIDE) as usize;
            self.cores[c].read_vol(((rel % VOL_STRIDE) / 2) as usize)
        } else if off == IRQINFO {
            self.irqinfo()
        } else {
            self.shared[((off - SHARED_BASE) / 2) as usize]
        }
    }

    pub fn write16(&mut self, off: u32, v: u16) {
        let off = off & 0x7FE;
        if off < VOL_BASE {
            let c = (off >> 10) as usize & 1;
            self.cores[c].write(off & 0x3FF, v, &mut self.mem);
        } else if off < SHARED_BASE {
            let rel = off - VOL_BASE;
            let c = (rel / VOL_STRIDE) as usize;
            self.cores[c].write_vol(((rel % VOL_STRIDE) / 2) as usize, v);
        } else if off != IRQINFO {
            // Assumption (SPU2): IRQINFO is read-only; a core's flag is
            // acknowledged by clearing its ATTR IRQ enable.
            self.shared[((off - SHARED_BASE) / 2) as usize] = v;
        }
    }

    fn irqinfo(&self) -> u16 {
        (self.mem.irq_flag[0] as u16) << 2 | (self.mem.irq_flag[1] as u16) << 3
    }

    /// IOP DMA into a core's sound memory (channel 4 = core 0, 7 = core 1).
    /// With the core's auto-DMA (ADMAS) on, the data is the streaming input:
    /// blocks of 256 left then 256 right samples, queued for the input
    /// buffer's free half. Otherwise it goes to the transfer address (TSA).
    pub fn dma_write(&mut self, core: usize, data: &[u16]) {
        self.cores[core & 1].dma_write(data, &mut self.mem);
    }

    /// IOP DMA out of a core's sound memory (from the transfer address).
    pub fn dma_read(&mut self, core: usize, out: &mut [u16]) {
        self.cores[core & 1].dma_read(out, &mut self.mem);
    }

    /// The core's auto-DMA (ADMAS) is on: DMA writes are the streaming input.
    pub fn adma_on(&self, core: usize) -> bool {
        self.cores[core & 1].adma_on()
    }

    /// STATX bits for a manual DMA: in flight, finished, or cancelled.
    pub fn set_manual_dma(&mut self, core: usize, busy: bool, done: bool) {
        self.cores[core & 1].set_manual_dma(busy, done);
    }

    /// True while the core's auto-DMA input wants another 512-halfword
    /// block (a free input half-buffer and less than one block queued). The
    /// DMA side can pace auto-DMA transfers on it.
    pub fn adma_wants_data(&self, core: usize) -> bool {
        self.cores[core & 1].adma_wants_data()
    }

    /// Advance by IOP cycles (36.864 MHz); output samples at 48 kHz.
    #[cfg(target_arch="x86_64")]
    pub(crate) fn to_sample(&self)->u64 { CYCLES_PER_SAMPLE - self.cycles }

    pub fn advance(&mut self, iop_cycles: u64) {
        self.cycles += iop_cycles;
        while self.cycles >= CYCLES_PER_SAMPLE {
            self.cycles -= CYCLES_PER_SAMPLE;
            self.tick();
        }
    }

    /// One 48 kHz output sample.
    fn tick(&mut self) {
        let [c0, c1] = &mut self.cores;
        let (out0, open0) = c0.tick([0; 2], [0; 2], &mut self.mem);
        let (out1, open1) = c1.tick(out0, open0, &mut self.mem);
        self.audio.extend(out1.map(|v| v as i16));
        self.open.extend(open1);
        self.ticks += 1;
    }

    /// The SPU2 interrupt line to the IOP INTC.
    pub fn irq(&self) -> bool {
        self.mem.irq_flag[0] || self.mem.irq_flag[1]
    }

    /// Interleaved stereo samples produced since the last call.
    pub fn take_audio(&mut self) -> Vec<i16> {
        self.open.clear();
        std::mem::take(&mut self.audio)
    }

    /// The same samples before they are cut to 16 bits: a loud mix goes past
    /// them. For front ends that turn peaks down instead.
    pub fn take_open_audio(&mut self) -> Vec<i32> {
        self.audio.clear();
        std::mem::take(&mut self.open)
    }

    /// Samples produced since power-on.
    pub fn samples(&self) -> u64 {
        self.ticks
    }

    /// Sound memory as words (debug dumps, tests).
    pub fn ram(&self) -> &[u16] {
        &self.mem.ram
    }

    pub fn save(&self, w: &mut Writer) {
        w.bytes(MAGIC);
        w.u32(VERSION);
        w.u16s(&self.mem.ram);
        for c in 0..2 {
            w.u32(self.mem.irqa[c]);
            w.bool(self.mem.irq_enable[c]);
            w.bool(self.mem.irq_flag[c]);
        }
        for c in &self.cores {
            c.save(w);
        }
        w.u16s(&self.shared);
        w.u64(self.cycles);
        w.u64(self.ticks);
    }

    /// Restores a state written by `save`. Bad or foreign data is refused and
    /// leaves the SPU2 unchanged.
    pub fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        let e = |x: String| format!("spu2: {x}");
        let magic = r.bytes().map_err(e)?;
        if magic != MAGIC {
            return Err("spu2: not an SPU2 state".into());
        }
        let ver = r.u32().map_err(e)?;
        if ver != 1 && ver != VERSION {
            return Err(format!("spu2: state version {ver}, expected {VERSION}"));
        }
        let mut next = Spu2::new();
        r.u16s_into(&mut next.mem.ram).map_err(e)?;
        for c in 0..2 {
            next.mem.irqa[c] = r.u32().map_err(e)? & mem::ADDR_MASK;
            next.mem.irq_enable[c] = r.bool().map_err(e)?;
            next.mem.irq_flag[c] = r.bool().map_err(e)?;
        }
        for c in next.cores.iter_mut() {
            c.load(r)?;
            if ver >= 2 {
                c.load_dma(r)?;
            }
        }
        r.u16s_into(&mut next.shared).map_err(e)?;
        next.cycles = r.u64().map_err(e)?;
        if next.cycles >= CYCLES_PER_SAMPLE {
            return Err("spu2: bad cycle count".into());
        }
        next.ticks = r.u64().map_err(e)?;
        next.audio = std::mem::take(&mut self.audio);
        next.open = std::mem::take(&mut self.open);
        *self = next;
        Ok(())
    }
}
