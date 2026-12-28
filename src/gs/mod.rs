//! Graphics Synthesizer: local memory, general and privileged
//! registers, vertex queue, CLUT buffer, the software reference renderer
//! and the PCRTC output. Written from the GS User's Manual.
//!
//! Drawing is synchronous: a vertex kick rasterizes the primitive into
//! [`Gs::mem`] before `write_reg` returns.

pub mod gif;
#[cfg(feature = "host-gpu")]
pub mod gpu;
pub mod pcrtc;
pub mod pixel;
pub mod prim;
pub mod raster;
pub mod regs;
pub mod run;
pub mod swizzle;
pub mod tex;
pub mod transfer;

#[cfg(test)]
mod tests;

use aruan_snap::{Reader, Writer};

pub use gif::{Gif, GifEvent};
pub use prim::{DrawCtx, Prim, Vertex};
pub use regs::*;
pub use swizzle::{
    MEM_SIZE, addr_psmct16, addr_psmct16s, addr_psmct32, addr_psmt4, addr_psmt8, addr_psmz16,
    addr_psmz16s, addr_psmz32, read_pixel, write_pixel,
};
pub use tex::ClutBuf;
use transfer::Transfer;

/// GS work in submission order, recorded (when [`Gs::events`] is set)
/// for a renderer that draws outside `Gs` (`gpu::GsGpu`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GsEvent {
    /// A primitive, exactly as the software renderer draws it.
    Prim(Prim),
    /// A long run of PACKED geometry begins: its context and vertex state.
    RunStart(run::RunStart),
    /// The run's next quadwords.
    RunData(run::RunData),
    /// A CLUT load whose CLD condition was met, with the TEX0 / TEXCLUT
    /// in effect (the load reads local memory at this point).
    ClutLoad { tex0: Tex0, texclut: Texclut },
    /// TRXDIR write, with BITBLTBUF / TRXPOS / TRXREG at that moment.
    Transfer {
        bitbltbuf: u64,
        trxpos: u64,
        trxreg: u64,
        xdir: u32,
    },
    /// 64 bits of host -> local data taken by the transfer in progress.
    Image(u64),
    /// Adjacent HWREG writes. Only the first len words are initialized
    /// with transfer data. A non-image command always ends a batch.
    ImageBatch { words: [u64; 32], len: u8 },
}

impl GsEvent {
    /// Work in the event, in single primitives or transfer commands.
    pub fn weight(&self) -> usize {
        match self {
            GsEvent::RunData(d) => d.quads().len() / 2,
            _ => 1,
        }
    }
}

/// Size of the ring of recent register writes kept for debug dumps.
pub const RECENT_LEN: usize = 4096;

/// The last [`RECENT_LEN`] register writes, oldest first when read. The
/// ring is on the hot path — every kicked vertex writes ST, RGBAQ and
/// XYZ — so a write only stores into the fixed buffer and bumps the two
/// counters; nothing is moved or taken.
pub struct Recent {
    buf: Box<[(u8, u64)]>,
    /// Index of the oldest entry.
    start: usize,
    /// Entries held (up to [`RECENT_LEN`]).
    n: usize,
}

impl Default for Recent {
    fn default() -> Self {
        Self::new()
    }
}

impl Recent {
    pub fn new() -> Recent {
        Recent {
            buf: vec![(0u8, 0u64); RECENT_LEN].into_boxed_slice(),
            start: 0,
            n: 0,
        }
    }

    /// Appends one write; when full the oldest entry is overwritten.
    #[inline(always)]
    pub fn log(&mut self, reg: u8, data: u64) {
        let at = self.start + self.n;
        let at = if at >= RECENT_LEN { at - RECENT_LEN } else { at };
        self.buf[at] = (reg, data);
        if self.n < RECENT_LEN {
            self.n += 1;
        } else {
            self.start += 1;
            if self.start == RECENT_LEN {
                self.start = 0;
            }
        }
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub fn clear(&mut self) {
        self.start = 0;
        self.n = 0;
    }

    pub fn front(&self) -> Option<&(u8, u64)> {
        (self.n != 0).then(|| {
            let at = if self.start >= RECENT_LEN { self.start - RECENT_LEN } else { self.start };
            &self.buf[at]
        })
    }

    pub fn back(&self) -> Option<&(u8, u64)> {
        (self.n != 0).then(|| &self.buf[(self.start + self.n - 1) % RECENT_LEN])
    }

    /// Oldest first.
    pub fn iter(&self) -> impl Iterator<Item = &(u8, u64)> + '_ {
        let (start, n) = (self.start, self.n);
        (0..n).map(move |i| &self.buf[(start + i) % RECENT_LEN])
    }
}

impl PartialEq for Recent {
    fn eq(&self, other: &Recent) -> bool {
        self.n == other.n && self.iter().eq(other.iter())
    }
}

impl Eq for Recent {}

impl std::fmt::Debug for Recent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Recent({})", self.n)
    }
}

// CSR bits.
pub const CSR_SIGNAL: u64 = 1 << 0;
pub const CSR_FINISH: u64 = 1 << 1;
pub const CSR_HSINT: u64 = 1 << 2;
pub const CSR_VSINT: u64 = 1 << 3;
pub const CSR_EDWINT: u64 = 1 << 4;
pub const CSR_EVENTS: u64 = 0x1F;
pub const CSR_RESET: u64 = 1 << 9;
pub const CSR_NFIELD: u64 = 1 << 12;
pub const CSR_FIELD: u64 = 1 << 13;
/// assumption: the FIFO always reads as empty (01): drawing is synchronous.
pub const CSR_FIFO_EMPTY: u64 = 1 << 14;
/// assumption: REV / ID values read back in CSR bits 31:16 (unverified,
/// adjust from measurements).
pub const CSR_REV_ID: u64 = 0x551B << 16;
/// assumption: IMR after reset masks every interrupt.
pub const IMR_RESET: u64 = 0x7F00;

const STATE_MAGIC: u32 = 0x3253_4741; // "AGS2"
const STATE_VERSION: u32 = 1;
const NPRIV: usize = 19;

pub struct Gs {
    /// 4 MiB local memory.
    pub mem: Vec<u8>,
    /// General registers, raw, by address (0x00..=0x7F).
    pub regs: [u64; NREGS],
    /// On-chip CLUT buffer.
    pub clut: ClutBuf,
    /// CBP0 / CBP1 for the CLD load conditions.
    pub cbp0: u32,
    pub cbp1: u32,
    pub(crate) vq: [Vertex; 3],
    pub(crate) vq_len: usize,
    pub(crate) xfer: Transfer,
    pub pmode: u64,
    pub smode1: u64,
    pub smode2: u64,
    pub srfsh: u64,
    pub synch1: u64,
    pub synch2: u64,
    pub syncv: u64,
    pub dispfb1: u64,
    pub display1: u64,
    pub dispfb2: u64,
    pub display2: u64,
    pub extbuf: u64,
    pub extdata: u64,
    pub extwrite: u64,
    pub bgcolor: u64,
    /// CSR event bits (4:0) and FIELD / NFIELD; the constant fields are
    /// added on read.
    pub csr: u64,
    pub imr: u64,
    pub busdir: u64,
    pub siglblid: u64,
    /// A SIGNAL that arrived while the previous one was still pending:
    /// held until CSR.SIGNAL is cleared (the GS stalls meanwhile).
    pub signal_held: Option<u64>,
    /// Last register writes (address, data), newest at the back.
    pub recent: Recent,
    /// When set, every drawn primitive is also appended here (for a GPU
    /// backend or tests). Not part of savestates.
    pub prim_log: Option<Vec<Prim>>,
    /// When set, drawing, CLUT loads and transfers are also appended here
    /// in order (for a GPU backend). Not part of savestates.
    pub events: Option<Vec<GsEvent>>,
    /// False while another renderer owns local memory: primitives, CLUT
    /// loads, host -> local writes and local -> local copies are only
    /// recorded in `events`, and `mem` / `clut` go stale until the
    /// renderer writes them back. True (the default) draws here.
    pub local_draw: bool,
}

impl Default for Gs {
    fn default() -> Self {
        Self::new()
    }
}

impl Gs {
    pub fn new() -> Gs {
        let mut g = Gs {
            mem: vec![0; MEM_SIZE],
            regs: [0; NREGS],
            clut: [0; 512],
            cbp0: 0,
            cbp1: 0,
            vq: [Vertex::default(); 3],
            vq_len: 0,
            xfer: Transfer::default(),
            pmode: 0,
            smode1: 0,
            smode2: 0,
            srfsh: 0,
            synch1: 0,
            synch2: 0,
            syncv: 0,
            dispfb1: 0,
            display1: 0,
            dispfb2: 0,
            display2: 0,
            extbuf: 0,
            extdata: 0,
            extwrite: 0,
            bgcolor: 0,
            csr: 0,
            imr: IMR_RESET,
            busdir: 0,
            siglblid: 0,
            signal_held: None,
            recent: Recent::new(),
            prim_log: None,
            events: None,
            local_draw: true,
        };
        g.reset();
        g
    }

    /// Power-on state: memory cleared, registers zero, interrupts masked.
    pub fn reset(&mut self) {
        self.mem.iter_mut().for_each(|b| *b = 0);
        self.clut = [0; 512];
        self.cbp0 = 0;
        self.cbp1 = 0;
        self.set_privs([0; NPRIV]);
        self.imr = IMR_RESET;
        self.recent.clear();
        self.reset_drawing();
    }

    /// CSR.RESET: drawing state, queue, transfer and events.
    /// assumption: local memory, the CLUT buffer and the PCRTC registers
    /// are kept.
    pub(crate) fn reset_drawing(&mut self) {
        self.regs = [0; NREGS];
        // assumption: RGBAQ.Q powers on as 1.0 and PRMODECONT.AC as 1
        // (attributes from PRIM).
        self.regs[RGBAQ as usize] = (1.0f32.to_bits() as u64) << 32;
        self.regs[PRMODECONT as usize] = 1;
        self.vq_len = 0;
        self.xfer = Transfer::default();
        self.csr &= CSR_FIELD | CSR_NFIELD;
        self.signal_held = None;
    }

    /// Trades what drawing works with, for a GS whose packets are taken care
    /// of elsewhere. Local memory and the EE's registers stay, and so does a
    /// transfer to the EE unless `other` began one of its own.
    pub(crate) fn exchange_drawing(&mut self, other: &mut Gs) {
        std::mem::swap(&mut self.regs, &mut other.regs);
        std::mem::swap(&mut self.cbp0, &mut other.cbp0);
        std::mem::swap(&mut self.cbp1, &mut other.cbp1);
        std::mem::swap(&mut self.vq, &mut other.vq);
        std::mem::swap(&mut self.vq_len, &mut other.vq_len);
        std::mem::swap(&mut self.events, &mut other.events);
        std::mem::swap(&mut self.local_draw, &mut other.local_draw);
        if self.xfer.dir != transfer::XFER_LOCAL_TO_HOST || other.xfer.dir != transfer::XFER_NONE {
            std::mem::swap(&mut self.xfer, &mut other.xfer);
        }
    }

    /// The registers a picture is read out by.
    pub(crate) fn display(&self) -> [u64; 9] {
        [self.pmode, self.smode1, self.smode2, self.dispfb1, self.display1, self.dispfb2, self.display2, self.bgcolor, self.csr]
    }

    pub(crate) fn set_display(&mut self, r: [u64; 9]) {
        [self.pmode, self.smode1, self.smode2, self.dispfb1, self.display1, self.dispfb2, self.display2, self.bgcolor, self.csr] = r;
    }

    fn log(&mut self, reg: u8, data: u64) {
        self.recent.log(reg, data);
    }

    /// General register write (A+D / REGLIST / PACKED output). Drawing
    /// happens synchronously on a vertex kick.
    pub fn write_reg(&mut self, reg: u8, data: u64) {
        self.log(reg, data);
        let r = reg as usize;
        if r >= NREGS {
            return;
        }
        match reg {
            PRIM => {
                self.regs[r] = data & 0x7FF;
                self.vq_len = 0;
            }
            XYZF2 | XYZ2 | XYZF3 | XYZ3 => {
                self.regs[r] = data;
                self.vertex_kick(reg, data, matches!(reg, XYZF2 | XYZ2));
            }
            TEX0_1 | TEX0_2 => {
                self.regs[r] = data;
                self.clut_load_check(Tex0::from(data));
            }
            TEX2_1 | TEX2_2 => {
                self.regs[r] = data;
                let t = (reg - TEX2_1) as usize + TEX0_1 as usize;
                self.regs[t] = (self.regs[t] & !TEX2_MASK) | (data & TEX2_MASK);
                self.clut_load_check(Tex0::from(self.regs[t]));
            }
            TRXDIR => {
                self.regs[r] = data;
                if let Some(ev) = self.events.as_mut() {
                    #[cfg(feature = "observe")]
                    crate::observe::gs_prep(|s| s.transfer += 1);
                    ev.push(GsEvent::Transfer {
                        bitbltbuf: self.regs[BITBLTBUF as usize],
                        trxpos: self.regs[TRXPOS as usize],
                        trxreg: self.regs[TRXREG as usize],
                        xdir: data as u32 & 3,
                    });
                }
                self.start_transfer(data as u32 & 3);
            }
            HWREG => {
                self.regs[r] = data;
                self.write_hwreg(data);
            }
            SIGNAL => {
                self.regs[r] = data;
                if self.csr & CSR_SIGNAL != 0 {
                    self.signal_held = Some(data);
                } else {
                    self.apply_signal(data);
                }
            }
            FINISH => {
                self.regs[r] = data;
                self.csr |= CSR_FINISH;
            }
            LABEL => {
                self.regs[r] = data;
                let (id, mask) = (data & 0xFFFF_FFFF, data >> 32);
                let old = self.siglblid >> 32;
                let new = (old & !mask) | (id & mask);
                self.siglblid = (self.siglblid & 0xFFFF_FFFF) | new << 32;
            }
            _ => self.regs[r] = data,
        }
    }

    fn apply_signal(&mut self, data: u64) {
        let (id, mask) = (data & 0xFFFF_FFFF, data >> 32);
        let old = self.siglblid & 0xFFFF_FFFF;
        self.siglblid = (self.siglblid & !0xFFFF_FFFF) | ((old & !mask) | (id & mask));
        self.csr |= CSR_SIGNAL;
    }

    /// True while a second SIGNAL is held: the system must stop feeding
    /// the GS until CSR.SIGNAL is cleared.
    pub fn stalled(&self) -> bool {
        self.signal_held.is_some()
    }

    /// CLD handling on TEX0 / TEX2 writes.
    /// assumption: non-indexed texture modes never load the CLUT (but CLD
    /// 2 / 3 still do not update CBP0 / CBP1 for them).
    fn clut_load_check(&mut self, t: Tex0) {
        if !psm_indexed(t.psm) {
            return;
        }
        let load = match t.cld {
            1 => true,
            2 => {
                self.cbp0 = t.cbp;
                true
            }
            3 => {
                self.cbp1 = t.cbp;
                true
            }
            4 => {
                let l = self.cbp0 != t.cbp;
                self.cbp0 = t.cbp;
                l
            }
            5 => {
                let l = self.cbp1 != t.cbp;
                self.cbp1 = t.cbp;
                l
            }
            _ => false,
        };
        if load {
            let tc = Texclut::from(self.regs[TEXCLUT as usize]);
            if self.local_draw {
                tex::load_clut(&self.mem, &mut self.clut, &t, &tc);
            }
            if let Some(ev) = self.events.as_mut() {
                #[cfg(feature = "observe")]
                crate::observe::gs_prep(|s| s.clut_load += 1);
                ev.push(GsEvent::ClutLoad {
                    tex0: t,
                    texclut: tc,
                });
            }
        }
    }

    fn priv_slot(&mut self, base: u32) -> Option<&mut u64> {
        Some(match base {
            P_PMODE => &mut self.pmode,
            P_SMODE1 => &mut self.smode1,
            P_SMODE2 => &mut self.smode2,
            P_SRFSH => &mut self.srfsh,
            P_SYNCH1 => &mut self.synch1,
            P_SYNCH2 => &mut self.synch2,
            P_SYNCV => &mut self.syncv,
            P_DISPFB1 => &mut self.dispfb1,
            P_DISPLAY1 => &mut self.display1,
            P_DISPFB2 => &mut self.dispfb2,
            P_DISPLAY2 => &mut self.display2,
            P_EXTBUF => &mut self.extbuf,
            P_EXTDATA => &mut self.extdata,
            P_EXTWRITE => &mut self.extwrite,
            P_BGCOLOR => &mut self.bgcolor,
            P_IMR => &mut self.imr,
            P_BUSDIR => &mut self.busdir,
            P_SIGLBLID => &mut self.siglblid,
            _ => return None,
        })
    }

    fn csr_value(&self) -> u64 {
        (self.csr & (CSR_EVENTS | CSR_FIELD | CSR_NFIELD)) | CSR_FIFO_EMPTY | CSR_REV_ID
    }

    /// Privileged register read; `off` from 0x1200_0000. Bit 2 of the
    /// offset reads the upper 32 bits.
    /// assumption: write-only registers read back what was written.
    pub fn priv_read(&mut self, off: u32) -> u64 {
        let base = off & !0xF;
        let v = if base == P_CSR {
            self.csr_value()
        } else {
            self.priv_slot(base).map_or(0, |r| *r)
        };
        if off & 8 != 0 {
            0
        } else if off & 4 != 0 {
            v >> 32
        } else {
            v
        }
    }

    /// Privileged register write. A write at the register's offset sets
    /// all 64 bits; bit 2 of the offset sets the upper 32 bits only.
    /// CSR: writing 1 to an event bit clears it, RESET resets drawing.
    pub fn priv_write(&mut self, off: u32, v: u64) {
        let base = off & !0xF;
        if off & 8 != 0 {
            return;
        }
        if base == P_CSR {
            if off & 4 != 0 {
                return;
            }
            self.csr &= !(v & CSR_EVENTS);
            if v & CSR_SIGNAL != 0
                && let Some(d) = self.signal_held.take()
            {
                self.apply_signal(d);
            }
            if v & CSR_RESET != 0 {
                self.reset_drawing();
            }
            return;
        }
        let hi = off & 4 != 0;
        if let Some(r) = self.priv_slot(base) {
            *r = if hi {
                (*r & 0xFFFF_FFFF) | (v << 32)
            } else {
                v
            };
        }
    }

    /// Vertical blank start: VSINT, and FIELD follows the field shown.
    pub fn vsync(&mut self, odd_field: bool) {
        self.csr |= CSR_VSINT;
        if odd_field {
            self.csr |= CSR_FIELD;
        } else {
            self.csr &= !CSR_FIELD;
        }
    }

    pub fn hsync(&mut self) {
        self.csr |= CSR_HSINT;
    }

    /// Any CSR event not masked by IMR (bits 12:8 mask events 4:0).
    pub fn irq(&self) -> bool {
        self.csr & CSR_EVENTS & !(self.imr >> 8) != 0
    }

    /// True while a host transfer is in progress.
    pub fn transfer_active(&self) -> bool {
        self.xfer.dir != transfer::XFER_NONE
    }

    /// CLUT buffer entries as colours (0xAARRGGBB).
    pub fn clut_colors(&self, cpsm: u32, csa: u32, count: u32) -> Vec<u32> {
        let texa = Texa::from(self.regs[TEXA as usize]);
        (0..count)
            .map(|i| abgr_to_argb(tex::clut_lookup(&self.clut, cpsm, csa, i, &texa)))
            .collect()
    }

    /// Decodes a buffer area to 0xAARRGGBB with the GS's own alpha (0x80
    /// = 1.0; 24-bit modes 0x80, 16-bit modes 0x80 / 0). Indexed modes
    /// show their index as grey; Z modes their raw value.
    pub fn decode_area(&self, bp: u32, bw: u32, psm: u32, w: u32, h: u32) -> Vec<u32> {
        self.decode_area_clut(bp, bw, psm, w, h, None)
    }

    /// Like [`Gs::decode_area`], indexed modes through `clut` (colours as
    /// 0xAARRGGBB, e.g. from [`Gs::clut_colors`]) when given.
    pub fn decode_area_clut(
        &self,
        bp: u32,
        bw: u32,
        psm: u32,
        w: u32,
        h: u32,
        clut: Option<&[u32]>,
    ) -> Vec<u32> {
        let mut out = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let raw = read_pixel(&self.mem, psm, bp, bw, x, y);
                let c = match psm {
                    PSMZ32 | PSMZ24 | PSMZ16 | PSMZ16S => raw,
                    _ if psm_indexed(psm) => match clut {
                        Some(c) => c.get(raw as usize).copied().unwrap_or(0),
                        None => {
                            let g = if psm_bits(psm) == 4 { raw * 17 } else { raw };
                            0xFF00_0000 | g << 16 | g << 8 | g
                        }
                    },
                    _ => abgr_to_argb(pixel::fb_color(raw, psm)),
                };
                out.push(c);
            }
        }
        out
    }

    fn privs(&self) -> [u64; NPRIV] {
        [
            self.pmode,
            self.smode1,
            self.smode2,
            self.srfsh,
            self.synch1,
            self.synch2,
            self.syncv,
            self.dispfb1,
            self.display1,
            self.dispfb2,
            self.display2,
            self.extbuf,
            self.extdata,
            self.extwrite,
            self.bgcolor,
            self.csr,
            self.imr,
            self.busdir,
            self.siglblid,
        ]
    }

    fn set_privs(&mut self, p: [u64; NPRIV]) {
        [
            self.pmode,
            self.smode1,
            self.smode2,
            self.srfsh,
            self.synch1,
            self.synch2,
            self.syncv,
            self.dispfb1,
            self.display1,
            self.dispfb2,
            self.display2,
            self.extbuf,
            self.extdata,
            self.extwrite,
            self.bgcolor,
            self.csr,
            self.imr,
            self.busdir,
            self.siglblid,
        ] = p;
    }

    pub fn save(&self, w: &mut Writer) {
        w.u32(STATE_MAGIC);
        w.u32(STATE_VERSION);
        w.bytes(&self.mem);
        for &r in self.regs.iter() {
            w.u64(r);
        }
        w.u16s(&self.clut);
        w.u32(self.cbp0);
        w.u32(self.cbp1);
        w.u32(self.vq_len as u32);
        for v in self.vq.iter() {
            w.i32(v.x);
            w.i32(v.y);
            w.u32(v.z);
            w.u8(v.f);
            w.u32(u32::from_le_bytes(v.rgba));
            w.u32(v.s.to_bits());
            w.u32(v.t.to_bits());
            w.u32(v.q.to_bits());
            w.u32(v.u);
            w.u32(v.v);
        }
        self.xfer.save(w);
        for v in self.privs() {
            w.u64(v);
        }
        w.bool(self.signal_held.is_some());
        w.u64(self.signal_held.unwrap_or(0));
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        if r.u32()? != STATE_MAGIC {
            return Err("gs: not a GS state".into());
        }
        if r.u32()? != STATE_VERSION {
            return Err("gs: unsupported GS state version".into());
        }
        r.bytes_into(&mut self.mem)?;
        for i in 0..NREGS {
            self.regs[i] = r.u64()?;
        }
        r.u16s_into(&mut self.clut)?;
        self.cbp0 = r.u32()?;
        self.cbp1 = r.u32()?;
        let n = r.u32()? as usize;
        if n > 3 {
            return Err("gs: bad vertex queue".into());
        }
        self.vq_len = n;
        for v in self.vq.iter_mut() {
            v.x = r.i32()?;
            v.y = r.i32()?;
            v.z = r.u32()?;
            v.f = r.u8()?;
            v.rgba = r.u32()?.to_le_bytes();
            v.s = f32::from_bits(r.u32()?);
            v.t = f32::from_bits(r.u32()?);
            v.q = f32::from_bits(r.u32()?);
            v.u = r.u32()?;
            v.v = r.u32()?;
        }
        self.xfer.load(r)?;
        let mut p = [0u64; NPRIV];
        for v in p.iter_mut() {
            *v = r.u64()?;
        }
        self.set_privs(p);
        let held = r.bool()?;
        let d = r.u64()?;
        self.signal_held = held.then_some(d);
        Ok(())
    }
}

/// CT32 order (R in bits 7:0) to 0xAARRGGBB.
pub fn abgr_to_argb(c: u32) -> u32 {
    (c & 0xFF00_FF00) | (c & 0xFF) << 16 | (c >> 16 & 0xFF)
}
