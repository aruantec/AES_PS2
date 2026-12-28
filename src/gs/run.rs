//! Long runs of PACKED geometry for a renderer on another thread.
//!
//! VU1 programs send vertices as hundreds of quadwords of one repeated
//! descriptor list (RGBAQ, ST, UV, FOG, XYZ). Nothing in such a run can
//! change the drawing context, raise a SIGNAL or touch local memory, so
//! the emulation thread hands over the quadwords as they are
//! ([`RunStart`], then [`RunData`]) and only works out the registers and
//! the vertex queue the run leaves behind. The renderer unpacks them with
//! the same [`Feed`].

use super::Gs;
use super::gif::*;
use super::prim::{self, DrawCtx, Vertex};
use super::regs::*;

/// Quadwords in one [`RunData`]; keeps `GsEvent` at the size of a `Prim`.
pub const RUN_QW: usize = 26;

/// Unpacks PACKED geometry descriptors the way the GIF does: the register
/// values vertices are built from, and the vertex queue.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Feed {
    pub kind: u32,
    pub vq: [Vertex; 3],
    pub vq_len: usize,
    /// Q of the last ST descriptor.
    pub q: u32,
    pub rgbaq: u64,
    pub st: u64,
    pub uv: u64,
    pub fog: u64,
}

impl Feed {
    fn start(gs: &Gs, q: u32) -> Feed {
        Feed {
            kind: gs.regs[PRIM as usize] as u32 & 7,
            vq: gs.vq,
            vq_len: gs.vq_len,
            q,
            rgbaq: gs.regs[RGBAQ as usize],
            st: gs.regs[ST as usize],
            uv: gs.regs[UV as usize],
            fog: gs.regs[FOG as usize],
        }
    }

    /// One quadword. Returns the register write it stands for (`None` for
    /// NOP); `emit` gets the vertex queue of every completed primitive.
    #[inline(always)]
    pub fn quad(&mut self, d: u32, q: &[u32; 4], emit: impl FnOnce(&[Vertex; 3])) -> Option<(u8, u64)> {
        let lo = q[0] as u64 | (q[1] as u64) << 32;
        Some(match d {
            DESC_RGBA => {
                let c = (q[0] & 0xFF) | (q[1] & 0xFF) << 8 | (q[2] & 0xFF) << 16 | (q[3] & 0xFF) << 24;
                self.rgbaq = c as u64 | (self.q as u64) << 32;
                (RGBAQ, self.rgbaq)
            }
            DESC_STQ => {
                self.st = lo;
                self.q = q[2];
                (ST, lo)
            }
            DESC_UV => {
                self.uv = (q[0] & 0x3FFF) as u64 | ((q[1] & 0x3FFF) as u64) << 16;
                (UV, self.uv)
            }
            DESC_FOG => {
                self.fog = (((q[3] >> 4) & 0xFF) as u64) << 56;
                (FOG, self.fog)
            }
            DESC_XYZF2 | DESC_XYZ2 => {
                self.kick(self.vertex(d, q), q[3] >> 15 & 1 == 0, emit);
                Self::xyz(d, q)
            }
            _ => return None,
        })
    }

    /// The vertex an XYZ descriptor makes of the registers.
    #[inline(always)]
    pub fn vertex(&self, d: u32, q: &[u32; 4]) -> Vertex {
        let (z, f) = if d == DESC_XYZF2 {
            ((q[2] >> 4) & 0xFF_FFFF, (q[3] >> 4) as u8)
        } else {
            (q[2], (self.fog >> 56) as u8)
        };
        Vertex {
            x: (q[0] & 0xFFFF) as i32,
            y: (q[1] & 0xFFFF) as i32,
            z,
            f,
            rgba: (self.rgbaq as u32).to_le_bytes(),
            s: f32::from_bits(self.st as u32),
            t: f32::from_bits((self.st >> 32) as u32),
            q: f32::from_bits((self.rgbaq >> 32) as u32),
            u: self.uv as u32 & 0x3FFF,
            v: (self.uv >> 16) as u32 & 0x3FFF,
        }
    }

    /// The vertex queue of `Gs::vertex_with_context`.
    #[inline(always)]
    fn kick(&mut self, v: Vertex, draw: bool, emit: impl FnOnce(&[Vertex; 3])) {
        self.vq[self.vq_len] = v;
        self.vq_len += 1;
        if self.vq_len < prim::vertices_needed(self.kind) {
            return;
        }
        if draw {
            emit(&self.vq);
        }
        match self.kind {
            PRIM_LINE_STRIP => {
                self.vq[0] = self.vq[1];
                self.vq_len = 1;
            }
            PRIM_TRIANGLE_STRIP => {
                self.vq[0] = self.vq[1];
                self.vq[1] = self.vq[2];
                self.vq_len = 2;
            }
            PRIM_TRIANGLE_FAN => {
                self.vq[1] = self.vq[2];
                self.vq_len = 2;
            }
            _ => self.vq_len = 0,
        }
    }

    /// The register an XYZ descriptor writes (ADC selects XYZ3 / XYZF3).
    #[inline(always)]
    fn xyz(d: u32, q: &[u32; 4]) -> (u8, u64) {
        let xy = (q[0] & 0xFFFF) as u64 | ((q[1] & 0xFFFF) as u64) << 16;
        let adc = q[3] >> 15 & 1 != 0;
        if d == DESC_XYZF2 {
            let f = ((q[3] >> 4) & 0xFF) as u64;
            (if adc { XYZF3 } else { XYZF2 }, xy | (((q[2] >> 4) & 0xFF_FFFF) as u64) << 32 | f << 56)
        } else {
            (if adc { XYZ3 } else { XYZ2 }, xy | (q[2] as u64) << 32)
        }
    }
}

/// The state a run starts from: the registers its drawing context decodes
/// from, the vertex queue and the descriptor list.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RunStart {
    attr: PrimAttr,
    regs: [u64; 19],
    pub(super) feed: Feed,
    pub(super) descs: u64,
    pub(super) nreg: u32,
}

impl RunStart {
    /// The drawing context and the window offset of the whole run.
    pub(super) fn context(&self) -> (DrawCtx, XyOffset) {
        (DrawCtx::from_snapshot(self.attr, &self.regs), XyOffset::from(self.regs[11]))
    }
}

/// Quadwords of the run opened by the last [`RunStart`]: whole loops of its
/// descriptor list.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RunData {
    q: [[u32; 4]; RUN_QW],
    len: u8,
}

impl RunData {
    pub fn quads(&self) -> &[[u32; 4]] {
        &self.q[..self.len as usize]
    }
}

/// XYZ descriptors in the list when it holds nothing but geometry (0: not
/// a list a run can carry).
fn kicks_per_loop(descs: u64, nreg: u32) -> usize {
    let mut kicks = 0;
    for i in 0..nreg {
        match (descs >> (4 * i)) as u32 & 15 {
            DESC_XYZF2 | DESC_XYZ2 => kicks += 1,
            DESC_RGBA | DESC_STQ | DESC_UV | DESC_FOG | DESC_NOP => {}
            _ => return 0,
        }
    }
    kicks
}

/// Hands whole loops of `data` to the renderer and leaves `gs` as the
/// scalar path would (the debug ring keeps only the writes at the end).
/// Returns the quadwords taken and the last Q; `None` when this is not a
/// run worth it.
pub(super) fn take(gs: &mut Gs, descs: u64, nreg: u32, q: u32, data: &[[u32; 4]]) -> Option<(usize, u32)> {
    let kind = gs.regs[PRIM as usize] as u32 & 7;
    let step = nreg as usize;
    let loops = data.len() / step;
    if gs.local_draw || gs.prim_log.is_some() || kind == 7 {
        #[cfg(feature = "observe")]
        crate::observe::gs_prep(|s| s.run_miss_other += 1);
        return None;
    }
    if loops * step < RUN_MIN {
        #[cfg(feature = "observe")]
        crate::observe::gs_prep(|s| s.run_miss_short += 1);
        return None;
    }
    if gs.vq_len >= prim::vertices_needed(kind) {
        #[cfg(feature = "observe")]
        crate::observe::gs_prep(|s| s.run_miss_mid += 1);
        return None;
    }
    // The first vertex of a fan has to be in the queue.
    if kind == PRIM_TRIANGLE_FAN && gs.vq_len == 0 {
        #[cfg(feature = "observe")]
        crate::observe::gs_prep(|s| s.run_miss_fan += 1);
        return None;
    }
    let kicks = kicks_per_loop(descs, nreg);
    if kicks == 0 {
        #[cfg(feature = "observe")]
        crate::observe::gs_prep(|s| s.run_miss_layout += 1);
        return None;
    }
    let data = &data[..loops * step];
    let attr = Gs::attr_of(&gs.regs);
    let regs = DrawCtx::addresses(attr.ctxt as u8).map(|a| gs.regs[a as usize]);
    let mut feed = Feed::start(gs, q);
    let events = gs.events.as_mut()?;
    #[cfg(feature = "observe")]
    crate::observe::gs_prep(|s| {
        s.run_take += 1;
        s.run_quads += data.len() as u64;
        s.run_start += 1;
    });
    events.push(super::GsEvent::RunStart(RunStart { attr, regs, feed, descs, nreg }));
    let whole = RUN_QW / step * step;
    let mut rest = data;
    while !rest.is_empty() {
        let n = whole.min(rest.len());
        // A copy of fixed length is the faster one. Nobody looks at what
        // lies behind the end.
        let q = rest.first_chunk::<RUN_QW>().copied().unwrap_or_else(|| {
            let mut q = [[0; 4]; RUN_QW];
            q[..n].copy_from_slice(&rest[..n]);
            q
        });
        events.push(super::GsEvent::RunData(RunData { q, len: n as u8 }));
        rest = &rest[n..];
    }
    // Only the last vertices stay visible. Three of them fill the queue;
    // their colour may come from the loop before and its Q from the one
    // before that.
    let skip = loops.saturating_sub(2 + 3usize.div_ceil(kicks));
    if skip > 0 {
        let need = prim::vertices_needed(kind);
        let n = feed.vq_len + skip * kicks;
        feed.vq_len = match kind {
            PRIM_LINE_STRIP | PRIM_TRIANGLE_STRIP | PRIM_TRIANGLE_FAN => n.min(need - 1),
            _ => n % need,
        };
    }
    let (before, tail) = data.split_at(skip * step);
    let desc = |i: usize| (descs >> (4 * i)) as u32 & 15;
    let mut written = [false; NREGS];
    for l in tail.chunks_exact(step) {
        for (i, q) in l.iter().enumerate() {
            if let Some((reg, v)) = feed.quad(desc(i), q, |_| {}) {
                gs.log(reg, v);
                gs.regs[reg as usize] = v;
                written[reg as usize] = true;
            }
        }
    }
    // XYZ2 and XYZ3 keep their last write each, however long ago.
    for i in 0..step {
        let d = desc(i);
        let pair = match d {
            DESC_XYZF2 => [XYZF2, XYZF3],
            DESC_XYZ2 => [XYZ2, XYZ3],
            _ => continue,
        };
        if pair.iter().all(|&r| written[r as usize]) {
            continue;
        }
        'back: for l in before.chunks_exact(step).rev() {
            for j in (0..step).rev().filter(|&j| desc(j) == d) {
                let (reg, v) = Feed::xyz(d, &l[j]);
                if !written[reg as usize] {
                    gs.regs[reg as usize] = v;
                    written[reg as usize] = true;
                    break 'back;
                }
            }
        }
        // Looked through once for both.
        for r in pair {
            written[r as usize] = true;
        }
    }
    gs.vq = feed.vq;
    gs.vq_len = feed.vq_len;
    Some((data.len(), feed.q))
}

/// Shorter runs cost more to hand over than to unpack.
const RUN_MIN: usize = 8;

/// `events` with every run replaced by the primitives it stands for.
#[cfg(test)]
pub(crate) fn expand(events: &[super::GsEvent]) -> Vec<super::GsEvent> {
    use super::{GsEvent, Prim};
    let mut out = Vec::new();
    let mut open = None;
    for e in events {
        match e {
            GsEvent::RunStart(r) => open = Some((*r, r.feed, 0)),
            GsEvent::RunData(d) => {
                let (r, feed, i) = open.as_mut().expect("data of an open run");
                let (ctx, off) = r.context();
                let (kind, nv) = (feed.kind, prim::vertices_needed(feed.kind));
                for q in d.quads() {
                    feed.quad((r.descs >> (4 * *i)) as u32 & 15, q, |vq| {
                        let mut v = *vq;
                        for p in &mut v[..nv] {
                            p.x -= off.ofx as i32;
                            p.y -= off.ofy as i32;
                        }
                        out.push(GsEvent::Prim(Prim { kind, v, nv, ctx }));
                    });
                    *i = (*i + 1) % r.nreg;
                }
            }
            e => out.push(*e),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(s: &mut u32) -> u32 {
        *s ^= *s << 13;
        *s ^= *s >> 17;
        *s ^= *s << 5;
        *s
    }

    fn gpu_gs() -> Gs {
        let mut gs = Gs::new();
        gs.local_draw = false;
        gs.events = Some(Vec::new());
        gs
    }

    #[test]
    fn run_events_are_no_larger_than_a_primitive() {
        use std::mem::size_of;
        assert!(size_of::<RunData>() <= size_of::<crate::gs::Prim>());
        assert!(size_of::<RunStart>() <= size_of::<crate::gs::Prim>());
    }

    /// Every primitive type, with descriptor lists in any order, runs of
    /// any length and a queue left half full by what came before: same
    /// primitives, registers and queue as one register write at a time.
    #[test]
    fn runs_equal_single_quadwords() {
        let mut s = 0x1357_9bdf;
        let lists: [(u64, u32); 13] = [
            (0x51, 2), (0x5, 1), (0x15, 2), (0x521, 3), (0x215, 3), (0x412, 3), (0x4a312, 5),
            (0x43f, 3), (0x535353531, 9), (0x45, 2), (0x5a, 2), (0x125, 3), (0x1212_5151_2f34_12a5, 16),
        ];
        let mut taken = 0;
        for round in 0..6000u32 {
            let (descs, nreg) = lists[(rnd(&mut s) % 13) as usize];
            let kind = round % 8;
            let (mut a, mut b) = (gpu_gs(), gpu_gs());
            let head = rnd(&mut s) % 4;
            let start: Vec<(u8, u64)> = (0..head)
                .map(|_| (if rnd(&mut s) & 1 == 0 { XYZ2 } else { XYZF3 }, (rnd(&mut s) as u64) << 32 | rnd(&mut s) as u64))
                .collect();
            let regs = [
                (XYOFFSET_1 + (round >> 3 & 1) as u8, 0x40 | 0x80 << 32),
                (RGBAQ, 0x3f80_0000_1122_3344),
                (ST, 0x3e80_0000_3f00_0000),
                (UV, 0x0040_0020),
                (FOG, 0x55 << 56),
                (XYZ3, 0x1234),
                (XYZF3, 0x4321),
                (PRIM, kind as u64 | 1 << 4 | ((round >> 3 & 1) as u64) << 9),
            ];
            for g in [&mut a, &mut b] {
                for &(r, v) in regs.iter().chain(&start) {
                    g.write_reg(r, v);
                }
                g.events.as_mut().unwrap().clear();
            }
            let n = (rnd(&mut s) % 90) as usize + 1;
            let adc = [0, 1, 7][(rnd(&mut s) % 3) as usize];
            let data: Vec<[u32; 4]> = (0..n)
                .map(|_| {
                    let w = rnd(&mut s) & 0xFFFF_7FFF;
                    [rnd(&mut s), rnd(&mut s), rnd(&mut s), w | u32::from(adc != 0 && rnd(&mut s) % adc == 0) << 15]
                })
                .collect();
            let q0 = 1.5f32.to_bits();
            let Some((used, q)) = take(&mut a, descs, nreg, q0, &data) else {
                assert!(a.events.as_ref().unwrap().is_empty());
                assert_eq!(a.regs, b.regs);
                continue;
            };
            taken += 1;
            assert_eq!(used, n / nreg as usize * nreg as usize);
            // The same quadwords one register write at a time.
            let mut q1 = q0;
            for (i, v) in data[..used].iter().enumerate() {
                let lo = v[0] as u64 | (v[1] as u64) << 32;
                match (descs >> (4 * (i as u32 % nreg))) as u32 & 15 {
                    DESC_RGBA => {
                        let c = v.iter().rev().fold(0, |c, &x| c << 8 | (x & 0xFF) as u64);
                        b.write_reg(RGBAQ, c | (q1 as u64) << 32);
                    }
                    DESC_STQ => {
                        b.write_reg(ST, lo);
                        q1 = v[2];
                    }
                    DESC_UV => b.write_reg(UV, lo & 0x3FFF | lo >> 16 & 0x3FFF_0000),
                    DESC_FOG => b.write_reg(FOG, ((v[3] >> 4 & 0xFF) as u64) << 56),
                    d @ (DESC_XYZF2 | DESC_XYZ2) => {
                        let (r, x) = Feed::xyz(d, v);
                        b.write_reg(r, x);
                    }
                    _ => {}
                }
            }
            assert_eq!(q, q1);
            assert_eq!(a.regs, b.regs, "list {descs:x} kind {kind} n {n}");
            assert_eq!(format!("{:?}", (a.vq_len, a.vq)), format!("{:?}", (b.vq_len, b.vq)), "list {descs:x} kind {kind} n {n}");
            // What the renderer makes of the events.
            let events = a.events.take().unwrap();
            let got: Vec<String> = expand(&events).iter().map(|e| format!("{e:?}")).collect();
            let want: Vec<String> = b.events.take().unwrap().iter().map(|e| format!("{e:?}")).collect();
            assert_eq!(got, want, "list {descs:x} kind {kind} n {n}");
        }
        assert!(taken > 2000, "{taken}");
    }

    #[test]
    fn a_list_with_other_registers_is_not_a_run() {
        for (descs, nreg) in [(0x5e, 2), (0x51, 1), (0x50, 2), (0x56, 2), (0x5d, 2)] {
            let mut gs = gpu_gs();
            gs.write_reg(PRIM, PRIM_TRIANGLE as u64);
            assert_eq!(take(&mut gs, descs, nreg, 0, &[[0; 4]; 40]), None, "{descs:x}");
            assert!(gs.events.unwrap().is_empty());
        }
    }
}
