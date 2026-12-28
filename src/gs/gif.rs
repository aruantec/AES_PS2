//! GIF packet parser (EE User's Manual, GIF chapter): GIFtags and their
//! PACKED / REGLIST / IMAGE data, one parser state per path (PATH1-3).
//! Arbitration between the paths is the caller's job: [`GifEvent`] says
//! whether a path is inside a packet or has just ended one with EOP.

use super::Gs;
use super::regs::*;
use aruan_snap::{Reader, Writer};

pub const FLG_PACKED: u32 = 0;
pub const FLG_REGLIST: u32 = 1;
pub const FLG_IMAGE: u32 = 2;

/// PACKED register descriptors with their own format.
pub const DESC_PRIM: u32 = 0x0;
pub const DESC_RGBA: u32 = 0x1;
pub const DESC_STQ: u32 = 0x2;
pub const DESC_UV: u32 = 0x3;
pub const DESC_XYZF2: u32 = 0x4;
pub const DESC_XYZ2: u32 = 0x5;
pub const DESC_FOG: u32 = 0xA;
pub const DESC_AD: u32 = 0xE;
pub const DESC_NOP: u32 = 0xF;

/// What a quadword did to its path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GifEvent {
    /// The current tag expects more data.
    InTag,
    /// A tag without EOP is complete: the next quadword is a new tag of
    /// the same packet.
    TagEnd,
    /// A tag with EOP is complete: the packet is over, the path may be
    /// released.
    PacketEnd,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PathState {
    /// Inside a tag's data.
    active: bool,
    /// A tag of the current packet has been read and EOP not yet seen.
    in_packet: bool,
    eop: bool,
    flg: u32,
    nreg: u32,
    regs: u64,
    /// Data units left: quadwords (PACKED, IMAGE) or registers (REGLIST).
    left: u32,
    /// Next descriptor index.
    reg: u32,
    /// Q kept from the last ST descriptor.
    q: u32,
}

/// The drawing context of the last scalar vertex kick, with the register
/// values it was decoded from. `DrawCtx` is a pure function of the GS
/// registers it reads (plus PRIM / PRMODE / PRMODECONT for the drawing
/// attributes), so a kick reuses the context while every one of those
/// registers still holds the same value and decodes again otherwise. A
/// reset, a state load or any other packet writing those registers simply
/// fails the comparison: there is no invalidation step that could go wrong.
/// `DrawCtx::addresses(c)` is the register set it checks.
struct CtxMemo {
    attr: PrimAttr,
    regs: [u64; 19],
    ctx: super::DrawCtx,
}

/// `Gs::write_reg` for a plain general register: the write is logged and
/// stored. The same steps as the `_` arm of `Gs::write_reg` and the
/// register writes of the PATH1 batch above.
#[inline]
fn write_plain(gs: &mut Gs, reg: u8, data: u64) {
    gs.log(reg, data);
    gs.regs[reg as usize] = data;
}

/// The GIF's three path parsers.
pub struct Gif {
    paths: [PathState; 3],
    /// Reused drawing context for scalar vertex kicks. Derived from the GS
    /// registers, never part of a savestate.
    memo: Option<CtxMemo>,
}

impl Default for Gif {
    fn default() -> Self {
        Self::new()
    }
}

/// assumption: the PACKED Q register is set to 1.0 when a GIFtag is read.
const Q_AT_TAG: u32 = 0x3F80_0000;

impl Gif {
    pub fn new() -> Gif {
        Gif {
            paths: [PathState::default(); 3],
            memo: None,
        }
    }

    pub fn reset(&mut self) {
        *self = Gif::new();
    }

    /// True while `path` is inside a packet (a tag read, EOP not yet
    /// completed).
    pub fn in_packet(&self, path: usize) -> bool {
        self.paths[path].in_packet
    }

    /// The descriptors of the last tag of `path`.
    pub(crate) fn descriptors(&self, path: usize) -> u64 { self.paths[path].regs }

    /// Sets [`Gif::in_packet`] for a path whose tags somebody else follows.
    pub(crate) fn note_packet(&mut self, path: usize, inside: bool) {
        self.paths[path].in_packet = inside;
    }

    /// Feeds one quadword of `path` (0..=2 for PATH1..PATH3).
    pub fn qword(&mut self, path: usize, q: [u32; 4], gs: &mut Gs) -> GifEvent {
        #[cfg(feature = "observe")]
        crate::observe::gs_prep(|s| s.qword[path] += 1);
        let Gif { paths, memo } = self;
        let p = &mut paths[path];
        let lo = q[0] as u64 | (q[1] as u64) << 32;
        let hi = q[2] as u64 | (q[3] as u64) << 32;
        if !p.active {
            let nloop = bits(lo, 0, 15);
            let eop = lo >> 15 & 1 != 0;
            let pre = lo >> 46 & 1 != 0;
            let prim = bits(lo, 47, 11);
            // assumption: FLG 3 (disabled) behaves like IMAGE.
            let flg = bits(lo, 58, 2).min(FLG_IMAGE);
            let nreg = match bits(lo, 60, 4) {
                0 => 16,
                n => n,
            };
            *p = PathState {
                active: false,
                in_packet: true,
                eop,
                flg,
                nreg,
                regs: hi,
                left: match flg {
                    FLG_IMAGE => nloop,
                    _ => nloop * nreg,
                },
                reg: 0,
                q: Q_AT_TAG,
            };
            // assumption: PRE only takes effect in PACKED mode.
            if pre && flg == FLG_PACKED {
                gs.write_reg(PRIM, prim as u64);
            }
            if p.left == 0 {
                return Self::finish(p);
            }
            p.active = true;
            return GifEvent::InTag;
        }
        match p.flg {
            FLG_PACKED => {
                let d = (p.regs >> (p.reg * 4)) as u32 & 15;
                Self::packed(p, memo, d, q, lo, hi, gs);
                p.reg += 1;
                if p.reg == p.nreg { p.reg = 0; }
                p.left -= 1;
            }
            FLG_REGLIST => {
                for data in [lo, hi] {
                    if p.left == 0 {
                        // Odd register count: the upper half is padding.
                        break;
                    }
                    let d = (p.regs >> (p.reg * 4)) as u32 & 15;
                    // assumption: A+D and NOP descriptors write nothing in
                    // REGLIST mode.
                    if d != DESC_AD && d != DESC_NOP {
                        gs.write_reg(d as u8, data);
                    }
                    p.reg += 1;
                    if p.reg == p.nreg { p.reg = 0; }
                    p.left -= 1;
                }
            }
            _ => {
                gs.write_hwreg(lo);
                gs.write_hwreg(hi);
                p.left -= 1;
            }
        }
        if p.left == 0 {
            Self::finish(p)
        } else {
            GifEvent::InTag
        }
    }

    fn finish(p: &mut PathState) -> GifEvent {
        p.active = false;
        if p.eop {
            p.in_packet = false;
            GifEvent::PacketEnd
        } else {
            GifEvent::TagEnd
        }
    }

    /// True when a vertex kick with the GS registers as they are completes
    /// a primitive (`prim::vertex_with_context` emits a `Prim` then). A
    /// hint for when the drawing context is worth reusing; passing `None`
    /// makes the kick decode the context itself.
    #[inline]
    fn emits(gs: &Gs) -> bool {
        let kind = (gs.regs[PRIM as usize] & 7) as u32;
        kind != 7 && gs.vq_len + 1 >= super::prim::vertices_needed(kind)
    }

    /// Drawing context of the current GS registers, reused from the last
    /// kick while nothing it decodes has changed.
    fn context<'a>(memo: &'a mut Option<CtxMemo>, gs: &Gs) -> &'a super::DrawCtx {
        let attr = gs.attr();
        let addrs = super::DrawCtx::addresses(attr.ctxt as u8);
        let hit = match memo.as_ref() {
            Some(m) => {
                m.attr == attr
                    && addrs.iter().zip(m.regs.iter()).all(|(&a, &v)| gs.regs[a as usize] == v)
            }
            None => false,
        };
        #[cfg(feature = "observe")]
        crate::observe::gs_prep(|s| {
            if hit { s.drawctx_memo_hit += 1; } else { s.drawctx_memo_miss += 1; }
        });
        if !hit {
            let regs = addrs.map(|a| gs.regs[a as usize]);
            *memo = Some(CtxMemo { attr, regs, ctx: super::DrawCtx::from_regs(&gs.regs, attr) });
        }
        &memo.as_ref().unwrap().ctx
    }

    /// For an uninterrupted IMAGE run, forward whole quadwords to the
    /// GPU and advance the cursor once. A partial tail uses write_hwreg.
    pub(crate) fn images(&mut self, path: usize, data: &[[u32;4]], gs: &mut Gs) -> Option<(usize,GifEvent)> {
        use super::{GsEvent, transfer::XFER_HOST_TO_LOCAL};
        let p = &mut self.paths[path];
        let t = &mut gs.xfer;
        if !p.active || p.flg != FLG_IMAGE || gs.local_draw || t.dir != XFER_HOST_TO_LOCAL
            || t.x >= t.w || t.y >= t.h || t.w > 4096 || t.h > 4096 {
            return None;
        }
        let bits = psm_bits(t.psm);
        if t.nbits >= bits { return None; }
        let left = ((t.h-t.y)*t.w-t.x)*bits - t.nbits;
        let n = data.len().min(p.left as usize).min((left/128) as usize).min(16);
        if n < 2 { return None; }
        #[cfg(feature = "observe")]
        let started = crate::observe::clock();
        let events = gs.events.as_mut()?;
        let mut words = [0u64; 32];
        for (pair, q) in words.chunks_exact_mut(2).zip(&data[..n]) {
            pair[0] = q[0] as u64 | (q[1] as u64)<<32;
            pair[1] = q[2] as u64 | (q[3] as u64)<<32;
        }
        let count = n*2;
        let mut used = 0;
        if let Some(GsEvent::ImageBatch { words: dst, len }) = events.last_mut() {
            let tail = &mut dst[*len as usize..];
            used = tail.len().min(count);
            tail[..used].copy_from_slice(&words[..used]);
            *len += used as u8;
        }
        if used < count {
            let mut next = [0; 32];
            next[..count-used].copy_from_slice(&words[used..count]);
            events.push(GsEvent::ImageBatch { words: next, len: (count-used) as u8 });
        }
        // At most 23 bits survive. They come entirely from the
        // high end of the last word even with a nonempty entry carry.
        let total = t.nbits + n as u32*128;
        t.nbits = total % bits;
        t.buf = (words[count-1] as u128) >> (64-t.nbits);
        let x = t.x + total/bits;
        t.y += x/t.w;
        t.x = x%t.w;
        if t.y == t.h { *t = Default::default(); }
        p.left -= n as u32;
        #[cfg(feature = "observe")]
        crate::observe::gs_prep(|s| {
            s.images_batch += 1;
            s.images_qw += n as u64;
            s.images_ns += crate::observe::since(started);
        });
        Some((n, if p.left == 0 { Self::finish(p) } else { GifEvent::InTag }))
    }

    /// Batch complete STQ, [NOP], RGBA, XYZ records on PATH1. There are no
    /// context writes, SIGNALs or arbitration points inside this run.
    /// Leave partial records and every other layout to qword().
    pub(crate) fn vertices(&mut self, data: &[[u32;4]], gs: &mut Gs) -> Option<(usize,GifEvent)> {
        let p = &mut self.paths[0];
        if !p.active || p.flg != FLG_PACKED { return None; }
        if p.reg == 0 {
            let run = &data[..data.len().min(p.left as usize)];
            #[cfg(feature = "observe")]
            let started = crate::observe::clock();
            if let Some((n, q)) = super::run::take(gs, p.regs, p.nreg, p.q, run) {
                #[cfg(feature = "observe")]
                crate::observe::gs_prep(|s| s.run_ns += crate::observe::since(started));
                p.q = q;
                p.left -= n as u32;
                return Some((n, if p.left == 0 { Self::finish(p) } else { GifEvent::InTag }));
            }
            #[cfg(feature = "observe")]
            crate::observe::gs_prep(|s| s.run_ns += crate::observe::since(started));
        }
        // A list repeating one three-register record (up to five vertices
        // per loop) feeds the same writes as the record alone.
        if p.nreg > 3 && p.nreg % 3 == 0 && p.reg % 3 == 0 {
            let list = p.regs & ((1u64 << (4*p.nreg)) - 1);
            let record = list & 0xfff;
            if matches!(record,0x412 | 0x512) && list == record * (0x1001001001001 & ((1u64 << (4*p.nreg)) - 1)) {
                let old = p.left;
                let r = Self::stq::<3>(p,data,gs);
                p.reg = (p.reg + (old - p.left)) % p.nreg;
                return r;
            }
        }
        if p.reg != 0 { return None; }
        match (p.nreg,p.regs & 0xffff) {
            (3,d) if matches!(d & 0xfff,0x412 | 0x512 | 0x413 | 0x513) => Self::stq::<3>(p,data,gs),
            (4,0x41f2 | 0x51f2) => Self::stq::<4>(p,data,gs),
            _ => None,
        }
    }

    fn stq<const N:usize>(p:&mut PathState,data:&[[u32;4]],gs:&mut Gs) -> Option<(usize,GifEvent)> {
        let count = data.len().min(p.left as usize) / N * N;
        if count < 3*N { return None; }
        let data = &data[..count];
        #[cfg(feature = "observe")]
        let started = crate::observe::clock();
        Self::kicks::<N>(p, data, gs);
        #[cfg(feature = "observe")]
        crate::observe::gs_prep(|s| {
            s.vertices_batch += 1;
            s.vertices += (count / N) as u64;
            s.vertices_ns += crate::observe::since(started);
        });
        p.left -= count as u32;
        Some((count, if p.left == 0 { Self::finish(p) } else { GifEvent::InTag }))
    }

    /// Complete STQ or UV, [NOP], RGBA, XYZ records of one PATH1 batch. The
    /// XYZ descriptor (the record's last one) decides whether each vertex
    /// carries its fog value or reads the FOG register, so the loop runs
    /// once per case with that choice (and the texture coordinate) fixed.
    fn kicks<const N: usize>(p: &mut PathState, data: &[[u32;4]], gs: &mut Gs) {
        match ((p.regs >> (4*(N-1))) & 15 == 4, p.regs & 15 == DESC_UV as u64) {
            (true, false) => Self::records::<N, true, false>(p, data, gs),
            (false, false) => Self::records::<N, false, false>(p, data, gs),
            (true, true) => Self::records::<N, true, true>(p, data, gs),
            (false, true) => Self::records::<N, false, true>(p, data, gs),
        }
    }

    fn records<const N: usize, const FOGGED: bool, const TEXEL: bool>(p: &mut PathState, data: &[[u32;4]], gs: &mut Gs) {
        let ctx = super::DrawCtx::from_regs(&gs.regs, gs.attr());
        let st = gs.regs[ST as usize];
        for v in data.chunks_exact(N) {
            // A UV record keeps the last ST and the last Q.
            let [s,t,q] = if TEXEL { [st as u32, (st >> 32) as u32, p.q] } else { [v[0][0], v[0][1], v[0][2]] };
            let [r,g,b,a] = v[N-2];
            let rgba = u32::from_le_bytes([r as u8,g as u8,b as u8,a as u8]);
            let [x,y,z,w] = v[N-1];
            let xy = (x & 65535) as u64 | ((y & 65535) as u64) << 16;
            let draw = w & 0x8000 == 0;
            let (reg, xyz) = if FOGGED {
                (if draw { XYZF2 } else { XYZF3 },
                 xy | (((z >> 4) & 0xffffff) as u64) << 32 | ((w >> 4) as u64) << 56)
            } else {
                (if draw { XYZ2 } else { XYZ3 }, xy | (z as u64) << 32)
            };
            let st = s as u64 | (t as u64)<<32;
            let rgbaq = rgba as u64 | (q as u64)<<32;
            if TEXEL {
                let uv = ((v[0][0] & 0x3fff) | (v[0][1] & 0x3fff) << 16) as u64;
                gs.log(UV, uv);
                gs.regs[UV as usize] = uv;
            } else {
                gs.log(ST, st);
                gs.regs[ST as usize] = st;
            }
            gs.log(RGBAQ, rgbaq);
            gs.regs[RGBAQ as usize] = rgbaq;
            gs.log(reg, xyz);
            gs.regs[reg as usize] = xyz;
            gs.vertex_with_context(reg, xyz, draw, Some(&ctx));
        }
        // Q from the batch's last ST quadword stays for the next packet.
        if !TEXEL { p.q = data[data.len()-N][2]; }
    }

    /// One PACKED quadword for descriptor `d`. The geometry registers are
    /// written the way `Gs::write_reg` does it — log the write, then store
    /// it — without its register dispatch, and the XYZ kick reuses the
    /// cached drawing context. Every other descriptor goes through
    /// `write_reg`.
    fn packed(p: &mut PathState, memo: &mut Option<CtxMemo>, d: u32, q: [u32; 4], lo: u64, hi: u64, gs: &mut Gs) {
        match d {
            DESC_PRIM => gs.write_reg(PRIM, lo & 0x7FF),
            DESC_RGBA => {
                let c =
                    (q[0] & 0xFF) | (q[1] & 0xFF) << 8 | (q[2] & 0xFF) << 16 | (q[3] & 0xFF) << 24;
                write_plain(gs, RGBAQ, c as u64 | (p.q as u64) << 32);
            }
            DESC_STQ => {
                write_plain(gs, ST, lo);
                p.q = q[2];
            }
            DESC_UV => write_plain(gs, UV, (q[0] & 0x3FFF) as u64 | ((q[1] & 0x3FFF) as u64) << 16),
            DESC_XYZF2 => {
                let xy = (q[0] & 0xFFFF) as u64 | ((q[1] & 0xFFFF) as u64) << 16;
                let z = ((q[2] >> 4) & 0xFF_FFFF) as u64;
                let f = ((q[3] >> 4) & 0xFF) as u64;
                let adc = q[3] >> 15 & 1 != 0;
                let (reg, draw) = if adc { (XYZF3, false) } else { (XYZF2, true) };
                let xyz = xy | z << 32 | f << 56;
                write_plain(gs, reg, xyz);
                let ctx = if draw && Self::emits(gs) { Some(Self::context(memo, gs)) } else { None };
                gs.vertex_with_context(reg, xyz, draw, ctx);
            }
            DESC_XYZ2 => {
                let xy = (q[0] & 0xFFFF) as u64 | ((q[1] & 0xFFFF) as u64) << 16;
                let adc = q[3] >> 15 & 1 != 0;
                let (reg, draw) = if adc { (XYZ3, false) } else { (XYZ2, true) };
                let xyz = xy | (q[2] as u64) << 32;
                write_plain(gs, reg, xyz);
                let ctx = if draw && Self::emits(gs) { Some(Self::context(memo, gs)) } else { None };
                gs.vertex_with_context(reg, xyz, draw, ctx);
            }
            DESC_FOG => write_plain(gs, FOG, (((q[3] >> 4) & 0xFF) as u64) << 56),
            DESC_AD => gs.write_reg(hi as u8, lo),
            DESC_NOP => {}
            // TEX0_1/2, CLAMP_1/2, XYZF3, XYZ3 and the rest: the low 64 bits
            // go to the register at the descriptor's address.
            _ => gs.write_reg(d as u8, lo),
        }
    }

    pub fn save(&self, w: &mut Writer) {
        w.u32(0x4649_4741); // "AGIF"
        for p in self.paths.iter() {
            w.bool(p.active);
            w.bool(p.in_packet);
            w.bool(p.eop);
            w.u32(p.flg);
            w.u32(p.nreg);
            w.u64(p.regs);
            w.u32(p.left);
            w.u32(p.reg);
            w.u32(p.q);
        }
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        if r.u32()? != 0x4649_4741 {
            return Err("gif: not a GIF state".into());
        }
        for p in self.paths.iter_mut() {
            p.active = r.bool()?;
            p.in_packet = r.bool()?;
            p.eop = r.bool()?;
            p.flg = r.u32()?;
            p.nreg = r.u32()?;
            p.regs = r.u64()?;
            p.left = r.u32()?;
            p.reg = r.u32()?;
            p.q = r.u32()?;
            if p.nreg > 16 || p.flg > FLG_IMAGE || (p.active && (p.nreg == 0 || p.reg >= p.nreg)) {
                return Err("gif: bad path state".into());
            }
        }
        self.memo = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gs::PRIM_TRIANGLE_STRIP;

    fn tag(nloop: u32, eop: bool, pre: Option<u32>, flg: u32, nreg: u32, regs: u64) -> [u32; 4] {
        let lo = nloop as u64
            | (eop as u64) << 15
            | (pre.is_some() as u64) << 46
            | (pre.unwrap_or(0) as u64) << 47
            | (flg as u64) << 58
            | ((nreg & 15) as u64) << 60;
        [lo as u32, (lo >> 32) as u32, regs as u32, (regs >> 32) as u32]
    }

    /// RGBAQ, ST, UV, XYZ2 as REGLIST data: two registers per quadword.
    fn reglist_records(n: usize) -> Vec<[u32; 4]> {
        let mut w = Vec::with_capacity(n * 2);
        for i in 0..n as u32 {
            w.push([0x33_2211_80, 2.0f32.to_bits(), 0.5f32.to_bits(), 0.25f32.to_bits()]);
            let x = (i % 37) * 16 + 32;
            let y = (i / 37 % 23) * 16 + 32;
            w.push([1 | 2 << 16, 0, x | y << 16, (i * 7) & 0xFF_FFFF]);
        }
        w
    }

    fn gpu_gs() -> Gs {
        let mut g = Gs::new();
        g.local_draw = false;
        g.events = Some(Vec::new());
        g
    }

    /// Reference for REGLIST: two register values per quadword, decoded
    /// from the descriptor list and applied with `Gs::write_reg` (A+D and
    /// NOP descriptors write nothing). Independent of the parser.
    fn reglist_reference(
        regs: u64,
        nreg: u32,
        nloop: u32,
        data: &[[u32; 4]],
        g: &mut Gs,
        eop: bool,
    ) -> Vec<GifEvent> {
        let mut reg = 0u32;
        let mut left = nloop * nreg;
        let mut events = Vec::new();
        for q in data {
            if left == 0 {
                break;
            }
            let lo = q[0] as u64 | (q[1] as u64) << 32;
            let hi = q[2] as u64 | (q[3] as u64) << 32;
            for data in [lo, hi] {
                if left == 0 {
                    break;
                }
                let d = (regs >> (reg * 4)) as u32 & 15;
                if d != DESC_AD && d != DESC_NOP {
                    g.write_reg(d as u8, data);
                }
                reg += 1;
                if reg == nreg {
                    reg = 0;
                }
                left -= 1;
            }
            events.push(if left == 0 {
                if eop { GifEvent::PacketEnd } else { GifEvent::TagEnd }
            } else {
                GifEvent::InTag
            });
        }
        events
    }

    #[test]
    fn reglist_quads_match_register_writes() {
        let setup = [
            CLAMP_1, CLAMP_2, FOG, TEX0_1, TEX1_1, ALPHA_1, TEST_1, FRAME_1, XYOFFSET_1, DTHE,
            COLCLAMP, PABE, TEXA, FOGCOL, SCISSOR_1, DIMX,
        ];
        let mut cases: Vec<(u32, u64, u32)> = Vec::new();
        for nreg in [1u32, 2, 3, 4, 5, 8, 16] {
            let regs = setup[..nreg as usize]
                .iter()
                .enumerate()
                .fold(0u64, |a, (i, &r)| a | (r as u64) << (4 * i));
            cases.push((nreg, regs, 7));
        }
        // A+D and NOP descriptors in the list write nothing.
        let mixed = CLAMP_1 as u64
            | (DESC_AD as u64) << 4
            | (DESC_NOP as u64) << 8
            | (DESC_AD as u64) << 12
            | (CLAMP_2 as u64) << 16;
        cases.push((5, mixed, 9));
        cases.push((3, CLAMP_1 as u64 | (CLAMP_2 as u64) << 4 | (FOG as u64) << 8, 1));
        for (nreg, regs, nloop) in cases {
            let quads = (nloop * nreg).div_ceil(2);
            let data: Vec<[u32; 4]> = (0..quads)
                .map(|i| [i * 0x0101_0001 + 1, i * 3 + 2, i * 5 + 3, i * 7 + 4])
                .collect();
            for gpu in [false, true] {
                let mut g = Gs::new();
                let mut r = Gs::new();
                if gpu {
                    for x in [&mut g, &mut r] {
                        x.local_draw = false;
                        x.events = Some(Vec::new());
                    }
                }
                let (mut gif, mut r_gif) = (Gif::new(), Gif::new());
                let t = tag(nloop, true, None, FLG_REGLIST, nreg, regs);
                assert_eq!(r_gif.qword(0, t, &mut r), GifEvent::InTag);
                let mut events = vec![gif.qword(0, t, &mut g)];
                for q in &data {
                    events.push(gif.qword(0, *q, &mut g));
                }
                let want = reglist_reference(regs, nreg, nloop, &data, &mut r, true);
                assert_eq!(&events[1..], &want[..], "nreg {nreg} gpu {gpu}");
                assert_eq!(g.regs, r.regs, "nreg {nreg} gpu {gpu}");
                assert_eq!(g.recent, r.recent, "nreg {nreg} gpu {gpu}");
                assert_eq!(g.events, r.events, "nreg {nreg} gpu {gpu}");
                assert_eq!((g.vq_len, g.vq), (r.vq_len, r.vq), "nreg {nreg} gpu {gpu}");
                assert!(g.mem == r.mem, "nreg {nreg} gpu {gpu}");
                assert!(!gif.in_packet(0));
                assert_eq!(gif.paths[0].left, 0);
                assert!(!gif.paths[0].active);
            }
        }
    }

    #[test]
    fn reglist_geometry_quads_match_register_writes() {
        // RGBAQ, ST, UV, XYZ2 as one vertex per two quadwords, GPU events
        // and software drawing (both compared against the reference Gs).
        let regs = DESC_RGBA as u64
            | (DESC_STQ as u64) << 4
            | (DESC_UV as u64) << 8
            | (DESC_XYZ2 as u64) << 12;
        let nloop = 37u32;
        let data = reglist_records(nloop as usize);
        for gpu in [false, true] {
            let mut g = Gs::new();
            let mut r = Gs::new();
            if gpu {
                for x in [&mut g, &mut r] {
                    x.local_draw = false;
                    x.events = Some(Vec::new());
                }
            }
            for x in [&mut g, &mut r] {
                x.write_reg(PRIM, PRIM_TRIANGLE_STRIP as u64 | 1 << 3);
                x.write_reg(XYOFFSET_1, 0x100);
            }
            let (mut gif, mut r_gif) = (Gif::new(), Gif::new());
            let t = tag(nloop, true, None, FLG_REGLIST, 4, regs);
            assert_eq!(r_gif.qword(0, t, &mut r), GifEvent::InTag);
            let mut events = vec![gif.qword(0, t, &mut g)];
            for q in &data {
                events.push(gif.qword(0, *q, &mut g));
            }
            let want = reglist_reference(regs, 4, nloop, &data, &mut r, true);
            assert_eq!(&events[1..], &want[..], "gpu {gpu}");
            assert_eq!(g.regs, r.regs, "gpu {gpu}");
            assert_eq!(g.recent, r.recent, "gpu {gpu}");
            assert_eq!(g.events, r.events, "gpu {gpu}");
            assert_eq!((g.vq_len, g.vq), (r.vq_len, r.vq), "gpu {gpu}");
            assert!(g.mem == r.mem, "gpu {gpu}");
        }
    }

    #[test]
    fn reglist_state_round_trips_mid_packet() {
        // Saved after an odd number of registers: the restored parser must
        // resume at the same descriptor and finish the same writes.
        let regs = CLAMP_1 as u64 | (CLAMP_2 as u64) << 4 | (FOG as u64) << 8;
        let t = tag(3, true, None, FLG_REGLIST, 3, regs);
        let data: Vec<[u32; 4]> = (0..5).map(|i| [i + 1, i + 11, i + 21, i + 31]).collect();
        let (mut a, mut b) = (Gs::new(), Gs::new());
        let mut whole = Gif::new();
        assert_eq!(whole.qword(0, t, &mut a), GifEvent::InTag);
        for q in &data {
            whole.qword(0, *q, &mut a);
        }
        let mut split = Gif::new();
        assert_eq!(split.qword(0, t, &mut b), GifEvent::InTag);
        split.qword(0, data[0], &mut b);
        assert_eq!((split.paths[0].reg, split.paths[0].left), (2, 7));
        let mut w = aruan_snap::Writer::new();
        split.save(&mut w);
        let mut restored = Gif::new();
        restored.load(&mut aruan_snap::Reader::new(&w.buf)).unwrap();
        let mut ev = GifEvent::InTag;
        for q in &data[1..] {
            ev = restored.qword(0, *q, &mut b);
        }
        assert_eq!(ev, GifEvent::PacketEnd);
        assert_eq!(a.regs, b.regs);
        assert_eq!(a.recent, b.recent);
        assert!(!restored.in_packet(0));
    }

    /// Reference for the packed records the bench feeds: STQ, RGBA, UV,
    /// FOG, XYZF2 (descriptor 0x4a312) and STQ, RGBA, XYZ2 (0x512), one
    /// `Gs::write_reg` per descriptor value in order, Q from 1.0 at the tag
    /// and from each STQ after it.
    fn packed_reference(descs: &[u32], data: &[[u32; 4]], g: &mut Gs) {
        let mut q = Q_AT_TAG;
        for rec in data.chunks_exact(descs.len()) {
            for (&d, qw) in descs.iter().zip(rec) {
                let lo = qw[0] as u64 | (qw[1] as u64) << 32;
                match d {
                    DESC_STQ => {
                        g.write_reg(ST, lo);
                        q = qw[2];
                    }
                    DESC_RGBA => {
                        let c = (qw[0] & 0xFF)
                            | (qw[1] & 0xFF) << 8
                            | (qw[2] & 0xFF) << 16
                            | (qw[3] & 0xFF) << 24;
                        g.write_reg(RGBAQ, c as u64 | (q as u64) << 32);
                    }
                    DESC_UV => {
                        g.write_reg(
                            UV,
                            (qw[0] & 0x3FFF) as u64 | ((qw[1] & 0x3FFF) as u64) << 16,
                        );
                    }
                    DESC_FOG => g.write_reg(FOG, (((qw[3] >> 4) & 0xFF) as u64) << 56),
                    DESC_XYZF2 => {
                        let xy = (qw[0] & 0xFFFF) as u64 | ((qw[1] & 0xFFFF) as u64) << 16;
                        let z = ((qw[2] >> 4) & 0xFF_FFFF) as u64;
                        let f = ((qw[3] >> 4) & 0xFF) as u64;
                        let adc = qw[3] >> 15 & 1 != 0;
                        g.write_reg(if adc { XYZF3 } else { XYZF2 }, xy | z << 32 | f << 56);
                    }
                    DESC_XYZ2 => {
                        let xy = (qw[0] & 0xFFFF) as u64 | ((qw[1] & 0xFFFF) as u64) << 16;
                        let adc = qw[3] >> 15 & 1 != 0;
                        g.write_reg(if adc { XYZ3 } else { XYZ2 }, xy | (qw[2] as u64) << 32);
                    }
                    _ => {}
                }
            }
        }
    }

    #[test]
    fn packed_geometry_quads_match_register_writes() {
        let layouts: [(&[u32], u32, u32); 2] = [
            (&[DESC_STQ, DESC_RGBA, DESC_XYZ2], 3, 0x512),
            (
                &[DESC_STQ, DESC_RGBA, DESC_UV, DESC_FOG, DESC_XYZF2],
                5,
                0x4a312,
            ),
        ];
        for (descs, nreg, list) in layouts {
            let n = 24u32;
            let mut data = Vec::new();
            for i in 0..n {
                for &d in descs {
                    match d {
                        DESC_STQ => data.push([0.5f32.to_bits(), 0.25f32.to_bits(), 2.0f32.to_bits() + i, 0]),
                        DESC_RGBA => data.push([0x11 + i, 0x22, 0x33, 0x80]),
                        DESC_UV => data.push([0x1234 + i, 0x0567, 0, 0]),
                        DESC_FOG => data.push([0, 0, 0, (i & 0x7F) << 4]),
                        DESC_XYZF2 => data.push([
                            (i % 31) * 16 + 32,
                            (i / 31 % 17) * 16 + 32,
                            ((i * 0x1234) & 0xFF_FFFF) << 4,
                            ((i * 3) & 0xFF) << 4 | if i % 5 == 0 { 0x8000 } else { 0 },
                        ]),
                        _ => data.push([
                            (i % 31) * 16 + 32,
                            (i / 31 % 17) * 16 + 32,
                            i * 0x0101,
                            if i % 5 == 0 { 0x8000 } else { 0 },
                        ]),
                    }
                }
            }
            for gpu in [false, true] {
                let mut g = Gs::new();
                let mut r = Gs::new();
                if gpu {
                    for x in [&mut g, &mut r] {
                        x.local_draw = false;
                        x.events = Some(Vec::new());
                    }
                }
                for x in [&mut g, &mut r] {
                    x.write_reg(PRIM, PRIM_TRIANGLE_STRIP as u64 | 1 << 3);
                    x.write_reg(XYOFFSET_1, 0x40);
                }
                let (mut gif, mut r_gif) = (Gif::new(), Gif::new());
                let t = tag(n, true, None, FLG_PACKED, nreg, list as u64);
                assert_eq!(r_gif.qword(1, t, &mut r), GifEvent::InTag);
                assert_eq!(gif.qword(1, t, &mut g), GifEvent::InTag);
                let mut ev = GifEvent::InTag;
                for q in &data {
                    ev = gif.qword(1, *q, &mut g);
                }
                packed_reference(descs, &data, &mut r);
                assert_eq!(ev, GifEvent::PacketEnd, "layout {list:x} gpu {gpu}");
                assert_eq!(g.regs, r.regs, "layout {list:x} gpu {gpu}");
                assert_eq!(g.recent, r.recent, "layout {list:x} gpu {gpu}");
                assert_eq!(g.events, r.events, "layout {list:x} gpu {gpu}");
                assert_eq!((g.vq_len, g.vq), (r.vq_len, r.vq), "layout {list:x} gpu {gpu}");
                assert!(g.mem == r.mem, "layout {list:x} gpu {gpu}");
                assert!(!gif.in_packet(1));
            }
        }
    }

    /// Mid-stream context changes: the cached drawing context is keyed by
    /// the registers it decodes, so a packet that rewrites PRIM, TEX0,
    /// ALPHA, XYOFFSET, PRMODE or the attribute bank between vertices
    /// must emit exactly what decoding every kick would (`packed_reference`).
    #[test]
    fn cached_context_follows_register_changes() {
        let descs = [DESC_STQ, DESC_RGBA, DESC_XYZ2];
        let n = 18u32;
        let mut data = Vec::new();
        for i in 0..n {
            data.push([0.5f32.to_bits(), 0.25f32.to_bits(), 2.0f32.to_bits() + i, 0]);
            data.push([0x11 + i, 0x22, 0x33, 0x80]);
            data.push([
                (i % 31) * 16 + 32,
                (i / 31 % 17) * 16 + 32,
                i * 3,
                if i % 4 == 3 { 0x8000 } else { 0 },
            ]);
        }
        fn change(i: u32, gs: &mut Gs) {
            match i {
                3 => gs.write_reg(PRIM, PRIM_TRIANGLE_STRIP as u64 | 1 << 3 | 1 << 4),
                5 => gs.write_reg(
                    TEX0_1,
                    400 * 32 | 4 << 14 | 7 << 20 | 6 << 26 | 6 << 30 | 1 << 34 | 2 << 35,
                ),
                7 => gs.write_reg(ALPHA_1, 1 | 2 << 2 | 3 << 4 | 1 << 6 | 0x80 << 32),
                9 => gs.write_reg(XYOFFSET_1, 0x1234 | 0x5678 << 32),
                11 => {
                    gs.write_reg(PRMODE, PRIM_TRIANGLE_STRIP as u64 | 1 << 9);
                    gs.write_reg(PRMODECONT, 0);
                }
                13 => gs.write_reg(PRIM, PRIM_TRIANGLE_STRIP as u64 | 1 << 3),
                15 => gs.write_reg(
                    TEX0_2,
                    900 * 32 | 1 << 14 | 8 << 26 | 8 << 30 | 1 << 34 | 1 << 35,
                ),
                _ => {}
            }
        }
        let mut g = Gs::new();
        let mut r = Gs::new();
        for x in [&mut g, &mut r] {
            x.local_draw = false;
            x.events = Some(Vec::new());
            x.write_reg(PRIM, PRIM_TRIANGLE_STRIP as u64 | 1 << 3);
            x.write_reg(XYOFFSET_1, 0x40);
        }
        let t = tag(n, true, None, FLG_PACKED, 3, 0x512);
        let mut gif = Gif::new();
        assert_eq!(gif.qword(1, t, &mut g), GifEvent::InTag);
        for (i, rec) in data.chunks_exact(3).enumerate() {
            let i = i as u32;
            change(i, &mut g);
            change(i, &mut r);
            for &q in rec {
                gif.qword(1, q, &mut g);
            }
            packed_reference(&descs, rec, &mut r);
        }
        assert_eq!(g.regs, r.regs);
        assert_eq!(g.recent, r.recent);
        assert_eq!(g.events, r.events);
        assert_eq!((g.vq_len, g.vq), (r.vq_len, r.vq));
        assert!(g.mem == r.mem);
    }

    #[test]
    fn state_round_trips_with_a_cached_context() {
        // A savestate written after the cached context was used loads into
        // a parser with no memo and finishes exactly like the whole run.
        let rec = |i: u32| -> [[u32; 4]; 3] {
            [
                [0.5f32.to_bits(), 0.25f32.to_bits(), 2.0f32.to_bits(), 0],
                [0x11 + i, 0x22, 0x33, 0x80],
                [(i % 31) * 16 + 32, (i / 31) * 16 + 32, i * 3, 0],
            ]
        };
        let t = tag(6, true, None, FLG_PACKED, 3, 0x512);
        let mut g = gpu_gs();
        let mut g2 = gpu_gs();
        for x in [&mut g, &mut g2] {
            x.write_reg(PRIM, PRIM_TRIANGLE_STRIP as u64 | 1 << 3);
        }
        let mut whole = Gif::new();
        assert_eq!(whole.qword(1, t, &mut g), GifEvent::InTag);
        for i in 0..3u32 {
            for q in rec(i) {
                whole.qword(1, q, &mut g);
            }
        }
        let mut split = Gif::new();
        assert_eq!(split.qword(1, t, &mut g2), GifEvent::InTag);
        for i in 0..3u32 {
            for q in rec(i) {
                split.qword(1, q, &mut g2);
            }
        }
        assert!(split.memo.is_some(), "the third vertex emitted a Prim");
        let mut w = aruan_snap::Writer::new();
        split.save(&mut w);
        let mut restored = Gif::new();
        restored.load(&mut aruan_snap::Reader::new(&w.buf)).unwrap();
        assert!(restored.memo.is_none());
        let mut ev = GifEvent::InTag;
        for i in [3u32, 4, 5] {
            for q in rec(i) {
                whole.qword(1, q, &mut g);
                ev = restored.qword(1, q, &mut g2);
            }
        }
        assert_eq!(ev, GifEvent::PacketEnd);
        assert_eq!(g.regs, g2.regs);
        assert_eq!(g.recent, g2.recent);
        assert_eq!(g.events, g2.events);
        assert_eq!((g.vq_len, g.vq), (g2.vq_len, g2.vq));
    }
}
