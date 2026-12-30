//! Turns a GS event stream into GPU work: primitive and context records,
//! draw batches with their tile lists, CLUT loads, transfers and copies,
//! in an order that gives exactly the result of running the stream one
//! event at a time.
//!
//! Batches. A batch is a run of primitives that share FRAME (FBP, FBW,
//! PSM) and, where the depth test is on, ZBUF (ZBP, PSM): then every
//! frame / Z word a batch touches belongs to exactly one screen pixel,
//! and one GPU thread owns that pixel for the whole batch, walking the
//! primitives that cover its 8 x 8 tile in submission order. A batch
//! ends when a new primitive would read memory the batch wrote (a frame
//! buffer used as a texture), write memory it read, or alias its frame
//! with its Z buffer; tracked per 8 KiB page.
//!
//! Pre-operations. CLUT loads, host -> local transfers and local -> local
//! copies run before the batch's draw when they do not touch memory the
//! batch's primitives so far read or write (then nothing can tell they
//! moved); otherwise the batch is drawn first. CLUT loads write a new
//! CLUT snapshot slot, so the primitives before and after a load in one
//! batch each see their own palette.

use super::columns::{Area, Blocks, Columns};
use std::borrow::Borrow;

use crate::gs::gif::{DESC_FOG, DESC_NOP, DESC_RGBA, DESC_STQ, DESC_UV, DESC_XYZ2, DESC_XYZF2};
use crate::gs::prim::{DrawCtx, Prim, Vertex, vertices_needed};
use crate::gs::regs::*;
use crate::gs::run::{Feed, RunStart};
use crate::gs::tex::tex_log2;
use crate::gs::transfer::{Transfer, XFER_HOST_TO_LOCAL};
use crate::gs::{Gs, GsEvent};

/// Words per primitive record.
pub const PW: usize = 40;
/// Words per context record.
pub const CW: usize = 56;
/// Native pixels per tile side.
pub const TILE: i32 = 8;
const TILES_SIDE: usize = 2048 / TILE as usize;

// A triangle's three inward edge equations, evaluated at the corner
// of each tile that maximizes that edge. The far corner is included
// deliberately: all native and upscaled sample grids fit in the box.
fn tile_edges(p: &[u32]) -> [(i64, i64, i64); 3] {
    const STEP: i64 = TILE as i64 * 16;
    let xy = |i: usize| (p[4+10*i] as i32 as i64, p[5+10*i] as i32 as i64);
    std::array::from_fn(|i| {
        let (x,y) = xy(i);
        let (u,v) = xy((i+1)%3);
        let (a,b) = (y-v, u-x);
        let c = STEP * (a.max(0) + b.max(0)) - a*x - b*y;
        (a*STEP, b*STEP, c)
    })
}

fn tile_span(edges: &[(i64,i64,i64); 3], row: i32, left: i32, right: i32) -> (i32,i32) {
    let (mut lo, mut hi) = (left as i64, right as i64);
    for &(a,b,c) in edges {
        // Keep columns where a*x + b*row + c >= 0. Only divide
        // when an edge actually cuts the remaining list.
        let base = b * row as i64 + c;
        if a > 0 {
            if base + a*lo < 0 { lo = (-base + a-1) / a; }
        } else if base + a*hi < 0 {
            if base + a*lo < 0 { return (1,0); }
            hi = base / -a;
        }
        if lo > hi { return (1,0); }
    }
    (lo as i32, hi as i32)
}

/// Prim record flags.
pub const F_ANCHOR_U: u32 = 1;
pub const F_ANCHOR_V: u32 = 2;
pub const F_MIRROR_U: u32 = 4;
pub const F_MIRROR_V: u32 = 8;
/// The texture holds only native texels (every sample plane alike):
/// bilinear filtering at k x blends neighbouring native texels, not the
/// identical copies of one texel in its sample planes.
pub const F_NATIVE_TEX: u32 = 16;
const F_END_U: u32 = 32;
const F_SMOOTH_3D: u32 = 64;
const F_SAMPLE_ONLY: u32 = 128;
const F_PROJECTED_MAG: u32 = 256;
/// A drawn picture made smaller on both axes: every sample plane runs the
/// native filter, over native texels.
pub const F_SHRINK: u32 = 512;
/// Beside the place of a texture: a picture drawn in 16 bits with dithering.
pub(super) const F_DITHERED: u32 = 1 << 30;

/// Resolutions a draw op covers (parameter word 2).
const PASS_NATIVE: u32 = 0;
const PASS_SCALED: u32 = 1;
const PASS_BOTH: u32 = 2;

/// Mean bounding box, in native pixels, from which a batch counts as one of
/// large primitives (`Kernel::Broad`).
const BROAD_AREA: u64 = 512;

/// Q can carry an arbitrary projection scale. With one texture level and
/// opposite min/mag filters, compare projected texel area with the scaled
/// triangle before choosing the game's magnification filter.
fn projected_magnification(c: &DrawCtx, v: [&Vertex; 3], area: i64, k: u32) -> bool {
    if c.attr.fst || c.tex1.lcm || c.tex1.mxl != 0 || !c.tex1.mmag
        || c.tex1.mmin != 0 || c.tex1.k != 0 || v.iter().any(|a| a.q <= 0.0)
    { return false; }
    let [[s,t], [s1,t1], [s2,t2]] = v.map(|a| [a.s/a.q, a.t/a.q]);
    let uv = ((s1-s)*(t2-t) - (s2-s)*(t1-t)).abs();
    let texels = 1u32 << (tex_log2(c.tex0.tw) + tex_log2(c.tex0.th));
    uv > 0.0 && uv * texels as f32 * 256.0 < area as f32 * (k*k) as f32
}

/// Kernel an op runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    Triangles,
    Rect,
    Draw,
    Effect,
    Clut,
    Upload,
    Copy,
    Expand,
    /// Native memory from sample plane 0.
    Reduce,
    /// Pages into a copy of theirs (`Names`).
    Fork,
    /// `Draw` for batches of large primitives.
    Broad,
    /// Pages into a sheet of the canvas, and back into the sample planes.
    Fetch,
    Settle,
    /// Pages from one sheet to another.
    Carry,
    /// Textures into plain rows of colours.
    Unpack,
    /// Primitives on the canvas.
    Mesh,
}

/// One dispatch: kernel, 16 parameter words, workgroup count.
#[derive(Clone, Copy, Debug)]
pub struct Op {
    pub kernel: Kernel,
    pub p: [u32; 16],
    pub groups: u32,
}

/// The parts of a word a storage mode touches (see [`Pages`]): bits 0-23,
/// 24-27 and 28-31. A 24-bit frame or Z buffer leaves the upper byte alone,
/// where games keep PSMT8H / PSMT4HL / PSMT4HH textures.
fn word_parts(psm: u32) -> u32 {
    match psm {
        PSMCT24 | PSMZ24 => 1,
        PSMT8H => 6,
        PSMT4HL => 2,
        PSMT4HH => 4,
        _ => 7,
    }
}

/// Copies of native memory beside the real one (see [`Names`]).
pub const NAMES: usize = 15;
/// Stands for the sample planes in `Names::blocks`.
const PLANES: usize = NAMES + 1;

/// Where the current batch finds each page. An upload into pages the batch
/// has read would end it. Instead it goes to a copy of those pages, where the
/// primitives after it look, and into the real ones once the batch is drawn.
struct Names {
    /// By page: 0 the real one, else a copy.
    at: [u8; 512],
    /// By copy: pages in use, and pages primitives read.
    used: [Pages; NAMES + 1],
    read: [Pages; NAMES + 1],
    /// The same by blocks, and in which copies there are any. The last one
    /// is what they read in the sample planes.
    blocks: Vec<Blocks>,
    noted: u32,
    /// Pages with an upload to come.
    late: Pages,
    /// The uploads into real memory, for after the batch.
    after: Vec<Op>,
    /// The copy the texture of the last context is in, if known.
    tex: Option<u32>,
}

impl Default for Names {
    fn default() -> Self {
        Names { at: [0; 512], used: [Pages::default(); NAMES + 1], read: [Pages::default(); NAMES + 1], blocks: vec![Blocks::default(); PLANES + 1], noted: 0, late: Pages::default(), after: Vec::new(), tex: None }
    }
}

impl Names {
    fn clear(&mut self) {
        if self.late.any {
            self.at = [0; 512];
            self.used = [Pages::default(); NAMES + 1];
            self.read = [Pages::default(); NAMES + 1];
            self.late = Pages::default();
        }
        for (n, b) in self.blocks.iter_mut().enumerate() {
            if self.noted >> n & 1 != 0 { b.clear(); }
        }
        self.noted = 0;
        self.tex = None;
    }
    /// A primitive reads the texture of `c`, which lies in `pages`, there.
    fn note(&mut self, n: u32, c: &DrawCtx, part: Option<&Area>, pages: &Pages) {
        self.noted |= 1 << n;
        let b = &mut self.blocks[n as usize];
        if part.is_some_and(|a| b.add(a)) { return; }
        if !Recorder::tex_areas(c).all(|a| b.add(&a)) { b.add_pages(pages); }
    }
    /// The one copy all of `p` is in.
    fn one(&self, p: &Pages) -> Option<u32> {
        if !self.late.any { return Some(0); }
        let mut it = p.list().map(|p| self.at[p as usize]);
        let first = it.next().unwrap_or(0);
        it.all(|x| x == first).then_some(first as u32)
    }
}

/// Set of 8 KiB pages (512 bits) for each of the three parts of a word.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pages {
    w: [u64; 24],
    /// False only while every word is zero: `hits` and `add` skip a set
    /// that holds nothing without reading its words. Equality is the set
    /// itself, so a cleared set equals a fresh one.
    any: bool,
}

impl PartialEq for Pages {
    fn eq(&self, other: &Pages) -> bool {
        self.w == other.w
    }
}

impl Eq for Pages {}

impl Pages {
    // Promotion copies whole 32-bit words. A single high-byte consumer
    // therefore protects the lower 24 bits on the same physical page too.
    fn physical(mut self) -> Self {
        for i in 0..8 {
            let mask = self.w[i] | self.w[i+8] | self.w[i+16];
            self.w[i] = mask;
            self.w[i+8] = mask;
            self.w[i+16] = mask;
        }
        self
    }

    /// A bit for each page, whatever part of its words is in the set.
    pub(super) fn physical_pages(&self) -> [u64; 8] {
        std::array::from_fn(|i| self.w[i] | self.w[8 + i] | self.w[16 + i])
    }

    /// All of these pages.
    pub(super) fn of(pages: &[u64; 8]) -> Pages {
        Pages { w: std::array::from_fn(|i| pages[i & 7]), any: *pages != [0; 8] }
    }

    /// Every page (conservative: wrapping rectangles).
    pub fn full() -> Pages {
        Pages { w: [!0; 24], any: true }
    }
    /// Adds page `p`, the word parts `parts` of it.
    pub fn set(&mut self, p: u32, parts: u32) {
        let p = p & 511;
        for part in 0..3 {
            self.w[(part * 8 + (p >> 6)) as usize] |= ((parts >> part & 1) as u64) << (p & 63);
        }
        self.any = true;
    }
    pub fn hits(&self, o: &Pages) -> bool {
        if !self.any || !o.any {
            return false;
        }
        self.w.iter().zip(o.w.iter()).any(|(a, b)| a & b != 0)
    }
    pub fn add(&mut self, o: &Pages) {
        if !o.any {
            return;
        }
        for (a, b) in self.w.iter_mut().zip(o.w.iter()) {
            *a |= b;
        }
        self.any = true;
    }
    /// The pages of which one of `parts` is in the set.
    pub(super) fn whole(&self, parts: u32) -> super::canvas::Set {
        let mut out = super::canvas::Set::default();
        if self.any {
            for part in (0..3).filter(|p| parts >> p & 1 != 0) {
                for (o, w) in out.0.iter_mut().zip(&self.w[part * 8..]) { *o |= w; }
            }
        }
        out
    }
    /// Keeps what is also in `o`.
    pub(super) fn within(&mut self, o: &Pages) {
        for (a, b) in self.w.iter_mut().zip(o.w.iter()) {
            *a &= b;
        }
        self.any = self.w.iter().any(|&w| w != 0);
    }
    /// The pages, whatever part.
    pub(super) fn list(&self) -> impl Iterator<Item = u32> + '_ {
        (0..8).flat_map(|i| {
            let mut m = self.w[i] | self.w[8 + i] | self.w[16 + i];
            std::iter::from_fn(move || (m != 0).then(|| { let b = m.trailing_zeros(); m &= m - 1; i as u32 * 64 + b }))
        })
    }
    pub fn remove(&mut self, o: &Pages) {
        if !o.any {
            return;
        }
        for (a, b) in self.w.iter_mut().zip(o.w.iter()) {
            *a &= !b;
        }
    }
}

/// Page size shifts of a storage mode: width, height and the page-per-row
/// shift. Page sides are powers of two (64 or 128), so coordinates
/// convert to page columns / rows with shifts, not divisions.
fn page_dims(psm: u32) -> (u32, u32, u32) {
    match psm {
        PSMCT16 | PSMCT16S | PSMZ16 | PSMZ16S => (6, 6, 0),
        PSMT8 => (7, 6, 1),
        PSMT4 => (7, 7, 1),
        _ => (6, 5, 0),
    }
}

/// Marks the pages a rectangle (inclusive, buffer coordinates) of a
/// buffer touches. A base pointer inside a page spills into the next.
pub fn rect_pages(out: &mut Pages, bp: u32, bw: u32, psm: u32, x0: u32, y0: u32, x1: u32, y1: u32) {
    let (wp, hp, sh) = page_dims(psm);
    if x1 >= 2048 || y1 >= 2048 || x0 > x1 || y0 > y1 {
        // Wrapping rectangles: every page (conservative).
        if x0 <= x1 && y0 <= y1 {
            *out = Pages::full();
        }
        return;
    }
    let parts = word_parts(psm);
    let ppr = (bw >> sh).max(1);
    let base = bp >> 5;
    let spill = bp & 31 != 0;
    for py in (y0 >> hp)..=(y1 >> hp) {
        for px in (x0 >> wp)..=(x1 >> wp) {
            let p = base + py * ppr + px;
            out.set(p, parts);
            if spill {
                out.set(p + 1, parts);
            }
        }
    }
}

/// The native pixels a primitive with these corners may touch (both ends
/// included), inside the scissor. One that fills an area ends before the
/// pixel its last corner is on.
#[inline(always)]
fn bounds(vs: &[&Vertex], sc: &Scissor, fills: bool) -> Option<[i32; 4]> {
    let mut lo = (i32::MAX, i32::MAX);
    let mut hi = (i32::MIN, i32::MIN);
    for v in vs {
        lo = (lo.0.min(v.x), lo.1.min(v.y));
        hi = (hi.0.max(v.x), hi.1.max(v.y));
    }
    let last = |v: i32| ((v + 15) >> 4) - i32::from(fills);
    let x0 = (lo.0 >> 4).max(sc.x0 as i32).max(0);
    let x1 = last(hi.0).min(sc.x1 as i32).min(2047);
    let y0 = (lo.1 >> 4).max(sc.y0 as i32).max(0);
    let y1 = last(hi.1).min(sc.y1 as i32).min(2047);
    (x0 <= x1 && y0 <= y1).then_some([x0, y0, x1, y1])
}

/// Batch-merge key: the frame buffer layout.
#[derive(Clone, Copy, PartialEq, Eq)]
struct FrameKey {
    fbp: u32,
    fbw: u32,
    psm: u32,
}

/// A CLUT load as the GPU runs it.
#[derive(Clone, Copy, PartialEq, Eq)]
struct ClutLoad {
    psm: u32,
    cpsm: u32,
    csm: bool,
    csa: u32,
    cbp: u32,
    cbw: u32,
    cou: u32,
    cov: u32,
}

enum PreOp {
    Clut { load: ClutLoad, src: u32, dst: u32, from: u32 },
    /// A palette the recorder knows all sources of: `Recorder::known`.
    Known(u32),
    Other(Op),
}

/// Where 16 entries of a palette come from: the buffer of palettes, or the
/// lower or the upper halves of 16 colours in the stream (`clut`).
const LOWER: u32 = 1 << 30;
const UPPER: u32 = 2 << 30;

// Only whole, consecutively addressed, non-wrapping pages replace every
// bit of the old scaled image. Never infer this from a bounding box alone.
fn replaced_words(p: &[u32; 16]) -> Option<(u32, u32)> {
    let (wx, hy, _) = page_dims(p[6]);
    let (w, h) = (p[7], p[14]);
    if !matches!(p[6], PSMT4 | PSMT8 | PSMCT32 | PSMCT16 | PSMCT16S)
        || p[2] != 0 || p[3] != w * h || p[4] & 31 != 0
        || w == 0 || h == 0 || w != p[5] * 64 || w > 2048 || h > 2048
        || w & ((1 << wx) - 1) != 0 || h & ((1 << hy) - 1) != 0
        || p[8..12] != [0; 4]
    {
        return None;
    }
    let start = p[4] * 64;
    let words = (w >> wx) * (h >> hy) * 2048;
    (start + words <= 1 << 20).then_some((start, words))
}

/// Host -> local transfer in progress (bits received but not yet sent).
#[derive(Clone, Default)]
struct XferRec {
    bp: u32,
    bw: u32,
    psm: u32,
    sx: u32,
    sy: u32,
    w: u32,
    h: u32,
    /// Pixels already dispatched.
    done: u32,
    /// Pending data, as 32-bit words, starting at bit `start` of word 0.
    words: Vec<u32>,
    start: u32,
    /// Bits in `words` after `start`.
    bits: u64,
}

impl XferRec {
    fn total(&self) -> u32 {
        self.w.saturating_mul(self.h)
    }
}

/// Where each loop of a run has what its vertex is made of (`usize::MAX`:
/// nowhere).
#[derive(Clone, Copy)]
struct Plan {
    st: usize,
    color: usize,
    uv: usize,
    fog: usize,
    /// The vertex comes with its fog factor.
    fogged: bool,
}

impl Plan {
    /// For triangles, when a loop has one of each at most and the vertex last.
    fn of(kind: u32, descs: u64, nreg: u32) -> Option<Plan> {
        const NONE: usize = usize::MAX;
        if !matches!(kind, PRIM_TRIANGLE | PRIM_TRIANGLE_STRIP | PRIM_TRIANGLE_FAN) { return None; }
        let desc = |i: u32| (descs >> (4 * i)) as u32 & 15;
        let mut at = [NONE; 16];
        for i in 0..nreg {
            let before = std::mem::replace(&mut at[desc(i) as usize], i as usize);
            if before != NONE && desc(i) != DESC_NOP { return None; }
        }
        let last = desc(nreg - 1);
        let other = match last {
            DESC_XYZF2 => DESC_XYZ2,
            DESC_XYZ2 => DESC_XYZF2,
            _ => return None,
        };
        let [st, color, uv, fog] = [DESC_STQ, DESC_RGBA, DESC_UV, DESC_FOG].map(|d| at[d as usize]);
        // The colour takes the Q of the coordinates before it.
        let late = st != NONE && color != NONE && st > color;
        (at[other as usize] == NONE && !late).then_some(Plan { st, color, uv, fog, fogged: last == DESC_XYZF2 })
    }
}

/// The geometry run being unpacked (`GsEvent::RunStart` / `RunData`). Its
/// events are always submitted together.
struct Run {
    feed: Feed,
    plan: Option<Plan>,
    /// With a plan: the places of the vertex queue in order. Its vertices
    /// have the window offset taken off.
    at: [usize; 3],
    needed: usize,
    descs: u64,
    nreg: u32,
    /// Next descriptor.
    reg: u32,
    ctx: DrawCtx,
    off: XyOffset,
    /// Index of `ctx` in this submit once a primitive used it.
    known: Option<u32>,
}

impl Run {
    fn new(r: &RunStart) -> Run {
        let (ctx, off) = r.context();
        let plan = Plan::of(r.feed.kind, r.descs, r.nreg);
        let mut feed = r.feed;
        if plan.is_some() {
            for v in feed.vq.iter_mut().take(feed.vq_len) { shift(v, &off); }
        }
        Run {
            feed,
            plan,
            at: [0, 1, 2],
            needed: vertices_needed(r.feed.kind),
            descs: r.descs,
            nreg: r.nreg,
            reg: 0,
            ctx,
            off,
            known: None,
        }
    }
}

/// From the game's coordinates to those of the frame buffer.
#[inline(always)]
fn shift(v: &mut Vertex, off: &XyOffset) {
    v.x -= off.ofx as i32;
    v.y -= off.ofy as i32;
}

/// What stays the same for the primitives that follow in one context: none
/// of them ends the batch or adds a page to it. An upload or the end of the
/// batch makes it void.
#[derive(Clone, Copy)]
struct Steady {
    /// The context, `u32::MAX` for none.
    ctx: u32,
    /// A triangle fan would read the picture before it.
    fans: bool,
    /// Where the texture of the last primitive lies
    /// (`Recorder::texture_place`), and whether it is a native one.
    place: u32,
    native: bool,
    /// Frame and depth buffer, and the cells of 64 x 32 native pixels whose
    /// pages the batch has: 32 for each row.
    over: Option<(FrameKey, Option<(u32, u32)>)>,
    cells: [u32; 64],
}

impl Default for Steady {
    fn default() -> Self {
        Steady { ctx: u32::MAX, fans: false, place: 0, native: false, over: None, cells: [0; 64] }
    }
}

impl Steady {
    #[inline(always)]
    fn columns(b: &[i32; 4]) -> u32 {
        (u32::MAX << (b[0] >> 6 & 31)) & (u32::MAX >> (31 - (b[2] >> 6 & 31)))
    }
    #[inline(always)]
    fn has(&self, b: &[i32; 4]) -> bool {
        let columns = Self::columns(b);
        self.cells[b[1] as usize >> 5 & 63..=b[3] as usize >> 5 & 63].iter().all(|r| r & columns == columns)
    }
    fn put(&mut self, b: &[i32; 4]) {
        let columns = Self::columns(b);
        for r in &mut self.cells[b[1] as usize >> 5..=b[3] as usize >> 5] { *r |= columns; }
    }
}

/// Primitives of a batch that follow each other with the same context,
/// palette and flags.
#[derive(Clone, Copy, Debug)]
pub(super) struct Series {
    /// Their place in the batch.
    pub first: u32,
    pub count: u32,
    /// Words 1 to 3 of their records.
    pub head: [u32; 3],
    /// 3 triangles, 6 sprites, 0 anything else.
    pub shape: u32,
    /// Around them all, the sum of their boxes, the lowest and the highest
    /// alpha of a corner.
    pub rect: [i32; 4],
    pub area: u64,
    pub alpha: [u32; 2],
}

/// Per-submit output plus the state that carries between submits.
pub struct Recorder {
    pub triangle_pass: bool,
    pub(super) layers: bool,
    pub(super) decode: bool,
    pub(super) strips: bool,
    pub(super) cache_words: u32,
    pub(super) relaxed: bool,
    pub(super) feedback: Option<(u32, u32)>,
    pub smooth_textures: bool,
    pub prims: Vec<u32>,
    pub ctxs: Vec<u32>,
    pub stream: Vec<u32>,
    pub ops: Vec<Op>,
    /// CLUT snapshot slots used by this submit (slot 0 = carried in).
    pub clut_slot: u32,
    pub k: u32,
    last_ctx: Option<DrawCtx>,
    last_ctx_index: u32,
    last_tex_pages: Pages,
    /// The part of its texture the current primitive reads, if that is less.
    part: Option<Area>,
    last_load: Option<(ClutLoad, Pages)>,
    xfer: Option<XferRec>,
    run: Option<Box<Run>>,
    steady: Steady,
    /// Every primitive takes the long way.
    #[cfg(test)]
    pub(super) wary: bool,
    // Current batch.
    pre: Vec<PreOp>,
    /// Pages the operations before the batch read and write, and those the
    /// ones after it write.
    pre_reads: Pages,
    pre_writes: Pages,
    after_writes: Pages,
    /// Pages they read or write in native memory only.
    pre_native: Pages,
    after_native: Pages,
    pub(super) batch: Vec<(u32, [i32; 4])>,
    pub(super) series: Vec<Series>,
    key: Option<FrameKey>,
    pub(super) zkey: Option<(u32, u32)>,
    pub(super) breads: Pages,
    /// Frame and Z pages the batch wrote (a write set is `bf` + `bz`).
    pub(super) bf: Pages,
    pub(super) bz: Pages,
    /// Pages in the textures of the hardware rasterizer.
    pub(super) canvas: super::canvas::Canvas,
    pub(super) alphas: super::alphas::Alphas,
    /// Pages drawn at k x since their last native write (upload, copy of
    /// native data, expand): their sample planes differ.
    hi: Pages,
    /// Pages whose native memory is behind sample plane 0.
    pub(super) drawn: Pages,
    /// Pages last drawn on in 16 bits with dithering.
    dithered: Pages,
    /// Where uploads wrote to these pages since.
    pub(super) columns: Columns,
    /// The palette in use, by 16 colours, where they are known.
    held: [Option<[u32; 16]>; 16],
    /// Where each 16 entries of the palette come from, and for palettes of
    /// which all of that is known the slot they go to and those sources.
    sources: [u32; 32],
    known: Vec<[u32; 33]>,
    // Uploaded textures live in native GPU memory until the GS actually
    // addresses their samples. Never demote a render target or a copy.
    targets: Pages,
    consumers: Pages,
    deferred: Pages,
    pub(super) defer_uploads: bool,
    names: Names,
    /// Field positions of the pictures copied into display buffers.
    pub(super) phases: super::phase::Phases,
    // Binning scratch.
    count: Vec<u32>,
    fill: Vec<u32>,
    touched: Vec<u32>,
    spans: Vec<(u32, u16, u16, [i32; 4])>,
    /// At k x only the sample planes are drawn; native memory is taken from
    /// plane 0 when somebody reads it.
    pub(super) scaled_only: bool,
    /// Statistics of the last submit.
    pub stat_batches: u32,
    pub stat_prims: u32,
}

#[test]
fn restored_image_carry_precedes_new_words() {
    for bits in [0,8,16] {
        let mut gs = Gs::new();
        gs.xfer.dir = XFER_HOST_TO_LOCAL;
        gs.xfer.psm = PSMCT24;
        gs.xfer.w = 32;
        gs.xfer.h = 1;
        gs.xfer.nbits = bits;
        let carry = 0xabcd & ((1u128 << bits)-1);
        gs.xfer.buf = carry;
        let mut rec = Recorder::new();
        rec.reset_from(&gs);
        let payload = 0x1234_5678_9abc_def0;
        rec.event(&GsEvent::Image(payload));
        let x = rec.xfer.as_ref().unwrap();
        let data = x.words.iter().rev().fold(0u128, |v,&w| (v << 32) | w as u128);
        assert_eq!(data >> x.start, carry | ((payload as u128) << bits));
        assert_eq!(x.bits, 64 + bits as u64);
    }
}

impl Default for Recorder {
    fn default() -> Self {
        Self::new()
    }
}

fn rgba_word(v: &Vertex) -> u32 {
    u32::from_le_bytes(v.rgba)
}

// The largest difference from a vertex to any tested sample is
// bounded by the primitive span plus two native pixels (rounded
// bounds and the last subpixel). Each determinant has two products.
fn narrow_edges<V: Borrow<Vertex>>(v: &[V; 3], k: u32) -> bool {
    let v = v.each_ref().map(|v| v.borrow());
    let span = |a:i32, b:i32, c:i32| (a.max(b).max(c) - a.min(b).min(c)) as u64 + 32;
    let dx = span(v[0].x, v[1].x, v[2].x);
    let dy = span(v[0].y, v[1].y, v[2].y);
    2 * dx * dy * k as u64 * k as u64 <= i32::MAX as u64
}

#[test]
fn narrow_edge_bound_accounts_for_scaled_samples() {
    let mut v = [Vertex::default(); 3];
    v[1].x = 640*16;
    v[2].y = 448*16;
    assert!(narrow_edges(&v, 1));
    assert!(!narrow_edges(&v, 4));
    v[1].x = 512*16-32;
    v[2].y = 512*16-32;
    assert!(!narrow_edges(&v, 4));
    v[2].y -= 1;
    assert!(narrow_edges(&v, 4));
    v[0].x = -65535;
    assert!(!narrow_edges(&v, 4));
}

fn edge(a: &Vertex, b: &Vertex, px: i64, py: i64) -> i64 {
    (b.x as i64 - a.x as i64) * (py - a.y as i64) - (b.y as i64 - a.y as i64) * (px - a.x as i64)
}

fn top_left(a: &Vertex, b: &Vertex) -> bool {
    let (dx, dy) = (b.x as i64 - a.x as i64, b.y as i64 - a.y as i64);
    (dy == 0 && dx > 0) || dy < 0
}

// Inside a triangle Q is a convex combination. For same-sign normal
// inputs its rounded magnitude cannot leave the vertex range. The GS
// reciprocal log is monotone there, so just test the two endpoints.
// Without mipmaps only the sign of LOD determines the filter.
fn uniform_lod<V: Borrow<Vertex>>(t: &Tex1, v: &[V; 3]) -> Option<i32> {
    if t.lcm || (t.mmin < 2 && t.mmin == t.mmag as u32) { return None; }
    let [a,b,c] = v.each_ref().map(|p| p.borrow().q.to_bits());
    if ((a ^ b) | (a ^ c)) >> 31 != 0 { return None; }
    let lo = f32::from_bits(a.min(b).min(c) & 0x7fff_ffff);
    let hi = f32::from_bits(a.max(b).max(c) & 0x7fff_ffff);
    if !lo.is_normal() || !hi.is_normal() { return None; }
    let min = crate::gs::tex::lod(t, hi);
    let max = crate::gs::tex::lod(t, lo);
    (min == max || (t.mmin < 2 && (min > 0) == (max > 0))).then_some(min)
}

#[test]
fn dense_particles_use_the_active_sample_buffer_only_in_relaxed_mode() {
    let mut r = Recorder::new();
    r.k = 4;
    r.prims.resize(PW, 0);
    r.prims[0] = PRIM_TRIANGLE_STRIP;
    r.prims[3] = F_NATIVE_TEX;
    r.ctxs.resize(CW, 0);
    r.ctxs[0] = 0x1b;
    r.ctxs[3] = PSMT4;
    r.ctxs[33] = 0x44;
    r.ctxs[34] = 0x51001;
    r.ctxs[38] = PSMCT32;
    r.ctxs[39] = 0xff00_0000;
    r.batch.resize(256, (0, [0, 0, 7, 7]));
    for scaled_only in [false, true] {
        r.scaled_only = scaled_only;
        r.relaxed = true;
        r.draw_tiles(0, 1, 1, 0, 256);
        let op = r.ops.last().unwrap();
        assert_eq!(op.groups, 1);
        assert_eq!(op.p[1], if scaled_only { 4 } else { 1 });
        assert_eq!(op.p[9], 16);
        r.relaxed = false;
        r.draw_tiles(0, 1, 1, 0, 256);
        assert_eq!(r.ops.last().unwrap().p[9], 0);
    }
}

#[test]
fn uniform_lod_respects_filter_and_mip_boundaries() {
    let t = Tex1 { mmag: true, ..Tex1::from(0) };
    let triangle = |q: [f32; 3]| q.map(|q| Vertex { q, ..Vertex::default() });
    let small = triangle([0.25, 0.375, 0.5]);
    assert!(uniform_lod(&t, &small).unwrap() > 0);
    assert!(uniform_lod(&t, &triangle([-2., -3., -4.])).unwrap() < 0);
    for q in [4.0, -0.5, 0.0, f32::NAN, f32::INFINITY] {
        assert_eq!(uniform_lod(&t, &triangle([0.25, q, 0.5])), None);
    }
    let mip = Tex1 { mmin: 4, mxl: 3, ..t };
    assert_eq!(uniform_lod(&mip, &small), None);
    assert_eq!(uniform_lod(&mip, &triangle([0.5; 3])), Some(16));
}

impl Recorder {
    pub fn new() -> Recorder {
        Recorder {
            triangle_pass: false,
            layers: false,
            cache_words: 0,
            decode: std::env::var_os("ARUANPS2_NO_ATLAS").is_none(),
            strips: std::env::var_os("ARUANPS2_NO_STRIPS").is_none(),
            scaled_only: std::env::var("ARUANPS2_NATIVE_GS").as_deref() != Ok("1"),
            relaxed: std::env::var("ARUANPS2_RELAXED_GS").as_deref() != Ok("0"),
            feedback: None,
            smooth_textures: false,
            prims: Vec::new(),
            ctxs: Vec::new(),
            stream: Vec::new(),
            ops: Vec::new(),
            clut_slot: 0,
            k: 1,
            last_ctx: None,
            last_ctx_index: 0,
            last_tex_pages: Pages::default(),
            part: None,
            last_load: None,
            xfer: None,
            run: None,
            steady: Steady::default(),
            #[cfg(test)]
            wary: false,
            pre: Vec::new(),
            pre_reads: Pages::default(),
            pre_writes: Pages::default(),
            after_writes: Pages::default(),
            pre_native: Pages::default(),
            after_native: Pages::default(),
            canvas: Default::default(),
            alphas: super::alphas::Alphas::new(),
            batch: Vec::new(),
            series: Vec::new(),
            key: None,
            zkey: None,
            breads: Pages::default(),
            bf: Pages::default(),
            bz: Pages::default(),
            hi: Pages::default(),
            drawn: Pages::default(),
            dithered: Pages::default(),
            columns: Columns::default(),
            held: Default::default(),
            sources: std::array::from_fn(|i| 16 * i as u32),
            known: Vec::new(),
            targets: Pages::default(),
            consumers: Pages::default(),
            deferred: Pages::default(),
            defer_uploads: std::env::var_os("ARUANPS2_EAGER_UPLOAD").is_none(),
            names: Names::default(),
            phases: Default::default(),
            count: vec![0; TILES_SIDE * TILES_SIDE],
            fill: vec![0; TILES_SIDE * TILES_SIDE],
            touched: Vec::new(),
            spans: Vec::new(),
            stat_batches: 0,
            stat_prims: 0,
        }
    }

    /// Forget the carried state (memory replaced): the transfer in
    /// progress is taken from `gs` so a loaded state can continue it.
    pub fn reset_from(&mut self, gs: &Gs) {
        self.last_load = None;
        self.held = Default::default();
        self.xfer = None;
        self.forget_hi();
        self.alphas.reset(gs);
        let t: &Transfer = &gs.xfer;
        if t.dir == XFER_HOST_TO_LOCAL {
            let mut r = XferRec {
                bp: t.bp,
                bw: t.bw,
                psm: t.psm,
                sx: t.sx,
                sy: t.sy,
                w: t.w,
                h: t.h,
                done: t.y * t.w + t.x,
                ..Default::default()
            };
            // Carried bits (< one pixel + 64) as the first pending words.
            // Right-align the end of the carried stream to a word
            // boundary so subsequent whole HWREG writes can append.
            r.bits = t.nbits as u64;
            r.start = (32 - (t.nbits & 31)) & 31;
            let mut b = t.buf << r.start;
            let mut n = t.nbits + r.start;
            while n > 0 {
                r.words.push(b as u32);
                b >>= 32;
                n = n.saturating_sub(32);
            }
            self.xfer = Some(r);
        }
    }

    /// Every sample plane was just filled from native memory.
    pub fn forget_hi(&mut self) {
        self.targets = Pages::default();
        self.deferred = Pages::default();
        self.hi = Pages::default();
        self.drawn = Pages::default();
        self.dithered = Pages::default();
        self.columns.forget(&[!0; 8]);
        self.steady = Steady::default();
        self.alphas.forget(&Pages::full());
        self.canvas.reset();
    }

    /// Native memory has everything that was drawn.
    pub(super) fn reduced(&mut self) {
        self.alphas.forget(&self.drawn);
        self.drawn = Pages::default();
    }

    /// Start a submit at scale `k`.
    pub fn begin(&mut self, k: u32) {
        self.consumers = Pages::default();
        self.cache_words=0;
        self.prims.clear();
        self.ctxs.clear();
        self.stream.clear();
        self.ops.clear();
        self.canvas.begin();
        self.alphas.begin();
        self.clut_slot = 0;
        self.sources = std::array::from_fn(|i| 16 * i as u32);
        self.known.clear();
        self.k = k;
        self.last_ctx = None;
        self.steady = Steady::default();
        self.series.clear();
        self.stat_batches = 0;
        self.stat_prims = 0;
    }

    /// Record one event.
    pub fn event(&mut self, e: &GsEvent) {
        if !matches!(e, GsEvent::Image(_) | GsEvent::ImageBatch { .. }) {
            self.flush_xfer_pixels();
        }
        match e {
            GsEvent::Prim(p) => self.prim(p),
            GsEvent::RunStart(r) => match &mut self.run {
                Some(run) => **run = Run::new(r),
                None => self.run = Some(Box::new(Run::new(r))),
            },
            GsEvent::RunData(d) => self.run_data(d.quads()),
            GsEvent::ClutLoad { tex0, texclut } => self.clut(tex0, texclut),
            GsEvent::Transfer {
                bitbltbuf,
                trxpos,
                trxreg,
                xdir,
            } => {
                let b = Bitbltbuf::from(*bitbltbuf);
                let p = Trxpos::from(*trxpos);
                let r = Trxreg::from(*trxreg);
                self.xfer = None;
                match xdir {
                    0 => {
                        self.xfer = Some(XferRec {
                            bp: b.dbp,
                            bw: b.dbw,
                            psm: b.dpsm,
                            sx: p.dsax,
                            sy: p.dsay,
                            w: r.rrw,
                            h: r.rrh,
                            ..Default::default()
                        })
                    }
                    2 => self.copy(&b, &p, &r),
                    _ => {}
                }
            }
            GsEvent::Image(d) => self.append_image(std::slice::from_ref(d)),
            GsEvent::ImageBatch { words, len } => self.append_image(&words[..*len as usize]),
        }
    }

    fn append_image(&mut self, data: &[u64]) {
        let Some(x) = self.xfer.as_mut() else { return };
        // Input is always whole HWREG writes. A flush drops only whole
        // u32s, so start + unconsumed bits is still word-aligned, even
        // when a 24-bit pixel straddles the boundary between submissions.
        debug_assert_eq!(x.start as u64 + x.bits, 32 * x.words.len() as u64);
        x.words.reserve(data.len()*2);
        for &word in data {
            x.words.push(word as u32);
            x.words.push((word >> 32) as u32);
        }
        x.bits += data.len() as u64 * 64;
    }

    /// End of submit: everything pending becomes ops.
    pub fn end(&mut self) {
        self.flush_xfer_pixels();
        self.flush_batch();
        // Uploads that waited for it.
        if !self.pre.is_empty() { self.flush_batch(); }
        self.resolve();
        if self.strips && self.scaled_only && self.k >= 3 && self.relaxed {
            super::surfaces::combine(&mut self.ops, &self.prims, &self.ctxs);
        }
    }

    // Plan after seeing every consumer in this submission. Promotions
    // execute before the first command, while native memory still holds
    // the preceding submission's complete image.
    pub(super) fn residency(&mut self) -> Pages {
        if !self.defer_uploads || self.k < 3 || !self.scaled_only { return Pages::default(); }
        self.consumers.add(&self.targets);
        let protected = self.consumers.physical();
        let mut expansions = Vec::new();
        for (index, op) in self.ops.iter_mut().enumerate() {
            if op.kernel != Kernel::Upload || op.p[11] != 0 || op.p[12] != 0 { continue; }
            let p = &mut op.p;
            let mut footprint = Pages::default();
            rect_pages(&mut footprint, p[4], p[5], p[6], p[8], p[9],
                p[8] + p[7] - 1, p[9] + p[14] - 1);
            if !footprint.hits(&protected) {
                self.deferred.add(&footprint.physical());
                p[12] = 1;
            } else if matches!(p[6], PSMT4 | PSMT8) && let Some((start, words)) = replaced_words(p) {
                // Finish packing the native image first. Scatter complete
                // words to contiguous sample lanes before the next reader,
                // instead of 8 competing nibble updates per word per plane.
                p[12] = 1;
                let mut args = [0; 16];
                args[0] = start;
                args[1] = words;
                args[15] = self.k * self.k;
                expansions.push((index + 1, Op {
                    kernel: Kernel::Expand, p: args, groups: words / 64 * args[15],
                }));
            }
        }
        for (index, op) in expansions.into_iter().rev() {
            self.ops.insert(index, op);
        }
        protected
    }

    /// Uploads one after another that fill different blocks become one
    /// dispatch: a word for each of its workgroups (which upload, which 64
    /// pixels of it) and the parameters of each upload. `kk`: sample planes.
    /// Copies of pages between them go first, also in one, as long as they
    /// neither read nor replace what is uploaded.
    pub(super) fn join_uploads(&mut self, kk: u32) {
        let mut filled: Vec<Blocks> = Vec::new();
        // Of the copies: the table, and the pages read and written in each.
        let mut forks: Vec<u32> = Vec::new();
        let mut used = [[[0u64; 8]; NAMES + 1]; 2];
        let mut run: Vec<Op> = Vec::new();
        let mut later: Vec<Op> = Vec::new();
        let ops = std::mem::take(&mut self.ops);
        let mut out = Vec::with_capacity(ops.len());
        // The tables of the copies, which move.
        let mut tables: std::collections::VecDeque<Vec<u32>> = ops.iter().filter(|o| o.kernel == Kernel::Fork)
            .map(|o| self.stream[o.p[0] as usize..][..o.p[1] as usize].to_vec()).collect();
        let stream = &mut self.stream;
        let mut close = |forks: &mut Vec<u32>, run: &mut Vec<Op>, later: &mut Vec<Op>, filled: &mut Vec<Blocks>, out: &mut Vec<Op>| {
            if !forks.is_empty() {
                let mut p = [0; 16];
                (p[0], p[1]) = (stream.len() as u32, forks.len() as u32);
                stream.append(forks);
                out.push(Op { kernel: Kernel::Fork, p, groups: p[1] * 32 });
            }
            if run.len() < 2 {
                out.append(run);
            } else {
                let mut p = [0; 16];
                p[0] = stream.len() as u32;
                for (i, o) in run.iter().enumerate() { stream.extend((0..o.groups).map(|g| (i as u32) << 16 | g)); }
                p[1] = stream.len() as u32;
                p[13] = 1;
                for o in run.iter() {
                    stream.extend_from_slice(&o.p[..15]);
                    stream.push(if o.p[11] == 0 && o.p[12] == 0 { kk } else { 0 });
                }
                out.push(Op { kernel: Kernel::Upload, p, groups: run.iter().map(|o| o.groups).sum() });
                run.clear();
            }
            out.append(later);
            filled.clear();
        };
        for op in ops {
            if op.kernel == Kernel::Fork {
                let table = tables.pop_front().unwrap_or_default();
                let place = |e: u32| ((e & 511) as usize, (e >> 9 & 31) as usize, (e >> 14) as usize);
                let has = |set: &[u64; 8], p: usize| set[p >> 6] >> (p & 63) & 1 != 0;
                if table.iter().any(|&e| {
                    let (p, from, to) = place(e);
                    [from, to].iter().any(|&n| filled.get(n).is_some_and(|f| f.page(p))) || has(&used[1][from], p) || has(&used[1][to], p) || has(&used[0][to], p)
                }) {
                    close(&mut forks, &mut run, &mut later, &mut filled, &mut out);
                    used = Default::default();
                }
                for &e in &table {
                    let (p, from, to) = place(e);
                    used[0][from][p >> 6] |= 1 << (p & 63);
                    used[1][to][p >> 6] |= 1 << (p & 63);
                }
                forks.extend(table);
                continue;
            }
            // Its planes come from native words an upload before filled:
            // those that join do not touch them.
            if op.kernel == Kernel::Expand && !run.is_empty() { later.push(op); continue; }
            let p = &op.p;
            let last = p[2] + p[3] - 1;
            let at = (op.kernel == Kernel::Upload && p[10] == 0 && op.groups <= 8192).then(|| Area {
                bp: p[4], bw: p[5], psm: p[6],
                from: [p[8], p[9] + p[2] / p[7]], to: [p[8] + p[7] - 1, p[9] + last / p[7]],
            });
            let Some(at) = at else {
                close(&mut forks, &mut run, &mut later, &mut filled, &mut out);
                used = Default::default();
                out.push(op);
                continue;
            };
            let n = p[11] as usize;
            if filled.len() > n && filled[n].hits(&at) || run.iter().map(|o| o.groups).sum::<u32>() + op.groups > 32768 {
                close(&mut forks, &mut run, &mut later, &mut filled, &mut out);
                used = Default::default();
            }
            if filled.len() <= n { filled.resize(n + 1, Blocks::default()); }
            if !filled[n].add(&at) {
                close(&mut forks, &mut run, &mut later, &mut filled, &mut out);
                used = Default::default();
                out.push(op);
                continue;
            }
            run.push(op);
        }
        close(&mut forks, &mut run, &mut later, &mut filled, &mut out);
        self.ops = out;
    }

    pub(super) fn deferred_pages(&self) -> bool { self.deferred.any || self.columns.late(&[!0; 8]) != [0; 8] }

    /// Fills the sample planes of `pages` with what only native memory has.
    /// It stays the one to ask: a surface may still have what was there.
    pub(super) fn show(&self, pages: &Pages) -> Vec<(Kernel, [u32; 16], u32)> {
        let kk = self.k * self.k;
        super::columns::list(self.columns.late(&pages.physical_pages())).map(|page| {
            let mut p = [0; 16];
            (p[0], p[1], p[2], p[15]) = (page as u32 * 2048, 2048, 2, kk);
            p[4..8].copy_from_slice(&self.columns.mask(page));
            (Kernel::Expand, p, 32 * kk)
        }).collect()
    }

    /// Fills the sample planes of `pages` with what only native memory has,
    /// for good.
    pub(super) fn fill(&mut self, pages: &[u64; 8]) -> Option<Op> {
        let base = self.stream.len();
        self.columns.take(pages, &mut self.stream);
        let n = (self.stream.len() - base) as u32;
        let kk = self.k * self.k;
        let mut p = [0; 16];
        (p[0], p[1], p[2], p[15]) = (base as u32, n, 1, kk);
        (n != 0).then_some(Op { kernel: Kernel::Expand, p, groups: n * kk })
    }

    /// Somebody looks at the sample planes of `pages`, or changes some of what
    /// is there: they get what only native memory has.
    fn catch(&mut self, pages: &Pages) {
        let due = self.columns.late(&pages.physical_pages());
        if due == [0; 8] { return; }
        let all = Pages::of(&due);
        // The batch still needs what is there, or the upload comes after it.
        if self.writes_hit(&all) || all.hits(&self.names.late) || self.columns.meet(&due, &self.names.blocks[PLANES]) {
            self.flush_batch();
        }
        let Some(op) = self.fill(&due) else { return };
        self.pre_writes.add(&all);
        self.pre.push(PreOp::Other(op));
    }

    pub(super) fn promote(&mut self, pages: Pages) -> Vec<(Kernel, [u32; 16], u32)> {
        if !self.deferred.hits(&pages) { return Vec::new(); }
        let mut selected = pages.physical();
        for (w, &pending) in selected.w.iter_mut().zip(&self.deferred.w) { *w &= pending; }
        self.deferred.remove(&selected);
        self.deferred.any = self.deferred.w[..8].iter().any(|&w| w != 0);
        let mut ranges: Vec<(Kernel, [u32; 16], u32)> = Vec::new();
        for page in selected.list() {
            if let Some((_, p, groups)) = ranges.last_mut()
                && p[0] + p[1] == page * 2048 {
                p[1] += 2048;
                *groups += 32 * p[15];
            } else {
                let mut p = [0;16];
                p[0] = page * 2048;
                p[1] = 2048;
                p[15] = self.k * self.k;
                ranges.push((Kernel::Expand, p, 32 * p[15]));
            }
        }
        ranges
    }

    fn ctx_index(&mut self, c: &DrawCtx) -> u32 {
        if self.last_ctx.as_ref() == Some(c) {
            return self.last_ctx_index;
        }
        let i = (self.ctxs.len() / CW) as u32;
        let t = &c.tex0;
        let cl = &c.clamp;
        let t1 = &c.tex1;
        let a = &c.attr;
        let te = &c.test;
        let mut w = [0u32; CW];
        w[0] = a.iip as u32
            | (a.tme as u32) << 1
            | (a.fge as u32) << 2
            | (a.abe as u32) << 3
            | (a.fst as u32) << 4;
        w[1] = t.tbp0;
        w[2] = t.tbw;
        w[3] = t.psm;
        w[4] = t.tw;
        w[5] = t.th;
        w[6] = t.tcc as u32;
        w[7] = t.tfx;
        w[8] = t.cpsm;
        w[9] = t.csa;
        w[10] = cl.wms;
        w[11] = cl.wmt;
        w[12] = cl.minu;
        w[13] = cl.maxu;
        w[14] = cl.minv;
        w[15] = cl.maxv;
        w[16] = t1.lcm as u32;
        w[18] = t1.mmag as u32;
        (w[17], w[19]) = if Self::magnifies(c) { (0, w[18]) } else { (t1.mxl, t1.mmin) };
        w[20] = t1.l;
        w[21] = t1.k as u32;
        for (l, m) in c.mip.iter().enumerate() {
            w[22 + l] = m.0 | m.1 << 16;
        }
        w[29] = c.scissor.x0;
        w[30] = c.scissor.x1;
        w[31] = c.scissor.y0;
        w[32] = c.scissor.y1;
        let al = &c.alpha;
        w[33] = al.a | al.b << 2 | al.c << 4 | al.d << 6 | al.fix << 8;
        w[34] = te.ate as u32
            | te.atst << 1
            | te.aref << 4
            | te.afail << 12
            | (te.date as u32) << 14
            | (te.datm as u32) << 15
            | (te.zte as u32) << 16
            | te.ztst << 17;
        w[35] = c.fba as u32;
        w[36] = c.frame.fbp;
        w[37] = c.frame.fbw;
        w[38] = c.frame.psm;
        w[39] = c.frame.fbmsk;
        w[40] = c.zbuf.zbp;
        w[41] = c.zbuf.psm;
        w[42] = c.zbuf.zmsk as u32;
        w[43] = c.texa.ta0;
        w[44] = c.texa.aem as u32;
        w[45] = c.texa.ta1;
        w[46] = c.fogcol;
        for (y, row) in c.dimx.iter().enumerate() {
            w[47 + y] = row
                .iter()
                .enumerate()
                .fold(0, |acc, (x, &v)| acc | ((v as u32) & 15) << (4 * x));
        }
        w[51] = c.dthe as u32;
        w[52] = c.colclamp as u32;
        w[53] = c.pabe as u32;
        w[54] = c.scanmsk;
        self.ctxs.extend_from_slice(&w);
        self.last_ctx = Some(*c);
        self.last_ctx_index = i;
        // The address footprint depends only on the context. Reuse it
        // across a strip, but check it against current writes every draw.
        self.last_tex_pages = Self::tex_pages(c);
        self.names.tex = None;
        i
    }

    /// Pages a texture read can touch (every level that can be sampled).
    pub fn tex_pages(c: &DrawCtx) -> Pages {
        let mut pg = Pages::default();
        if !c.attr.tme {
            return pg;
        }
        for a in Self::tex_areas(c) { rect_pages(&mut pg, a.bp, a.bw, a.psm, 0, 0, a.to[0], a.to[1]); }
        pg
    }

    /// Whether its level of detail is a fixed one, not beyond the first: the
    /// texture itself is read, with the filter for magnifying.
    fn magnifies(c: &DrawCtx) -> bool {
        (c.tex1.lcm || c.attr.fst) && c.tex1.k <= 0
    }

    /// Levels of detail that may be read.
    fn levels(c: &DrawCtx) -> usize {
        if (2..=5).contains(&c.tex1.mmin) && !Self::magnifies(c) { c.tex1.mxl.min(6) as usize + 1 } else { 1 }
    }

    /// What a texture may be read from: one rectangle for each level.
    fn tex_areas(c: &DrawCtx) -> impl Iterator<Item = Area> + '_ {
        let t = &c.tex0;
        let levels = Self::levels(c);
        let (w0, h0) = (1u32 << tex_log2(t.tw), 1u32 << tex_log2(t.th));
        (0..levels).map(move |l| {
            let (bp, bw) = c.mip[l];
            // Largest texel coordinate each wrap mode can produce.
            let cl = &c.clamp;
            let span = |mode: u32, size: u32, mn: u32, mx: u32| match mode {
                2 => size.max(mx + 1),
                3 => size.max((mn | mx) + 1),
                _ => size,
            };
            let w = span(cl.wms, (w0 >> l).max(1), cl.minu, cl.maxu).min(2048);
            let h = span(cl.wmt, (h0 >> l).max(1), cl.minv, cl.maxv).min(2048);
            Area { bp, bw, psm: t.psm, from: [0, 0], to: [w - 1, h - 1] }
        })
    }

    /// Whether a filtered sprite makes a picture clearly smaller, on both
    /// axes and into a buffer too narrow to be the one shown. Its filter is
    /// there to take the mean of the pixels it skips; between samples of the
    /// scaled picture it would only take that of a small part of one, and
    /// the small picture would keep different ones in each sample plane.
    fn shrinks(v: &[Vertex; 3], c: &DrawCtx) -> bool {
        let t = &c.tex1;
        if !c.attr.tme || c.frame.fbw > 5 || (t.mxl != 0 && !Self::magnifies(c)) || !matches!(c.tex0.psm, PSMCT32 | PSMCT24 | PSMCT16 | PSMCT16S)
            || !c.attr.fst && (v[0].q != v[1].q || !v[0].q.is_normal())
        { return false; }
        let lod = crate::gs::tex::lod(t, if c.attr.fst { 1.0 } else { v[0].q.abs() });
        if !(if lod <= 0 { t.mmag } else { matches!(t.mmin, 1 | 4 | 5) }) { return false; }
        let corner = |v: &Vertex| if c.attr.fst { [v.u as f64, v.v as f64] } else {
            [v.s as f64 * (16u64 << tex_log2(c.tex0.tw)) as f64 / v.q as f64, v.t as f64 * (16u64 << tex_log2(c.tex0.th)) as f64 / v.q as f64]
        };
        let (a, b) = (corner(&v[0]), corner(&v[1]));
        let fits = |d: i32, t: f64| d != 0 && t / d as f64 >= 1.5 && t.abs() < 65536.0;
        fits(v[1].x - v[0].x, b[0] - a[0]) && fits(v[1].y - v[0].y, b[1] - a[1])
    }

    /// Texture-to-pixel 1:1 detection for the upscaled sampling policy.
    fn anchors(kind: u32, v: [&Vertex; 3], c: &DrawCtx) -> u32 {
        if !c.attr.tme {
            return 0;
        }
        let mut f = 0;
        match kind {
            PRIM_SPRITE => {
                let (a, b) = (v[0], v[1]);
                let (dx, dy) = (b.x as i64 - a.x as i64, b.y as i64 - a.y as i64);
                let (du, dv) = if c.attr.fst {
                    (b.u as i64 - a.u as i64, b.v as i64 - a.v as i64)
                } else {
                    if a.q != b.q || a.q == 0.0 || !a.q.is_finite() {
                        return 0;
                    }
                    let w = (1u64 << tex_log2(c.tex0.tw)) as f64 * 16.0;
                    let h = (1u64 << tex_log2(c.tex0.th)) as f64 * 16.0;
                    let du = (b.s as f64 - a.s as f64) / a.q as f64 * w;
                    let dv = (b.t as f64 - a.t as f64) / a.q as f64 * h;
                    if du.fract() != 0.0 || dv.fract() != 0.0 || !du.is_finite() || !dv.is_finite()
                    {
                        return 0;
                    }
                    (du as i64, dv as i64)
                };
                if dx != 0 && du.abs() == dx.abs() {
                    f |= F_ANCHOR_U;
                    if (du < 0) != (dx < 0) {
                        f |= F_MIRROR_U;
                    }
                }
                if dy != 0 && dv.abs() == dy.abs() {
                    f |= F_ANCHOR_V;
                    if (dv < 0) != (dy < 0) {
                        f |= F_MIRROR_V;
                    }
                }
            }
            PRIM_TRIANGLE | PRIM_TRIANGLE_STRIP | PRIM_TRIANGLE_FAN if c.attr.fst => {
                let (x0, y0) = (v[0].x as i64, v[0].y as i64);
                let (x1, y1) = (v[1].x as i64 - x0, v[1].y as i64 - y0);
                let (x2, y2) = (v[2].x as i64 - x0, v[2].y as i64 - y0);
                let d = x1 * y2 - x2 * y1;
                if d == 0 {
                    return 0;
                }
                let g = |a0: u32, a1: u32, a2: u32| {
                    let (a1, a2) = (a1 as i64 - a0 as i64, a2 as i64 - a0 as i64);
                    (a1 * y2 - a2 * y1, a2 * x1 - a1 * x2)
                };
                let (ux, uy) = g(v[0].u, v[1].u, v[2].u);
                let (vx, vy) = g(v[0].v, v[1].v, v[2].v);
                if uy == 0 && ux.abs() == d.abs() {
                    f |= F_ANCHOR_U;
                    if ux != d {
                        f |= F_MIRROR_U;
                    }
                }
                if vx == 0 && vy.abs() == d.abs() {
                    f |= F_ANCHOR_V;
                    if vy != d {
                        f |= F_MIRROR_V;
                    }
                }
            }
            _ => {}
        }
        f
    }

    /// True when `p` touches pages the current batch wrote (frame or Z).
    fn writes_hit(&self, p: &Pages) -> bool {
        p.hits(&self.bf) || p.hits(&self.bz)
    }

    fn prim(&mut self, p: &Prim) {
        let _ = self.record(p.kind, p.v.each_ref(), &p.ctx, None);
    }

    /// Unpacks the next quadwords of the open geometry run and records
    /// the primitives they complete.
    fn run_data(&mut self, data: &[[u32; 4]]) {
        let Some(mut run) = self.run.take() else { return };
        if let Some(plan) = run.plan {
            self.triangles(&mut run, plan, data);
        } else {
            for q in data {
                let d = (run.descs >> (4 * run.reg)) as u32 & 15;
                run.reg = if run.reg + 1 == run.nreg { 0 } else { run.reg + 1 };
                let (kind, n, off, ctx) = (run.feed.kind, run.needed, run.off, &run.ctx);
                let known = &mut run.known;
                run.feed.quad(d, q, |vq| {
                    let mut v = *vq;
                    v.iter_mut().take(n).for_each(|v| shift(v, &off));
                    if let Some(i) = self.record(kind, v.each_ref(), ctx, *known) {
                        *known = Some(i);
                    }
                });
            }
        }
        self.run = Some(run);
    }

    /// Whole loops of a run of triangles. A vertex stays where it was put
    /// while the triangles it belongs to are recorded.
    fn triangles(&mut self, run: &mut Run, plan: Plan, data: &[[u32; 4]]) {
        let nreg = run.nreg as usize;
        debug_assert!(data.len() % nreg == 0);
        let (f, at) = (&mut run.feed, &mut run.at);
        for l in data.chunks_exact(nreg) {
            if let Some(q) = l.get(plan.st) { f.quad(DESC_STQ, q, |_| {}); }
            if let Some(q) = l.get(plan.color) { f.quad(DESC_RGBA, q, |_| {}); }
            if let Some(q) = l.get(plan.uv) { f.quad(DESC_UV, q, |_| {}); }
            if let Some(q) = l.get(plan.fog) { f.quad(DESC_FOG, q, |_| {}); }
            let q = &l[nreg - 1];
            let mut v = if plan.fogged { f.vertex(DESC_XYZF2, q) } else { f.vertex(DESC_XYZ2, q) };
            shift(&mut v, &run.off);
            f.vq[at[f.vq_len]] = v;
            if f.vq_len < 2 {
                f.vq_len += 1;
                continue;
            }
            if q[3] >> 15 & 1 == 0 {
                let corners = [&f.vq[at[0]], &f.vq[at[1]], &f.vq[at[2]]];
                if let Some(i) = self.triangle(f.kind, corners, &run.ctx, run.known) {
                    run.known = Some(i);
                }
            }
            match f.kind {
                PRIM_TRIANGLE_STRIP => *at = [at[1], at[2], at[0]],
                PRIM_TRIANGLE_FAN => *at = [at[0], at[2], at[1]],
                _ => f.vq_len = 0,
            }
        }
    }

    /// Records one primitive. `known` carries the context index when the
    /// caller has already resolved it for this context (`None` resolves it
    /// here, after the drops so a dropped primitive registers nothing).
    /// Returns the context index the primitive used, or `None` when it
    /// was dropped.
    fn record(&mut self, kind: u32, verts: [&Vertex; 3], dc: &DrawCtx, known: Option<u32>) -> Option<u32> {
        if matches!(kind, PRIM_TRIANGLE | PRIM_TRIANGLE_STRIP | PRIM_TRIANGLE_FAN) {
            return self.triangle(kind, verts, dc, known);
        }
        let mut v = verts.map(|v| *v);
        self.phases.note(kind, &v, dc);
        // A flat field clear or letterbox bar may end half a pixel
        // before the scissor edge due to the GS field offset. If it
        // covers the last native sample, cover its subpixels as well.
        // Leave interior edges and textured coordinates untouched.
        if kind == PRIM_SPRITE && !dc.attr.tme {
            let sc = &dc.scissor;
            let right = (sc.x1 as i32 + 1) * 16;
            let bottom = (sc.y1 as i32 + 1) * 16;
            let ix = usize::from(v[1].x > v[0].x);
            let iy = usize::from(v[1].y > v[0].y);
            if v[1-ix].x <= sc.x0 as i32 * 16 && (bottom-15..bottom).contains(&v[iy].y) {
                v[iy].y = bottom;
            }
            if v[1-iy].y <= sc.y0 as i32 * 16 && (right-15..right).contains(&v[ix].x) {
                v[ix].x = right;
            }
        }
        let corners = match kind {
            PRIM_POINT => 1,
            PRIM_SPRITE | PRIM_LINE | PRIM_LINE_STRIP => 2,
            _ => 3,
        };
        let b = bounds(&verts[..corners], &dc.scissor, kind == PRIM_SPRITE)?;
        let ctx = match known {
            Some(i) => i,
            None => self.ctx_index(dc),
        };
        self.enter(kind, ctx, dc, &b, (kind == PRIM_SPRITE).then_some(&v));
        let flags = Self::anchors(kind, verts, dc) | if self.steady.native { F_NATIVE_TEX } else { 0 };
        // A sprite is flat as long as its two Q agree (any sample then has
        // that Q); UV coordinates come with Q = 1.
        let lod = match kind {
            _ if !dc.attr.tme => None,
            _ if dc.attr.fst => uniform_lod(&dc.tex1, &[Vertex { q: 1.0, ..Vertex::default() }; 3]),
            PRIM_SPRITE if v[0].q == v[1].q => uniform_lod(&dc.tex1, &[v[0]; 3]),
            _ => None,
        };
        let shrinks = kind == PRIM_SPRITE && self.k > 1 && flags & F_NATIVE_TEX == 0 && Self::shrinks(&v, dc);
        let flags = flags | if shrinks { F_SHRINK } else { 0 };
        let rules = lod.map_or(0, |lod| 8 | (lod as u32) << 16);
        self.put([kind, ctx, flags], v.each_ref(), 0, [rgba_word(verts[2]), rules], b, [v[1].rgba[3]; 2]);
        Some(ctx)
    }

    /// `record` for a triangle. Its setup is that of the software renderer.
    #[inline]
    fn triangle(&mut self, kind: u32, [a, b, c]: [&Vertex; 3], dc: &DrawCtx, known: Option<u32>) -> Option<u32> {
        let provoking = c;
        // Without an area it is dropped before anything is read about its
        // pages.
        let area = edge(a, b, c.x as i64, c.y as i64);
        if area == 0 {
            return None;
        }
        let (b, c) = if area < 0 { (c, b) } else { (b, c) };
        let (v, area) = ([a, b, c], area.abs());
        let near = bounds(&v, &dc.scissor, true)?;
        let ctx = match known {
            Some(i) => i,
            None => self.ctx_index(dc),
        };
        self.enter(kind, ctx, dc, &near, None);
        let native = self.steady.native;
        let mut flags = Self::anchors(kind, v, dc) | if native { F_NATIVE_TEX } else { 0 };
        if self.k > 1 {
            let sloped = a.z != b.z || a.z != c.z;
            // A depth clamped at the edge can occlude a later equal-Z
            // decal. Only flat opaque panels need the native edge fill.
            if sloped || dc.attr.abe { flags |= F_SAMPLE_ONLY; }
            if sloped && native && projected_magnification(dc, v, area, self.k) {
                flags |= F_PROJECTED_MAG;
            }
            // Optional smoothing also applies to nearest-only opaque draws.
            if self.smooth_textures && sloped && native && !dc.attr.abe
                && (!dc.tex0.tcc || !dc.test.ate || dc.test.atst == 1)
            {
                flags |= F_SMOOTH_3D;
            }
            // A non-tiling screen panel with its right edge at S=0 maps
            // [-1,0) to a single image. Keep 1x and perspective draws exact.
            if !sloped && native && !dc.attr.fst && dc.clamp.wms == 0 && dc.tex1.mmag && a.q > 0.0
                && v.iter().all(|p| p.q == a.q && p.s >= -p.q && p.s <= 0.0)
            {
                let right = a.x.max(b.x).max(c.x);
                if v.iter().all(|p| (p.x == right) == (p.s == 0.0)) && v.iter().any(|p| p.s < -0.5 * p.q) {
                    flags |= F_END_U;
                }
            }
        }
        // Bits 0..2 are the edge rules. Bit 4 permits i32 edge setup
        // for both passes. Bit 3 marks a uniform LOD in the upper half.
        let mut rules = top_left(b, c) as u32 | (top_left(c, a) as u32) << 1 | (top_left(a, b) as u32) << 2;
        if narrow_edges(&v, self.k) {
            rules |= 16;
        }
        // UV coordinates come with Q = 1.
        let lod = match () {
            _ if !dc.attr.tme => None,
            _ if dc.attr.fst => uniform_lod(&dc.tex1, &[Vertex { q: 1.0, ..Vertex::default() }; 3]),
            _ => uniform_lod(&dc.tex1, &v),
        };
        if let Some(lod) = lod {
            rules |= 8 | (lod as u32) << 16;
        }
        let alpha = if dc.attr.iip {
            let [x, y, z] = [a.rgba[3], b.rgba[3], c.rgba[3]];
            [x.min(y).min(z), x.max(y).max(z)]
        } else {
            [provoking.rgba[3]; 2]
        };
        self.put([kind, ctx, flags], v, area, [rgba_word(provoking), rules], near, alpha);
        Some(ctx)
    }

    /// Writes the record of a primitive and adds it to the batch.
    #[inline(always)]
    fn put(&mut self, [kind, ctx, flags]: [u32; 3], v: [&Vertex; 3], area: i64, [provoking, rules]: [u32; 2], b: [i32; 4], alpha: [u8; 2]) {
        let head = [ctx, self.clut_slot | self.steady.place, flags];
        let mut w = [0u32; PW];
        w[0] = kind;
        w[1..4].copy_from_slice(&head);
        for (w, x) in w[4..34].chunks_exact_mut(10).zip(v) {
            w.copy_from_slice(&[
                x.x as u32, x.y as u32, x.z, x.f as u32, rgba_word(x),
                x.s.to_bits(), x.t.to_bits(), x.q.to_bits(), x.u, x.v,
            ]);
        }
        w[34] = area as u32;
        w[35] = (area >> 32) as u32;
        w[36] = provoking;
        w[37] = rules;
        // Conservative, scissored bounds in native pixels. The scaled
        // shader rejects uncovered lanes before interpolating attributes.
        w[38] = b[0] as u32 | (b[1] as u32) << 16;
        w[39] = b[2] as u32 | (b[3] as u32) << 16;
        let first = self.batch.len() as u32;
        self.batch.push(((self.prims.len() / PW) as u32, b));
        self.prims.extend_from_slice(&w);
        self.stat_prims += 1;
        let shape = match kind { PRIM_TRIANGLE | PRIM_TRIANGLE_STRIP | PRIM_TRIANGLE_FAN => 3, PRIM_SPRITE => 6, _ => 0 };
        let area = ((b[2] - b[0] + 1) * (b[3] - b[1] + 1)) as u64;
        let alpha = alpha.map(u32::from);
        match self.series.last_mut() {
            Some(s) if s.head == head && s.shape == shape => {
                s.count += 1;
                s.rect = [s.rect[0].min(b[0]), s.rect[1].min(b[1]), s.rect[2].max(b[2]), s.rect[3].max(b[3])];
                s.area += area;
                s.alpha = [s.alpha[0].min(alpha[0]), s.alpha[1].max(alpha[1])];
            }
            _ => self.series.push(Series { first, count: 1, head, shape, rect: b, area, alpha }),
        }
    }

    /// Makes the pages under a primitive part of the batch, which ends before
    /// it where it must. Leaves the place of its texture in `steady`.
    #[inline(always)]
    fn enter(&mut self, kind: u32, ctx: u32, dc: &DrawCtx, b: &[i32; 4], sprite: Option<&[Vertex; 3]>) {
        #[cfg(test)]
        if self.wary { self.steady = Steady::default(); }
        let s = &self.steady;
        if s.ctx != ctx || (s.fans && kind == PRIM_TRIANGLE_FAN) || !s.has(b) {
            self.enter_pages(kind, ctx, dc, b, sprite);
        }
    }

    #[inline(never)]
    fn enter_pages(&mut self, kind: u32, ctx: u32, dc: &DrawCtx, b: &[i32; 4], sprite: Option<&[Vertex; 3]>) {
        let [x0, y0, x1, y1] = b.map(|v| v as u32);
        let pages = |base: u32, psm: u32| {
            let mut out = Pages::default();
            rect_pages(&mut out, base * 32, dc.frame.fbw, psm, x0, y0, x1, y1);
            out
        };
        let fpages = pages(dc.frame.fbp, dc.frame.psm);
        // A test that always passes and writes nothing leaves the depth
        // buffer out of it, whatever else lies at its address. So does one of
        // the alpha that never passes, unless that is what writes depths.
        let never = dc.test.ate && dc.test.atst == 0 && dc.test.afail != 2;
        let deep = dc.test.zte && !(dc.test.ztst == 1 && (dc.zbuf.zmsk || never));
        let zkey = deep.then_some((dc.zbuf.zbp, dc.zbuf.psm));
        let zpages = zkey.map_or(Pages::default(), |(zbp, psm)| pages(zbp, psm));
        let key = FrameKey {
            fbp: dc.frame.fbp,
            fbw: dc.frame.fbw,
            psm: dc.frame.psm,
        };
        // The size of a texture is a power of two. Often the picture in it
        // ends before, and what comes then is where the sprite draws.
        let all = self.last_tex_pages;
        if let Some(v) = sprite && (all.hits(&fpages) || all.hits(&zpages) || self.writes_hit(&all)) {
            self.part = self.reach(ctx, dc, v);
            if let Some(a) = &self.part {
                self.last_tex_pages = Pages::default();
                rect_pages(&mut self.last_tex_pages, a.bp, a.bw, a.psm, a.from[0], a.from[1], a.to[0], a.to[1]);
                self.names.tex = None;
            }
        }
        // A clamped framebuffer distortion mesh samples the image that
        // preceded the mesh. Resolve it once, then draw in tile order.
        // Leave copies, mipmaps, depth writes and wraparound alone.
        let t = &dc.tex0;
        let cl = &dc.clamp;
        let distorted = if self.relaxed && self.k > 1
            && dc.attr.tme && dc.attr.abe && dc.zbuf.zmsk
            && dc.frame.psm == PSMCT32 && t.psm == PSMCT32
            && dc.mip[0] == (dc.frame.fbp * 32, dc.frame.fbw)
            && dc.frame.fbw != 0 && dc.tex1.mxl == 0
            && cl.wms == 2 && cl.wmt == 2 && cl.maxu < 64 * dc.frame.fbw
        {
            let start = dc.frame.fbp * 2048;
            let words = (cl.maxv / 32 + 1) * dc.frame.fbw * 2048;
            (start + words <= 1 << 20).then_some((start, words))
        } else { None };
        let feedback = distorted.filter(|_| kind == PRIM_TRIANGLE_FAN);
        let clash = |r: &Recorder| {
            r.key != Some(key)
                || matches!((r.zkey, zkey), (Some(a), Some(b)) if a != b)
                || r.feedback != feedback
                || (feedback.is_none() && (r.writes_hit(&r.last_tex_pages)
                    || fpages.hits(&r.breads) || zpages.hits(&r.breads)))
                || fpages.hits(&r.bz)
                || zpages.hits(&r.bf)
                || r.names.late.any && (fpages.hits(&r.names.late) || zpages.hits(&r.names.late))
        };
        if !self.batch.is_empty() && clash(self) {
            self.flush_batch();
        }
        let place = self.texture_place(dc, feedback.is_some());
        self.feedback = feedback;
        self.key = Some(key);
        if zkey.is_some() {
            self.zkey = zkey;
        }
        if place >> 24 & 31 == 0 { self.breads.add(&self.last_tex_pages); }
        self.bf.add(&fpages);
        self.bz.add(&zpages);
        // Decided before this primitive's own writes: it samples memory
        // as earlier batches left it (feedback flushes the batch).
        let native = dc.attr.tme && (place >> 31 != 0 || !self.last_tex_pages.hits(&self.hi));
        // A copy in more bits gets the colors a dithered picture stands for.
        // One in 16 bits keeps the pattern: those colors do not fit in.
        let short = |psm: u32| matches!(psm, PSMCT16 | PSMCT16S);
        let soft = dc.attr.tme && place == 0 && short(dc.tex0.psm) && !short(dc.frame.psm)
            && self.k > 1 && self.last_tex_pages.hits(&self.dithered);
        if !short(dc.frame.psm) { self.dithered.remove(&fpages); } else if dc.dthe { self.dithered.add(&fpages); }
        self.dithered.remove(&zpages);
        self.hi.add(&fpages);
        self.hi.add(&zpages);
        if self.scaled_only && self.k > 1 {
            self.drawn.add(&fpages);
            self.drawn.add(&zpages);
            self.columns.lost(&fpages);
            self.columns.lost(&zpages);
        }
        // One more like it would join, unless it reads what this one wrote.
        let joins = feedback.is_none() && !clash(self);
        let s = &mut self.steady;
        if s.over != Some((key, zkey)) {
            s.over = Some((key, zkey));
            s.cells = [0; 64];
        }
        s.put(b);
        (s.ctx, s.fans, s.place, s.native) = (if joins { ctx } else { u32::MAX }, distorted.is_some(), place | if soft { F_DITHERED } else { 0 }, native);
        // The next one may read another part.
        if self.part.take().is_some() {
            self.last_tex_pages = all;
            self.names.tex = None;
            self.steady.ctx = u32::MAX;
        }
    }

    /// The texels a sprite reads, if they are a plain part of its texture.
    fn reach(&self, ctx: u32, dc: &DrawCtx, v: &[Vertex; 3]) -> Option<Area> {
        if !dc.attr.tme || Self::levels(dc) != 1 { return None; }
        let c = &self.ctxs[ctx as usize * CW..][..CW];
        let [x0, y0, x1, y1] = super::canvas::texels(v[..2].iter().map(|v| [v.s.to_bits(), v.t.to_bits(), v.q.to_bits(), v.u, v.v]), c, self.k)?;
        let (bp, bw) = dc.mip[0];
        Some(Area { bp, bw, psm: dc.tex0.psm, from: [x0, y0], to: [x1, y1] })
    }

    fn clut(&mut self, t: &Tex0, tc: &Texclut) {
        let load = ClutLoad {
            psm: t.psm,
            cpsm: t.cpsm,
            csm: t.csm,
            csa: t.csa,
            cbp: t.cbp,
            cbw: tc.cbw,
            cou: tc.cou,
            cov: tc.cov,
        };
        let t8 = matches!(t.psm, PSMT8 | PSMT8H);
        let cpsm = if matches!(t.cpsm, PSMCT16 | PSMCT16S) {
            t.cpsm
        } else {
            PSMCT32
        };
        let mut pg = Pages::default();
        let count = if t8 { 256 } else { 16 };
        let at = if t.csm {
            let x0 = tc.cou * 16;
            Area { bp: t.cbp, bw: tc.cbw, psm: cpsm, from: [x0, tc.cov], to: [x0 + count - 1, tc.cov] }
        } else {
            Area { bp: t.cbp, bw: 1, psm: cpsm, from: [0, 0], to: if t8 { [15, 15] } else { [7, 1] } }
        };
        rect_pages(&mut pg, at.bp, at.bw, at.psm, at.from[0], at.from[1], at.to[0], at.to[1]);
        // Native memory has it, unless it was drawn.
        let native = !pg.hits(&self.drawn) || self.columns.have(&at, &self.drawn.physical_pages());
        // Mostly the colours themselves are known: no need to look at memory,
        // so whatever is written there does not have to wait for it.
        let start = self.stream.len();
        if native && cpsm == PSMCT32 && !t.csm && self.scaled_only && self.k > 1 && self.alphas.palette(t8, t.cbp, &mut self.stream) {
            // Sets of 16 it fills.
            let sets = (0..if t8 { 16 } else { 1 }).map(|i| (t.csa as usize + i) & 15);
            let same = sets.clone().enumerate().all(|(i, s)| self.held[s].as_ref().is_some_and(|h| h[..] == self.stream[start + 16 * i..][..16]));
            if same { return self.stream.truncate(start); }
            for (i, s) in sets.enumerate() {
                let at = start + 16 * i;
                self.held[s] = self.stream[at..][..16].try_into().ok();
                (self.sources[s], self.sources[16 + s]) = (LOWER | at as u32, UPPER | at as u32);
            }
            self.clut_slot += 1;
            self.alphas.load(t8, t.csa, Some(t.cbp));
            self.pre.push(PreOp::Known(self.known.len() as u32));
            let mut to = [self.clut_slot; 33];
            to[1..].copy_from_slice(&self.sources);
            self.known.push(to);
            self.last_load = None;
            return;
        }
        if self.writes_hit(&pg) || !native && pg.hits(&self.names.late) {
            self.flush_batch();
        }
        if !native { self.catch(&pg); }
        let name = match self.names.one(&pg) {
            Some(n) => n,
            None => { self.flush_batch(); 0 }
        };
        let from = name << 8 | u32::from(native) << 16;
        if from & (1 << 16) == 0 { self.consumers.add(&pg); }
        // The same load again, its source unchanged since: same palette.
        if let Some((l, _)) = &self.last_load
            && *l == load
        {
            return;
        }
        let src = self.clut_slot;
        self.clut_slot += 1;
        self.held = Default::default();
        self.sources = std::array::from_fn(|i| self.clut_slot * 512 + 16 * i as u32);
        let known = cpsm == PSMCT32 && !t.csm && native;
        self.alphas.load(t8, t.csa, known.then_some(t.cbp));
        if native { self.pre_native.add(&pg); } else { self.pre_reads.add(&pg); }
        self.pre.push(PreOp::Clut {
            load,
            src,
            dst: self.clut_slot,
            from,
        });
        self.last_load = Some((load, pg));
    }

    fn fork(&mut self, pages: &Pages, to: u32, skip_same: bool) {
        self.steady.ctx = u32::MAX;
        let base = self.stream.len() as u32;
        for p in pages.list() {
            let from = self.names.at[p as usize] as u32;
            if from != to || !skip_same { self.stream.push(p | from << 9 | to << 14); }
            self.names.at[p as usize] = to as u8;
        }
        let n = self.stream.len() as u32 - base;
        self.names.used[to as usize].add(pages);
        self.names.late.add(pages);
        self.names.tex = None;
        if n != 0 {
            let mut p = [0; 16];
            (p[0], p[1]) = (base, n);
            self.pre_native.add(pages);
            self.pre.push(PreOp::Other(Op { kernel: Kernel::Fork, p, groups: n * 32 }));
        }
    }

    /// Whether the texture lies in drawn pages, but only where uploads wrote
    /// since, so that native memory has all of it.
    fn came_anew(&self, c: &DrawCtx) -> bool {
        if !self.scaled_only || self.k == 1 { return false; }
        let mut behind = self.drawn.physical_pages();
        for (b, h) in behind.iter_mut().zip(self.hi.physical_pages()) { *b |= h; }
        // Of a sprite that reads less than it names, only that counts.
        if let Some(a) = &self.part { return self.columns.have(a, &behind); }
        let (t, cl) = (&c.tex0, &c.clamp);
        let levels = Self::levels(c);
        // All texels a wrap mode can reach.
        let span = |mode: u32, size: u32, min: u32, max: u32| match mode {
            2 => Some([min.min(max), max]),
            3 => None,
            _ => Some([0, size - 1]),
        };
        (0..levels).all(|l| {
            let u = span(cl.wms, (1u32 << tex_log2(t.tw) >> l).max(1), cl.minu >> l, cl.maxu >> l);
            let v = span(cl.wmt, (1u32 << tex_log2(t.th) >> l).max(1), cl.minv >> l, cl.maxv >> l);
            let (Some(u), Some(v)) = (u, v) else { return false };
            let (bp, bw) = c.mip[l];
            self.columns.have(&Area { bp, bw, psm: t.psm, from: [u[0], v[0]], to: [u[1], v[1]] }, &behind)
        })
    }

    /// Where the texture of the current context lies: 0 for the sample
    /// planes, else bit 31 for native memory and the copy from bit 24 on.
    fn texture_place(&mut self, dc: &DrawCtx, feedback: bool) -> u32 {
        if !dc.attr.tme { return 0; }
        if feedback {
            let pages = self.last_tex_pages;
            self.consumers.add(&pages);
            self.catch(&pages);
            self.names.noted |= 1 << PLANES;
            self.names.blocks[PLANES].add_pages(&pages);
            return 0;
        }
        if let Some(t) = self.names.tex { return t; }
        let pages = self.last_tex_pages;
        let place = if (pages.hits(&self.drawn) || pages.hits(&self.hi)) && !self.came_anew(dc) {
            self.consumers.add(&pages);
            // Never both drawn and renamed, but for neighbours.
            if pages.hits(&self.names.late) { self.flush_batch(); }
            self.catch(&pages);
            0
        } else {
            let one = match self.names.one(&pages) {
                Some(n) => n,
                // Its pages lie in different copies: together in a new one.
                None => match (1..=NAMES).find(|&n| !self.names.used[n].hits(&pages)) {
                    Some(n) => { self.fork(&pages, n as u32, true); n as u32 }
                    None => { self.flush_batch(); 0 }
                }
            };
            self.names.read[one as usize].add(&pages);
            1 << 31 | one << 24
        };
        self.names.note(if place == 0 { PLANES as u32 } else { place >> 24 & 31 }, dc, self.part.as_ref(), &pages);
        self.names.tex = Some(place);
        place
    }

    /// An upload into the pages `w`, of them the blocks `at`.
    fn upload(&mut self, op: Op, w: &Pages, at: &Area) {
        // Native memory only: what is read in the sample planes stays.
        let only = op.p[12] != 0;
        let late = w.hits(&self.names.late);
        let renamed = !self.batch.is_empty() && (w.hits(&self.breads) || late);
        if !renamed || self.writes_hit(w) || !only && w.hits(&self.hi) || op.p[10] != 0 {
            return self.pre_op(op, &Pages::default(), w, false);
        }
        // Beside every texture the batch reads there.
        if !late && !self.names.blocks[0].hits(at) && (only || !self.names.blocks[PLANES].hits(at)) {
            return self.pre_op(op, &Pages::default(), w, true);
        }
        // In place, when nothing has read these blocks of the copy since.
        let to = self.names.one(w).filter(|&n| n != 0 && !(self.names.read[n as usize].hits(w) && self.names.blocks[n as usize].hits(at)))
            .or_else(|| (1..=NAMES).find(|&n| !self.names.used[n].hits(w)).map(|n| n as u32));
        let Some(to) = to else { return self.pre_op(op, &Pages::default(), w, false) };
        self.fork(w, to, true);
        if let Some((_, lp)) = &self.last_load && w.hits(lp) { self.last_load = None; }
        let mut own = op;
        own.p[11] = to;
        self.pre.push(PreOp::Other(own));
        // The same place filled again: only the last one stays.
        let whole = |o: &Op| o.p[2] == 0 && o.p[3] == o.p[7] * o.p[14];
        if whole(&op) && let Some(i) = self.names.after.iter().rposition(|o| whole(o) && o.p[4..10] == op.p[4..10] && o.p[14] == op.p[14]) {
            if self.names.after[i + 1..].is_empty() { self.names.after.pop(); }
        }
        self.names.after.push(op);
        if only { self.after_native.add(w); } else { self.after_writes.add(w); }
    }

    /// A pre-op that reads `r` and writes `w`; `beside`: but nothing there
    /// that the batch reads.
    fn pre_op(&mut self, op: Op, r: &Pages, w: &Pages, beside: bool) {
        self.steady.ctx = u32::MAX;
        if self.writes_hit(r) || self.writes_hit(w) || !beside && w.hits(&self.breads) || r.hits(&self.names.late) || w.hits(&self.names.late) {
            self.flush_batch();
        }
        if let Some((_, lp)) = &self.last_load
            && w.hits(lp)
        {
            self.last_load = None;
        }
        self.pre_reads.add(r);
        let only = op.kernel == Kernel::Upload && op.p[12] != 0;
        if only { self.pre_native.add(w); } else { self.pre_writes.add(w); }
        self.pre.push(PreOp::Other(op));
    }

    fn copy(&mut self, b: &Bitbltbuf, p: &Trxpos, r: &Trxreg) {
        let (w, h) = (r.rrw, r.rrh);
        if w == 0 || h == 0 {
            return;
        }
        let mut sp = Pages::default();
        let mut dp = Pages::default();
        rect_pages(
            &mut sp,
            b.sbp,
            b.sbw,
            b.spsm,
            p.ssax,
            p.ssay,
            p.ssax + w - 1,
            p.ssay + h - 1,
        );
        rect_pages(
            &mut dp,
            b.dbp,
            b.dbw,
            b.dpsm,
            p.dsax,
            p.dsay,
            p.dsax + w - 1,
            p.dsay + h - 1,
        );
        let serial = sp.hits(&dp) || w > 2048 || h > 2048;
        self.catch(&sp);
        self.catch(&dp);
        self.alphas.forget(&dp);
        self.consumers.add(&sp);
        self.targets.add(&dp);
        // Every sample plane is copied: the destination inherits the
        // source's planes (page granularity).
        if sp.hits(&self.drawn) { self.drawn.add(&dp); }
        if sp.hits(&self.dithered) { self.dithered.add(&dp); } else { self.dithered.remove(&dp); }
        self.columns.lost(&dp);
        if sp.hits(&self.hi) {
            self.hi.add(&dp);
        } else {
            self.hi.remove(&dp);
        }
        let n = w * h;
        let op = Op {
            kernel: Kernel::Copy,
            p: [
                b.sbp,
                b.sbw,
                b.spsm,
                b.dbp,
                b.dbw,
                b.dpsm,
                p.ssax,
                p.ssay,
                p.dsax,
                p.dsay,
                w,
                h,
                p.dir,
                serial as u32,
                0,
                0,
            ],
            groups: if serial { 1 } else { n.div_ceil(64) },
        };
        self.pre_op(op, &sp, &dp, false);
    }

    /// Complete pixels of the transfer in progress become an upload op.
    fn flush_xfer_pixels(&mut self) {
        let Some(mut x) = self.xfer.take() else {
            return;
        };
        self.steady.ctx = u32::MAX;
        let bits = psm_bits(x.psm) as u64;
        let avail = (x.bits / bits).min((x.total() - x.done) as u64) as u32;
        if avail > 0 {
            let base = self.stream.len() as u32;
            let used = x.start as u64 + avail as u64 * bits;
            let nw = used.div_ceil(32) as usize;
            self.stream.extend_from_slice(&x.words[..nw]);
            self.stream.push(0);
            let r0 = x.done / x.w;
            let r1 = (x.done + avail - 1) / x.w;
            let mut wp = Pages::default();
            let (cx0, cx1) = if r0 == r1 {
                (x.done % x.w, (x.done + avail - 1) % x.w)
            } else {
                (0, x.w - 1)
            };
            rect_pages(
                &mut wp,
                x.bp,
                x.bw,
                x.psm,
                x.sx + cx0,
                x.sy + r0,
                x.sx + cx1,
                x.sy + r1,
            );
            let serial = x.w > 2048 || x.h > 2048;
            let whole = avail == x.total() && x.start == 0;
            // Into pages drawn on before.
            let area = Area { bp: x.bp, bw: x.bw, psm: x.psm, from: [x.sx, x.sy + r0], to: [x.sx + x.w - 1, x.sy + r1] };
            let anew = wp.hits(&self.drawn) && !serial && x.done % x.w == 0 && avail % x.w == 0;
            let only = anew && self.defer_uploads && self.scaled_only && self.k > 1 && Columns::whole(&area);
            self.alphas.upload(x.bp, x.bw, x.psm, x.sx, x.sy, x.w, x.h, whole.then_some(&x.words[..]));
            let op = Op {
                kernel: Kernel::Upload,
                p: [
                    base,
                    x.start,
                    x.done,
                    avail,
                    x.bp,
                    x.bw,
                    x.psm,
                    x.w,
                    x.sx,
                    x.sy,
                    serial as u32,
                    0,
                    only as u32,
                    0,
                    x.h,
                    0,
                ],
                groups: if serial { 1 } else { avail.div_ceil(64) },
            };
            self.upload(op, &wp, &Area { bp: x.bp, bw: x.bw, psm: x.psm, from: [x.sx + cx0, x.sy + r0], to: [x.sx + cx1, x.sy + r1] });
            self.hi.remove(&wp);
            self.dithered.remove(&wp);
            if anew {
                self.columns.uploaded(&area, only);
                self.names.tex = None;
            }
            if self.defer_uploads && self.scaled_only && self.k >= 3 && replaced_words(&op.p).is_some() {
                // An old render target is now a fully native texture again.
                self.drawn.remove(&wp);
                self.names.tex = None;
            }
            // Drop the consumed words.
            let drop = (used / 32) as usize;
            x.words.drain(..drop);
            x.start = (used % 32) as u32;
            x.bits -= avail as u64 * bits;
            x.done += avail;
        }
        if x.done < x.total() {
            self.xfer = Some(x);
        }
    }

    /// Emits the batch's pre-ops and its draw.
    fn flush_batch(&mut self) {
        if self.canvas.on {
            let (reads, writes) = (self.pre_reads, self.pre_writes);
            if self.moves_meet(&self.pre_native) { self.resolve(); }
            self.settle(Some(&reads));
            self.leave(&writes);
        }
        self.pre_reads = Pages::default();
        // Palettes out of memory go straight into the stream, one after the
        // other in one operation, before the next one of another kind. Known
        // ones do not depend on each other and wait for the next that does.
        let mut base = self.stream.len();
        let mut known: Vec<u32> = Vec::new();
        let flush = |ops: &mut Vec<Op>, start: usize, end: usize| {
            if end == start { return; }
            let mut p = [0;16];
            p[0] = start as u32;
            p[1] = ((end-start)/8) as u32;
            ops.push(Op { kernel: Kernel::Clut, p, groups: 1 });
        };
        let build = |ops: &mut Vec<Op>, stream: &mut Vec<u32>, known: &mut Vec<u32>| {
            if known.is_empty() { return; }
            let mut p = [0; 16];
            (p[0], p[1], p[2]) = (stream.len() as u32, known.len() as u32, 1);
            for &i in known.iter() { stream.extend_from_slice(&self.known[i as usize]); }
            known.clear();
            ops.push(Op { kernel: Kernel::Clut, p, groups: p[1] });
        };
        for op in self.pre.drain(..) {
            match op {
                PreOp::Known(i) => {
                    flush(&mut self.ops, base, self.stream.len());
                    base = self.stream.len();
                    known.push(i);
                }
                PreOp::Clut { load: l, src, dst, from } => {
                    if !known.is_empty() {
                        build(&mut self.ops, &mut self.stream, &mut known);
                        base = self.stream.len();
                    }
                    self.stream.extend_from_slice(&[
                        src,
                        dst,
                        l.psm | from,
                        l.cpsm,
                        l.csm as u32,
                        l.csa,
                        l.cbp,
                        l.cbw | l.cou << 8 | l.cov << 16,
                    ]);
                }
                PreOp::Other(o) => {
                    flush(&mut self.ops,base,self.stream.len());
                    base = self.stream.len();
                    self.ops.push(o);
                }
            }
        }
        flush(&mut self.ops,base,self.stream.len());
        build(&mut self.ops, &mut self.stream, &mut known);
        if !self.batch.is_empty() {
            self.targets.add(&self.bf);
            self.targets.add(&self.bz);
            self.bin();
        }
        if let Some((_, lp)) = &self.last_load
            && self.writes_hit(lp)
        {
            self.last_load = None;
        }
        self.batch.clear();
        self.series.clear();
        self.steady = Steady::default();
        self.names.clear();
        self.pre.extend(self.names.after.drain(..).map(PreOp::Other));
        self.pre_writes = std::mem::take(&mut self.after_writes);
        self.pre_native = std::mem::take(&mut self.after_native);
        self.key = None;
        self.feedback = None;
        self.zkey = None;
        self.breads = Pages::default();
        self.bf = Pages::default();
        self.bz = Pages::default();
    }

    /// Raster order is observable for GS blending and depth. Only submit
    /// disjoint primitives together. Input winding has been normalized
    /// and the half-open top-left rule makes edge contact safe.
    fn independent_triangles(&self) -> bool {
        if self.k != 4 || self.batch.len() > 32 { return false; }
        let word = |i: u32| &self.prims[i as usize * PW..][..PW];
        let outside = |s: &[u32], t: &[u32]| {
            let at = |w: &[u32], i: usize| (w[4+10*i] as i32 as i64, w[5+10*i] as i32 as i64);
            (0..3).any(|i| {
                let (x,y) = at(s,i);
                let (u,v) = at(s,(i+1)%3);
                (0..3).all(|j| {
                    let (a,b) = at(t,j);
                    (u-x)*(b-y) <= (v-y)*(a-x)
                })
            })
        };
        for (n,&(i,b)) in self.batch.iter().enumerate() {
            let p = word(i);
            if !(3..=5).contains(&p[0]) || b[2] >= 512 || b[3] >= 512
                || i != self.batch[0].0 + n as u32
                || [4,5,14,15,24,25].iter().any(|&a| p[a] >= 8192) { return false; }
            for &(j,c) in &self.batch[..n] {
                if c[2] < b[0] || b[2] < c[0] || c[3] < b[1] || b[3] < c[1] { continue; }
                if !outside(p,word(j)) && !outside(word(j),p) { return false; }
            }
        }
        true
    }

    /// Bins the batch into 8 x 8 tiles; one draw op per resolution.
    fn bin(&mut self) {
        self.stat_batches += 1;
        self.catch_up();
        if self.canvas.on {
            if self.feedback.is_none() { return self.paint(); }
            let (reads, frame, depth) = (self.breads, self.bf, self.bz);
            self.settle(Some(&reads));
            self.leave(&frame);
            self.leave(&depth);
        }
        self.bin_kernels();
    }

    /// The batch with the kernels.
    pub(super) fn bin_kernels(&mut self) {
        // Resolve wide fills and channel moves before expanding them into
        // tiles. Keep the original primitive order across every boundary.
        if self.triangle_pass && self.scaled_only && self.relaxed && self.k >= 3
            && self.strips && self.feedback.is_none() {
            let mut used = 0;
            while let Some((n, op)) = super::surfaces::solid(self, &self.batch[used..]) {
                self.ops.push(op);
                used += n;
                if used == self.batch.len() { return; }
            }
            self.batch.drain(..used);
            if self.batch.len() <= 64 && self.batch.iter().all(|&(i, _)| {
                let p = &self.prims[i as usize * PW..];
                p[0] == PRIM_SPRITE && super::surfaces::channel(p, &self.ctxs[p[1] as usize * CW..], self.k).is_some()
            }) {
                for &(i, _) in &self.batch {
                    let p = &self.prims[i as usize * PW..];
                    let op = super::surfaces::channel(p, &self.ctxs[p[1] as usize * CW..], self.k).unwrap();
                    super::surfaces::append_channel(&mut self.ops, op);
                }
                return;
            }
        }

        // A screen pass can end with unrelated HUD sprites or an additive
        // overlay. Keep their order, but don't force the preceding mesh
        // through a general per-sample interpreter just for that tail.
        if self.layers && self.decode && self.triangle_pass && self.scaled_only
            && self.relaxed && self.k >= 3 && self.feedback.is_none() && self.batch.len() >= 32 {
            let prefix = self.batch.iter().take_while(|&&(i, _)| {
                let p = &self.prims[i as usize * PW..];
                let c = &self.ctxs[p[1] as usize * CW..];
                (3..=5).contains(&p[0]) && matches!(p[3], 128 | 144)
                    && c[0] & 4 == 0 && c[38] == 0 && c[41] == 0x31
                    && c[34] & 0x50000 == 0x50000
            }).count();
            if prefix >= 16 && prefix < self.batch.len() {
                let tail = self.batch.split_off(prefix);
                self.bin_tiles();
                self.batch.clear();
                self.batch.extend(tail);
            }
        }
        self.bin_tiles();
    }

    fn bin_tiles(&mut self) {
        let ts = TILES_SIDE;
        let tile_rect = |b: &[i32; 4]| (b[0] / TILE, b[1] / TILE, b[2] / TILE, b[3] / TILE);
        // A shared tile rectangle needs only one ordered list. The GPU
        // derives (x,y) from the workgroup index for both resolutions.
        // Let the shader's native bounds test handle small differences
        // between overlapping rectangles. Keep sparse lists on the CPU
        // when this would add more than one eighth extra tile visits.
        let mut rect = tile_rect(&self.batch[0].1);
        let mut visits = 0u64;
        for (_, b) in &self.batch {
            let (x,y,r,d) = tile_rect(b);
            visits += ((r-x+1)*(d-y+1)) as u64;
            rect = (rect.0.min(x),rect.1.min(y),rect.2.max(r),rect.3.max(d));
        }
        if self.feedback.is_none() && self.triangle_pass && visits >= 512 && self.independent_triangles() {
            for k in [1, self.k] {
                if k == 1 && self.scaled_only { continue; }
                let mut p = [0;16];
                p[0] = self.batch[0].0;
                p[1] = k;
                self.ops.push(Op { kernel: Kernel::Triangles, p, groups: self.batch.len() as u32 });
            }
            return;
        }
        let area = ((rect.2-rect.0+1)*(rect.3-rect.1+1)) as u64;
        if area * self.batch.len() as u64 <= visits + visits / 8 {
            let (x,y,right,bottom)=rect;
            let width=(right-x+1) as u32;
            let ntiles=width*(bottom-y+1) as u32;
            let base=self.stream.len() as u32;
            self.stream.extend(self.batch.iter().map(|(idx,_)| *idx));
            self.draw_tiles(base,ntiles,width,x as u32 | ((y as u32)<<16),self.batch.len() as u32);
            return;
        }
        // Clip large triangles before duplicating their tile lists at
        // higher scales. Store each inclusive row once for the fill pass.
        self.spans.clear();
        for &(idx, b) in &self.batch {
            let (tx0, ty0, tx1, ty1) = tile_rect(&b);
            let p = &self.prims[idx as usize * PW..];
            let edges = (tx1-tx0 >= 2 && ty1 > ty0 && (3..=5).contains(&p[0]))
                .then(|| tile_edges(p));
            for ty in ty0..=ty1 {
                let (lo, hi) = match &edges {
                    Some(e) => tile_span(e, ty, tx0, tx1),
                    None => (tx0, tx1),
                };
                if lo > hi { continue; }
                let row = ty as usize * ts;
                let (start, end) = (row + lo as usize, row + hi as usize);
                // The GS grid is 256 x 256 tiles.
                let row = ty * TILE;
                self.spans.push((idx, start as u16, end as u16, [b[0], (b[1] - row).max(0), b[2], (b[3] - row).min(TILE - 1)]));
                for t in start..=end {
                    if self.count[t] == 0 {
                        self.touched.push(t as u32);
                    }
                    self.count[t] += 1;
                }
            }
        }
        if self.touched.is_empty() { return; }
        let ntiles = self.touched.len() as u32;
        let tiles_base = self.stream.len() as u32;
        let mut list = tiles_base + ntiles * 3;
        for &t in &self.touched {
            let t = t as usize;
            let (tx, ty) = (t % ts, t / ts);
            self.stream
                .extend_from_slice(&[tx as u32 | (ty as u32) << 16, list, self.count[t]]);
            self.fill[t] = list;
            list += self.count[t];
        }
        self.stream.resize(list as usize, 0);
        for &(idx, start, end, b) in &self.spans {
            // The primitive's bounds within the tile go into its entry: most
            // of a scaled group's list is told off by them alone.
            debug_assert!(idx < 1 << 20);
            let entry = idx | (b[1] as u32) << 23 | (b[3] as u32) << 29;
            for t in start as usize..=end as usize {
                let left = (t % ts) as i32 * TILE;
                let (l, r) = ((b[0] - left).max(0) as u32, (b[2] - left).min(TILE - 1) as u32);
                self.stream[self.fill[t] as usize] = entry | l << 20 | r << 26;
                self.fill[t] += 1;
            }
        }
        for &t in &self.touched {
            self.count[t as usize] = 0;
        }
        self.touched.clear();
        self.draw_tiles(tiles_base,ntiles,0,0,0);
    }

    fn draw_tiles(&mut self, tiles_base:u32, ntiles:u32, width:u32, origin:u32, count:u32) {
        // Fixed UV rectangles have no perspective interpolation. Bound
        // both products before selecting the narrow shader, including
        // the extra native sample used by anchored texture copies.
        let kernel = if self.batch.iter().all(|&(i,_)| {
            let p = &self.prims[i as usize * PW..];
            if p[0] != 6 { return false; }
            let flags = self.ctxs[p[1] as usize * CW];
            flags & 2 == 0 || (flags & 16 != 0 && (0..2).all(|a| {
                let extent = (p[4+a] as i32).abs_diff(p[14+a] as i32) as u64;
                let uv = p[12+a].abs_diff(p[22+a]) as u64;
                (extent * self.k as u64 + 16) * uv <= i32::MAX as u64
            }))
        }) { Kernel::Rect } else { Kernel::Draw };
        // Large primitives cover most pixels of a tile at once, small ones
        // only a few: each kind has its own way through the lists.
        let covered: u64 = self.batch.iter()
            .map(|(_, b)| ((b[2] - b[0] + 1) * (b[3] - b[1] + 1)) as u64).sum();
        let broad = covered >= BROAD_AREA * self.batch.len() as u64;
        let kernel = if kernel == Kernel::Draw && broad { Kernel::Broad } else { kernel };
        let (base, words) = self.feedback.filter(|_| self.batch.len() > 1).unwrap_or_default();
        // Dense alpha clouds with no Z or alpha writes: resolve the
        // lighting delta at native density, retaining the background
        // of each high-resolution sample. Never reduce geometry detail.
        let scaled_only = self.scaled_only && self.k > 1;
        let cloud = self.relaxed && words == 0 && self.k >= 3 && self.batch.len() >= 256
            && self.batch.iter().all(|&(i, _)| {
                let w = &self.prims[i as usize * PW..];
                let c = &self.ctxs[w[1] as usize * CW..];
                // Fixed UV, alpha blended, 4-bit indexed particles only.
                // A forced alpha failure with FB_ONLY also masks depth.
                let no_depth = c[42] != 0 || c[34] & 0x300f == 0x1001;
                w[0] == PRIM_TRIANGLE_STRIP && w[3] & F_NATIVE_TEX != 0
                    && c[0] & 0x1a == 0x1a && c[3] == PSMT4 && c[33] & 255 == 0x44
                    && c[38] == PSMCT32 && c[39] == 0xff00_0000 && no_depth
            });
        let planes = if cloud { self.k * self.k } else { 0 };
        let kernel = if cloud || words != 0 { Kernel::Effect } else { kernel };
        let mut op = |k: u32, pass: u32, groups: u32| self.ops.push(Op {
            kernel,
            p: [tiles_base, k, pass, ntiles, width, origin, count, base, words, planes, 0, 0, 0, 0, 0, 0],
            groups,
        });
        let kk = self.k * self.k;
        if self.k == 1 || cloud {
            // One group per native tile. In scaled-only mode select the
            // scaled pipeline and use its first sample as the reference.
            op(if scaled_only { self.k } else { 1 }, PASS_NATIVE, ntiles);
        } else if kernel == Kernel::Effect {
            // Each resolution reads its own copy of the picture before it.
            if !scaled_only { op(1, PASS_NATIVE, ntiles); }
            op(self.k, PASS_SCALED, ntiles * kk);
        } else if scaled_only {
            op(self.k, PASS_SCALED, ntiles * kk);
            if self.triangle_pass && self.relaxed && self.k>=3 {
                let first=self.batch[0].0;
                let n=self.batch.len() as u32;
                if matches!(kernel, Kernel::Draw | Kernel::Broad) && width == 0 && self.layers
                    && (n >= 128 || ntiles >= 256) && self.batch.last().unwrap().0-first+1 == n {
                    let layer = kernel == Kernel::Draw && n >= 1024 && n >= ntiles;
                    super::surfaces::plan(self, first, n, self.k, layer);
                } else if kernel==Kernel::Rect && width!=0 && n==1 && self.strips {
                    let p=&self.prims[first as usize*PW..];
                    let c=&self.ctxs[p[1] as usize*CW..];
                    let alpha = super::surfaces::alpha_map(p, c);
                    if alpha || super::surfaces::rgb(p, c) {
                        let w = (p[14] - p[4]) / 16;
                        let h = (p[15] - p[5]) / 16;
                        let op = self.ops.last_mut().unwrap();
                        op.p[0] = first;
                        op.p[3] = w * h;
                        op.p[4] = w;
                        op.p[5] = h;
                        if !alpha { op.p[6] = p[22] - p[12]; }
                        op.p[15] = if alpha { super::surfaces::ALPHA } else { super::surfaces::RGB };
                        op.groups = (w * h * kk).div_ceil(64);
                    } else if c[0]==18 && matches!(c[3],2|0x32) && c[7]==1 && c[6]==1
                        && c[17]==0 && c[18]==0 && c[19]==0 && c[38]==2
                        && c[34]==0x30000 && c[42]==1 && c[54]==0 && c[51]==0
                        && p[3]&15==3 && p[3]&16==0 {
                        self.ops.last_mut().unwrap().p[15]=super::surfaces::STRIP;
                    }
                }
            }
        } else {
            // The two resolutions live in different buffers. In one
            // dispatch the GPU works on both at once, without a barrier.
            op(self.k, PASS_BOTH, ntiles * (1 + kk));
        }
    }
}

#[test]
fn native_upload_promotes_only_when_a_consumer_needs_samples() {
    let mut r = Recorder::new();
    r.scaled_only = true;
    r.defer_uploads = true;
    r.begin(8);
    let mut p = [0;16];
    p[3..8].copy_from_slice(&[4096, 32, 2, PSMCT32, 128]);
    p[14] = 32;
    let upload = Op { kernel: Kernel::Upload, p, groups: 64 };
    r.ops.push(upload);
    let pages = r.residency();
    assert_eq!(r.ops[0].p[12], 1);
    assert!(r.promote(pages).is_empty());
    r.begin(8);
    r.consumers.set(3, 7);
    let pages = r.residency();
    assert!(r.promote(pages).is_empty());
    // A render target touching one byte requires all lanes to be valid.
    r.targets.set(1, 2);
    r.ops.push(upload);
    let pages = r.residency();
    assert_eq!(r.ops[0].p[12], 0);
    let ranges = r.promote(pages);
    assert_eq!(ranges.len(), 1);
    assert_eq!(&ranges[0].1[..2], &[2048, 2048]);
    assert_eq!(ranges[0].2, 2048);
    assert!(r.promote(pages).is_empty());
    let rest = r.promote(Pages::full());
    assert_eq!(&rest[0].1[..2], &[4096, 2048]);
    assert!(!r.deferred_pages());
}

#[test]
fn texture_footprint_tracks_context_and_submit_boundaries() {
    let mut r = Recorder::new();
    let mut ctx = DrawCtx::default();
    ctx.attr.tme = true;
    ctx.tex0.tw = 8;
    ctx.tex0.th = 7;
    ctx.tex1.mmin = 2;
    ctx.tex1.mxl = 1;
    ctx.mip[0] = (32, 4);
    ctx.mip[1] = (96 * 32, 2);
    r.begin(1);
    assert_eq!(r.ctx_index(&ctx), 0);
    assert_eq!(r.ctx_index(&ctx), 0);
    let mut mip = Pages::default();
    mip.set(96, 7);
    assert!(r.last_tex_pages.hits(&mip));
    ctx.mip[1].0 = 120 * 32;
    assert_eq!(r.ctx_index(&ctx), 1);
    assert!(!r.last_tex_pages.hits(&mip));
    assert_eq!(r.last_tex_pages, Recorder::tex_pages(&ctx));
    r.end();
    r.begin(4);
    ctx.attr.tme = false;
    assert_eq!(r.ctx_index(&ctx), 0);
    assert_eq!(r.last_tex_pages, Pages::default());
}

#[test]
fn triangle_tile_spans_keep_every_native_and_scaled_sample() {
    // Includes both slopes, offscreen endpoints, and an edge through
    // the origin. Test boundary ties as covered on both sides.
    for points in [
        [(0,0), (1024,0), (0,1024)],
        [(-105,-36), (1106,955), (995,936)],
        [(768,-40), (919,801), (-102,718)],
        [(-10,710), (960,-5), (1280,2)],
        [(1300,270), (1790,620), (1320,867)],
    ] {
        let mut p = [0; PW];
        for (i, &(x,y)) in points.iter().enumerate() {
            p[4+10*i] = x as u32;
            p[5+10*i] = y as u32;
        }
        let edges = tile_edges(&p);
        let mut rejected = 0;
        for row in 0..8 {
            let (lo, hi) = tile_span(&edges, row, 0, 7);
            for col in 0..8 {
                if (lo..=hi).contains(&col) { continue; }
                rejected += 1;
                for k in 1..=8 {
                    for y in row*8*k..(row+1)*8*k {
                        for x in col*8*k..(col+1)*8*k {
                            assert!((0..3).any(|i| {
                                let (a,b) = points[i];
                                let (c,d) = points[(i+1)%3];
                                (c-a)*(16*y-b*k) < (d-b)*(16*x-a*k)
                            }), "{points:?} at {x},{y} scale {k}");
                        }
                    }
                }
            }
        }
        assert!(rejected > 0);
    }
}

#[test]
fn rect_pages_shifts_match_the_page_size_reference() {
    // Reference: the documented page sizes, dividing coordinates.
    fn reference(bp: u32, bw: u32, psm: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> [u64; 8] {
        let (pw, ph, sh): (u32, u32, u32) = match psm {
            PSMCT16 | PSMCT16S | PSMZ16 | PSMZ16S => (64, 64, 0),
            PSMT8 => (128, 64, 1),
            PSMT4 => (128, 128, 1),
            _ => (64, 32, 0),
        };
        if x1 >= 2048 || y1 >= 2048 || x0 > x1 || y0 > y1 {
            return if x0 <= x1 && y0 <= y1 { [!0; 8] } else { [0; 8] };
        }
        let mut w = [0u64; 8];
        let mut set = |p: u32| {
            let p = p & 511;
            w[(p >> 6) as usize] |= 1 << (p & 63);
        };
        let ppr = (bw >> sh).max(1);
        let base = bp / 32;
        let spill = bp % 32 != 0;
        for py in (y0 / ph)..=(y1 / ph) {
            for px in (x0 / pw)..=(x1 / pw) {
                let p = base + py * ppr + px;
                set(p);
                if spill {
                    set(p + 1);
                }
            }
        }
        w
    }
    let psms = [
        PSMCT32, PSMCT24, PSMZ32, PSMCT16, PSMCT16S, PSMZ16, PSMZ16S, PSMT8, PSMT4, PSMT4HL, 0x3F,
    ];
    let rects = [
        (0u32, 0u32, 0u32, 0u32),
        (0, 0, 63, 31),
        (63, 31, 64, 32),
        (10, 20, 300, 280),
        (0, 0, 639, 447),
        (2047, 2047, 2047, 2047),
        (0, 0, 2047, 2047),
        (100, 100, 2048, 100),
        (200, 50, 100, 60),
    ];
    for &psm in &psms {
        for &bw in &[0u32, 1, 4, 10, 16, 32] {
            for &bp in &[0u32, 5, 32, 8192 + 31, 400 * 32, 0x1FFE0, 0x1FFE5] {
                for &(x0, y0, x1, y1) in &rects {
                    let mut pg = Pages::default();
                    rect_pages(&mut pg, bp, bw, psm, x0, y0, x1, y1);
                    let want = reference(bp, bw, psm, x0, y0, x1, y1);
                    // A wrapping rectangle stands for every page and part.
                    let parts = match psm { _ if x1 >= 2048 || y1 >= 2048 => 7, PSMCT24 => 1, PSMT4HL => 2, _ => 7 };
                    for part in 0..3 {
                        assert_eq!(
                            pg.w[part * 8..part * 8 + 8], if parts >> part & 1 != 0 { want } else { [0; 8] },
                            "psm {psm:#x} part {part} bp {bp} bw {bw} rect {x0},{y0}..={x1},{y1}"
                        );
                    }
                    assert_eq!(pg.hits(&Pages::full()), want != [0; 8]);
                }
            }
        }
    }
}

#[test]
fn pages_skip_empty_sets_and_compare_by_bits() {
    let mut a = Pages::default();
    let full = Pages::full();
    assert!(!a.hits(&Pages::default()) && !a.hits(&full));
    let mut b = Pages::default();
    b.set(10, 7);
    assert!(!a.hits(&b));
    a.add(&b);
    assert!(a.hits(&b) && a.hits(&full));
    let mut m = Pages::default();
    m.set(400, 7);
    a.add(&m);
    assert!(a.hits(&m));
    a.remove(&m);
    assert_eq!(a, b);
    a.remove(&b);
    assert_eq!(a, Pages::default());
    assert!(!a.hits(&full), "a cleared set never reports a hit");
    let mut c = full;
    c.remove(&full);
    assert_eq!(c, Pages::default());
    c.set(511, 7);
    assert!(c.hits(&full));
    let mut d = Pages::default();
    d.set(511, 7);
    assert_eq!(c, d);
    let mut e = Pages::default();
    e.set(1, 7);
    assert!(!c.hits(&e) && !e.hits(&c));
}

#[test]
fn particle_resolve_requires_dense_native_rgb_only_strips() {
    let mut c = DrawCtx::default();
    c.attr.tme = true;
    c.attr.fst = true;
    c.attr.abe = true;
    c.alpha.b = 1;
    c.alpha.d = 1;
    c.tex0.psm = PSMT4;
    c.tex0.tw = 6;
    c.tex0.th = 6;
    c.tex0.tbp0 = 320;
    c.mip[0] = (320, 2);
    c.scissor = Scissor { x0: 0, x1: 63, y0: 0, y1: 31 };
    c.frame.fbw = 1;
    c.frame.fbmsk = 0xff00_0000;
    c.zbuf.zmsk = true;
    let resolves = |ctx, count, scale, relaxed| {
        let v = |x, y| Vertex { x, y, ..Vertex::default() };
        let prim = GsEvent::Prim(Prim {
            kind: PRIM_TRIANGLE_STRIP, nv: 3, ctx,
            v: [v(0, 0), v(16 * 32, 0), v(0, 16 * 32)],
        });
        let mut r = Recorder::new();
        r.relaxed = relaxed;
        // This pass belongs to the picture drawn beside native memory.
        r.scaled_only = false;
        r.begin(scale);
        for _ in 0..count {
            r.event(&prim);
        }
        r.end();
        r.ops.iter().any(|op| op.kernel == Kernel::Effect && op.p[9] == scale * scale)
    };
    assert!(resolves(c, 256, 4, true));
    assert!(!resolves(c, 255, 4, true));
    assert!(!resolves(c, 256, 2, true));
    assert!(!resolves(c, 256, 4, false));
    c.zbuf.zmsk = false;
    assert!(!resolves(c, 256, 4, true));
    c.test.ate = true;
    c.test.afail = 1;
    assert!(resolves(c, 256, 4, true));
    c.frame.fbmsk = 0;
    assert!(!resolves(c, 256, 4, true));
}

#[test]
fn z_buffer_writes_still_split_a_textured_batch() {
    // A textured primitive that samples a page the batch wrote as Z must
    // start a new batch: the write set is the frame and Z page sets.
    let make_ctx = |tme: bool, zte: bool, tbp0: u32, zbp: u32| {
        let mut c = DrawCtx::default();
        c.attr.tme = tme;
        c.tex0.psm = PSMCT32;
        c.tex0.tw = 6;
        c.tex0.th = 6;
        c.tex1.mmag = true;
        // TBP0 counts 256-byte units: 32 of them make a page.
        c.tex0.tbp0 = tbp0 * 32;
        c.mip[0] = (tbp0 * 32, 1);
        c.scissor = Scissor { x0: 0, x1: 63, y0: 0, y1: 31 };
        c.frame = Frame { fbp: 0, fbw: 10, psm: PSMCT32, fbmsk: 0 };
        c.zbuf = Zbuf { zbp, psm: 0x30, zmsk: false };
        c.test.zte = zte;
        c
    };
    let tri = |ctx: DrawCtx| {
        let v = |x: i32, y: i32| Vertex { x, y, ..Vertex::default() };
        Prim { kind: PRIM_TRIANGLE, v: [v(0, 0), v(16 * 32, 0), v(0, 16 * 32)], nv: 3, ctx }
    };
    let mut r = Recorder::new();
    r.begin(1);
    // Writes frame page 0 and Z page 100.
    r.event(&GsEvent::Prim(tri(make_ctx(false, true, 0, 100))));
    assert_eq!(r.stat_prims, 1);
    // Samples texture pages 100 / 101 (no frame overlap with the Z write:
    // the texture read alone forces the split).
    r.event(&GsEvent::Prim(tri(make_ctx(true, false, 100, 0))));
    r.end();
    assert_eq!(r.stat_prims, 2);
    assert_eq!(r.stat_batches, 2);
}

#[test]
fn degenerate_and_culled_primitives_leave_the_batch_untouched() {
    let mut c = DrawCtx::default();
    c.scissor = Scissor { x0: 0, x1: 639, y0: 0, y1: 447 };
    c.frame = Frame { fbp: 0, fbw: 10, psm: PSMCT32, fbmsk: 0 };
    let v = |x: i32, y: i32| Vertex { x, y, ..Vertex::default() };
    let tri = |pts: [Vertex; 3]| Prim { kind: PRIM_TRIANGLE, v: pts, nv: 3, ctx: c };
    let a = tri([v(0, 0), v(1600, 0), v(0, 1600)]);
    let b = tri([v(800, 800), v(2400, 800), v(800, 2400)]);
    let flat = tri([v(100, 100), v(200, 200), v(300, 300)]);
    let away = tri([v(-64000, -64000), v(-60000, -64000), v(-64000, -60000)]);
    let run = |dead: bool| {
        let mut r = Recorder::new();
        r.begin(1);
        r.event(&GsEvent::Prim(a));
        if dead {
            r.event(&GsEvent::Prim(flat));
            r.event(&GsEvent::Prim(away));
        }
        r.event(&GsEvent::Prim(b));
        r.end();
        assert_eq!((r.stat_prims, r.stat_batches), (2, 1));
        (r.prims, r.ctxs, r.stream, format!("{:?}", r.ops))
    };
    assert_eq!(run(true), run(false));
}

#[test]
fn a_run_records_the_same_as_its_single_primitives() {
    for k in [1, 4] {
        let mut gs = Gs::new();
        gs.write_reg(SCISSOR_1, 639 << 16 | 447 << 48);
        gs.write_reg(FRAME_1, 10 << 16);
        gs.write_reg(ZBUF_1, 150 | 1 << 24);
        gs.write_reg(TEST_1, 1 << 16 | 2 << 17);
        gs.write_reg(TEX0_1, 400 * 32 | 4 << 14 | 7 << 26 | 7 << 30 | 1 << 34);
        gs.write_reg(TEX1_1, 1 << 5 | 1 << 6);
        gs.write_reg(XYOFFSET_1, 16 | 32 << 32);
        gs.write_reg(PRIM, PRIM_TRIANGLE_STRIP as u64 | 1 << 3 | 1 << 4 | 1 << 8);
        gs.local_draw = false;
        gs.events = Some(Vec::new());
        // Quadwords of nine ST, RGBAQ, XYZF2 records with one ADC kick.
        let data: Vec<[u32; 4]> = (0..9u32).flat_map(|n| [
            [(0.25 * n as f32).to_bits(), 0.5f32.to_bits(), 1.0f32.to_bits(), 0],
            [0x10 + n, 0x20, 0x30, 0x80],
            [0x1000 + 200 * n - 400 * (n & 1), 0x1000 + 150 * n, (10 + n) << 4, 0x40 << 4 | u32::from(n == 5) << 15],
        ]).collect();
        let (used, _) = crate::gs::run::take(&mut gs, 0x412, 3, 0, &data).unwrap();
        assert_eq!(used, data.len());
        let run = gs.events.take().unwrap();
        let single = crate::gs::run::expand(&run);
        let mut a = Recorder::new();
        a.begin(k);
        run.iter().for_each(|e| a.event(e));
        a.end();
        let mut b = Recorder::new();
        b.begin(k);
        single.iter().for_each(|e| b.event(e));
        b.end();
        assert_eq!((single.len(), a.stat_prims), (6, 6));
        assert_eq!((a.stat_batches, a.stat_prims), (b.stat_batches, b.stat_prims));
        assert_eq!(a.prims, b.prims);
        assert_eq!(a.ctxs, b.ctxs);
        assert_eq!(a.stream, b.stream);
        assert_eq!(format!("{:?}", a.ops), format!("{:?}", b.ops));
    }
}

/// Final Fantasy X keeps its textures in the upper byte of its 24-bit
/// frame and Z buffers. They neither split the batch nor count as drawn at
/// k x, and uploading them leaves the picture below what it was.
#[test]
fn upper_byte_textures_are_apart_from_the_24_bit_buffers_below() {
    for (psm, other) in [(PSMT8H, None), (PSMT4HL, Some(PSMT4HH)), (PSMT4HH, Some(PSMT4HL))] {
        let mut g = Gs::new();
        g.events = Some(Vec::new());
        g.write_reg(FRAME_1, 1 << 16 | (PSMCT24 as u64) << 24);
        g.write_reg(ZBUF_1, 2 | 1 << 24);
        g.write_reg(SCISSOR_1, 63 << 16 | 63 << 48);
        g.write_reg(TEST_1, 1 << 16 | 1 << 17);
        let tex = |bp: u64, psm: u32| bp | 1 << 14 | (psm as u64) << 20 | 6 << 26 | 6 << 30 | 1 << 35;
        let draw = |g: &mut Gs, tex0: Option<u64>| {
            if let Some(t) = tex0 { g.write_reg(TEX0_1, t); }
            g.write_reg(PRIM, PRIM_TRIANGLE as u64 | (tex0.is_some() as u64) << 4 | 1 << 8);
            for (x, y) in [(0u64, 0u64), (60, 4), (8, 60)] {
                g.write_reg(UV, x * 16 | (y * 16) << 16);
                g.write_reg(XYZ2, x * 16 | (y * 16) << 16 | 5 << 32);
            }
        };
        let upload = |g: &mut Gs, bp: u64| {
            g.write_reg(BITBLTBUF, bp << 32 | 1 << 48 | (psm as u64) << 56);
            g.write_reg(TRXPOS, 0);
            g.write_reg(TRXREG, 64 | 64 << 32);
            g.write_reg(TRXDIR, 0);
            for _ in 0..64 * 64 * psm_bits(psm) / 64 { g.write_reg(HWREG, 0x0123_4567_89AB_CDEF); }
        };
        draw(&mut g, None);
        for bp in [0, 64] {
            upload(&mut g, bp);
            draw(&mut g, Some(tex(bp, psm)));
            draw(&mut g, None);
        }
        let mut rec = Recorder::new();
        rec.begin(4);
        for e in g.events.replace(Vec::new()).unwrap() { rec.event(&e); }
        rec.end();
        assert_eq!((rec.stat_prims, rec.stat_batches), (5, 1), "{psm:#x}");
        let native = |rec: &Recorder, n: usize| rec.prims[n * PW + 3] & F_NATIVE_TEX != 0;
        assert!(native(&rec, 1) && native(&rec, 3), "{psm:#x}: uploads hold native texels");

        // The buffers below still hold k x samples, and a mode whose bits
        // nobody uploaded is native as it always was.
        g.write_reg(FRAME_1, 8 | 1 << 16 | (PSMCT24 as u64) << 24);
        g.write_reg(ZBUF_1, 10 | 1 << 24);
        for t in [PSMCT24, PSMCT32] { draw(&mut g, Some(tex(0, t))); }
        if let Some(o) = other { draw(&mut g, Some(tex(0, o))); }
        // A 32-bit frame covers the upper byte as well.
        g.write_reg(FRAME_1, 1 << 16);
        draw(&mut g, None);
        g.write_reg(FRAME_1, 8 | 1 << 16);
        draw(&mut g, Some(tex(0, psm)));
        rec.begin(4);
        for e in g.events.replace(Vec::new()).unwrap() { rec.event(&e); }
        rec.end();
        let last = rec.stat_prims as usize - 1;
        assert!(!native(&rec, 0) && !native(&rec, 1), "{psm:#x}: the frame below is upscaled");
        if other.is_some() { assert!(native(&rec, 2)); }
        assert!(!native(&rec, last), "{psm:#x}: drawn over in 32 bits");
        assert!(rec.stat_batches >= 3);
    }
}
