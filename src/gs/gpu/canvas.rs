//! Drawing with the graphics card's own rasterizer, depth test and blending.
//!
//! The GS keeps its pictures in swizzled memory, and the kernels of
//! `draw.wgsl` work on exactly that, walking the primitives of a tile one
//! after the other for every sample. A scene of many triangles behind each
//! other spends most of this time on samples nobody will see, and a pass
//! over the whole picture spends it on addresses. So a buffer that is drawn
//! on moves into a texture, its sheet, and stays there until somebody else
//! wants it: a write-back cache between the sample planes and the
//! rasterizer. Frame buffers, depth buffers and the small ones a game blurs
//! its picture in each have their own, and a draw reads the picture another
//! one made straight from that sheet.
//!
//! `Recorder::paint` cuts a batch into stretches the canvas can draw and
//! stretches it can't, which go to the kernels as before. Whatever touches
//! GS memory in another way first brings back the pages it reads or writes
//! (`settle`), and the sheets forget the ones it writes (`leave`). A page
//! may be in several sheets, but only one of them, or GS memory, has its
//! latest words: who draws on it takes it from the others (`claim`).
//!
//! Two kinds of work on whole pages have their own way. Moves of a byte
//! within the words of a page are only noted, over any number of batches,
//! and done at once when somebody looks (`resolve`). A depth buffer drawn
//! over as if it were a picture stays a depth buffer (`flood`).
//!
//! Depth compares as the kernels compare it: both compute the floor of the
//! same exact plane, so layers drawn by one and then the other meet at equal
//! depths. Colours come from the fixed blending function and may differ from
//! the kernels' in the last bit. Only pictures above the native resolution
//! are drawn this way.

use super::record::{CW, F_DITHERED, Kernel, Op, PW, Pages, Recorder, Series, rect_pages};
use super::{progress, surfaces};
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use wgpu::*;

/// The largest texture side used, and the side of the viewport.
const SIDE: u32 = 8192;
/// Room for unpacked textures, in texels.
const ROOM: u32 = 1 << 24;
/// Bytes of textures from which on old sheets are given up.
const BUDGET: u64 = 768 << 20;

// ---------------------------------------------------------------- pages

/// Pages, whatever part of their words.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(super) struct Set(pub [u64; 8]);

impl Set {
    fn both(mut self, o: &Set) -> Set {
        self.0.iter_mut().zip(o.0).for_each(|(a, b)| *a &= b);
        self
    }
    fn without(mut self, o: &Set) -> Set {
        self.0.iter_mut().zip(o.0).for_each(|(a, b)| *a &= !b);
        self
    }
    fn add(&mut self, o: &Set) {
        self.0.iter_mut().zip(o.0).for_each(|(a, b)| *a |= b);
    }
    fn put(&mut self, p: u32) {
        self.0[(p >> 6 & 7) as usize] |= 1 << (p & 63);
    }
    fn has(&self, p: u32) -> bool {
        self.0[(p >> 6 & 7) as usize] >> (p & 63) & 1 != 0
    }
    fn any(&self) -> bool {
        self.0.iter().any(|&w| w != 0)
    }
    fn count(&self) -> u32 {
        self.0.iter().map(|w| w.count_ones()).sum()
    }
    fn list(self) -> impl Iterator<Item = u32> {
        (0..8).flat_map(move |i| {
            let mut m = self.0[i];
            std::iter::from_fn(move || {
                (m != 0).then(|| {
                    let b = m.trailing_zeros();
                    m &= m - 1;
                    i as u32 * 64 + b
                })
            })
        })
    }
}

/// The box around two boxes.
fn around(a: [i32; 4], b: [i32; 4]) -> [i32; 4] {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
}

/// How wide and high two boxes overlap.
fn overlap(a: &[i32; 4], b: &[i32; 4]) -> (i32, i32) {
    (a[2].min(b[2]) - a[0].max(b[0]) + 1, a[3].min(b[3]) - a[1].max(b[1]) + 1)
}

// --------------------------------------------------------------- sheets

/// A texture, in samples.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Room {
    depth: bool,
    width: u32,
    height: u32,
}

impl Room {
    fn bytes(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height) * 4
    }
}

/// A buffer of GS memory laid out as a picture.
#[derive(Clone, Copy, Debug)]
struct Sheet {
    /// First page, pages in a row and storage mode: 0 for the whole words of
    /// a colour buffer, else that of a depth buffer.
    base: u32,
    width: u32,
    psm: u32,
    /// Native lines, and the texture.
    rows: u32,
    slot: u32,
    /// Pages the texture holds, and of those the ones GS memory is behind on.
    have: Set,
    late: Set,
    /// The draw that used it last.
    used: u32,
}

impl Sheet {
    /// The parts of a word that belong to the buffer (`Pages`).
    fn parts(&self) -> u32 {
        if self.psm == 0x31 { 1 } else { 7 }
    }
    /// Lines of a page.
    fn lines(&self) -> u32 {
        if matches!(self.psm, 0x32 | 0x3a) { 64 } else { 32 }
    }
    /// What one step of a depth is worth in the texture (canvas.wgsl).
    fn unit(&self) -> f32 {
        match self.psm {
            0x30 => 1.0 / (1u64 << 33) as f32,
            0x31 => 1.0 / (1u32 << 25) as f32,
            _ => 1.0 / (1u32 << 17) as f32,
        }
    }
    /// The largest depth.
    fn top(&self) -> u32 {
        match self.psm {
            0x30 => u32::MAX,
            0x31 => 0xff_ffff,
            _ => 0xffff,
        }
    }
    /// The place of a page in it.
    fn cell(&self, page: u32) -> u32 {
        page.wrapping_sub(self.base) & 511
    }
    fn room(&self, k: u32) -> Room {
        Room { depth: self.psm != 0, width: self.width * 64 * k, height: self.rows * k }
    }
}

/// A sheet as it was, for draws that read what they draw on.
#[derive(Debug)]
struct Shot {
    sheet: usize,
    slot: u32,
    /// Pages it has, and what was drawn over since, in native pixels, with
    /// the channels written.
    pages: Set,
    since: Vec<([i32; 4], u32)>,
}

/// Where a byte of a page's words comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Byte {
    page: u32,
    byte: u32,
    /// Out of a depth buffer; through a palette.
    deep: bool,
    map: bool,
}

/// How a buffer lies in memory: first page, pages in a row, native lines.
type Layout = (u32, u32, u32);

/// Bytes to move within the words of whole pages (`Recorder::resolve`).
#[derive(Default)]
struct Moves {
    /// The batches, for the kernels in case the sheets can't do it.
    batches: Vec<Vec<(u32, [i32; 4])>>,
    pages: BTreeMap<u32, [Byte; 4]>,
    /// Buffers written and read.
    onto: Vec<Layout>,
    from: Vec<Layout>,
    touched: Set,
    /// The sprite an alpha channel goes through the palette of, and the
    /// tiles of each page that did so far.
    prim: Option<u32>,
    tiles: BTreeMap<u32, u32>,
    /// A move comes in columns: the one under way, and the columns of its
    /// pages that are there.
    part: Option<([u32; 6], u32)>,
    /// It broke off.
    torn: bool,
    /// Not bytes: every depth of the tiles changes as `prim` says.
    turns: bool,
}

impl Moves {
    fn now(&self, page: u32) -> [Byte; 4] {
        self.pages.get(&page).copied().unwrap_or_else(|| std::array::from_fn(|i| Byte { page, byte: i as u32, deep: false, map: false }))
    }
}

/// Primitives in a row that one pipeline draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Cut {
    pub look: u32,
    pub first: u32,
    pub count: u32,
    /// Bit 0: corners moved to native pixels. The rest: where the stream
    /// describes the sheet the texture is in.
    pub instance: u32,
    /// Textures read, numbered from 1: that sheet, the picture before.
    pub reads: [u32; 2],
    /// In samples: left, top, width, height.
    pub scissor: [u32; 4],
}

/// Stands for the picture as it was before the draw in `Cut::reads`, one for
/// each plane.
const SELF: u32 = u32::MAX - 1;

/// With the channels of a picture that are read: to the last pixel. Others may
/// miss the line next to them.
const EXACT: u32 = 1 << 4;

/// The recorder's side of the canvas.
#[derive(Default)]
pub(super) struct Canvas {
    pub on: bool,
    /// Textures by number.
    pub rooms: Vec<Option<Room>>,
    /// Textures of no sheet: ready for the next draw, with the submission
    /// that used them last, and those the current one still reads.
    free: Vec<(u32, u32)>,
    spent: Vec<u32>,
    sheets: Vec<Option<Sheet>>,
    shots: [Option<Shot>; 2],
    moves: Moves,
    /// Counts draws, and submissions.
    clock: u32,
    turn: u32,
    pub cuts: Vec<Cut>,
    styles: Vec<Option<Option<Style>>>,
    shelf: HashMap<([u32; 5], [u32; 7]), u32>,
    /// Tiles covered by page: the lower 24 bits, the upper byte, depth.
    tiles: Vec<[u64; 3]>,
    /// The context of a plain depth fill.
    fill: Option<u32>,
}

impl Canvas {
    /// Start of a submission.
    pub fn begin(&mut self) {
        self.turn += 1;
        self.cuts.clear();
        self.styles.clear();
        self.fill = None;
        let turn = self.turn;
        self.free.extend(self.spent.drain(..).map(|s| (s, turn)));
        // Textures nobody wanted for a while go.
        let mut total: u64 = self.rooms.iter().flatten().map(Room::bytes).sum();
        let rooms = &mut self.rooms;
        self.free.retain(|&(slot, used)| {
            let keep = turn - used < 60 && total <= BUDGET;
            if !keep && let Some(r) = rooms[slot as usize].take() { total -= r.bytes(); }
            keep
        });
    }
    /// Nothing in it counts any more (memory replaced).
    pub fn reset(&mut self) {
        self.free.clear();
        self.spent.clear();
        self.sheets.clear();
        self.shots = Default::default();
        self.moves = Moves::default();
        self.rooms.iter_mut().for_each(|r| *r = None);
    }
    pub fn late(&self) -> bool {
        self.sheets.iter().flatten().any(|s| s.late.any())
    }
    /// Draws so far.
    #[cfg(test)]
    pub fn drawn(&self) -> u32 {
        self.clock
    }
    fn sheet(&self, i: usize) -> &Sheet {
        self.sheets[i].as_ref().expect("a sheet in use")
    }
    fn sheet_mut(&mut self, i: usize) -> &mut Sheet {
        self.sheets[i].as_mut().expect("a sheet in use")
    }
    fn find(&self, base: u32, width: u32, psm: u32) -> Option<usize> {
        self.sheets.iter().position(|s| matches!(s, Some(s) if (s.base, s.width, s.psm) == (base, width, psm)))
    }
    /// A new draw: what the last one still read is free.
    fn step(&mut self) {
        self.clock += 1;
        let turn = self.turn;
        self.free.extend(self.spent.drain(..).map(|s| (s, turn)));
    }
    /// The number a pass knows the texture of a sheet by.
    fn number(&self, i: Option<usize>) -> u32 {
        i.map_or(0, |i| self.sheet(i).slot + 1)
    }
    fn cut(&mut self, from: usize, cut: Cut) {
        match self.cuts[from..].last_mut() {
            Some(l) if l.first + l.count == cut.first
                && (l.look, l.instance, l.reads, l.scissor) == (cut.look, cut.instance, cut.reads, cut.scissor) => l.count += cut.count,
            _ => self.cuts.push(cut),
        }
    }
}

// ----------------------------------------------------------------- looks

// What a pipeline is made for, packed: textures, alpha test, blending, the
// channels written, the depth test, depth written, sprites, the picture
// before; then what a pass has, and for work on pages which.
const TEX_PLAIN: u32 = 1;
const TEX_ANY: u32 = 2;
const TEX_SHEET: u32 = 3;
const TEST_PASS: u32 = 1 << 2;
const TEST_FAIL: u32 = 2 << 2;
const TEST_BOTH: u32 = 3 << 2;
const MIX_COVER: u32 = 1 << 4;
const MIX_LESS: u32 = 2 << 4;
const MIX_GAIN: u32 = 3 << 4;
const CHANNELS: u32 = 6;
const DEPTH_GEQUAL: u32 = 1 << 10;
const DEPTH_GREATER: u32 = 2 << 10;
const DEPTH_WRITE: u32 = 1 << 12;
const QUAD: u32 = 1 << 13;
const OLD: u32 = 1 << 14;
/// The shader itself blends with the picture before (`Style::shaded`).
pub(super) const SHADED: u32 = 1 << 15;
const ON_COLOR: u32 = 1 << 16;
const ON_DEPTH: u32 = 1 << 17;
/// The texture is a dithered picture (`undithered_src`).
const UNDITHER: u32 = 1 << 18;
const PAGE_COLOR: u32 = 1 << 28;
const PAGE_DEPTH: u32 = 2 << 28;
const CARRY_COLOR: u32 = 3 << 28;
const CARRY_DEPTH: u32 = 4 << 28;
/// A byte goes through a palette; one is out of a depth sheet.
const CARRY_MAP: u32 = 1;
const CARRY_DEEP: u32 = 2;

/// How a context draws: one or two pipelines, the texture left open.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Style {
    looks: [u32; 2],
    count: usize,
    /// The one look for primitives whose every sample passes the alpha test.
    sure: Option<u32>,
    depth: bool,
    /// Sums that wrap around: each primitive adds or takes away.
    wrap: bool,
    /// An alpha above one would take more than all of the picture, leave
    /// more than there is of it, or add more than that.
    steep: bool,
    /// Between two colours the step above one, 129 of 128, changes at most
    /// two of 255: many palettes have it as their highest alpha.
    lenient: bool,
}

impl Style {
    fn channels(&self) -> u32 {
        (self.looks[0] | self.looks[1]) >> CHANNELS & 15
    }
    /// What it reads of the picture before: channels, with `EXACT` for one
    /// that has to be right to the last pixel. 0: nothing.
    fn reads(&self) -> u32 {
        match self.looks[0] | self.looks[1] {
            l if l & SHADED != 0 => 15 | EXACT,
            l if l & OLD != 0 => 8,
            _ => 0,
        }
    }
    /// The same with the blending done in the shader. The fixed function
    /// only knows factors from zero to one.
    fn shaded(mut self) -> Style {
        for l in self.looks.iter_mut().chain(&mut self.sure).filter(|l| **l >> CHANNELS & 7 != 0) {
            *l = *l & !MIX_GAIN | OLD | SHADED;
        }
        self
    }
    /// Writes its samples whatever was there: the only look, if so.
    fn plain(&self) -> Option<u32> {
        let l = self.looks[0];
        (self.count == 1 && !self.wrap && l & (TEST_BOTH | MIX_GAIN | DEPTH_GREATER | DEPTH_GEQUAL | OLD) == 0).then_some(l)
    }
}

/// `None`: only the kernels can draw it.
fn style(c: &[u32]) -> Option<Style> {
    let upper = c[38] == 0;
    let te = c[34];
    if c[38] > 1 || c[54] != 0 {
        return None;
    }
    let mut channels = 0;
    for i in 0..if upper { 4 } else { 3 } {
        match c[39] >> (8 * i) & 255 {
            0 => channels |= 1 << i,
            255 => {}
            _ => return None,
        }
    }
    let (mut test, mut write) = (0, false);
    if te & 0x10000 != 0 {
        test = match te >> 17 & 3 {
            0 => return Some(Style::default()),
            1 => 0,
            2 => DEPTH_GEQUAL,
            _ => DEPTH_GREATER,
        };
        write = c[42] == 0;
    }
    if (test != 0 || write) && !matches!(c[41], 0x30..=0x32 | 0x3a) {
        return None;
    }
    // The destination test is one of the picture's alpha.
    let mut old = te >> 14 & 1 != 0 && upper;
    let (mut mix, mut wrap, mut steep, mut lenient) = (0, false, false, false);
    if c[0] & 8 != 0 && channels & 7 != 0 {
        let (a, b, by, d) = (c[33] & 3, c[33] >> 2 & 3, c[33] >> 4 & 3, c[33] >> 6 & 3);
        let nothing = a == b || (a >= 2 && b >= 2);
        let whole = by == 2 && c[33] >> 8 & 255 == 128 && a == 0 && ((b == 1 && d == 1) || (b >= 2 && d >= 2));
        old |= by == 1 && upper && !nothing;
        mix = match (a, b, d) {
            _ if whole || (nothing && d == 0) => 0,
            _ if nothing => MIX_COVER,
            (0, 1, 1) | (1, 0, 0) | (0, 2.., _) | (2.., 1, 1) | (2.., 0, 0) | (2.., _, 2..) | (1, 2.., 0) => MIX_COVER,
            (2.., 0, 1) => MIX_LESS,
            (1, 2.., _) => MIX_GAIN,
            _ => return None,
        };
        steep = matches!((a, b, d), (0, 1, 1) | (1, 0, 0) | (1, 2.., 0 | 1)) || (c[52] == 0 && matches!((a, b, d), (2.., 1, 1)));
        steep &= by == 0 || by == 2 && c[33] >> 8 & 255 > 128;
        lenient = by == 0 && c[52] != 0 && matches!((a, b, d), (0, 1, 1) | (1, 0, 0));
        // Without clamping only what stays in range is the same, and sums of
        // one colour all over a primitive.
        if c[52] == 0 && mix != 0 && !matches!((a, b, d), (0, 1, 1) | (1, 0, 0) | (2.., 1, 1)) {
            wrap = a == 0 && b >= 2 && d == 1 && by != 1 && c[0] & 6 == 0;
            if !wrap { return None; }
        }
        // Bit 7 of the alpha switches blending: only the cover knows how.
        if c[53] != 0 && (mix != MIX_COVER || wrap) {
            return None;
        }
    }
    let look = |channels: u32, write: bool| {
        let mix = if channels & 7 == 0 { 0 } else { mix };
        mix | channels << CHANNELS | test | if write { DEPTH_WRITE } else { 0 } | if old { OLD } else { 0 }
    };
    let writes = |l: u32| l & (15 << CHANNELS | DEPTH_WRITE) != 0;
    let pass = look(channels, write);
    let mut s = Style { wrap, steep, lenient, ..Style::default() };
    let mut looks = [pass, 0];
    if te & 1 != 0 && te >> 1 & 7 != 1 {
        // Samples that fail the alpha test may still write a part.
        let fail = match te >> 12 & 3 {
            0 => 0,
            1 => look(channels, false),
            2 => look(0, write),
            _ => look(channels & 7, false),
        };
        if te >> 1 & 7 == 0 {
            looks[0] = fail;
        } else if te >> 12 & 3 == 2 && write && channels != 0 {
            // They hide what comes behind them later on.
            return None;
        } else if fail != pass {
            s.sure = Some(pass);
            if writes(fail) && !write {
                // All they lack is the alpha.
                looks[0] = pass | TEST_BOTH | if pass & MIX_GAIN == 0 { MIX_COVER } else { 0 };
            } else {
                looks = [pass | TEST_PASS, if writes(fail) { fail | TEST_FAIL } else { 0 }];
            }
        }
    }
    for l in looks.into_iter().filter(|&l| writes(l)) {
        s.looks[s.count] = l;
        s.count += 1;
    }
    // The alpha test may leave nothing that has to do with depths.
    s.depth = (s.looks[0] | s.looks[1] | s.sure.unwrap_or(0)) & (DEPTH_WRITE | DEPTH_GREATER | DEPTH_GEQUAL) != 0;
    Some(s)
}

/// Whether two triangles have no sample in common: one lies on the far side
/// of an edge of the other, or both meet at it.
pub(super) fn beside(a: &[[i32; 2]; 3], b: &[[i32; 2]; 3]) -> bool {
    let past = |a: &[[i32; 2]; 3], b: &[[i32; 2]; 3]| {
        let side = |n: usize, p: [i32; 2]| {
            let (o, e) = (a[n], a[(n + 1) % 3]);
            i64::from(e[0] - o[0]) * i64::from(p[1] - o[1]) - i64::from(e[1] - o[1]) * i64::from(p[0] - o[0])
        };
        let turn = side(0, a[2]).signum();
        turn == 0 || (0..3).any(|n| b.iter().all(|&p| side(n, p) * turn <= 0))
    };
    past(a, b) || past(b, a)
}

/// What a sum that wraps around does in every channel written: takes away
/// instead of adding. `None`: neither, or in steps so large that it is not a
/// count.
fn takes_away(p: &[u32], c: &[u32], channels: u32) -> Option<bool> {
    let color = if p[0] == 6 { p[18] } else if c[0] & 1 == 0 { p[36] } else { p[8] };
    if p[0] != 6 && c[0] & 1 != 0 && (p[18] != color || p[28] != color) {
        return None;
    }
    let part = if c[33] >> 4 & 3 == 2 { c[33] >> 8 & 255 } else { color >> 24 };
    let mut signs = [false; 2];
    for i in (0..3).filter(|i| channels >> i & 1 != 0) {
        let v = ((color >> (8 * i) & 255) * part) >> 7 & 255;
        if (65..192).contains(&v) { return None; }
        if v != 0 { signs[usize::from(v > 127)] = true; }
    }
    (signs != [true; 2]).then_some(signs[1])
}

/// Texture part of the pipeline for a series; a plain one may be unpacked.
fn texture(s: &Series, c: &[u32]) -> u32 {
    if c[0] & 2 == 0 {
        return 0;
    }
    let (w, h) = (1 << c[4].min(10), 1 << c[5].min(10));
    let inside = |mode: u32, lo: u32, hi: u32, size: u32| match mode {
        0 | 1 => true,
        2 => hi < size,
        _ => lo | hi < size,
    };
    // Bits 0-3, 5 and 6: texels tied to pixels, a seam, extra smoothing.
    if s.head[1] >> 31 == 0 || s.head[2] & if s.shape == 6 { 0x60 } else { 0x6f } != 0 || c[4].max(c[5]) > 10 || !levels_unpack(s.shape, c)
        || !inside(c[10], c[12], c[13], w) || !inside(c[11], c[14], c[15], h) {
        return TEX_ANY;
    }
    TEX_PLAIN
}

/// Levels of detail in an unpacked texture: each half the one before, and
/// only for triangles.
fn levels_unpack(shape: u32, c: &[u32]) -> bool {
    !mipmapped(c) || shape != 6 && c[17] <= 6 && c[4].min(c[5]) >= c[17]
}

fn mipmapped(c: &[u32]) -> bool {
    c[17] != 0 && (2..=5).contains(&c[19])
}

/// Texels read between the corners (S, T, Q, U and V of each), both ends
/// included. `None` if they are not a plain rectangle of the texture.
pub(super) fn texels(corners: impl Iterator<Item = [u32; 5]>, c: &[u32], k: u32) -> Option<[u32; 4]> {
    let size = [1i64 << c[4].min(10), 1i64 << c[5].min(10)];
    let linear = c[18] != 0 || matches!(c[19], 1 | 4 | 5 | 7);
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for [s, t, q, u, v] in corners {
        let at = if c[0] & 16 != 0 {
            [u as i32 as f64, v as i32 as f64]
        } else {
            let q = f64::from(f32::from_bits(q));
            if q.is_nan() || q <= 0.0 { return None; }
            [(s, size[0]), (t, size[1])].map(|(a, size)| f64::from(f32::from_bits(a)) / q * size as f64 * 16.0)
        };
        for a in 0..2 {
            if !at[a].is_finite() { return None; }
            lo[a] = lo[a].min(at[a]);
            hi[a] = hi[a].max(at[a]);
        }
    }
    let mut out = [0; 4];
    for a in 0..2 {
        let half = if linear { 8.0 } else { 0.0 };
        let step = if linear { 1.0 / f64::from(k) } else { 0.0 };
        let (from, to) = (((lo[a] - half) / 16.0).floor(), ((hi[a] - half - 0.01) / 16.0 + step).floor().max(((lo[a] - half) / 16.0).floor()));
        let (min, max, last) = (f64::from(c[12 + 2 * a]), f64::from(c[13 + 2 * a]), size[a] as f64 - 1.0);
        let (from, to) = match c[10 + a] {
            // A filter at the edge, but not a picture repeated.
            0 if from < -1.0 || to > last + 1.0 => return None,
            0 | 1 => (from.clamp(0.0, last), to.clamp(0.0, last)),
            2 => (from.min(max).max(min), to.min(max).max(min)),
            _ => return None,
        };
        out[a] = from as u32;
        out[a + 2] = to as u32;
    }
    Some(out)
}

/// Every page a texture may be read from.
fn texture_pages(c: &[u32]) -> Pages {
    let mut out = Pages::default();
    let levels = if (2..=5).contains(&c[19]) { c[17].min(6) as usize + 1 } else { 1 };
    for l in 0..levels {
        let span = |mode: u32, size: u32, lo: u32, hi: u32| match mode {
            2 => size.max(hi + 1),
            3 => size.max((lo | hi) + 1),
            _ => size,
        }.min(2048);
        let w = span(c[10], ((1u32 << c[4].min(10)) >> l).max(1), c[12], c[13]);
        let h = span(c[11], ((1u32 << c[5].min(10)) >> l).max(1), c[14], c[15]);
        rect_pages(&mut out, c[22 + l] & 0xffff, c[22 + l] >> 16, c[3], 0, 0, w - 1, h - 1);
    }
    out
}

/// Native lines of a sheet: enough for the draw and, as far as a screen
/// goes, for what may follow it.
fn lines_for(bottom: u32, scissor: u32) -> u32 {
    let need = bottom.max((scissor + 1).min(512));
    [64, 128, 256, 512, 1024].into_iter().find(|&r| r >= need).unwrap_or(2048)
}

// ------------------------------------------------------------- recording

/// A stretch of a batch: all for the canvas, or all for the kernels.
#[derive(Clone, Copy, Debug)]
struct Stretch {
    canvas: bool,
    /// Reads what the stretch before wrote.
    fresh: bool,
    from: usize,
    to: usize,
    rect: [i32; 4],
    /// Native pixels in all bounding boxes.
    area: u64,
    /// Buffers in use, and where the picture before is read, with its
    /// colours (`EXACT`) or only its alpha.
    color: bool,
    depth: bool,
    old: Option<([i32; 4], u32)>,
}

/// A texture out of a sheet.
struct Leaf {
    sheet: usize,
    /// Where the stream describes it.
    at: u32,
    /// Pages and pixels of the sheet read.
    pages: Set,
    rect: [i32; 4],
}

const COLOR: usize = 0;
const DEPTH: usize = 1;

impl Recorder {
    /// Pages from GS memory into a sheet, in a pass with the textures `onto`,
    /// or back.
    fn move_pages(&mut self, kernel: Kernel, i: usize, pages: &Set, onto: [u32; 2]) {
        let s = *self.canvas.sheet(i);
        let base = self.stream.len() as u32;
        self.stream.extend(pages.list().map(|p| s.cell(p) | p << 16));
        let n = self.stream.len() as u32 - base;
        let mut p = [0; 16];
        p[..10].copy_from_slice(&[base, self.k, u32::from(s.psm != 0), n, s.lines(), s.width, s.psm, s.unit().to_bits(), onto[0], onto[1]]);
        let groups = if kernel == Kernel::Settle { n * 32 * self.k * self.k } else { n };
        self.ops.push(Op { kernel, p, groups });
    }

    fn put_back(&mut self, i: usize, due: &Set) {
        if !due.any() { return; }
        let s = self.canvas.sheet_mut(i);
        s.late = s.late.without(due);
        let slot = s.slot;
        self.move_pages(Kernel::Settle, i, due, [slot + 1, 0]);
    }

    /// Brings GS memory up to date for somebody who reads or writes `pages`
    /// (`None`: all of it).
    pub(super) fn settle(&mut self, pages: Option<&Pages>) {
        if pages.is_none_or(|p| p.whole(7).both(&self.canvas.moves.touched).any()) { self.resolve(); }
        for i in 0..self.canvas.sheets.len() {
            let Some(s) = &self.canvas.sheets[i] else { continue };
            let due = match pages {
                Some(p) => s.late.both(&p.whole(s.parts())),
                None => s.late,
            };
            self.put_back(i, &due);
        }
    }

    /// Somebody else writes `pages`.
    pub(super) fn leave(&mut self, pages: &Pages) {
        self.settle(Some(pages));
        for i in 0..self.canvas.sheets.len() {
            let Some(s) = &self.canvas.sheets[i] else { continue };
            let lost = s.have.both(&pages.whole(s.parts()));
            if lost.any() { self.lose(i, &lost); }
        }
    }

    /// Whether moves noted for later have to do with `pages`.
    pub(super) fn moves_meet(&self, pages: &Pages) -> bool {
        pages.whole(7).both(&self.canvas.moves.touched).any()
    }

    /// The pages the batch draws on get what only native memory has, but for
    /// those it covers.
    pub(super) fn catch_up(&mut self) {
        let mut on = self.bf;
        on.add(&self.bz);
        let due = Set(self.columns.late(&on.physical_pages()));
        if !due.any() { return; }
        let hidden = if self.canvas.on && self.feedback.is_none() { self.hidden().both(&due) } else { Set::default() };
        self.columns.forget(&hidden.0);
        let left = due.without(&hidden);
        if !left.any() { return; }
        if self.canvas.on {
            // Of some all is new: no need to save what a sheet has.
            let alone = Set(self.columns.alone(&left.0));
            self.leave(&Pages::of(&left.without(&alone).0));
            if self.moves_meet(&Pages::of(&alone.0)) { self.resolve(); }
            for i in 0..self.canvas.sheets.len() {
                if self.canvas.sheets[i].is_some_and(|s| s.have.both(&alone).any()) { self.lose(i, &alone); }
            }
        }
        let op = self.fill(&left.0);
        self.ops.extend(op);
    }

    /// Pages of the frame the batch covers whatever was there, in all bits.
    fn hidden(&mut self) -> Set {
        let sprite = |r: &Recorder, i: usize| r.prims[r.batch_at(i) * PW] == 6;
        if self.batch.len() > 256 || !sprite(self, 0) { return Set::default(); }
        let series = std::mem::take(&mut self.series);
        for s in &series { self.style_of(s); }
        self.series = series;
        let all = Stretch { canvas: true, fresh: false, from: 0, to: self.batch.len(), rect: [0; 4], area: 0, color: true, depth: false, old: None };
        self.covered(&all)[1]
    }

    /// A sheet's copy of pages is no longer good.
    fn lose(&mut self, i: usize, pages: &Set) {
        let s = self.canvas.sheet_mut(i);
        s.have = s.have.without(pages);
        s.late = s.late.without(pages);
        for shot in self.canvas.shots.iter_mut().flatten().filter(|s| s.sheet == i) { shot.pages = shot.pages.without(pages); }
    }

    /// Pages a sheet needs, from GS memory but for `skip`, which the draw
    /// covers.
    fn bring(&mut self, i: usize, pages: &Set, skip: &Set, onto: [u32; 2]) {
        let missing = pages.without(&self.canvas.sheet(i).have);
        if !missing.any() { return; }
        let load = missing.without(skip);
        if load.any() {
            for j in (0..self.canvas.sheets.len()).filter(|&j| j != i) {
                let Some(s) = &self.canvas.sheets[j] else { continue };
                let due = s.late.both(&load);
                self.put_back(j, &due);
            }
            self.move_pages(Kernel::Fetch, i, &load, onto);
        }
        self.canvas.sheet_mut(i).have.add(&missing);
    }

    /// A draw on sheet `i` takes its pages from the others: `low` of them it
    /// writes in all of the lower 24 bits, `all` in all bits.
    fn claim(&mut self, i: usize, pages: &Set, low: &Set, all: &Set) {
        for j in (0..self.canvas.sheets.len()).filter(|&j| j != i) {
            let Some(s) = &self.canvas.sheets[j] else { continue };
            let lost = s.have.both(pages);
            if !lost.any() { continue; }
            let due = s.late.both(&lost).without(if s.parts() == 1 { low } else { all });
            self.put_back(j, &due);
            self.lose(j, &lost);
        }
    }

    /// A texture that no sheet has.
    fn slot(&mut self, room: Room) -> u32 {
        let c = &mut self.canvas;
        if let Some(n) = c.free.iter().position(|&(s, _)| c.rooms[s as usize] == Some(room)) {
            return c.free.swap_remove(n).0;
        }
        let total: u64 = c.rooms.iter().flatten().map(Room::bytes).sum();
        if total + room.bytes() > BUDGET {
            // The sheet not used for longest gives up its texture.
            let old = (0..c.sheets.len()).filter(|&i| matches!(&c.sheets[i], Some(s) if s.used < c.clock && c.rooms[s.slot as usize] == Some(room)))
                .min_by_key(|&i| c.sheet(i).used);
            if let Some(i) = old { return self.give_up(i); }
        }
        let n = c.rooms.iter().position(Option::is_none).unwrap_or(c.rooms.len());
        if n == c.rooms.len() { c.rooms.push(None); }
        c.rooms[n] = Some(room);
        n as u32
    }

    fn give_up(&mut self, i: usize) -> u32 {
        let late = self.canvas.sheet(i).late;
        self.put_back(i, &late);
        self.forget_shot(i);
        self.canvas.sheets[i].take().expect("a sheet in use").slot
    }

    fn forget_shot(&mut self, i: usize) {
        for shot in &mut self.canvas.shots {
            if matches!(shot, Some(s) if s.sheet == i) { self.canvas.spent.extend(shot.take().map(|s| s.slot)); }
        }
    }

    /// The sheet of a buffer, with room for `rows` lines.
    fn sheet_for(&mut self, base: u32, width: u32, psm: u32, rows: u32) -> usize {
        let k = self.k;
        let i = match self.canvas.find(base, width, psm) {
            Some(i) => i,
            None => {
                let mut s = Sheet { base, width, psm, rows, slot: 0, have: Set::default(), late: Set::default(), used: 0 };
                s.slot = self.slot(s.room(k));
                let c = &mut self.canvas;
                let i = c.sheets.iter().position(Option::is_none).unwrap_or(c.sheets.len());
                if i == c.sheets.len() { c.sheets.push(None); }
                c.sheets[i] = Some(s);
                i
            }
        };
        self.canvas.sheet_mut(i).used = self.canvas.clock;
        if self.canvas.sheet(i).rows < rows {
            // Into a larger texture.
            let old = *self.canvas.sheet(i);
            self.canvas.sheet_mut(i).rows = rows;
            let room = self.canvas.sheet(i).room(k);
            let slot = self.slot(room);
            self.copy_sheet(&old, slot, &old.have);
            self.forget_shot(i);
            self.canvas.spent.push(old.slot);
            self.canvas.sheet_mut(i).slot = slot;
        }
        i
    }

    /// Pages from one texture into another. `cells`: the place in the one
    /// drawn on, in the sheet and in the depth sheet read, and which bytes
    /// (canvas.wgsl). `leaf` and `deep`: those two and their pages in a row.
    #[allow(clippy::too_many_arguments)]
    fn carry(&mut self, onto: [u32; 2], s: &Sheet, cells: &[[u32; 4]], leaf: (u32, u32), deep: (u32, u32), unit: f32, prim: Option<u32>, channels: u32) {
        if cells.is_empty() { return; }
        let base = self.stream.len() as u32;
        self.stream.extend(cells.iter().flatten());
        let p = [base, self.k, u32::from(onto[0] == 0), cells.len() as u32, s.lines(), s.width, leaf.1, unit.to_bits(), onto[0], onto[1],
            leaf.0, deep.0, prim.map_or(0, |p| p + 1), channels, 0, deep.1];
        self.ops.push(Op { kernel: Kernel::Carry, p, groups: cells.len() as u32 });
    }

    /// Pages of a sheet as they are, into another texture of its kind.
    fn copy_sheet(&mut self, s: &Sheet, to: u32, pages: &Set) {
        let cells: Vec<_> = pages.list().map(|p| [s.cell(p), s.cell(p), 0, 0x3210]).collect();
        let onto = if s.psm == 0 { [to + 1, 0] } else { [0, to + 1] };
        self.carry(onto, s, &cells, (s.slot + 1, s.width), (0, 1), s.unit(), None, 15);
    }

    /// The sheet as it is now, for a draw that reads `rects` of it (with the
    /// channels that matter) and goes on to draw there.
    fn shoot(&mut self, i: usize, need: &Set, rects: &[([i32; 4], u32)]) -> u32 {
        let s = *self.canvas.sheet(i);
        let plane = usize::from(s.psm != 0);
        let mut pages = *need;
        if let Some(shot) = &self.canvas.shots[plane] && shot.sheet == i {
            // Neighbouring strips of one picture read a line of each other
            // at most: they go on with the picture before all of them.
            let good = rects.iter().all(|(r, ch)| shot.since.iter().all(|(w, wc)| {
                let (x, y) = overlap(r, w);
                wc & ch == 0 || x.min(y) <= if ch & EXACT != 0 { 0 } else { 2 }
            }));
            if good && !need.without(&shot.pages).any() { return shot.slot; }
            // More strips will follow.
            if good { pages = s.have; }
        }
        if need.count() * 2 > s.have.count() { pages = s.have; }
        let slot = self.slot(s.room(self.k));
        self.copy_sheet(&s, slot, &pages);
        let old = self.canvas.shots[plane].replace(Shot { sheet: i, slot, pages, since: Vec::new() });
        self.canvas.spent.extend(old.map(|s| s.slot));
        slot
    }

    /// Notes what a draw changed, for a picture taken before.
    fn drew(&mut self, i: usize, pages: &Set, rect: [i32; 4], channels: u32) {
        self.canvas.sheet_mut(i).late.add(pages);
        for shot in self.canvas.shots.iter_mut().flatten().filter(|s| s.sheet == i) {
            let full = shot.since.len() >= 24;
            match shot.since.last_mut() {
                Some((r, ch)) if full => { *r = around(*r, rect); *ch |= channels; }
                _ => shot.since.push((rect, channels)),
            }
        }
    }

    /// Pages of the current batch's frame and depth buffer a part of it, all
    /// of it within `rect`, may touch.
    fn batch_pages(&self, from: usize, to: usize, rect: [i32; 4]) -> [Pages; 2] {
        let c = &self.ctxs[self.prims[self.batch_at(from) * PW + 1] as usize * CW..];
        let mut out = [self.bf, self.bz];
        if from != 0 || to != self.batch.len() {
            let (bw, r) = (c[37], rect.map(|v| v as u32));
            let mut near = [Pages::default(); 2];
            rect_pages(&mut near[0], c[36] * 32, bw, c[38], r[0], r[1], r[2], r[3]);
            if let Some((zbp, psm)) = self.zkey {
                rect_pages(&mut near[1], zbp * 32, bw, psm, r[0], r[1], r[2], r[3]);
            }
            for (o, n) in out.iter_mut().zip(&near) { o.within(n); }
        }
        out
    }

    fn batch_at(&self, i: usize) -> usize {
        self.batch[i].0 as usize
    }

    fn context(&self, prim: usize) -> [u32; CW] {
        self.ctxs[self.prims[prim * PW + 1] as usize * CW..][..CW].try_into().expect("a context")
    }

    /// The current batch: on the canvas what it can draw, the rest with the
    /// kernels.
    pub(super) fn paint(&mut self) {
        if self.note_moves() { return; }
        self.resolve();
        let mut used = 0;
        while used < self.batch.len() {
            match self.flood(used) { 0 => break, n => used += n }
        }
        if used == self.batch.len() { return; }
        let mut parts = self.stretches(used);
        self.merge_stretches(&mut parts);
        for s in &parts {
            let pages = self.batch_pages(s.from, s.to, s.rect);
            if s.canvas {
                self.mesh(s, &pages);
                continue;
            }
            let reads = self.breads;
            self.settle(Some(&reads));
            self.leave(&pages[COLOR]);
            self.leave(&pages[DEPTH]);
            let all = std::mem::take(&mut self.batch);
            self.batch.extend_from_slice(&all[s.from..s.to]);
            self.bin_kernels();
            self.batch = all;
        }
    }

    /// How a series is drawn.
    fn style_of(&mut self, s: &Series) -> Option<Style> {
        let i = s.head[0] as usize;
        if self.canvas.styles.len() <= i { self.canvas.styles.resize(i + 1, None); }
        let c = &self.ctxs[i * CW..][..CW];
        let k = self.k;
        let style = (*self.canvas.styles[i].get_or_insert_with(|| if c[37] * 64 * k <= SIDE { style(c) } else { None }))?;
        let fixed = c[33] >> 4 & 3 == 2;
        Some(if style.steep && (fixed || self.alphas_of(s, c)[1] > 128 + u32::from(style.lenient)) { style.shaded() } else { style })
    }

    /// The lowest alpha of a sample, and one that some may have.
    fn alphas_of(&self, s: &Series, c: &[u32]) -> [u32; 2] {
        if c[0] & 2 == 0 || c[6] == 0 { return s.alpha; }
        let texel = self.alphas.texture(c, s.head[1] & 0xff_ffff);
        std::array::from_fn(|i| match c[7] {
            0 => texel[i] * s.alpha[i] >> 7,
            2 => texel[i] + s.alpha[i],
            _ => texel[i],
        }.min(255))
    }

    fn stretches(&mut self, from: usize) -> Vec<Stretch> {
        let k = self.k;
        let mut parts: Vec<Stretch> = Vec::new();
        let mut splits = 0;
        // What the last stretch wrote, box by box while they are few, and
        // the channels.
        let mut wrote: Vec<([i32; 4], u32)> = Vec::new();
        let mut add = |mut new: Stretch, channels: u32| {
            // What the canvas wrote before can be read only from a picture
            // taken after it.
            let written = |(o, read): ([i32; 4], u32)| wrote.iter().any(|(w, ch)| {
                let (x, y) = overlap(w, &o);
                ch & read != 0 && x > 0 && y > 0
            });
            match parts.last_mut() {
                Some(s) if s.canvas == new.canvas && !new.old.is_some_and(written) => join(s, &new),
                last => {
                    new.fresh = last.is_some_and(|s| s.canvas == new.canvas);
                    splits += u32::from(new.fresh);
                    parts.push(new);
                    wrote.clear();
                }
            }
            if channels == 0 { return; }
            let full = wrote.len() >= 64;
            match wrote.last_mut() {
                Some((w, ch)) if full => { *w = around(*w, new.rect); *ch |= channels; }
                _ => wrote.push((new.rect, channels)),
            }
        };
        for n in 0..self.series.len() {
            let s = self.series[n];
            let (first, end) = ((s.first as usize).max(from), (s.first + s.count) as usize);
            if first >= end { continue; }
            let ctx = s.head[0];
            let width = self.ctxs[ctx as usize * CW + 37].max(1);
            let style = if s.shape == 0 { None } else { self.style_of(&s) };
            // Its lines must fit the texture and a page number must have one
            // place only.
            let fits = |bottom: i32| {
                let lines = bottom as u32 + 1;
                lines.max(64).next_power_of_two() * k <= SIDE && width * lines.div_ceil(32) <= 512
            };
            let stretch = |style: Option<Style>, from: usize, to: usize, rect: [i32; 4], area: u64| {
                let old = style.map_or(0, |s| s.reads());
                Stretch {
                    canvas: style.is_some(), fresh: false, from, to, rect, area,
                    color: style.is_some_and(|s| s.channels() != 0) || old != 0, depth: style.is_some_and(|s| s.depth),
                    old: (old != 0).then_some((rect, old)),
                }
            };
            // Triangles that all fare alike count as one.
            if s.shape != 6 && first == s.first as usize && style.is_none_or(|t| !t.wrap && t.reads() == 0 && fits(s.rect[3])) {
                add(stretch(style, first, end, s.rect, s.area), style.map_or(0, |t| t.channels()));
                continue;
            }
            for i in first..end {
                let (id, b) = self.batch[i];
                let (p, c) = (&self.prims[id as usize * PW..][..PW], &self.ctxs[ctx as usize * CW..][..CW]);
                let style = style.filter(|t| {
                    let steady = !t.wrap || takes_away(p, c, t.channels()).is_some();
                    let small = s.shape != 6 || c[0] & 18 != 18 || (0..2).all(|a| {
                        let extent = u64::from((p[4 + a] as i32).abs_diff(p[14 + a] as i32));
                        (extent * u64::from(k) + 16) * u64::from(p[12 + a].abs_diff(p[22 + a])) <= i32::MAX as u64
                    });
                    fits(b[3]) && steady && small
                });
                add(stretch(style, i, i + 1, b, ((b[2] - b[0] + 1) * (b[3] - b[1] + 1)) as u64), style.map_or(0, |t| t.channels()));
            }
        }
        if splits > 4 {
            // The kernels need no pictures: they go on from the first one.
            let rest = parts.split_off(parts.iter().position(|s| s.fresh).unwrap_or(0));
            parts.extend(rest.into_iter().map(|s| Stretch { canvas: false, fresh: false, ..s }).reduce(|mut a, s| { join(&mut a, &s); a }));
        }
        parts
    }

    /// A stretch is worth moving pages for when much is drawn over each of
    /// them. The kernels can draw everything, so the others join them.
    fn merge_stretches(&self, parts: &mut Vec<Stretch>) {
        for s in parts.iter_mut().filter(|s| s.canvas) {
            let pages = self.batch_pages(s.from, s.to, s.rect);
            // Colours and depths in the same place: only one sheet can have it.
            if s.color && s.depth && pages[COLOR].hits(&pages[DEPTH]) {
                s.canvas = false;
                continue;
            }
            let c = &self.ctxs[self.prims[self.batch_at(s.from) * PW + 1] as usize * CW..];
            let sheets = [s.color.then(|| self.canvas.find(c[36], c[37].max(1), 0)),
                self.zkey.filter(|_| s.depth).map(|(z, psm)| self.canvas.find(z, c[37].max(1), psm))];
            let new: u32 = (0..2).map(|i| match sheets[i] {
                Some(sheet) => pages[i].whole(7).without(&sheet.map_or(Set::default(), |i| self.canvas.sheet(i).have)).count(),
                None => 0,
            }).sum();
            if new == 0 { continue; }
            // What the kernels would want back first.
            let late: u32 = self.canvas.sheets.iter().flatten().map(|sheet| {
                let mut used = self.breads.whole(sheet.parts());
                for p in &pages { used.add(&p.whole(sheet.parts())); }
                used.both(&sheet.late).count()
            }).sum();
            s.canvas = s.area + 64 * (s.to - s.from) as u64 + 340 * u64::from(late) >= 512 * u64::from(new) + 1024;
        }
        let mut out: Vec<Stretch> = Vec::with_capacity(parts.len());
        for s in parts.drain(..) {
            match out.last_mut() {
                Some(l) if l.canvas == s.canvas && !(s.canvas && s.fresh) => join(l, &s),
                _ => out.push(s),
            }
        }
        *parts = out;
    }

    /// Whether every sample of the primitives passes the alpha test.
    fn passes(&self, s: &Series, c: &[u32; CW]) -> bool {
        let (test, bound) = (c[34] >> 1 & 7, c[34] >> 4 & 255);
        let least = match test {
            5 => bound,
            6 => bound + 1,
            7 if bound == 0 => 1,
            _ => return false,
        };
        self.alphas_of(s, c)[0] >= least
    }

    /// Pages a stretch covers whatever was there: in the lower 24 bits, in
    /// all bits, in depth.
    fn covered(&mut self, s: &Stretch) -> [Set; 3] {
        let mut out = [Set::default(); 3];
        let mut touched = Set::default();
        self.canvas.tiles.resize(512, [0; 3]);
        for i in s.from..s.to {
            let at = self.batch_at(i);
            let p: [u32; PW] = self.prims[at * PW..][..PW].try_into().unwrap();
            if p[0] != 6 { continue; }
            let Some(look) = self.canvas.styles[p[1] as usize].flatten().and_then(|s| s.plain()) else { continue };
            let c = &self.ctxs[p[1] as usize * CW..][..CW];
            let v = |i: usize| p[i] as i32;
            // The native pixels it fills, and of those whole tiles.
            let span = |a: i32, b: i32, lo: u32, hi: u32| {
                let first = ((a.min(b) + 15) >> 4).max(lo as i32);
                let end = ((a.max(b) + 15) >> 4).min(hi as i32 + 1);
                ((first + 7) >> 3, end >> 3)
            };
            let (x0, x1) = span(v(4), v(14), c[29], c[30]);
            let (y0, y1) = span(v(5), v(15), c[31], c[32]);
            let mut mark = |base: u32, lines: i32, planes: [bool; 3]| {
                let (tall, width) = (lines / 8, c[37].max(1));
                for py in y0.max(0) / tall..=(y1 - 1).max(-1).div_euclid(tall) {
                    for px in x0.max(0) / 8..=(x1 - 1).max(-1).div_euclid(8) {
                        let mut m = 0u64;
                        for y in (y0 - py * tall).max(0)..(y1 - py * tall).min(tall) {
                            for x in (x0 - px * 8).max(0)..(x1 - px * 8).min(8) { m |= 1 << (y * 8 + x); }
                        }
                        let page = (base + py as u32 * width + px as u32) & 511;
                        touched.put(page);
                        for (t, _) in self.canvas.tiles[page as usize].iter_mut().zip(planes).filter(|(_, on)| *on) { *t |= m; }
                    }
                }
            };
            if x1 <= x0 || y1 <= y0 { continue; }
            let written = look >> CHANNELS & 15;
            if written != 0 { mark(c[36], 32, [written & 7 == 7, written & 8 != 0, false]); }
            if look & DEPTH_WRITE != 0 { mark(c[40], if c[41] & 2 != 0 { 64 } else { 32 }, [false, false, true]); }
        }
        let deep = if self.zkey.is_some_and(|z| z.1 & 2 != 0) { !0 } else { 0xffff_ffff };
        for page in touched.list() {
            let t = std::mem::take(&mut self.canvas.tiles[page as usize]);
            if t[0] == 0xffff_ffff { out[0].put(page); if t[1] == t[0] { out[1].put(page); } }
            if t[2] == deep { out[2].put(page); }
        }
        out
    }

    /// Texels the primitives read, both ends included. `None` if they are not
    /// a plain rectangle of the texture.
    fn footprint(&self, first: usize, n: usize, c: &[u32; CW]) -> Option<[u32; 4]> {
        texels(self.prims[first * PW..][..n * PW].chunks_exact(PW).flat_map(|p| {
            (4..if p[0] == 6 { 24 } else { 34 }).step_by(10).map(|v| [p[v + 5], p[v + 6], p[v + 7], p[v + 8], p[v + 9]])
        }), c, self.k)
    }

    /// The sheet the texture of `n` primitives lies in, if there is one.
    fn leaf(&mut self, first: usize, n: usize, c: &[u32; CW]) -> Option<Leaf> {
        let deep = match c[3] {
            0 | 1 | 0x1b | 0x24 | 0x2c => false,
            0x30 | 0x31 => true,
            _ => return None,
        };
        let (bp, bw) = (c[22] & 0xffff, (c[22] >> 16).max(1));
        if bp & 31 != 0 || mipmapped(c) { return None; }
        // Native texels and a sprite in perspective are left to the kernels'
        // way of reading.
        let prims = self.prims[first * PW..][..n * PW].chunks_exact(PW);
        if prims.clone().any(|p| p[3] & 0x170 != 0 || p[0] == 6 && c[0] & 16 == 0 && p[11] != p[21]) { return None; }
        let [x0, y0, x1, y1] = self.footprint(first, n, c)?;
        // Pages of the sheet from its place `(ox, oy)` on.
        let pages = |s: &Sheet, ox: u32, oy: u32, x1: u32, y1: u32| {
            let mut out = Set::default();
            for y in y0 / 32..=y1 / 32 {
                for x in x0 / 64..=x1 / 64 { out.put(s.base + (oy + y) * s.width + ox + x); }
            }
            out
        };
        // A filter that looks one texel beyond the picture gets its edge.
        let within = |v0: u32, v1: u32, page: u32, room: u32| if v1 >= room && v1 % page == 0 && v1 > v0 { v1 - 1 } else { v1 };
        let mut best: Option<(u32, usize, [u32; 4])> = None;
        for (i, s) in self.canvas.sheets.iter().enumerate() {
            let Some(s) = s else { continue };
            if (s.psm != 0) != deep || (deep && s.lines() != 32) || (c[3] == 0x30 && s.psm == 0x31) { continue; }
            let off = (bp >> 5).wrapping_sub(s.base) & 511;
            let (ox, oy) = (off % s.width, off / s.width);
            if (ox + 1) * 64 > s.width * 64 || oy * 32 >= s.rows { continue; }
            let (x1, y1) = (within(x0, x1, 64, (s.width - ox) * 64), within(y0, y1, 32, s.rows - oy * 32));
            if !(bw == s.width && ox == 0) && y1 >= 32 { continue; }
            if x1 >= (s.width - ox) * 64 || y1 >= s.rows - oy * 32 { continue; }
            let held = pages(s, ox, oy, x1, y1).both(&s.have).count();
            if held > best.map_or(0, |b| b.0) { best = Some((held, i, [ox, oy, x1, y1])); }
        }
        let (_, i, [ox, oy, mut x1, mut y1]) = best?;
        let s = *self.canvas.sheet(i);
        let missing = |x1: u32, y1: u32| pages(&s, ox, oy, x1, y1).without(&s.have);
        if y1 % 32 == 0 && y1 > y0 && missing(x1, y1 - 1).count() < missing(x1, y1).count() { y1 -= 1; }
        if x1 % 64 == 0 && x1 > x0 && missing(x1 - 1, y1).count() < missing(x1, y1).count() { x1 -= 1; }
        let (need, lack) = (pages(&s, ox, oy, x1, y1), missing(x1, y1));
        if lack.count() * 2 > need.count() { return None; }
        let onto = if deep { [0, s.slot + 1] } else { [s.slot + 1, 0] };
        self.bring(i, &lack, &Set::default(), onto);
        self.canvas.sheet_mut(i).used = self.canvas.clock;
        let at = self.stream.len() as u32;
        let unit = if deep { s.unit() } else { 0.0 };
        self.stream.extend_from_slice(&[ox * 64 | (oy * 32) << 16, unit.to_bits(), x0 | y0 << 16, x1 | y1 << 16]);
        let rect = [ox * 64 + x0, oy * 32 + y0, ox * 64 + x1, oy * 32 + y1].map(|v| v as i32);
        Some(Leaf { sheet: i, at, pages: need, rect })
    }

    /// Where samples that fail the alpha test write less than the others they
    /// are drawn after them. A few primitives, like those of a display, are
    /// cut into groups so that none of these samples lands on a later
    /// primitive that would have covered it. Within a large mesh it may: its
    /// edges then lie over what the mesh has behind them. `exact`: triangles
    /// fill nothing but the samples between their corners, so that the parts
    /// of a strip do not touch each other.
    fn apart(&self, all: Range<usize>, exact: bool) -> Vec<Range<usize>> {
        if all.len() > 64 { return vec![all]; }
        // The pixels and the depths of a primitive.
        let spot = |i: usize| {
            let (id, mut b) = self.batch[i];
            let p = &self.prims[id as usize * PW..][..PW];
            let corners = if p[0] == 6 { 2 } else { 3 };
            for a in 0..2 {
                let far = (0..corners).map(|n| p[4 + 10 * n + a] as i32).max().unwrap_or(0);
                b[2 + a] = b[2 + a].min((far + 15 >> 4) - 1);
            }
            let z = |n: usize| p[6 + 10 * n];
            let at = [0, 1, 2].map(|n| [p[4 + 10 * n] as i32, p[5 + 10 * n] as i32]);
            if p[0] == 6 { (b, z(1), z(1), None) } else { (b, z(0).min(z(1)).min(z(2)), z(0).max(z(1)).max(z(2)), exact.then_some(at)) }
        };
        let spots: Vec<_> = all.clone().map(spot).collect();
        let mut out = Vec::new();
        let mut start = 0;
        for (j, (b, low, _, at)) in spots.iter().enumerate() {
            let hidden = spots[start..j].iter().any(|(a, _, high, by)| {
                let (x, y) = overlap(a, b);
                x > 0 && y > 0 && low <= high && !at.zip(*by).is_some_and(|(a, b)| beside(&a, &b))
            });
            if hidden {
                out.push(all.start + start..all.start + j);
                start = j;
            }
        }
        out.push(all.start + start..all.end);
        out
    }

    /// Draws a stretch on the canvas.
    fn mesh(&mut self, s: &Stretch, pages: &[Pages; 2]) {
        let k = self.k;
        self.canvas.step();
        let c = self.context(self.batch_at(s.from));
        let (frame, width) = (c[36], c[37].max(1));
        let depth = self.zkey.filter(|_| s.depth);
        // Both textures of a pass have the same size.
        let known = [s.color.then(|| self.canvas.find(frame, width, 0)).flatten(), depth.and_then(|(z, psm)| self.canvas.find(z, width, psm))];
        let rows = known.iter().flatten().map(|&i| self.canvas.sheet(i).rows).fold(lines_for(s.rect[3] as u32 + 1, c[32]), u32::max);
        let own = [s.color.then(|| self.sheet_for(frame, width, 0, rows)), depth.map(|(z, psm)| self.sheet_for(z, width, psm, rows))];
        // Its draws, and the textures to unpack for them.
        let first_cut = self.canvas.cuts.len();
        // For each 256 texels which they are, and of each texture a primitive
        // that has it and where it goes (`unpack_tiles`).
        let (mut table, mut kinds): (Vec<u32>, Vec<u32>) = Default::default();
        let mut next = 0;
        self.canvas.shelf.clear();
        let mut written = 0;
        // What it reads of the picture before: pages, and where.
        let mut need = [Set::default(); 2];
        let mut rects: [Vec<([i32; 4], u32)>; 2] = Default::default();
        // Counts that go down wait for all that go up, and the alpha they write.
        let (mut downs, mut worth): (Vec<Cut>, Option<u32>) = Default::default();
        let start = self.series.partition_point(|t| (t.first + t.count) as usize <= s.from);
        for t in start..self.series.len() {
            let t = self.series[t];
            let boxes: Range<usize> = (t.first as usize).max(s.from)..((t.first + t.count) as usize).min(s.to);
            if boxes.is_empty() { break; }
            let (first, n, quad) = (self.batch_at(boxes.start), boxes.len(), t.shape == 6);
            let [_, place, flags] = t.head;
            let st = self.style_of(&t).expect("a style the canvas has");
            if st.count == 0 { continue; }
            let c = self.context(first);
            let (looks, count) = match st.sure {
                Some(l) if self.passes(&t, &c) => ([l, 0], 1),
                _ => (st.looks, st.count),
            };
            // The canvas stops at the ends of the range: a sum that wraps
            // around first goes up, then down, over all primitives that only
            // count. Of the alpha the last one remains.
            let counts = st.wrap && looks[..count].iter().all(|l| l & (DEPTH_WRITE | OLD) == 0);
            let alphas = counts && looks[..count].iter().any(|l| l & 8 << CHANNELS != 0);
            let alpha = |i: usize| {
                let p = &self.prims[(first + i) * PW..][..PW];
                (if quad { p[18] } else if c[0] & 1 == 0 { p[36] } else { p[8] }) >> 24
            };
            let same = alphas.then(|| alpha(0)).filter(|&a| (1..n).all(|i| alpha(i) == a));
            if !counts {
                downs.drain(..).for_each(|cut| self.canvas.cut(first_cut, cut));
                worth = None;
            } else if alphas && worth.is_some() && worth != same {
                // Another alpha: theirs has to be there before.
                for cut in downs.iter_mut().filter(|cut| cut.look & 8 << CHANNELS != 0) {
                    self.canvas.cut(first_cut, Cut { look: cut.look & !(7 << CHANNELS | MIX_GAIN), ..*cut });
                    cut.look &= !(8 << CHANNELS);
                }
                worth = None;
            }
            worth = same.or(worth);
            let mut tex = texture(&t, &c);
            // The record of the sheet, or where the unpacked texture starts.
            let (mut leaf, mut at) = (0, 0);
            if tex != 0 && place >> 31 == 0 {
                if let Some(l) = self.leaf(first, n, &c) {
                    tex = TEX_SHEET;
                    at = l.at;
                    leaf = self.canvas.number(Some(l.sheet));
                    if let Some(plane) = own.iter().position(|&o| o == Some(l.sheet)) {
                        leaf = SELF + plane as u32;
                        need[plane].add(&l.pages);
                        rects[plane].push((l.rect, 15));
                    }
                } else {
                    self.settle(Some(&texture_pages(&c)));
                }
            } else if tex != 0 && c[4].max(c[5]) <= 10 && levels_unpack(t.shape, &c) {
                // Only an indexed texture has a palette.
                let palette = if matches!(c[3], 0x13 | 0x14 | 0x1b | 0x24 | 0x2c) { u32::MAX } else { 0xff00_0000 };
                let key = [c[1] | c[2] << 14 | c[3] << 20 | c[8] << 26, c[4] | c[5] << 4 | c[9] << 8 | c[43] << 16 | c[44] << 24,
                    c[45], place & palette, c[22]];
                let whole = 1u32 << (c[4] + c[5]);
                let levels = if mipmapped(&c) { c[17] } else { 0 };
                let size: u32 = (0..=levels).map(|l| whole >> (2 * l)).sum();
                let tiles: u32 = (0..=levels).map(|l| (whole >> (2 * l)).div_ceil(256)).sum();
                let area = |b: &[i32; 4]| ((b[2] - b[0] + 1) * (b[3] - b[1] + 1)) as u32;
                // The other levels are part of what it is.
                let key = (key, if levels == 0 { [0; 7] } else { std::array::from_fn(|l| match l { 0 => levels, l if l as u32 <= levels => c[22 + l], _ => 0 }) });
                let start = match self.canvas.shelf.get(&key) {
                    Some(&start) => start,
                    None if next + size > ROOM - 1 || table.len() as u32 + tiles > 65535 => 0,
                    // A sprite may want only a small part.
                    None if quad && self.batch[boxes.clone()].iter().map(|(_, b)| area(b)).sum::<u32>() < size / 4 => 0,
                    None => {
                        let texture = kinds.len() as u32 / 2;
                        for l in 0..=levels {
                            table.extend((0..(whole >> (2 * l)).div_ceil(256)).map(|tile| texture << 16 | l << 13 | tile));
                        }
                        next += size;
                        let start = next - size + 1;
                        self.canvas.shelf.insert(key, start);
                        kinds.extend([first as u32, start]);
                        start
                    }
                };
                at = start;
                if start == 0 { tex = TEX_ANY; }
            }
            if tex == TEX_ANY && place & F_DITHERED != 0 { tex |= UNDITHER; }
            let scissor = [c[29] * k, c[31] * k, (c[30] + 1 - c[29]) * k, (c[32] + 1 - c[31]) * k];
            // Flat opaque panels fill the native pixels they cover.
            let panel = !quad && flags & 128 == 0;
            let groups = if count == 2 { self.apart(boxes.clone(), !quad && !panel) } else { vec![boxes.clone()] };
            for group in groups {
                let (first, n) = (first + group.start - boxes.start, group.len());
                for look in &looks[..count] {
                    let look = look | tex | if quad { QUAD } else { 0 };
                    written |= look;
                    let old = if look & OLD != 0 { SELF } else { 0 };
                    let mut cut = Cut { look, first: first as u32, count: n as u32, instance: at << 1, reads: [leaf, old], scissor };
                    if st.wrap {
                        let mixed = alphas && same.is_none();
                        let sums = if mixed { look & !(8 << CHANNELS) } else { look };
                        for i in 0..n {
                            let p = &self.prims[(first + i) * PW..][..PW];
                            let less = takes_away(p, &c, st.channels()) == Some(true);
                            let cut = Cut { look: sums & !MIX_GAIN | if less { MIX_LESS } else { MIX_COVER }, first: (first + i) as u32, count: 1, ..cut };
                            if less && counts { downs.push(cut); } else { self.canvas.cut(first_cut, cut); }
                        }
                        if !mixed { continue; }
                        cut.look = look & !(7 << CHANNELS | MIX_GAIN);
                    }
                    if panel { self.canvas.cut(first_cut, Cut { instance: cut.instance | 1, ..cut }); }
                    self.canvas.cut(first_cut, cut);
                }
            }
        }
        downs.drain(..).for_each(|cut| self.canvas.cut(first_cut, cut));
        if !table.is_empty() {
            let mut p = [0; 16];
            (p[1], p[13]) = (k, self.stream.len() as u32);
            self.ops.push(Op { kernel: Kernel::Unpack, p, groups: table.len() as u32 });
            self.stream.append(&mut table);
            self.stream.append(&mut kinds);
            self.cache_words = self.cache_words.max(next);
        }
        if self.canvas.cuts.len() == first_cut { return; }
        let onto = own.map(|i| self.canvas.number(i));
        if let (Some(i), Some((r, read))) = (own[COLOR], s.old) {
            let frame = *self.canvas.sheet(i);
            let mut near = Pages::default();
            rect_pages(&mut near, frame.base * 32, width, 0, r[0] as u32, r[1] as u32, r[2] as u32, r[3] as u32);
            need[COLOR].add(&near.whole(7));
            rects[COLOR].push((r, read));
        }
        let all: [Set; 2] = std::array::from_fn(|plane| own[plane].map_or(Set::default(), |i| pages[plane].whole(self.canvas.sheet(i).parts())));
        let fresh = (0..2).any(|plane| own[plane].is_some_and(|i| all[plane].without(&self.canvas.sheet(i).have).any()));
        let full = if fresh { self.covered(s) } else { Default::default() };
        let wrote = [written >> CHANNELS & 15 != 0, written & DEPTH_WRITE != 0];
        let none = Set::default();
        for plane in [COLOR, DEPTH] {
            let Some(i) = own[plane] else { continue };
            let deep = self.canvas.sheet(i).psm == 0x31;
            let (low, whole) = if plane == COLOR { (full[0], full[1]) } else { (full[2], if deep { none } else { full[2] }) };
            if wrote[plane] { self.claim(i, &all[plane], &low, &whole); }
            let skip = if plane == COLOR { full[1] } else { full[2] };
            self.bring(i, &all[plane], &skip.without(&need[plane]), onto);
            if need[plane].any() {
                let missing = need[plane];
                self.bring(i, &missing, &none, onto);
                let slot = self.shoot(i, &need[plane], &rects[plane]);
                for cut in &mut self.canvas.cuts[first_cut..] {
                    for r in cut.reads.iter_mut().filter(|r| **r == SELF + plane as u32) { *r = slot + 1; }
                }
            }
            if wrote[plane] { self.drew(i, &all[plane], s.rect, if plane == COLOR { written >> CHANNELS & 15 } else { 15 }); }
        }
        self.draw(onto, own[DEPTH].map(|i| *self.canvas.sheet(i)), first_cut);
    }

    /// The op for the cuts from `first_cut` on.
    fn draw(&mut self, onto: [u32; 2], depth: Option<Sheet>, first_cut: usize) {
        let k = self.k;
        // Steps of a native pixel in which corners and samples are whole.
        let shared = k.trailing_zeros().min(4);
        let mut p = [0; 16];
        p[1] = k;
        (p[2], p[3]) = depth.map_or((0, u32::MAX), |s| (s.unit().to_bits(), s.top()));
        (p[5], p[6]) = (k >> shared, 4 - shared);
        (p[8], p[9]) = (onto[0], onto[1]);
        (p[10], p[11]) = (first_cut as u32, (self.canvas.cuts.len() - first_cut) as u32);
        self.ops.push(Op { kernel: Kernel::Mesh, p, groups: 1 });
    }

    // ------------------------------------------- depth buffers as pictures

    /// The sheet of 24-bit depths a buffer lies in, and how many lines further
    /// down.
    fn deep_place(&self, base: u32, width: u32, bottom: u32) -> Option<(usize, u32)> {
        self.canvas.sheets.iter().enumerate().find_map(|(i, s)| {
            let s = s.as_ref().filter(|s| s.psm == 0x31 && s.width == width)?;
            let off = base.wrapping_sub(s.base) & 511;
            (off % width == 0 && off / width * 32 + bottom <= s.rows).then_some((i, off / width * 32))
        })
    }

    /// Sprites of one colour, side by side, that clear a depth buffer as a
    /// frame which lies there, often together with the depth buffer the sprite
    /// itself has. Returns how many were drawn.
    fn flood(&mut self, from: usize) -> usize {
        let first = self.batch_at(from);
        let p: [u32; PW] = self.prims[first * PW..][..PW].try_into().unwrap();
        if p[0] != 6 { return 0; }
        let c = self.context(first);
        let te = c[34];
        let deep = te & 0x10000 != 0 && c[42] == 0;
        if c[0] != 0 || !over_depths(&c) || c[37] * 64 * self.k > SIDE || (deep && c[41] != 0x31) { return 0; }
        // Sprites that go on where the last one ends.
        let mut n = 0;
        let mut end = p[4];
        for &(id, _) in &self.batch[from..] {
            let q = &self.prims[id as usize * PW..][..PW];
            if q[0] != 6 || q[1] != p[1] || q[4] != end || q[5] != p[5] || q[15] != p[15] || (q[14] as i32) <= end as i32
                || (q[15] as i32) <= q[5] as i32 || q[16] != p[16] || q[18] != p[18] { break; }
            end = q[14];
            n += 1;
        }
        if n == 0 { return 0; }
        let width = c[37].max(1);
        let edge = |v: u32, lo: u32, hi: u32| ((v as i32 + 15) >> 4).clamp(lo as i32, hi as i32 + 1) as u32;
        let rect = [edge(p[4], c[29], c[30]), edge(p[5], c[31], c[32]), edge(end, c[29], c[30]).min(width * 64), edge(p[15], c[31], c[32])];
        if rect[0] >= rect[2] || rect[1] >= rect[3] { return n; }
        let whole = rect[0] % 64 == 0 && rect[2] % 64 == 0 && rect[1] % 32 == 0 && rect[3] % 32 == 0;
        // As a picture the pixels of a page lie in another order.
        if c[38] == 1 && !whole { return 0; }
        let pages = |base: u32| {
            let mut out = [Set::default(); 2];
            for y in rect[1] / 32..rect[3].div_ceil(32) {
                for x in rect[0] / 64..rect[2].div_ceil(64) {
                    let page = base + y * width + x;
                    out[0].put(page);
                    let inside = x * 64 >= rect[0] && (x + 1) * 64 <= rect[2] && y * 32 >= rect[1] && (y + 1) * 32 <= rect[3];
                    if inside { out[1].put(page); }
                }
            }
            out
        };
        if width * rect[3].div_ceil(32) > 512 { return 0; }
        let near = self.deep_place(c[36], width, rect[3]);
        if c[38] == 1 && !near.is_some_and(|(i, _)| self.canvas.sheet(i).have.both(&pages(c[36])[0]).any()) { return 0; }
        self.canvas.step();
        let rows = lines_for(rect[3], c[32]);
        let (i, down) = near.unwrap_or_else(|| (self.sheet_for(c[36], width, 0x31, rows), 0));
        self.canvas.sheet_mut(i).used = self.canvas.clock;
        self.fill_depth(i, down, from, n, &c, p[18] & 0xff_ffff, &pages(c[36]));
        if deep {
            let (i, down) = self.deep_place(c[40], width, rect[3]).unwrap_or_else(|| (self.sheet_for(c[40], width, 0x31, rows), 0));
            self.canvas.sheet_mut(i).used = self.canvas.clock;
            self.fill_depth(i, down, from, n, &c, p[16].min(0xff_ffff), &pages(c[40]));
        }
        n
    }

    /// Fills the rectangles of `n` sprites, `down` lines further down, with
    /// one depth.
    #[allow(clippy::too_many_arguments)]
    fn fill_depth(&mut self, i: usize, down: u32, from: usize, n: usize, c: &[u32; CW], z: u32, pages: &[Set; 2]) {
        let ctx = self.canvas.fill.unwrap_or_else(|| {
            let mut w = [0; CW];
            (w[30], w[32], w[34], w[39], w[41], w[52]) = (2047, 2047, 0x30000, u32::MAX, 0x31, 1);
            self.ctxs.extend_from_slice(&w);
            (self.ctxs.len() / CW) as u32 - 1
        });
        self.canvas.fill = Some(ctx);
        let first = (self.prims.len() / PW) as u32;
        for j in from..from + n {
            let q: [u32; PW] = self.prims[self.batch_at(j) * PW..][..PW].try_into().unwrap();
            let mut w = [0; PW];
            (w[0], w[1], w[6], w[16]) = (6, ctx, z, z);
            (w[4], w[5], w[14], w[15]) = (q[4], q[5] + down * 16, q[14], q[15] + down * 16);
            self.prims.extend_from_slice(&w);
        }
        self.claim(i, &pages[0], &pages[1], &Set::default());
        let onto = [0, self.canvas.number(Some(i))];
        self.bring(i, &pages[0], &pages[1], onto);
        let k = self.k;
        let scissor = [c[29] * k, (c[31] + down) * k, (c[30] + 1 - c[29]) * k, (c[32] + 1 - c[31]) * k];
        let first_cut = self.canvas.cuts.len();
        self.canvas.cuts.push(Cut { look: QUAD | DEPTH_WRITE, first, count: n as u32, instance: 0, reads: [0; 2], scissor });
        self.drew(i, &pages[0], [0, 0, 2047, 2047], 15);
        self.draw(onto, Some(*self.canvas.sheet(i)), first_cut);
    }

    /// Every depth of `pages` as sprite `prim` changes it.
    fn turn_depth(&mut self, i: usize, pages: &Set, prim: u32) {
        let onto = [0, self.canvas.number(Some(i))];
        self.claim(i, pages, &Set::default(), &Set::default());
        self.bring(i, pages, &Set::default(), onto);
        let s = *self.canvas.sheet(i);
        let to = self.slot(s.room(self.k));
        let cells: Vec<_> = s.have.list().map(|p| [s.cell(p), s.cell(p), 0, u32::from(pages.has(p)) << 3]).collect();
        self.carry([0, to + 1], &s, &cells, (s.slot + 1, s.width), (0, 1), s.unit(), Some(prim), 0);
        self.canvas.spent.push(s.slot);
        self.canvas.sheet_mut(i).slot = to;
        self.drew(i, pages, [0, 0, 2047, 2047], 15);
    }

    /// A batch that changes every depth in the same way, as a frame that lies
    /// over the depth buffer, is noted until its pages are complete.
    fn note_turn(&mut self) -> bool {
        let first = self.batch[0].0 as usize;
        let c = self.context(first);
        let p: [u32; PW] = self.prims[first * PW..][..PW].try_into().unwrap();
        if p[0] != 6 || c[0] != 8 || !over_depths(&c) || c[52] == 0 || c[53] != 0
            || (c[34] & 0x10000 != 0 && c[42] == 0) || c[37] * 64 * self.k > SIDE { return false; }
        let (base, width) = (c[36], c[37].max(1));
        // Tiles, inside the scissor.
        let mut tiles: Vec<[u32; 4]> = Vec::with_capacity(self.batch.len());
        for &(i, _) in &self.batch {
            let q = &self.prims[i as usize * PW..][..PW];
            let even = |v: u32, lo: u32, hi: u32| Some((v as i32 >> 4).clamp(lo as i32, hi as i32 + 1) as u32).filter(|t| v % 16 == 0 && t % 8 == 0);
            let (Some(x0), Some(y0), Some(x1), Some(y1)) = (even(q[4], c[29], c[30]), even(q[5], c[31], c[32]), even(q[14], c[29], c[30]), even(q[15], c[31], c[32]))
                else { return false };
            if q[0] != 6 || q[18] != p[18] || self.context(i as usize) != c || x1 > width * 64 || width * y1.div_ceil(32) > 512 { return false; }
            tiles.push([x0 / 8, y0 / 8, x1 / 8, y1 / 8]);
        }
        let bottom = tiles.iter().map(|t| t[3] * 8).max().unwrap_or(0);
        let mut pages = Set::default();
        let each = |t: &[u32; 4], f: &mut dyn FnMut(u32, u32)| for y in t[1]..t[3] {
            for x in t[0]..t[2] { f((base + y / 4 * width + x / 8) & 511, 1 << (y % 4 * 8 + x % 8)); }
        };
        for t in &tiles { each(t, &mut |page, _| pages.put(page)); }
        if !self.deep_place(base, width, bottom).is_some_and(|(i, _)| self.canvas.sheet(i).have.both(&pages).any()) { return false; }
        // Another one, or the same one again.
        let m = &self.canvas.moves;
        let again = tiles.iter().any(|t| { let mut hit = false; each(t, &mut |page, bit| hit |= m.tiles.get(&page).is_some_and(|v| v & bit != 0)); hit });
        let other = m.prim.is_some_and(|q| self.prims[q as usize * PW + 18] != p[18] || self.context(q as usize) != c);
        if !m.turns || again || other { self.resolve(); }
        let m = &mut self.canvas.moves;
        m.turns = true;
        m.prim.get_or_insert(first as u32);
        m.touched.add(&pages);
        for t in &tiles { each(t, &mut |page, bit| *m.tiles.entry(page).or_default() |= bit); }
        if !m.onto.contains(&(base, width, bottom)) { m.onto.push((base, width, bottom)); }
        m.batches.push(self.batch.clone());
        true
    }

    /// The changes noted, if they are whole pages of one sheet.
    fn turn_noted(&mut self, m: &Moves) -> bool {
        let bottom = m.onto.iter().map(|o| o.2).max().unwrap_or(0);
        if m.tiles.values().any(|&t| t != u32::MAX) { return false; }
        let Some((i, _)) = self.deep_place(m.onto[0].0, m.onto[0].1, bottom) else { return false };
        self.canvas.step();
        self.canvas.sheet_mut(i).used = self.canvas.clock;
        self.turn_depth(i, &m.touched, m.prim.expect("a sprite that turns depths"));
        true
    }

    // ------------------------------------------------ bytes of whole pages

    /// A batch that only moves bytes within words is noted for later.
    fn note_moves(&mut self) -> bool {
        let k = self.k;
        if !self.relaxed || k < 3 || self.batch.len() > 64 { return false; }
        if self.note_turn() { return true; }
        let mut ops: Vec<[u32; 16]> = Vec::with_capacity(self.batch.len());
        for &(i, _) in &self.batch {
            let p = &self.prims[i as usize * PW..][..PW];
            let c = &self.ctxs[p[1] as usize * CW..][..CW];
            let Some(Op { p, .. }) = surfaces::channel(p, c, k) else { return self.note_palette() };
            // Whole pages, and each byte within the same word of a page.
            if (p[4] ^ p[5]) & 0x30 != 0 || p[6] % 64 != 0 || p[10] % 32 != 0 { return false; }
            ops.push(p);
        }
        if self.canvas.moves.turns { self.resolve(); }
        let m = &mut self.canvas.moves;
        for p in &ops {
            let (dst, src) = (p[8] / 32 + p[4] / 64, p[10] / 32 + p[5] / 64);
            let (to, by) = ((p[4] >> 2 & 2) + 1, (p[5] >> 2 & 2) + 1);
            let key = [dst, p[9], src, p[11], p[6], to | by << 2 | p[12] << 4];
            let mut columns = 1 << (p[4] >> 4 & 3);
            if let Some((one, seen)) = m.part.take() {
                m.torn |= one != key;
                columns |= seen;
            }
            for y in 0..p[6] / 64 {
                let (d, s) = ((dst + y * p[9]) & 511, (src + y * p[11]) & 511);
                m.touched.put(d);
                m.touched.put(s);
                if columns != 15 { continue; }
                let from = if p[12] != 0 { Byte { page: s, byte: by, deep: true, map: false } } else { m.now(s)[by as usize] };
                let mut word = m.now(d);
                word[to as usize] = from;
                m.pages.insert(d, word);
            }
            if columns != 15 { m.part = Some((key, columns)); }
            for (list, layout) in [(&mut m.onto, (p[8] / 32, p[9], p[6] / 2)), (&mut m.from, (p[10] / 32, p[11], p[6] / 2))] {
                if !list.contains(&layout) { list.push(layout); }
            }
        }
        m.batches.push(self.batch.clone());
        true
    }

    /// The same for an alpha channel that goes through a palette.
    fn note_palette(&mut self) -> bool {
        let first = self.batch[0].0;
        let same = |a: &[u32], b: &[u32]| a[1..3] == b[1..3] && a[18] == b[18];
        let words = |i: u32| &self.prims[i as usize * PW..][..PW];
        let p = words(first);
        let c = &self.ctxs[p[1] as usize * CW..][..CW];
        let even = |p: &[u32]| (p[4] | p[5] | p[14] | p[15]) % 128 == 0;
        if self.batch.iter().any(|&(i, _)| !same(words(i), p) || !even(words(i)) || !surfaces::alpha_map(words(i), c)) { return false; }
        // The next strip of the same one? The context may be a new one.
        let other = self.canvas.moves.prim.is_some_and(|q| {
            let q = words(q);
            q[2] != p[2] || q[18] != p[18] || self.ctxs[q[1] as usize * CW..][..CW] != *c
        });
        let (base, width) = (c[36], c[37].max(1));
        if other || self.canvas.moves.turns { self.resolve(); }
        let m = &mut self.canvas.moves;
        m.prim.get_or_insert(first);
        for &(i, _) in &self.batch {
            let p = &self.prims[i as usize * PW..][..PW];
            let (x0, y0, x1, y1) = (p[4] / 128, p[5] / 128, p[14] / 128, p[15] / 128);
            for y in y0..y1 {
                for x in x0..x1 {
                    let page = (base + y / 4 * width + x / 8) & 511;
                    let tiles = m.tiles.entry(page).or_default();
                    *tiles |= 1 << (y % 4 * 8 + x % 8);
                    m.touched.put(page);
                    if *tiles == u32::MAX {
                        let mut word = m.now(page);
                        word[3].map = true;
                        m.pages.insert(page, word);
                    }
                }
            }
            let layout = (base, width, p[15] / 16);
            if !m.onto.contains(&layout) { m.onto.push(layout); }
        }
        m.batches.push(self.batch.clone());
        true
    }

    /// Does the moves noted: on the sheets, else with the kernels.
    pub(super) fn resolve(&mut self) {
        if self.canvas.moves.batches.is_empty() { return; }
        let m = std::mem::take(&mut self.canvas.moves);
        let done = if m.turns { self.turn_noted(&m) } else { self.move_bytes(&m) };
        if done { return; }
        let mut pages = Pages::default();
        for p in m.touched.list() { pages.set(p, 7); }
        self.settle(Some(&pages));
        self.leave(&pages);
        let (batch, feedback) = (std::mem::take(&mut self.batch), self.feedback.take());
        for b in m.batches {
            self.batch = b;
            self.bin_kernels();
        }
        (self.batch, self.feedback) = (batch, feedback);
    }

    fn move_bytes(&mut self, m: &Moves) -> bool {
        if m.torn || m.part.is_some() || m.tiles.values().any(|&t| t != u32::MAX) { return false; }
        self.canvas.step();
        let mut left: Set = Set::default();
        for &p in m.pages.keys() { left.put(p); }
        // The sheets written.
        let mut onto: Vec<(usize, Set)> = Vec::new();
        for &(base, width, rows) in &m.onto {
            let mut pages = Set::default();
            if width == 0 || width * 64 * self.k > SIDE || width * rows.div_ceil(32) > 512 { return false; }
            for p in 0..width * rows.div_ceil(32) { pages.put(base + p); }
            let pages = pages.both(&left);
            if !pages.any() { continue; }
            left = left.without(&pages);
            onto.push((self.sheet_for(base, width, 0, lines_for(rows, 0)), pages));
        }
        if left.any() { return false; }
        for (i, pages) in &onto {
            let number = self.canvas.number(Some(*i));
            self.bring(*i, pages, &Set::default(), [number, 0]);
        }
        // Where the bytes are.
        let mut sources: BTreeMap<(u32, bool), usize> = BTreeMap::new();
        let mut lots: Vec<(usize, Set)> = Vec::new();
        for (d, word) in &m.pages {
            for (n, b) in word.iter().enumerate() {
                if (b.page, b.byte, b.deep) == (*d, n as u32, false) || sources.contains_key(&(b.page, b.deep)) { continue; }
                let kind = |s: &Sheet| if b.deep { s.lines() == 32 && s.psm != 0 && (b.byte < 3 || s.psm == 0x30) } else { s.psm == 0 };
                let sheets = &self.canvas.sheets;
                let i = sheets.iter().position(|s| s.as_ref().is_some_and(|s| kind(s) && s.have.has(b.page))).or_else(|| {
                    // Where it belongs.
                    sheets.iter().position(|s| s.as_ref().is_some_and(|s| kind(s) && b.deep && s.cell(b.page) < s.width * s.rows / 32))
                });
                let i = match i {
                    Some(i) => i,
                    None if b.deep => return false,
                    None => {
                        let cells = |&&(base, width, rows): &&Layout| (b.page.wrapping_sub(base) & 511) < width * rows.div_ceil(32);
                        let Some(&(base, width, rows)) = m.from.iter().find(cells) else { return false };
                        if width == 0 || width * 64 * self.k > SIDE || width * rows.div_ceil(32) > 512 { return false; }
                        self.sheet_for(base, width, 0, lines_for(rows, 0))
                    }
                };
                self.canvas.sheet_mut(i).used = self.canvas.clock;
                match lots.iter_mut().find(|l| l.0 == i) {
                    Some(l) => l.1.put(b.page),
                    None => { let mut one = Set::default(); one.put(b.page); lots.push((i, one)); }
                }
                sources.insert((b.page, b.deep), i);
            }
        }
        for (i, pages) in lots {
            let number = self.canvas.number(Some(i));
            self.bring(i, &pages, &Set::default(), if self.canvas.sheet(i).psm != 0 { [0, number] } else { [number, 0] });
        }
        // A sheet somebody reads goes into another texture and stays as it
        // was until all is done.
        let read: Vec<bool> = onto.iter().map(|(i, pages)| sources.iter().any(|((_, deep), s)| !deep && s == i)
            || m.pages.iter().any(|(&p, w)| pages.has(p) && w.iter().enumerate().any(|(n, b)| b.map && (b.page, b.byte, b.deep) == (p, n as u32, false)))).collect();
        let before: Vec<Sheet> = onto.iter().map(|(i, _)| *self.canvas.sheet(*i)).collect();
        for (i, pages) in &onto { self.claim(*i, pages, &Set::default(), &Set::default()); }
        for turned in [true, false] {
            for (j, (i, pages)) in onto.iter().enumerate().filter(|(j, _)| read[*j] == turned) {
                let s = before[j];
                let (mut leaf, mut deep) = (if turned { Some(s) } else { None }, None);
                let mut groups: BTreeMap<u32, Vec<[u32; 4]>> = BTreeMap::new();
                for page in if turned { s.have } else { *pages }.list() {
                    let cell = s.cell(page);
                    // By the page of the sheet they are out of: channels,
                    // place in the depth sheet, bytes.
                    let mut parts: BTreeMap<u32, (u32, u32, u32)> = BTreeMap::new();
                    for (n, b) in m.now(page).iter().enumerate() {
                        let own = (b.page, b.byte, b.deep) == (page, n as u32, false);
                        if own && !b.map && !turned { continue; }
                        let from = if own { s } else {
                            let i = sources[&(b.page, b.deep)];
                            onto.iter().position(|o| o.0 == i).map_or_else(|| *self.canvas.sheet(i), |j| before[j])
                        };
                        let one = if b.deep { &mut deep } else { &mut leaf };
                        if one.is_some_and(|o: Sheet| o.slot != from.slot) { return false; }
                        *one = Some(from);
                        let near = from.cell(b.page);
                        let part = parts.entry(if b.deep { u32::MAX } else { near }).or_default();
                        part.0 |= 1 << n;
                        if b.deep { part.1 = near; }
                        part.2 |= (b.byte | u32::from(b.deep) << 2 | u32::from(b.map) << 3) << (4 * n);
                    }
                    for (near, (channels, below, bytes)) in parts {
                        groups.entry(channels).or_default().push([cell, if near == u32::MAX { 0 } else { near }, below, bytes]);
                    }
                }
                let to = if turned { self.slot(s.room(self.k)) } else { s.slot };
                let name = |s: Option<Sheet>| s.map_or((0, 1), |s| (s.slot + 1, s.width));
                for (channels, cells) in groups {
                    self.carry([to + 1, 0], &s, &cells, name(leaf), name(deep), deep.map_or(0.0, |s| s.unit()), m.prim, channels);
                }
                if turned {
                    self.canvas.spent.push(s.slot);
                    self.canvas.sheet_mut(*i).slot = to;
                }
                self.drew(*i, pages, [0, 0, 2047, 2047], 15);
            }
        }
        true
    }
}

/// A sprite that changes a buffer of 24-bit depths as if it were a frame.
fn over_depths(c: &[u32]) -> bool {
    let te = c[34];
    c[35] == 0 && c[54] == 0 && matches!(c[38], 1 | 0x31) && c[39] & 0xff_ffff == 0 && te & 0x4000 == 0
        && (te & 1 == 0 || te >> 1 & 7 == 1) && (te & 0x10000 == 0 || te >> 17 & 3 == 1)
}

/// Adds a stretch to the one before it.
fn join(l: &mut Stretch, s: &Stretch) {
    l.to = s.to;
    l.rect = around(l.rect, s.rect);
    l.area += s.area;
    l.color |= s.color;
    l.depth |= s.depth;
    l.old = match (l.old, s.old) {
        (Some((a, x)), Some((b, y))) => Some((around(a, b), x | y)),
        (a, b) => a.or(b),
    };
}

// ---------------------------------------------------------------- device

/// Layouts, shader and pipelines, one set per process.
pub(super) struct Programs {
    device: Device,
    pub layout: BindGroupLayout,
    links: BindGroupLayout,
    draw: PipelineLayout,
    module: ShaderModule,
    /// For the looks with `UNDITHER`, made for the first of them.
    undither: std::sync::OnceLock<ShaderModule>,
    settle: ComputePipeline,
    looks: Mutex<HashMap<u32, RenderPipeline>>,
    cache: Option<PipelineCache>,
    /// Pipelines the cache on disk does not have.
    pub made: AtomicU32,
    /// Whether to print looks that are made from now on.
    tell: AtomicBool,
    /// Bound where a draw reads no texture.
    blank: TextureView,
}

const COLOR_FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;
const DEPTH_FORMAT: TextureFormat = TextureFormat::Depth32Float;

/// The looks games use, made before the first scene: a driver needs a moment
/// for each of them, which would be missing from a field. Others are made
/// when they are first asked for.
fn common_looks() -> Vec<u32> {
    let [all, colors, alpha] = [15, 7, 8].map(|c: u32| c << CHANNELS);
    let both = ON_COLOR | ON_DEPTH;
    let map = CARRY_COLOR | ON_COLOR;
    let mut out = vec![PAGE_COLOR | both, PAGE_COLOR | ON_COLOR, PAGE_DEPTH | both, PAGE_DEPTH | ON_DEPTH,
        map | all, map | all | CARRY_MAP, map | alpha, map | alpha | CARRY_DEEP, map | alpha | CARRY_MAP | CARRY_DEEP,
        CARRY_DEPTH | ON_DEPTH, QUAD | DEPTH_WRITE | ON_DEPTH];
    let shown = [DEPTH_GEQUAL | DEPTH_WRITE, DEPTH_WRITE, DEPTH_GREATER | DEPTH_WRITE, DEPTH_GEQUAL, DEPTH_GREATER, 0];
    let quads = [ON_COLOR, both, both | DEPTH_GEQUAL].map(|on| on | QUAD);
    for channels in [all, colors] {
        for tex in [0, TEX_PLAIN, TEX_ANY, TEX_SHEET] {
            for mix in [0, MIX_COVER] {
                let look = channels | tex | mix;
                out.extend(quads.map(|on| look | on));
                if tex == TEX_SHEET {
                    if mix != 0 { out.extend([ON_COLOR, both | DEPTH_GEQUAL].map(|on| look | on)); }
                    continue;
                }
                out.extend(shown.map(|depth| look | both | depth));
                out.push(look | ON_COLOR);
                if tex == 0 { continue; }
                out.extend(shown[..4].iter().map(|depth| look | both | depth | TEST_PASS));
                out.extend(quads.map(|on| look | on | TEST_PASS));
                out.extend([DEPTH_GEQUAL, 0].map(|depth| look | both | depth | TEST_FAIL));
                if mix != 0 && channels == all { out.extend([DEPTH_GEQUAL, 0].map(|depth| look | both | depth | TEST_BOTH)); }
            }
            if tex != TEX_SHEET {
                out.extend([quads[0], quads[2], both | DEPTH_GEQUAL].map(|on| channels | tex | OLD | SHADED | on));
            }
        }
    }
    let quad = both | QUAD;
    out.extend([quad | all | DEPTH_WRITE, quad | colors | DEPTH_WRITE, quad | DEPTH_WRITE, quad | alpha, quad | alpha | TEX_ANY, quad | alpha | TEX_SHEET]);
    out.extend(SEEN);
    out.sort_unstable();
    out.dedup();
    out
}

/// More of them, seen in games: sums and differences in single channels,
/// picture tests, sprites cut out of sheets or with a depth of their own.
/// `ARUANPS2_LOOKS` prints the ones a game needs that are not made yet.
const SEEN: [u32; 65] = [
    0x12080, 0x163e0, 0x30490, 0x304a0, 0x349d1, 0x32600, 0x325c7, 0x327c7, 0x367d6, 0x367d7, 0x307e0, 0x123e7, 0x327dd, 0x32bd2,
    0x333d2, 0x3c7cd, 0x3e7ce, 0x101c7, 0x103dd, 0x123f0, 0x163d6, 0x30471, 0x30472, 0x304b1, 0x304b2, 0x30531, 0x30532, 0x313d3,
    0x323e2, 0x323e7, 0x325d9, 0x325da, 0x331f0, 0x333d1, 0x335d6, 0x337d2, 0x337d5, 0x343d2, 0x343d3, 0x34bd0, 0x3f5c2,
    0x315d4, 0x331d0, 0x333d0, 0x335d2, 0x337d6, 0x369d2, 0x36bd2, 0x327de, 0x12200, 0x317d4,
    0x163d3, 0x307e1, 0x327d9, 0x327da, 0x337c0, 0x337d1, 0x337d3, 0x363d3, 0x367d3, 0x3c7c9, 0x3c7ca, 0x3d7c1, 0x3d7c5, 0x3d7c6,
];

/// Those only one game or another needs, most wanted first. They would make a
/// first start longer for everybody and are made while the game runs.
const LATER: [u32; 86] = [
    0x337d0, 0x3f3c2, 0x123e2, 0x333c2, 0x32bda, 0x331d2, 0x33bc2, 0x33bd6, 0x3d3c2, 0x3e3c2, 0x303d3, 0x307c3, 0x103d5, 0x303d5,
    0x32bd1, 0x32bd9, 0x33bd5, 0x123d7, 0x305d8, 0x323e0, 0x3f7c0, 0x103d6, 0x103e2, 0x301d6, 0x303d6, 0x30602, 0x331c2, 0x333d6,
    0x351d6, 0x357d2, 0x363d6, 0x373d2, 0x377d2, 0x3c5ca, 0x3f7c2, 0x10203, 0x103c3, 0x103c7, 0x143d3, 0x303c3, 0x30603, 0x307d7,
    0x307db, 0x313c3, 0x313d7, 0x317c3, 0x317d3, 0x317d7, 0x357d3, 0x103e1, 0x123e1, 0x301d5, 0x303e1, 0x323e1, 0x329d1, 0x333d5,
    0x335d1, 0x335d5, 0x337c5, 0x347d1, 0x351d5, 0x355d5, 0x357d1, 0x373d1, 0x377d1, 0x3c5c9, 0x121e0, 0x123e0, 0x143d0, 0x161d0,
    0x163d7, 0x301d4, 0x313e0, 0x317c4, 0x321d4, 0x323d7, 0x323f0, 0x325c8, 0x33200, 0x333c3, 0x337c4, 0x33bd0, 0x363d7, 0x37000,
    0x371c0, 0x3f1c0,
];

/// Roughly the seconds a driver needs for one.
fn effort(look: u32) -> f32 {
    match look & 3 {
        _ if look >> 28 != 0 => 0.03,
        TEX_ANY => 0.45,
        TEX_PLAIN => 0.12,
        TEX_SHEET if look & QUAD == 0 => 0.4,
        _ => 0.08,
    }
}

fn sized(binding: u32, visibility: ShaderStages, ty: BufferBindingType, dynamic: Option<u64>) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility,
        ty: BindingType::Buffer { ty, has_dynamic_offset: dynamic.is_some(), min_binding_size: dynamic.and_then(BufferSize::new) },
        count: None,
    }
}

impl Programs {
    pub fn features() -> Features {
        Features::DUAL_SOURCE_BLENDING | Features::SHADER_EARLY_DEPTH_TEST
    }

    pub fn new(device: &Device, common: &BindGroupLayout, scaled: &ShaderModule, source: String, cache: Option<PipelineCache>) -> Self {
        let seen = ShaderStages::VERTEX_FRAGMENT;
        let mut entries: Vec<_> = [0, 1, 2, 3, 4, 5, 6, 8].map(|b| sized(b, seen, BufferBindingType::Storage { read_only: true }, None)).to_vec();
        entries.push(sized(7, seen, BufferBindingType::Uniform, Some(super::OP_BYTES)));
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor { label: Some("GS canvas"), entries: &entries });
        // Depths are read as plain numbers.
        let texture = |binding| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::FRAGMENT | ShaderStages::COMPUTE,
            ty: BindingType::Texture { sample_type: TextureSampleType::Float { filterable: false }, view_dimension: TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let links = device.create_bind_group_layout(&BindGroupLayoutDescriptor { label: Some("GS canvas textures"), entries: &[texture(0), texture(1)] });
        let pipes = |label, groups: &[Option<&BindGroupLayout>]| device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some(label), bind_group_layouts: groups, immediate_size: 0,
        });
        let draw = pipes("GS canvas", &[Some(&layout), Some(&links)]);
        let both = pipes("GS canvas settling", &[Some(common), Some(&links)]);
        let module = device.create_shader_module(ShaderModuleDescriptor { label: Some("GS canvas"), source: ShaderSource::Wgsl(source.into()) });
        let settle = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("settle"),
            layout: Some(&both),
            module: scaled,
            entry_point: Some("settle"),
            cache: cache.as_ref(),
            compilation_options: Default::default(),
        });
        let blank = texture_view(device, &Room { depth: false, width: 1, height: 1 });
        let programs = Programs { device: device.clone(), layout, links, draw, module, undither: Default::default(), settle, looks: Default::default(), cache, made: AtomicU32::new(0), tell: AtomicBool::new(false), blank };
        // The large kernels are on their way at the same time.
        let looks = Mutex::new(common_looks().into_iter());
        let next = || looks.lock().unwrap_or_else(|p| p.into_inner()).next();
        let workers = std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).max(2));
        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| while let Some(look) = next() { progress::make(effort(look), || programs.look(look)); });
            }
        });
        programs.tell.store(std::env::var_os("ARUANPS2_LOOKS").is_some(), Ordering::Relaxed);
        programs
    }

    /// What the looks made at the start weigh together (`progress`).
    pub fn weight() -> f32 {
        common_looks().into_iter().map(effort).sum()
    }

    /// The pipeline for a look, made when it is first asked for.
    pub fn look(&self, look: u32) -> RenderPipeline {
        if let Some(p) = self.looks.lock().unwrap_or_else(|p| p.into_inner()).get(&look) {
            return p.clone();
        }
        if self.tell.load(Ordering::Relaxed) { eprintln!("GS canvas: look 0x{look:x} was not prepared"); }
        self.add(look)
    }

    fn add(&self, look: u32) -> RenderPipeline {
        let p = self.make(look);
        self.made.fetch_add(1, Ordering::Relaxed);
        self.looks.lock().unwrap_or_else(|p| p.into_inner()).entry(look).or_insert(p).clone()
    }

    /// Makes the rest of the known ones, one after the other: for a thread
    /// beside the game.
    pub fn rest(&self) {
        for look in LATER {
            let there = self.looks.lock().unwrap_or_else(|p| p.into_inner()).contains_key(&look);
            if !there { self.add(look); }
        }
    }

    fn make(&self, look: u32) -> RenderPipeline {
        let part = |src_factor, dst_factor, operation| BlendComponent { src_factor, dst_factor, operation };
        let mix = match look & MIX_GAIN {
            _ if look >> 28 != 0 => None,
            MIX_COVER => Some(part(BlendFactor::One, BlendFactor::OneMinusSrc1, BlendOperation::Add)),
            MIX_LESS => Some(part(BlendFactor::One, BlendFactor::One, BlendOperation::ReverseSubtract)),
            MIX_GAIN => Some(part(BlendFactor::Dst, BlendFactor::OneMinusSrc1, BlendOperation::Add)),
            _ => None,
        };
        let alpha = part(BlendFactor::One, if look & TEST_BOTH == TEST_BOTH { BlendFactor::OneMinusSrc1Alpha } else { BlendFactor::Zero }, BlendOperation::Add);
        let deep = look & (DEPTH_GREATER | DEPTH_GEQUAL | DEPTH_WRITE) != 0;
        let (vertex, fragment) = match (look >> 28, look & QUAD != 0, deep, mix.is_some()) {
            (1, ..) => ("page_vertex", "page_color"),
            (2, ..) => ("page_vertex", "page_depth"),
            (3, ..) => ("carry_vertex", "carry_color"),
            (4, ..) => ("carry_vertex", "carry_depth"),
            (_, true, _, false) if look & 3 == TEX_SHEET => ("pane_vertex", "pane_plain"),
            (_, true, _, true) if look & 3 == TEX_SHEET => ("pane_vertex", "pane_mixed"),
            (_, true, _, false) => ("quad_vertex", "quad_plain"),
            (_, true, _, true) => ("quad_vertex", "quad_mixed"),
            (_, _, true, false) => ("mesh_vertex", "mesh_plain"),
            (_, _, true, true) => ("mesh_vertex", "mesh_mixed"),
            (_, _, false, false) => ("mesh_vertex", "face_plain"),
            (_, _, false, true) => ("mesh_vertex", "face_mixed"),
        };
        let pages = look >> 28 != 0;
        let constants = [("TEX", f64::from(look & 3)), ("TEST", f64::from(look >> 2 & 3)), ("MIX", f64::from(look >> 4 & 3)), ("OLD", f64::from((look >> 14 & 1) + (look >> 15 & 1)))];
        let channels = match look >> 28 { 1 => 15, 2 | 4 => 0, _ => look >> CHANNELS & 15 };
        let color = [Some(ColorTargetState {
            format: COLOR_FORMAT,
            blend: mix.map(|color| BlendState { color, alpha }),
            write_mask: ColorWrites::from_bits_truncate(channels),
        })];
        let module = if look & UNDITHER == 0 { &self.module } else {
            self.undither.get_or_init(|| self.device.create_shader_module(ShaderModuleDescriptor {
                label: Some("GS canvas, dithered pictures"), source: ShaderSource::Wgsl(super::undithered_src().into()),
            }))
        };
        self.device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("GS canvas"),
            layout: Some(&self.draw),
            cache: self.cache.as_ref(),
            vertex: VertexState { module, entry_point: Some(vertex), buffers: &[], compilation_options: Default::default() },
            fragment: Some(FragmentState {
                module,
                entry_point: Some(fragment),
                targets: if look & ON_COLOR != 0 { &color } else { &[] },
                compilation_options: PipelineCompilationOptions { constants: match look >> 28 { 0 => &constants, 3 => &constants[..1], _ => &[] }, ..Default::default() },
            }),
            primitive: Default::default(),
            multisample: Default::default(),
            multiview_mask: None,
            depth_stencil: (look & ON_DEPTH != 0).then(|| DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(if pages { look >> 28 == 2 || look >> 28 == 4 } else { look & DEPTH_WRITE != 0 }),
                depth_compare: Some(match look & (DEPTH_GEQUAL | DEPTH_GREATER) {
                    _ if pages => CompareFunction::Always,
                    DEPTH_GEQUAL => CompareFunction::GreaterEqual,
                    DEPTH_GREATER => CompareFunction::Greater,
                    _ => CompareFunction::Always,
                }),
                stencil: Default::default(),
                bias: Default::default(),
            }),
        })
    }

    pub fn settle(&self, pass: &mut ComputePass<'static>, t: &Textures, bind: &BindGroup, offset: u32, op: &Op) {
        pass.set_pipeline(&self.settle);
        pass.set_bind_group(0, bind, &[offset]);
        pass.set_bind_group(1, &t.links[&[op.p[8], 0]], &[]);
        let x = op.groups.min(32768);
        pass.dispatch_workgroups(x, op.groups.div_ceil(x), 1);
    }
}

fn texture_view(device: &Device, room: &Room) -> TextureView {
    device.create_texture(&TextureDescriptor {
        label: Some("GS canvas"),
        size: Extent3d { width: room.width, height: room.height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: if room.depth { DEPTH_FORMAT } else { COLOR_FORMAT },
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    }).create_view(&Default::default())
}

/// The textures of the canvas, by the recorder's numbers.
#[derive(Default)]
pub(super) struct Textures {
    slots: Vec<Option<(Room, TextureView)>>,
    /// Pairs of them that draws read, numbered from 1.
    links: HashMap<[u32; 2], BindGroup>,
}

impl Textures {
    /// Everything the ops need.
    pub fn prepare(&mut self, programs: &Programs, canvas: &Canvas, ops: &[Op]) {
        self.slots.resize_with(self.slots.len().max(canvas.rooms.len()), || None);
        for (slot, room) in self.slots.iter_mut().zip(&canvas.rooms) {
            if slot.as_ref().map(|s| &s.0) == room.as_ref() { continue; }
            // Pairs with the old texture are void.
            if slot.is_some() { self.links.clear(); }
            *slot = room.map(|r| (r, texture_view(&programs.device, &r)));
        }
        let mut link = |pair: [u32; 2]| {
            if self.links.contains_key(&pair) { return; }
            let view = |n: u32| match n { 0 => &programs.blank, n => &self.slots[n as usize - 1].as_ref().expect("a texture").1 };
            let group = programs.device.create_bind_group(&BindGroupDescriptor {
                label: Some("GS canvas textures"),
                layout: &programs.links,
                entries: &[
                    BindGroupEntry { binding: 0, resource: BindingResource::TextureView(view(pair[0])) },
                    BindGroupEntry { binding: 1, resource: BindingResource::TextureView(view(pair[1])) },
                ],
            });
            self.links.insert(pair, group);
        };
        for op in ops {
            match op.kernel {
                Kernel::Settle => link([op.p[8], 0]),
                Kernel::Fetch => link([0, 0]),
                Kernel::Carry => link([op.p[10], op.p[11]]),
                Kernel::Mesh => canvas.cuts[op.p[10] as usize..][..op.p[11] as usize].iter().for_each(|c| link(c.reads)),
                _ => {}
            }
        }
    }

    fn view(&self, n: u32) -> &(Room, TextureView) {
        self.slots[n as usize - 1].as_ref().expect("a texture of the canvas")
    }
}

/// A pass on the canvas that stays open over the draws that follow each
/// other.
pub(super) struct Open {
    on: [u32; 2],
    size: (u32, u32),
    pass: RenderPass<'static>,
    look: u32,
    reads: Option<[u32; 2]>,
    scissor: [u32; 4],
}

impl Open {
    pub fn new(enc: &mut CommandEncoder, t: &Textures, op: &Op) -> Self {
        let on = [op.p[8], op.p[9]];
        let size = on.iter().find(|&&n| n != 0).map(|&n| t.view(n).0).expect("something to draw on");
        let color = (on[0] != 0).then(|| RenderPassColorAttachment {
            view: &t.view(on[0]).1, depth_slice: None, resolve_target: None,
            ops: Operations { load: LoadOp::Load, store: StoreOp::Store },
        });
        let mut pass = enc.begin_render_pass(&RenderPassDescriptor {
            label: Some("GS canvas"),
            color_attachments: if color.is_some() { std::slice::from_ref(&color) } else { &[] },
            depth_stencil_attachment: (on[1] != 0).then(|| RenderPassDepthStencilAttachment {
                view: &t.view(on[1]).1,
                depth_ops: Some(Operations { load: LoadOp::Load, store: StoreOp::Store }),
                stencil_ops: None,
            }),
            ..Default::default()
        }).forget_lifetime();
        pass.set_viewport(0.0, 0.0, SIDE as f32, SIDE as f32, 0.0, 1.0);
        Open { on, size: (size.width, size.height), pass, look: 0, reads: None, scissor: [0, 0, size.width, size.height] }
    }

    /// Whether an op can go on in this pass.
    pub fn takes(&self, op: &Op, cuts: &[Cut]) -> bool {
        let on = |n: u32| n != 0 && self.on.contains(&n);
        (0..2).all(|i| op.p[8 + i] == 0 || op.p[8 + i] == self.on[i])
            && match op.kernel {
                Kernel::Carry => !on(op.p[10]) && !on(op.p[11]),
                Kernel::Mesh => !cuts[op.p[10] as usize..][..op.p[11] as usize].iter().any(|c| on(c.reads[0]) || on(c.reads[1])),
                _ => true,
            }
    }

    fn set(&mut self, programs: &Programs, t: &Textures, look: u32, reads: [u32; 2], scissor: [u32; 4]) {
        let look = look | if self.on[0] != 0 { ON_COLOR } else { 0 } | if self.on[1] != 0 { ON_DEPTH } else { 0 };
        if self.look != look {
            self.look = look;
            self.pass.set_pipeline(&programs.look(look));
        }
        if self.reads != Some(reads) {
            self.reads = Some(reads);
            self.pass.set_bind_group(1, &t.links[&reads], &[]);
        }
        let (x, y) = (scissor[0].min(self.size.0), scissor[1].min(self.size.1));
        let scissor = [x, y, scissor[2].min(self.size.0 - x), scissor[3].min(self.size.1 - y)];
        if self.scissor != scissor {
            self.scissor = scissor;
            self.pass.set_scissor_rect(x, y, scissor[2], scissor[3]);
        }
    }

    /// `Fetch`, `Carry` and `Mesh`.
    pub fn draw(&mut self, programs: &Programs, t: &Textures, bind: &BindGroup, offset: u32, op: &Op, cuts: &[Cut]) {
        self.pass.set_bind_group(0, bind, &[offset]);
        let all = [0, 0, self.size.0, self.size.1];
        match op.kernel {
            Kernel::Mesh => {
                for c in &cuts[op.p[10] as usize..][..op.p[11] as usize] {
                    self.set(programs, t, c.look, c.reads, c.scissor);
                    let corners = if c.look & QUAD != 0 { 18 } else { 3 };
                    self.pass.draw(c.first * corners..(c.first + c.count) * corners, c.instance..c.instance + 1);
                }
            }
            Kernel::Carry => {
                let how = if op.p[12] != 0 { CARRY_MAP } else { 0 } | if op.p[11] != 0 { CARRY_DEEP } else { 0 };
                self.set(programs, t, if op.p[2] == 0 { CARRY_COLOR | how | op.p[13] << CHANNELS } else { CARRY_DEPTH }, [op.p[10], op.p[11]], all);
                self.pass.draw(0..op.p[3] * 6, 0..1);
            }
            _ => {
                self.set(programs, t, if op.p[2] == 0 { PAGE_COLOR } else { PAGE_DEPTH }, [0, 0], all);
                self.pass.draw(0..op.p[3] * 6, 0..1);
            }
        }
    }
}

#[test]
fn every_common_look_is_made_once() {
    let mut looks = common_looks();
    assert!(looks.len() > 200 && looks.iter().all(|&l| effort(l) > 0.0));
    let all = looks.len();
    looks.extend(LATER);
    looks.sort_unstable();
    looks.dedup();
    assert_eq!(looks.len(), all + LATER.len());
}
