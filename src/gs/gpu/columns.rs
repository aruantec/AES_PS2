//! What the game wrote anew inside of pages that were drawn on.
//!
//! Above 1x a drawn page is up to date in the sample planes only, not in
//! native memory. Games put many small textures into the pages of an old
//! picture. An upload writes native memory as well, so a texture that lies in
//! uploaded columns only can be read there like any other. A column is the
//! smallest piece of memory that is one rectangle in every format: 64 bytes,
//! four to a block.
//!
//! Such an upload goes to native memory only. The sample planes get it once
//! somebody looks at them there, which is seldom: most of these textures are
//! read where they were written, until the page is drawn over again.

use std::collections::HashMap;

use super::record::Pages;
use crate::gs::regs::*;
use crate::gs::swizzle::{addr_psmct16, addr_psmct16s, addr_psmct32, addr_psmt4, addr_psmt8};

pub(super) struct Columns {
    /// By block, a bit for each of its columns.
    new: Box<[u8; 16384]>,
    /// Pages with any.
    pages: [u64; 8],
    /// Uploads that ended within a column, which small textures and levels of
    /// detail do: the last one of each buffer and format, and its pages.
    parts: HashMap<[u32; 3], (Area, [u64; 8])>,
    /// Columns that only native memory has, and the pages with any.
    ahead: Box<[u8; 16384]>,
    late: [u64; 8],
}

impl Default for Columns {
    fn default() -> Self {
        Columns { new: Box::new([0; 16384]), pages: [0; 8], parts: HashMap::new(), ahead: Box::new([0; 16384]), late: [0; 8] }
    }
}

/// A rectangle in a buffer: base in blocks, width in 64 pixels, format, and
/// the pixels from the first to the last one.
#[derive(Clone, Copy, Debug)]
pub(super) struct Area {
    pub bp: u32,
    pub bw: u32,
    pub psm: u32,
    pub from: [u32; 2],
    pub to: [u32; 2],
}

/// How a format puts blocks into a page, sizes as powers of two.
struct Layout {
    /// Pixels of a block.
    wide: u32,
    high: u32,
    /// Blocks of a page.
    across: u32,
    down: u32,
    /// Pages of 128 pixels: half as many in a row.
    half: u32,
    /// The place of each block in its page, by row.
    order: [[u8; 8]; 8],
}

fn layout(psm: u32) -> Option<&'static Layout> {
    static ALL: std::sync::LazyLock<[Layout; 5]> = std::sync::LazyLock::new(|| {
        let of = |wide: u32, high: u32, across: u32, down: u32, half: u32, at: &dyn Fn(u32, u32) -> usize| Layout {
            wide, high, across, down, half,
            order: std::array::from_fn(|y| std::array::from_fn(|x| {
                let inside = x >> across == 0 && y >> down == 0;
                if inside { at((x as u32) << wide, (y as u32) << high) as u8 } else { 0 }
            })),
        };
        [
            of(3, 3, 3, 2, 0, &|x, y| addr_psmct32(0, 1, x, y) >> 6),
            of(4, 3, 2, 3, 0, &|x, y| addr_psmct16(0, 1, x, y) >> 7),
            of(4, 3, 2, 3, 0, &|x, y| addr_psmct16s(0, 1, x, y) >> 7),
            of(4, 4, 3, 2, 1, &|x, y| addr_psmt8(0, 2, x, y) >> 8),
            of(5, 4, 2, 3, 1, &|x, y| addr_psmt4(0, 2, x, y) >> 9),
        ]
    });
    Some(&ALL[match psm {
        PSMCT32 | PSMCT24 | PSMT8H | PSMT4HL | PSMT4HH => 0,
        PSMCT16 => 1,
        PSMCT16S => 2,
        PSMT8 => 3,
        PSMT4 => 4,
        _ => return None,
    }])
}

impl Area {
    fn layout(&self) -> Option<&'static Layout> {
        if self.to[0] >= 2048 || self.to[1] >= 2048 { return None; }
        layout(self.psm)
    }

    /// The page a block lies in, counted from the first block of the buffer,
    /// as a number of blocks.
    fn page(&self, l: &Layout, px: u32, py: u32) -> u32 {
        // No buffer is narrower than a page.
        self.bp + (py * (self.bw >> l.half).max(1) + px) * 32
    }

    /// The block with the pixels from (x, y) on, both in blocks.
    fn block(&self, l: &Layout, x: u32, y: u32) -> usize {
        let place = l.order[(y & ((1 << l.down) - 1)) as usize][(x & ((1 << l.across) - 1)) as usize];
        (self.page(l, x >> l.across, y >> l.down) as usize + place as usize) & 16383
    }

    /// What tells buffers apart: base, format, pages in a row. Within the
    /// first page the width does not matter, and games send small textures
    /// with one of zero.
    fn buffer(&self, l: &Layout) -> [u32; 3] {
        let one = self.to[0] >> l.wide >> l.across == 0 && self.to[1] >> l.high >> l.down == 0;
        [self.bp, self.psm, if one { 0 } else { (self.bw >> l.half).max(1) }]
    }

    /// Whether it has all of `other`, a part of the same buffer.
    fn has(&self, other: &Area) -> bool {
        (0..2).all(|i| self.from[i] <= other.from[i] && self.to[i] >= other.to[i])
    }

    fn physical_pages(&self) -> [u64; 8] {
        let mut p = Pages::default();
        super::record::rect_pages(&mut p, self.bp, self.bw, self.psm, self.from[0], self.from[1], self.to[0], self.to[1]);
        p.physical_pages()
    }
}

/// A set of blocks: 256 bytes, the unit textures are placed by.
#[derive(Clone)]
pub(super) struct Blocks([u64; 256]);

impl Default for Blocks {
    fn default() -> Self { Blocks([0; 256]) }
}

impl Blocks {
    /// The blocks the area has a part of, up to 32 of them in a word with
    /// others of the set. `false`: `f` said so, or the format is not known.
    fn each(a: &Area, mut f: impl FnMut(usize, u64) -> bool) -> bool {
        let Some(l) = a.layout() else { return false };
        let (x0, x1, y0, y1) = (a.from[0] >> l.wide, a.to[0] >> l.wide, a.from[1] >> l.high, a.to[1] >> l.high);
        for py in y0 >> l.down..=y1 >> l.down {
            let rows = y0.max(py << l.down)..=y1.min((py << l.down) + (1 << l.down) - 1);
            for px in x0 >> l.across..=x1 >> l.across {
                let (from, to) = (x0.max(px << l.across), x1.min((px << l.across) + (1 << l.across) - 1));
                let all = to - from + 1 == 1 << l.across && rows.end() - rows.start() + 1 == 1 << l.down;
                let mut m = if all { 0xffff_ffff } else { 0 };
                if !all {
                    for y in rows.clone() {
                        let row = &l.order[(y & ((1 << l.down) - 1)) as usize];
                        for x in from..=to { m |= 1u64 << row[(x & ((1 << l.across) - 1)) as usize]; }
                    }
                }
                // A buffer may start in the middle of a page.
                let first = a.page(l, px, py);
                let (word, shift) = (first >> 6, first & 63);
                if !f(word as usize & 255, m << shift) { return false; }
                if shift > 32 && !f((word as usize + 1) & 255, m >> (64 - shift)) { return false; }
            }
        }
        true
    }

    /// `false`: a format whose blocks are not known.
    pub fn add(&mut self, a: &Area) -> bool {
        Self::each(a, |w, m| { self.0[w] |= m; true })
    }

    pub fn add_pages(&mut self, pages: &Pages) {
        for p in pages.list() { self.0[p as usize >> 1] |= 0xffff_ffff << (32 * (p & 1)); }
    }

    /// Whether the area may have one of them.
    pub fn hits(&self, a: &Area) -> bool {
        !Self::each(a, |w, m| self.0[w] & m == 0)
    }

    /// Whether it has any block of this page.
    pub fn page(&self, page: usize) -> bool {
        self.0[page >> 1] >> (32 * (page & 1)) & 0xffff_ffff != 0
    }

    pub fn clear(&mut self) { self.0 = [0; 256]; }
}

/// The numbers of the bits set.
pub(super) fn list(pages: [u64; 8]) -> impl Iterator<Item = usize> {
    (0..512).filter(move |p| pages[p >> 6] >> (p & 63) & 1 != 0)
}

impl Columns {
    /// Whether an upload of this area fills whole columns, every bit of them.
    pub fn whole(a: &Area) -> bool {
        if matches!(a.psm, PSMCT24 | PSMT8H | PSMT4HL | PSMT4HH) { return false; }
        a.layout().is_some_and(|l| {
            let past = [(1 << l.wide) - 1, (1 << (l.high - 2)) - 1];
            (0..2).all(|i| a.from[i] & past[i] == 0 && (a.to[i] + 1) & past[i] == 0)
        })
    }

    /// An upload replaced all of this area. `ahead`: whole columns, and in
    /// native memory only.
    pub fn uploaded(&mut self, a: &Area, ahead: bool) {
        // Some formats leave a part of each word as it was.
        if matches!(a.psm, PSMCT24 | PSMT8H | PSMT4HL | PSMT4HH) { return; }
        let Some(l) = a.layout() else { return };
        let (w, h) = (l.wide, l.high);
        let tall = 1 << (h - 2);
        // Only a rectangle of whole columns is all there is to know.
        if a.from[0] & ((1 << w) - 1) != 0 || (a.to[0] + 1) & ((1 << w) - 1) != 0 || a.from[1] & (tall - 1) != 0 || (a.to[1] + 1) & (tall - 1) != 0 {
            let key = a.buffer(l);
            if !self.parts.get(&key).is_some_and(|(p, _)| p.has(a)) {
                if self.parts.len() >= 1024 { self.parts.clear(); }
                let pages = a.physical_pages();
                for (all, p) in self.pages.iter_mut().zip(pages) { *all |= p; }
                self.parts.insert(key, (*a, pages));
            }
        }
        for by in a.from[1] >> h..=a.to[1] >> h {
            let columns = (0..4).filter(|c| (by << h) + c * tall >= a.from[1] && (by << h) + (c + 1) * tall <= a.to[1] + 1).fold(0u8, |m, c| m | 1 << c);
            if columns == 0 { continue; }
            for bx in a.from[0].div_ceil(1 << w)..(a.to[0] + 1) >> w {
                let b = a.block(l, bx, by);
                self.new[b] |= columns;
                self.pages[b >> 11] |= 1 << (b >> 5 & 63);
                if ahead {
                    self.ahead[b] |= columns;
                    self.late[b >> 11] |= 1 << (b >> 5 & 63);
                }
            }
        }
    }

    /// Those of `pages` of which native memory alone has some.
    pub fn late(&self, pages: &[u64; 8]) -> [u64; 8] {
        std::array::from_fn(|i| self.late[i] & pages[i])
    }

    /// Those of `pages` of which native memory alone has all.
    pub fn alone(&self, pages: &[u64; 8]) -> [u64; 8] {
        let mut out = self.late(pages);
        for p in list(out) {
            if self.ahead[p * 32..][..32] != [15; 32] { out[p >> 6] &= !(1 << (p & 63)); }
        }
        out
    }

    /// Whether `blocks` has any that native memory alone has, in `pages`.
    pub fn meet(&self, pages: &[u64; 8], blocks: &Blocks) -> bool {
        list(self.late(pages)).any(|p| {
            let m = blocks.0[p >> 1] >> (32 * (p & 1)) & 0xffff_ffff;
            m != 0 && (0..32).any(|b| m >> b & 1 != 0 && self.ahead[p * 32 + b] != 0)
        })
    }

    /// The sample planes get what native memory alone had in `pages`: its
    /// blocks, and from bit 16 on which columns of each (`expand`).
    pub fn take(&mut self, pages: &[u64; 8], out: &mut Vec<u32>) {
        for p in list(self.late(pages)) {
            for b in p * 32..(p + 1) * 32 {
                let columns = std::mem::take(&mut self.ahead[b]);
                if columns != 0 { out.push(b as u32 | u32::from(columns) << 16); }
            }
            self.late[p >> 6] &= !(1 << (p & 63));
        }
    }

    /// Nobody will see what else there was in `pages`.
    pub fn forget(&mut self, pages: &[u64; 8]) {
        for p in list(self.late(pages)) {
            self.ahead[p * 32..][..32].fill(0);
            self.late[p >> 6] &= !(1 << (p & 63));
        }
    }

    /// A bit for each column of a page: whether native memory alone has it.
    pub fn mask(&self, page: usize) -> [u32; 4] {
        std::array::from_fn(|i| (0..8).fold(0, |m, b| m | u32::from(self.ahead[page * 32 + i * 8 + b]) << (4 * b)))
    }

    /// Something else wrote to these pages.
    pub fn lost(&mut self, pages: &Pages) {
        if self.pages == [0; 8] { return; }
        let gone = pages.physical_pages();
        if !self.parts.is_empty() && self.pages.iter().zip(&gone).any(|(a, b)| a & b != 0) {
            self.parts.retain(|_, (_, on)| on.iter().zip(&gone).all(|(a, b)| a & b == 0));
        }
        for p in pages.list() {
            let (word, bit) = (p as usize >> 6, 1u64 << (p & 63));
            if self.pages[word] & bit != 0 {
                self.pages[word] &= !bit;
                self.new[p as usize * 32..][..32].fill(0);
            }
        }
    }

    /// Whether native memory has all of this area: what is in one of the
    /// pages `behind` came with an upload since.
    pub fn have(&self, a: &Area, behind: &[u64; 8]) -> bool {
        let Some(l) = a.layout() else { return false };
        if self.parts.get(&a.buffer(l)).is_some_and(|(p, _)| p.has(a)) { return true; }
        let (w, h) = (l.wide, l.high);
        for by in a.from[1] >> h..=a.to[1] >> h {
            let columns = (0..4u32).filter(|c| (by << h) + (c << (h - 2)) <= a.to[1] && (by << h) + ((c + 1) << (h - 2)) > a.from[1]).fold(0u8, |m, c| m | 1 << c);
            for bx in a.from[0] >> w..=a.to[0] >> w {
                let b = a.block(l, bx, by);
                if behind[b >> 11] >> (b >> 5 & 63) & 1 != 0 && self.new[b] & columns != columns { return false; }
            }
        }
        true
    }
}

#[test]
fn columns_know_which_textures_came_anew() {
    let mut c = Columns::default();
    let mut drawn = Pages::default();
    super::record::rect_pages(&mut drawn, 0x2a00, 4, PSMCT32, 0, 0, 255, 63);
    let behind = drawn.physical_pages();
    let area = |bp, psm, w: u32, h: u32| Area { bp, bw: 1, psm, from: [0, 0], to: [w - 1, h - 1] };
    // Two small textures in one page, a palette in another.
    let (one, two, palette) = (area(0x2a00, PSMT4, 32, 32), area(0x2a04, PSMT8, 32, 32), area(0x2a21, PSMCT32, 8, 2));
    for a in [&one, &two, &palette] { assert!(!c.have(a, &behind)); }
    c.uploaded(&one, false);
    assert!(c.have(&one, &behind) && !c.have(&two, &behind));
    c.uploaded(&two, false);
    c.uploaded(&palette, false);
    for a in [&one, &two, &palette] { assert!(c.have(a, &behind)); }
    // The whole block of the palette did not come, nor one beyond a texture.
    assert!(!c.have(&area(0x2a21, PSMCT32, 8, 4), &behind));
    assert!(!c.have(&area(0x2a00, PSMT4, 64, 32), &behind));
    // Outside of the drawn pages all is well; half a block counts for nothing.
    assert!(c.have(&area(0x3000, PSMT8, 64, 64), &behind));
    // A small texture fills a part of a column: only itself is there.
    c.uploaded(&Area { bw: 0, ..area(0x2a0c, PSMT4, 16, 16) }, false);
    assert!(c.have(&area(0x2a0c, PSMT4, 16, 16), &behind) && c.have(&area(0x2a0c, PSMT4, 8, 8), &behind));
    assert!(!c.have(&area(0x2a0c, PSMT4, 32, 16), &behind) && !c.have(&area(0x2a0c, PSMT8, 16, 16), &behind));
    // Drawn again: only the page drawn on is lost.
    let mut again = Pages::default();
    super::record::rect_pages(&mut again, 0x2a00, 1, PSMCT32, 0, 0, 63, 31);
    c.lost(&again);
    assert!(!c.have(&one, &behind) && !c.have(&two, &behind) && c.have(&palette, &behind));
    assert!(!c.have(&area(0x2a0c, PSMT4, 8, 8), &behind), "it lay in the same page");
}

#[test]
fn columns_know_what_only_native_memory_has() {
    let area = |bp, bw, psm, x: u32, y: u32, w: u32, h: u32| Area { bp, bw, psm, from: [x, y], to: [x + w - 1, y + h - 1] };
    // Whole columns in every format, and rectangles that end within one.
    for (psm, w, h) in [(PSMCT32, 8, 2), (PSMCT16, 16, 2), (PSMCT16S, 16, 2), (PSMT8, 16, 4), (PSMT4, 32, 4)] {
        assert!(Columns::whole(&area(0x2a00, 1, psm, w, 3 * h, 2 * w, h)));
        assert!(!Columns::whole(&area(0x2a00, 1, psm, w, h, w / 2, h)) && !Columns::whole(&area(0x2a00, 1, psm, w / 2, h, w, h)));
        assert!(!Columns::whole(&area(0x2a00, 1, psm, 0, h, w, h / 2)) && !Columns::whole(&area(0x2a00, 1, psm, 0, h / 2, w, h)));
    }
    for psm in [PSMCT24, PSMT8H, PSMT4HL, PSMT4HH] { assert!(!Columns::whole(&area(0x2a00, 1, psm, 0, 0, 64, 32))); }
    let mut c = Columns::default();
    let page = |p: usize| { let mut m = [0u64; 8]; m[p >> 6] = 1 << (p & 63); m };
    let all = [!0; 8];
    // A whole page, and the second column of block 2 of the next one.
    c.uploaded(&area(0x2a00, 1, PSMCT32, 0, 0, 64, 32), true);
    c.uploaded(&area(0x2a22, 1, PSMCT32, 0, 2, 8, 2), true);
    // What went to the planes as well does not count.
    c.uploaded(&area(0x2a40, 1, PSMCT32, 0, 0, 64, 32), false);
    assert_eq!(list(c.late(&all)).collect::<Vec<_>>(), [0x150, 0x151]);
    assert_eq!(c.alone(&all), page(0x150));
    assert_eq!((c.mask(0x150), c.mask(0x151), c.mask(0x152)), ([!0; 4], [2 << 8, 0, 0, 0], [0; 4]));
    let mut blocks = Blocks::default();
    blocks.add(&area(0x2a21, 1, PSMCT32, 0, 0, 8, 8));
    assert!(!c.meet(&all, &blocks));
    blocks.add(&area(0x2a22, 1, PSMCT32, 0, 0, 8, 8));
    assert!(c.meet(&all, &blocks) && !c.meet(&page(0x150), &blocks));
    let mut out = Vec::new();
    c.take(&page(0x151), &mut out);
    assert_eq!(out, [0x2a22 | 2 << 16]);
    assert_eq!(c.late(&all), page(0x150));
    c.forget(&page(0x150));
    assert_eq!((c.late(&all), c.mask(0x150)), ([0; 8], [0; 4]));
    // It is still new, wherever it is.
    assert!(c.have(&area(0x2a00, 1, PSMCT32, 0, 0, 64, 32), &all));
}

#[test]
fn blocks_are_where_the_pixels_are() {
    type Address = fn(u32, u32, u32, u32) -> usize;
    let formats: [(u32, Address, usize); 5] = [(PSMCT32, addr_psmct32, 6), (PSMCT16, addr_psmct16, 7), (PSMCT16S, addr_psmct16s, 7), (PSMT8, addr_psmt8, 8), (PSMT4, addr_psmt4, 9)];
    let mut rng = super::tests::Rng(77);
    for n in 0..400 {
        let (psm, addr, shift) = formats[n % 5];
        let mut r = |n: u32| rng.next() as u32 % n;
        let (bp, bw, from) = (r(16384), 1 + r(10), [r(200), r(200)]);
        let a = Area { bp, bw, psm, from, to: [from[0] + r(150), from[1] + r(150)] };
        let mut want = [0u64; 256];
        for y in a.from[1]..=a.to[1] {
            for x in a.from[0]..=a.to[0] {
                let b = addr(bp, bw, x, y) >> shift & 16383;
                want[b >> 6] |= 1 << (b & 63);
            }
        }
        let mut got = Blocks::default();
        assert!(got.add(&a));
        assert_eq!(got.0, want, "{a:x?}");
        assert!(got.hits(&a));
        assert!(!Blocks(std::array::from_fn(|i| !want[i])).hits(&a), "{a:x?}");
    }
}

#[test]
fn blocks_tell_textures_of_one_page_apart() {
    let area = |bp, psm, w: u32, h: u32| Area { bp, bw: 1, psm, from: [0, 0], to: [w - 1, h - 1] };
    let mut b = Blocks::default();
    assert!(b.add(&area(0x2a00, PSMT4, 32, 32)));
    // Four bits: 32 x 16 pixels to a block, the next one below.
    assert!(b.hits(&area(0x2a00, PSMCT32, 1, 1)) && b.hits(&area(0x2a01, PSMT8, 16, 16)));
    assert!(!b.hits(&area(0x2a02, PSMT8, 16, 16)) && !b.hits(&area(0x2a03, PSMCT32, 8, 8)));
    // Nothing is known of these: they may hit whatever there is.
    assert!(b.hits(&area(0x3000, PSMZ32, 8, 8)) && !b.add(&area(0x3000, PSMZ32, 8, 8)));
    let mut pages = Pages::default();
    super::record::rect_pages(&mut pages, 0x3020, 1, PSMCT32, 0, 0, 63, 31);
    b.add_pages(&pages);
    assert!(b.hits(&area(0x303f, PSMCT32, 8, 8)) && !b.hits(&area(0x301f, PSMCT32, 8, 8)) && !b.hits(&area(0x3040, PSMCT32, 8, 8)));
    b.clear();
    assert!(!b.hits(&area(0x2a00, PSMT4, 32, 32)));
}
