//! What is known of the alpha of a texture without looking at its texels:
//! the lowest and the highest one in its palette. Games test the alpha of
//! everything they draw, and a draw of which every sample passes needs no
//! test. And an alpha above one blends in a way of its own.
//!
//! Palettes come from host uploads. Those tell the range of each column they
//! fill, and a palette load takes over that of the columns it reads. Where
//! nothing is known the lowest alpha is 0, and the highest one seen as well.

use super::record::Pages;
use crate::gs::regs::*;
use crate::gs::{Gs, swizzle};

/// Words of a column, 8 x 2 pixels of 32 bits: the smallest palette.
const COLUMN: usize = 16;
const COLUMNS: usize = 1 << 16;
/// Pixels up to which an upload is looked at. Larger ones are textures.
const PALETTES: u32 = 1024;

/// No alpha is lower than the first, and one was seen as high as the second.
type Range = [u8; 2];

fn range(alphas: impl Iterator<Item = u8>) -> Range {
    alphas.fold([255, 0], |[low, high], a| [low.min(a), high.max(a)])
}

fn joined(ranges: impl Iterator<Item = Range>) -> Range {
    ranges.fold([255, 0], |[low, high], r| [low.min(r[0]), high.max(r[1])])
}

pub(super) struct Alphas {
    /// By column of GS memory, of the upper bytes of its words.
    columns: Vec<Range>,
    /// By 16 entries of the palettes of a submission.
    sets: Vec<[Range; 16]>,
    /// By column the colours themselves, row by row, where an upload of
    /// colours was the last to write all of it.
    colors: Vec<[u32; 16]>,
    whole: Vec<bool>,
}

impl Alphas {
    pub fn new() -> Self {
        Alphas { columns: vec![[0; 2]; COLUMNS], sets: vec![[[0; 2]; 16]], colors: vec![[0; 16]; COLUMNS], whole: vec![false; COLUMNS] }
    }

    /// Memory and palette were replaced.
    pub fn reset(&mut self, gs: &Gs) {
        for (column, words) in self.columns.iter_mut().zip(gs.mem.chunks_exact(COLUMN * 4)) {
            *column = range(words.iter().skip(3).step_by(4).copied());
        }
        self.whole.fill(false);
        let set = std::array::from_fn(|i| range(gs.clut[256 + i * 16..][..16].iter().map(|&v| (v >> 8) as u8)));
        self.sets.clear();
        self.sets.push(set);
    }

    /// Start of a submission: the last palette is the first one of it.
    pub fn begin(&mut self) {
        let last = self.sets.len() - 1;
        self.sets.drain(..last);
    }

    /// Something else was written there.
    pub fn forget(&mut self, pages: &Pages) {
        for p in pages.list() {
            let at = p as usize * 128;
            self.columns[at..at + 128].fill([0; 2]);
            self.whole[at..at + 128].fill(false);
        }
    }

    /// An upload to the rectangle at (x, y); `words` if it is all there.
    #[allow(clippy::too_many_arguments)]
    pub fn upload(&mut self, bp: u32, bw: u32, psm: u32, x: u32, y: u32, w: u32, h: u32, words: Option<&[u32]>) {
        if w == 0 || h == 0 { return; }
        if x + w > 2048 || y + h > 2048 {
            self.whole.fill(false);
            if !matches!(psm, PSMCT24 | PSMZ24) { self.columns.fill([0; 2]); }
            return;
        }
        if psm == PSMCT32 && w * h <= PALETTES && let Some(words) = words {
            for cy in y / 2..=(y + h - 1) / 2 {
                for cx in x / 8..=(x + w - 1) / 8 {
                    let (px, py) = (cx * 8, cy * 2);
                    let inside = px >= x && px + 8 <= x + w && py >= y && py + 2 <= y + h;
                    let row = |r: u32| &words[((py + r - y) * w + px - x) as usize..][..8];
                    let alphas = if inside { range(row(0).iter().chain(row(1)).map(|v| (v >> 24) as u8)) } else { [0; 2] };
                    let at = swizzle::addr_psmct32(bp, bw, px, py) / COLUMN & (COLUMNS - 1);
                    self.columns[at] = alphas;
                    self.whole[at] = inside;
                    if inside {
                        self.colors[at][..8].copy_from_slice(row(0));
                        self.colors[at][8..].copy_from_slice(row(1));
                    }
                }
            }
            return;
        }
        // By blocks of 256 bytes.
        type Address = fn(u32, u32, u32, u32) -> usize;
        let (wide, high, size, addr): (u32, u32, usize, Address) = match psm {
            PSMCT16 => (16, 8, 128, swizzle::addr_psmct16),
            PSMCT16S => (16, 8, 128, swizzle::addr_psmct16s),
            PSMZ16 => (16, 8, 128, swizzle::addr_psmz16),
            PSMZ16S => (16, 8, 128, swizzle::addr_psmz16s),
            PSMT8 => (16, 16, 256, swizzle::addr_psmt8),
            PSMT4 => (32, 16, 512, swizzle::addr_psmt4),
            PSMZ32 | PSMZ24 => (8, 8, 64, swizzle::addr_psmz32),
            _ => (8, 8, 64, swizzle::addr_psmct32),
        };
        for by in y / high..=(y + h - 1) / high {
            for bx in x / wide..=(x + w - 1) / wide {
                let at = addr(bp, bw, bx * wide, by * high) / size * 4 & (COLUMNS - 1);
                // 24 bits leave the alphas alone.
                if !matches!(psm, PSMCT24 | PSMZ24) { self.columns[at..at + 4].fill([0; 2]); }
                self.whole[at..at + 4].fill(false);
            }
        }
    }

    /// Adds the 256 or 16 colours at `cbp` in the order of the palette, if
    /// all of them are known.
    pub fn palette(&self, all: bool, cbp: u32, out: &mut Vec<u32>) -> bool {
        let first = cbp as usize * 4 & (COLUMNS - 1);
        if !all {
            if self.whole[first] { out.extend_from_slice(&self.colors[first]); }
            return self.whole[first];
        }
        // 16 x 16 pixels in four blocks, 8 colours of a row next to each other.
        let column = |x: usize, y: usize| swizzle::addr_psmct32(cbp, 1, x as u32, y as u32 & !1) / COLUMN & (COLUMNS - 1);
        if (0..16).any(|i| !self.whole[column((i & 1) * 8, i / 2 * 2)]) { return false; }
        for i in (0..256).step_by(8) {
            // Colours 8-15 and 16-23 of each 32 change places.
            let p = i & 0xe7 | (i & 8) << 1 | (i & 0x10) >> 1;
            let (x, y) = (p & 15, p >> 4);
            out.extend_from_slice(&self.colors[column(x, y)][(y & 1) * 8..][..8]);
        }
        true
    }

    /// The palette of the next slot: 256 or 16 entries at `cbp`, or somewhere
    /// unknown.
    pub fn load(&mut self, all: bool, csa: u32, cbp: Option<u32>) {
        let mut set = self.sets[self.sets.len() - 1];
        let column = |n: usize| cbp.map_or([0; 2], |cbp| self.columns[(cbp as usize * 4 + n) & (COLUMNS - 1)]);
        if all {
            set = [joined((0..16).map(column)); 16];
        } else {
            set[csa as usize & 15] = column(0);
        }
        self.sets.push(set);
    }

    /// The range of a texture, by context record and palette slot.
    pub fn texture(&self, c: &[u32], slot: u32) -> [u32; 2] {
        // Short colours take theirs from TEXA, black ones may have none.
        let low = |alpha: u32| if c[44] != 0 { 0 } else { alpha };
        let short = [low(c[43].min(c[45])), c[43].max(c[45])];
        match c[3] {
            PSMCT24 | PSMZ24 => [low(c[43]), c[43]],
            PSMCT16 | PSMCT16S | PSMZ16 | PSMZ16S => short,
            _ if !psm_indexed(c[3]) => [0; 2],
            _ if matches!(c[8], PSMCT16 | PSMCT16S) => short,
            PSMT8 | PSMT8H => joined(self.sets[slot as usize].iter().copied()).map(u32::from),
            _ => self.sets[slot as usize][c[9] as usize & 15].map(u32::from),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn context(psm: u32, cpsm: u32, csa: u32, texa: [u32; 3]) -> [u32; 64] {
        let mut c = [0; 64];
        (c[3], c[8], c[9]) = (psm, cpsm, csa);
        [c[43], c[44], c[45]] = texa;
        c
    }

    #[test]
    fn a_palette_tells_the_alphas_of_its_texture() {
        let mut a = Alphas::new();
        let eight = context(PSMT8, PSMCT32, 0, [0; 3]);
        assert_eq!(a.texture(&eight, 0), [0, 0], "nothing known");
        // 256 colours of alpha 0x40 to 0x7f, 16 x 16 pixels.
        let words: Vec<u32> = (0..256).map(|i| (0x40 | i & 0x3f) << 24 | 0x12_3456).collect();
        a.upload(0x100, 1, PSMCT32, 0, 0, 16, 16, Some(&words));
        a.load(true, 0, Some(0x100));
        assert_eq!(a.texture(&eight, 1), [0x40, 0x7f]);
        assert_eq!(a.texture(&eight, 0), [0, 0], "the one before");
        // Sixteen colours, the third set of them.
        let words: Vec<u32> = (0..16).map(|i| (0x80 - i) << 24).collect();
        a.upload(0x200, 1, PSMCT32, 0, 0, 8, 2, Some(&words));
        a.load(false, 3, Some(0x200));
        assert_eq!(a.texture(&context(PSMT4, PSMCT32, 3, [0; 3]), 2), [0x71, 0x80]);
        assert_eq!(a.texture(&context(PSMT4, PSMCT32, 2, [0; 3]), 2), [0x40, 0x7f], "the others stay");
        // A part of a palette is no palette, and neither is one drawn over.
        a.upload(0x200, 1, PSMCT32, 0, 0, 4, 2, Some(&[0xff << 24; 8]));
        a.load(false, 3, Some(0x200));
        assert_eq!(a.texture(&context(PSMT4, PSMCT32, 3, [0; 3]), 3), [0, 0]);
        let mut pages = Pages::default();
        pages.set(0x100 / 32, 7);
        a.forget(&pages);
        a.load(true, 0, Some(0x100));
        assert_eq!(a.texture(&eight, 4), [0, 0]);
        // The next submission begins with the last one.
        a.begin();
        assert_eq!(a.texture(&eight, 0), [0, 0]);
    }

    #[test]
    fn palettes_are_known_as_long_as_nothing_else_is_written() {
        let mut a = Alphas::new();
        let words: Vec<u32> = (0..256).map(|i| i * 0x0101_0101).collect();
        let known = |a: &Alphas, all, cbp| { let mut v = Vec::new(); a.palette(all, cbp, &mut v).then_some(v) };
        a.upload(0x100, 1, PSMCT32, 0, 0, 16, 16, Some(&words));
        // As the GS reads it from memory.
        let mut gs = Gs::new();
        for (i, w) in words.iter().enumerate() {
            let at = swizzle::addr_psmct32(0x100, 1, i as u32 & 15, i as u32 >> 4) * 4;
            gs.mem[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        for (all, cbp, n) in [(true, 0x100, 256), (false, 0x100, 16), (false, 0x101, 16), (false, 0x103, 16)] {
            let tex0 = Tex0 { psm: if all { PSMT8 } else { PSMT4 }, cbp, cld: 1, ..Default::default() };
            crate::gs::tex::load_clut(&gs.mem, &mut gs.clut, &tex0, &Texclut::default());
            let want: Vec<u32> = (0..n).map(|i| gs.clut[i] as u32 | (gs.clut[256 + i] as u32) << 16).collect();
            assert_eq!(known(&a, all, cbp), Some(want), "{all} {cbp:x}");
        }
        // 24 bits leave the alphas, and are another colour.
        a.upload(0x103, 1, PSMCT24, 0, 0, 8, 2, None);
        assert_eq!((known(&a, true, 0x100), known(&a, false, 0x103)), (None, None));
        assert!(known(&a, false, 0x102).is_some());
        a.load(false, 0, Some(0x103));
        assert_ne!(a.texture(&context(PSMT4, PSMCT32, 0, [0; 3]), 1)[1], 0);
        let mut pages = Pages::default();
        pages.set(0x100 / 32, 7);
        a.forget(&pages);
        assert_eq!(known(&a, false, 0x102), None);
    }

    #[test]
    fn short_colours_have_the_alphas_of_texa() {
        let a = Alphas::new();
        assert_eq!(a.texture(&context(PSMCT24, 0, 0, [0x60, 0, 0x20]), 0), [0x60, 0x60]);
        assert_eq!(a.texture(&context(PSMCT24, 0, 0, [0x60, 1, 0x20]), 0), [0, 0x60], "black has none");
        assert_eq!(a.texture(&context(PSMCT16, 0, 0, [0x60, 0, 0x20]), 0), [0x20, 0x60]);
        assert_eq!(a.texture(&context(PSMT8, PSMCT16, 0, [0x60, 0, 0x20]), 0), [0x20, 0x60]);
        assert_eq!(a.texture(&context(PSMCT32, 0, 0, [0x60, 0, 0x20]), 0), [0, 0]);
    }
}
