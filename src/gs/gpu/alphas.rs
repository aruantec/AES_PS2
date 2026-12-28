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
}

impl Alphas {
    pub fn new() -> Self {
        Alphas { columns: vec![[0; 2]; COLUMNS], sets: vec![[[0; 2]; 16]] }
    }

    /// Memory and palette were replaced.
    pub fn reset(&mut self, gs: &Gs) {
        for (column, words) in self.columns.iter_mut().zip(gs.mem.chunks_exact(COLUMN * 4)) {
            *column = range(words.iter().skip(3).step_by(4).copied());
        }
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
        }
    }

    /// An upload to the rectangle at (x, y); `words` if it is all there.
    #[allow(clippy::too_many_arguments)]
    pub fn upload(&mut self, bp: u32, bw: u32, psm: u32, x: u32, y: u32, w: u32, h: u32, words: Option<&[u32]>) {
        if w == 0 || h == 0 || matches!(psm, PSMCT24 | PSMZ24) { return; }
        if x + w > 2048 || y + h > 2048 { return self.columns.fill([0; 2]); }
        if psm == PSMCT32 && w * h <= PALETTES && let Some(words) = words {
            for cy in y / 2..=(y + h - 1) / 2 {
                for cx in x / 8..=(x + w - 1) / 8 {
                    let (px, py) = (cx * 8, cy * 2);
                    let inside = px >= x && px + 8 <= x + w && py >= y && py + 2 <= y + h;
                    let row = |r: u32| &words[((py + r - y) * w + px - x) as usize..][..8];
                    let alphas = if inside { range(row(0).iter().chain(row(1)).map(|v| (v >> 24) as u8)) } else { [0; 2] };
                    self.columns[swizzle::addr_psmct32(bp, bw, px, py) / COLUMN & (COLUMNS - 1)] = alphas;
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
            PSMZ32 => (8, 8, 64, swizzle::addr_psmz32),
            _ => (8, 8, 64, swizzle::addr_psmct32),
        };
        for by in y / high..=(y + h - 1) / high {
            for bx in x / wide..=(x + w - 1) / wide {
                let at = addr(bp, bw, bx * wide, by * high) / size * 4 & (COLUMNS - 1);
                self.columns[at..at + 4].fill([0; 2]);
            }
        }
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
    fn short_colours_have_the_alphas_of_texa() {
        let a = Alphas::new();
        assert_eq!(a.texture(&context(PSMCT24, 0, 0, [0x60, 0, 0x20]), 0), [0x60, 0x60]);
        assert_eq!(a.texture(&context(PSMCT24, 0, 0, [0x60, 1, 0x20]), 0), [0, 0x60], "black has none");
        assert_eq!(a.texture(&context(PSMCT16, 0, 0, [0x60, 0, 0x20]), 0), [0x20, 0x60]);
        assert_eq!(a.texture(&context(PSMT8, PSMCT16, 0, [0x60, 0, 0x20]), 0), [0x20, 0x60]);
        assert_eq!(a.texture(&context(PSMCT32, 0, 0, [0x60, 0, 0x20]), 0), [0, 0]);
    }
}
