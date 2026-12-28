//! PCRTC: reads the display buffers of read circuits 1 and 2 and merges
//! them (PMODE) into the output picture.
//!
//! Output size (documented choice): the union of the enabled circuits'
//! DISPLAY rectangles, horizontally in units of the smallest MAGH+1 (so
//! a circuit with MAGH = 3 on a 2560-VCK wide display gives 640 output
//! pixels), vertically in units of the smallest MAGV+1, clipped to the
//! active picture chosen by [`raster_limit`]. Each output
//! sample takes the buffer pixel under it (nearest, no filtering).
//! Interlace: the picture is the progressive one held in the buffer —
//! (DH+1)/(MAGV+1) consecutive buffer lines from DBY in every SMODE2
//! mode; which of them a given field scans out is [`field_line`].
//!
//! Merge: circuit 1 over a background that is circuit 2 (SLBG = 0, where
//! circuit 2 is enabled and covers the sample) or BGCOLOR.

use super::Gs;
use super::regs::*;
use super::swizzle::read_pixel;

/// Presentation policy for standard-definition content. These are the
/// active picture sizes we target, not limits on the GS DISPLAY registers.
/// In Contra, DY 50 and 51 each cover 448 lines. Showing line 499 would
/// blend only the last row of circuit 1 with BGCOLOR at PMODE.ALP 0x7f.
pub fn raster_limit(smode1: u64) -> (u32, u32) {
    let pal = (smode1 >> 13) & 3 == 3;
    let field_lines = if pal { 256 } else { 224 };
    (640, 2 * field_lines)
}

/// The native sampling grid, before any presentation scale is applied.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Layout {
    pub w: u32,
    pub h: u32,
    pub x0: u32,
    pub y0: u32,
    pub hu: u32,
    pub vu: u32,
}

/// Fold interlaced field reads into the vertical sample spacing once.
pub(crate) fn scan_display(display: u64, smode2: u64) -> Display {
    let mut d = Display::from(display);
    d.magv = (d.magv + 1) * field_factor(smode2) - 1;
    d
}

/// DISPLAY positions are in clocks and lines. DW, DH and magnification
/// fields encode one less than the span or stride. Ignore inactive
/// registers even when they retain the previous frame's geometry.
pub(crate) fn layout(pm: Pmode, smode1: u64, first: Display, second: Display) -> Layout {
    let (a, b) = match (pm.en1, pm.en2) {
        (true, true) => (first, second),
        (true, false) => (first, first),
        (false, true) => (second, second),
        (false, false) => return Layout::default(),
    };
    let x0 = a.dx.min(b.dx);
    let y0 = a.dy.min(b.dy);
    let clocks = (a.dx + a.dw).max(b.dx + b.dw) - x0 + 1;
    let lines = (a.dy + a.dh).max(b.dy + b.dh) - y0 + 1;
    let hu = a.magh.min(b.magh) + 1;
    let vu = a.magv.min(b.magv) + 1;
    let (width, height) = raster_limit(smode1);
    Layout {
        w: width.min(clocks / hu),
        h: height.min(lines / vu),
        x0, y0, hu, vu,
    }
}

/// assumption: circuit 1's pixel alpha is 0x80 = 1.0 (doubled, clamped
/// to 255) while PMODE.ALP is 0xFF = 1.0.
pub fn merge_alpha(pixel_a: u32, pm: &Pmode) -> u32 {
    if pm.mmod {
        pm.alp
    } else {
        (pixel_a * 2).min(255)
    }
}

/// out = (c1 * a + bg * (255 - a)) / 255, rounded to nearest.
pub fn merge_channel(c1: u32, bg: u32, a: u32) -> u32 {
    (c1 * a + bg * (255 - a) + 127) / 255
}

/// Buffer line that field `odd` scans out for its row `row` when an
/// interlaced field reads every other line of a full-frame buffer.
pub fn field_line(row: u32, odd: bool) -> u32 {
    row * 2 + odd as u32
}

/// Raster lines per buffer line beyond MAGV: 2 in interlaced FIELD
/// reading (SMODE2 INT = 1, FFMD = 1), else 1. DISPLAY.DH counts the
/// lines of the whole frame, while each field reads consecutive buffer
/// lines: the picture is (DH+1)/(MAGV+1)/2 buffer lines tall. Observed:
/// a 448-line DH over a 224-line buffer otherwise shows the picture
/// twice (top and bottom halves).
pub fn field_factor(smode2: u64) -> u32 {
    if smode2 & 3 == 3 { 2 } else { 1 }
}

#[derive(Clone, Copy)]
struct Circuit {
    fb: Dispfb,
    d: Display,
}

impl Circuit {
    /// MAGV folded with the field factor: buffer line = (line - DY) /
    /// (MAGV + 1) / factor.
    fn new(dispfb: u64, display: u64, smode2: u64) -> Self {
        Circuit {
            fb: Dispfb::from(dispfb),
            d: scan_display(display, smode2),
        }
    }

    fn covers(&self, vck: u32, line: u32) -> bool {
        vck >= self.d.dx
            && vck < self.d.dx + self.d.dw + 1
            && line >= self.d.dy
            && line < self.d.dy + self.d.dh + 1
    }

    /// 0xAABBGGRR-like CT32 colour of the pixel under (vck, line).
    fn pixel(&self, mem: &[u8], vck: u32, line: u32) -> u32 {
        let x = self.fb.dbx + (vck - self.d.dx) / (self.d.magh + 1);
        let y = self.fb.dby + (line - self.d.dy) / (self.d.magv + 1);
        let raw = read_pixel(mem, self.fb.psm, self.fb.fbp * 32, self.fb.fbw, x, y);
        super::pixel::fb_color(raw, self.fb.psm)
    }
}

impl Gs {
    /// The PCRTC picture as 0x00RRGGBB, returns (width, height); (0, 0)
    /// when both circuits are off.
    pub fn output(&self, out: &mut Vec<u32>) -> (usize, usize) {
        out.clear();
        let pm = Pmode::from(self.pmode);
        let c1 = Circuit::new(self.dispfb1, self.display1, self.smode2);
        let c2 = Circuit::new(self.dispfb2, self.display2, self.smode2);
        let Layout { w, h, x0, y0, hu, vu } = layout(pm, self.smode1, c1.d, c2.d);
        let bg = self.bgcolor as u32 & 0xFF_FFFF;
        out.reserve((w * h) as usize);
        for r in 0..h {
            let line = y0 + r * vu;
            for col in 0..w {
                let vck = x0 + col * hu;
                let back = if !pm.slbg && pm.en2 && c2.covers(vck, line) {
                    c2.pixel(&self.mem, vck, line)
                } else {
                    bg
                };
                let px = if pm.en1 && c1.covers(vck, line) {
                    let p = c1.pixel(&self.mem, vck, line);
                    let a = merge_alpha(p >> 24, &pm);
                    let ch = |s: u32| merge_channel(p >> s & 0xFF, back >> s & 0xFF, a) << s;
                    ch(0) | ch(8) | ch(16)
                } else {
                    back
                };
                // CT32 order (R low) to 0x00RRGGBB.
                out.push((px & 0xFF) << 16 | (px & 0xFF00) | (px >> 16 & 0xFF));
            }
        }
        (w as usize, h as usize)
    }
}
