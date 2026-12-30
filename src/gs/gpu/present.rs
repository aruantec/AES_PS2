//! PCRTC output at k x and the presentation filters, as CPU reference
//! functions; `present.wgsl` runs the same integer math on the GPU.
//! Nothing here is emulated state: savestates and dumps never see it.
//!
//! Pictures are 0x00RRGGBB, like `Gs::output`.

use crate::gs::pcrtc::{merge_alpha, merge_channel};
use crate::gs::pixel::fb_color;
use crate::gs::regs::*;
use crate::gs::swizzle::{
    addr_psmct16, addr_psmct16s, addr_psmct32, addr_psmt4, addr_psmt8, addr_psmz16, addr_psmz16s,
    addr_psmz32,
};
use crate::gs::{CSR_FIELD, Gs};

/// The PCRTC registers a picture is made from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Crtc {
    pub pmode: u64,
    pub smode1: u64,
    pub smode2: u64,
    pub dispfb1: u64,
    pub display1: u64,
    pub dispfb2: u64,
    pub display2: u64,
    pub bgcolor: u64,
    /// The field being shown is the odd one (CSR.FIELD).
    pub odd: bool,
}

impl Crtc {
    pub fn from_gs(gs: &Gs) -> Crtc {
        Crtc {
            pmode: gs.pmode,
            smode1: gs.smode1,
            smode2: gs.smode2,
            dispfb1: gs.dispfb1,
            display1: gs.display1,
            dispfb2: gs.dispfb2,
            display2: gs.display2,
            bgcolor: gs.bgcolor,
            odd: gs.csr & CSR_FIELD != 0,
        }
    }

    /// SMODE2.INT: interlaced output.
    pub fn interlaced(&self) -> bool {
        self.smode2 & 1 != 0
    }

    /// SMODE2.FFMD: each field reads its own (half-height) picture.
    pub fn field_mode(&self) -> bool {
        self.smode2 & 2 != 0
    }
}

pub use crate::gs::pcrtc::Layout;

pub fn layout(c: &Crtc) -> Layout {
    use crate::gs::pcrtc;
    pcrtc::layout(
        Pmode::from(c.pmode),
        c.smode1,
        pcrtc::scan_display(c.display1, c.smode2),
        pcrtc::scan_display(c.display2, c.smode2),
    )
}

/// Word index, shift and mask of a pixel (as `locate` in swizzle.wgsl).
pub fn locate(psm: u32, bp: u32, bw: u32, x: u32, y: u32) -> (usize, u32, u32) {
    match psm {
        PSMCT24 => (addr_psmct32(bp, bw, x, y), 0, 0xFF_FFFF),
        PSMCT16 => {
            let h = addr_psmct16(bp, bw, x, y);
            (h >> 1, (h as u32 & 1) * 16, 0xFFFF)
        }
        PSMCT16S => {
            let h = addr_psmct16s(bp, bw, x, y);
            (h >> 1, (h as u32 & 1) * 16, 0xFFFF)
        }
        PSMT8 => {
            let b = addr_psmt8(bp, bw, x, y);
            (b >> 2, (b as u32 & 3) * 8, 0xFF)
        }
        PSMT4 => {
            let n = addr_psmt4(bp, bw, x, y);
            (n >> 3, (n as u32 & 7) * 4, 0xF)
        }
        PSMT8H => (addr_psmct32(bp, bw, x, y), 24, 0xFF),
        PSMT4HL => (addr_psmct32(bp, bw, x, y), 24, 0xF),
        PSMT4HH => (addr_psmct32(bp, bw, x, y), 28, 0xF),
        PSMZ32 => (addr_psmz32(bp, bw, x, y), 0, 0xFFFF_FFFF),
        PSMZ24 => (addr_psmz32(bp, bw, x, y), 0, 0xFF_FFFF),
        PSMZ16 => {
            let h = addr_psmz16(bp, bw, x, y);
            (h >> 1, (h as u32 & 1) * 16, 0xFFFF)
        }
        PSMZ16S => {
            let h = addr_psmz16s(bp, bw, x, y);
            (h >> 1, (h as u32 & 1) * 16, 0xFFFF)
        }
        _ => (addr_psmct32(bp, bw, x, y), 0, 0xFFFF_FFFF),
    }
}

#[derive(Clone, Copy)]
struct Circuit {
    fb: Dispfb,
    d: Display,
}

impl Circuit {
    fn covers(&self, vck: u32, line: u32) -> bool {
        vck >= self.d.dx
            && vck < self.d.dx + self.d.dw + 1
            && line >= self.d.dy
            && line < self.d.dy + self.d.dh + 1
    }
}

/// The PCRTC picture at k x. `word(w, j)` reads word `w` of sample plane
/// `j` (k = 1: native memory). Output sample (OX, OY) takes the hi-res
/// buffer sample under it: the native output position decides coverage
/// and merging exactly as `Gs::output`; its sub-position picks the
/// buffer's sample plane (through MAGH / MAGV, so a magnified circuit
/// still reads its own hi-res samples).
pub fn pcrtc(c: &Crtc, k: u32, word: &dyn Fn(usize, u32) -> u32) -> (Vec<u32>, usize, usize) {
    let l = layout(c);
    let (w, h) = (l.w * k, l.h * k);
    let mut out = Vec::with_capacity((w * h) as usize);
    if l.w == 0 || l.h == 0 {
        return (out, 0, 0);
    }
    let pm = Pmode::from(c.pmode);
    let circuit = |fb: u64, d: u64| Circuit {
        fb: Dispfb::from(fb),
        d: crate::gs::pcrtc::scan_display(d, c.smode2),
    };
    let c1 = circuit(c.dispfb1, c.display1);
    let c2 = circuit(c.dispfb2, c.display2);
    let pix = |ci: &Circuit, vck: u32, line: u32, sx: u32, sy: u32| -> u32 {
        let bx = ci.fb.dbx * k + ((vck - ci.d.dx) * k + sx * l.hu) / (ci.d.magh + 1);
        let by = ci.fb.dby * k + ((line - ci.d.dy) * k + sy * l.vu) / (ci.d.magv + 1);
        let (x, y) = (bx / k, by / k);
        let j = (by % k) * k + bx % k;
        let (wi, sh, m) = locate(ci.fb.psm, ci.fb.fbp * 32, ci.fb.fbw, x, y);
        let raw = (word(wi, j) >> sh) & m;
        if k > 1 && matches!(ci.fb.psm, PSMCT16 | PSMCT16S | PSMZ16 | PSMZ16S) {
            return undithered(&ci.fb, raw, bx, by, k, word);
        }
        fb_color(raw, ci.fb.psm)
    };
    let bg = c.bgcolor as u32 & 0xFF_FFFF;
    for oy in 0..h {
        let (r, sy) = (oy / k, oy % k);
        let line = l.y0 + r * l.vu;
        for ox in 0..w {
            let (col, sx) = (ox / k, ox % k);
            let vck = l.x0 + col * l.hu;
            let back = if !pm.slbg && pm.en2 && c2.covers(vck, line) {
                pix(&c2, vck, line, sx, sy)
            } else {
                bg
            };
            let px = if pm.en1 && c1.covers(vck, line) {
                let p = pix(&c1, vck, line, sx, sy);
                let a = merge_alpha(p >> 24, &pm);
                let ch = |s: u32| merge_channel(p >> s & 0xFF, back >> s & 0xFF, a) << s;
                ch(0) | ch(8) | ch(16)
            } else {
                back
            };
            out.push((px & 0xFF) << 16 | (px & 0xFF00) | (px >> 16 & 0xFF));
        }
    }
    (out, w as usize, h as usize)
}

/// The color a sample of a dithered 16-bit buffer stands for: the mean of the
/// 4 x 4 samples of the pattern around it that are at most one step away, from
/// 4x on two.
fn undithered(fb: &Dispfb, raw: u32, bx: u32, by: u32, k: u32, word: &dyn Fn(usize, u32) -> u32) -> u32 {
    let fives = |v: u32| [0, 5, 10].map(|s| (v >> s & 31) as i32);
    let own = fives(raw);
    let (mut sum, mut n) = ([0; 3], 0);
    for y in (by & !3)..(by & !3) + 4 {
        for x in (bx & !3)..(bx & !3) + 4 {
            let (wi, sh, _) = locate(fb.psm, fb.fbp * 32, fb.fbw, x / k, y / k);
            let s = fives(word(wi, (y % k) * k + x % k) >> sh);
            if (0..3).all(|i| (s[i] - own[i]).abs() <= if k < 4 { 1 } else { 2 }) {
                (0..3).for_each(|i| sum[i] += s[i]);
                n += 1;
            }
        }
    }
    let m = sum.map(|v| ((v * 8 + n / 2) / n) as u32);
    m[0] | m[1] << 8 | m[2] << 16 | fb_color(raw, fb.psm) & 0xFF00_0000
}

/// A picture (0x00RRGGBB).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Pic {
    pub px: Vec<u32>,
    pub w: usize,
    pub h: usize,
}

impl Pic {
    fn at(&self, x: usize, y: usize) -> u32 {
        self.px[y * self.w + x]
    }
}

/// Deinterlacing of interlaced output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Deinterlace {
    /// The picture as the PCRTC reads it.
    #[default]
    Off,
    /// What a CRT shows: this field's lines plus the previous field's.
    Weave,
    /// This field's lines, the others interpolated.
    Bob,
    /// Both fields averaged.
    Blend,
    /// Weave where the previous field still matches, bob where it moved.
    Adaptive,
}

/// Post-processing of the presented picture.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Post {
    #[default]
    None,
    /// Edge smoothing where the local luma contrast is high.
    Aa,
    /// Unsharp mask, strength / 256.
    Sharpen(u8),
}

/// Presentation choices (front-end settings, never emulated state).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PresentOpts {
    /// Return a leased high-resolution texture plus a native CPU preview.
    /// Callers must consume the texture before requesting another frame.
    pub gpu_output: bool,
    pub deinterlace: Deinterlace,
    /// Keep the half-line offset between the fields (bob jitters like
    /// the TV); false removes it (both fields line-doubled in place).
    pub field_offset: bool,
    /// Bilinear instead of nearest sampling when resizing to `out_size`.
    pub smooth: bool,
    /// Resize the picture to this size (None: keep it).
    pub out_size: Option<(u32, u32)>,
    pub post: Post,
    /// Any number of the front end. It comes back with the field's picture
    /// (`Ps2::picture_tag`), which can be finished several fields later.
    pub tag: u64,
}

/// assumption: per-channel difference above which a pixel counts as
/// moving for the adaptive deinterlacer.
pub const MOTION_THRESHOLD: u32 = 24;
/// assumption: luma range of a 5-pixel cross above which AA smooths.
pub const AA_THRESHOLD: u32 = 32;

pub fn avg2(a: u32, b: u32) -> u32 {
    let ch = |s: u32| ((a >> s & 0xFF) + (b >> s & 0xFF)).div_ceil(2) << s;
    ch(0) | ch(8) | ch(16)
}

fn diff(a: u32, b: u32) -> u32 {
    (0..3)
        .map(|i| (a >> (8 * i) & 0xFF).abs_diff(b >> (8 * i) & 0xFF))
        .max()
        .unwrap()
}

/// Deinterlacer mode word shared with the shader.
pub fn deint_mode(m: Deinterlace) -> u32 {
    match m {
        Deinterlace::Off => 0,
        Deinterlace::Weave => 1,
        Deinterlace::Bob => 2,
        Deinterlace::Blend => 3,
        Deinterlace::Adaptive => 4,
    }
}

/// Output height of the deinterlacer for an input of `h` lines.
pub fn deint_height(h: usize, field_mode: bool, mode: Deinterlace, interlaced: bool) -> usize {
    if !interlaced || mode == Deinterlace::Off || !field_mode {
        h
    } else {
        h * 2
    }
}

/// One output pixel of the deinterlacer (CPU twin of `deint` in
/// present.wgsl). `cur` / `prev` read input lines (clamped by caller).
#[allow(clippy::too_many_arguments)]
fn deint_px(
    x: usize,
    y: usize,
    h: usize,
    field_mode: bool,
    p: usize,
    mode: u32,
    offset: bool,
    cur: &dyn Fn(usize, usize) -> u32,
    prev: &dyn Fn(usize, usize) -> u32,
) -> u32 {
    if field_mode {
        // Output line y belongs to parity y & 1; this field is parity p.
        let own = (y & 1) == p;
        let i = y / 2;
        let bob = |y: usize| -> u32 {
            // Neighbouring lines of parity p: (y - 1) and (y + 1).
            let up = if y >= 1 && y - 1 >= p {
                Some((y - 1 - p) / 2)
            } else {
                None
            };
            let dn = if (y + 1 - p) / 2 < h {
                Some((y + 1 - p) / 2)
            } else {
                None
            };
            match (up, dn) {
                (Some(a), Some(b)) => avg2(cur(x, a), cur(x, b)),
                (Some(a), None) => cur(x, a),
                (None, Some(b)) => cur(x, b),
                (None, None) => cur(x, 0),
            }
        };
        match mode {
            1 => {
                if own {
                    cur(x, i)
                } else {
                    prev(x, i)
                }
            }
            2 => {
                if !offset {
                    cur(x, i)
                } else if own {
                    cur(x, i)
                } else {
                    bob(y)
                }
            }
            3 => avg2(cur(x, i), prev(x, i)),
            _ => {
                if own {
                    cur(x, i)
                } else {
                    let b = bob(y);
                    let w = prev(x, i);
                    if diff(w, b) > MOTION_THRESHOLD { b } else { w }
                }
            }
        }
    } else {
        let own = (y & 1) == p;
        let bob = |y: usize| -> u32 {
            let up = y.checked_sub(1);
            let dn = if y + 1 < h { Some(y + 1) } else { None };
            match (up, dn) {
                (Some(a), Some(b)) => avg2(cur(x, a), cur(x, b)),
                (Some(a), None) => cur(x, a),
                (None, Some(b)) => cur(x, b),
                (None, None) => cur(x, y),
            }
        };
        let weave = |y: usize| -> u32 { if (y & 1) == p { cur(x, y) } else { prev(x, y) } };
        match mode {
            1 => weave(y),
            2 => {
                if !offset {
                    cur(x, (y - (y & 1) + p).min(h - 1))
                } else if own {
                    cur(x, y)
                } else {
                    bob(y)
                }
            }
            3 => {
                let o = if (y ^ 1) < h { y ^ 1 } else { y };
                avg2(weave(y), weave(o))
            }
            _ => {
                if own {
                    cur(x, y)
                } else {
                    let b = bob(y);
                    let w = prev(x, y);
                    if diff(w, b) > MOTION_THRESHOLD { b } else { w }
                }
            }
        }
    }
}

/// Deinterlaces `cur` (a field picture when `field_mode`, else a whole
/// frame) against the previous picture (`cur` itself when None or of
/// another size).
pub fn deinterlace(cur: &Pic, prev: Option<&Pic>, c: &Crtc, o: &PresentOpts) -> Pic {
    let mode = deint_mode(o.deinterlace);
    if !c.interlaced() || mode == 0 || cur.w == 0 || cur.h == 0 {
        return cur.clone();
    }
    let prev = prev.filter(|p| p.w == cur.w && p.h == cur.h).unwrap_or(cur);
    let fm = c.field_mode();
    let oh = deint_height(cur.h, fm, o.deinterlace, true);
    let p = c.odd as usize;
    let rc = |x: usize, y: usize| cur.at(x, y);
    let rp = |x: usize, y: usize| prev.at(x, y);
    let mut px = Vec::with_capacity(cur.w * oh);
    for y in 0..oh {
        for x in 0..cur.w {
            px.push(deint_px(x, y, cur.h, fm, p, mode, o.field_offset, &rc, &rp));
        }
    }
    Pic {
        px,
        w: cur.w,
        h: oh,
    }
}

/// Resizes to (ow, oh): nearest, or bilinear with 8-bit weights at pixel
/// centres (edges clamped).
pub fn resample(src: &Pic, ow: usize, oh: usize, smooth: bool) -> Pic {
    let mut px = Vec::with_capacity(ow * oh);
    let (w, h) = (src.w as i64, src.h as i64);
    for oy in 0..oh as i64 {
        for ox in 0..ow as i64 {
            if !smooth {
                px.push(src.at((ox * w / ow as i64) as usize, (oy * h / oh as i64) as usize));
                continue;
            }
            let fx = (2 * ox + 1) * w * 128 / ow as i64 - 128;
            let fy = (2 * oy + 1) * h * 128 / oh as i64 - 128;
            let (x0, y0, ax, ay) = (fx >> 8, fy >> 8, (fx & 255) as u32, (fy & 255) as u32);
            let cx = |x: i64| x.clamp(0, w - 1) as usize;
            let cy = |y: i64| y.clamp(0, h - 1) as usize;
            let (c00, c10) = (src.at(cx(x0), cy(y0)), src.at(cx(x0 + 1), cy(y0)));
            let (c01, c11) = (src.at(cx(x0), cy(y0 + 1)), src.at(cx(x0 + 1), cy(y0 + 1)));
            let ch = |s: u32| {
                let g = |c: u32| c >> s & 0xFF;
                let v = g(c00) * (256 - ax) * (256 - ay)
                    + g(c10) * ax * (256 - ay)
                    + g(c01) * (256 - ax) * ay
                    + g(c11) * ax * ay;
                ((v + 32768) >> 16) << s
            };
            px.push(ch(0) | ch(8) | ch(16));
        }
    }
    Pic { px, w: ow, h: oh }
}

pub fn luma(c: u32) -> u32 {
    ((c >> 16 & 0xFF) * 77 + (c >> 8 & 0xFF) * 150 + (c & 0xFF) * 29) >> 8
}

/// AA or sharpening over the 5-pixel cross (edges clamped).
pub fn post(src: &Pic, p: Post) -> Pic {
    if p == Post::None || src.w == 0 || src.h == 0 {
        return src.clone();
    }
    let (w, h) = (src.w, src.h);
    let mut px = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let c = src.at(x, y);
            let n = src.at(x, y.saturating_sub(1));
            let s = src.at(x, (y + 1).min(h - 1));
            let wv = src.at(x.saturating_sub(1), y);
            let e = src.at((x + 1).min(w - 1), y);
            let ch = |v: u32, sh: u32| (v >> sh & 0xFF) as i32;
            let out = match p {
                Post::Aa => {
                    let l = [luma(c), luma(n), luma(s), luma(wv), luma(e)];
                    let (mn, mx) = (*l.iter().min().unwrap(), *l.iter().max().unwrap());
                    if mx - mn >= AA_THRESHOLD {
                        let f = |sh: u32| {
                            ((4 * ch(c, sh) + ch(n, sh) + ch(s, sh) + ch(wv, sh) + ch(e, sh) + 4)
                                >> 3) as u32
                        };
                        f(0) | f(8) << 8 | f(16) << 16
                    } else {
                        c
                    }
                }
                Post::Sharpen(k) => {
                    let f = |sh: u32| {
                        let lap = 4 * ch(c, sh) - ch(n, sh) - ch(s, sh) - ch(wv, sh) - ch(e, sh);
                        (ch(c, sh) + ((lap * k as i32) >> 8)).clamp(0, 255) as u32
                    };
                    f(0) | f(8) << 8 | f(16) << 16
                }
                Post::None => c,
            };
            px.push(out);
        }
    }
    Pic { px, w, h }
}

/// The whole presentation chain on the CPU (reference for the GPU).
pub fn present_ref(cur: &Pic, prev: Option<&Pic>, c: &Crtc, o: &PresentOpts) -> Pic {
    let d = deinterlace(cur, prev, c, o);
    let r = match o.out_size {
        Some((ow, oh))
            if (ow as usize, oh as usize) != (d.w, d.h) && ow > 0 && oh > 0 && d.w > 0 =>
        {
            resample(&d, ow as usize, oh as usize, o.smooth)
        }
        _ => d,
    };
    post(&r, o.post)
}
