//! The canvas against the kernels: both draw the same GS work. Depths and
//! alphas have to be equal; colours may differ by what the fixed blending
//! function rounds. Without a usable adapter the tests print a note and pass.

use super::tests::{Rng, gpu, pack_pixels};
use super::*;
use crate::gs::regs::*;
use crate::gs::swizzle::{addr_psmct32, addr_psmz32};

/// First pages of two frame buffers and their depth buffer, pages in a row,
/// and the pixels of a side.
const FRAMES: [u32; 2] = [0, 32];
const DEPTH: u32 = 64;
const WIDTH: u32 = 2;
const SIDE: u32 = 128;
/// Blocks of the textures and their palettes.
const TEXTURE: u32 = 0x1000;
const PALETTE: u32 = 0x3000;

/// The same work for two renderers, one of them without the canvas.
struct Both {
    gs: Gs,
    canvas: GsGpu,
    kernels: GsGpu,
}

impl Both {
    fn new(k: u32) -> Option<Both> {
        let (mut canvas, mut kernels) = (gpu()?, gpu()?);
        if canvas.core.canvas.is_none() {
            eprintln!("canvas tests skipped: the adapter lacks a feature it needs");
            return None;
        }
        kernels.rasterize = false;
        canvas.set_scale(k);
        kernels.set_scale(k);
        let mut both = Both { gs: Gs::new(), canvas, kernels };
        both.start(0);
        Some(both)
    }

    /// Memory as it is before a scene: smooth pictures and depths, so that a
    /// texel further on is a small step.
    fn start(&mut self, seed: u32) {
        let mut gs = Gs::new();
        let mut put = |at: usize, v: u32| gs.mem[at * 4..at * 4 + 4].copy_from_slice(&v.to_le_bytes());
        for y in 0..SIDE {
            for x in 0..SIDE {
                for (n, &frame) in FRAMES.iter().enumerate() {
                    let (a, b) = (x + seed * 7, y + n as u32 * 40);
                    let alpha = (x / 16 + y / 16 + n as u32) % 3 * 0x40;
                    put(addr_psmct32(frame * 32, WIDTH, x, y), a & 127 | (b & 127) << 8 | (a + b >> 1 & 127) << 16 | alpha << 24);
                }
                let z = (x + 2 * y + seed * 13) % 384;
                put(addr_psmz32(DEPTH * 32, WIDTH, x, y), z << 22 | z << 14 | z << 6);
            }
        }
        self.canvas.upload_all(&gs);
        self.kernels.upload_all(&gs);
        gs.events = Some(Vec::new());
        self.gs = gs;
    }

    fn flush(&mut self) {
        let events = self.gs.events.replace(Vec::new()).unwrap_or_default();
        for g in [&mut self.canvas, &mut self.kernels] {
            g.submit(&events);
            if let Some(e) = g.error() { panic!("GPU error: {e}"); }
        }
    }

    /// The frames and the depths of both, each as `differ` wants them.
    fn planes(&mut self) -> [[Vec<u32>; 3]; 2] {
        let kk = (self.canvas.scale() * self.canvas.scale()) as usize;
        [&mut self.canvas, &mut self.kernels].map(|g| {
            let all = g.read_pages(DEPTH as u64 + 32);
            [FRAMES[0], FRAMES[1], DEPTH].map(|p| all[p as usize * 2048 * kk..(p as usize + 8) * 2048 * kk].to_vec())
        })
    }

    /// Everything both hold is the same: alphas exactly, colours within
    /// `slack` and depths as far as the canvas knows them. The share of
    /// samples for which it isn't, in a thousand.
    fn differ(&mut self, zpsm: u32, slack: [i32; 2]) -> [f64; 3] {
        let [a, b] = self.planes();
        // The highest 24 bits in use, or two depths of 16 bits.
        let deep = |z: u32| if zpsm == PSMZ32 { z >> (8 - z.leading_zeros().min(8)) << (8 - z.leading_zeros().min(8)) } else { z };
        std::array::from_fn(|i| {
            let far = |a: u32, b: u32| match i {
                2 => deep(a) != deep(b),
                _ => a >> 24 != b >> 24 || (0..3).any(|c| (a >> (8 * c) & 255).abs_diff(b >> (8 * c) & 255) as i32 > slack[i]),
            };
            let n = a[i].iter().zip(&b[i]).filter(|(a, b)| a != b && far(**a, **b)).count();
            n as f64 * 1000.0 / a[i].len() as f64
        })
    }
}

/// What a scene has to work with.
struct Scene {
    r: Rng,
    /// Alphas above one; then nothing unknown to the recorder is a factor.
    bright: bool,
    zpsm: u32,
    /// Format, base and size of the textures, and what rounding they have.
    textures: Vec<(u32, u32, u32, i32)>,
    /// A palette out of a frame, with its rounding.
    palette: Option<(u32, i32)>,
    /// What rounding may add up to in each frame.
    slack: [i32; 2],
    said: Vec<String>,
}

fn upload(g: &mut Gs, bp: u32, bw: u32, psm: u32, w: u32, h: u32, texels: &[u32]) {
    upload_at(g, bp, bw, psm, [0, 0, w, h], texels);
}

fn upload_at(g: &mut Gs, bp: u32, bw: u32, psm: u32, [x, y, w, h]: [u32; 4], texels: &[u32]) {
    g.write_reg(BITBLTBUF, (bp as u64) << 32 | (bw as u64) << 48 | (psm as u64) << 56);
    g.write_reg(TRXPOS, (x as u64) << 32 | (y as u64) << 48);
    g.write_reg(TRXREG, w as u64 | (h as u64) << 32);
    g.write_reg(TRXDIR, 0);
    for d in pack_pixels(psm_bits(psm), texels) { g.write_reg(HWREG, d); }
}

/// The state of sprites that work on whole pages.
fn plain_state(g: &mut Gs, page: u32, psm: u32, mask: u32) {
    g.write_reg(FRAME_1, (page | WIDTH << 16 | psm << 24) as u64 | (mask as u64) << 32);
    g.write_reg(ZBUF_1, (DEPTH | 1 << 24) as u64 | 1 << 32);
    g.write_reg(TEST_1, 1 << 16 | 1 << 17);
    g.write_reg(SCISSOR_1, 127 << 16 | 1023 << 48);
    g.write_reg(XYOFFSET_1, 0);
    g.write_reg(TEXA, 0x80 << 32);
    g.write_reg(TEX1_1, 0);
    g.write_reg(CLAMP_1, 1 | 1 << 2);
    for (reg, v) in [(FBA_1, 0), (PABE, 0), (COLCLAMP, 1)] { g.write_reg(reg, v); }
}

fn sprite(g: &mut Gs, [x0, y0, x1, y1]: [u32; 4], uv: Option<[u32; 2]>, z: u32) {
    for (x, y) in [(x0, y0), (x1, y1)] {
        if let Some([u, v]) = uv { g.write_reg(UV, ((u + x - x0) * 16 + 8) as u64 | (((v + y - y0) * 16 + 8) as u64) << 16); }
        g.write_reg(XYZ2, (x * 16) as u64 | ((y * 16) as u64) << 16 | (z as u64) << 32);
    }
}

/// Byte 1 or 3 of every word of a buffer to byte 1 or 3 of another, as
/// columns of 16-bit pixels.
fn move_byte(g: &mut Gs, (from, psm, by): (u32, u32, u32), (to, at): (u32, u32)) {
    plain_state(g, to, PSMCT16, 0x3fff);
    g.write_reg(TEX0_1, (from * 32 | WIDTH << 14 | psm << 20) as u64 | 10 << 26 | 10 << 30 | 1 << 34 | 1 << 35);
    g.write_reg(PRIM, (PRIM_SPRITE | 1 << 4 | 1 << 8) as u64);
    for x in (0..SIDE).step_by(16) {
        let (dx, sx) = (x + (at - 1) * 4, x + (by - 1) * 4);
        sprite(g, [dx, 0, dx + 8, SIDE * 2], Some([sx, 0]), 0);
    }
}

/// The alpha of a frame through a palette, in two halves.
fn map_alpha(g: &mut Gs, page: u32, palette: u32, tint: u32) {
    plain_state(g, page, PSMCT32, 0xff_ffff);
    g.write_reg(TEX0_1, (page * 32 | WIDTH << 14 | PSMT8H << 20) as u64 | 7 << 26 | 7 << 30 | 1 << 34 | (palette as u64) << 37 | 1 << 61);
    g.write_reg(PRIM, (PRIM_SPRITE | 1 << 4 | 1 << 6 | 1 << 8) as u64);
    g.write_reg(RGBAQ, (0x80_8080 | tint << 24) as u64);
    for x in [0, SIDE / 2] { sprite(g, [x, 0, x + SIDE / 2, SIDE], Some([x, 0]), 0); }
}

impl Scene {
    /// Work on whole pages, for which the canvas has ways of its own: a byte
    /// of every word goes somewhere else, an alpha goes through a palette, a
    /// depth buffer is drawn over as if it were a picture.
    fn whole_pages(&mut self, g: &mut Gs) {
        let r = &mut self.r;
        let onto = r.below(2) as usize;
        let to = FRAMES[onto];
        let deep = self.zpsm & 2 == 0;
        self.said.push(match r.below(6) {
            // Only an alpha or a depth is the same to the last bit.
            0 => { move_byte(g, (FRAMES[1 - onto], PSMCT16, 3), (to, 3)); format!("alpha from the other to {onto}") }
            1 => { move_byte(g, (to, PSMCT16, 3), (to, 1)); format!("alpha to green of {onto}") }
            2 if deep && !self.bright => { move_byte(g, (DEPTH, PSMZ16, 1), (to, 1)); format!("depth to green of {onto}") }
            3 => {
                let (n, tint) = (r.below(4), r.pick(&[0x80, 0x40]));
                map_alpha(g, to, PALETTE + n * 0x40, tint);
                format!("alpha of {onto} through palette {n}, {tint:x}")
            }
            4 if self.zpsm == PSMZ24 => {
                plain_state(g, DEPTH, r.pick(&[PSMCT24, PSMZ24]), 0);
                let (alpha, color) = (r.pick(&[0xa4u32, 0xa4, 0x44, 0x68]) as u64 | 0x80 << 32, if r.chance(50) { 0xff_ffff } else { r.next() & 0xff_ffff });
                g.write_reg(ALPHA_1, alpha);
                g.write_reg(PRIM, (PRIM_SPRITE | 1 << 6) as u64);
                g.write_reg(RGBAQ, (color | 0x80 << 24) as u64);
                for y in [0, SIDE / 2] { sprite(g, [0, y, SIDE, y + SIDE / 2], None, 0); }
                format!("depths turned, {alpha:x} {color:x}")
            }
            5 if self.zpsm == PSMZ24 => {
                // The upper half as depths, the lower one as a frame.
                let (color, near) = (r.next() & 0xff_ffff, r.chance(50));
                plain_state(g, DEPTH + 4, r.pick(&[PSMCT24, PSMZ24]), 0);
                g.write_reg(ZBUF_1, (DEPTH | 1 << 24) as u64 | (!near as u64) << 32);
                g.write_reg(PRIM, PRIM_SPRITE as u64);
                g.write_reg(RGBAQ, color as u64);
                let h = r.pick(&[SIDE / 2, SIDE / 2, 40]);
                for x in [0, SIDE / 2] { sprite(g, [x, 0, x + SIDE / 2, h], None, color); }
                format!("depths set to {color:x}, both {near}, {h} lines")
            }
            _ => return,
        });
    }

    /// Data that goes past the drawing.
    fn move_data(&mut self, g: &mut Gs) {
        let r = &mut self.r;
        let (a, b) = (r.below(2) as usize, r.below(2) as usize);
        let (x, y, w, h) = (8 * r.below(8), r.below(60), 8 * (1 + r.below(8)), 1 + r.below(64));
        self.said.push(match r.below(3) {
            0 => {
                let psm = r.pick(&[PSMCT32, PSMCT24, PSMT8H, PSMT4HL, PSMT4HH]);
                // No alpha above one: a picture's is not known to the recorder.
                let last = if psm == PSMT4HH { 8 } else { 16 };
                let texels: Vec<u32> = (0..w * h).map(|i| (i % w + i / w) % last * if psm == PSMCT32 || psm == PSMCT24 { 0x08_0808 } else { 1 }).collect();
                upload_at(g, FRAMES[a] * 32, WIDTH, psm, [x, y, w, h], &texels);
                format!("upload to {a}, {psm:x} {x},{y} {w} x {h}")
            }
            1 => {
                // To the other frame, or a texture.
                let (n, frame) = (r.below(4), r.chance(50) && a != b);
                let (bp, bw, dx, dy) = if frame { (FRAMES[b] * 32, WIDTH, 8 * r.below(8), r.below(60)) } else { (TEXTURE + n * 0x400, 1, 0, 0) };
                g.write_reg(BITBLTBUF, (FRAMES[a] * 32 | WIDTH << 16) as u64 | (bp as u64) << 32 | (bw as u64) << 48);
                g.write_reg(TRXPOS, (x | y << 16) as u64 | (dx as u64) << 32 | (dy as u64) << 48);
                g.write_reg(TRXREG, w as u64 | (h as u64) << 32);
                g.write_reg(TRXDIR, 2);
                if frame { self.slack[b] = self.slack[b].max(self.slack[a]); } else if !self.bright {
                    self.textures[n as usize] = (PSMCT32, bp, 6, self.slack[a]);
                } else {
                    self.textures[n as usize] = (PSMCT24, bp, 6, self.slack[a]);
                }
                format!("copy from {a} {x},{y} {w} x {h} to {}", if frame { format!("{b} {dx},{dy}") } else { format!("texture {n}") })
            }
            _ if self.bright => return,
            _ => {
                let at = FRAMES[a] * 32 + 4 * r.below(32);
                self.palette = Some((at, self.slack[a]));
                format!("palette from {a}, block {at:x}")
            }
        });
    }

    fn new(seed: u64, g: &mut Gs) -> Scene {
        let mut r = Rng(seed);
        let bright = r.chance(30);
        let zpsm = r.pick(&[PSMZ24, PSMZ24, PSMZ32, PSMZ32, PSMZ16, PSMZ16S]);
        let mut textures = Vec::new();
        for i in 0..4 {
            let psm = r.pick(&[PSMCT32, PSMCT24, PSMCT16, PSMCT16S, PSMT8, PSMT4, PSMT8H, PSMT4HL, PSMT4HH]);
            let log = r.range(4, 6) as u32;
            let (bp, side) = (TEXTURE + i * 0x400, 1u32 << log);
            let (sx, sy) = (r.range(1, 3) as u32, r.range(1, 3) as u32);
            let texels: Vec<u32> = (0..side * side).map(|n| {
                let (x, y) = ((n % side) * 2 * sx, (n / side) * 2 * sy);
                let alpha = (x / 32 + y / 16) % 3 * 0x40;
                match psm {
                    PSMCT32 | PSMCT24 => x & 255 | (y & 255) << 8 | (x + y >> 1 & 255) << 16 | alpha << 24,
                    PSMCT16 | PSMCT16S => x >> 3 & 31 | (y >> 3 & 31) << 5 | (x + y >> 4 & 31) << 10 | (alpha & 0x40) << 9,
                    PSMT8 | PSMT8H => x + y & 255,
                    _ => x + y >> 4 & 15,
                }
            }).collect();
            upload(g, bp, 1, psm, side, side, &texels);
            let palette: Vec<u32> = (0..256u32).map(|n| {
                let v = if matches!(psm, PSMT8 | PSMT8H) { n } else { (n & 15) * 16 };
                let alpha = if bright { v } else { v / 2 };
                v | (255 - v) << 8 | v / 2 << 16 | alpha << 24
            }).collect();
            upload(g, PALETTE + i * 0x40, 1, PSMCT32, 16, 16, &palette);
            textures.push((psm, bp, log, 0));
        }
        let mut s = Scene { r, bright, zpsm, textures, palette: None, slack: [0; 2], said: Vec::new() };
        if s.r.chance(75) { s.gather(g); }
        s
    }

    /// Alphas all over both frames, which changes no colour and hardly a
    /// depth but brings all pages onto the canvas: what follows stays there.
    fn gather(&mut self, g: &mut Gs) {
        for frame in FRAMES {
            g.write_reg(FRAME_1, (frame | WIDTH << 16 | PSMCT32 << 24) as u64 | 0xff_ffff << 32);
            g.write_reg(ZBUF_1, (DEPTH | (self.zpsm & 15) << 24) as u64);
            g.write_reg(TEST_1, 1 << 16 | 2 << 17);
            g.write_reg(SCISSOR_1, 127 << 16 | 127 << 48);
            g.write_reg(XYOFFSET_1, 0);
            g.write_reg(FBA_1, 0);
            g.write_reg(PRIM, PRIM_SPRITE as u64);
            g.write_reg(RGBAQ, 0x40 << 24);
            g.write_reg(XYZ2, 0);
            g.write_reg(XYZ2, 2048 | 2048 << 16);
        }
    }

    /// A texture or a palette into the pages of a frame, or a part of one.
    fn stream(&mut self, g: &mut Gs) {
        let r = &mut self.r;
        let frame = r.pick(&FRAMES);
        let shade = r.below(256);
        if r.chance(25) {
            let at = frame * 32 + r.below(8 * 32);
            let colors: Vec<u32> = (0..256).map(|n| (n ^ shade) * 0x10101 | (n / 2) << 24).collect();
            upload(g, at, 1, PSMCT32, 16, 16, &colors);
            self.palette = Some((at, 0));
            return self.said.push(format!("palette at {at:x}"));
        }
        let psm = r.pick(&[PSMCT32, PSMCT24, PSMCT16, PSMCT16S, PSMT8, PSMT8, PSMT4, PSMT4, PSMT4, PSMT8H, PSMT4HL, PSMT4HH]);
        let (log, at) = (r.range(3, 6) as u32, frame * 32 + r.below(7 * 32));
        let side = 1u32 << log;
        let mut rect = [0, 0, side, side];
        if r.chance(30) {
            let (x, y) = (r.below(side), r.below(side));
            rect = [x, y, 1 + r.below(side - x), 1 + r.below(side - y)];
        }
        let texels: Vec<u32> = (0..rect[2] * rect[3]).map(|n| (n % rect[2] * 5 + n / rect[2] * 3 + shade) * 0x0101_0101 & 0x7fff_ffff).collect();
        upload_at(g, at, r.below(2), psm, rect, &texels);
        let i = r.below(4) as usize;
        self.textures[i] = (psm, at, log, 0);
        self.said.push(format!("texture {i} psm {psm:x} at {at:x} log {log} {rect:?}"));
    }

    /// One draw with everything chosen at random.
    fn draw(&mut self, g: &mut Gs) {
        let r = &mut self.r;
        let onto = r.below(2) as usize;
        let sprite = r.chance(45);
        let fpsm = if r.chance(80) { PSMCT32 } else { PSMCT24 };
        let mask = r.pick(&[0u32, 0, 0, 0, 0xff00_0000, 0x00ff_ffff, 0x0000_ff00]);
        g.write_reg(FRAME_1, (FRAMES[onto] | WIDTH << 16 | fpsm << 24) as u64 | (mask as u64) << 32);
        let (zte, ztst, zmsk) = (r.chance(75), 1 + r.below(3), r.chance(40));
        g.write_reg(ZBUF_1, (DEPTH | (self.zpsm & 15) << 24) as u64 | (zmsk as u64) << 32);
        let (ate, atst, aref, afail) = (r.chance(35), r.below(8), r.pick(&[0u32, 0x20, 0x40, 0x60, 0x80]), r.below(4));
        let (date, datm) = (r.chance(8), r.below(2));
        g.write_reg(TEST_1, (ate as u32 | atst << 1 | aref << 4 | afail << 12 | (date as u32) << 14 | datm << 15 | (zte as u32) << 16 | ztst << 17) as u64);
        let (sx0, sy0) = (r.pick(&[0u64, 0, 3]), r.pick(&[0u64, 0, 5]));
        let (sx1, sy1) = (r.pick(&[127u64, 127, 101]), r.pick(&[127u64, 127, 99]));
        g.write_reg(SCISSOR_1, sx0 | sx1 << 16 | sy0 << 32 | sy1 << 48);
        g.write_reg(COLCLAMP, r.chance(90) as u64);
        g.write_reg(PABE, r.chance(8) as u64);
        g.write_reg(FBA_1, (self.bright && r.chance(20)) as u64);
        g.write_reg(FOGCOL, r.next() as u64 & 0xff_ffff);
        g.write_reg(TEXA, r.pick(&[0x80u64, 0x40, 0]) | (r.chance(20) as u64) << 15 | (if self.bright { 0xc0 } else { 0x80 }) << 32);

        // The texture: none, an uploaded one, the other frame, the depths.
        let from = r.below(10);
        let (tme, tpsm, bp, bw, log, cbp) = match from {
            0..=2 => (false, 0, 0, 1, 4, 0),
            7 | 8 if !self.bright => {
                let psm = r.pick(&[PSMCT32, PSMCT32, PSMCT24, PSMT8H, PSMT4HL, PSMT4HH]);
                (true, psm, FRAMES[1 - onto] * 32, WIDTH, 7, PALETTE)
            }
            9 if !self.bright && self.zpsm == PSMZ24 => (true, self.zpsm, DEPTH * 32, WIDTH, 7, 0),
            _ => {
                let i = r.below(4);
                let (psm, bp, log, _) = self.textures[i as usize];
                // Not one that lies where it draws.
                (bp / 256 != FRAMES[onto] / 8, psm, bp, 1, log, PALETTE + i * 0x40)
            }
        };
        // Reading the depths it writes would leave open which come first.
        if tme && bp == DEPTH * 32 { g.write_reg(ZBUF_1, (DEPTH | (self.zpsm & 15) << 24) as u64 | 1 << 32); }
        // Its colours are off by as much as they are where they come from.
        let mut soft = if tme && bp < DEPTH * 32 { self.slack[1 - onto] } else { self.textures.iter().find(|t| t.1 == bp).map_or(0, |t| t.3) };
        let mut cbp = cbp;
        if let Some((at, slack)) = self.palette && psm_indexed(tpsm) && r.chance(50) { (cbp, soft) = (at, slack); }
        let known = psm_indexed(tpsm) || matches!(tpsm, PSMCT24 | PSMCT16 | PSMCT16S | PSMZ24);
        let (tcc, tfx) = (r.chance(80), if known { r.below(4) } else { r.pick(&[0, 1, 3]) });
        if tme {
            g.write_reg(TEX0_1, (bp | bw << 14 | tpsm << 20) as u64 | (log as u64) << 26 | (log as u64) << 30 | (tcc as u64) << 34 | (tfx as u64) << 35
                | (cbp as u64) << 37 | (psm_indexed(tpsm) as u64) << 61);
            let mode = |r: &mut Rng| r.pick(&[0u64, 1, 1, 2, 3]);
            let (wms, wmt) = (mode(r), mode(r));
            let last = (1u64 << log) - 1;
            let limits = |r: &mut Rng, mode: u64| if mode == 3 { (last >> 1, r.pick(&[0, last / 2 + 1])) } else { (r.pick(&[0, 3]), last - r.pick(&[0, 2])) };
            let ((minu, maxu), (minv, maxv)) = (limits(r, wms), limits(r, wmt));
            g.write_reg(CLAMP_1, wms | wmt << 2 | minu << 4 | maxu << 14 | minv << 24 | maxv << 34);
            let filter = r.below(2) as u64;
            g.write_reg(TEX1_1, r.chance(30) as u64 | filter << 5 | r.pick(&[filter, filter, 0, 1]) << 6);
        }
        let kind = if sprite { PRIM_SPRITE } else { r.pick(&[PRIM_TRIANGLE, PRIM_TRIANGLE_STRIP, PRIM_TRIANGLE_FAN]) };
        let (iip, fge, fst) = (r.chance(50), r.chance(20), r.chance(50));
        let abe = r.chance(50);
        let (a, b, d) = (r.below(3), r.below(3), r.below(3));
        let mut c = r.below(3);
        if c == 1 && self.bright { c = 0; }
        // Sums that wrap around are for counting only, not for any picture.
        if (a, b, d) == (0, 2, 1) { g.write_reg(COLCLAMP, 1); }
        let fix = r.pick(&[0x20u64, 0x40, 0x80, 0xc0]);
        g.write_reg(ALPHA_1, (a | b << 2 | c << 4 | d << 6) as u64 | fix << 32);
        g.write_reg(PRIM, (kind | (iip as u32) << 3 | (tme as u32) << 4 | (fge as u32) << 5 | (abe as u32) << 6 | (fst as u32) << 8) as u64);

        let size = 16 << log;
        let color = |r: &mut Rng, bright: bool| r.below(256) | r.below(256) << 8 | r.below(256) << 16 | r.below(if bright { 256 } else { 129 }) << 24;
        let depth = |r: &mut Rng| r.next() >> if self.zpsm == PSMZ32 { 0 } else if self.zpsm == PSMZ24 { 8 } else { 16 };
        // At the edges of flat opaque polygons the kernels fill the pixels of
        // the game's own resolution, the canvas only along straight ones.
        let flat = (r.chance(30) && (sprite || abe)).then(|| depth(r));
        let whole = r.chance(60);
        let place = |r: &mut Rng, low: i32, high: i32| { let v = r.range(low * 16, high * 16); if whole { v & !15 } else { v } };
        let n = match kind { PRIM_SPRITE => 2, PRIM_TRIANGLE => 3 * r.range(1, 3), _ => r.range(3, 7) };
        let (x0, y0) = (place(r, -8, 100), place(r, -8, 100));
        let (w, h) = (place(r, 4, 110).max(16), place(r, 4, 110).max(16));
        // Texels a pixel, and the first one.
        let step = r.pick(&[1.0f32, 1.0, 1.0, 0.5, 2.0, 0.37, -1.0]);
        let (u0, v0) = (r.range(0, size as i32 / 2) & !15, r.range(0, size as i32 / 2) & !15);
        let centre = r.pick(&[0, 8, 8]);
        g.write_reg(XYOFFSET_1, 1024 * 16 | (1024 * 16) << 32);
        for i in 0..n {
            let (dx, dy) = if sprite { (i * w, i * h) } else { (r.range(0, 1 + w / 16) * 16, r.range(0, 1 + h / 16) * 16) };
            let q = if sprite { 1.0 } else { r.pick(&[1.0f32, 1.0, 0.7, 1.6]) };
            let at = |start: i32, d: i32| start as f32 + centre as f32 + d as f32 * step + if step < 0.0 { size as f32 / 2.0 } else { 0.0 };
            let (u, v) = (at(u0, dx), at(v0, dy));
            if fst {
                g.write_reg(UV, (u.max(0.0) as u64).min(0x3fff) | (v.max(0.0) as u64).min(0x3fff) << 16);
            } else {
                g.write_reg(ST, (u / size as f32 * q).to_bits() as u64 | ((v / size as f32 * q).to_bits() as u64) << 32);
            }
            g.write_reg(RGBAQ, color(r, self.bright) as u64 | (q.to_bits() as u64) << 32);
            let z = flat.unwrap_or_else(|| depth(r));
            let xy = (x0 + dx + 1024 * 16) as u64 | ((y0 + dy + 1024 * 16) as u64) << 16;
            if fge { g.write_reg(XYZF2, xy | ((z & 0xff_ffff) as u64) << 32 | (r.below(256) as u64) << 56); } else { g.write_reg(XYZ2, xy | (z as u64) << 32); }
        }
        let kept = if abe { self.slack[onto] + 1 } else { 0 };
        let read = if tme && bp < DEPTH * 32 || soft != 0 { 2 * soft + 1 } else { 0 };
        self.slack[onto] = self.slack[onto].max(kept + read);
        self.said.push(format!("{}{n} on {onto} psm {fpsm:x} mask {mask:x} z {zte}/{ztst}/{zmsk} ({:x}) flat {} at {ate}/{atst}/{aref:x}/{afail} date {date}/{datm} bl {}{} tex {} iip {iip} fog {fge} whole {whole} sc {sx0},{sy0},{sx1},{sy1} cc {} pabe {}",
            ["", "", "", "tri", "strip", "fan", "sprite"][kind as usize], self.zpsm, flat.is_some(),
            if abe { format!("{a}{b}{c}{d}") } else { "-".into() }, if abe && c == 2 { format!(":{fix:x}") } else { String::new() },
            if tme { format!("{tpsm:x} from {from} log {log} tcc {tcc} tfx {tfx} fst {fst} step {step} clamp {:x} tex1 {:x} texa {:x}", g.regs[CLAMP_1 as usize], g.regs[TEX1_1 as usize], g.regs[TEXA as usize]) } else { "-".into() },
            g.regs[COLCLAMP as usize], g.regs[PABE as usize]));
    }
}

/// Any mix of draws, page work and transfers.
#[test]
fn canvas_draws_what_the_kernels_draw() {
    for (k, count) in [(2, 60), (3, 60), (4, 60), (8, 8)] {
        let Some(mut both) = Both::new(k) else { return };
        let (mut draws, mut all, mut sum) = (0, 0, 0.0);
        let list = 0..count;
        let scenes = list.end - list.start;
        for seed in list {
            both.start(seed as u32);
            let mut s = Scene::new(seed * 7919 + k as u64, &mut both.gs);
            let n = 1 + seed as usize % 8;
            let before = both.canvas.rec.canvas.drawn();
            for _ in 0..n {
                match s.r.below(100) {
                    0..12 => s.whole_pages(&mut both.gs),
                    12..24 => s.move_data(&mut both.gs),
                    24..28 => { both.canvas.sync_to(&mut Gs::new()); }
                    28..34 => both.flush(),
                    _ => {}
                }
                s.draw(&mut both.gs);
            }
            both.flush();
            draws += both.canvas.rec.canvas.drawn() - before;
            all += n;
            // Texture coordinates between two texels round to either.
            let d = both.differ(s.zpsm, s.slack);
            assert!(d.iter().all(|&d| d < 5.0), "scale {k} scene {seed}: {d:.2?} of 1000 samples of the frames and the depths, slack {:?}\n{}", s.slack, s.said.join("\n"));
            sum += d.iter().sum::<f64>();
        }
        assert!(sum < 0.2 * scenes as f64, "scale {k}: {sum:.2} of 1000 samples over {scenes} scenes");
        assert!(draws as usize > all / 2, "scale {k}: {draws} of {all} draws on the canvas");
    }
}

/// Textures sent into pages drawn on wait in native memory until somebody
/// looks at the sample planes there, and nobody can tell.
#[test]
fn uploads_wait_for_somebody_who_looks() {
    for (k, count) in [(2, 60), (4, 60), (8, 8)] {
        for rasterize in [true, false] {
            let Some(mut both) = Both::new(k) else { return };
            // The other one fills the planes at once.
            both.kernels.rec.defer_uploads = false;
            both.canvas.rasterize = rasterize;
            both.kernels.rasterize = rasterize;
            let (mut waited, mut sum) = (0, 0.0);
            for seed in 0..count {
                both.start(seed as u32);
                let mut s = Scene::new(seed * 6007 + k as u64, &mut both.gs);
                for _ in 0..3 + seed % 12 {
                    for _ in 0..s.r.below(5) { s.stream(&mut both.gs); }
                    match s.r.below(100) {
                        0..8 => s.whole_pages(&mut both.gs),
                        8..20 => s.move_data(&mut both.gs),
                        20..24 => { both.canvas.sync_to(&mut Gs::new()); }
                        24..36 => both.flush(),
                        _ => {}
                    }
                    s.draw(&mut both.gs);
                }
                both.flush();
                waited += both.canvas.rec.columns.late(&[!0; 8]).iter().map(|w| w.count_ones()).sum::<u32>();
                assert_eq!(both.kernels.rec.columns.late(&[!0; 8]), [0; 8]);
                let said = || format!("scale {k} canvas {rasterize} scene {seed}\n{}", s.said.join("\n"));
                // On the canvas what is drawn together decides who draws it.
                let d = both.differ(s.zpsm, s.slack);
                assert!(d.iter().all(|&d| d < if rasterize { 5.0 } else { 0.0001 }), "{d:.2?} {}", said());
                sum += d.iter().sum::<f64>();
                if !rasterize { assert!(both.canvas.read_back() == both.kernels.read_back(), "native memory {}", said()); }
            }
            assert!(sum < 0.2 * count as f64, "scale {k}: {sum:.2} of 1000 samples over {count} scenes");
            assert!(waited > count as u32, "scale {k}: {waited} pages waited");
        }
    }
}

/// A picture whose black is transparent, out of the middle of a drawn one: a
/// mask made of colours. Its first texel is not that of the sheet.
#[test]
fn black_is_transparent_in_a_part_of_a_drawn_picture() {
    for k in [2, 4] {
        let Some(mut both) = Both::new(k) else { return };
        let g = &mut both.gs;
        plain_state(g, FRAMES[0], PSMCT32, 0);
        g.write_reg(RGBAQ, 0x5500_0000);
        g.write_reg(PRIM, PRIM_SPRITE as u64);
        sprite(g, [0, 0, SIDE, SIDE], None, 0);
        g.write_reg(RGBAQ, 0x5501_0101);
        for [x0, y0, x1, y1] in [[70, 300, 900, 1500], [1000, 700, 2000, 1111], [500, 1300, 1700, 1800]] {
            for (x, y) in [(x0, y0), (x1, y1)] { g.write_reg(XYZ2, x | y << 16); }
        }
        // The lines from 32 on, for the alpha alone.
        plain_state(g, FRAMES[1], PSMCT32, 0x00ff_ffff);
        g.write_reg(TEXA, 0x40 | 1 << 15 | 0x80 << 32);
        g.write_reg(TEX0_1, ((FRAMES[0] + WIDTH) * 32 | WIDTH << 14 | PSMCT24 << 20) as u64 | 7 << 26 | 6 << 30 | 1 << 34 | 1 << 35);
        g.write_reg(PRIM, (PRIM_SPRITE | 1 << 4 | 1 << 8) as u64);
        sprite(g, [0, 0, SIDE, 64], Some([0, 0]), 0);
        both.flush();
        assert!(both.canvas.rec.canvas.drawn() > 0);
        assert_eq!(both.differ(PSMZ24, [0; 2]), [0.0; 3], "scale {k}");
        let planes = both.planes();
        let first = &planes[0][1][..4 * 2048 * (k * k) as usize];
        for alpha in [0, 0x40] { assert!(first.iter().filter(|&&v| v >> 24 == alpha).count() > first.len() / 8, "scale {k}: no alpha {alpha:x}"); }
    }
}

/// Fixed blending rounds to the nearest colour, the GS down. A picture that
/// is blended over itself all the time must not get brighter from it.
#[test]
fn pictures_blended_again_and_again_keep_their_brightness() {
    for k in [2, 4] {
        let Some(mut both) = Both::new(k) else { return };
        for n in 0..24 {
            let g = &mut both.gs;
            plain_state(g, FRAMES[0], PSMCT32, 0xff00_0000);
            g.write_reg(ALPHA_1, 1 << 2 | 1 << 6);
            g.write_reg(PRIM, (PRIM_SPRITE | 1 << 6) as u64);
            g.write_reg(RGBAQ, 0x0850_3070 + n * 0x01_0301);
            sprite(g, [0, 0, SIDE, SIDE], None, 0);
            if n % 5 == 0 { both.flush(); }
        }
        both.flush();
        assert!(both.canvas.rec.canvas.drawn() > 0);
        let [a, b] = both.planes();
        for c in 0..3 {
            let mean = |v: &[u32]| v.iter().map(|v| f64::from(v >> (8 * c) & 255)).sum::<f64>() / v.len() as f64;
            let off = mean(&a[0]) - mean(&b[0]);
            assert!(off.abs() < 1.0, "scale {k}, channel {c}: {off:+.2}");
        }
    }
}

/// Textures with levels of detail are unpacked with all of them, and read as
/// the kernels read them.
#[test]
fn levels_of_detail_are_read_as_the_kernels_do() {
    for k in [2, 4] {
        let Some(mut both) = Both::new(k) else { return };
        for (psm, min) in [(PSMCT32, 2u64), (PSMT8, 3), (PSMT4, 4), (PSMCT16, 5), (PSMT8, 5)] {
            both.start(min as u32);
            let g = &mut both.gs;
            // Each level another colour, so that a wrong one shows.
            for level in 0..4u32 {
                let side = 64 >> level;
                let texels: Vec<u32> = (0..side * side).map(|i| {
                    let v = (i % side * 2 + i / side) >> (3 - level) & 7;
                    match psm { PSMCT32 => 0x8000_0000 | (0x20 + 0x30 * level) << 8 | v * 4, PSMCT16 => 0x8000 | (4 + 6 * level) << 5 | v, PSMT8 => level * 32 + v, _ => level * 4 + v / 2 }
                }).collect();
                upload(g, TEXTURE + level * 0x100, 1, psm, side, side, &texels);
            }
            let colors: Vec<u32> = (0..256).map(|i| 0x8000_0000 | i * 0x01_0000 | (255 - i) << 8 | i / 2).collect();
            upload(g, PALETTE, 1, PSMCT32, 16, 16, &colors);
            plain_state(g, FRAMES[0], PSMCT32, 0);
            g.write_reg(TEX1_1, 3 << 2 | (min & 1) << 5 | min << 6);
            g.write_reg(MIPTBP1_1, (1..4u64).fold(0, |all, l| all | ((TEXTURE as u64 + l * 0x100) | 1 << 14) << (20 * (l - 1))));
            g.write_reg(TEX0_1, (TEXTURE | 1 << 14 | psm << 20) as u64 | 6 << 26 | 6 << 30 | 1 << 34 | 1 << 35 | (PALETTE as u64) << 37 | (psm_indexed(psm) as u64) << 61);
            g.write_reg(PRIM, (PRIM_TRIANGLE_STRIP | 1 << 4) as u64);
            // From near to far.
            for (x, y, q) in [(0, 0, 0.09f32), (SIDE, 0, 0.09), (0, SIDE, 1.4), (SIDE, SIDE, 1.4)] {
                g.write_reg(ST, u64::from((x as f32 / 64.0 * q).to_bits()) | u64::from((y as f32 / 64.0 * q).to_bits()) << 32);
                g.write_reg(RGBAQ, 0x8080_8080 | u64::from(q.to_bits()) << 32);
                g.write_reg(XYZ2, (x * 16) as u64 | ((y * 16) as u64) << 16);
            }
            both.flush();
            assert!(both.canvas.rec.canvas.cuts.iter().any(|c| c.look & 3 == 1), "scale {k}, format {psm:x}: not unpacked");
            let d = both.differ(PSMZ24, [1; 2]);
            assert!(d[0] < 5.0, "scale {k}, format {psm:x}, filter {min}: {d:.2?} of 1000 samples");
        }
    }
}

/// Many palettes end at 129, one step above one. That is no reason to leave
/// the fixed blending: it changes two of 255 at the most. Above it is.
#[test]
fn a_highest_alpha_of_129_stays_with_the_fixed_blending() {
    for (highest, shaded) in [(0x80u32, false), (0x81, false), (0x90, true)] {
        let Some(mut both) = Both::new(2) else { return };
        let g = &mut both.gs;
        upload(g, TEXTURE, 1, PSMT8, 64, 64, &(0..64 * 64).map(|i| (i % 64 * 3 + i / 64) & 255).collect::<Vec<_>>());
        upload(g, PALETTE, 1, PSMCT32, 16, 16, &(0..256).map(|i| (i * highest / 255) << 24 | i * 0x01_0101).collect::<Vec<_>>());
        plain_state(g, FRAMES[0], PSMCT32, 0xff00_0000);
        g.write_reg(ALPHA_1, 1 << 2 | 1 << 6);
        g.write_reg(TEX0_1, (TEXTURE | 1 << 14 | PSMT8 << 20) as u64 | 6 << 26 | 6 << 30 | 1 << 34 | 1 << 35 | (PALETTE as u64) << 37 | 1 << 61);
        g.write_reg(PRIM, (PRIM_TRIANGLE_STRIP | 1 << 4 | 1 << 6 | 1 << 8) as u64);
        for (x, y) in [(0, 0), (SIDE, 0), (0, SIDE), (SIDE, SIDE)] {
            g.write_reg(UV, (x * 16) as u64 | ((y * 16) as u64) << 16);
            g.write_reg(XYZ2, (x * 16) as u64 | ((y * 16) as u64) << 16);
        }
        both.flush();
        let cuts = &both.canvas.rec.canvas.cuts;
        assert!(!cuts.is_empty() && cuts.iter().all(|c| (c.look & canvas::SHADED != 0) == shaded), "highest alpha {highest:x}");
        let d = both.differ(PSMZ24, [2; 2]);
        assert!(d[0] < 1.0, "highest alpha {highest:x}: {d:.2?} of 1000 samples");
    }
}

/// A picture is often shorter than the texture that names it, and the buffer
/// drawn on comes right behind it. Sprites that read only the picture then
/// go together, and the depth buffer has no part in what never passes the
/// alpha test. Beyond that a fixed level of detail makes no mipmap.
#[test]
fn a_picture_ends_before_the_buffer_behind_it() {
    let draw = |g: &mut Gs, rows: u32, level: u64| {
        // 128 x 64 pixels in pages 0 to 3, as a texture of 128 x 128.
        plain_state(g, 4, PSMCT32, 0);
        g.write_reg(ZBUF_1, (DEPTH | 1 << 24) as u64);
        g.write_reg(TEST_1, 1 | 1 << 12 | 1 << 16 | 1 << 17);
        g.write_reg(CLAMP_1, 0);
        g.write_reg(TEX1_1, 2 << 2 | 1 << 5 | 5 << 6 | level << 32);
        g.write_reg(MIPTBP1_1, 4 * 32 | 1 << 14 | (5 * 32) << 20 | 1 << 34);
        g.write_reg(TEX0_1, (WIDTH << 14 | PSMCT32 << 20) as u64 | 7 << 26 | 7 << 30 | 1 << 34 | 1 << 35);
        g.write_reg(PRIM, (PRIM_SPRITE | 1 << 4 | 1 << 8) as u64);
        for x in (0..64).step_by(16) {
            for (px, py, u, v) in [(x, 0, x * 2, 0), (x + 16, 32, x * 2 + 32, rows)] {
                g.write_reg(UV, (u * 16) as u64 | ((v * 16) as u64) << 16);
                g.write_reg(XYZ2, (px * 16) as u64 | ((py * 16) as u64) << 16);
            }
        }
    };
    for (rows, level, batches) in [(64, 0, 1), (64, 0xff0, 1), (128, 0, 4), (64, 16, 4)] {
        let mut g = Gs::new();
        g.events = Some(Vec::new());
        draw(&mut g, rows, level);
        let mut r = record::Recorder::new();
        (r.relaxed, r.scaled_only, r.canvas.on) = (true, true, true);
        r.begin(4);
        g.events.take().unwrap().iter().for_each(|e| r.event(e));
        r.end();
        assert_eq!(r.stat_batches, batches, "{rows} rows, level {level:x}");
        let meshes: Vec<_> = r.ops.iter().filter(|o| o.kernel == Kernel::Mesh).collect();
        assert!(meshes.iter().all(|o| o.p[9] == 0), "a depth buffer for {rows} rows");
        if batches == 1 { assert_eq!((meshes.len(), r.canvas.cuts.len()), (1, 1)); }
    }
    for k in [2, 4] {
        let Some(mut both) = Both::new(k) else { return };
        draw(&mut both.gs, 64, 0);
        both.flush();
        assert_eq!(both.differ(PSMZ24, [1; 2]), [0.0; 3], "scale {k}");
    }
}

/// Work on whole pages of what is on the canvas needs no kernel.
#[test]
fn whole_pages_stay_on_the_canvas() {
    for k in [3, 4] {
        let Some(mut both) = Both::new(k) else { return };
        for case in 0..7 {
            both.start(case);
            let mut s = Scene::new(case as u64, &mut both.gs);
            let deep = s.zpsm;
            (s.zpsm, s.bright) = (PSMZ24, false);
            s.gather(&mut both.gs);
            both.flush();
            let g = &mut both.gs;
            let depths = |g: &mut Gs, page: u32, psm: u32, blend: bool| {
                plain_state(g, page, psm, 0);
                g.write_reg(ALPHA_1, 0xa4 | 0x80 << 32);
                g.write_reg(PRIM, (PRIM_SPRITE | (blend as u32) << 6) as u64);
                g.write_reg(RGBAQ, 0x80ff_ffff);
                sprite(g, [0, 0, SIDE, SIDE / if blend { 1 } else { 2 }], None, 0x123);
            };
            match case {
                0 => move_byte(g, (FRAMES[0], PSMCT16, 3), (FRAMES[1], 3)),
                1 => move_byte(g, (FRAMES[0], PSMCT16, 3), (FRAMES[0], 1)),
                2 => move_byte(g, (DEPTH, PSMZ16, 1), (FRAMES[0], 3)),
                3 => map_alpha(g, FRAMES[0], PALETTE, 0x40),
                4 => depths(g, DEPTH, PSMCT24, true),
                5 => depths(g, DEPTH, PSMZ24, true),
                _ => depths(g, DEPTH + 4, PSMZ24, false),
            }
            // They are done when somebody draws again.
            plain_state(g, FRAMES[1], PSMCT32, 0);
            g.write_reg(PRIM, PRIM_SPRITE as u64);
            sprite(g, [0, 0, 8, 8], None, 0);
            both.flush();
            let kernels: Vec<_> = both.canvas.rec.ops.iter().map(|o| o.kernel)
                .filter(|o| !matches!(o, Kernel::Fetch | Kernel::Settle | Kernel::Carry | Kernel::Mesh | Kernel::Clut)).collect();
            assert!(kernels.is_empty(), "scale {k} case {case}: {kernels:?}");
            assert_eq!(both.differ(deep, [0; 2]), [0.0; 3], "scale {k} case {case}");
        }
    }
}

/// One sprite clears both halves of a depth buffer, the lower one as its
/// frame. The two meet at a page boundary, and none of it gets lost.
#[test]
fn a_depth_buffer_is_cleared_in_two_halves() {
    for k in [2, 3, 8] {
        let Some(mut both) = Both::new(k) else { return };
        for (n, (psm, zpsm)) in [(PSMCT32, PSMZ32), (PSMCT32, PSMZ24), (PSMCT24, PSMZ24), (PSMZ24, PSMZ24), (PSMZ32, PSMZ32)].into_iter().enumerate() {
            both.start(n as u32);
            let g = &mut both.gs;
            for (x, z) in [(0, 0x55_5555u32), (SIDE / 2, 0x55_5555)] {
                plain_state(g, DEPTH + 4, psm, 0);
                g.write_reg(ZBUF_1, (DEPTH | (zpsm & 15) << 24) as u64);
                g.write_reg(PRIM, PRIM_SPRITE as u64);
                g.write_reg(RGBAQ, z as u64);
                sprite(g, [x, 0, x + SIDE / 2, SIDE / 2], None, z);
            }
            both.flush();
            assert_eq!(both.differ(zpsm, [0; 2]), [0.0; 3], "scale {k}, {psm:x} over {zpsm:x}");
            let k2 = (k * k) as usize;
            let depths = &both.planes()[0][2];
            assert!(depths.iter().all(|z| z & 0xff_ffff == 0x55_5555), "scale {k}, {psm:x} over {zpsm:x}: {} words",
                depths.iter().filter(|z| *z & 0xff_ffff != 0x55_5555).count() / k2);
        }
    }
}

/// A flat panel of two triangles also fills the pixels that the game's own
/// resolution would have filled, so that none stays open to the next one.
#[test]
fn flat_panels_fill_whole_pixels() {
    for k in [2, 3, 4, 8] {
        let Some(mut both) = Both::new(k) else { return };
        for (case, [fx, fy, w, h]) in [[8, 8, 30 * 16, 60 * 16], [14, 2, 30 * 16, 45 * 16 + 9], [1, 15, 17 * 16 + 3, 70], [0, 9, 90, 1000], [15, 1, 333, 333], [0, 0, 400, 800]].into_iter().enumerate() {
            both.start(0);
            let g = &mut both.gs;
            plain_state(g, FRAMES[0], PSMCT32, 0);
            g.write_reg(PRIM, PRIM_TRIANGLE_STRIP as u64);
            for (n, color) in [0x11u64, 0x22, 0x33, 0x44].into_iter().enumerate() {
                let (x0, y0) = (n as u64 * w + fx, 32 + fy);
                let (x1, y1) = (x0 + w, y0 + h);
                g.write_reg(RGBAQ, color * 0x01_0101 | 0x80 << 24);
                // Its diagonal falls or rises.
                let corners = if n % 2 == 0 { [(x0, y0), (x1, y0), (x0, y1), (x1, y1)] } else { [(x0, y0), (x0, y1), (x1, y0), (x1, y1)] };
                let corners = if n < 2 { corners } else { [corners[1], corners[3], corners[0], corners[2]] };
                for (i, (x, y)) in corners.into_iter().enumerate() {
                    g.write_reg(if i < 2 { XYZ3 } else { XYZ2 }, x | y << 16 | 5 << 32);
                }
            }
            both.flush();
            assert!(both.canvas.rec.canvas.drawn() > 0);
            assert_eq!(both.differ(PSMZ24, [0; 2]), [0.0; 3], "scale {k} case {case}");
            if case > 0 { continue; }
            // The pixel in which the last panel ends, all of its samples.
            let canvas = &both.planes()[0];
            let at = |x: u32, y: u32, s: u32| canvas[0][addr_psmct32(0, WIDTH, x, y) * (k * k) as usize + s as usize];
            for s in 0..k * k { assert_eq!(at(120, 20, s) & 0xff, 0x44, "scale {k} sample {s}"); }
        }
    }
}

/// Shadow volumes count their layers in a picture: up for a front, down for a
/// back, whichever comes first, in sums that wrap around. They may leave the
/// alpha alone, write the same all over or each its own, and be in several
/// contexts.
#[test]
fn layers_are_counted_in_any_order() {
    for (k, start, alphas) in [(2, 0u64, 0), (3, 0, 0), (4, 0x80, 0), (4, 0, 0), (8, 0x7f, 0), (2, 0, 1), (4, 0, 1), (4, 0, 2), (4, 0, 3), (8, 0, 3)] {
        let Some(mut both) = Both::new(k) else { return };
        both.start(0);
        let mut r = Rng(start + k as u64);
        let g = &mut both.gs;
        plain_state(g, FRAMES[0], PSMCT32, 0);
        g.write_reg(PRIM, PRIM_SPRITE as u64);
        g.write_reg(RGBAQ, start * 0x01_0101 | 0x55 << 24);
        sprite(g, [0, 0, SIDE, SIDE], None, 0);
        for part in 0..3 {
            let g = &mut both.gs;
            plain_state(g, FRAMES[0], PSMCT32, if alphas == 0 { 0xff00_0000 } else { 0 });
            g.write_reg(TEST_1, 1 << 16 | 2 << 17);
            g.write_reg(COLCLAMP, 0);
            g.write_reg(ALPHA_1, 2 << 2 | 2 << 4 | 1 << 6 | 0x80 << 32);
            // Most layers have a front and a back.
            let mut faces = Vec::new();
            for i in 0..12 {
                let (n, corners) = (1 + r.below(4) as u64, [0; 3].map(|_| r.below(SIDE * 16) as u64 | (r.below(SIDE * 16) as u64) << 16 | (r.next() as u64 & 0xff_ffff) << 32));
                faces.push((n * 0x01_0101, corners));
                if i % 4 != 0 { faces.push(((256 - n) * 0x01_0101, corners)); }
            }
            let count = faces.len();
            for i in 0..count { faces.swap(i, r.below(count as u32) as usize); }
            g.write_reg(PRIM, (PRIM_TRIANGLE | 1 << 6) as u64);
            for (i, (color, corners)) in faces.into_iter().enumerate() {
                let alpha = match alphas { 0 | 1 => 0x80, 2 => 0x40 + (i as u64 / 7) * 9, _ => r.below(3) as u64 * 0x33 };
                if alphas != 0 { g.write_reg(SCISSOR_1, (SIDE - 1 - r.below(2)) as u64 * 0x1_0000_0001 << 16); }
                g.write_reg(RGBAQ, color | alpha << 24);
                for v in corners { g.write_reg(XYZ2, v); }
            }
            if part == 1 { both.flush(); }
        }
        both.flush();
        assert!(both.canvas.rec.canvas.drawn() > 0);
        assert_eq!(both.differ(PSMZ24, [0; 2]), [0.0; 3], "scale {k}, from {start:x}, alphas {alphas}");
    }
}

/// Primitives that follow one another on pages already known take a shorter
/// way through the recorder. The records are the same.
#[test]
fn the_short_way_records_the_same() {
    for seed in 0..60 {
        let mut g = Gs::new();
        g.events = Some(Vec::new());
        let mut s = Scene::new(seed, &mut g);
        for _ in 0..30 {
            match s.r.below(10) {
                0 => s.whole_pages(&mut g),
                1 => s.move_data(&mut g),
                _ => {}
            }
            // The same state again: only then is there a shorter way.
            let state = s.r.0;
            s.draw(&mut g);
            for _ in 0..s.r.below(3) {
                s.r.0 = state;
                s.draw(&mut g);
            }
        }
        let events = g.events.take().unwrap();
        let record = |wary: bool| {
            let mut r = record::Recorder::new();
            (r.relaxed, r.scaled_only, r.canvas.on, r.wary) = (true, true, true, wary);
            let mut out = Vec::new();
            for part in events.chunks(400) {
                r.begin(4);
                part.iter().for_each(|e| r.event(e));
                r.end();
                let ops: Vec<_> = r.ops.iter().map(|o| (o.kernel, o.p, o.groups)).collect();
                out.push((ops, r.prims.clone(), r.ctxs.clone(), r.stream.clone(), r.canvas.cuts.clone()));
            }
            out
        };
        assert!(record(false) == record(true), "scene {seed}");
    }
}

#[test]
fn the_triangles_of_a_strip_lie_beside_each_other() {
    let strip = [[0, 0], [160, 16], [0, 320], [176, 300], [16, 640]];
    let of = |n: usize| [strip[n], strip[n + 1], strip[n + 2]];
    for a in 0..3 {
        for b in 0..3 { assert_eq!(canvas::beside(&of(a), &of(b)), a != b, "{a} {b}"); }
    }
    // Turned around, folded over its edge, inside of it, a line.
    let one = of(0);
    assert!(canvas::beside(&[one[2], one[1], one[0]], &of(1)));
    assert!(!canvas::beside(&one, &[strip[1], strip[2], [20, 60]]));
    assert!(!canvas::beside(&one, &[[20, 60], [40, 60], [20, 90]]));
    assert!(canvas::beside(&one, &[[20, 60], [40, 80], [60, 100]]));
    // Boxes over each other, triangles apart.
    assert!(canvas::beside(&[[0, 0], [160, 0], [0, 160]], &[[160, 160], [160, 16], [16, 160]]));
}
