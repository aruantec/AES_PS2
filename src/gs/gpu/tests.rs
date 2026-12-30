//! GPU renderer tests: the GPU against the software renderer (pixel for
//! pixel at 1x, native memory at every scale), upscaled detail, PCRTC
//! output and the presentation filters against their CPU references.
//! Without a usable adapter they print a note and pass.

use super::present::{self, Crtc, Deinterlace, Pic, Post, PresentOpts};
use super::record::{Pages, Recorder, rect_pages};
use super::*;
use crate::gs::prim::DrawCtx;
use crate::gs::regs::*;

pub(super) fn gpu() -> Option<GsGpu> {
    match GsGpu::open() {
        Ok(g) => Some(g),
        Err(e) if e.contains("adapter") || e.contains("64-bit") || e.contains("forced") => {
            eprintln!("gs gpu tests skipped: {e}");
            None
        }
        Err(e) => panic!("{e}"),
    }
}

#[test]
fn transfer_pages_match_full_readback_and_preserve_unrelated_memory() {
    use crate::gs::transfer::{Transfer, XFER_LOCAL_TO_HOST};
    let Some(mut gpu) = gpu() else { return };
    let mut source = Gs::new();
    for (i, dst) in source.mem.chunks_exact_mut(4).enumerate() {
        dst.copy_from_slice(&(i as u32 ^ 0x9a32_5bd1).to_le_bytes());
    }
    source.clut.fill(0x5432);
    for k in [1, 3] {
        gpu.set_scale(k);
        gpu.upload_all(&source);
        if gpu.scale() > 1 {
            // Plane zero is now authoritative, including nonzero page offsets.
            gpu.core.queue.write_buffer(&gpu.nat, 0, &vec![0; MEM_SIZE]);
            gpu.stale = true;
        }
        let mut target = Gs::new();
        for psm in [PSMZ32, PSMCT24, PSMCT16S, PSMT8, PSMT4] {
            let t = Transfer { dir: XFER_LOCAL_TO_HOST, psm, bp: 0xe01, bw: 8,
                sx: 235, sy: 91, w: 32, h: 42, ..Default::default() };
            target.mem.fill(0);
            target.xfer = t;
            source.xfer = t;
            gpu.sync_transfer(&mut target);
            assert_eq!(target.mem[0], 0);
            assert_eq!(target.clut[0], 0);
            while let Some(w) = source.read_transfer() {
                assert_eq!(target.read_transfer(), Some(w), "scale={k} psm={psm}");
            }
            assert!(target.read_transfer().is_none());
        }
        gpu.sync_to(&mut target);
        assert!(target.mem == source.mem);
        assert_eq!(target.clut, source.clut);
    }
}

pub(super) struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    pub fn below(&mut self, n: u32) -> u32 {
        self.next() % n.max(1)
    }
    pub fn range(&mut self, a: i32, b: i32) -> i32 {
        a + self.below((b - a + 1) as u32) as i32
    }
    pub fn chance(&mut self, pct: u32) -> bool {
        self.below(100) < pct
    }
    pub fn pick<T: Copy>(&mut self, v: &[T]) -> T {
        v[self.below(v.len() as u32) as usize]
    }
}

pub(super) fn pack_pixels(bits: u32, px: &[u32]) -> Vec<u64> {
    let mut out = Vec::new();
    let (mut acc, mut n) = (0u128, 0u32);
    for &p in px {
        acc |= ((p as u128) & ((1u128 << bits) - 1)) << n;
        n += bits;
        while n >= 64 {
            out.push(acc as u64);
            acc >>= 64;
            n -= 64;
        }
    }
    if n > 0 {
        out.push(acc as u64);
    }
    out
}

/// A software GS that records events and a GPU that mirrors it.
struct Pair {
    gs: Gs,
    gpu: GsGpu,
}

impl Pair {
    fn new(seed: u64, random_mem: bool) -> Option<Pair> {
        let mut gpu = gpu()?;
        let mut gs = Gs::new();
        if random_mem {
            let mut r = Rng(seed ^ 0x9E37_79B9);
            for w in gs.mem.chunks_exact_mut(4) {
                w.copy_from_slice(&r.next().to_le_bytes());
            }
            for c in gs.clut.iter_mut() {
                *c = r.next() as u16;
            }
        }
        gpu.upload_all(&gs);
        gs.events = Some(Vec::new());
        Some(Pair { gs, gpu })
    }

    /// Above 1x native memory is drawn itself, not taken from the picture.
    fn exact(&mut self) {
        self.gpu.rec.scaled_only = false;
    }

    fn flush(&mut self) {
        let ev = self.gs.events.replace(Vec::new()).unwrap_or_default();
        self.gpu.submit(&ev);
        if let Some(e) = self.gpu.error() {
            panic!("GPU error: {e}");
        }
    }

    /// Native memory and CLUT equal the software renderer's: at 1x, and above
    /// for an exact pair ([`Pair::exact`]).
    fn check(&mut self, what: &str) {
        self.flush();
        if self.gpu.scale() > 1 && self.gpu.rec.scaled_only { return; }
        let mem = self.gpu.read_back();
        let clut = self.gpu.read_clut();
        if mem != self.gs.mem {
            let diffs: Vec<usize> = (0..mem.len() / 4)
                .filter(|&i| mem[i * 4..i * 4 + 4] != self.gs.mem[i * 4..i * 4 + 4])
                .collect();
            let i = diffs[0];
            let w =
                |m: &[u8]| u32::from_le_bytes([m[i * 4], m[i * 4 + 1], m[i * 4 + 2], m[i * 4 + 3]]);
            panic!(
                "{what}: {} words differ; first at word {i:#x} (page {}): gpu {:#010x} soft {:#010x}",
                diffs.len(),
                i / 2048,
                w(&mem),
                w(&self.gs.mem)
            );
        }
        assert!(clut == self.gs.clut, "{what}: CLUT differs");
    }
}

// ------------------------------------------------------------ soft f64

fn f64_cases() -> Vec<(u64, u64)> {
    let specials: [f64; 16] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        3.0,
        1e-300,
        1e300,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        2.0f64.powi(53),
        1.0 + f64::EPSILON,
        16384.0,
        1.401298464324817e-45,
        3.4028234663852886e38,
    ];
    let mut v = Vec::new();
    for &a in &specials {
        for &b in &specials {
            v.push((a.to_bits(), b.to_bits()));
        }
    }
    let mut r = Rng(7);
    let f = |r: &mut Rng| -> u64 {
        match r.below(4) {
            0 => (r.next() as f32 * 1e-3) as f64 * if r.chance(50) { -1.0 } else { 1.0 },
            1 => f32::from_bits((r.next() & 0x7F7F_FFFF) | (r.next() & 0x8000_0000)) as f64,
            2 => (r.next() as i64 - (1 << 31)) as f64 * (r.below(64) as f64 + 0.25),
            _ => {
                let e = 1023 - 150 + r.below(300) as u64;
                let m = ((r.next() as u64) << 20 | r.next() as u64 & 0xFFFFF) & 0xF_FFFF_FFFF_FFFF;
                return (e << 52) | m | (r.below(2) as u64) << 63;
            }
        }
        .to_bits()
    };
    for _ in 0..20000 {
        let a = f(&mut r);
        let b = f(&mut r);
        v.push((a, b));
    }
    // Low words as f32 subnormals, infinities and NaN.
    for b in [
        1u32,
        0x7F_FFFF,
        0x8000_0001,
        0x7F80_0000,
        0xFF80_0000,
        0x7FC0_0001,
    ] {
        v.push((b as u64, 1.0f64.to_bits()));
    }
    v
}

#[test]
fn soft_f64_rounds_like_the_host() {
    let Some(g) = gpu() else { return };
    let core = g.core.clone();
    let dev = &core.device;
    let cases = f64_cases();
    let n = cases.len();
    let mut input = Vec::with_capacity(n * 4);
    for (a, b) in &cases {
        input.extend_from_slice(&[*a as u32, (*a >> 32) as u32, *b as u32, (*b >> 32) as u32]);
    }
    let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("f64test"),
        layout: Some(&core.draw_layout),
        module: &core.draw_module,
        entry_point: Some("f64test"),
        compilation_options: Default::default(),
        cache: None,
    });
    let mk = |size: u64, usage: wgpu::BufferUsages| {
        dev.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let st = STORAGE;
    let inb = mk(input.len() as u64 * 4, st);
    let outb = mk(n as u64 * 48, st);
    let small = mk(256, st);
    let small_ro = mk(256, st);
    let par = mk(
        256,
        wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    );
    let rb = mk(
        n as u64 * 48,
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    );
    core.queue.write_buffer(&inb, 0, bytes(&input));
    core.queue
        .write_buffer(&par, 0, bytes(&[n as u32, 0, 0, 0]));
    fn e(b: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry {
            binding: b,
            resource: buf.as_entire_binding(),
        }
    }
    let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &core.draw_bgl,
        entries: &[
            e(0, &small),
            e(1, &small),
            e(2, &core.tabs),
            e(3, &small_ro),
            e(4, &small_ro),
            e(5, &inb),
            e(6, &outb),
            e(8, &small_ro),
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &par,
                    offset: 0,
                    size: wgpu::BufferSize::new(64),
                }),
            },
        ],
    });
    let mut enc = dev.create_command_encoder(&Default::default());
    {
        let mut p = enc.begin_compute_pass(&Default::default());
        p.set_pipeline(&pipe);
        p.set_bind_group(0, &bind, &[0]);
        p.dispatch_workgroups((n as u32).div_ceil(64), 1, 1);
    }
    enc.copy_buffer_to_buffer(&outb, 0, &rb, 0, n as u64 * 48);
    core.queue.submit([enc.finish()]);
    rb.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = dev.poll(wgpu::PollType::wait_indefinitely());
    let out: Vec<u32> = rb
        .slice(..)
        .get_mapped_range()
        .unwrap()
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert!(g.error().is_none(), "{:?}", g.error());
    let mut bad = 0;
    for (i, (a, b)) in cases.iter().enumerate() {
        let (x, y) = (f64::from_bits(*a), f64::from_bits(*b));
        let o = &out[i * 12..];
        let got = |n: usize| o[n * 2] as u64 | (o[n * 2 + 1] as u64) << 32;
        let want = [x + y, x * y, x / y, x - y];
        for (n, w) in want.iter().enumerate() {
            // Outside the emulation's domain (see f64.wgsl).
            if x.is_subnormal() || y.is_subnormal() || w.is_subnormal() {
                continue;
            }
            let g = f64::from_bits(got(n));
            // NaN payloads of commutative operations depend on the operand
            // order the compiler picked; NaN-ness must match.
            let ok = if w.is_nan() {
                g.is_nan()
            } else {
                got(n) == w.to_bits()
            };
            if !ok {
                bad += 1;
                if bad < 10 {
                    eprintln!(
                        "op {n}: {x:e} ? {y:e} = {w:e} ({:#x}), gpu {g:e} ({:#x})",
                        w.to_bits(),
                        got(n)
                    );
                }
            }
        }
        let a32 = f32::from_bits(*a as u32);
        let w64 = a32 as f64;
        if !(w64.is_nan() && f64::from_bits(got(4)).is_nan()) && got(4) != w64.to_bits() {
            bad += 1;
            eprintln!("f32to64 {a32:e}: {:#x} vs {:#x}", got(4), w64.to_bits());
        }
        let w32 = x as f32;
        if !(w32.is_nan() && f32::from_bits(o[10]).is_nan()) && o[10] != w32.to_bits() {
            bad += 1;
            eprintln!("f64to32 {x:e}: {:#x} vs {:#x}", o[10], w32.to_bits());
        }
        let wf = x
            .floor()
            .clamp(i32::MIN as f64 / 2.0, i32::MAX as f64 / 2.0) as i32;
        if o[11] as i32 != wf {
            bad += 1;
            eprintln!("floor {x:e}: {} vs {wf}", o[11] as i32);
        }
    }
    assert_eq!(bad, 0, "{bad} soft-float mismatches");
}

// ------------------------------------------------------- random streams

const PSMS_FRAME: [u32; 8] = [
    PSMCT32, PSMCT24, PSMCT16, PSMCT16S, PSMZ32, PSMZ24, PSMZ16, PSMZ16S,
];
const PSMS_Z: [u32; 4] = [0, 1, 2, 10];
const PSMS_TEX: [u32; 13] = [
    PSMCT32, PSMCT24, PSMCT16, PSMCT16S, PSMT8, PSMT4, PSMT8H, PSMT4HL, PSMT4HH, PSMZ32, PSMZ24,
    PSMZ16, PSMZ16S,
];
/// Region slots: 256 KiB each; frame / Z / texture of one primitive take
/// different slots, so later primitives read what earlier ones drew
/// (frame buffers as textures) without one reading its own target.
const SLOT_BLOCKS: u32 = 1024;

fn special_f32(r: &mut Rng, q: bool) -> f32 {
    match r.below(20) {
        0 => 0.0,
        1 => -0.0,
        2 => f32::INFINITY,
        3 => f32::from_bits(r.below(0x80_0000)),
        4 if !q => f32::NAN,
        5 => 1e30,
        6 => -1e-30,
        _ => {
            let v = (r.next() as f32 / u32::MAX as f32) * 2.5 - 0.25;
            if q { v + 0.05 } else { v }
        }
    }
}

struct Gen {
    r: Rng,
    /// Allowed primitive kinds.
    kinds: Vec<u32>,
    /// Drawing area (pixels).
    area: i32,
    /// Chance (%) of special float values.
    specials: u32,
    /// Only features whose result at a native sample position does not
    /// depend on the resolution (see `sample_plane_0_is_the_native_picture`).
    exact_hi: bool,
}

impl Gen {
    fn new(seed: u64) -> Gen {
        Gen {
            r: Rng(seed),
            kinds: (0..7).collect(),
            area: 48,
            specials: 8,
            exact_hi: false,
        }
    }

    fn xyz(&mut self, ofx: i32, ofy: i32) -> u64 {
        let a = self.area;
        let x = (self.r.range(-6 * 16, (a + 6) * 16) + ofx) as u64 & 0xFFFF;
        let y = (self.r.range(-6 * 16, (a + 6) * 16) + ofy) as u64 & 0xFFFF;
        let z = if self.r.chance(10) {
            self.r.pick(&[0, u32::MAX, 0xFF_FFFF, 0xFFFF, 0x1_0000])
        } else {
            self.r.next()
        };
        x | y << 16 | (z as u64) << 32
    }

    /// Context registers with random values; texture, frame and Z never
    /// share a page within one primitive.
    fn context(&mut self, g: &mut Gs, ctxt: usize) {
        let r = &mut self.r;
        let c = ctxt as u8;
        for _ in 0..50 {
            let mut slots: Vec<u32> = (0..16).collect();
            for i in (1..slots.len()).rev() {
                let j = r.below(i as u32 + 1) as usize;
                slots.swap(i, j);
            }
            let (mut fs, mut zs, mut ts) = (slots[0], slots[1], slots[2]);
            if self.exact_hi {
                // Frames and Z in slots 0..8, textures in 8..16.
                (fs, zs, ts) = (
                    slots[0] % 8,
                    (slots[0] + 1 + slots[1] % 7) % 8,
                    8 + slots[2] % 8,
                );
            }
            let fpsm = r.pick(&PSMS_FRAME);
            let fbw = r.range(1, 2) as u64;
            let msk = if r.chance(20) { r.next() } else { 0 };
            let frame = (fs * SLOT_BLOCKS / 32) as u64
                | fbw << 16
                | (fpsm as u64) << 24
                | (msk as u64) << 32;
            let zb = (zs * SLOT_BLOCKS / 32) as u64
                | (r.pick(&PSMS_Z) as u64) << 24
                | (r.chance(20) as u64) << 32;
            let tpsm = r.pick(&PSMS_TEX);
            let tw = r.range(0, 7) as u64;
            let th = r.range(0, 7) as u64;
            let tbp = (ts * SLOT_BLOCKS + r.pick(&[0, 0, 32, 4])) as u64;
            let tbw = r.range(1, 3) as u64;
            let cpsm = r.pick(&[PSMCT32, PSMCT16, PSMCT16S, PSMCT24]) as u64;
            let tex0 = tbp
                | tbw << 14
                | (tpsm as u64) << 20
                | tw << 26
                | th << 30
                | (r.chance(60) as u64) << 34
                | (r.below(4) as u64) << 35
                | cpsm << 51
                | (r.below(32) as u64) << 56;
            g.write_reg(FRAME_1 + c, frame);
            g.write_reg(ZBUF_1 + c, zb);
            g.write_reg(TEX0_1 + c, tex0);
            let clamp = r.below(4) as u64
                | (r.below(4) as u64) << 2
                | (r.below(64) as u64) << 4
                | (r.below(64) as u64) << 14
                | (r.below(64) as u64) << 24
                | (r.below(64) as u64) << 34;
            g.write_reg(CLAMP_1 + c, clamp);
            let (mmag, mmin) = if self.exact_hi {
                (0, r.pick(&[0u64, 2, 3, 6]))
            } else {
                (r.chance(50) as u64, r.below(8) as u64)
            };
            let tex1 = r.chance(40) as u64
                | (r.below(4) as u64) << 2
                | mmag << 5
                | mmin << 6
                | (r.chance(40) as u64) << 9
                | (r.below(4) as u64) << 19
                | ((r.range(-64, 64) as u64) & 0xFFF) << 32;
            g.write_reg(TEX1_1 + c, tex1);
            let mip = |r: &mut Rng| {
                let mut v = 0u64;
                for i in 0..3 {
                    let bp = (ts * SLOT_BLOCKS + 256 + r.below(512)) as u64;
                    v |= (bp | (r.range(1, 2) as u64) << 14) << (20 * i);
                }
                v
            };
            let (m1, m2) = (mip(r), mip(r));
            g.write_reg(MIPTBP1_1 + c, m1);
            g.write_reg(MIPTBP2_1 + c, m2);
            let a = self.area as u64 - 1;
            let sc = r.below(4) as u64
                | (a - r.below(4) as u64) << 16
                | (r.below(4) as u64) << 32
                | (a - r.below(4) as u64) << 48;
            g.write_reg(SCISSOR_1 + c, sc);
            let alpha = r.below(4) as u64
                | (r.below(4) as u64) << 2
                | (r.below(3) as u64) << 4
                | (r.below(4) as u64) << 6
                | (r.below(256) as u64) << 32;
            g.write_reg(ALPHA_1 + c, alpha);
            let test = r.chance(50) as u64
                | (r.below(8) as u64) << 1
                | (r.below(256) as u64) << 4
                | (r.below(4) as u64) << 12
                | (r.chance(30) as u64) << 14
                | (r.chance(50) as u64) << 15
                | (r.chance(60) as u64) << 16
                | (r.below(4) as u64) << 17;
            g.write_reg(TEST_1 + c, test);
            g.write_reg(FBA_1 + c, r.chance(20) as u64);
            g.write_reg(
                XYOFFSET_1 + c,
                (r.below(64) as u64) | (r.below(64) as u64) << 32,
            );
            let ctx = DrawCtx::from_regs(&g.regs, PrimAttr::from(1 << 4 | (ctxt as u64) << 9));
            let tp = Recorder::tex_pages(&ctx);
            let f = &ctx.frame;
            let mut fp = Pages::default();
            rect_pages(&mut fp, f.fbp * 32, f.fbw, f.psm, 0, 0, 63, 63);
            let mut zp = Pages::default();
            rect_pages(
                &mut zp,
                ctx.zbuf.zbp * 32,
                f.fbw,
                ctx.zbuf.psm,
                0,
                0,
                63,
                63,
            );
            let mut low = Pages::default();
            if self.exact_hi {
                rect_pages(&mut low, 0, 64, PSMCT32, 0, 0, 2047, 127);
            }
            if !tp.hits(&fp) && !tp.hits(&zp) && !fp.hits(&zp) && !tp.hits(&low) {
                return;
            }
        }
        panic!("no valid context");
    }

    fn globals(&mut self, g: &mut Gs) {
        let r = &mut self.r;
        g.write_reg(
            TEXA,
            r.below(256) as u64 | (r.chance(50) as u64) << 15 | (r.below(256) as u64) << 32,
        );
        g.write_reg(FOGCOL, r.next() as u64 & 0xFF_FFFF);
        g.write_reg(DIMX, (r.next() as u64) | (r.next() as u64) << 32);
        g.write_reg(DTHE, (r.chance(50) && !self.exact_hi) as u64);
        g.write_reg(COLCLAMP, r.chance(70) as u64);
        g.write_reg(PABE, r.chance(20) as u64);
        g.write_reg(SCANMSK, r.below(4) as u64);
        g.write_reg(
            TEXCLUT,
            r.below(4) as u64 | (r.below(4) as u64) << 6 | (r.below(16) as u64) << 12,
        );
    }

    /// A CLUT load: TEX0 with CLD 1..5.
    fn clut_load(&mut self, g: &mut Gs, ctxt: usize) {
        let r = &mut self.r;
        let old = g.regs[TEX0_1 as usize + ctxt];
        let cbp = (r.below(16) * SLOT_BLOCKS + r.below(64)) as u64;
        let psm = r.pick(&[PSMT8, PSMT4, PSMT8H, PSMT4HL, PSMT4HH]) as u64;
        let cpsm = r.pick(&[PSMCT32, PSMCT16, PSMCT16S]) as u64;
        let v = (old & !(0x3F << 20) & !(!0u64 << 37))
            | psm << 20
            | cbp << 37
            | cpsm << 51
            | (r.chance(30) as u64) << 55
            | (r.below(32) as u64) << 56
            | (r.range(1, 5) as u64) << 61;
        g.write_reg(TEX0_1 + ctxt as u8, v);
    }

    fn prim(&mut self, g: &mut Gs) {
        let ctxt = self.r.below(2) as usize;
        let kinds = self.kinds.clone();
        let kind = self.r.pick(&kinds) as u64;
        let flags = (self.r.chance(50) as u64) << 3
            | (self.r.chance(70) as u64) << 4
            | (self.r.chance(30) as u64) << 5
            | (self.r.chance(50) as u64) << 6
            | (self.r.chance(50) as u64) << 8
            | (ctxt as u64) << 9;
        g.write_reg(PRIM, kind | flags);
        let off = XyOffset::from(g.regs[XYOFFSET_1 as usize + ctxt]);
        let n = match kind as u32 {
            PRIM_POINT => 1,
            PRIM_LINE | PRIM_SPRITE => 2,
            PRIM_LINE_STRIP => self.r.range(2, 4),
            PRIM_TRIANGLE => 3,
            _ => self.r.range(3, 6),
        };
        let lcm = g.regs[TEX1_1 as usize + ctxt] & 1 != 0;
        let sp = self.specials;
        for _ in 0..n {
            let r = &mut self.r;
            let c = r.next() as u64;
            let q = if r.chance(sp) {
                special_f32(r, !lcm)
            } else {
                r.next() as f32 / u32::MAX as f32 * 2.0 + 0.1
            };
            g.write_reg(RGBAQ, (c & 0xFFFF_FFFF) | (q.to_bits() as u64) << 32);
            let st = |r: &mut Rng| {
                if r.chance(sp) {
                    special_f32(r, false)
                } else {
                    (r.next() as f32 / u32::MAX as f32) * 1.5 - 0.2
                }
                .to_bits() as u64
            };
            let (s, t) = (st(r), st(r));
            g.write_reg(ST, s | t << 32);
            g.write_reg(UV, r.below(0x3FFF) as u64 | (r.below(0x3FFF) as u64) << 16);
            g.write_reg(FOG, (r.below(256) as u64) << 56);
            let fog = r.chance(20);
            let f = r.below(256) as u64;
            let mut d = self.xyz(off.ofx as i32, off.ofy as i32);
            if fog {
                d = (d & 0xFF_FFFF_FFFF_FFFF) | f << 56;
                g.write_reg(XYZF2, d);
            } else {
                g.write_reg(XYZ2, d);
            }
        }
    }

    fn upload(&mut self, g: &mut Gs) -> Vec<u64> {
        let r = &mut self.r;
        let psm = r.pick(&PSMS_TEX);
        let bp = r.below(16) * SLOT_BLOCKS + r.pick(&[0, 32, 7]);
        let bw = r.range(1, 3) as u32;
        let (w, h) = (r.range(1, 40) as u32, r.range(1, 24) as u32);
        let (x, y) = (r.below(32), r.below(32));
        g.write_reg(
            BITBLTBUF,
            (bp as u64) << 32 | (bw as u64) << 48 | (psm as u64) << 56,
        );
        g.write_reg(TRXPOS, (x as u64) << 32 | (y as u64) << 48);
        g.write_reg(TRXREG, w as u64 | (h as u64) << 32);
        g.write_reg(TRXDIR, 0);
        let px: Vec<u32> = (0..w * h).map(|_| r.next()).collect();
        pack_pixels(psm_bits(psm), &px)
    }

    fn copy(&mut self, g: &mut Gs) {
        let r = &mut self.r;
        let sp = r.pick(&PSMS_TEX);
        let dp = if r.chance(60) { sp } else { r.pick(&PSMS_TEX) };
        let lo = if self.exact_hi { 8 } else { 0 };
        let sbp = (lo + r.below(16 - lo)) * SLOT_BLOCKS;
        let dbp = if r.chance(30) {
            sbp
        } else {
            (lo + r.below(16 - lo)) * SLOT_BLOCKS
        };
        let (sbw, dbw) = (r.range(1, 2) as u64, r.range(1, 2) as u64);
        g.write_reg(
            BITBLTBUF,
            sbp as u64
                | sbw << 16
                | (sp as u64) << 24
                | (dbp as u64) << 32
                | dbw << 48
                | (dp as u64) << 56,
        );
        let pos = r.below(40) as u64
            | (r.below(40) as u64) << 16
            | (r.below(40) as u64) << 32
            | (r.below(40) as u64) << 48
            | (r.below(4) as u64) << 59;
        g.write_reg(TRXPOS, pos);
        g.write_reg(
            TRXREG,
            r.range(1, 40) as u64 | (r.range(1, 30) as u64) << 32,
        );
        g.write_reg(TRXDIR, 2);
    }
}

/// Runs a random stream on both renderers, submitting in random chunks
/// (also in the middle of transfers), and compares along the way.
fn random_stream(seed: u64, k: u32, steps: usize, cfg: impl Fn(&mut Gen)) {
    let Some(mut p) = Pair::new(seed, true) else {
        return;
    };
    p.gpu.set_scale(k);
    p.exact();
    let mut g = Gen::new(seed);
    cfg(&mut g);
    g.globals(&mut p.gs);
    g.context(&mut p.gs, 0);
    g.context(&mut p.gs, 1);
    let mut pending: Vec<u64> = Vec::new();
    for i in 0..steps {
        if !pending.is_empty() {
            let n = g.r.range(1, pending.len() as i32) as usize;
            for d in pending.drain(..n) {
                p.gs.write_reg(HWREG, d);
            }
        } else {
            match g.r.below(40) {
                0..=2 => {
                    let c = g.r.below(2) as usize;
                    g.context(&mut p.gs, c);
                }
                3 => g.globals(&mut p.gs),
                4..=5 => {
                    let c = g.r.below(2) as usize;
                    g.clut_load(&mut p.gs, c);
                }
                6 => pending = g.upload(&mut p.gs),
                7 => g.copy(&mut p.gs),
                _ => g.prim(&mut p.gs),
            }
        }
        if g.r.chance(3) {
            p.flush();
        }
        if i % 97 == 96 {
            p.check(&format!("seed {seed} k {k} step {i}"));
        }
    }
    p.check(&format!("seed {seed} k {k} end"));
}

#[test]
fn random_streams_match_software_at_1x() {
    for seed in 1..=24 {
        random_stream(seed, 1, 500, |_| {});
    }
}

#[test]
fn shared_edge_at_four_times_scale_and_overlapping_draws() {
    for canvas in [false, true] { shared_edge(canvas); }
}

/// Above 1x the canvas draws triangles where the card can; the hardware
/// triangle pass does on all others.
fn shared_edge(canvas: bool) {
    let Some(mut p) = Pair::new(9, false) else { return };
    p.gpu.rasterize = canvas;
    let canvas = canvas && p.gpu.core.canvas.is_some();
    p.gpu.set_scale(4);
    let g = &mut p.gs;
    g.write_reg(FRAME_1, 64 | 4 << 16);
    g.write_reg(ZBUF_1, 160);
    g.write_reg(SCISSOR_1, 255 << 16 | 255 << 48);
    g.write_reg(TEST_1, 1 << 16 | 1 << 17);
    g.write_reg(PRIM, PRIM_TRIANGLE as u64);
    for (n, points) in [
        [(0u64,0u64),(4000,0),(0,4000)],
        [(0,4000),(4000,0),(4000,4000)],
    ].into_iter().enumerate() {
        g.write_reg(RGBAQ, 0x8055_0010 + 32 * n as u64);
        for (x,y) in points { g.write_reg(XYZ2, x | y << 16 | 1 << 32); }
    }
    p.check("adjacent triangles");
    if canvas {
        assert!(p.gpu.rec.ops.iter().any(|op| op.kernel == Kernel::Mesh));
    } else if p.gpu.core.triangles.is_some() {
        assert!(p.gpu.rec.ops.iter().any(|op| op.kernel == Kernel::Triangles));
    }
    for color in [0x8012_3123, 0x8044_4466] {
        p.gs.write_reg(RGBAQ, color);
        for (x,y) in [(0,0),(4000,0),(0,4000)] {
            p.gs.write_reg(XYZ2, x | y << 16 | 1 << 32);
        }
    }
    p.check("overlap retains GS order");
    assert!(!p.gpu.rec.ops.iter().any(|op| op.kernel == Kernel::Triangles));
}

#[test]
fn every_primitive_type_matches_software() {
    for kind in 0..7u32 {
        for seed in 0..4 {
            random_stream(100 + seed * 7 + kind as u64, 1, 250, |g| {
                g.kinds = vec![kind]
            });
        }
    }
}

#[test]
fn native_memory_at_2x_to_4x_equals_software() {
    for k in [2, 3, 4] {
        for seed in 0..3 {
            random_stream(500 + seed + 10 * k as u64, k, 300, |_| {});
        }
    }
}

/// Triangles reaching thousands of pixels out (area above 2^31 in 12.4
/// units) with Z near 2^32, and huge S / Q: the 64-bit paths, 1x and 4x.
#[test]
fn huge_triangles_and_coordinates_match_software() {
    for k in [1, 4] {
        let Some(mut p) = Pair::new(5, true) else {
            return;
        };
        p.gpu.set_scale(k);
        p.exact();
        let g = &mut p.gs;
        g.write_reg(FRAME_1, 64 | 1 << 16);
        g.write_reg(ZBUF_1, 96);
        g.write_reg(SCISSOR_1, 63 << 16 | 63 << 48);
        g.write_reg(TEST_1, 1 << 16 | 2 << 17);
        g.write_reg(
            TEX0_1,
            0x40 | 1 << 14 | 6 << 26 | 6 << 30 | 1 << 34 | 1 << 35,
        );
        for (i, s) in [1e30f32, -3e38, 0.25].into_iter().enumerate() {
            g.write_reg(PRIM, PRIM_TRIANGLE as u64 | 1 << 3 | 1 << 4);
            let verts = [
                (65000u64, 300u64, 0xFFFF_FFF0u64),
                (20, 65400, 0xF000_0000),
                (900, 60, 0x8000_0001),
            ];
            for (j, (x, y, z)) in verts.into_iter().enumerate() {
                let q = (0.5f32 + i as f32).to_bits() as u64;
                g.write_reg(RGBAQ, (0x8040_2010 + j as u64 * 0x10) | q << 32);
                let st = (s * (j as f32 + 1.0)).to_bits() as u64;
                g.write_reg(ST, st | (0.3f32.to_bits() as u64) << 32);
                g.write_reg(XYZ2, x | y << 16 | z << 32);
            }
        }
        p.check(&format!("huge triangles k {k}"));
    }
}

/// Every frame / Z / texture storage mode and CLUT layout in turn.
#[test]
fn storage_mode_sweep_matches_software() {
    let Some(mut p) = Pair::new(77, true) else {
        return;
    };
    let mut r = Rng(5);
    for (fi, &fpsm) in PSMS_FRAME.iter().enumerate() {
        {
            let g = &mut p.gs;
            for (ti, &tpsm) in PSMS_TEX.iter().enumerate() {
                let zpsm = PSMS_Z[(fi + ti) % 4];
                g.write_reg(FRAME_1, 64 | 1 << 16 | (fpsm as u64) << 24);
                g.write_reg(ZBUF_1, 96 | (zpsm as u64) << 24);
                g.write_reg(SCISSOR_1, 31 << 16 | 31 << 48);
                g.write_reg(TEST_1, 1 << 16 | 2 << 17 | (ti as u64 % 2) << 14);
                g.write_reg(TEXCLUT, 1 | 1 << 6 | 2 << 12);
                let cpsm = [PSMCT32, PSMCT16, PSMCT16S][ti % 3] as u64;
                let csm = (ti % 4 == 3) as u64;
                g.write_reg(
                    TEX0_1,
                    0x40 | 1 << 14
                        | (tpsm as u64) << 20
                        | 5 << 26
                        | 5 << 30
                        | 1 << 34
                        | (ti as u64 % 4) << 35
                        | 0x80u64 << 37
                        | cpsm << 51
                        | csm << 55
                        | (ti as u64) << 56
                        | 1 << 61,
                );
                g.write_reg(TEX1_1, (fi as u64 % 2) << 5);
                g.write_reg(
                    ALPHA_1,
                    (ti as u64 % 3) | 1 << 2 | (fi as u64 % 3) << 4 | 0x40 << 32,
                );
                g.write_reg(
                    PRIM,
                    PRIM_TRIANGLE as u64 | 1 << 3 | 1 << 4 | 1 << 6 | 1 << 8,
                );
                for (x, y) in [(1, 2), (30, 5), (8, 29)] {
                    g.write_reg(RGBAQ, r.next() as u64);
                    g.write_reg(UV, r.below(512) as u64 | (r.below(512) as u64) << 16);
                    g.write_reg(
                        XYZ2,
                        (x * 16 + 3) as u64 | ((y * 16 + 5) as u64) << 16 | (r.next() as u64) << 32,
                    );
                }
                g.write_reg(PRIM, PRIM_SPRITE as u64 | 1 << 4 | 1 << 8);
                g.write_reg(UV, 0);
                g.write_reg(XYZ2, 16 | 16 << 16);
                g.write_reg(UV, 300 | 200 << 16);
                g.write_reg(XYZ2, (20 * 16) as u64 | ((14 * 16) as u64) << 16);
            }
        }
        p.check(&format!("frame psm {fpsm:#x}"));
    }
}

// ------------------------------------------------------------ upscaling

/// Plane 0 of the k x memory is sampled at the native sample positions:
/// with point sampling, no dithering, no lines and textures that are not
/// upscaled render targets, it must equal native memory word for word
/// (the k x rasterizer is the native one on a finer grid; k = 2 and 4
/// keep the f64 interpolation exact under the k*k scaling).
#[test]
fn sample_plane_0_is_the_native_picture() {
    for k in [2u32, 4] {
        for seed in 0..6 {
            let seed = 900 + seed + 10 * k as u64;
            let Some(mut p) = Pair::new(seed, true) else {
                return;
            };
            p.gpu.set_scale(k);
            p.exact();
            let mut g = Gen::new(seed);
            g.exact_hi = true;
            g.kinds = vec![0, 3, 4, 5, 6];
            g.globals(&mut p.gs);
            g.context(&mut p.gs, 0);
            g.context(&mut p.gs, 1);
            for _ in 0..300 {
                match g.r.below(20) {
                    0 => {
                        let c = g.r.below(2) as usize;
                        g.context(&mut p.gs, c);
                    }
                    1 => g.globals(&mut p.gs),
                    2 => {
                        let c = g.r.below(2) as usize;
                        g.clut_load(&mut p.gs, c);
                    }
                    3 => g.copy(&mut p.gs),
                    _ => g.prim(&mut p.gs),
                }
            }
            p.check(&format!("seed {seed} k {k}"));
            let nat = p.gpu.read_back();
            let planes = p.gpu.read_planes();
            let kk = (k * k) as usize;
            let bad = (0..nat.len() / 4)
                .filter(|&w| {
                    let n = u32::from_le_bytes([
                        nat[w * 4],
                        nat[w * 4 + 1],
                        nat[w * 4 + 2],
                        nat[w * 4 + 3],
                    ]);
                    planes[w * kk] != n
                })
                .count();
            assert_eq!(
                bad, 0,
                "seed {seed} k {k}: plane 0 differs from native in {bad} words"
            );
        }
    }
}

fn tri_scene(g: &mut Gs) {
    g.write_reg(FRAME_1, 1 << 16);
    g.write_reg(SCISSOR_1, 63 << 16 | 63 << 48);
    g.write_reg(PRIM, PRIM_TRIANGLE as u64);
    g.write_reg(RGBAQ, 0x80FF_FFFF);
    for (x, y) in [(2, 3), (60, 11), (13, 58)] {
        g.write_reg(XYZ2, (x * 16) as u64 | ((y * 16) as u64) << 16);
    }
}

fn crtc_64() -> Crtc {
    Crtc {
        pmode: 1 | 0xFF << 8 | 1 << 5,
        dispfb1: 1 << 9,
        display1: 63 << 32 | 63 << 44,
        ..Default::default()
    }
}

#[test]
fn alternating_fields_settle_but_motion_is_immediate() {
    let Some(mut p) = Pair::new(1, false) else {
        return;
    };
    tri_scene(&mut p.gs);
    p.check("field history");
    let mut c = crtc_64();
    c.pmode = 1 | (1 << 5) | (1 << 7); // fixed zero alpha over BGCOLOR
    for (input, expected) in [(0, 0), (80, 80), (0, 0), (80, 40), (0, 40), (64, 64)] {
        c.odd = !c.odd;
        c.bgcolor = input * 0x010101;
        assert!(p.gpu.present_field(&c, &PresentOpts::default(), false, true));
        let pic = p.gpu.finish().unwrap();
        assert_eq!(pic.pixels[0], expected * 0x010101);
    }
}

#[test]
fn field_offset_bars_cover_the_last_scaled_row() {
    for k in [2,3,4] {
        let Some(mut p) = Pair::new(1, false) else { return };
        p.gpu.set_scale(k);
        let g = &mut p.gs;
        g.write_reg(FRAME_1, 1 << 16);
        g.write_reg(SCISSOR_1, 63 << 16 | 63 << 48);
        g.write_reg(PRIM, PRIM_SPRITE as u64);
        g.write_reg(RGBAQ, 0x80ff0000);
        g.write_reg(XYZ2, 0);
        g.write_reg(XYZ2, 1024 | 1024 << 16);
        g.write_reg(XYOFFSET_1, 8 << 32);
        g.write_reg(RGBAQ, 0x80000000);
        g.write_reg(XYZ2, 896 << 16);
        g.write_reg(XYZ2, 1023 | 1023 << 16);
        p.check("half-row clear");
        assert!(p.gpu.present(&crtc_64(), &PresentOpts::default()));
        let pic = p.gpu.finish().unwrap();
        assert!(pic.pixels[..pic.w].iter().all(|x| x & 0xffffff != 0));
        assert!(pic.pixels[(pic.h-1)*pic.w..].iter().all(|x| x & 0xffffff == 0));
    }
}

#[test]
fn upscaled_picture_has_real_edge_detail() {
    for k in [2u32, 3, 4] {
        let Some(mut p) = Pair::new(1, false) else {
            return;
        };
        p.gpu.set_scale(k);
        tri_scene(&mut p.gs);
        p.check("triangle");
        let c = crtc_64();
        (p.gs.pmode, p.gs.dispfb1, p.gs.display1) = (c.pmode, c.dispfb1, c.display1);
        assert!(p.gpu.present(&c, &PresentOpts::default()));
        let pic = p.gpu.finish().unwrap();
        assert_eq!((pic.w, pic.h), (64 * k as usize, 64 * k as usize));
        let mut native = Vec::new();
        assert_eq!(p.gs.output(&mut native), (64, 64));
        // Sample (0, 0) of each k x k block is the native sample; blocks
        // on the slanted edges are split (k x detail, not replicas). A
        // pixel the 1x pass draws keeps all its samples (the union rule:
        // no sample of a drawn pixel is left behind), so what is split here
        // is the fine grid's own coverage past the native one.
        let (mut split, mut agree) = (0, 0);
        for by in 0..64u32 {
            for bx in 0..64u32 {
                let at = |i: u32| pic.pixels[((by * k + i / k) * 64 * k + bx * k + i % k) as usize];
                assert_eq!(
                    at(0),
                    native[(by * 64 + bx) as usize],
                    "k {k}: sample 0 differs"
                );
                if (0..k * k).any(|i| at(i) != at(0)) {
                    split += 1;
                } else {
                    agree += 1;
                }
            }
        }
        eprintln!("k {k}: split {split} agree {agree}");
        assert!(split > 20, "k {k}: only {split} split edge blocks");
        assert!(agree > 3000);
    }
}

/// The samples of a native pixel (x, y) in the k x planes.
fn plane_block(planes: &[u32], k: u32, fbw: u32, x: u32, y: u32) -> &[u32] {
    let kk = (k * k) as usize;
    let a = crate::gs::swizzle::addr_psmct32(0, fbw, x, y) * kk;
    &planes[a..a + kk]
}

#[test]
fn sloped_quad_keeps_its_equal_depth_overlay() {
    for k in [2, 4] {
        let Some(mut p) = Pair::new(1, false) else { return };
        p.gpu.set_scale(k);
        let g = &mut p.gs;
        g.write_reg(FRAME_1, 1 << 16);
        g.write_reg(SCISSOR_1, 63 << 16 | 63 << 48);
        g.write_reg(TEST_1, 1 << 16 | 2 << 17); // ZGEQUAL
        g.write_reg(ALPHA_1, 2 << 2 | 1 << 6);
        for layer in 0..2 {
            g.write_reg(ZBUF_1, 96 | layer << 32);
            g.write_reg(RGBAQ, 0x80202020);
            g.write_reg(PRIM, PRIM_TRIANGLE as u64 | layer << 6);
            // The shared edge cuts through the interior of a native
            // pixel. Depth decreases toward the far corner.
            for (x,y) in [(0u64,0u64),(504,0),(0,504),(504,0),(504,504),(0,504)] {
                g.write_reg(XYZ2, x | y << 16 | (2048 - x - y) << 32);
            }
        }
        p.check("sloping quad with overlay");
        let planes = p.gpu.read_planes();
        for x in 2..30 {
            for &v in plane_block(&planes, k, 1, x, 31-x) {
                assert_eq!(v & 0xffffff, 0x404040, "k={k}, x={x}");
            }
        }
    }
}

#[test]
fn projected_magnification_preserves_native_and_cutout_samples() {
    for exact in [true, false] {
        let Some(mut p) = Pair::new(1, false) else { return };
        p.gpu.set_scale(2);
        if exact { p.exact(); }
        for edge in [false, true] {
            let g = &mut p.gs;
            g.write_reg(BITBLTBUF, 0x800u64 << 32 | 1 << 48);
            g.write_reg(TRXPOS, 0);
            g.write_reg(TRXREG, 2 | 2 << 32);
            g.write_reg(TRXDIR, 0);
            for _ in 0..2 {
                g.write_reg(HWREG, if edge { 0x00ffffff80000000 } else { 0x80ffffff80000000 });
            }
            g.write_reg(FRAME_1, 1 << 16);
            g.write_reg(SCISSOR_1, 63 << 16 | 63 << 48);
            g.write_reg(TEX0_1, 0x800 | 1 << 14 | 1 << 26 | 1 << 30 | 1 << 34 | 1 << 35);
            g.write_reg(TEX1_1, 1 << 5); // MMAG linear, MMIN nearest, Q-based LOD
            g.write_reg(TEST_1, 1 | (6 << 1));
            g.write_reg(PRIM, PRIM_TRIANGLE as u64 | 1 << 4);
            for (x,y) in [(0u64,0u64),(32,0),(0,32)] {
                let q: f32 = if y == 0 { 0.125 } else { 0.12 };
                g.write_reg(RGBAQ, 0x80808080 | (q.to_bits() as u64) << 32);
                g.write_reg(ST, (x as f32 * q / 32.).to_bits() as u64
                    | ((y as f32 * q / 32.).to_bits() as u64) << 32);
                g.write_reg(XYZ2, x * 16 | (y * 16) << 16 | x << 32);
            }
            p.check("projected magnification keeps native texels");
            let channel = plane_block(&p.gpu.read_planes(), 2, 1, 14, 4)[0] & 255;
            if edge { assert_eq!(channel, 0); }
            else { assert!(channel > 0 && channel < 255, "no interpolation: {channel}"); }
        }
    }
}

#[test]
fn smoothing_only_changes_upscaled_3d_samples() {
    for exact in [true, false] {
        let Some(mut p) = Pair::new(1, false) else { return };
        p.gpu.set_scale(2);
        if exact { p.exact(); }
        let g = &mut p.gs;
        g.write_reg(BITBLTBUF, 0x800u64 << 32 | 1 << 48);
        g.write_reg(TRXPOS, 0);
        g.write_reg(TRXREG, 2 | 2 << 32);
        g.write_reg(TRXDIR, 0);
        for _ in 0..2 { g.write_reg(HWREG, 0x80ffffff80000000); }
        g.write_reg(FRAME_1, 1 << 16);
        g.write_reg(SCISSOR_1, 63 << 16 | 63 << 48);
        g.write_reg(TEX0_1, 0x800 | 1 << 14 | 1 << 26 | 1 << 30 | 1 << 35);
        g.write_reg(TEX1_1, 1);
        for (smooth, sloped) in [(false, true), (true, true), (true, false)] {
            p.gpu.set_smooth_textures(smooth);
            let g = &mut p.gs;
            g.write_reg(PRIM, PRIM_TRIANGLE as u64 | 1 << 4 | 1 << 8);
            for (x,y) in [(0u64,0u64),(32,0),(0,32)] {
                g.write_reg(UV, x | y << 16);
                g.write_reg(XYZ2, x * 16 | (y * 16) << 16 | (x * sloped as u64) << 32);
            }
            p.check("optional texture smoothing preserves native memory");
            let planes = p.gpu.read_planes();
            let channel = plane_block(&planes, 2, 1, 14, 4)[0] & 255;
            if smooth && sloped {
                assert!(channel > 0 && channel < 255, "no interpolation: {channel}");
            } else {
                assert_eq!(channel, 0);
            }
        }
    }
}

#[test]
fn upscaled_blended_quad_shades_its_diagonal_once() {
    let Some(mut p) = Pair::new(1, false) else { return };
    p.gpu.set_scale(4);
    p.gs.write_reg(FRAME_1, 1 << 16);
    p.gs.write_reg(SCISSOR_1, 63 << 16 | 63 << 48);
    // Source plus destination. A shared diagonal cannot add twice.
    p.gs.write_reg(ALPHA_1, 2 << 2 | 1 << 6);
    p.gs.write_reg(RGBAQ, 0x80202020);
    p.gs.write_reg(PRIM, PRIM_TRIANGLE as u64 | 1 << 6);
    for (x,y) in [(0u64,0u64),(512,0),(0,512),(512,0),(512,512),(0,512)] {
        p.gs.write_reg(XYZ2, x | y << 16);
    }
    p.check("blended quad");
    let planes = p.gpu.read_planes();
    for y in 1..31 {
        for x in 1..31 {
            for &sample in plane_block(&planes, 4, 1, x, y).iter() {
                let rgb = sample & 0xffffff;
                assert_eq!(rgb, 0x202020, "pixel {x},{y}");
            }
        }
    }
}

#[test]
fn scaled_screen_quad_does_not_wrap_the_last_filter_tap() {
    let Some(mut p) = Pair::new(1, false) else { return };
    p.gpu.set_scale(4);
    let g = &mut p.gs;
    g.write_reg(BITBLTBUF, 0x800u64 << 32 | 1 << 48);
    g.write_reg(TRXPOS, 0);
    g.write_reg(TRXREG, 16 | 16 << 32);
    g.write_reg(TRXDIR, 0);
    for _ in 0..16 {
        g.write_reg(HWREG, 0x80000000_80ffffff);
        for _ in 0..7 {
            g.write_reg(HWREG, 0x80000000_80000000);
        }
    }
    g.write_reg(FRAME_1, 1 << 16);
    g.write_reg(SCISSOR_1, 63 << 16 | 63 << 48);
    g.write_reg(TEX0_1, 0x800 | 1 << 14 | 4 << 26 | 4 << 30 | 1 << 34 | 1 << 35);
    g.write_reg(TEX1_1, 1 | 1 << 5);
    g.write_reg(PRIM, PRIM_TRIANGLE_STRIP as u64 | 1 << 4);
    for (x,y) in [(0u64,0u64),(248,0),(0,256),(248,256)] {
        let s = (x as f32 - 248.0) / 256.0;
        g.write_reg(ST, s.to_bits() as u64 | ((y as f32 / 256.0).to_bits() as u64) << 32);
        g.write_reg(RGBAQ, 0x3f800000_80808080);
        g.write_reg(XYZ2, x | y << 16);
    }
    p.check("screen quad");
    let planes = p.gpu.read_planes();
    let last = plane_block(&planes, 4, 1, 15, 8);
    assert_eq!(last[0], 0x80000000);
    assert!(last.iter().all(|&x| x == last[0]), "{last:x?}");
}

/// Geometry whose edge ends half a native pixel past the grid (63.5,
/// 447.5: a full-screen quad or sprite rounded up by the 1x pass) still
/// draws the whole native pixel at 1x. At k x every sample of such a pixel
/// must be written: samples the scaled geometry does not reach take the
/// native sample's value, never an older frame's content (Contra's train
/// level kept the previous picture in the last hi-res columns / rows).
#[test]
fn upscaled_geometry_fills_every_sample_of_a_covered_pixel() {
    const OLD: u32 = 0x80FF_FFFF;
    const NEW: u32 = 0x8040_3020;
    let edge = 63 * 16 + 8; // 63.5 native pixels, in 12.4
    for k in [2u32, 3, 4] {
        for shape in ["sprite", "line", "triangles"] {
            let Some(mut p) = Pair::new(1, false) else {
                return;
            };
            p.gpu.set_scale(k);
            p.gs.write_reg(FRAME_1, 1 << 16);
            p.gs.write_reg(SCISSOR_1, 63 << 16 | 63 << 48);
            p.gs.write_reg(PRIM, PRIM_SPRITE as u64);
            p.gs.write_reg(RGBAQ, OLD as u64);
            p.gs.write_reg(XYZ2, 0);
            p.gs.write_reg(XYZ2, 1024 | 1024 << 16);
            p.flush();
            p.gs.write_reg(RGBAQ, NEW as u64);
            match shape {
                "sprite" => {
                    p.gs.write_reg(PRIM, PRIM_SPRITE as u64);
                    p.gs.write_reg(XYZ2, 0);
                    p.gs.write_reg(XYZ2, edge as u64 | (edge as u64) << 16);
                }
                "line" => {
                    // Row 63, ending half a native pixel past column 63.
                    p.gs.write_reg(PRIM, PRIM_LINE as u64);
                    p.gs.write_reg(XYZ2, (63u64 * 16) | ((63u64 * 16) << 16));
                    p.gs.write_reg(XYZ2, edge as u64 | ((63u64 * 16) << 16));
                }
                _ => {
                    p.gs.write_reg(PRIM, PRIM_TRIANGLE as u64);
                    for (x, y) in [(0, 0), (edge, 0), (0, edge)] {
                        p.gs.write_reg(XYZ2, x as u64 | (y as u64) << 16);
                    }
                    p.gs.write_reg(PRIM, PRIM_TRIANGLE as u64);
                    for (x, y) in [(edge, 0), (edge, edge), (0, edge)] {
                        p.gs.write_reg(XYZ2, x as u64 | (y as u64) << 16);
                    }
                }
            }
            p.check(shape);
            let planes = p.gpu.read_planes();
            let mut ones = Vec::new();
            for y in 0..64u32 {
                for x in 0..64u32 {
                    let want = if shape == "line" && !(x == 63 && y == 63) { OLD } else { NEW };
                    let b = plane_block(&planes, k, 1, x, y);
                    if b.iter().any(|&v| v != want) {
                        ones.push((x, y, b.to_vec()));
                    }
                }
            }
            assert!(
                ones.is_empty(),
                "k {k} {shape}: {} pixels with a stale sample, first {:?}",
                ones.len(),
                ones.first().map(|(x, y, b)| (x, y, b[0], b[b.len() - 1]))
            );
        }
    }
}

/// The same rule through the hardware triangle pass (k = 4, a batch of
/// disjoint triangles big enough to take it): a quad ending at 255.5
/// native pixels fills every sample of column and row 255.
#[test]
fn hardware_triangle_pass_fills_every_sample_of_a_covered_pixel() {
    for canvas in [false, true] { covered_pixel(canvas); }
}

/// With `canvas` the same through the drawing that has replaced the pass on
/// cards that can do it.
fn covered_pixel(canvas: bool) {
    let Some(mut p) = Pair::new(1, false) else {
        return;
    };
    p.gpu.rasterize = canvas;
    let pass = if canvas && p.gpu.core.canvas.is_some() { Kernel::Mesh } else { Kernel::Triangles };
    const OLD: u32 = 0x80FF_FFFF;
    const NEW: u32 = 0x8040_3020;
    let k = 4u32;
    let edge = 255 * 16 + 8; // 255.5 native pixels, in 12.4
    p.gpu.set_scale(k);
    p.gs.write_reg(FRAME_1, 4 << 16); // FBW 4: 256 pixels per line
    p.gs.write_reg(SCISSOR_1, 255 << 16 | 255 << 48);
    p.gs.write_reg(PRIM, PRIM_SPRITE as u64);
    p.gs.write_reg(RGBAQ, OLD as u64);
    p.gs.write_reg(XYZ2, 0);
    p.gs.write_reg(XYZ2, 4096 | 4096 << 16);
    p.flush();
    p.gs.write_reg(RGBAQ, NEW as u64);
    p.gs.write_reg(PRIM, PRIM_TRIANGLE as u64);
    for (x, y) in [(0, 0), (edge, 0), (0, edge)] {
        p.gs.write_reg(XYZ2, x as u64 | (y as u64) << 16);
    }
    p.gs.write_reg(PRIM, PRIM_TRIANGLE as u64);
    for (x, y) in [(edge, 0), (edge, edge), (0, edge)] {
        p.gs.write_reg(XYZ2, x as u64 | (y as u64) << 16);
    }
    p.check("hardware triangles");
    assert!(
        p.gpu.rec.ops.iter().any(|op| op.kernel == pass && (pass == Kernel::Mesh || op.p[1] == k)),
        "the batch did not take {pass:?}"
    );
    let planes = p.gpu.read_planes();
    let mut ones = Vec::new();
    for y in 0..256u32 {
        for x in 0..256u32 {
            let b = plane_block(&planes, k, 4, x, y);
            if b.iter().any(|&v| v != NEW) {
                ones.push((x, y, b.to_vec()));
            }
        }
    }
    assert!(
        ones.is_empty(),
        "{} pixels with a stale sample, first {:?}",
        ones.len(),
        ones.first().map(|(x, y, b)| (x, y, b[0], b[b.len() - 1]))
    );
}

#[test]
fn pcrtc_uses_the_highest_supported_scale() {
    let Some(mut p) = Pair::new(1, false) else { return };
    p.gpu.set_scale(8);
    let k = p.gpu.scale();
    assert!((4..=8).contains(&k));
    assert!(p.gpu.present(&crtc_64(), &PresentOpts::default()));
    let pic = p.gpu.finish().unwrap();
    assert_eq!((pic.w, pic.h), (64 * k as usize, 64 * k as usize));
    assert_eq!(pic.k, k);
}

#[test]
fn hi_res_pcrtc_matches_the_cpu_reference() {
    let Some(mut p) = Pair::new(3, true) else {
        return;
    };
    p.gpu.set_scale(2);
    let mut g = Gen::new(3);
    g.globals(&mut p.gs);
    g.context(&mut p.gs, 0);
    g.context(&mut p.gs, 1);
    for _ in 0..60 {
        g.prim(&mut p.gs);
    }
    p.flush();
    let planes = p.gpu.read_planes();
    let crtcs = [
        crtc_64(),
        Crtc {
            pmode: 3 | 0x60 << 8,
            dispfb1: 4 << 9 | 1 << 32,
            display1: 10 | 5 << 12 | 1 << 23 | 59 << 32 | 40 << 44,
            dispfb2: 1 << 9 | (PSMCT16 as u64) << 15 | 3 << 43,
            display2: 2 << 23 | 1 << 27 | 90 << 32 | 50 << 44,
            bgcolor: 0x12_3456,
            ..Default::default()
        },
    ];
    for c in &crtcs {
        assert!(p.gpu.present(c, &PresentOpts::default()));
        let pic = p.gpu.finish().unwrap();
        let (want, w, h) = present::pcrtc(c, 2, &|wi, j| planes[wi * 4 + j as usize]);
        assert_eq!((pic.w, pic.h), (w, h));
        assert!(*pic.pixels == want, "hi-res PCRTC differs");
    }
}

/// Dithering at k x is finer than the pixels of a window. Shown as it is, the
/// picture gets stripes when it is made smaller.
#[test]
fn a_dithered_picture_is_shown_in_even_colors() { dithered(None); }

/// The same for games that show a copy in 32 bits, as large or stretched.
#[test]
fn a_copy_of_a_dithered_picture_has_even_colors() {
    for (width, linear) in [(64, false), (64, true), (48, false), (48, true)] { dithered(Some((width, linear))); }
}

fn dithered(copy: Option<(u64, bool)>) {
    for k in [2u32, 3, 4, 8] {
        let Some(mut p) = Pair::new(1, false) else { return };
        p.gpu.set_scale(k);
        if p.gpu.scale() != k { continue; }
        let g = &mut p.gs;
        g.write_reg(FRAME_1, 1 << 16 | (PSMCT16 as u64) << 24);
        g.write_reg(ZBUF_1, 96 | 1 << 32);
        g.write_reg(SCISSOR_1, 63 << 16 | 63 << 48);
        g.write_reg(TEST_1, 1 << 16 | 1 << 17);
        // The usual matrix, -4 to 3.
        g.write_reg(DIMX, 0x5172_6240_4273_5061);
        g.write_reg(DTHE, 1);
        g.write_reg(COLCLAMP, 1);
        g.write_reg(PRIM, PRIM_SPRITE as u64);
        for (color, x) in [(0x80_64_4D_3Bu64, 0u64), (0x80_20_C2_96, 32)] {
            g.write_reg(RGBAQ, color);
            g.write_reg(XYZ2, x << 4);
            g.write_reg(XYZ2, (x + 32) << 4 | (64 << 4) << 16);
        }
        let mut c = Crtc { dispfb1: 1 << 9 | (PSMCT16 as u64) << 15, ..crtc_64() };
        if let Some((width, linear)) = copy {
            c.dispfb1 = 4 | 1 << 9;
            g.write_reg(FRAME_1, 4 | 1 << 16);
            g.write_reg(TEX0_1, 1 << 14 | (PSMCT16 as u64) << 20 | 6 << 26 | 6 << 30 | 1 << 34 | 1 << 35);
            g.write_reg(TEX1_1, if linear { 3 << 5 } else { 0 });
            g.write_reg(CLAMP_1, 1 | 1 << 2);
            g.write_reg(PRIM, PRIM_SPRITE as u64 | 1 << 4 | 1 << 8);
            let half = if linear { 8 } else { 0 };
            g.write_reg(UV, half | half << 16);
            g.write_reg(XYZ2, 0);
            g.write_reg(UV, (width << 4) + half | ((64 << 4) + half) << 16);
            g.write_reg(XYZ2, 64 << 4 | (64 << 4) << 16);
        }
        p.flush();
        assert!(p.gpu.present(&c, &PresentOpts::default()));
        let pic = p.gpu.finish().unwrap();
        // A stretched copy has the border between the colors further right.
        let (left, right) = if copy.is_none() { (0..32, 32..64) } else { (0..30, 46..60) };
        for (part, want) in [(left, [0x3B, 0x4D, 0x64]), (right, [0x96, 0xC2, 0x20])] {
            let at = |x: u32, y: u32| pic.pixels[(y * pic.w as u32 + x) as usize];
            let first = at(part.start * k, 0);
            for y in 0..60 * k {
                for x in part.start * k..part.end * k {
                    assert_eq!(at(x, y), first, "k {k}, {copy:?}: uneven at {x} {y}");
                }
            }
            for (i, w) in want.into_iter().enumerate() {
                let have = (first >> (16 - 8 * i) & 0xFF) as i32;
                assert!((have - w).abs() <= 6, "k {k}: {first:06x}, channel {i} should be near {w:02x}");
            }
        }
    }
}

#[test]
fn hi_res_pcrtc_clips_the_union_to_the_video_raster() {
    // The GPU PCRTC's CPU twin follows the same raster limit as
    // `Gs::output`: two circuits one line apart stop at the NTSC frame.
    let mut g = Gs::new();
    // DISPFB: FBW 10, CT32; DISPLAY: circuit 1 one line below circuit 2.
    // All 448 buffer rows white: the blend stays white; the clipped
    // 449th row would have been half dark over BGCOLOR.
    let fb = 10u64 << 9;
    for y in 0..448u32 {
        crate::gs::write_pixel(&mut g.mem, PSMCT32, 0, 10, 0, y, 0x80FF_FFFF);
    }
    g.priv_write(P_DISPFB1, fb);
    g.priv_write(P_DISPFB2, fb);
    g.priv_write(P_DISPLAY1, 1u64 << 12 | 447u64 << 44);
    g.priv_write(P_DISPLAY2, 447u64 << 44);
    g.priv_write(P_PMODE, 3 | 1 << 5 | 0x7F << 8);
    g.priv_write(P_SMODE2, 1);
    let c = Crtc::from_gs(&g);
    let m = g.mem.clone();
    let word = move |w: usize, _j: u32| {
        u32::from_le_bytes([m[w * 4], m[w * 4 + 1], m[w * 4 + 2], m[w * 4 + 3]])
    };
    for k in [1u32, 2] {
        let (px, w, h) = present::pcrtc(&c, k, &word);
        assert_eq!((w, h), (k as usize, 448 * k as usize));
        assert!(px.iter().all(|&p| p == 0xFF_FFFF));
    }
}

#[test]
fn pcrtc_at_1x_matches_gs_output() {
    let Some(mut p) = Pair::new(9, true) else {
        return;
    };
    p.flush();
    let mut r = Rng(11);
    let mut shown = 0;
    for _ in 0..40 {
        let fb = |r: &mut Rng| {
            (r.below(64) as u64)
                | (r.range(1, 4) as u64) << 9
                | (r.pick(&[0u32, 1, 2, 10]) as u64) << 15
                | (r.below(20) as u64) << 32
                | (r.below(20) as u64) << 43
        };
        let disp = |r: &mut Rng| {
            r.below(40) as u64
                | (r.below(40) as u64) << 12
                | (r.below(4) as u64) << 23
                | (r.below(4) as u64) << 27
                | (r.range(20, 200) as u64) << 32
                | (r.range(10, 100) as u64) << 44
        };
        p.gs.pmode = r.next() as u64 & 0xFFE3;
        p.gs.dispfb1 = fb(&mut r);
        p.gs.dispfb2 = fb(&mut r);
        p.gs.display1 = disp(&mut r);
        p.gs.display2 = disp(&mut r);
        p.gs.bgcolor = r.next() as u64;
        let c = Crtc::from_gs(&p.gs);
        let mut want = Vec::new();
        let (w, h) = p.gs.output(&mut want);
        if !p.gpu.present(&c, &PresentOpts::default()) {
            assert_eq!((w, h), (0, 0));
            continue;
        }
        shown += 1;
        let pic = p.gpu.finish().unwrap();
        assert_eq!((pic.w, pic.h), (w, h));
        assert!(*pic.pixels == want, "PCRTC differs from Gs::output");
    }
    assert!(shown > 20);
}

/// A frame buffer drawn at k x, copied 1:1 by a sprite (UV at texel
/// centres or corners) or by a local copy: the copy's hi-res samples are
/// the source's, unshifted.
#[test]
fn one_to_one_copies_keep_hi_res_samples() {
    for k in [2u32, 3, 4] {
        for (uofs, mode) in [(8u64, "sprite +8"), (0, "sprite +0"), (0, "transfer")] {
            let Some(mut p) = Pair::new(1, false) else {
                return;
            };
            p.gpu.set_scale(k);
            tri_scene(&mut p.gs);
            let g = &mut p.gs;
            if mode == "transfer" {
                g.write_reg(BITBLTBUF, 1 << 16 | 0x800u64 << 32 | 1 << 48);
                g.write_reg(TRXPOS, 0);
                g.write_reg(TRXREG, 64 | 64 << 32);
                g.write_reg(TRXDIR, 2);
            } else {
                // Destination at block 0x800 (FBP 0x40); texture = frame 0.
                g.write_reg(FRAME_1, 0x40 | 1 << 16);
                g.write_reg(TEX0_1, 1 << 14 | 6 << 26 | 6 << 30 | 1 << 34 | 1 << 35);
                g.write_reg(PRIM, PRIM_SPRITE as u64 | 1 << 4 | 1 << 8);
                g.write_reg(UV, uofs | uofs << 16);
                g.write_reg(XYZ2, 0);
                g.write_reg(UV, (64 * 16 + uofs) | (64 * 16 + uofs) << 16);
                g.write_reg(XYZ2, (64 * 16) | (64 * 16) << 16);
            }
            p.check(mode);
            let planes = p.gpu.read_planes();
            let kk = (k * k) as usize;
            let mut diff = 0;
            for y in 0..64 {
                for x in 0..64 {
                    let a = crate::gs::swizzle::addr_psmct32(0, 1, x, y);
                    let b = crate::gs::swizzle::addr_psmct32(0x800, 1, x, y);
                    for j in 0..kk {
                        diff += (planes[a * kk + j] != planes[b * kk + j]) as u32;
                    }
                }
            }
            assert_eq!(diff, 0, "k {k} {mode}: hi-res copy shifted");
        }
    }
}

/// Klonoa 2's title sky: a small uploaded texture magnified with bilinear
/// filtering. At k x its sample planes hold k x k copies of each native
/// texel, so the filter must blend native neighbours: sample 0 of every
/// pixel is then the native picture, and the blocks carry the gradient
/// (blending the copies made every texel a flat block). A render target
/// drawn at k x and sampled 1:1 with bilinear keeps its own samples.
#[test]
fn magnified_native_textures_filter_across_native_texels() {
    for k in [2u32, 3, 4] {
        let Some(mut p) = Pair::new(1, false) else {
            return;
        };
        p.gpu.set_scale(k);
        let g = &mut p.gs;
        // A 16 x 16 PSMCT32 texture at block 0x800, 4x magnified (each
        // native pixel steps 4/16 texel: room for k x finer fractions).
        g.write_reg(BITBLTBUF, 0x800u64 << 32 | 1 << 48);
        g.write_reg(TRXPOS, 0);
        g.write_reg(TRXREG, 16 | 16 << 32);
        g.write_reg(TRXDIR, 0);
        let mut r = Rng(7);
        for _ in 0..128 {
            let px = |r: &mut Rng| (r.next() & 0xFF_FFFF | 0x8000_0000) as u64;
            let (a, b) = (px(&mut r), px(&mut r));
            g.write_reg(HWREG, a | b << 32);
        }
        g.write_reg(FRAME_1, 1 << 16);
        g.write_reg(SCISSOR_1, 63 << 16 | 63 << 48);
        g.write_reg(TEX0_1, 0x800 | 1 << 14 | 4 << 26 | 4 << 30 | 1 << 34 | 1 << 35);
        g.write_reg(TEX1_1, 1 | 1 << 5); // LCM, K = 0: magnify, MMAG linear
        g.write_reg(PRIM, PRIM_SPRITE as u64 | 1 << 4 | 1 << 8);
        g.write_reg(UV, 0);
        g.write_reg(XYZ2, 0);
        g.write_reg(UV, 256 | 256 << 16);
        g.write_reg(XYZ2, (64 * 16) | (64 * 16) << 16);
        p.check("magnified sprite");
        let planes = p.gpu.read_planes();
        let nat = p.gpu.read_back();
        let kk = (k * k) as usize;
        let (mut wrong, mut split) = (0, 0);
        for y in 0..64 {
            for x in 0..64 {
                let a = crate::gs::swizzle::addr_psmct32(0, 1, x, y);
                let n = u32::from_le_bytes(nat[a * 4..a * 4 + 4].try_into().unwrap());
                wrong += (planes[a * kk] != n) as u32;
                split += (1..kk).any(|j| planes[a * kk + j] != planes[a * kk]) as u32;
            }
        }
        assert_eq!(wrong, 0, "k {k}: sample 0 differs from the native picture");
        assert!(split > 3000, "k {k}: only {split} of 4096 pixels have a gradient inside");

        // A render target drawn at k x, copied 1:1 with bilinear filtering
        // at texel centres: the copy's samples are the source's.
        let Some(mut p) = Pair::new(1, false) else {
            return;
        };
        p.gpu.set_scale(k);
        tri_scene(&mut p.gs);
        let g = &mut p.gs;
        g.write_reg(FRAME_1, 0x40 | 1 << 16);
        g.write_reg(TEX0_1, 1 << 14 | 6 << 26 | 6 << 30 | 1 << 34 | 1 << 35);
        g.write_reg(TEX1_1, 1 | 1 << 5);
        g.write_reg(PRIM, PRIM_SPRITE as u64 | 1 << 4 | 1 << 8);
        g.write_reg(UV, 8 | 8 << 16);
        g.write_reg(XYZ2, 0);
        g.write_reg(UV, (64 * 16 + 8) | (64 * 16 + 8) << 16);
        g.write_reg(XYZ2, (64 * 16) | (64 * 16) << 16);
        p.check("bilinear 1:1 copy");
        let planes = p.gpu.read_planes();
        let mut diff = 0;
        for y in 0..64 {
            for x in 0..64 {
                let a = crate::gs::swizzle::addr_psmct32(0, 1, x, y);
                let b = crate::gs::swizzle::addr_psmct32(0x800, 1, x, y);
                for j in 0..kk {
                    diff += (planes[a * kk + j] != planes[b * kk + j]) as u32;
                }
            }
        }
        assert_eq!(diff, 0, "k {k}: bilinear 1:1 copy of a k x render target lost its samples");
    }
}

#[test]
fn two_renderers_agree() {
    let run = || -> Option<Vec<u8>> {
        let mut p = Pair::new(42, true)?;
        p.gpu.set_scale(2);
        let mut g = Gen::new(42);
        g.globals(&mut p.gs);
        g.context(&mut p.gs, 0);
        g.context(&mut p.gs, 1);
        for _ in 0..200 {
            g.prim(&mut p.gs);
        }
        p.flush();
        let mut v = p.gpu.read_back();
        v.extend(p.gpu.read_planes().iter().flat_map(|w| w.to_le_bytes()));
        Some(v)
    };
    let (Some(a), Some(b)) = (run(), run()) else {
        return;
    };
    assert!(a == b);
}

// -------------------------------------------------------------- filters

fn random_display(p: &mut Pair, seed: u64) {
    let mut r = Rng(seed);
    // Noise and smooth squares (the AA / motion thresholds see both).
    let px: Vec<u32> = (0..64 * 48)
        .map(|i| {
            let v = r.next();
            if (i / 64 / 8 + i % 64 / 8) % 2 == 0 {
                v
            } else {
                0x40_6080 + (i as u32 % 7) * 3 + (seed as u32 & 15)
            }
        })
        .collect();
    let g = &mut p.gs;
    g.write_reg(BITBLTBUF, 1u64 << 48);
    g.write_reg(TRXPOS, 0);
    g.write_reg(TRXREG, 64 | 48 << 32);
    g.write_reg(TRXDIR, 0);
    for d in pack_pixels(32, &px) {
        g.write_reg(HWREG, d);
    }
    p.flush();
}

#[test]
fn filters_match_their_cpu_references() {
    let Some(mut p) = Pair::new(1, false) else {
        return;
    };
    let modes = [
        Deinterlace::Off,
        Deinterlace::Weave,
        Deinterlace::Bob,
        Deinterlace::Blend,
        Deinterlace::Adaptive,
    ];
    let word = |m: &[u8]| {
        let m = m.to_vec();
        move |w: usize, _j: u32| {
            u32::from_le_bytes([m[w * 4], m[w * 4 + 1], m[w * 4 + 2], m[w * 4 + 3]])
        }
    };
    let mut n = 0usize;
    for &m in &modes {
        for smode2 in [0u64, 1, 3] {
            for odd in [false, true] {
                for offset in [false, true] {
                    let o = PresentOpts {
                        gpu_output: false,
                        deinterlace: m,
                        field_offset: offset,
                        smooth: n % 2 == 0,
                        out_size: if n % 3 == 0 { Some((100, 77)) } else { None },
                        post: [Post::None, Post::Aa, Post::Sharpen(150)][n % 3],
                        tag: 0,
                    };
                    n += 1;
                    let mut c = Crtc {
                        pmode: 1 | 0xFF << 8 | 1 << 5,
                        smode2,
                        dispfb1: 1 << 9,
                        display1: 63 << 32 | 47 << 44,
                        odd: !odd,
                        ..Default::default()
                    };
                    random_display(&mut p, 1000 + n as u64);
                    let first = p.gs.mem.clone();
                    assert!(p.gpu.present(&c, &o));
                    let _ = p.gpu.finish();
                    random_display(&mut p, 2000 + n as u64);
                    c.odd = odd;
                    assert!(p.gpu.present(&c, &o));
                    let pic = p.gpu.finish().unwrap();
                    let (pv, pw_, ph) = present::pcrtc(&c, 1, &word(&first));
                    let (cv, cw_, ch) = present::pcrtc(&c, 1, &word(&p.gs.mem));
                    let prev = Pic {
                        px: pv,
                        w: pw_,
                        h: ph,
                    };
                    let cur = Pic {
                        px: cv,
                        w: cw_,
                        h: ch,
                    };
                    let want = present::present_ref(&cur, Some(&prev), &c, &o);
                    assert_eq!((pic.w, pic.h), (want.w, want.h), "{o:?} smode2 {smode2}");
                    assert!(
                        *pic.pixels == want.px,
                        "{o:?} smode2 {smode2} odd {odd}: GPU filter differs"
                    );
                }
            }
        }
    }
}

#[test]
fn cpu_filters_behave() {
    // Bob without the half-line offset doubles field lines in place;
    // with it, the odd field sits one output line lower.
    let cur = Pic {
        px: vec![10, 20, 30],
        w: 1,
        h: 3,
    };
    let c = Crtc {
        smode2: 3,
        odd: true,
        ..Default::default()
    };
    let mut o = PresentOpts {
        deinterlace: Deinterlace::Bob,
        ..Default::default()
    };
    assert_eq!(
        present::deinterlace(&cur, None, &c, &o).px,
        vec![10, 10, 20, 20, 30, 30]
    );
    o.field_offset = true;
    assert_eq!(
        present::deinterlace(&cur, None, &c, &o).px,
        vec![10, 10, 15, 20, 25, 30]
    );
    // Weave interleaves the previous field.
    let prev = Pic {
        px: vec![1, 2, 3],
        w: 1,
        h: 3,
    };
    o.deinterlace = Deinterlace::Weave;
    assert_eq!(
        present::deinterlace(&cur, Some(&prev), &c, &o).px,
        vec![1, 10, 2, 20, 3, 30]
    );
    // Flat pictures stay flat through every filter.
    let flat = Pic {
        px: vec![0x10_2030; 16],
        w: 4,
        h: 4,
    };
    assert!(
        present::resample(&flat, 7, 5, true)
            .px
            .iter()
            .all(|&v| v == 0x10_2030)
    );
    assert_eq!(present::post(&flat, Post::Sharpen(255)).px, flat.px);
    assert_eq!(present::post(&flat, Post::Aa).px, flat.px);
}

// ---------------------------------------------------------- measurement

/// Synthetic load: `cargo test --release gs::gpu::tests::gpu_bench --
/// --ignored --nocapture`.
#[test]
#[ignore]
fn gpu_bench() {
    let Some(mut p) = Pair::new(1, true) else {
        return;
    };
    let mut r = Rng(3);
    let g = &mut p.gs;
    g.write_reg(FRAME_1, 10 << 16);
    g.write_reg(ZBUF_1, 150 | 1 << 24);
    g.write_reg(SCISSOR_1, 639 << 16 | 447 << 48);
    g.write_reg(TEST_1, 1 << 16 | 2 << 17);
    g.write_reg(TEX0_1, 400 * 32 | 4 << 14 | 7 << 26 | 7 << 30 | 1 << 34);
    g.write_reg(TEX1_1, 1 << 5 | 1 << 6);
    let ntri = 20000;
    for _ in 0..ntri {
        g.write_reg(PRIM, PRIM_TRIANGLE as u64 | 1 << 3 | 1 << 4 | 1 << 8);
        let (cx, cy) = (r.range(0, 620), r.range(0, 430));
        for _ in 0..3 {
            g.write_reg(RGBAQ, r.next() as u64);
            g.write_reg(UV, r.below(2048) as u64 | (r.below(2048) as u64) << 16);
            let x = (cx + r.range(-30, 30)) * 16;
            let y = (cy + r.range(-30, 30)) * 16;
            g.write_reg(
                XYZ2,
                (x as u64 & 0xFFFF) | (y as u64 & 0xFFFF) << 16 | (r.next() as u64) << 32,
            );
        }
    }
    let ev = g.events.take().unwrap();
    let mut soft = Gs::new();
    let t = std::time::Instant::now();
    for e in &ev {
        if let GsEvent::Prim(pr) = e {
            crate::gs::raster::draw(pr, &soft.clut, &mut soft.mem);
        }
    }
    let soft_ms = t.elapsed().as_secs_f64() * 1e3;
    eprintln!("{}", p.gpu.name());
    for k in [1, 2, 3, 4] {
        p.gpu.set_scale(k);
        let _ = p.gpu.read_back();
        let t = std::time::Instant::now();
        p.gpu.submit(&ev);
        let rec_ms = t.elapsed().as_secs_f64() * 1e3;
        let _ = p.gpu.read_back();
        let all_ms = t.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "{ntri} textured gouraud triangles, 640x448: software {soft_ms:.1} ms; GPU {k}x: record+encode {rec_ms:.1} ms, total {all_ms:.1} ms (batches, prims, ops {:?})",
            p.gpu.stats
        );
    }
}

/// Intensity centroid (native texel units) of the 64 x 64 CT32 buffer at
/// block `bp`: native memory, and every sample plane at its own position.
fn centroids(nat: &[u8], planes: &[u32], k: u32, bp: u32) -> ((f64, f64), (f64, f64)) {
    let kk = (k * k) as usize;
    let (mut n, mut nx, mut ny, mut h, mut hx, mut hy) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
    for y in 0..64u32 {
        for x in 0..64u32 {
            let a = crate::gs::swizzle::addr_psmct32(bp, 1, x, y);
            let v = (u32::from_le_bytes(nat[a * 4..a * 4 + 4].try_into().unwrap()) & 0xFF) as f64;
            n += v;
            nx += v * x as f64;
            ny += v * y as f64;
            for j in 0..kk {
                let (sx, sy) = ((j as u32 % k) as f64 / k as f64, (j as u32 / k) as f64 / k as f64);
                let v = (planes[a * kk + j] & 0xFF) as f64;
                h += v;
                hx += v * (x as f64 + sx);
                hy += v * (y as f64 + sy);
            }
        }
    }
    ((nx / n, ny / n), (hx / h, hy / h))
}

/// God of War II's glow: bilinear passes over a frame buffer drawn at k x
/// with UV on texel corners: 1:1 ping-pong between two buffers (UV +0,
/// then +1 texel: each pair cancels at 1x), and a 2:1 / 1:2 pair. At k x
/// the content must stay where the native picture has it (sampling half a
/// hi-res texel instead of half a native texel drifted (k - 1) / 2k texel
/// per pass, up and left: a shifted ghost of the glow).
#[test]
fn bilinear_passes_at_k_x_stay_aligned_with_native() {
    for k in [2u32, 3, 4] {
        for (case, exact) in [("1:1 ping-pong", true), ("2:1 and 1:2", true), ("1:1 ping-pong", false), ("2:1 and 1:2", false)] {
            let Some(mut p) = Pair::new(1, false) else {
                return;
            };
            p.gpu.set_scale(k);
            if exact { p.exact(); }
            tri_scene(&mut p.gs);
            // The scene's own offset (k x coverage, sample positions).
            p.check("scene");
            let ((bx, by), (bhx, bhy)) = centroids(&p.gs.mem, &p.gpu.read_planes(), k, 0);
            let g = &mut p.gs;
            g.write_reg(TEX1_1, 1 | 1 << 5);
            let pass = |g: &mut Gs, src: u64, fbp: u64, x1: u64, uv0: u64, uv1: u64| {
                g.write_reg(FRAME_1, fbp | 1 << 16);
                g.write_reg(TEX0_1, src | 1 << 14 | 6 << 26 | 6 << 30 | 1 << 34 | 1 << 35);
                g.write_reg(PRIM, PRIM_SPRITE as u64 | 1 << 4 | 1 << 8);
                g.write_reg(UV, uv0 | uv0 << 16);
                g.write_reg(XYZ2, 0);
                g.write_reg(UV, uv1 | uv1 << 16);
                g.write_reg(XYZ2, (x1 * 16) | (x1 * 16) << 16);
            };
            if case == "1:1 ping-pong" {
                for _ in 0..4 {
                    pass(g, 0, 0x40, 64, 0, 64 * 16);
                    pass(g, 0x800, 0, 64, 16, 65 * 16);
                }
            } else {
                // Down to 32 x 32 at block 0x800 (UV +1 texel), back up.
                pass(g, 0, 0x40, 32, 16, 65 * 16);
                g.write_reg(SCISSOR_1, 63 << 16 | 63 << 48);
                pass(g, 0x800, 0, 64, 0, 32 * 16);
            }
            p.check(case);
            let planes = p.gpu.read_planes();
            let ((nx, ny), (hx, hy)) = centroids(&p.gs.mem, &planes, k, 0);
            let (dx, dy) = ((hx - nx) - (bhx - bx), (hy - ny) - (bhy - by));
            eprintln!("k {k} {case}: scene offset ({:+.3}, {:+.3}) after passes ({:+.3}, {:+.3}) drift ({dx:+.3}, {dy:+.3})", bhx - bx, bhy - by, hx - nx, hy - ny);
            assert!(
                dx.abs() < 0.25 && dy.abs() < 0.25,
                "k {k} {case}: k x content drifted ({dx:+.2}, {dy:+.2}) native texels"
            );
        }
    }
}

// A distortion mesh reads a clamped, read-only view of its target. The
// native and scaled passes use distinct snapshots. A later draw must see
// a fresh image, even with the same base address.
#[test]
fn feedback_mesh_preserves_subpixels_and_refreshes_the_snapshot() {
    use crate::gs::prim::{Prim, Vertex};
    let Some(mut g) = gpu() else { return };
    g.set_scale(4);
    g.rec.relaxed = true;
    let mut c = DrawCtx::default();
    c.attr.abe = true;
    c.attr.tme = true;
    c.attr.fst = true;
    c.tex0.tw = 6;
    c.tex0.th = 5;
    c.tex0.tfx = 1;
    c.tex0.tbw = 1;
    c.mip[0] = (0, 1);
    c.clamp.wms = 2;
    c.clamp.wmt = 2;
    c.clamp.maxu = 63;
    c.clamp.maxv = 31;
    c.zbuf.zmsk = true;
    c.frame.fbw = 1;
    c.scissor.x1 = 63;
    c.scissor.y1 = 31;
    let fan = |x: i32, ctx: DrawCtx| {
        let v = |dx, dy| Vertex { x: (x+dx)*16, y: dy*16, rgba:[128;4], ..Vertex::default() };
        GsEvent::Prim(Prim { kind: PRIM_TRIANGLE_FAN, v:[v(0,0),v(8,0),v(0,8)], nv:3, ctx })
    };
    for color in [0x80112233u32, 0x80aabbcc] {
        let mut gs = Gs::new();
        gs.mem[..4].copy_from_slice(&color.to_le_bytes());
        g.upload_all(&gs);
        g.submit(&[fan(8,c),fan(16,c)]);
        assert_eq!(g.stats.0,1);
        assert!(g.rec.ops.iter().all(|op|op.p[8] == 2048));
        let mem = g.read_back();
        let data = g.read_planes();
        for x in [9,17] {
            let at = crate::gs::swizzle::addr_psmct32(0,1,x,1)*4;
            assert_eq!(mem[at..at+4],color.to_le_bytes());
            assert_eq!(plane_block(&data,4,1,x,1), &[color;16]);
        }
    }
    // A copy, an unclamped source or a depth writer cannot join a mesh.
    for i in 0..3 {
        let mut other = c;
        match i {
            0 => other.attr.abe = false,
            1 => other.clamp.wms = 0,
            _ => other.zbuf.zmsk = false,
        }
        g.submit(&[fan(8,c),fan(16,other)]);
        assert_eq!(g.stats.0,2);
    }
    g.rec.relaxed = false;
    g.submit(&[fan(8,c),fan(16,c)]);
    assert_eq!(g.stats.0,2);
}

/// A texture page filled again before each sprite that shows it: every sprite
/// has its own picture, native memory keeps the last, and the uploads do not
/// end the batch each time.
#[test]
fn a_texture_replaced_between_sprites_keeps_them_in_few_batches() {
    for k in [1u32, 4] {
        let Some(mut p) = Pair::new(3, false) else { return };
        p.gpu.set_scale(k);
        let g = &mut p.gs;
        g.write_reg(FRAME_1, 1 << 16);
        g.write_reg(ZBUF_1, 32 | 1 << 32);
        g.write_reg(SCISSOR_1, 63 << 16 | 63 << 48);
        g.write_reg(TEST_1, 1 << 16 | 1 << 17);
        g.write_reg(TEX0_1, 0x800 | 1 << 14 | 3 << 26 | 3 << 30 | 1 << 34 | 1 << 35);
        let color = |i: u64| 0x8000_0000 | (i * 6) << 16 | (255 - i) << 8 | i + 1;
        for i in 0..40u64 {
            g.write_reg(BITBLTBUF, 0x800 << 32 | 1 << 48);
            g.write_reg(TRXPOS, 0);
            g.write_reg(TRXREG, 8 | 8 << 32);
            g.write_reg(TRXDIR, 0);
            for _ in 0..32 { g.write_reg(HWREG, color(i) << 32 | color(i)); }
            g.write_reg(PRIM, PRIM_SPRITE as u64 | 1 << 4 | 1 << 8);
            let (x, y) = (i % 8 * 128, i / 8 * 128);
            g.write_reg(UV, 0);
            g.write_reg(XYZ2, x | y << 16);
            g.write_reg(UV, 128 | 128 << 16);
            g.write_reg(XYZ2, x + 128 | (y + 128) << 16);
        }
        p.flush();
        let batches = p.gpu.stats.0;
        assert!((1..=6).contains(&batches), "k {k}: {batches} batches");
        p.check(&format!("k {k}"));
        if k == 1 { continue; }
        let planes = p.gpu.read_planes();
        for i in 0..40u32 {
            let block = plane_block(&planes, k, 1, i % 8 * 8 + 5, i / 8 * 8 + 5);
            assert!(block.iter().all(|&c| c as u64 == color(i as u64)), "k {k} sprite {i}: {block:x?}");
        }
    }
}

/// Small sprites out of a texture at the address of a depth buffer they
/// neither test nor write (the screen full of noise in Crash Bandicoot: The
/// Wrath of Cortex, 8192 of them): few batches, the same picture.
#[test]
fn a_depth_buffer_out_of_use_does_not_part_sprites() {
    for k in [1u32, 4] {
        let Some(mut p) = Pair::new(11, true) else { return };
        p.gpu.set_scale(k);
        let g = &mut p.gs;
        g.write_reg(FRAME_1, 1 << 16);
        g.write_reg(ZBUF_1, 2 | 1 << 32);
        g.write_reg(SCISSOR_1, 63 << 16 | 63 << 48);
        g.write_reg(TEST_1, 1 << 16 | 1 << 17);
        g.write_reg(TEX0_1, 2 * 32 | 1 << 14 | 6 << 26 | 6 << 30 | 1 << 34 | 1 << 35);
        g.write_reg(PRIM, PRIM_SPRITE as u64 | 1 << 4 | 1 << 8);
        for i in 0..256u64 {
            let (x, y) = (i % 16 * 64, i / 16 * 64);
            let (u, v) = (i * 7 % 60 * 16, i * 11 % 60 * 16);
            g.write_reg(UV, u | v << 16);
            g.write_reg(XYZ2, x | y << 16);
            g.write_reg(UV, u + 64 | (v + 64) << 16);
            g.write_reg(XYZ2, x + 64 | (y + 64) << 16);
        }
        p.flush();
        let batches = p.gpu.stats.0;
        assert!((1..=4).contains(&batches), "k {k}: {batches} batches");
        p.check(&format!("k {k}"));
    }
}

/// Textures in the upper byte of the 24-bit frame and Z buffer the game
/// draws into (Final Fantasy X): uploads, textured, blended and depth
/// tested triangles and reads of the frame itself, in random order, are the
/// software renderer's at every scale. Magnified at k x they filter across
/// native texels, whatever was drawn below them.
#[test]
fn upper_byte_textures_below_24_bit_buffers_match_software() {
    for k in 1..=4u32 {
        for (n, psm) in [PSMT8H, PSMT4HL, PSMT4HH].into_iter().enumerate() {
            let Some(mut p) = Pair::new(77 + n as u64, true) else { return };
            p.gpu.set_scale(k);
            p.exact();
            let mut r = Rng(1000 * k as u64 + psm as u64);
            let g = &mut p.gs;
            g.write_reg(FRAME_1, 1 << 16 | (PSMCT24 as u64) << 24);
            g.write_reg(ZBUF_1, 2 | 1 << 24);
            g.write_reg(SCISSOR_1, 63 << 16 | 63 << 48);
            g.write_reg(TEX1_1, 1 | 1 << 5);
            g.write_reg(ALPHA_1, 0x44);
            // Palette at block 0x800, reloaded with every TEX0 write.
            let tex = |bp: u64, psm: u32| bp | 1 << 14 | (psm as u64) << 20 | 6 << 26 | 6 << 30
                | 1 << 34 | 1 << 35 | 0x800 << 37 | 1 << 61;
            let upload = |g: &mut Gs, r: &mut Rng, bp: u64, w: u32, h: u32| {
                g.write_reg(BITBLTBUF, bp << 32 | 1 << 48 | (psm as u64) << 56);
                g.write_reg(TRXPOS, 0);
                g.write_reg(TRXREG, w as u64 | (h as u64) << 32);
                g.write_reg(TRXDIR, 0);
                let px: Vec<u32> = (0..w * h).map(|_| r.next()).collect();
                for d in pack_pixels(psm_bits(psm), &px) { g.write_reg(HWREG, d); }
            };
            for _ in 0..160 {
                let bp = r.pick(&[0u64, 64]);
                match r.below(8) {
                    0 | 1 => {
                        let (w, h) = (r.range(1, 32) as u32 * 2, r.range(1, 64) as u32);
                        upload(g, &mut r, bp, w, h);
                    }
                    kind => {
                        // Now and then the frame or Z buffer as a texture.
                        let t = if kind == 7 { r.pick(&[PSMCT24, PSMCT32]) } else { psm };
                        let frame = if kind == 7 { 8 } else { 0 };
                        g.write_reg(FRAME_1, frame | 1 << 16 | (PSMCT24 as u64) << 24);
                        g.write_reg(ZBUF_1, (frame + 2) | 1 << 24);
                        g.write_reg(TEX0_1, tex(bp, t));
                        g.write_reg(TEST_1, 1 << 16 | (1 + r.below(3) as u64) << 17);
                        g.write_reg(PRIM, PRIM_TRIANGLE as u64 | 1 << 3 | (r.chance(80) as u64) << 4
                            | (r.chance(40) as u64) << 6 | 1 << 8);
                        for _ in 0..3 {
                            g.write_reg(RGBAQ, r.next() as u64);
                            g.write_reg(UV, r.below(1024) as u64 | (r.below(1024) as u64) << 16);
                            g.write_reg(XYZ2, r.below(1024) as u64 | (r.below(1024) as u64) << 16 | (r.next() as u64) << 32);
                        }
                    }
                }
            }
            p.check(&format!("upper byte textures {psm:#x} at {k}x"));
            if k == 1 { continue; }

            let g = &mut p.gs;
            upload(g, &mut r, 0, 16, 16);
            g.write_reg(FRAME_1, 1 << 16 | (PSMCT24 as u64) << 24);
            g.write_reg(TEST_1, 0);
            // The page is drawn at k x again after the upload.
            g.write_reg(PRIM, PRIM_TRIANGLE as u64);
            for xy in [0, 60 * 16, (60 * 16) << 16] { g.write_reg(XYZ2, xy); }
            g.write_reg(TEX0_1, (tex(0, psm) & !(15 << 26 | 15 << 30)) | 4 << 26 | 4 << 30);
            g.write_reg(PRIM, PRIM_SPRITE as u64 | 1 << 4 | 1 << 8);
            g.write_reg(UV, 0);
            g.write_reg(XYZ2, 0);
            g.write_reg(UV, 256 | 256 << 16);
            g.write_reg(XYZ2, (64 * 16) | (64 * 16) << 16);
            p.check("magnified upper byte texture");
            let (planes, nat) = (p.gpu.read_planes(), p.gpu.read_back());
            let kk = (k * k) as usize;
            let mut split = 0;
            for y in 0..64 {
                for x in 0..64 {
                    let a = crate::gs::swizzle::addr_psmct32(0, 1, x, y);
                    let n = u32::from_le_bytes(nat[a * 4..a * 4 + 4].try_into().unwrap());
                    assert_eq!(planes[a * kk], n, "{psm:#x} at {k}x: sample 0 of {x},{y}");
                    split += (1..kk).any(|j| planes[a * kk + j] != planes[a * kk]) as u32;
                }
            }
            assert!(split > 3000, "{psm:#x} at {k}x: only {split} of 4096 pixels have a gradient inside");
        }
    }
}

/// Texture positions on and next to the borders of 1/16 texels, where the
/// rounding of the reference's binary64 steps tells the texel: 1:1 and
/// magnified mappings, one Q or a sloped one, either sign, any size.
/// Random texels under a bilinear filter show every 1/16 step.
#[test]
fn texture_positions_on_texel_borders_match_software() {
    for (seed, k) in [(1u64, 1u32), (2, 1), (3, 1), (4, 1), (5, 2), (6, 4), (7, 4)] {
        let Some(mut p) = Pair::new(seed, true) else { return };
        p.gpu.set_scale(k);
        p.exact();
        let mut r = Rng(seed * 7919);
        let g = &mut p.gs;
        g.write_reg(FRAME_1, 4 << 16);
        g.write_reg(ZBUF_1, 0xE0 | 1 << 32);
        g.write_reg(TEST_1, 1 << 16 | 1 << 17);
        g.write_reg(XYOFFSET_1, 1024 * 16 | (1024 * 16) << 32);
        g.write_reg(SCISSOR_1, 255 << 16 | 255 << 48);
        for step in 0..160 {
            let g = &mut p.gs;
            let (tw, th) = (r.range(3, 8) as u64, r.range(3, 8) as u64);
            g.write_reg(TEX0_1, 0x1000 | 4 << 14 | tw << 26 | th << 30 | 1 << 34 | 1 << 35);
            g.write_reg(TEX1_1, r.pick(&[1u64 | 1 << 5, 1 << 5 | 1 << 6, 1 | (0xFF8 << 32)]));
            let sprite = r.chance(40);
            let kind = if sprite { PRIM_SPRITE } else { PRIM_TRIANGLE };
            g.write_reg(PRIM, kind as u64 | 1 << 4);
            let q = r.pick(&[1.0f32, 1.0, 0.5, 4.0, 3.0, 0.1, 1.7e-5, 123.456]);
            let sloped = !sprite && r.chance(40);
            let size = r.pick(&[3, 40, 200, 700, 3000, 5000]);
            let (x0, y0) = (r.range(-600, 4000), r.range(-600, 4000));
            let (u0, v0) = (r.range(-3000, 4000), r.range(-3000, 4000));
            let whole = r.chance(60);
            let (x0, y0) = if whole { (x0 & !15, y0 & !15) } else { (x0, y0) };
            let (mu, mv) = (r.pick(&[1.0f32, -1.0, 0.5, 2.0, 0.0, 0.3, -7.0]), r.pick(&[1.0f32, 0.25, 3.0, 1.1]));
            for _ in 0..if sprite { 2 } else { 3 } {
                let (mut dx, mut dy) = (r.range(0, size), r.range(0, size));
                if whole { (dx, dy) = (dx & !15, dy & !15); }
                let q = if sloped { q * r.pick(&[1.0f32, 1.5, 0.7, 2.0, 5.3]) } else { q };
                let s = (u0 as f32 + dx as f32 * mu) / (16u32 << tw) as f32 * q;
                let t = (v0 as f32 + dy as f32 * mv) / (16u32 << th) as f32 * q;
                g.write_reg(RGBAQ, 0x8080_8080 | (q.to_bits() as u64) << 32);
                g.write_reg(ST, s.to_bits() as u64 | (t.to_bits() as u64) << 32);
                let at = |a: i32| (a + 1024 * 16) as u64;
                g.write_reg(XYZ2, at(x0 + dx) | at(y0 + dy) << 16);
            }
            if step % 4 == 3 {
                p.check(&format!("seed {seed} k {k} step {step}"));
            }
        }
    }
}

/// Gradients that end a hair below a whole number along an edge: colours and
/// depths one step apart, where a rounded quotient would be one too high.
#[test]
fn colours_and_depths_just_below_a_step_match_software() {
    for (seed, k) in [(1u64, 1u32), (2, 1), (3, 4)] {
        let Some(mut p) = Pair::new(seed, false) else { return };
        p.gpu.set_scale(k);
        p.exact();
        let mut r = Rng(seed * 104_729);
        for step in 0..100 {
            let g = &mut p.gs;
            g.write_reg(FRAME_1, 4 << 16);
            g.write_reg(ZBUF_1, 0x80);
            g.write_reg(TEST_1, 1 << 16 | 1 << 17);
            g.write_reg(SCISSOR_1, 255 << 16 | 255 << 48);
            for _ in 0..12 {
                g.write_reg(PRIM, PRIM_TRIANGLE as u64 | 1 << 3);
                let size = r.pick(&[200, 720, 900, 4000]);
                let (x0, y0) = (r.range(0, 4000 - size), r.range(0, 4000 - size));
                let (c, z) = (r.range(1, 255) as u64, r.next().max(1) << r.below(2));
                let low = r.below(3);
                for i in 0..3 {
                    let c = c - (i == low) as u64;
                    g.write_reg(RGBAQ, c * 0x0101_0101);
                    let (x, y) = (x0 + r.range(0, size), y0 + r.range(0, size));
                    let z = z.max(1) - (i == low) as u32;
                    g.write_reg(XYZ2, x as u64 | (y as u64) << 16 | (z as u64) << 32);
                }
            }
            if step % 4 == 3 {
                p.check(&format!("seed {seed} k {k} step {step}"));
            }
        }
    }
}

/// A line thinner than a native pixel stays one line in a picture made half
/// as large twice. The filter looks at two native texels each time: with one
/// sample of each the line would come out twice, side by side, or be lost.
#[test]
fn a_thin_line_stays_one_in_a_shrunk_picture() {
    for (k, canvas) in [(4u32, false), (8, false), (4, true), (8, true)] {
        let Some(mut p) = Pair::new(1, false) else { return };
        p.gpu.rasterize = canvas;
        p.gpu.set_scale(k);
        let g = &mut p.gs;
        g.write_reg(TEX1_1, 1 | 1 << 5);
        let sprite = |g: &mut Gs, page: u64, width: u64, side: u64, x: [u64; 2], shift: u64, uv: Option<u64>, color: u64| {
            g.write_reg(FRAME_1, page | width << 16);
            g.write_reg(XYOFFSET_1, shift * 0x1_0000_0001);
            g.write_reg(SCISSOR_1, (side - 1) << 16 | (side - 1) << 48);
            g.write_reg(PRIM, PRIM_SPRITE as u64 | u64::from(uv.is_some()) << 4 | 1 << 8);
            g.write_reg(RGBAQ, color | 0x8000_0000);
            g.write_reg(UV, 0);
            g.write_reg(XYZ2, x[0]);
            g.write_reg(UV, uv.unwrap_or(0) * 0x10001);
            g.write_reg(XYZ2, x[1] | side * 16 << 16);
        };
        sprite(g, 0, 2, 128, [0, 128 * 16], 0, None, 0);
        // Between two native samples: half a pixel wide.
        sprite(g, 0, 2, 128, [48 * 16 + 4, 48 * 16 + 12], 0, None, 0xFF_FFFF);
        g.write_reg(TEX0_1, 2 << 14 | 7 << 26 | 7 << 30 | 1 << 34 | 1 << 35);
        sprite(g, 32, 1, 64, [0, 64 * 16], 0, Some(128 * 16), 0x80_8080);
        g.write_reg(TEX0_1, 32 * 32 | 1 << 14 | 6 << 26 | 6 << 30 | 1 << 34 | 1 << 35);
        sprite(g, 40, 1, 32, [0, 32 * 16], 0, Some(64 * 16), 0x80_8080);
        p.check("a line shrunk twice");
        let planes = p.gpu.read_planes();
        let row: Vec<u32> = (0..32 * k).map(|x| {
            let a = 40 * 2048 + crate::gs::swizzle::addr_psmct32(0, 1, x / k, 8);
            planes[a * (k * k) as usize + (x % k) as usize] & 255
        }).collect();
        let seen: Vec<usize> = (0..row.len()).filter(|&i| row[i] > 8).collect();
        println!("k {k} canvas {canvas}: {:?}", &row[(9 * k) as usize..(14 * k) as usize]);
        assert!(!seen.is_empty() && seen.windows(2).all(|w| w[1] == w[0] + 1), "k {k}, canvas {canvas}: {seen:?}");
    }
}

/// A drawn picture made half as large twice, as effects do before they blur
/// it: each step takes the mean of 2 x 2 native pixels. At k x every sample
/// plane takes the same mean a little further on, so that an edge becomes an
/// even slope. Planes that keep single samples show up as stripes in whatever
/// is made of the small picture.
#[test]
fn shrunk_pictures_average_native_pixels_at_every_scale() {
    for (k, canvas) in [(2u32, false), (4, false), (2, true), (4, true)] {
        let Some(mut p) = Pair::new(1, false) else { return };
        p.gpu.rasterize = canvas;
        p.gpu.set_scale(k);
        let g = &mut p.gs;
        g.write_reg(TEX1_1, 1 | 1 << 5); // LCM, K = 0: magnify, MMAG linear
        let sprite = |g: &mut Gs, page: u64, width: u64, side: u64, from: u64, uv: Option<u64>, color: u64| {
            g.write_reg(FRAME_1, page | width << 16);
            g.write_reg(SCISSOR_1, (side - 1) << 16 | (side - 1) << 48);
            g.write_reg(PRIM, PRIM_SPRITE as u64 | u64::from(uv.is_some()) << 4 | 1 << 8);
            g.write_reg(RGBAQ, color | 0x8000_0000);
            g.write_reg(UV, 0);
            g.write_reg(XYZ2, from);
            g.write_reg(UV, uv.unwrap_or(0) * 0x10001);
            g.write_reg(XYZ2, side * 16 * 0x10001);
        };
        sprite(g, 0, 2, 128, 0, None, 0);
        sprite(g, 0, 2, 128, 48 * 16, None, 0xFF_FFFF);
        // 128 at page 0 to 64 at page 32 to 32 at page 40.
        g.write_reg(TEX0_1, 2 << 14 | 7 << 26 | 7 << 30 | 1 << 34 | 1 << 35);
        sprite(g, 32, 1, 64, 0, Some(128 * 16), 0x80_8080);
        g.write_reg(TEX0_1, 32 * 32 | 1 << 14 | 6 << 26 | 6 << 30 | 1 << 34 | 1 << 35);
        sprite(g, 40, 1, 32, 0, Some(64 * 16), 0x80_8080);
        p.check("shrunk twice");
        let planes = p.gpu.read_planes();
        let row = |page: usize, y: u32, n: u32| -> Vec<i32> { (0..n * k).map(|x| {
            let a = page * 2048 + crate::gs::swizzle::addr_psmct32(0, 1, x / k, y);
            (planes[a * (k * k) as usize + (x % k) as usize] & 255) as i32
        }).collect() };
        for (page, side, wide) in [(32, 64, 2), (40, 32, 4)] {
            let r = row(page, 8, side);
            println!("k {k} canvas {canvas} page {page}: {:?}", &r[(48 / wide - 2) as usize * k as usize..][..5 * k as usize]);
            let step = r.windows(2).map(|w| (w[1] - w[0]).abs()).max().unwrap_or(0);
            assert!(step <= 255 / wide.min(k as i32) + 3, "k {k}, canvas {canvas}: a step of {step} in a picture {wide} times smaller");
        }
    }
}
