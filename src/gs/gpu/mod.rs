//! The Graphics Synthesizer on the host GPU (wgpu compute), at 1x-8x
//! internal resolution.
//!
//! What it draws is the software renderer's work (raster.rs, pixel.rs,
//! tex.rs), integer for integer, per pixel in `draw.wgsl`: edge and fill
//! rules, interpolation (S / T / Q through an exact binary64 emulation,
//! `f64.wgsl`), texture fetch in every storage mode with CLUTs, wrap
//! modes, filtering and mipmaps, TFX, fog, alpha / destination alpha /
//! depth tests, blending, dithering, COLCLAMP, FBA and masks. Every
//! register is data in storage buffers; the kernel set is fixed (draw,
//! clut, upload, copy, expand + the output passes) and built once per
//! process (`warm_up`), never during a game. Compiled pipelines are kept
//! in a per-adapter cache so later processes on the same GPU skip that
//! rebuild.
//!
//! Memory. Local memory lives on the GPU at native size (`nat`, 4 MiB,
//! swizzled like `Gs::mem`): what the game can read back and what
//! savestates hold, always exactly the software result. Beside it, at
//! k > 1, `him` holds k*k sample planes of the whole local memory: plane
//! (sx, sy) is a GS memory whose pixels are sampled (sx, sy)/k of a pixel
//! further right / down. At scale, native readback usually comes from
//! plane zero. Native-only texture uploads stay compact until the first
//! scaled consumer. Copies run per plane and the PCRTC scans the planes.
//!
//! Ordering (record.rs): primitives in submission order; a batch of
//! primitives that share FRAME / ZBUF is binned into 8 x 8 tiles and one
//! workgroup per tile walks the tile's primitive list in order, one
//! thread per pixel (k*k at k x). Batches end where a primitive reads
//! what the batch wrote (frame buffer as texture) and the like; CLUT
//! loads, transfers and copies run between batches, or are hoisted
//! before a batch when no primitive of it can tell.
//!
//! Lazy presentation: `submit` and `present` encode and return; the
//! picture is collected with `ready` / `finish` / `take_picture` later.
//! Only `read_back` / `read_clut` (the EE reading GS memory, a savestate)
//! wait for the GPU.

mod alphas;
mod canvas;
mod columns;
pub mod present;
mod phase;
mod progress;
mod record;
mod surfaces;
#[cfg(test)]
mod canvas_tests;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use super::swizzle::{MEM_SIZE, PAGE4, PAGE8, PAGE16, PAGE16S, PAGE32};
use super::tex::ClutBuf;
use super::{Gs, GsEvent};
pub use present::{Crtc, Deinterlace, Pic, Post, PresentOpts};
use record::{Kernel, Recorder};

fn gpu_progress(args: std::fmt::Arguments<'_>) {
    eprintln!("{args}");
    let _ = std::io::stderr().flush();
}

fn block_on<F: std::future::Future>(f: F) -> F::Output {
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    let mut f = std::pin::pin!(f);
    loop {
        if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

const NATIVE_DRAW_SRC: &str = concat!(
    include_str!("swizzle.wgsl"),
    include_str!("native_math.wgsl"),
    include_str!("f64.wgsl"),
    include_str!("draw.wgsl")
);
const DRAW_SRC: &str = concat!(
    include_str!("integer_math.wgsl"),
    include_str!("swizzle.wgsl"),
    include_str!("f64.wgsl"),
    include_str!("draw.wgsl")
);
/// The scaled picture's own kernels: `draw.wgsl` with `scaled.wgsl` in place
/// of the parts it marks as exact.
fn scaled_src() -> String {
    let mut out = String::from(include_str!("swizzle.wgsl"));
    without(&mut out, include_str!("draw.wgsl"), &["exact"]);
    out + include_str!("scaled.wgsl")
}

/// `text` without the parts between `//<name` and `//>name`.
fn without(out: &mut String, text: &str, names: &[&str]) {
    let mut skip = 0u32;
    for line in text.lines() {
        let mark = |sign: &str| line.strip_prefix(sign).and_then(|name| names.iter().position(|n| *n == name));
        if let Some(i) = mark("//<") {
            skip |= 1 << i;
        } else if let Some(i) = mark("//>") {
            skip &= !(1 << i);
        } else if skip == 0 {
            out.push_str(line);
            out.push('\n');
        }
    }
}

/// The same functions for drawing on the canvas, where GS memory is only
/// read: the parts that write it are left out, and plain loads replace the
/// atomic ones, which no cache may answer.
fn canvas_src() -> String {
    let mut out = String::new();
    for text in [include_str!("draw.wgsl"), include_str!("scaled.wgsl")] {
        without(&mut out, text, &["exact", "writes"]);
    }
    let out = out
        .replace("read_write> nat: array<atomic<u32>>", "read> nat: array<u32>")
        .replace("read_write> him: array<atomic<u32>>", "read> him: array<u32>")
        .replace("read_write> cluts", "read> cluts")
        .replace("atomicLoad(&", "(")
        // A texture may lie in a sheet.
        .replacen("    if (place >> 31u) != 0u {", "    if TEX == 3u {\n        raw = leaf_raw(psm, x, y, j);\n    } else if (place >> 31u) != 0u {", 1);
    format!("enable dual_source_blending;\n{}{out}{}", include_str!("swizzle.wgsl"), include_str!("canvas.wgsl"))
}

/// The canvas for draws that read a dithered 16-bit picture (`F_DITHERED`): a
/// text of its own, so that the pipelines of all others stay what they are.
fn undithered_src() -> String {
    let read = "        raw = read_pixel(psm, bp, bw, x, y, j);\n";
    let out = canvas_src().replacen(read, &format!("{read}        if fb_is16(psm) {{
            return undithered(psm, bp, bw, raw, x * g_k + j % g_k, y * g_k + j / g_k, g_k) | (expand16(raw) & 0xFF000000u);
        }}\n"), 1);
    out + include_str!("dither.wgsl") + "fn plane_word(w: u32, j: u32) -> u32 { return ld(w, j); }\n"
}

const PRESENT_SRC: &str = concat!(include_str!("swizzle.wgsl"), include_str!("dither.wgsl"), include_str!("present.wgsl"));

/// Byte stride of one op's parameters (uniform dynamic offset).
const OP_STRIDE: u64 = 256;
const OP_BYTES: u64 = 64;
const PP_BYTES: u64 = 192;
const STORAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_DST)
    .union(wgpu::BufferUsages::COPY_SRC);

/// Device, queue, the kernels and the swizzle tables (one per process;
/// no emulated state lives here).
pub struct Core {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub name: String,
    error: Arc<Mutex<Option<String>>>,
    draw_bgl: wgpu::BindGroupLayout,
    present_bgl: wgpu::BindGroupLayout,
    #[cfg(test)]
    draw_layout: wgpu::PipelineLayout,
    #[cfg(test)]
    draw_module: wgpu::ShaderModule,
    surfaces: Option<surfaces::Programs>,
    canvas: Option<canvas::Programs>,
    /// The pipeline cache and where it is stored.
    kept: Option<(wgpu::PipelineCache, PathBuf)>,
    keeping: AtomicBool,
    triangles: Option<(wgpu::RenderPipeline, wgpu::TextureView)>,
    k_draw: wgpu::ComputePipeline,
    k_broad: wgpu::ComputePipeline,
    k_effect: wgpu::ComputePipeline,
    k_rect: wgpu::ComputePipeline,
    k_clut: wgpu::ComputePipeline,
    k_upload: wgpu::ComputePipeline,
    k_copy: wgpu::ComputePipeline,
    k_expand: wgpu::ComputePipeline,
    k_reduce: wgpu::ComputePipeline,
    k_fork: wgpu::ComputePipeline,
    /// Rectangles, draw, broad and effect for the sample planes.
    scaled: [wgpu::ComputePipeline; 4],
    k_pcrtc: wgpu::ComputePipeline,
    k_deint: wgpu::ComputePipeline,
    k_resample: wgpu::ComputePipeline,
    k_post: wgpu::ComputePipeline,
    tabs: wgpu::Buffer,
    pub pipeline_time: std::time::Duration,
}

static CORE: OnceLock<Result<Arc<Core>, String>> = OnceLock::new();
static CACHE_DIR: Mutex<Option<std::path::PathBuf>> = Mutex::new(None);
static WARMING: AtomicBool = AtomicBool::new(false);

/// Override the directory that keeps compiled kernels between runs (a
/// `wgpu::PipelineCache` where the backend has one). `None` restores the
/// default user cache. Call before `warm_up`.
pub fn set_gpu_cache_dir(dir: Option<PathBuf>) {
    *CACHE_DIR.lock().unwrap_or_else(|p| p.into_inner()) = dir;
}

/// `$AES_PS2_GPU_CACHE`, else `$XDG_CACHE_HOME/aruanps2/gs`, else
/// `$HOME/.cache/aruanps2/gs`.
fn default_gpu_cache_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("AES_PS2_GPU_CACHE") {
        return Some(PathBuf::from(dir));
    }
    if let Some(dir) = std::env::var_os("XDG_CACHE_HOME") {
        return Some(PathBuf::from(dir).join("aruanps2").join("gs"));
    }
    std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache").join("aruanps2").join("gs"))
}

fn gpu_cache_dir() -> Option<PathBuf> {
    CACHE_DIR
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone()
        .or_else(default_gpu_cache_dir)
}

fn cache_token(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
            out.push(c);
        } else if !out.ends_with('_') {
            out.push('_');
        }
        if out.len() >= 48 {
            break;
        }
    }
    if out.is_empty() {
        "unknown".into()
    } else {
        out
    }
}

fn pipeline_cache_name(info: &wgpu::AdapterInfo, native_math: bool, hardware: bool) -> String {
    format!(
        "gs-{:?}-{:04x}-{:04x}-{}-{}-{}.bin",
        info.backend,
        info.vendor,
        info.device,
        cache_token(&info.driver),
        if native_math { "native" } else { "integer" },
        if hardware { "hardware" } else { "compute" },
    )
}

/// wgpu's Vulkan cache header stores vendor/device in `adapter_key`.
/// Device mismatch is a validation error even with `fallback`, so a
/// foreign file is treated as ignored rather than passed through.
fn cache_matches_adapter(data: &[u8], info: &wgpu::AdapterInfo) -> bool {
    if data.len() < 32 || &data[..8] != b"WGPUPLCH" {
        return false;
    }
    if data[16] != info.backend as u8 {
        return false;
    }
    if info.backend != wgpu::Backend::Vulkan {
        return true;
    }
    let vendor = u32::from_be_bytes(data[20..24].try_into().unwrap());
    let device = u32::from_be_bytes(data[24..28].try_into().unwrap());
    vendor == info.vendor && device == info.device
}

struct CacheLock(File);

impl CacheLock {
    fn acquire(path: &Path) -> Option<Self> {
        let lock_path = path.with_extension("lock");
        if let Some(dir) = lock_path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&lock_path)
            .ok()?;
        file.lock().ok()?;
        Some(Self(file))
    }
}

impl Drop for CacheLock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

fn load_pipeline_cache(path: &Path, info: &wgpu::AdapterInfo) -> Option<Vec<u8>> {
    let _lock = CacheLock::acquire(path);
    match std::fs::read(path) {
        Ok(data) if data.is_empty() => {
            gpu_progress(format_args!("gpu: pipeline cache ignored ({})", path.display()));
            None
        }
        Ok(data) if cache_matches_adapter(&data, info) => {
            gpu_progress(format_args!(
                "gpu: pipeline cache loaded {} bytes ({})",
                data.len(),
                path.display()
            ));
            Some(data)
        }
        Ok(_) => {
            gpu_progress(format_args!("gpu: pipeline cache ignored ({})", path.display()));
            None
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            gpu_progress(format_args!("gpu: pipeline cache empty ({})", path.display()));
            None
        }
        Err(_) => {
            gpu_progress(format_args!("gpu: pipeline cache ignored ({})", path.display()));
            None
        }
    }
}

fn store_pipeline_cache(path: &Path, data: &[u8]) {
    let _lock = CacheLock::acquire(path);
    if std::fs::read(path).is_ok_and(|old| old == data) { return; }
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let tmp = path.with_file_name(format!(
        "{}.{}.tmp",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("gs-cache.bin"),
        std::process::id()
    ));
    let wrote = std::fs::write(&tmp, data).is_ok()
        && (std::fs::rename(&tmp, path).is_ok() || {
            let _ = std::fs::remove_file(path);
            std::fs::rename(&tmp, path).is_ok()
        });
    if !wrote {
        let _ = std::fs::remove_file(&tmp);
        return;
    }
    gpu_progress(format_args!(
        "gpu: pipeline cache stored {} bytes ({})",
        data.len(),
        path.display()
    ));
}

/// Opens the GPU and builds every kernel now (a background thread at
/// start-up is the place); returns the adapter name.
pub fn warm_up() -> Result<String, String> {
    WARMING.store(true, Ordering::Release);
    let r = core().map(|c| c.name.clone());
    WARMING.store(false, Ordering::Release);
    r
}

/// Runs `warm_up` on a thread of its own. `warming()` is true from the
/// moment this returns until the device and kernels exist (or failed),
/// so a caller that checks `warming` first never blocks on the build.
pub fn warm_up_thread() -> std::thread::JoinHandle<Result<String, String>> {
    WARMING.store(true, Ordering::Release);
    std::thread::Builder::new()
        .name("aruanps2-gs-warm-up".into())
        .spawn(warm_up)
        .expect("spawn the GS warm-up thread")
}

/// A `warm_up` is opening the device right now (`GsGpu::open` would wait
/// for it; draw in software meanwhile).
pub fn warming() -> bool {
    CORE.get().is_none() && WARMING.load(Ordering::Acquire)
}

/// How far a `warm_up` is with the shaders, 0 to 1: a first start compiles
/// them all, which takes a while. `None` when there is none under way.
pub fn warm_up_progress() -> Option<f32> {
    if warming() { progress::part() } else { None }
}

/// The software renderer is forced by `AES_PS2_RENDERER=software`.
pub fn forced_software() -> bool {
    std::env::var("AES_PS2_RENDERER").is_ok_and(|v| v.eq_ignore_ascii_case("software"))
}

fn core() -> Result<Arc<Core>, String> {
    CORE.get_or_init(|| Core::new().map(Arc::new).inspect(Core::finish_pipelines)).clone()
}

/// Creates a window surface for the same device used by the GS renderer.
pub fn create_window_surface<W: wgpu::DisplayAndWindowHandle + 'static>(
    window: Arc<W>,
) -> Result<wgpu::Surface<'static>, String> {
    let core = core()?;
    core.instance.create_surface(window).map_err(|e| format!("GPU window surface: {e}"))
}

/// Handles for the consumer of a leased scanout. Never creates a second
/// device, so the copy is ordered on the GS submission queue.
pub fn output_device() -> Option<(wgpu::Device,wgpu::Queue)> {
    let c=CORE.get()?.as_ref().ok()?;
    Some((c.device.clone(),c.queue.clone()))
}

fn swizzle_tables() -> Vec<u32> {
    let mut t = Vec::with_capacity(34816);
    for tab in [
        &PAGE32[..],
        &PAGE16[..],
        &PAGE16S[..],
        &PAGE8[..],
        &PAGE4[..],
    ] {
        t.extend(tab.iter().map(|&v| v as u32));
    }
    t
}

fn bytes(v: &[u32]) -> &[u8] {
    // SAFETY: u32 has no padding; the slice covers exactly its bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

impl Core {
    fn new() -> Result<Core, String> {
        let inst =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| format!("no GPU adapter: {e}"))?;
        let info = adapter.get_info();
        gpu_progress(format_args!("gpu: adapter {} ({:?})", info.name, info.backend));
        if info.device_type == wgpu::DeviceType::Cpu
            && std::env::var_os("AES_PS2_GPU_ALLOW_CPU").is_none()
        {
            return Err(format!("only a software adapter ({})", info.name));
        }
        if !adapter.features().contains(wgpu::Features::SHADER_INT64) {
            return Err(format!("{}: no 64-bit integers in shaders", info.name));
        }
        let limits = adapter.limits();
        let mut want = wgpu::Limits::default();
        want.max_storage_buffer_binding_size = limits.max_storage_buffer_binding_size.min(1 << 30);
        want.max_buffer_size = limits.max_buffer_size.min(1 << 30);
        if want.max_storage_buffer_binding_size < (64 << 20) {
            return Err("the GPU binds less than 64 MiB per storage buffer".into());
        }
        let cache_dir = gpu_cache_dir();
        let mut feats = wgpu::Features::SHADER_INT64;
        let native_math = info.backend == wgpu::Backend::Vulkan
            && adapter.features().contains(wgpu::Features::SHADER_F64)
            && std::env::var_os("ARUANPS2_INTEGER_GS").is_none();
        let hardware = adapter.get_downlevel_capabilities().flags.contains(wgpu::DownlevelFlags::FRAGMENT_WRITABLE_STORAGE)
            && std::env::var_os("AES_PS2_COMPUTE_ONLY").is_none();
        if native_math { feats |= wgpu::Features::SHADER_F64; }
        let rasterizer = hardware && adapter.features().contains(canvas::Programs::features())
            && limits.max_texture_dimension_2d >= 8192 && std::env::var_os("ARUANPS2_NO_CANVAS").is_none();
        if rasterizer { feats |= canvas::Programs::features(); }
        if cache_dir.is_some() && adapter.features().contains(wgpu::Features::PIPELINE_CACHE) {
            feats |= wgpu::Features::PIPELINE_CACHE;
        }
        #[cfg(windows)]
        if info.backend==wgpu::Backend::Vulkan {
            feats |= adapter.features() & wgpu::Features::VULKAN_EXTERNAL_MEMORY_WIN32;
        }
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("ps2 gs"),
            required_features: feats,
            required_limits: want,
            ..Default::default()
        }))
        .map_err(|e| format!("GPU device: {e}"))?;
        gpu_progress(format_args!("gpu: device ready"));
        let error: Arc<Mutex<Option<String>>> = Arc::default();
        let e2 = error.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            let mut g = e2.lock().unwrap_or_else(|p| p.into_inner());
            if g.is_none() {
                let s = format!("{e}");
                *g = Some(s.chars().take(2000).collect());
            }
        }));
        let t0 = std::time::Instant::now();
        let cache_path = cache_dir
            .as_ref()
            .map(|d| d.join(pipeline_cache_name(&info, native_math, hardware)));
        let cache = if feats.contains(wgpu::Features::PIPELINE_CACHE) {
            let data = cache_path.as_ref().and_then(|p| load_pipeline_cache(p, &info));
            // SAFETY: the data was written by `get_data` of a cache for the
            // same adapter; mismatched files are dropped above, and
            // `fallback` ignores a stale driver blob.
            Some(unsafe {
                device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                    label: Some("ps2 gs"),
                    data: data.as_deref(),
                    fallback: true,
                })
            })
        } else {
            None
        };
        let fragment = if hardware { wgpu::ShaderStages::FRAGMENT } else { wgpu::ShaderStages::empty() };
        let vertex = if hardware { wgpu::ShaderStages::VERTEX } else { wgpu::ShaderStages::empty() };
        let storage = |b: u32, ro: bool| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE | fragment | if ro && b == 3 { vertex } else { wgpu::ShaderStages::empty() },
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: ro },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let uniform = |b: u32, size: u64| wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::COMPUTE | fragment | vertex,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(size),
            },
            count: None,
        };
        let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gs draw"),
            entries: &[
                storage(0, false),
                storage(1, false),
                storage(2, true),
                storage(3, true),
                storage(4, true),
                storage(5, true),
                storage(6, false),
                uniform(7, OP_BYTES),
                storage(8, true),
            ],
        });
        let present_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gs present"),
            entries: &[
                storage(0, true),
                storage(1, true),
                storage(2, true),
                storage(3, true),
                storage(4, false),
                storage(5, false),
                uniform(6, PP_BYTES),
            ],
        });
        let draw_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gs draw"),
            bind_group_layouts: &[Some(&draw_bgl)],
            immediate_size: 0,
        });
        let present_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gs present"),
            bind_group_layouts: &[Some(&present_bgl)],
            immediate_size: 0,
        });
        let draw_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gs draw"),
            source: wgpu::ShaderSource::Wgsl((if native_math { NATIVE_DRAW_SRC } else { DRAW_SRC }).into()),
        });
        let scaled_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gs scaled"),
            source: wgpu::ShaderSource::Wgsl((scaled_src() + "\n" + include_str!("surfaces.wgsl") + "\n" + include_str!("settle.wgsl")).into()),
        });
        let present_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gs present"),
            source: wgpu::ShaderSource::Wgsl(PRESENT_SRC.into()),
        });
        let make = |layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, e: &str| {
            gpu_progress(format_args!("gpu: kernel {e}"));
            let started = Instant::now();
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(e),
                layout: Some(layout),
                module,
                entry_point: Some(e),
                compilation_options: Default::default(),
                cache: cache.as_ref(),
            });
            gpu_progress(format_args!(
                "gpu: kernel {e} {:.1}s",
                started.elapsed().as_secs_f32()
            ));
            pipeline
        };
        let triangles = || hardware.then(|| {
            gpu_progress(format_args!("gpu: kernel triangles"));
            let started = Instant::now();
            let format = wgpu::TextureFormat::R8Unorm;
            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("GS independent triangles"), layout: Some(&draw_layout),
                vertex: wgpu::VertexState {
                    module: &draw_module, entry_point: Some("triangle_vertex"),
                    buffers: &[], compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &draw_module, entry_point: Some("triangle_fragment"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format, blend: None, write_mask: wgpu::ColorWrites::empty(),
                    })], compilation_options: Default::default(),
                }),
                primitive: Default::default(), multisample: Default::default(),
                depth_stencil: None, multiview_mask: None, cache: cache.as_ref(),
            });
            // The GS writes swizzled storage directly. Only the extent
            // of this discarded target matters to the rasterizer.
            let view = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("GS coverage"), size: wgpu::Extent3d { width: 2048, height: 2048, depth_or_array_layers: 1 },
                mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
                format, usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[],
            }).create_view(&Default::default());
            gpu_progress(format_args!(
                "gpu: kernel triangles {:.1}s",
                started.elapsed().as_secs_f32()
            ));
            (pipeline, view)
        });
        // The driver compiles a kernel on the thread that asks for it, and
        // the drawing kernels take seconds each: ask from one thread each.
        gpu_progress(format_args!(
            "gpu: compiling kernels ({}, {}); first launch can take a while",
            if native_math { "native math" } else { "integer math" },
            if hardware { "hardware triangles" } else { "compute only" },
        ));
        let (draw, present) = ((&draw_layout, &draw_module), (&present_layout, &present_module));
        let fine = (&draw_layout, &scaled_module);
        // With roughly the seconds each of them takes.
        let kernels = [
            (fine, "rectangles", 1.5), (fine, "draw", 4.5), (fine, "broad", 4.5), (fine, "effect", 4.5),
            (draw, "rectangles", 2.0), (draw, "draw", 9.5), (draw, "broad", 9.0), (draw, "effect", 9.5),
            (draw, "clut", 0.1), (draw, "upload", 0.1), (draw, "copy", 0.3), (draw, "expand", 0.1), (draw, "reduce", 0.1), (draw, "fork", 0.1),
            (present, "pcrtc", 0.2), (present, "deint", 0.1), (present, "resample", 0.1), (present, "post", 0.1),
        ];
        progress::expect(kernels.iter().map(|k| k.2).sum::<f32>() + if hardware { 3.0 + 9.5 } else { 0.0 }
            + if rasterizer { canvas::Programs::weight() } else { 0.0 });
        let (surfaces, canvas, triangles, [s0, s1, s2, s3, k_rect, k_draw, k_broad, k_effect, k_clut, k_upload, k_copy, k_expand, k_reduce, k_fork,
            k_pcrtc, k_deint, k_resample, k_post]) = std::thread::scope(|s| {
            let programs = s.spawn(|| hardware.then(|| progress::make(3.0, || surfaces::Programs::new(&device,&draw_bgl,&draw_layout,&scaled_module,cache.as_ref()))));
            let canvas = s.spawn(|| rasterizer.then(|| canvas::Programs::new(&device, &draw_bgl, &scaled_module, canvas_src(), cache.clone())));
            let triangles = s.spawn(|| progress::make(9.5, triangles));
            let make = &make;
            let kernels = kernels.map(|((layout, module), e, weight)| s.spawn(move || progress::make(weight, || make(layout, module, e))));
            let join = "a GPU kernel thread panicked";
            (programs.join().expect(join), canvas.join().expect(join), triangles.join().expect(join), kernels.map(|k| k.join().expect(join)))
        });
        let tabs_data = swizzle_tables();
        let tabs = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gs swizzle tables"),
            size: tabs_data.len() as u64 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&tabs, 0, bytes(&tabs_data));
        queue.submit([]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        gpu_progress(format_args!(
            "gpu: kernels compiled in {:.1}s",
            t0.elapsed().as_secs_f32()
        ));
        let kept = cache.zip(cache_path);
        if let Some((c, p)) = &kept
            && let Some(data) = c.get_data()
        {
            store_pipeline_cache(p, &data);
        }
        if let Some(c) = &canvas { c.made.store(0, Ordering::Relaxed); }
        if let Some(e) = error.lock().unwrap_or_else(|p| p.into_inner()).clone() {
            return Err(format!("GPU kernels: {e}"));
        }
        Ok(Core {
            instance: inst,
            adapter,
            device,
            queue,
            name: format!("{} ({:?})", info.name, info.backend),
            error,
            draw_bgl,
            present_bgl,
            #[cfg(test)]
            draw_layout,
            #[cfg(test)]
            draw_module,
            triangles,
            surfaces,
            canvas,
            k_draw,
            k_broad,
            k_effect,
            k_rect,
            k_clut,
            k_upload,
            k_copy,
            k_expand,
            k_reduce,
            k_fork,
            scaled: [s0, s1, s2, s3],
            k_pcrtc,
            k_deint,
            k_resample,
            k_post,
            tabs,
            kept,
            keeping: AtomicBool::new(false),
            pipeline_time: t0.elapsed(),
        })
    }

    /// Makes the pipelines the start did not wait for on a thread of its own.
    fn finish_pipelines(self: &Arc<Self>) {
        if self.canvas.is_none() { return; }
        let core = self.clone();
        // Without the thread they are made when they are first asked for.
        let _ = std::thread::Builder::new().name("aruanps2-gs-pipelines".into()).spawn(move || {
            if let Some(c) = &core.canvas { c.rest(); }
            core.keep_pipelines();
        });
    }

    /// Pipelines made while a game runs are there for the next start as well:
    /// stores the cache again, some seconds after the last of them.
    fn keep_pipelines(self: &Arc<Self>) {
        let made = |c: &Core| c.canvas.as_ref().map_or(0, |c| c.made.load(Ordering::Relaxed));
        if made(self) == 0 || self.kept.is_none() || self.keeping.swap(true, Ordering::AcqRel) { return; }
        let core = self.clone();
        std::thread::spawn(move || {
            loop {
                let n = made(&core);
                std::thread::sleep(std::time::Duration::from_secs(4));
                if made(&core) == n { break; }
            }
            if let Some(c) = &core.canvas { c.made.store(0, Ordering::Relaxed); }
            if let Some((c, p)) = &core.kept && let Some(data) = c.get_data() { store_pipeline_cache(p, &data); }
            core.keeping.store(false, Ordering::Release);
        });
    }

    fn failed(&self) -> Option<String> {
        self.error.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }
}

/// A buffer that lives across submits and only grows.
struct Slot {
    buf: wgpu::Buffer,
    cap: u64,
}

/// Makes sure `slot` holds at least `need` bytes; true when it was
/// (re)created (bind groups must be rebuilt).
fn ensure(
    dev: &wgpu::Device,
    slot: &mut Option<Slot>,
    need: u64,
    usage: wgpu::BufferUsages,
    label: &str,
) -> bool {
    let need = need.max(256).next_multiple_of(256);
    if slot.as_ref().is_some_and(|s| s.cap >= need) {
        return false;
    }
    // A scaled snapshot fits wherever its source fits, but rounding
    // up the allocation could exceed a non-power-of-two binding limit.
    let rounded = need.next_power_of_two();
    let limits = dev.limits();
    let cap = if rounded > limits.max_buffer_size.min(limits.max_storage_buffer_binding_size as u64) {
        need
    } else {
        rounded
    };
    *slot = Some(Slot {
        buf: dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: cap,
            usage,
            mapped_at_creation: false,
        }),
        cap,
    });
    true
}

fn buf(s: &Option<Slot>) -> &wgpu::Buffer {
    &s.as_ref().expect("gs gpu buffer").buf
}

/// A presented picture: 0x00RRGGBB, `w` x `h` (k x the native size).
#[derive(Clone, Debug)]
pub struct Picture {
    pub texture: Option<Arc<wgpu::Texture>>,
    pub pixels: Arc<Vec<u32>>,
    pub w: usize,
    pub h: usize,
    pub k: u32,
    /// `PresentOpts::tag` of its field.
    pub tag: u64,
}

// Keep at most one spare scanout allocation. A frame still referenced
// by the frontend is never reclaimed. Only the pixel Vec is recycled,
// preserving unique Arc identities for frame-change detection.
static SCANOUT: Mutex<Vec<u32>> = Mutex::new(Vec::new());
pub(crate) fn recycle_scanout(pixels: Arc<Vec<u32>>) {
    if let Ok(v)=Arc::try_unwrap(pixels)
        && v.capacity() <= 16*1024*1024
        && let Ok(mut spare)=SCANOUT.try_lock()
        && v.capacity() >= spare.capacity() {
        *spare=v;
    }
}

struct Pending {
    texture: Option<Arc<wgpu::Texture>>,
    submission: wgpu::SubmissionIndex,
    buf: wgpu::Buffer,
    w: usize,
    h: usize,
    k: u32,
    tag: u64,
    mapped: Arc<AtomicBool>,
}

const DIRECT_OUTPUT_SRC: &str = r#"
struct Dims { image_w: u32, image_h: u32, surface_w: u32, surface_h: u32, srgb: u32 };
@group(0) @binding(0) var<storage, read> pixels: array<u32>;
@group(0) @binding(1) var<uniform> dims: Dims;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(p[i], 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let x = min(u32(pos.x * f32(dims.image_w) / f32(dims.surface_w)), dims.image_w - 1u);
    let y = min(u32(pos.y * f32(dims.image_h) / f32(dims.surface_h)), dims.image_h - 1u);
    let c = pixels[y * dims.image_w + x];
    let rgb = vec3<f32>(f32((c >> 16u) & 255u), f32((c >> 8u) & 255u), f32(c & 255u)) / 255.0;
    if dims.srgb != 0u {
        let linear = select(rgb / 12.92, pow((rgb + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4)), rgb > vec3<f32>(0.04045));
        return vec4<f32>(linear, 1.0);
    }
    return vec4<f32>(rgb, 1.0);
}
"#;

struct DirectOutput {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::RenderPipeline,
    dims: wgpu::Buffer,
    surface_srgb: bool,
}

impl DirectOutput {
    fn new(core: &Core, surface: wgpu::Surface<'static>, width: u32, height: u32) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err("GPU window surface has zero size".into());
        }
        let caps = surface.get_capabilities(&core.adapter);
        let Some(mut config) = surface.get_default_config(&core.adapter, width, height) else {
            return Err("GPU adapter cannot present to this window".into());
        };
        config.present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Immediate) {
            wgpu::PresentMode::Immediate
        } else if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else {
            wgpu::PresentMode::Fifo
        };
        surface.configure(&core.device, &config);
        let layout = core.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("GS direct output"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let shader = core.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("GS direct output"), source: wgpu::ShaderSource::Wgsl(DIRECT_OUTPUT_SRC.into()),
        });
        let pipeline_layout = core.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("GS direct output"), bind_group_layouts: &[Some(&layout)], immediate_size: 0,
        });
        let pipeline = core.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("GS direct output"), layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), targets: &[Some(wgpu::ColorTargetState { format: config.format, blend: None, write_mask: wgpu::ColorWrites::ALL })], compilation_options: Default::default() }),
            primitive: Default::default(), depth_stencil: None, multisample: Default::default(), multiview_mask: None, cache: None,
        });
        let dims = core.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GS direct output dimensions"), size: 20,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let surface_srgb = config.format.is_srgb();
        Ok(Self { surface, config, layout, pipeline, dims, surface_srgb })
    }

    fn resize(&mut self, core: &Core, width: u32, height: u32) {
        if width == 0 || height == 0 || (width, height) == (self.config.width, self.config.height) { return; }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&core.device, &self.config);
    }

    fn encode(&self, core: &Core, enc: &mut wgpu::CommandEncoder, pixels: &wgpu::Buffer, w: u32, h: u32) -> Result<Option<wgpu::SurfaceTexture>, String> {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => return Ok(None),
            other => return Err(format!("GPU window surface: {other:?}")),
        };
        core.queue.write_buffer(&self.dims, 0, &bytemuck_dims(w, h, self.config.width, self.config.height, self.surface_srgb));
        let bind = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("GS direct output"), layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pixels.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.dims.as_entire_binding() },
            ],
        });
        let view = frame.texture.create_view(&Default::default());
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("GS direct output"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..3, 0..1);
        drop(pass);
        Ok(Some(frame))
    }
}

fn bytemuck_dims(iw: u32, ih: u32, sw: u32, sh: u32, srgb: bool) -> [u8; 20] {
    let mut bytes = [0; 20];
    for (i, value) in [iw, ih, sw, sh, u32::from(srgb)].into_iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    bytes
}

/// One machine's GS on the GPU.
pub struct GsGpu {
    pub(crate) measure_waits: bool,
    readback_poll_ns: AtomicU64,
    scanout_poll_ns: u64,

    core: Arc<Core>,
    k: u32,
    /// Native memory is behind the sample planes.
    stale: bool,
    nat: wgpu::Buffer,
    him: wgpu::Buffer,
    feedback: Option<Slot>,
    prims: Option<Slot>,
    ctxs: Option<Slot>,
    stream: Option<Slot>,
    cluts: Option<Slot>,
    params: Option<Slot>,
    bind: Option<wgpu::BindGroup>,
    /// The same buffers, read only, for drawing on the canvas, and its
    /// textures.
    canvas_bind: Option<wgpu::BindGroup>,
    sheets: canvas::Textures,
    rec: Recorder,
    targets: Option<surfaces::Targets>,
    layer_epoch: u32,
    layers: bool,
    /// Draw on the canvas what it can draw. Off, the kernels do it all.
    rasterize: bool,
    op_words: Vec<u8>,
    // Presentation.
    pics: [Option<Slot>; 2],
    prev: Option<Slot>,
    prev_dims: (usize, usize),
    field_history: Option<(usize, usize, bool)>,
    pparams: Option<Slot>,
    pbind: Option<[wgpu::BindGroup; 2]>,
    pending: VecDeque<Pending>,
    outputs: Vec<Arc<wgpu::Texture>>,
    spare: Vec<(wgpu::Buffer, u64)>,
    direct_output: Option<DirectOutput>,
    rb_native: wgpu::Buffer,
    rb_clut: wgpu::Buffer,
    clut_tmp: wgpu::Buffer,
    /// Statistics of the last submit: batches, primitives, ops.
    pub stats: (u32, u32, u32),
}

fn supported_scale(request: u32, limit: u64) -> u32 {
    // All kÂ² sample planes share one binding. 8x needs 256 MiB.
    let mut k = request.clamp(1, 8);
    while k > 1 && him_size(k) > limit {
        k -= 1;
    }
    k
}

#[test]
fn scale_obeys_the_sample_plane_binding_limit() {
    assert_eq!(supported_scale(8, 64 << 20), 4);
    assert_eq!(supported_scale(8, 128 << 20), 5);
    assert_eq!(supported_scale(8, 256 << 20), 8);
    assert_eq!(supported_scale(7, 256 << 20), 7);
}

fn him_size(k: u32) -> u64 {
    if k > 1 {
        MEM_SIZE as u64 * (k * k) as u64
    } else {
        256
    }
}

impl GsGpu {
    /// The GPU renderer, or why there is none.
    pub fn open() -> Result<GsGpu, String> {
        if forced_software() {
            return Err("software renderer forced (AES_PS2_RENDERER=software)".into());
        }
        let core = core()?;
        let dev = &core.device;
        let mk = |size: u64, usage: wgpu::BufferUsages, label: &str| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let nat = mk(MEM_SIZE as u64 * (record::NAMES as u64 + 1), STORAGE, "gs local memory");
        let him = mk(him_size(1), STORAGE, "gs sample planes");
        let rb = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
        let rb_native = mk(MEM_SIZE as u64, rb, "gs read back");
        let rb_clut = mk(2048, rb, "gs clut read back");
        let clut_tmp = mk(2048, STORAGE, "gs clut carry");
        let mut g = GsGpu {
            core: core.clone(),
            measure_waits: false,
            readback_poll_ns: AtomicU64::new(0),
            scanout_poll_ns: 0,
            k: 1,
            stale: false,
            nat,
            him,
            feedback: None,
            prims: None,
            ctxs: None,
            stream: None,
            cluts: None,
            params: None,
            bind: None,
            canvas_bind: None,
            sheets: Default::default(),
            rec: Recorder::new(),
            targets: None,
            layer_epoch: 0,
            layers: std::env::var_os("ARUANPS2_NO_LAYERS").is_none(),
            rasterize: true,
            op_words: Vec::new(),
            pics: [None, None],
            prev: None,
            prev_dims: (0, 0),
            field_history: None,
            pparams: None,
            pbind: None,
            pending: VecDeque::new(),
            outputs: Vec::new(),
            spare: Vec::new(),
            direct_output: None,
            rb_native,
            rb_clut,
            clut_tmp,
            stats: (0, 0, 0),
        };
        ensure(dev, &mut g.feedback, 256, STORAGE, "gs feedback");
        ensure(dev, &mut g.cluts, 2048, STORAGE, "gs cluts");
        // Power-on: memory and CLUT zero (buffers are zeroed on creation).
        Ok(g)
    }

    /// Enable direct presentation to a window surface. The normal path
    /// still produces CPU pixels for headless callers.
    pub fn set_direct_surface(
        &mut self,
        surface: wgpu::Surface<'static>,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        self.direct_output = Some(DirectOutput::new(&self.core, surface, width, height)?);
        Ok(())
    }

    pub fn direct_surface(&self) -> bool {
        self.direct_output.is_some()
    }

    pub fn resize_direct_surface(&mut self, width: u32, height: u32) {
        if let Some(output) = &mut self.direct_output {
            output.resize(&self.core, width, height);
        }
    }

    pub fn name(&self) -> &str {
        &self.core.name
    }

    /// The device error that disabled the renderer, if any.
    pub fn error(&self) -> Option<String> {
        self.core.failed()
    }

    pub fn set_smooth_textures(&mut self, enabled: bool) {
        self.rec.smooth_textures = enabled;
    }

    pub fn scale(&self) -> u32 {
        self.k
    }

    /// Internal resolution 1..=8, live between frames. The sample planes
    /// start over from native memory (upscaled detail returns as the
    /// game redraws).
    pub fn set_scale(&mut self, k: u32) {
        let limits = self.core.device.limits();
        let k = supported_scale(k, limits.max_buffer_size.min(limits.max_storage_buffer_binding_size as u64));
        if k == self.k {
            return;
        }
        self.reduce();
        self.k = k;
        self.him = self.core.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gs sample planes"),
            size: him_size(k),
            usage: STORAGE,
            mapped_at_creation: false,
        });
        self.bind = None;
        self.pbind = None;
        self.expand();
    }

    fn promote(&mut self, pages: record::Pages) {
        let ops = self.rec.promote(pages);
        if !ops.is_empty() { self.run_ops(&ops); }
    }

    /// The sample planes of `pages` as the game would see them.
    fn show(&mut self, pages: record::Pages) {
        self.promote(pages);
        let ops = self.rec.show(&pages);
        if !ops.is_empty() { self.run_ops(&ops); }
    }

    /// Brings native memory up to date after draws at k x.
    fn reduce(&mut self) {
        self.settle(None);
        if !std::mem::take(&mut self.stale) { return; }
        self.show(record::Pages::full());
        self.rec.reduced();
        let mut p = [0u32; 16];
        p[15] = self.k * self.k;
        self.run_ops(&[(Kernel::Reduce, p, (1 << 20) / 64)]);
    }

    /// Native memory into every sample plane.
    fn expand(&mut self) {
        self.rec.forget_hi();
        if self.k == 1 {
            return;
        }
        let mut p = [0u32; 16];
        p[15] = self.k * self.k;
        self.run_ops(&[(Kernel::Expand, p, (1 << 20) / 64)]);
    }

    /// Replace local memory and the CLUT (power-on, state load): also
    /// takes over a host transfer in progress in `gs`.
    pub fn upload_all(&mut self, gs: &Gs) {
        let q = self.core.queue.clone();
        self.stale = false;
        q.write_buffer(&self.nat, 0, &gs.mem);
        let cl: Vec<u32> = gs.clut.iter().map(|&v| v as u32).collect();
        q.write_buffer(buf(&self.cluts), 0, bytes(&cl));
        self.field_history = None;
        self.prev_dims = (0, 0);
        self.rec.reset_from(gs);
        self.expand();
        if self.k == 1 {
            q.submit([]);
        }
    }

    fn rebind(&mut self) {
        let dev = &self.core.device;
        fn entry(b: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding: b,
                resource: buf.as_entire_binding(),
            }
        }
        let e = entry;
        let bind = |layout: &wgpu::BindGroupLayout| dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gs draw"),
            layout,
            entries: &[
                e(0, &self.nat),
                e(1, &self.him),
                e(2, &self.core.tabs),
                e(3, buf(&self.prims)),
                e(4, buf(&self.ctxs)),
                e(5, buf(&self.stream)),
                e(6, buf(&self.cluts)),
                e(8, buf(&self.feedback)),
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: buf(&self.params),
                        offset: 0,
                        size: wgpu::BufferSize::new(OP_BYTES),
                    }),
                },
            ],
        });
        self.bind = Some(bind(&self.core.draw_bgl));
        self.canvas_bind = self.core.canvas.as_ref().map(|c| bind(&c.layout));
    }

    /// Pages of the canvas back into the sample planes, for somebody who
    /// needs them between two submissions (`None`: all).
    fn settle(&mut self, pages: Option<&record::Pages>) {
        if !self.rec.canvas.late() { return; }
        self.rec.begin(self.k);
        self.rec.settle(pages);
        if self.rec.ops.is_empty() { return; }
        let dev = self.core.device.clone();
        self.sheets.prepare(self.core.canvas.as_ref().unwrap(), &self.rec.canvas, &self.rec.ops);
        let words = bytes(&self.rec.stream);
        if ensure(&dev, &mut self.stream, words.len() as u64, STORAGE, "gs stream") { self.bind = None; }
        self.core.queue.write_buffer(buf(&self.stream), 0, words);
        let ops: Vec<_> = self.rec.ops.iter().map(|o| (o.kernel, o.p, o.groups)).collect();
        self.run_ops(&ops);
    }

    /// Runs (kernel, params, workgroups) ops in order, with the record
    /// buffers as they are.
    fn run_ops(&mut self, ops: &[(Kernel, [u32; 16], u32)]) {
        let dev = self.core.device.clone();
        let mut changed = false;
        for (slot, label) in [
            (&mut self.prims, "gs prims"),
            (&mut self.ctxs, "gs ctxs"),
            (&mut self.stream, "gs stream"),
        ] {
            changed |= ensure(&dev, slot, 256, STORAGE, label);
        }
        changed |= ensure(
            &dev,
            &mut self.params,
            ops.len() as u64 * OP_STRIDE,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            "gs op params",
        );
        if changed || self.bind.is_none() {
            self.rebind();
        }
        self.op_words.clear();
        for (_, p, _) in ops {
            let mut slot = [0u8; OP_STRIDE as usize];
            slot[..64].copy_from_slice(bytes(p));
            self.op_words.extend_from_slice(&slot);
        }
        self.core
            .queue
            .write_buffer(buf(&self.params), 0, &self.op_words);
        let mut enc =
            dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("gs") });
        self.encode(&mut enc, ops.iter().map(|&(k,_,n)| (k,n,0,0,0)));
        self.core.queue.submit([enc.finish()]);
    }

    fn pipeline(&self, k: Kernel, scale: u32) -> &wgpu::ComputePipeline {
        if self.rec.scaled_only && scale > 1 {
            let [rect, draw, broad, effect] = &self.core.scaled;
            match k { Kernel::Rect => return rect, Kernel::Draw => return draw, Kernel::Broad => return broad, Kernel::Effect => return effect, _ => {} }
        }
        match k {
            Kernel::Triangles | Kernel::Fetch | Kernel::Settle | Kernel::Carry | Kernel::Unpack | Kernel::Mesh => unreachable!("not a kernel of the tiles"),
            Kernel::Rect => &self.core.k_rect,
            Kernel::Draw => &self.core.k_draw,
            Kernel::Broad => &self.core.k_broad,
            Kernel::Effect => &self.core.k_effect,
            Kernel::Clut => &self.core.k_clut,
            Kernel::Upload => &self.core.k_upload,
            Kernel::Copy => &self.core.k_copy,
            Kernel::Expand => &self.core.k_expand,
            Kernel::Reduce => &self.core.k_reduce,
            Kernel::Fork => &self.core.k_fork,
        }
    }

    fn encode(&self, enc: &mut wgpu::CommandEncoder, ops: impl Iterator<Item=(Kernel,u32,u32,u32,u32)>) {
        let mut compute = None;
        let bind = self.bind.as_ref().expect("gs bind group");
        let mut last: Option<Kernel> = None;
        // The canvas stays open over the draws that follow each other.
        let mut canvas: Option<canvas::Open> = None;
        for (i, (kern, groups, scale, base, words)) in ops.enumerate() {
            if groups == 0 {
                continue;
            }
            let tag = if scale>1 && matches!(kern,Kernel::Draw|Kernel::Rect) {self.rec.ops[i].p[15]} else {0};
            if matches!(kern, Kernel::Fetch | Kernel::Carry | Kernel::Mesh) {
                drop(compute.take());
                last = None;
                let (programs, op, cuts) = (self.core.canvas.as_ref().unwrap(), &self.rec.ops[i], &self.rec.canvas.cuts);
                if canvas.as_ref().is_some_and(|c| !c.takes(op, cuts)) { canvas = None; }
                canvas.get_or_insert_with(|| canvas::Open::new(enc, &self.sheets, op))
                    .draw(programs, &self.sheets, self.canvas_bind.as_ref().unwrap(), (i as u64 * OP_STRIDE) as u32, op, cuts);
                continue;
            }
            drop(canvas.take());
            if matches!(tag, surfaces::LAYER | surfaces::ORDERED) {
                drop(compute.take());
                last=None;
                self.core.surfaces.as_ref().unwrap().encode(enc,self.targets.as_ref(),bind,
                    (i as u64*OP_STRIDE) as u32,&self.rec.ops[i]);
                continue;
            }
            if kern == Kernel::Effect && words != 0 {
                drop(compute.take());
                last = None;
                let stride = u64::from(scale * scale) * 4;
                let src = if scale > 1 { &self.him } else { &self.nat };
                enc.copy_buffer_to_buffer(src, u64::from(base) * stride,
                    buf(&self.feedback), 0, u64::from(words) * stride);
            }
            if kern == Kernel::Triangles {
                drop(compute.take());
                last = None;
                let (pipeline, view) = self.core.triangles.as_ref().unwrap();
                let mut draw = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("GS triangles"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view, resolve_target: None, depth_slice: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Discard },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None, multiview_mask: None,
                });
                draw.set_pipeline(pipeline);
                draw.set_bind_group(0, bind, &[(i as u64 * OP_STRIDE) as u32]);
                // At k > 1 the shader draws each triangle twice: scaled and
                // native (the native fill of the upscaled planes).
                let verts = if scale > 1 { 6 } else { 3 };
                draw.draw(0..verts, 0..groups);
                continue;
            }
            let pass = compute.get_or_insert_with(|| enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gs"),
                timestamp_writes: None,
            }).forget_lifetime());
            if kern == Kernel::Settle {
                last = None;
                self.core.canvas.as_ref().unwrap().settle(pass, &self.sheets, bind, (i as u64 * OP_STRIDE) as u32, &self.rec.ops[i]);
                continue;
            }
            if kern == Kernel::Unpack {
                last = None;
                pass.set_pipeline(self.core.surfaces.as_ref().unwrap().unpack());
                pass.set_bind_group(0, bind, &[(i as u64 * OP_STRIDE) as u32]);
                pass.dispatch_workgroups(groups.min(65535), 1, 1);
                continue;
            }
            if let Some(program) = self.core.surfaces.as_ref().and_then(|s| s.specialized(tag)) {
                pass.set_pipeline(program);
                last=None;
            } else if last != Some(kern) {
                pass.set_pipeline(self.pipeline(kern, scale));
                last = Some(kern);
            }
            pass.set_bind_group(0, bind, &[(i as u64 * OP_STRIDE) as u32]);
            let gx = groups.min(32768);
            pass.dispatch_workgroups(gx, groups.div_ceil(gx), 1);
        }
    }

    /// Draws a stretch of GS work (`Gs::events`, in order). Returns at
    /// once; the GPU runs it while the machine goes on.
    pub fn submit(&mut self, events: &[GsEvent]) {
        let k = self.k;
        self.rec.triangle_pass = self.core.triangles.is_some();
        self.rec.layers = self.layers;
        self.rec.canvas.on = self.rasterize && self.core.canvas.is_some() && self.rec.scaled_only && self.rec.relaxed && k > 1;
        self.rec.begin(k);
        for e in events {
            self.rec.event(e);
        }
        self.rec.end();
        let consumers = self.rec.residency();
        self.promote(consumers);
        let kk = if k > 1 { k * k } else { 0 };
        self.rec.join_uploads(kk);
        let op_count = self.rec.ops.len();
        self.stats = (self.rec.stat_batches, self.rec.stat_prims, op_count as u32);
        if op_count == 0 { return; }
        if std::env::var_os("ARUANPS2_LAYER_STATS").is_some() {
            let count=self.rec.ops.iter().filter(|o|o.kernel==Kernel::Draw && o.p[15]==surfaces::LAYER).map(|o|o.p[11]).sum::<u32>();
            let strips=self.rec.ops.iter().filter(|o|o.kernel==Kernel::Rect && o.p[15]==surfaces::STRIP).count();
            let ops = self.rec.ops.iter().filter(|o| o.kernel == Kernel::Rect);
            let columns: u32 = ops.clone().filter(|o| o.p[15] == surfaces::CHANNEL).map(|o| o.p[3]).sum();
            let spans = ops.filter(|o| matches!(o.p[15], surfaces::SOLID | surfaces::RGB | surfaces::ALPHA)).count();
            let ordered: u32 = self.rec.ops.iter().filter(|o| o.kernel == Kernel::Draw && o.p[15] == surfaces::ORDERED).map(|o| o.p[11]).sum();
            let compact: u32 = self.rec.ops.iter().filter(|o| o.kernel == Kernel::Upload && o.p[12] != 0).map(|o| o.p[3]).sum();
            let layers = self.rec.ops.iter().filter(|o| o.kernel == Kernel::Draw && o.p[15] == surfaces::LAYER).count();
            let copies: u32 = self.rec.ops.iter().filter(|o| o.kernel == Kernel::Expand).map(|o| o.p[1]).sum();
            let mut rgb = [0; 2];
            let mut specialized = [0; 2];
            for o in &self.rec.ops {
                if o.kernel == Kernel::Rect && o.p[15] == surfaces::RGB {
                    rgb[0] += 1;
                    rgb[1] += o.p[7];
                } else if o.kernel == Kernel::Draw && o.p[15] == surfaces::ORDERED {
                    for p in self.rec.prims[o.p[10] as usize * record::PW..].chunks_exact(record::PW).take(o.p[11] as usize) {
                        let flags = self.rec.ctxs[p[1] as usize * record::CW];
                        specialized[0] += u32::from(p[0] == 4 && flags & 26 == 26);
                        specialized[1] += u32::from(p[0] == 5 && flags & 3 == 1);
                    }
                }
            }
            eprintln!("GS_LAYER {count} {strips} {} {columns} {spans} {ordered} {compact} {layers} {copies} {} {} {} {}",
                self.rec.cache_words, rgb[0], rgb[1], specialized[0], specialized[1]);
        }
        self.stale |= k > 1 && self.rec.scaled_only;
        let dev = self.core.device.clone();
        let mut changed = false;
        let feedback = self.rec.ops.iter().filter(|op| op.kernel == Kernel::Effect)
            .map(|op| u64::from(op.p[8]) * u64::from(op.p[1]).pow(2) * 4).max().unwrap_or(0);
        if feedback != 0 {
            changed |= ensure(&dev, &mut self.feedback, feedback, STORAGE, "gs feedback");
        }
        changed |= ensure(
            &dev,
            &mut self.prims,
            self.rec.prims.len() as u64 * 4,
            STORAGE,
            "gs prims",
        );
        changed |= ensure(
            &dev,
            &mut self.ctxs,
            self.rec.ctxs.len() as u64 * 4,
            STORAGE,
            "gs ctxs",
        );
        changed |= ensure(
            &dev,
            &mut self.stream,
            self.rec.stream.len() as u64 * 4 + 16,
            STORAGE,
            "gs stream",
        );
        if let Some(programs) = &self.core.canvas {
            self.sheets.prepare(programs, &self.rec.canvas, &self.rec.ops);
        }
        // CLUT slots: keep slot 0 (the palette carried in) when growing.
        for op in &mut self.rec.ops {
            if matches!(op.kernel, Kernel::Unpack | Kernel::Mesh) { op.p[14] = (self.rec.clut_slot + 1) * 512; }
            if op.kernel == Kernel::Draw && matches!(op.p[15], surfaces::LAYER | surfaces::ORDERED) {
                if op.p[15] == surfaces::LAYER {
                    if self.targets.is_none() {
                        self.targets=Some(self.core.surfaces.as_ref().unwrap().allocate(&dev));
                    }
                    // The tiled path has no rectangular origin. Reuse
                    // that slot for a strictly increasing depth range.
                    self.layer_epoch = self.layer_epoch % 62 + 1;
                    op.p[5] = self.layer_epoch;
                }
                op.p[14] = (self.rec.clut_slot+1)*512;
            }
        }
        let need = (self.rec.clut_slot as u64 + 1) * 2048 + u64::from(self.rec.cache_words)*4;
        let mut enc =
            dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("gs") });
        if self.cluts.as_ref().is_none_or(|s| s.cap < need) {
            let old = self.cluts.take();
            ensure(&dev, &mut self.cluts, need, STORAGE, "gs cluts");
            if let Some(o) = old {
                enc.copy_buffer_to_buffer(&o.buf, 0, buf(&self.cluts), 0, 2048);
            }
            changed = true;
        }
        if changed {
            self.bind = None;
        }
        let q = &self.core.queue;
        q.write_buffer(buf(&self.prims), 0, bytes(&self.rec.prims));
        q.write_buffer(buf(&self.ctxs), 0, bytes(&self.rec.ctxs));
        q.write_buffer(buf(&self.stream), 0, bytes(&self.rec.stream));
        if ensure(
            &dev,
            &mut self.params,
            op_count as u64 * OP_STRIDE,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            "gs op params",
        ) {
            self.bind = None;
        }
        if self.bind.is_none() {
            self.rebind();
        }
        // Reuse aligned staging slots. Only the first 64 bytes are
        // consumed by the shader, so the padding need not be rewritten.
        self.op_words.resize(op_count * OP_STRIDE as usize, 0);
        for (slot,op) in self.op_words.chunks_exact_mut(OP_STRIDE as usize).zip(&self.rec.ops) {
            slot[..64].copy_from_slice(bytes(&op.p));
            if op.kernel == Kernel::Upload && op.p[11] == 0 && op.p[12] == 0 || op.kernel == Kernel::Copy || op.kernel == Kernel::Clut && self.rec.scaled_only {
                slot[60..64].copy_from_slice(&kk.to_ne_bytes());
            }
        }
        self.core.queue.write_buffer(buf(&self.params), 0, &self.op_words);
        self.encode(&mut enc, self.rec.ops.iter().map(|op| (op.kernel,op.groups,op.p[1],op.p[7],op.p[8])));
        if self.rec.clut_slot > 0 {
            // The last palette becomes slot 0 for the next submit.
            enc.copy_buffer_to_buffer(
                buf(&self.cluts),
                self.rec.clut_slot as u64 * 2048,
                &self.clut_tmp,
                0,
                2048,
            );
            enc.copy_buffer_to_buffer(&self.clut_tmp, 0, buf(&self.cluts), 0, 2048);
        }
        self.core.queue.submit([enc.finish()]);
        self.core.keep_pipelines();
    }

    fn read_buffer(&self, src: &wgpu::Buffer, dst: &wgpu::Buffer, size: u64) -> Vec<u8> {
        let dev = &self.core.device;
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gs read"),
        });
        enc.copy_buffer_to_buffer(src, 0, dst, 0, size);
        self.core.queue.submit([enc.finish()]);
        self.with_readback(dst, size, |data| data.to_vec())
            .unwrap_or_else(|| vec![0; size as usize])
    }

    fn with_readback<T>(&self, dst: &wgpu::Buffer, size: u64, read: impl FnOnce(&[u8]) -> T) -> Option<T> {
        let dev = &self.core.device;
        let slice = dst.slice(..size);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let start = self.measure_waits.then(std::time::Instant::now);
        let _ = dev.poll(wgpu::PollType::wait_indefinitely());
        if let Some(start) = start {
            self.readback_poll_ns.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let result = slice.get_mapped_range().ok().map(|data| read(&data));
        dst.unmap();
        result
    }

    /// Native local memory as the game sees it (waits for the GPU): the
    /// sync point for local -> host transfers and savestates.
    pub fn read_back(&mut self) -> Vec<u8> {
        self.reduce();
        self.read_buffer(&self.nat, &self.rb_native, MEM_SIZE as u64)
    }

    /// A local-to-host transfer reads swizzled memory, never the palette.
    /// Keep disjoint rows packed in the staging buffer for a single wait.
    /// Full synchronizations still own the stale flag and the drawn set.
    pub(crate) fn sync_transfer(&mut self, gs: &mut Gs) {
        const PAGE: u64 = 8192;
        let t = gs.xfer;
        if t.dir != super::transfer::XFER_LOCAL_TO_HOST || t.w == 0 || t.h == 0
            || t.sx.saturating_add(t.w) > 2048 || t.sy.saturating_add(t.h) > 2048
        {
            return self.sync_to(gs);
        }
        let mut pages = record::Pages::default();
        record::rect_pages(&mut pages, t.bp, t.bw, t.psm, t.sx, t.sy, t.sx+t.w-1, t.sy+t.h-1);
        let mut runs: Vec<std::ops::Range<u64>> = Vec::new();
        for page in pages.list() {
            let at = page as u64 * PAGE;
            if let Some(last) = runs.last_mut() && last.end == at {
                last.end += PAGE;
            } else {
                runs.push(at..at + PAGE);
            }
        }
        if runs.is_empty() || runs.len() > 64 { return self.sync_to(gs); }
        self.settle(Some(&pages));
        if self.stale {
            // Deferred native uploads must reach plane zero before reduction.
            let mut ops = self.rec.promote(pages);
            ops.extend(self.rec.show(&pages));
            for span in &runs {
                let mut p = [0; 16];
                p[0] = (span.start / 4) as u32;
                p[15] = self.k * self.k;
                ops.push((Kernel::Reduce, p, ((span.end - span.start) / (4 * 64)) as u32));
            }
            self.run_ops(&ops);
        }
        let dev = &self.core.device;
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gs transfer pages"),
        });
        let mut size = 0;
        for span in &runs {
            let len = span.end - span.start;
            enc.copy_buffer_to_buffer(&self.nat, span.start, &self.rb_native, size, len);
            size += len;
        }
        self.core.queue.submit([enc.finish()]);
        let mapped = self.with_readback(&self.rb_native, size, |data| {
            let mut pos = 0;
            for span in runs {
                let dst = &mut gs.mem[span.start as usize..span.end as usize];
                dst.copy_from_slice(&data[pos..pos + dst.len()]);
                pos += dst.len();
            }
        });
        if mapped.is_none() { self.sync_to(gs); }
    }

    /// Every sample plane (k > 1), word w of plane j at w * k * k + j.
    #[cfg(test)]
    pub(crate) fn read_planes(&mut self) -> Vec<u32> {
        self.read_pages(512)
    }

    /// The same of the first pages.
    #[cfg(test)]
    pub(crate) fn read_pages(&mut self, pages: u64) -> Vec<u32> {
        self.settle(None);
        self.show(record::Pages::full());
        let size = him_size(self.k) / 512 * pages;
        let rb = self.core.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gs planes read back"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let b = self.read_buffer(&self.him, &rb, size);
        b.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// The CLUT buffer (waits for the GPU).
    pub fn read_clut(&mut self) -> ClutBuf {
        let b = self.read_buffer(buf(&self.cluts), &self.rb_clut, 2048);
        let mut c = [0u16; 512];
        for (i, e) in c.iter_mut().enumerate() {
            *e = u16::from_le_bytes([b[i * 4], b[i * 4 + 1]]);
        }
        c
    }

    /// Writes local memory and the CLUT back into `gs` (before the EE
    /// reads GS memory, a savestate, a dump).
    pub fn sync_to(&mut self, gs: &mut Gs) {
        gs.mem = self.read_back();
        gs.clut = self.read_clut();
    }

    // ------------------------------------------------------ presentation

    fn present_bind(&mut self) {
        let dev = &self.core.device;
        fn entry(b: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
            wgpu::BindGroupEntry {
                binding: b,
                resource: buf.as_entire_binding(),
            }
        }
        let e = entry;
        let mk = |src: &wgpu::Buffer, dst: &wgpu::Buffer| {
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gs present"),
                layout: &self.core.present_bgl,
                entries: &[
                    e(0, &self.nat),
                    e(1, &self.him),
                    e(2, &self.core.tabs),
                    e(3, src),
                    e(4, dst),
                    e(5, buf(&self.prev)),
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: buf(&self.pparams),
                            offset: 0,
                            size: wgpu::BufferSize::new(PP_BYTES),
                        }),
                    },
                ],
            })
        };
        let (a, b) = (buf(&self.pics[0]), buf(&self.pics[1]));
        self.pbind = Some([mk(b, a), mk(a, b)]);
    }

    /// Starts the PCRTC picture of this vertical blank (and the filters):
    /// returns at once; false when no circuit is on.
    pub fn present(&mut self, c: &Crtc, o: &PresentOpts) -> bool {
        self.present_field(c, o, false, false)
    }

    /// Whether the picture `c` shows lies half a line higher than the one
    /// it takes turns with ([`phase::Phases::scan`]). Once per scanout.
    pub(crate) fn copy_phase(&mut self, c: &Crtc) -> Option<bool> {
        let fb = if super::regs::Pmode::from(c.pmode).en1 { c.dispfb1 } else { c.dispfb2 };
        self.rec.phases.scan(super::regs::Dispfb::from(fb).fbp)
    }

    pub(crate) fn present_field(&mut self, c: &Crtc, o: &PresentOpts, shift: bool, stabilize: bool) -> bool {
        let l = present::layout(c);
        if l.w == 0 || l.h == 0 {
            return false;
        }
        let k = self.k;
        let (w, h) = ((l.w * k) as usize, (l.h * k) as usize);
        let deint = c.interlaced() && o.deinterlace != Deinterlace::Off;
        let dh = present::deint_height(h, c.field_mode(), o.deinterlace, c.interlaced());
        let (ow, oh) = match o.out_size {
            Some((a, b)) if a > 0 && b > 0 => (a as usize, b as usize),
            _ => (w, dh),
        };
        let resize = (ow, oh) != (w, dh);
        let most = (w * dh).max(ow * oh).max(w * h) as u64 * 4;
        let dev = self.core.device.clone();
        let mut changed = self.pbind.is_none();
        for (i, label) in ["gs picture a", "gs picture b"].into_iter().enumerate() {
            changed |= ensure(&dev, &mut self.pics[i], most, STORAGE, label);
        }
        let stabilize = stabilize && !deint && w * h <= 16 * 1024 * 1024;
        changed |= ensure(
            &dev,
            &mut self.prev,
            (w * h) as u64 * if stabilize { 8 } else { 4 },
            STORAGE,
            "gs previous picture",
        );
        changed |= ensure(
            &dev,
            &mut self.pparams,
            6 * OP_STRIDE,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            "gs present params",
        );
        if changed {
            self.present_bind();
            self.prev_dims = (0, 0);
        }
        // Params: 0 pcrtc, 1 deint, 2 resample, 3 post.
        let mut pp = vec![0u8; 6 * OP_STRIDE as usize];
        let mut put = |slot: usize, words: &[u32]| {
            let b = bytes(words);
            pp[slot * OP_STRIDE as usize..slot * OP_STRIDE as usize + b.len()].copy_from_slice(b);
        };
        let pm = super::regs::Pmode::from(c.pmode);
        if self.rec.deferred_pages() || self.rec.canvas.late() {
            let mut display = record::Pages::default();
            for (enabled, fb, d) in [(pm.en1, c.dispfb1, c.display1), (pm.en2, c.dispfb2, c.display2)] {
                if !enabled { continue; }
                let fb = super::regs::Dispfb::from(fb);
                let d = super::pcrtc::scan_display(d, c.smode2);
                record::rect_pages(&mut display, fb.fbp * 32, fb.fbw, fb.psm, fb.dbx, fb.dby,
                    fb.dbx + (d.dw + l.hu) / (d.magh + 1), fb.dby + (d.dh + l.vu) / (d.magv + 1));
            }
            self.settle(Some(&display));
            self.show(display);
        }
        let mut pc = [0u32; 48];
        if stabilize {
            pc[14] = if !changed && self.field_history == Some((w, h, !c.odd)) { 2 } else { 1 };
            self.field_history = Some((w, h, c.odd));
        } else {
            self.field_history = None;
        }
        pc[13] = if shift { k } else { 0 }; // offset in half output rows
        pc[..13].copy_from_slice(&[
            l.w,
            l.h,
            k,
            l.x0,
            l.y0,
            l.hu,
            l.vu,
            pm.en1 as u32,
            pm.en2 as u32,
            pm.slbg as u32,
            pm.mmod as u32,
            pm.alp,
            c.bgcolor as u32,
        ]);
        for (ci, (fb, d)) in [(c.dispfb1, c.display1), (c.dispfb2, c.display2)]
            .into_iter()
            .enumerate()
        {
            let fb = super::regs::Dispfb::from(fb);
            let d = super::pcrtc::scan_display(d, c.smode2);
            pc[16 + 11 * ci..27 + 11 * ci].copy_from_slice(&[
                d.dx, d.dy, d.magh, d.magv, d.dw, d.dh, fb.fbp, fb.fbw, fb.psm, fb.dbx, fb.dby,
            ]);
        }
        put(0, &pc);
        put(
            1,
            &[
                w as u32,
                h as u32,
                dh as u32,
                present::deint_mode(o.deinterlace),
                c.field_mode() as u32,
                c.odd as u32,
                o.field_offset as u32,
            ],
        );
        put(
            2,
            &[w as u32, dh as u32, ow as u32, oh as u32, o.smooth as u32],
        );
        let (kind, st) = match o.post {
            Post::None => (0, 0),
            Post::Aa => (1, 0),
            Post::Sharpen(s) => (2, s as u32),
        };
        put(3, &[ow as u32, oh as u32, kind, st]);
        let direct=self.direct_output.is_none() && o.gpu_output && k>1 && ow%64==0 && ow%(k as usize)==0 && oh%(k as usize)==0
            && ow.max(oh)<=dev.limits().max_texture_dimension_2d as usize;
        let mut texture=None;
        if direct {
            let size=wgpu::Extent3d {width:ow as u32,height:oh as u32,depth_or_array_layers:1};
            self.outputs.retain(|t|t.size()==size);
            texture=self.outputs.iter().find(|t|Arc::strong_count(t)==1).cloned();
            if texture.is_none() && self.outputs.len()<4 {
                let t=Arc::new(dev.create_texture(&wgpu::TextureDescriptor {
                    label:Some("GS display lease"),size,mip_level_count:1,sample_count:1,
                    dimension:wgpu::TextureDimension::D2,format:wgpu::TextureFormat::Rgba8Unorm,
                    usage:wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
                    view_formats:&[]
                }));
                self.outputs.push(t.clone());
                texture=Some(t);
            }
            put(4,&[ow as u32,oh as u32,ow as u32,oh as u32,2]);
            put(5,&[ow as u32,oh as u32,ow as u32/k,oh as u32/k,0]);
        } else { self.outputs.clear(); }
        self.core.queue.write_buffer(buf(&self.pparams), 0, &pp);
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gs present"),
        });
        let binds = self.pbind.clone().expect("present binds");
        let g8 = |n: usize| (n as u32).div_ceil(8);
        // `cur`: index of the picture buffer holding the latest result.
        let mut cur = 0usize;
        let pass = |enc: &mut wgpu::CommandEncoder,
                    pipe: &wgpu::ComputePipeline,
                    bind: &wgpu::BindGroup,
                    slot: u64,
                    gx: u32,
                    gy: u32| {
            let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gs present"),
                timestamp_writes: None,
            });
            p.set_pipeline(pipe);
            p.set_bind_group(0, bind, &[(slot * OP_STRIDE) as u32]);
            p.dispatch_workgroups(gx, gy, 1);
        };
        // binds[0]: src b -> dst a; binds[1]: src a -> dst b.
        pass(&mut enc, &self.core.k_pcrtc, &binds[0], 0, g8(w), g8(h));
        let raw = (w * h) as u64 * 4;
        if deint {
            if self.prev_dims != (w, h) {
                enc.copy_buffer_to_buffer(buf(&self.pics[0]), 0, buf(&self.prev), 0, raw);
            }
            pass(&mut enc, &self.core.k_deint, &binds[1], 1, g8(w), g8(dh));
            cur = 1;
            enc.copy_buffer_to_buffer(buf(&self.pics[0]), 0, buf(&self.prev), 0, raw);
            self.prev_dims = (w, h);
        } else {
            self.prev_dims = (0, 0);
        }
        if resize {
            pass(
                &mut enc,
                &self.core.k_resample,
                &binds[1 - cur],
                2,
                g8(ow),
                g8(oh),
            );
            cur = 1 - cur;
        }
        if o.post != Post::None {
            pass(
                &mut enc,
                &self.core.k_post,
                &binds[1 - cur],
                3,
                g8(ow),
                g8(oh),
            );
            cur = 1 - cur;
        }
        // Keep only a small preview for save states. The full picture
        // remains on the GS queue through conversion and cross-device copy.
        let (ow,oh,k)=if let Some(t)=texture.as_ref() {
            pass(&mut enc,&self.core.k_resample,&binds[1-cur],4,g8(ow),g8(oh));
            enc.copy_buffer_to_texture(wgpu::TexelCopyBufferInfo {
                buffer:buf(&self.pics[1-cur]),
                layout:wgpu::TexelCopyBufferLayout {offset:0,bytes_per_row:Some(ow as u32*4),rows_per_image:None},
            },t.as_image_copy(),t.size());
            let (a,b)=(ow/k as usize,oh/k as usize);
            pass(&mut enc,&self.core.k_resample,&binds[1-cur],5,g8(a),g8(b));
            cur=1-cur;
            (a,b,1)
        } else {(ow,oh,k)};
        let size = (ow * oh) as u64 * 4;
        if let Some(output) = self.direct_output.as_mut() {
            let frame = match output.encode(&self.core, &mut enc, buf(&self.pics[cur]), ow as u32, oh as u32) {
                Ok(frame) => frame,
                Err(e) => {
                    let mut error = self.core.error.lock().unwrap_or_else(|p| p.into_inner());
                    if error.is_none() { *error = Some(e); }
                    return false;
                }
            };
            self.core.queue.submit([enc.finish()]);
            if let Some(frame) = frame { self.core.queue.present(frame); }
            return true;
        }
        let rb = match self.spare.iter().position(|s| s.1 >= size) {
            Some(i) => self.spare.swap_remove(i).0,
            None => dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gs picture read back"),
                size: size.max(256),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        };
        enc.copy_buffer_to_buffer(buf(&self.pics[cur]), 0, &rb, 0, size);
        let submission = self.core.queue.submit([enc.finish()]);
        let mapped = Arc::new(AtomicBool::new(false));
        let m2 = mapped.clone();
        rb.slice(..size).map_async(wgpu::MapMode::Read, move |_| {
            m2.store(true, Ordering::Release)
        });
        self.pending.push_back(Pending {
            texture,
            submission,
            buf: rb,
            w: ow,
            h: oh,
            k,
            tag: o.tag,
            mapped,
        });
        // At most two pictures in flight: older ones are waited for.
        while self.pending.len() > 2 {
            let _ = self.finish();
        }
        true
    }

    /// Pictures started by `present` and not collected yet.
    pub fn in_flight(&self) -> usize {
        self.pending.len()
    }

    /// Whether `finish` would return without waiting.
    pub fn ready(&mut self) -> bool {
        let _ = self.core.device.poll(wgpu::PollType::Poll);
        self.pending
            .front()
            .is_some_and(|p| p.mapped.load(Ordering::Acquire))
    }

    /// The oldest picture in flight (waits for the GPU); None when none.
    pub fn finish(&mut self) -> Option<Picture> {
        let p = self.pending.pop_front()?;
        let (pic, buf, poll_ns) = Self::read_scanout(&self.core.device, p, self.measure_waits);
        self.scanout_poll_ns += poll_ns;
        self.recycle_buffer(buf);
        Some(pic)
    }

    pub(crate) fn recycle_buffer(&mut self, buf: wgpu::Buffer) {
        if self.spare.len() < 4 {
            let cap = buf.size();
            self.spare.push((buf, cap));
        }
    }

    pub(crate) fn take_wait_polls(&mut self) -> (u64, u64) {
        (
            std::mem::take(self.readback_poll_ns.get_mut()),
            std::mem::take(&mut self.scanout_poll_ns),
        )
    }

    // Only the staged copy and its submission fence leave the GS.
    // The device handle is shared, all rendering state stays here.
    pub(crate) fn pending_scanout(&mut self) -> Option<impl FnOnce() -> (Picture, wgpu::Buffer, u64) + Send + 'static + use<>> {
        let p = self.pending.pop_front()?;
        let device = self.core.device.clone();
        let measure = self.measure_waits;
        Some(move || Self::read_scanout(&device, p, measure))
    }

    fn read_scanout(device: &wgpu::Device, p: Pending, measure: bool) -> (Picture, wgpu::Buffer, u64) {
        let mut poll_ns = 0;
        if !p.mapped.load(Ordering::Acquire) {
            let start = measure.then(std::time::Instant::now);
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: Some(p.submission), timeout: None,
            });
            if let Some(start) = start {
                poll_ns = start.elapsed().as_nanos() as u64;
            }
        }
        let n = p.w * p.h;
        let mut px = SCANOUT.try_lock().map(|mut v|std::mem::take(&mut *v)).unwrap_or_default();
        px.clear();
        {
            let slice = p.buf.slice(..(n * 4) as u64);
            if let Ok(v) = slice.get_mapped_range() {
                #[cfg(target_endian="little")]
                {
                    px.reserve(n);
                    // SAFETY: the map spans exactly n words. Copy the
                    // bytes before exposing the initialized Vec elements.
                    unsafe {
                        std::ptr::copy_nonoverlapping(v.as_ptr(),px.as_mut_ptr().cast::<u8>(),n*4);
                        px.set_len(n);
                    }
                }
                #[cfg(target_endian="big")]
                px.extend(v.chunks_exact(4).map(|s|u32::from_le_bytes(s.try_into().unwrap())));
            } else {
                px.resize(n,0);
            }
        }
        p.buf.unmap();
        (Picture { texture:p.texture, pixels: Arc::new(px), w: p.w, h: p.h, k: p.k, tag: p.tag }, p.buf, poll_ns)
    }

    /// The newest finished picture without waiting (older finished ones
    /// are dropped); None while the GPU is still on it.
    pub fn take_picture(&mut self) -> Option<Picture> {
        if self.pending.is_empty() || !self.ready() {
            return None;
        }
        // Poll once. Return superseded buffers without copying their
        // full pixel arrays into host memory.
        while self.pending.get(1).is_some_and(|p| p.mapped.load(Ordering::Acquire)) {
            let stale = self.pending.pop_front().unwrap();
            stale.buf.unmap();
            if self.spare.len() < 4 {
                let cap = stale.buf.size();
                self.spare.push((stale.buf, cap));
            }
        }
        self.finish()
    }
}
