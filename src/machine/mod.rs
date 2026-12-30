//! The whole PlayStation 2: [`Ps2`] ties the EE core, the EE-side bus
//! ([`Bus`]: memory, DMAC, VIF0 / VIF1, GIF, GS, VU0 / VU1, timers, INTC,
//! SIF), the IOP side ([`IopSide`]) and the video timing together on one
//! deterministic schedule.
//!
//! # Schedule
//!
//! Time is the EE core clock ([`EE_HZ`], 294.912 MHz; BUSCLK is half of
//! it, the IOP an eighth). Shared devices use [`QUANTUM`] service points.
//! Native EE work with no device dependencies may continue through them.
//! A slice also ends at the next video event (line start,
//! H-BLANK end) and early when the EE starts something that needs
//! service (DMA start, FIFO write, VU start: `Bus::kick`). After each
//! slice every other unit is brought up to the EE's clock in a fixed
//! order: EE timers, VU0 and VU1 micro mode (same clock as the EE), the
//! DMAC / VIF / GIF pump ([`dmac::QW_PER_BUSCLK`] quadwords per BUSCLK),
//! then the IOP side. Nothing depends on host time or threads.
//!
//! # Video
//!
//! Line timing follows the broadcast standards: NTSC lines at
//! 4.5 MHz / 286 (15734.27 Hz), PAL lines at 15625 Hz; fields of 262 /
//! 263 lines (NTSC, interlaced; 262 progressive) or 312 / 313 (PAL; 312
//! progressive). The mode comes from the GS (SMODE1.CMOD = 3 is PAL,
//! SMODE2.INT interlace), read at each field start. Each field starts
//! with V-BLANK end (VBOF) at line 0; V-BLANK starts (VBON, GS VSINT and
//! CSR.FIELD, the picture is taken) at [`VBLANK_LINE_NTSC`] /
//! [`VBLANK_LINE_PAL`]. Every line starts with H-BLANK (GS HSINT,
//! H-BLANK-clocked timers), which lasts [`HBLANK_EE_NTSC`] /
//! [`HBLANK_EE_PAL`] cycles. `run_frame` runs one field and returns right
//! after V-BLANK start.

#[cfg(feature = "debug")]
pub mod debug;
pub mod gif;
#[cfg(feature = "host-gpu")]
pub mod gpu;
#[cfg(target_arch = "x86_64")]
mod wait;

use std::sync::Arc;
use std::time::Instant;

use aruan_snap::{Reader, Writer};
use aruanps2_ee::Ee;
use aruanps2_vu::VuStop;

use crate::bus::{Bus, Vu1Host};
use crate::disc::Disc;
use crate::dmac::{self, CH_NAMES};
use crate::gs::{Gs, GsEvent};
use crate::hle::EeHle;
use crate::intc::{self, LINE_NAMES};
use crate::iop_bus::{IopCtx, IopSide, RealIop};
use crate::pad::{PRESSURE_ORDER, Pad};
use crate::patches::{self, Patch};
use crate::vif::{Vif, VifEnv};

pub use gif::GifUnit;

// Presentation choices and the PCRTC snapshot: the GPU renderer's own
// types; the CPU-only build compiles the same file for them.
#[cfg(feature = "host-gpu")]
pub use crate::gs::gpu::present;
#[cfg(not(feature = "host-gpu"))]
#[path = "../gs/gpu/present.rs"]
pub mod present;
pub use present::{Crtc, Deinterlace, Post, PresentOpts};

/// EE core clock.
pub const EE_HZ: u64 = 294_912_000;
/// EE cycles per IOP cycle (IOP 36.864 MHz).
pub const IOP_DIV: u64 = 8;
/// Service interval for active devices and shared memory.
/// Assumption (interrupt / DMA latency): 4096 EE cycles = 2048 BUSCLK
/// (14 us). Each service point brings every unit up to date, and cuts the
/// EE's native runs. VU1 programs queued one behind another do not wait for
/// a service point (see `chain_vu1`): without that a game loses fields at
/// this length. A shorter interval stays in force wherever a device needs
/// it (the VIF1 FIFO deadline).
pub const QUANTUM: u64 = 4096;
/// The least VU1 work, in cycles, worth a job beside the EE.
const OVERLAP_LEAST: u64 = 1024;
/// DMA slots per turn while the IPU converts colours.
const IPU_STEP_SLOTS: u64 = 32;
/// The interval for a machine running the real BIOS. With 1024 its boot
/// stalls before the logo (measured, SCPH-39001: the EE and the IOP both
/// end up in their idle loops and never get further); with 128 it boots
/// exactly as before. The built-in kernel's machines keep [`QUANTUM`] -
/// including the one AES hands a disc over to after the BIOS logo.
pub const BIOS_QUANTUM: u64 = 128;
/// Audio output rate (stereo).
pub const AUDIO_HZ: u64 = 48_000;
/// EE cycles per output sample frame (294 912 000 / 48 000).
pub const EE_PER_SAMPLE: u64 = EE_HZ / AUDIO_HZ;

/// NTSC line period in EE cycles = EE_HZ * 286 / 4 500 000, as a
/// fraction (numerator, denominator).
pub const LINE_NTSC: (u64, u64) = (EE_HZ * 286, 4_500_000);
/// PAL line period = EE_HZ / 15 625.
pub const LINE_PAL: (u64, u64) = (EE_HZ, 15_625);
/// Assumption: V-BLANK starts after 240 (NTSC) / 288 (PAL) lines of the
/// field.
pub const VBLANK_LINE_NTSC: u32 = 240;
pub const VBLANK_LINE_PAL: u32 = 288;
/// Assumption: H-BLANK length (NTSC 10.9 us, PAL 12 us) in EE cycles.
pub const HBLANK_EE_NTSC: u64 = 3215;
pub const HBLANK_EE_PAL: u64 = 3539;
/// Assumption: in interlaced modes the field shown with CSR.FIELD = 0
/// is the one with the extra line.
pub const LONG_FIELD_IS_EVEN: bool = true;
/// Picture shown before the first V-BLANK and while both read circuits
/// are off (assumption: black, 640 x 448).
pub const BLANK_PICTURE: (usize, usize) = (640, 448);
/// GS work (`GsEvent::weight`) buffered for the GPU renderer before it is
/// submitted mid-field; the rest goes at the vertical blank or at a sync
/// point. Low enough that the GPU draws while the field still runs: held
/// back to the vertical blank, a field's drawing makes a short next field
/// wait for its picture.
pub const GPU_FLUSH_EVENTS: usize = 1 << 13;

const STATE_MAGIC: &[u8; 8] = b"APS2ST01";
/// 2: the RDRAM controller, CDVD, SIO2 and SPU2 joined the state.
/// 5: dirty EE lines can hold a different SIF0 reply in main memory.
/// Version 4 had only the EE view, so it starts with no lines tracked.
/// 6: manual SPU2 DMA finish cycles.
/// 7: real-BIOS fast-quantum latch.
/// 8: the clock of a real machine, behind that of a faster one.
const STATE_VERSION: u32 = 8;
/// Savestates before manual SPU2 DMA timing. Version 5 also stored dirty lines.
const STATE_VERSION_LINES: u32 = 5;

fn gunzip_state(data: &[u8]) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let mut decoder = flate2::read::GzDecoder::new(data);
    let mut raw = Vec::new();
    decoder
        .read_to_end(&mut raw)
        .map_err(|e| format!("savestate gzip: {e}"))?;
    Ok(raw)
}

fn raw_state_bytes(data: &[u8]) -> Result<Vec<u8>, String> {
    if data.starts_with(&[0x1f, 0x8b]) {
        gunzip_state(data)
    } else {
        Ok(data.to_vec())
    }
}

/// Built-in kernel snapshots store `IOPK`, a kernel version, then the
/// IOP CPU (`IOP1`). A real-BIOS snapshot stores the CPU first.
fn iop_kernel_snapshot(raw: &[u8]) -> bool {
    const CPU: u32 = 0x3150_4F49; // "IOP1"
    raw.windows(12).any(|w| {
        let magic = u32::from_le_bytes(w[0..4].try_into().unwrap());
        let version = u32::from_le_bytes(w[4..8].try_into().unwrap());
        let cpu = u32::from_le_bytes(w[8..12].try_into().unwrap());
        magic == crate::iopk::STATE_MAGIC
            && (2..=crate::iopk::STATE_VERSION).contains(&version)
            && cpu == CPU
    })
}

/// When GS work goes to the renderer in the middle of a field: with this much
/// of it, or in the middle of a run of primitives with that much.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Batch {
    pub enough: usize,
    pub most: usize,
}

/// Host time at GS synchronization boundaries, in nanoseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuWaitBreakdown {
    // Caller-side categories partition Profile::gpu_wait.
    pub scanout_mixed_ns: u64,
    pub readback_mixed_ns: u64,
    pub queue_backpressure_ns: u64,
    pub presentation_worker_mixed_ns: u64,
    pub barrier_worker_mixed_ns: u64,
    // Local device polls are nested inside the caller-side categories.
    pub readback_poll_ns: u64,
    pub scanout_poll_ns: u64,
    // May overlap the caller-side measurements or another field.
    pub scanout_worker_poll_ns: u64,
}

impl std::ops::AddAssign for GpuWaitBreakdown {
    fn add_assign(&mut self, rhs: Self) {
        self.scanout_mixed_ns += rhs.scanout_mixed_ns;
        self.readback_mixed_ns += rhs.readback_mixed_ns;
        self.queue_backpressure_ns += rhs.queue_backpressure_ns;
        self.presentation_worker_mixed_ns += rhs.presentation_worker_mixed_ns;
        self.barrier_worker_mixed_ns += rhs.barrier_worker_mixed_ns;
        self.readback_poll_ns += rhs.readback_poll_ns;
        self.scanout_poll_ns += rhs.scanout_poll_ns;
        self.scanout_worker_poll_ns += rhs.scanout_worker_poll_ns;
    }
}

/// Host time per block, for the front end's Auto resolution logic.
/// Every field is nanoseconds except `frames`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Profile {
    pub frames: u64,
    pub total: u64,
    pub ee: u64,
    pub vu0: u64,
    pub vu1: u64,
    /// DMAC / VIF / GIF pump including GS drawing.
    pub gs: u64,
    pub iop: u64,
    pub spu2: u64,
    pub ipu: u64,
    pub gpu_wait: u64,
    pub gpu_wait_breakdown: GpuWaitBreakdown,
}

impl Profile {
    /// One line: milliseconds per frame for each part.
    pub fn line(&self) -> String {
        let f = self.frames.max(1) as f64 * 1e6;
        let parts = self.ee + self.vu0 + self.vu1 + self.gs + self.iop + self.spu2 + self.ipu;
        let other = self.total.saturating_sub(parts + self.gpu_wait);
        format!(
            "ms/frame: total {:.2} ee {:.2} vu0 {:.2} vu1 {:.2} gs {:.2} iop {:.2} spu2 {:.2} ipu {:.2} gpu-wait {:.2} other {:.2} ({} frames)",
            self.total as f64 / f,
            self.ee as f64 / f,
            self.vu0 as f64 / f,
            self.vu1 as f64 / f,
            self.gs as f64 / f,
            self.iop as f64 / f,
            self.spu2 as f64 / f,
            self.ipu as f64 / f,
            self.gpu_wait as f64 / f,
            other as f64 / f,
            self.frames
        )
    }
}

/// A renderer's picture: 0x00RRGGBB, `w` x `h`, drawn at `k` x the
/// native size (presentation filters may resize it further).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderedPicture {
    #[cfg(feature="host-gpu")]
    pub texture: Option<Arc<wgpu::Texture>>,
    pub pixels: Arc<Vec<u32>>,
    pub w: usize,
    pub h: usize,
    pub k: u32,
    /// `PresentOpts::tag` of the field it was shown in.
    pub tag: u64,
}

/// Finished pictures that wait to be taken; beyond it the oldest go.
pub(crate) const UNSEEN: usize = 4;

/// Who draws the GS's work for presentation.
///
/// The software reference renderer lives inside `Gs` (it draws into
/// `Gs::mem` as primitives arrive). A renderer installed here and turned
/// on with [`Ps2::set_renderer_gpu`] is *attached*: it receives the GS
/// event stream (`GsEvent`: primitives, CLUT loads, transfers, image
/// data) in order through `submit`, and presents at every V-BLANK. When
/// it `owns_memory`, `Gs::local_draw` is off while it is attached:
/// `Gs::mem` / `Gs::clut` are only brought up to date at the sync points
/// (local -> host source pages, or all memory for a savestate, dump or detach)
/// and handed over again with `upload_all` (attach, state load).
///
/// Every method that waits for the device adds its time to what
/// `take_waited` returns (reported as `Profile::gpu_wait`).
pub trait Renderer: Send {
    fn name(&self) -> &str;
    fn is_gpu(&self) -> bool;
    /// True when the renderer keeps local memory itself (`Gs::local_draw`
    /// off while attached).
    fn owns_memory(&self) -> bool {
        false
    }
    /// Takes local memory, the CLUT and a host transfer in progress from
    /// `gs` (attach, state load).
    fn upload_all(&mut self, _gs: &Gs) {}
    /// GS work in submission order since the last call.
    fn submit(&mut self, _events: &[GsEvent]) {}
    /// Writes local memory and the CLUT back into `gs` (waits).
    fn sync_to(&mut self, _gs: &mut Gs) {}
    /// The EE needs only the pending local-to-host transfer source.
    fn sync_transfer(&mut self, gs: &mut Gs) { self.sync_to(gs); }
    /// Internal resolution 1..=8.
    fn set_scale(&mut self, _k: u32) {}
    fn set_smooth_textures(&mut self, _enabled: bool) {}
    fn resize_surface(&mut self, _width: u32, _height: u32) {}
    /// Return the actual scale if device limits may reduce the request.
    fn actual_scale(&self) -> Option<u32> { None }
    /// Batches and fields are taken without waiting for them.
    fn queues(&self) -> bool { false }
    /// Transfer a complete mid-field batch without presenting. Subsequent
    /// readback, reset, and display operations must observe it in order.
    fn queue_batch(&mut self, _events: &mut Vec<GsEvent>) -> bool { false }
    /// Optional asynchronous submission. On success the renderer has
    /// taken the complete event list and the display register snapshot.
    fn queue_field(&mut self, _gs: &mut Gs, _opts: &PresentOpts) -> bool {
        false
    }
    /// Starts the picture of this V-BLANK from `gs`'s PCRTC registers;
    /// false when there is none (both circuits off).
    fn present(&mut self, _gs: &Gs, _opts: &PresentOpts) -> bool {
        false
    }
    /// The newest finished picture (never waits).
    fn take_picture(&mut self) -> Option<RenderedPicture> {
        None
    }
    /// Waits for every picture in flight; the newest.
    fn finish(&mut self) -> Option<RenderedPicture> {
        None
    }
    /// The device error that disabled the renderer, if any.
    fn error(&self) -> Option<String> {
        None
    }
    /// Nanoseconds spent waiting for the device since the last call.
    fn take_waited(&mut self) -> u64 {
        0
    }
    fn take_wait_breakdown(&mut self) -> GpuWaitBreakdown {
        GpuWaitBreakdown::default()
    }
    /// Lines for `Ps2::debug_report`.
    fn report(&self) -> String {
        format!("renderer {}\n", self.name())
    }
}

/// The software renderer: the GS's own local memory is the picture.
/// Installing it detaches any GPU renderer.
#[derive(Clone, Copy, Debug, Default)]
pub struct SoftwareRenderer;

impl Renderer for SoftwareRenderer {
    fn name(&self) -> &str {
        "software"
    }
    fn is_gpu(&self) -> bool {
        false
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Video {
    pal: bool,
    interlaced: bool,
    /// Line of the current field.
    line: u32,
    /// The current field is the odd one (CSR.FIELD).
    odd: bool,
    field_lines: u32,
    vblank_line: u32,
    /// Next event: false = line start, true = H-BLANK end.
    in_hblank: bool,
    /// EE cycle of the next event.
    next: u64,
    /// EE cycle the current line ends.
    line_end: u64,
    /// Line-period remainder (in 1 / denominator cycles).
    frac: u64,
}

impl Video {
    fn save(&self, w: &mut Writer) {
        w.bool(self.pal);
        w.bool(self.interlaced);
        w.u32(self.line);
        w.bool(self.odd);
        w.u32(self.field_lines);
        w.u32(self.vblank_line);
        w.bool(self.in_hblank);
        w.u64(self.next);
        w.u64(self.line_end);
        w.u64(self.frac);
    }

    fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        self.pal = r.bool()?;
        self.interlaced = r.bool()?;
        self.line = r.u32()?;
        self.odd = r.bool()?;
        self.field_lines = r.u32()?;
        self.vblank_line = r.u32()?;
        self.in_hblank = r.bool()?;
        self.next = r.u64()?;
        self.line_end = r.u64()?;
        self.frac = r.u64()?;
        if self.field_lines == 0 || self.line >= self.field_lines {
            return Err("video: bad line counters".into());
        }
        Ok(())
    }
}

pub struct Ps2 {
    pub ee: Ee,
    pub bus: Bus,
    pub iop: Box<dyn IopSide>,
    pub disc: Option<Disc>,
    pub pads: [Pad; 2],
    video: Video,
    frames: u64,
    pic: Vec<u32>,
    pic_w: usize,
    pic_h: usize,
    /// The attached renderer's newest picture (k x).
    hires: Option<RenderedPicture>,
    audio_done: u64,
    /// EE cycle the other units are synced to.
    synced: u64,
    gs_irq: bool,
    scale: u32,
    smooth_textures: bool,
    want_gpu: bool,
    lazy: bool,
    /// The GPU renderer (installed or opened); used while `attached`.
    renderer: Option<Box<dyn Renderer>>,
    attached: bool,
    /// Events already searched for local -> host transfers.
    scanned: usize,
    /// Primitives the scanned events can hold.
    queued: usize,
    /// Host pacing hint only. Reset on renderer attach and state restore.
    last_gpu_read: Option<u64>,
    /// Why the GPU renderer is not in use (empty: no reason recorded).
    gpu_note: String,
    present_opts: PresentOpts,
    /// The front end takes the pictures one by one (`next_picture`).
    in_order: bool,
    title: Option<String>,
    prof: Profile,
    detailed_profile: bool,
    measure_gpu_waits: bool,
    /// Why the machine runs the way it does (a chosen BIOS that was
    /// missing / invalid, ...); empty when nothing to say.
    pub(crate) boot_note: String,
    /// The real BIOS's file stem when booted through one (names the
    /// NVRAM copy in the saves folder).
    pub(crate) bios_stem: Option<String>,
    /// Latched by Cross on pad 1 to switch a real BIOS to the normal quantum.
    bios_fast_quantum: bool,
    /// The disc's product number and what the front end wants changed in its
    /// game ([`crate::patches`]; not state).
    product: Option<String>,
    patches: Vec<Patch>,
    /// The console speed they got last, and the most they can get.
    asked_speed: u32,
    speed_limit: u32,
    #[cfg(target_arch = "x86_64")]
    pub(crate) jit: crate::jit::Cache,
    #[cfg(target_arch = "x86_64")]
    wait: Box<wait::Wait>,
    #[cfg(target_arch = "x86_64")]
    vu_jit: crate::vujit::Cache,
    #[cfg(target_arch = "x86_64")]
    pub(crate) vu_worker: Option<crate::vujit::Worker>,
    /// EE and IOP overlap use separate switches. Dispatching short VU1
    /// programs to a worker can cost more than running them locally.
    #[cfg(target_arch = "x86_64")]
    pub(crate) vu_overlap: bool,
    #[cfg(target_arch = "x86_64")]
    pub(crate) vu_iop_overlap: bool,
    /// Debug only (`PS2_JUMPS=n`, not state): the last n changes of the
    /// EE's control flow (from, to, repeats), for `debug_report`.
    jumps: Option<JumpRing>,
}

/// Recent non-sequential EE program counter changes (debug only).
struct JumpRing {
    cap: usize,
    ring: std::collections::VecDeque<(u32, u32, u32)>,
}

impl JumpRing {
    fn from_env() -> Option<Self> {
        let n: usize = std::env::var("PS2_JUMPS").ok()?.parse().ok()?;
        (n > 0).then(|| JumpRing {
            cap: n,
            ring: std::collections::VecDeque::with_capacity(n),
        })
    }

    fn note(&mut self, from: u32, to: u32) {
        // Tight loops alternate between a few jumps: fold repeats of the
        // last four entries into their counts.
        let n = self.ring.len();
        for e in self.ring.range_mut(n.saturating_sub(4)..) {
            if e.0 == from && e.1 == to {
                e.2 += 1;
                return;
            }
        }
        if self.ring.len() == self.cap {
            self.ring.pop_front();
        }
        self.ring.push_back((from, to, 1));
    }
}

impl Default for Ps2 {
    fn default() -> Self {
        Self::new()
    }
}

impl Ps2 {
    /// Power-on: no disc, empty boot ROM, the real IOP CPU, no HLE hook.
    pub fn new() -> Self {
        Self::power_on(false)
    }

    pub(crate) fn power_on(_firmware: bool) -> Self {
        let (bw, bh) = BLANK_PICTURE;
        let mut p = Ps2 {
            ee: Ee::new(),
            bus: Bus::new(),
            iop: Box::new(RealIop::for_boot(_firmware)),
            disc: None,
            pads: [Pad::new(), Pad::new()],
            video: Video::default(),
            frames: 0,
            pic: vec![0; bw * bh],
            pic_w: bw,
            pic_h: bh,
            hires: None,
            audio_done: 0,
            synced: 0,
            gs_irq: false,
            scale: 1,
            smooth_textures: false,
            want_gpu: false,
            lazy: false,
            renderer: None,
            attached: false,
            scanned: 0,
            queued: 0,
            last_gpu_read: None,
            gpu_note: String::new(),
            present_opts: PresentOpts::default(),
            in_order: false,
            title: None,
            prof: Profile::default(),
            detailed_profile: true,
            measure_gpu_waits: std::env::var_os("PS2PROF_GPU_WAITS").is_some(),
            boot_note: String::new(),
            bios_stem: None,
            bios_fast_quantum: false,
            product: None,
            patches: Vec::new(),
            asked_speed: 1,
            speed_limit: 8,
            #[cfg(target_arch = "x86_64")]
            jit: crate::jit::Cache::ee(_firmware),
            #[cfg(target_arch = "x86_64")]
            wait: Default::default(),
            #[cfg(target_arch = "x86_64")]
            #[cfg(target_arch = "x86_64")]
            vu_jit: crate::vujit::Cache::new(),
            #[cfg(target_arch = "x86_64")]
            vu_worker: None,
            #[cfg(target_arch = "x86_64")]
            vu_overlap: std::env::var_os("ARUANPS2_VU1_EE").is_some()
                && std::env::var_os("ARUANPS2_VU1_SYNC").is_none(),
            #[cfg(target_arch = "x86_64")]
            vu_iop_overlap: std::env::var_os("ARUANPS2_THREADED_VU1").is_some()
                && std::env::var_os("ARUANPS2_VU1_SYNC").is_none(),
            jumps: JumpRing::from_env(),
        };
        p.start_field();
        p.video.next = 0;
        #[cfg(target_arch = "x86_64")]
        if std::env::var_os("ARUANPS2_VU1_AHEAD").is_some() {
            p.set_vu1_thread(true);
        }
        p
    }

    /// Runs VU1 programs on their own thread, ahead of the machine
    /// (`vujit::Ahead`). Off by default.
    pub fn set_vu1_thread(&mut self, on: bool) {
        self.reclaim();
        #[cfg(target_arch = "x86_64")]
        {
            if !on {
                self.vu1_quiesce();
                self.bus.vu1_ahead = None;
                return;
            }
            if self.bus.vu1_ahead.is_none() {
                self.bus.vu1_ahead = crate::vujit::Ahead::open().map(Box::new);
            }
            if self.bus.vu1_ahead.is_some() {
                self.vu_overlap = false;
                self.vu_iop_overlap = false;
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = on;
    }

    /// Decouples VU1 and the drawing it feeds from the machine
    /// ([`crate::pipe`]) whenever a renderer of the GPU shows the picture
    /// without being waited for. Programs then take as long as they took
    /// lately, not to the cycle. Off by default.
    pub fn set_vu1_pipe(&mut self, on: bool) {
        self.reclaim();
        #[cfg(target_arch = "x86_64")]
        {
            if !on {
                self.bus.pipe = None;
            } else if self.bus.pipe.is_none() {
                self.bus.pipe = crate::pipe::Pipe::open().map(Box::new);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = on;
    }

    /// VU1, the GS's drawing side and the renderer are the machine's own again.
    fn reclaim(&mut self) {
        #[cfg(target_arch = "x86_64")]
        {
            self.bus.unpipe();
            if let Some(r) = self.bus.pipe.as_mut().and_then(|p| p.renderer.take()) {
                self.renderer = Some(r);
                self.scanned = 0;
            }
        }
    }

    /// Hands them to the pipe's thread as soon as nothing is under way that
    /// only the machine can finish.
    #[cfg(target_arch = "x86_64")]
    fn engage(&mut self, now: u64) {
        let b = &self.bus;
        let Some(p) = &b.pipe else { return };
        if p.on || now < p.rest || !self.attached || !self.lazy { return; }
        let ch = &b.dmac.ch[dmac::CH_VIF1];
        #[cfg(feature = "debug")]
        if b.ram.debug.is_some() { return; }
        if b.vu1.running() || b.vu1_end.is_some() || !self.vu_jit.enabled()
            || b.vu1_ahead.as_ref().is_some_and(|a| a.out || a.kicked())
            || b.gif.next_kick().is_some() || !b.gif.p1.is_empty() || b.gif.parser.in_packet(0)
            || b.gs.local_draw || b.gs.prim_log.is_some() || b.trace.is_some()
            || ch.running() && dmac::to_memory(dmac::CH_VIF1, ch.chcr) || b.dma_reaches_vu1()
            || !self.renderer.as_ref().is_some_and(|r| r.queues() && r.owns_memory()) { return; }
        let batch = self.gpu_batch();
        self.bus.engage(now, self.renderer.take().unwrap(), batch);
        self.scanned = 0;
    }

    /// A transfer from the GS to the EE: the machine draws up to it and
    /// fetches the data itself.
    #[cfg(target_arch = "x86_64")]
    fn fetch(&mut self) {
        self.reclaim();
        self.gpu_watch();
        self.engage(self.synced);
    }

    /// Takes VU1 back from its thread with everything it still owes.
    fn vu1_quiesce(&mut self) {
        #[cfg(target_arch = "x86_64")]
        {
            let b = &mut self.bus;
            if let Some(ahead) = &mut b.vu1_ahead {
                let stop = ahead.drain(&mut b.vu1, &mut b.gif, &mut b.vif1);
                let now = self.ee.cycles;
                if stop.is_some() { self.finish_vu(1, now, stop); }
            }
        }
    }

    pub fn insert_disc(&mut self, mut disc: Disc) {
        self.bus.cdvd.mount(&mut disc);
        self.product = disc.system_cnf().ok().and_then(|cnf| patches::product(&cnf.boot2));
        self.disc = Some(disc);
    }

    /// The product number of the disc ("SLUS-20138").
    pub fn product(&self) -> Option<&str> {
        self.product.as_deref()
    }

    /// Changes to the running game, from the next V-BLANK on. What an
    /// earlier list replaced and this one does not is put back.
    pub fn set_patches(&mut self, patches: Vec<Patch>) {
        for mut p in std::mem::replace(&mut self.patches, patches) {
            if p.enabled && !self.patches.contains(&p) {
                p.enabled = false;
                p.apply(&mut self.bus.ram);
            }
        }
    }

    pub fn patches(&self) -> &[Patch] {
        &self.patches
    }

    /// Switches the patch of that name; false when there is none.
    pub fn enable_patch(&mut self, name: &str, on: bool) -> bool {
        let found = self.patches.iter_mut().find(|p| p.name == name);
        found.map(|p| p.enabled = on).is_some()
    }

    /// Installs a boot ROM image at 0x1FC0_0000 (EE and IOP).
    pub fn set_bios(&mut self, rom: Vec<u8>) {
        self.bus.set_rom(rom);
    }

    /// Installs the EE-side HLE hook (see [`crate::hle`]).
    pub fn set_hle(&mut self, h: Box<dyn EeHle>) {
        self.bus.hle = Some(h);
    }

    /// Replaces the IOP side (the real CPU by default).
    pub fn set_iop_side(&mut self, side: Box<dyn IopSide>) {
        self.iop = side;
    }

    /// Installs a renderer. A GPU renderer replaces the one
    /// `set_renderer_gpu` would open and is attached at once while the
    /// GPU renderer is on; a non-GPU one ([`SoftwareRenderer`]) detaches
    /// and drops the current one and turns the GPU renderer off (like
    /// `set_renderer_gpu(false)`).
    pub fn install_renderer(&mut self, r: Box<dyn Renderer>) {
        self.detach();
        if r.is_gpu() {
            self.renderer = Some(r);
            if self.want_gpu {
                self.attach();
            }
        } else {
            self.renderer = None;
            self.want_gpu = false;
        }
    }

    /// Switch machines at a boot boundary without rebuilding GPU pipelines.
    /// Drain the previous field before uploading the new machine's VRAM.
    pub fn replace_machine(&mut self, mut next: Ps2) {
        self.detach();
        next.scale = self.scale;
        next.smooth_textures = self.smooth_textures;
        next.want_gpu = self.want_gpu;
        next.lazy = self.lazy;
        next.present_opts = self.present_opts;
        next.patches = std::mem::take(&mut self.patches);
        next.detailed_profile = self.detailed_profile;
        #[cfg(target_arch = "x86_64")]
        {
            if self.bus.vu1_ahead.is_some() { next.set_vu1_thread(true); }
            next.bus.pipe = self.bus.pipe.take();
            if let Some(p) = &mut next.bus.pipe { p.forget(); }
        }
        next.renderer = self.renderer.take();
        if next.want_gpu && next.renderer.is_some() {
            next.attach();
        }
        *self = next;
    }

    /// Name for dump folders (the game's title or serial); not machine
    /// state.
    pub fn set_title(&mut self, title: &str) {
        self.title = (!title.is_empty()).then(|| title.to_string());
    }

    pub fn title(&self) -> Option<&str> {
        self.title.as_deref()
    }

    pub fn refresh_rate(&self) -> f64 {
        let (num, den) = if self.video.pal { LINE_PAL } else { LINE_NTSC };
        let line_hz = EE_HZ as f64 * den as f64 / num as f64;
        let base = if self.video.pal { 312.0 } else { 262.0 };
        line_hz
            / if self.video.interlaced {
                base + 0.5
            } else {
                base
            }
    }

    pub fn frame_count(&self) -> u64 {
        self.frames
    }

    /// Takes bytes written by the guest to its stdout/stderr streams.
    pub fn take_stdout(&mut self) -> Vec<u8> {
        self.iop.take_stdout()
    }

    /// Makes `host_path` available to guest IOP services as an in-memory
    /// `host:` file. Pass paths such as `host:tests/sample.irx`.
    pub fn mount_host_file(&mut self, host_path: &str, bytes: Vec<u8>) -> Result<(), String> {
        self.iop.mount_host_file(host_path, bytes)
    }

    /// Loads and starts an IOP module on the HLE IOP side. Intended for
    /// headless IOP tests; normal guest programs use the SIF loadfile RPC.
    pub fn run_iop_module(&mut self, bytes: &[u8], path: &str, args: &[u8]) -> Result<(), String> {
        self.iop.run_iop_module(bytes, path, args)
    }

    /// The picture on screen, 0x00RRGGBB: the GPU renderer's newest
    /// finished picture (k x, after the presentation filters) while it
    /// is in use, else the native picture taken at the last V-BLANK.
    pub fn framebuffer(&self) -> (&[u32], usize, usize) {
        if let Some(p) = &self.hires {
            return (&p.pixels[..p.w * p.h], p.w, p.h);
        }
        (&self.pic[..self.pic_w * self.pic_h], self.pic_w, self.pic_h)
    }

    /// `framebuffer` without a copy, when it is a renderer's picture
    /// (None: use `framebuffer`). Drop the `Arc` soon.
    pub fn framebuffer_shared(&self) -> Option<(Arc<Vec<u32>>, usize, usize)> {
        self.hires.as_ref().map(|p| (p.pixels.clone(), p.w, p.h))
    }

    /// The high-resolution RGBA8 lease when GPU output was requested.
    #[cfg(feature="host-gpu")]
    pub fn display_texture(&self)->Option<Arc<wgpu::Texture>> {
        self.hires.as_ref()?.texture.clone()
    }

    /// The `PresentOpts::tag` that was set in the field this picture belongs
    /// to. Lazy presentation hands a picture over when the graphics card is
    /// done with it, so a front end that wants an even rhythm shows it a fixed
    /// time after its field and not on arrival.
    pub fn picture_tag(&self) -> Option<u64> {
        self.hires.as_ref().map(|p| p.tag)
    }

    /// The picture on screen at the native size (savestate thumbnails):
    /// a k x picture is boxed down (k x k averages).
    pub fn native_preview(&self) -> (Vec<u32>, usize, usize) {
        match &self.hires {
            Some(p) if p.k > 1 => box_down(&p.pixels[..p.w * p.h], p.w, p.h, p.k as usize),
            Some(p) => (p.pixels[..p.w * p.h].to_vec(), p.w, p.h),
            None => (self.pic[..self.pic_w * self.pic_h].to_vec(), self.pic_w, self.pic_h),
        }
    }

    /// Optional enhancement of magnified 3D textures in the scaled planes.
    pub fn set_smooth_textures(&mut self, enabled: bool) {
        if enabled == self.smooth_textures { return; }
        self.reclaim();
        self.smooth_textures = enabled;
        if self.attached {
            self.gpu_flush();
            if let Some(r) = self.renderer.as_mut() {
                r.set_smooth_textures(enabled);
            }
            self.gpu_check();
        }
    }

    /// Internal resolution 1..=8, live between frames (the GPU renderer
    /// draws at k x; the software renderer always draws 1x). GS memory
    /// as the game sees it stays native.
    pub fn set_scale(&mut self, k: u32) {
        if self.scale == k.clamp(1, 8) && self.bus.piped() { return; }
        self.reclaim();
        self.scale = k.clamp(1, 8);
        if self.attached {
            self.gpu_flush();
            if let Some(r) = self.renderer.as_mut() {
                r.set_scale(self.scale);
            }
            self.gpu_check();
        }
    }

    /// The scale asked for (1..=8).
    pub fn scale(&self) -> u32 {
        self.scale
    }

    /// The scale pictures are drawn at now (1 with the software renderer).
    pub fn active_scale(&self) -> u32 {
        #[cfg(target_arch = "x86_64")]
        if let Some(p) = self.bus.pipe.as_ref().filter(|p| p.on) { return p.scale.unwrap_or(self.scale); }
        if self.gpu_active() {
            self.renderer.as_ref().and_then(|r| r.actual_scale()).unwrap_or(self.scale)
        } else {
            1
        }
    }

    /// Chooses the GPU renderer (opened at the next frame: lazily, from
    /// the warm-up thread's device; falls back to software when there is
    /// no usable adapter, `AES_PS2_RENDERER=software` or a device error,
    /// see `gpu_note`) or the software reference renderer.
    pub fn set_renderer_gpu(&mut self, on: bool) {
        if on {
            if !self.want_gpu {
                self.gpu_note.clear();
            }
            self.want_gpu = true;
            if self.renderer.is_some() && !self.attached {
                self.attach();
            }
        } else {
            self.detach();
            self.want_gpu = false;
        }
    }

    /// Use a GPU window surface for scan-out, without producing a CPU
    /// framebuffer for each field. The regular renderer API remains the
    /// default for headless runs and picture verification.
    #[cfg(feature = "host-gpu")]
    pub fn set_renderer_gpu_surface(
        &mut self,
        surface: wgpu::Surface<'static>,
        width: u32,
        height: u32,
    ) -> Result<(), String> {
        self.detach();
        self.renderer = None;
        self.want_gpu = true;
        self.gpu_note.clear();
        let renderer = match gpu::GpuRenderer::open_with_surface(surface, width, height) {
            Ok(renderer) => renderer,
            Err(error) => {
                self.want_gpu = false;
                self.gpu_note = error.clone();
                return Err(error);
            }
        };
        self.renderer = Some(gpu::with_worker(renderer));
        self.attach();
        if self.gpu_active() {
            Ok(())
        } else {
            let error = self.gpu_note.clone();
            self.renderer = None;
            self.want_gpu = false;
            Err(error)
        }
    }

    #[cfg(feature = "host-gpu")]
    pub fn resize_renderer_gpu_surface(&mut self, width: u32, height: u32) {
        self.reclaim();
        if let Some(renderer) = self.renderer.as_mut() {
            renderer.resize_surface(width, height);
        }
    }

    /// True while the GPU renderer draws.
    pub fn gpu_active(&self) -> bool {
        self.attached
    }

    /// Adapter name while the GPU renderer draws, otherwise `software`.
    pub fn renderer_name(&self) -> &str {
        #[cfg(target_arch = "x86_64")]
        if let Some(p) = self.bus.pipe.as_ref().filter(|p| p.on) { return &p.name; }
        if self.attached {
            self.renderer.as_ref().map(|r| r.name()).unwrap_or("GPU")
        } else {
            "software"
        }
    }

    /// Why the GPU renderer is not drawing (no adapter, forced software,
    /// a device error); empty when nothing went wrong.
    pub fn gpu_note(&self) -> &str {
        &self.gpu_note
    }

    /// Opens the GPU and builds every kernel on a thread (call at
    /// start-up, after `gs::gpu::set_gpu_cache_dir`). While it runs, a
    /// machine with lazy presentation draws in software instead of
    /// waiting for it.
    pub fn warm_up_gpu() -> std::thread::JoinHandle<Result<String, String>> {
        #[cfg(feature = "host-gpu")]
        {
            crate::gs::gpu::warm_up_thread()
        }
        #[cfg(not(feature = "host-gpu"))]
        {
            std::thread::spawn(|| Err("built without the host-gpu feature".to_string()))
        }
    }

    /// How the GPU renderer's picture reaches `framebuffer`. Off (the
    /// default): the V-BLANK waits for its own picture (tools, tests).
    /// On: the emulation thread never waits for the GPU; the V-BLANK
    /// starts the picture and shows the newest finished one, and
    /// `refresh_picture` picks up a picture finished since. Emulation is
    /// the same either way.
    pub fn set_lazy_present(&mut self, on: bool) {
        self.lazy = on;
    }

    /// Takes over the newest picture the renderer has finished (lazy
    /// presentation). Never waits.
    pub fn refresh_picture(&mut self) {
        self.in_order = false;
        while self.take_next() {}
    }

    /// Takes over the next finished picture in the order of the fields. False:
    /// there is none. For front ends that show every one of them: from the
    /// first call on the vertical blank leaves them alone, until
    /// `refresh_picture` asks for the newest again.
    pub fn next_picture(&mut self) -> bool {
        self.in_order = true;
        self.take_next()
    }

    /// The vertical blank takes along what is ready.
    fn take_ready(&mut self) {
        while !self.in_order && self.take_next() {}
    }

    fn take_next(&mut self) -> bool {
        if !self.attached {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(p) = self.bus.pipe.as_mut().filter(|p| p.on) {
            match p.take_picture() {
                None => return false,
                Some(Some(p)) => self.show(p),
                Some(None) => self.blank_picture(),
            }
            return true;
        }
        let next = self.renderer.as_mut().and_then(|r| r.take_picture());
        let any = next.is_some();
        if let Some(p) = next { self.show(p); }
        self.gpu_check();
        any
    }

    fn show(&mut self, p: RenderedPicture) {
        let _old = self.hires.replace(p);
        #[cfg(feature = "host-gpu")]
        if let Some(old) = _old { crate::gs::gpu::recycle_scanout(old.pixels); }
    }

    /// Presentation filters of the GPU renderer (deinterlacing, field
    /// offset, smooth resampling, AA / sharpening). Front-end settings:
    /// not emulated state, never in savestates or dumps.
    pub fn set_present_opts(&mut self, o: PresentOpts) {
        self.present_opts = o;
    }

    pub fn present_opts(&self) -> PresentOpts {
        self.present_opts
    }

    /// Code that wrote `bus.gs.mem` / `clut` directly (not through the
    /// GIF) calls this so an attached GPU renderer takes them over.
    pub fn gs_memory_changed(&mut self) {
        self.reclaim();
        if self.attached {
            self.gpu_flush();
            if let Some(r) = self.renderer.as_mut() {
                r.upload_all(&self.bus.gs);
            }
            self.gpu_check();
        }
    }

    // ---- GPU renderer plumbing -------------------------------------------

    /// Opens the GPU renderer when it is wanted and not attached yet.
    fn ensure_gpu(&mut self) {
        if !self.want_gpu || self.attached {
            return;
        }
        if self.renderer.is_none() {
            if !self.gpu_note.is_empty() {
                return;
            }
            #[cfg(feature = "host-gpu")]
            {
                // The warm-up thread is still opening the device: draw in
                // software meanwhile instead of waiting for it.
                if self.lazy && crate::gs::gpu::warming() {
                    return;
                }
                match gpu::GpuRenderer::open() {
                    Ok(r) => self.renderer = Some(gpu::with_worker(r)),
                    Err(e) => {
                        self.gpu_note = e;
                        return;
                    }
                }
            }
            #[cfg(not(feature = "host-gpu"))]
            {
                self.gpu_note = "built without the host-gpu feature".into();
                return;
            }
        }
        self.attach();
    }

    fn attach(&mut self) {
        let Some(r) = self.renderer.as_mut() else {
            return;
        };
        r.set_scale(self.scale);
        r.set_smooth_textures(self.smooth_textures);
        r.upload_all(&self.bus.gs);
        self.bus.gs.local_draw = !r.owns_memory();
        self.bus.gs.events = Some(Vec::new());
        self.attached = true;
        self.last_gpu_read = None;
        self.scanned = 0;
        self.hires = None;
        self.gpu_check();
    }

    /// Back to the software renderer, with local memory written back.
    fn detach(&mut self) {
        self.reclaim();
        if !self.attached {
            return;
        }
        self.gpu_sync();
        self.bus.gs.events = None;
        self.bus.gs.local_draw = true;
        self.attached = false;
        self.scanned = 0;
        self.hires = None;
    }

    /// A device error: back to software from the last synced memory.
    fn gpu_failed(&mut self, e: String) {
        self.gpu_note = e;
        self.renderer = None;
        self.attached = false;
        self.scanned = 0;
        self.hires = None;
        self.bus.gs.events = None;
        self.bus.gs.local_draw = true;
    }

    fn gpu_check(&mut self) {
        if let Some(e) = self.renderer.as_ref().and_then(|r| r.error()) {
            self.gpu_failed(e);
        }
    }

    /// Submits the first `n` buffered events.
    fn gpu_submit(&mut self, n: usize) {
        timed!(crate::observe::Activity::Submit);
        if n == 0 || !self.attached {
            return;
        }
        let (Some(r), Some(ev)) = (self.renderer.as_mut(), self.bus.gs.events.as_mut()) else {
            return;
        };
        observe!(GpuSubmit { events: n });
        r.submit(&ev[..n]);
        ev.drain(..n);
        self.scanned = self.scanned.saturating_sub(n);
        self.gpu_check();
    }

    fn gpu_flush(&mut self) {
        let n = self.bus.gs.events.as_ref().map_or(0, |e| e.len());
        self.gpu_submit(n);
    }

    /// Submits everything and writes local memory back into `Gs` (waits
    /// for the GPU).
    fn gpu_sync(&mut self) {
        self.reclaim();
        if !self.attached {
            return;
        }
        self.gpu_flush();
        if !self.attached || self.bus.gs.local_draw {
            return;
        }
        if let Some(r) = self.renderer.as_mut() {
            r.sync_to(&mut self.bus.gs);
        }
        self.gpu_check();
    }

    /// After GIF service: a local -> host transfer reads `Gs::mem`, so
    /// the work up to its TRXDIR is drawn and synced before the first
    /// word can be read (work after it stays queued: the transfer sees
    /// memory as it was at TRXDIR). Big event buffers are submitted
    /// early.
    fn gpu_watch(&mut self) {
        #[cfg(feature = "observe")]
        struct WatchTimer(Option<std::time::Instant>, u64);
        #[cfg(feature = "observe")]
        impl Drop for WatchTimer {
            fn drop(&mut self) {
                crate::observe::gs_prep(|s| {
                    s.gpu_watch += 1;
                    s.gpu_watch_events += self.1;
                    s.gpu_watch_ns += crate::observe::since(self.0);
                });
            }
        }
        #[cfg(feature = "observe")]
        let _watch = WatchTimer(
            crate::observe::clock(),
            self.bus.gs.events.as_ref().map_or(0, |e| e.len().saturating_sub(self.scanned) as u64),
        );
        while self.attached {
            let Some(ev) = self.bus.gs.events.as_ref() else {
                return;
            };
            let from = self.scanned.min(ev.len());
            if from == 0 {
                self.queued = 0;
            }
            let hit = ev[from..].iter().position(|e| {
                self.queued += e.weight();
                matches!(e, GsEvent::Transfer { xdir: 1, .. })
            });
            match hit {
                Some(i) => {
                    self.gpu_submit(from + i + 1);
                    if self.attached && !self.bus.gs.local_draw {
                        if let Some(r) = self.renderer.as_mut() {
                            self.last_gpu_read = Some(self.frames);
                            r.sync_transfer(&mut self.bus.gs);
                        }
                        self.gpu_check();
                    }
                }
                None => {
                    self.scanned = ev.len();
                    break;
                }
            }
        }
        let batch = self.gpu_batch();
        if self.queued >= batch.enough
            && let Some(last) = self.bus.gs.events.as_ref().and_then(|e| e.last()) {
            // At high scales a forced cut inside PACKED geometry commits
            // and then reloads the same colour/Z tiles. Give the recorder
            // one further window to find a real pass boundary. Never hold
            // back a readback, a display request or an unbounded stream.
            if self.queued < batch.most
                && matches!(last, GsEvent::RunStart(_) | GsEvent::RunData(_) | GsEvent::ClutLoad { .. })
            {
                return;
            }
            if self.attached
                && let (Some(renderer), Some(events)) =
                    (self.renderer.as_mut(), self.bus.gs.events.as_mut())
                && renderer.queue_batch(events)
            {
                self.scanned = 0;
            } else {
                self.gpu_flush();
            }
        }
    }

    /// Keep a scaled colour/depth pass intact across longer bursts of
    /// geometry. A transfer to the CPU still flushes immediately, and the
    /// recorder still splits on actual texture/target hazards. A recent CPU
    /// read gives the GPU less time to finish. Submit smaller batches for
    /// this field and the next so work overlaps the EE. The read itself
    /// remains synchronous and ordered.
    fn gpu_batch(&self) -> Batch {
        let reading = self.scale >= 5
            && self.last_gpu_read.is_some_and(|last| self.frames.wrapping_sub(last) <= 1);
        let enough = if reading { GPU_FLUSH_EVENTS / 2 }
            else if self.scale < 5 { GPU_FLUSH_EVENTS }
            else { 2 * GPU_FLUSH_EVENTS };
        Batch { enough, most: if !reading && self.scale >= 7 { 4 * GPU_FLUSH_EVENTS } else { enough } }
    }

    fn take_waited(&mut self) -> u64 {
        let ns = self.renderer.as_mut().map_or(0, |r| {
            if self.measure_gpu_waits {
                self.prof.gpu_wait_breakdown += r.take_wait_breakdown();
            }
            r.take_waited()
        });
        observe!(GpuWait { ns });
        ns
    }

    /// All waiting since the last call, noted in the profile: for the GPU, or
    /// for VU1 beside the machine.
    fn count_waits(&mut self) -> u64 {
        #[cfg(target_arch = "x86_64")]
        if let Some(p) = self.bus.pipe.as_mut().filter(|p| p.on) {
            let (all, vu1) = p.take_waited();
            self.prof.vu1 += vu1;
            self.prof.gpu_wait += all - vu1;
            return all;
        }
        let waited = self.take_waited();
        self.prof.gpu_wait += waited;
        waited
    }

    /// The V-BLANK picture through the renderer; `wait` collects it now.
    fn gpu_present(&mut self, wait: bool) {
        timed!(crate::observe::Activity::Present);
        #[cfg(target_arch = "x86_64")]
        if self.bus.piped() {
            if !wait {
                self.pipe_present();
                return;
            }
            self.reclaim();
        }
        if !wait && self.attached && let Some(r) = self.renderer.as_mut()
            && r.queue_field(&mut self.bus.gs, &self.present_opts)
        {
            self.scanned = 0;
            self.take_ready();
            return;
        }
        self.gpu_flush();
        let Some(r) = self.renderer.as_mut().filter(|_| self.attached) else {
            return;
        };
        if !r.present(&self.bus.gs, &self.present_opts) {
            if r.owns_memory() { self.blank_picture(); } else { self.hires = None; }
        } else if wait {
            if let Some(p) = r.finish() {
                self.hires = Some(p);
            }
        } else {
            self.take_ready();
        }
        self.gpu_check();
    }

    fn blank_picture(&mut self) {
        self.hires = None;
        let (bw, bh) = BLANK_PICTURE;
        self.pic.clear();
        self.pic.resize(bw * bh, 0);
        self.pic_w = bw;
        self.pic_h = bh;
    }

    /// The vertical blank goes through the pipe behind the field's drawing.
    #[cfg(target_arch = "x86_64")]
    fn pipe_present(&mut self) {
        let batch = self.gpu_batch();
        let b = &mut self.bus;
        let p = b.pipe.as_mut().expect("a pipe");
        if let crate::pipe::Outcome::Home(noticed, stop) = p.field(self.synced, &b.gs, self.present_opts, batch) {
            // The EE has to see VU1 or PATH1 at the very cycle.
            p.rest = u64::MAX;
            self.reclaim();
            for (reg, value) in noticed { self.bus.gs.write_reg(reg, value); }
            if stop.is_some() { self.finish_vu(1, self.synced, stop); }
            self.gpu_check();
            return;
        }
        self.take_ready();
    }

    /// 48 kHz stereo samples for the time run since the last call: the
    /// SPU2's output with the real IOP, else silence of exactly the
    /// elapsed length (HLE IOP, or nothing produced yet).
    pub fn take_audio(&mut self) -> Vec<i16> {
        self.take_sound(crate::spu2::Spu2::take_audio)
    }

    /// The same sound before it is cut to 16 bits: a loud mix goes past them.
    /// For front ends that turn peaks down instead. Take one or the other.
    pub fn take_open_audio(&mut self) -> Vec<i32> {
        self.take_sound(crate::spu2::Spu2::take_open_audio)
    }

    fn take_sound<T: Clone + Default>(&mut self, take: fn(&mut crate::spu2::Spu2) -> Vec<T>) -> Vec<T> {
        let due = self.bus.pace.base(self.ee.cycles) / EE_PER_SAMPLE;
        let n = due.saturating_sub(self.audio_done);
        self.audio_done = due;
        if let Some(r) = self.iop.as_real() {
            let a = take(&mut r.hw.spu2.0);
            if !a.is_empty() {
                return a;
            }
        }
        vec![T::default(); n as usize * 2]
    }

    /// Pad input: `buttons` active HIGH (1 = pressed) with the
    /// `pad::BTN_*` bits; sticks 0x00 left / up .. 0xFF right / down.
    /// Pressure bytes are 0xFF for pressed buttons, 0 otherwise.
    pub fn set_pad(&mut self, port: usize, buttons: u16, lx: u8, ly: u8, rx: u8, ry: u8) {
        if port == 0 && self.real_bios() && !self.bios_fast_quantum
            && buttons & crate::pad::BTN_CROSS != 0
        {
            self.bios_fast_quantum = true;
        }
        let Some(p) = self.pads.get_mut(port) else {
            return;
        };
        let pressure = PRESSURE_ORDER.map(|b| if buttons & b != 0 { 0xFF } else { 0 });
        p.set_state(!buttons, lx, ly, rx, ry, pressure);
    }

    /// Disable per-slice timestamps during normal play. Frame totals
    /// remain available independently of component timings.
    pub fn set_detailed_profile(&mut self, enabled: bool) {
        self.detailed_profile = enabled;
    }

    /// Recompilers on (the default) or off: off runs the EE, the IOP and
    /// the VUs on their interpreters only. Both give the same results;
    /// the `ARUANPS2_INTERPRETER` environment variable sets the start-up
    /// choice.
    pub fn set_recompilers(&mut self, on: bool) {
        self.reclaim();
        #[cfg(target_arch = "x86_64")]
        {
            self.jit.set_enabled(on);
            self.bus.vu0_jit.set_enabled(on);
            self.vu_jit.set_enabled(on);
        }
        if let Some(r) = self.iop.as_real() {
            r.set_recompiler(on);
        }
    }

    pub fn take_profile(&mut self) -> Profile {
        std::mem::take(&mut self.prof)
    }

    /// How much faster than a real one the machine computes (EE, vector units
    /// and DMA), 1 to 8. The picture rate and the sound stay as they are, so
    /// games that do not finish a picture in time get more of them done.
    pub fn set_console_speed(&mut self, rate: u32) {
        let rate = u64::from(rate.clamp(1, 8));
        if rate == self.bus.pace.rate { return; }
        self.settle_iop();
        self.bus.pace.turn(rate, self.synced);
        self.bus.timers.rate = rate;
    }

    /// The console speed the patches ask for.
    pub fn wanted_console_speed(&self) -> u32 {
        self.patches.iter().filter(|p| p.enabled).map(|p| p.console).max().unwrap_or(1)
    }

    /// The most they get from the next run on. A PC that cannot keep up lets
    /// the game leave out pictures that way, as on a real console, instead
    /// of slowing everything down.
    pub fn limit_console_speed(&mut self, most: u32) {
        self.speed_limit = most.max(1);
    }

    /// The speed of the console as the patches want it, once a game runs.
    fn follow_patches(&mut self) {
        let speed = if self.bios_boot_timing() { 1 } else { self.wanted_console_speed().min(self.speed_limit) };
        if speed != self.asked_speed {
            self.asked_speed = speed;
            self.set_console_speed(speed);
        }
    }

    /// Runs one video field; returns right after V-BLANK start.
    pub fn run_frame(&mut self) {
        let t = Instant::now();
        self.ensure_gpu();
        self.run_to(u64::MAX, true);
        self.prof.total += t.elapsed().as_nanos() as u64;
        self.prof.frames += 1;
    }

    /// Runs at least `ee_cycles` EE cycles.
    pub fn run_cycles(&mut self, ee_cycles: u64) {
        let t = Instant::now();
        self.ensure_gpu();
        let end = self.ee.cycles + ee_cycles;
        self.run_to(end, false);
        self.prof.total += t.elapsed().as_nanos() as u64;
    }

    fn run_to(&mut self, end: u64, stop_at_vblank: bool) {
        self.follow_patches();
        // Public callers can edit VU memory between runs. Within dispatch
        // only MPG and bus writes change micro RAM, both bump micro_gen.
        #[cfg(target_arch = "x86_64")]
        {
            self.bus.vu0_jit.invalidate_links();
            self.vu_jit.invalidate_links();
            if let Some(worker) = &mut self.vu_worker { worker.invalidate_links(); }
            if let Some(ahead) = &mut self.bus.vu1_ahead { ahead.invalidate_links(); }
        }
        // Choose instrumentation once per field. Both specializations use
        // the same event boundaries, device order and parallelism.
        if self.detailed_profile {
            self.dispatch::<true>(end, stop_at_vblank);
        } else {
            self.dispatch::<false>(end, stop_at_vblank);
        }
        #[cfg(target_arch="x86_64")]
        self.iop.flush_scheduled();
    }

    /// Keep the short firmware schedule until Cross is pressed on pad 1.
    #[inline]
    fn bios_boot_timing(&self) -> bool {
        self.real_bios() && !self.bios_fast_quantum
    }

    #[inline]
    pub(crate) fn quantum(&self) -> u64 {
        if self.bios_boot_timing() {
            BIOS_QUANTUM
        } else {
            QUANTUM
        }
    }

    fn dispatch<const PROFILE: bool>(&mut self, end: u64, stop_at_vblank: bool) {
        loop {
            let now = self.ee.cycles;
            if now >= self.video.next {
                if self.video_event() && stop_at_vblank {
                    return;
                }
                continue;
            }
            if now >= end {
                self.settle_iop();
                return;
            }
            #[cfg(target_arch = "x86_64")]
            if self.wait.likely(self.ee.pc) && self.jit.enabled() && self.jumps.is_none()
                && self.wait.prove(&self.ee, &mut self.bus)
            {
                if self.stand::<PROFILE>(end) && stop_at_vblank { return; }
                // It may have changed its mind at once.
                if self.ee.cycles != now { continue; }
            }
            let deadline = self.service_point::<PROFILE>(now, end);
            let start = PROFILE.then(Instant::now);
            let limit = end.min(self.video.next);
            let crossed = self.execute_ee(deadline, limit);
            observe!(Slice { start: now, end:self.ee.cycles, next:self.ee.pc, crossed, deadline, limit, video:self.video.next, stop_at_vblank, kick:self.bus.kick });
            if let Some(t) = start { self.prof.ee += t.elapsed().as_nanos() as u64; }
            if crossed {
                // Keep original IOP service times, including audio and DMA.
                // Everything else was idle up to the last complete quantum.
                let at = self.ee.cycles;
                let last = now + (at - now) / self.quantum() * self.quantum();
                self.catch_up::<PROFILE>(now, deadline, last);
                if last == at { continue; }
                // Retry a failed guard or shared access with devices current
                // and the remainder of the original service interval.
                let t = PROFILE.then(Instant::now);
                #[cfg(feature="observe")]
                let retry = self.ee.cycles;
                // A failed guard can land between a whole quantum and
                // the next timer IRQ. Carry that boundary into the retry.
                let retry_end = self.service_point::<PROFILE>(last, limit);
                self.execute_ee(retry_end, last);
                observe!(Slice { start:retry, end:self.ee.cycles, next:self.ee.pc, crossed:false, deadline:retry_end, limit:last, video:self.video.next, stop_at_vblank, kick:self.bus.kick });
                if let Some(t) = t { self.prof.ee += t.elapsed().as_nanos() as u64; }
            }
            self.retire_devices::<PROFILE>(self.ee.cycles);
        }
    }

    /// The EE ran alone from `now` to `last`, a whole number of service
    /// intervals of which the first ends at `deadline`: the devices follow.
    fn catch_up<const PROFILE: bool>(&mut self, now: u64, deadline: u64, last: u64) {
        let mut tick = deadline;
        // A private EE chain cannot touch the IOP or its devices.
        // Coalesce only whole service periods through the first
        // possible wakeup. Interrupts raised at the end of that
        // period are observed by the next run, as before.
        #[cfg(target_arch="x86_64")]
        if tick<last && self.can_defer_iop() {
            let idle=self.iop.idle_cycles();
            if idle!=0 {
                let span=(idle*self.bus.pace.rate).div_ceil(self.quantum()/IOP_DIV)*self.quantum();
                tick=last.min(now+span);
            }
        }
        // Keep one large vector job in flight while retiring the
        // independent IOP intervals. Neither guest can observe
        // the vector state or kick FIFO before this join.
        #[cfg(target_arch="x86_64")]
        let parallel = self.vu_iop_overlap && last.saturating_sub(tick) >= 1024
            && self.bus.vu1.running() && self.vu_jit.enabled()
            && self.bus.vu1.cycle < last && self.bus.vu1_end.is_none()
            && !self.bus.dmac.ch[dmac::CH_SIF0].running()
            && !self.bus.dma_reaches_vu1();
        #[cfg(target_arch="x86_64")]
        if parallel {
            if self.vu_worker.is_none() { self.vu_worker = crate::vujit::Worker::open(); }
            if let Some(worker) = &mut self.vu_worker {
                let generation = self.bus.micro_gen[1];
                worker.begin(&mut self.bus.vu1, &mut self.bus.gif, last, generation);
            }
        }
        while tick < last {
            if self.bus.dmac.ch[dmac::CH_SIF0].running() {
                self.retire_devices::<PROFILE>(tick);
            } else {
                self.dispatch_iop::<PROFILE>(tick);
            }
            tick += self.quantum();
        }
        #[cfg(target_arch="x86_64")]
        if parallel && let Some(worker) = &mut self.vu_worker {
            let stop = worker.finish(&mut self.bus.vu1, &mut self.bus.gif);
            self.finish_vu(1, last, Some(stop));
        }
        self.retire_devices::<PROFILE>(last);
    }

    /// The EE stands in a loop that repeats itself (see [`wait`]): the
    /// devices go on to the first service point at which it may see
    /// something new, `end`, or the start of a V-BLANK (returns true).
    #[cfg(target_arch = "x86_64")]
    fn stand<const PROFILE: bool>(&mut self, end: u64) -> bool {
        let start = self.ee.cycles;
        let mut now = start;
        let mut vblank = false;
        while now < end && !vblank {
            if now >= self.video.next {
                vblank = self.video_event();
                continue;
            }
            let (int0, int1) = (self.bus.intc.int0(), self.bus.dmac.int1());
            if self.ee.sample_lines(int0, int1)
                || !self.wait.holds(now, &mut self.bus, &self.ee.scratchpad[..]) { break; }
            let left = self.wait.limit.saturating_sub(now - start);
            let mut deadline = self.service_point::<PROFILE>(now, end);
            // The loop may watch VIF1 work off what it has.
            let edge = self.bus.pipe.as_ref().filter(|p| p.on && self.wait.devices).map_or(u64::MAX, |p| p.edge(now));
            deadline = deadline.min(edge);
            if deadline - now > left { break; }
            // A register that may change in the middle of the slice.
            if self.wait.reads_gif() && self.bus.kicks_pending() { break; }
            let mut last = deadline;
            if self.wait.calls() {
                // The EE completes the call it is in.
                last = start + self.wait.stop(deadline - start);
            } else if !(self.wait.devices && self.bus.vu1.running()) {
                // Nothing the EE could see happens for whole service
                // intervals: the same window a native chain may cross.
                let limit = end.min(self.video.next).min(now + left).min(edge);
                let horizon = self.native_horizon(deadline, limit);
                last = last.max(now + (horizon - now) / self.quantum() * self.quantum());
            }
            self.bus.kick = false;
            self.wait.store(last - start, &mut self.bus, &mut self.ee.scratchpad[..]);
            if last > deadline && !self.wait.calls() {
                self.catch_up::<PROFILE>(now, deadline, last);
            } else {
                self.retire_devices::<PROFILE>(last);
            }
            now = last;
        }
        self.wait.finish(now - start, &mut self.ee, &mut self.bus);
        observe!(EeWait { start, end: now });
        vblank
    }

    /// The machine follows VU1 to the very end of a program that holds VIF1,
    /// see [`Ps2::service_point`].
    #[inline]
    fn knows_vu1_end(&self) -> bool {
        #[cfg(feature = "debug")]
        if self.bus.ram.debug.is_some() { return false; }
        #[cfg(target_arch = "x86_64")]
        if let Some(a) = &self.bus.vu1_ahead { return a.out; }
        // A D / T stop has to be seen at its own time.
        !self.bus.vu1.de && !self.bus.vu1.te
    }

    /// The next service point. While a program on VU1 is all that VIF1 and
    /// the DMA wait for, nothing moves but the packets it kicks before its
    /// end, and the stream goes on at that very cycle: VU1 runs first, and
    /// its end is a service point. So is each kick the EE can notice; the
    /// others go through with the next one, or when the EE looks at the GIF
    /// (`Bus::deliver_kicks`), as no other path draws meanwhile.
    #[inline]
    fn service_point<const PROFILE: bool>(&mut self, now: u64, end: u64) -> u64 {
        let deadline = self.ee_deadline(now, end);
        if !self.bus.vu1.running() || !self.bus.dma_held_by_vu1() || !self.knows_vu1_end() { return deadline; }
        let start = PROFILE.then(Instant::now);
        let at = self.vu1_event_before(deadline);
        if let Some(t) = start { self.prof.vu1 += t.elapsed().as_nanos() as u64; }
        at.map_or(deadline, |at| at.clamp(now + 1, deadline))
    }

    fn vu1_event_before(&mut self, deadline: u64) -> Option<u64> {
        let all = self.bus.gif.queues() || self.bus.gs.stalled();
        #[cfg(target_arch = "x86_64")]
        if let Some(ahead) = &mut self.bus.vu1_ahead { return ahead.event_before(deadline, all); }
        let b = &mut self.bus;
        if b.vu1_end.is_none() && b.vu1.cycle < deadline {
            timed!(crate::observe::Activity::VU1);
            let budget = deadline - b.vu1.cycle;
            let (vu, generation) = (&mut b.vu1, b.micro_gen[1]);
            #[cfg(target_arch = "x86_64")]
            let jit = &mut self.vu_jit;
            let stop = b.gif.ahead(|gif| {
                let mut host = Vu1Host { gif };
                #[cfg(target_arch = "x86_64")]
                return jit.run_generation(vu, &mut host, budget, generation);
                #[cfg(not(target_arch = "x86_64"))]
                { let _ = generation; vu.run(budget, &mut host) }
            });
            #[cfg(feature = "observe")]
            crate::observe::flush_kicks();
            if stop == VuStop::Ended {
                b.vu1_end = Some((b.vu1.cycle.min(deadline), b.vu1.tpc));
                b.vu1.resume();
            }
        }
        let kick = b.gif.next_stop(deadline, all).map(|k| k + 1);
        kick.or(b.vu1_end.map(|e| e.0))
    }

    #[inline]
    fn live_sif1(&self) -> bool {
        self.bus.dmac.ch[dmac::CH_SIF1].running() && self.iop.sif1_receiving()
    }

    #[inline]
    fn ee_deadline(&self, now: u64, end: u64) -> u64 {
        // Service the VIF1 stream at most one 16-QW FIFO ahead of
        // the EE. Otherwise a producer reusing a small DMA buffer can
        // overwrite its contents before the first transfer sees them.
        let quantum = if !self.bus.piped() && self.bus.dmac.ch[dmac::CH_VIF1].running()
            && self.bus.dmac.runnable(dmac::CH_VIF1) {
            let b=&self.bus;
            // When the FIFO is full and the head command waits for
            // VU1, DMA cannot sample another buffer until VU1 stops.
            // Keep the normal scheduler ceiling and all video deadlines.
            if b.dma_held_by_vu1() && self.knows_vu1_end() {
                self.quantum()
            } else if b.dmac.fed != 0 && b.dma_requests() == 1 << dmac::CH_VIF1 {
                // The FIFO's worth after what VIF1 has already.
                ((b.dmac.fed + crate::vif::VIF1_FIFO_QW as u32) as u64 * crate::timer::EE_PER_BUSCLK).min(self.quantum())
            } else {
                crate::vif::VIF1_FIFO_QW as u64 * crate::timer::EE_PER_BUSCLK
            }
        } else {
            self.quantum()
        };
        // After the firmware switches to game timing, bus turns and
        // timer IRQs must also cut polling loops inside stand().
        let quantum = if self.bios_boot_timing() {
            quantum
        } else {
            self.bus.dma_service_limit(quantum).min(self.bus.timers.interrupt_distance().max(1))
        };
        // Apply the tightest deadline when multiple sources overlap.
        let quantum = if self.live_sif1() {
            quantum.min((crate::sif::SIF_FIFO_WORDS as u64 / 4) * crate::timer::EE_PER_BUSCLK)
        } else { quantum };
        let deadline = end.min(self.video.next).min(now.saturating_add(quantum));
        #[cfg(target_arch = "x86_64")]
        if let Some(p) = self.bus.pipe.as_ref().filter(|p| p.on) { return deadline.min(p.next.max(now + 1)); }
        deadline
    }

    #[cfg(test)]
    pub(crate) fn test_ee_deadline(&mut self, now:u64, end:u64)->u64 {
        let old=self.video.next;
        self.video.next=end.saturating_add(self.quantum());
        let result=self.ee_deadline(now,end);
        self.video.next=old;
        result
    }

    #[cfg(target_arch="x86_64")]
    #[inline]
    fn can_defer_iop(&self)->bool {
        let b=&self.bus;
        !b.sif.sbus_to_iop && b.sif.fifo1.is_empty() && b.sif.fifo0.is_empty()
            && self.iop.cycles()==b.pace.base(self.synced)/IOP_DIV && b.cdvd.quiescent()
    }

    /// Only private EE work can cross the next device boundary. Exclude
    /// any producer that can touch EE memory, start a VU or change IRQs.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn native_horizon(&self, end: u64, limit: u64) -> u64 {
        let b = &self.bus;
        let now = self.synced;
        // An independent VU1 program can run as one batch up to the
        // next event when its completion cannot signal the EE. The JIT
        // stops at device reads before crossing this window.
        let piped = b.pipe.as_ref().filter(|p| p.on);
        let vu_visible = b.vu1.running()
            && b.intc.mask & ((1 << intc::INT_VU1) | (1 << intc::INT_GS)) != 0;
        // Keep a single list of guards. Observers see concurrent blockers,
        // while ordinary dispatch retains short-circuit evaluation.
        macro_rules! blocked {
            ($($gate:expr),+ $(,)?) => {{
                #[cfg(feature="observe")]
                {
                    let blocked = [$($gate),+];
                    observe!(Gates { dma:b.dma_requests() as u32, blocked });
                    blocked.into_iter().any(|v| v)
                }
                #[cfg(not(feature="observe"))]
                { $($gate)||+ }
            }};
        }
        if blocked!(
            limit <= end, end.saturating_sub(now) != self.quantum(), b.vu0.running(), vu_visible,
            b.dma_requests() != 0, b.ipu.converting(), !b.vif0.no_work(), piped.is_none() && !b.vif1.no_work(),
            b.gif.queued(), b.gif.vif_mask != b.vif1.mskpath3, b.vif0.irq, b.vif1.irq,
            b.sif.sbus_to_ee, !b.sif.fifo1.is_empty(), b.gs.irq() != self.gs_irq, b.trace.is_some(),
            !self.iop.fifo_signalling(), self.attached && b.gs.events.as_ref().is_some_and(|ev| ev.len() != self.scanned),
        ) { return end; }
        // IOP data delivered at the first service point can first reach
        // EE RAM via a sleeping SIF0 at the *following* DMA pump.
        let wake = if b.dmac.ch[dmac::CH_SIF0].running() {
            let idle=if limit>end+self.quantum() && self.can_defer_iop() {
                self.iop.idle_cycles()
            } else {0};
            end.saturating_add(self.quantum().max((idle*b.pace.rate).div_ceil(self.quantum()/IOP_DIV)*self.quantum()))
        } else { limit };
        let wake = wake.min(piped.map_or(u64::MAX, |p| p.next));
        wake.min(limit).min(now.saturating_add(b.timers.interrupt_distance())).max(end)
    }

    #[inline]
    fn step_ee(&mut self, slice_end: u64) {
        timed!(crate::observe::Activity::Interpreter);
        observe!(EeStep { pc: self.ee.pc, cycle: self.ee.cycles });
        self.bus.ee_now = self.ee.cycles;
        // A non-interlocked COP2 transfer can occur within a running
        // program. Let earlier pairs consume the old register values first.
        // An interlocked transfer still waits for the end below.
        if self.bus.vu0.running() && self.bus.vu0.cycle < self.ee.cycles {
            self.run_vu(0, self.ee.cycles);
        }
        if self.ee.try_step(&mut self.bus) == 0 {
            observe!(Cop2Wait { pc:self.ee.pc });
            #[cfg(feature="debug")]
            if let Some(h) = &mut self.bus.ram.debug { h.stalled = true; }
            // Only COP2 interlocks suspend issue. Catch VU0 up and
            // stop at the first event or program end, whichever is
            // earlier. Short microprograms can finish between two
            // ordinary device service points, even before this read.
            let now = self.ee.cycles;
            let deadline = self.bus.hle.as_ref().map_or(slice_end, |h| {
                slice_end.min(now.saturating_add(h.block_budget(&self.ee.r)))
            });
            let limit = now + self.ee.interlock_budget(deadline) as u64;
            let elapsed = self.bus.await_vu0(now, limit);
            if elapsed != 0 { self.ee.wait_cop2(elapsed as u32); }
        }
    }

    #[inline]
    fn execute_ee(&mut self, slice_end: u64, _limit: u64) -> bool {
        timed!(crate::observe::Activity::Ee);
        observe!(EeRun { pc: self.ee.pc, cycle: self.ee.cycles, deadline: slice_end });
        self.bus.kick = false;
        #[cfg(target_arch = "x86_64")]
        let mut horizon = self.native_horizon(slice_end, _limit);
        #[cfg(target_arch = "x86_64")]
        observe!(Horizon { deadline: slice_end, horizon, limit: _limit, dma_requests: self.bus.dma_requests() as u32 });
        self.lend_iop_ram();
        if self.jumps.is_some() {
            while self.ee.cycles < slice_end && !self.bus.kick {
                let pc = self.ee.pc;
                self.step_ee(slice_end);
                let to = self.ee.pc;
                if to != pc.wrapping_add(4) && to != pc && let Some(j) = &mut self.jumps {
                    j.note(pc, to);
                }
            }
        } else {
            while self.ee.cycles < slice_end && !self.bus.kick {
                #[cfg(target_arch = "x86_64")]
                // Native blocks require at least two cycles. Skip
                // dispatch on a single-cycle tail, including its PC
                // lookup and timer setup. step_ee still polls IRQs. The
                // built-in kernel's idle address has no code to run.
                let idle = matches!(self.ee.pc, crate::kernel::K_IDLE | crate::kernel::K_HALT) && self.bus.hle.is_some();
                #[cfg(target_arch = "x86_64")]
                if idle && self.jit.enabled() {
                    let (n, extra) = self.bus.hle.as_ref().map_or((0, 0), |h| h.idle_steps(&self.ee.r, slice_end));
                    if n != 0 && self.ee.idle(n, extra, self.bus.intc.int0(), self.bus.dmac.int1()) { continue; }
                }
                if !idle && horizon > self.ee.cycles + 1 {
                    // VU1 beside the EE: a job for the rest of the slice on
                    // the worker thread, started with the window's first
                    // native call and joined before the window returns (the
                    // loop refuses every VU1-observable read meanwhile).
                    let eligible = self.vu_overlap && self.bus.vu1.running() && !self.bus.vu0.running()
                        && self.bus.vu1_end.is_none()
                        && slice_end.saturating_sub(self.bus.vu1.cycle) >= OVERLAP_LEAST
                        && self.vu_jit.enabled();
                    if eligible && self.vu_worker.is_none() {
                        self.vu_worker = crate::vujit::Worker::open();
                        if self.vu_worker.is_none() { self.vu_overlap = false; }
                    }
                    #[cfg(feature="observe")]
                    let from = (self.ee.pc, self.ee.cycles, crate::observe::clock());
                    let worker = if eligible { self.vu_worker.as_mut() } else { None };
                    let (done, stop) = self.jit.run_window_job(
                        &mut self.ee,
                        &mut self.bus,
                        slice_end,
                        &mut horizon,
                        worker,
                    );
                    observe!(Window {pc:from.0, next:self.ee.pc, start:from.1, end:self.ee.cycles, deadline:slice_end, done, delay:self.ee.in_delay, kick:self.bus.kick, ns:crate::observe::since(from.2)});
                    if let Some(stop) = stop {
                        // The job ran VU1 to the slice end (or stopped it):
                        // same retirement as `run_vu` would give at this
                        // point, with the job's stop reason.
                        self.finish_vu(1, self.ee.cycles, Some(stop));
                    }
                    if horizon > slice_end && self.ee.cycles > slice_end {
                        self.lend_iop_ram();
                        return true;
                    }
                    if done { continue; }
                }
                let mut from = self.ee.pc;
                self.step_ee(slice_end);
                #[cfg(target_arch="x86_64")]
                {
                    // On through cold code to the next jump or translation.
                    if self.jit.take_cold() {
                        while self.ee.cycles < slice_end && !self.bus.kick && self.ee.pc == from.wrapping_add(4)
                            && (self.ee.in_delay || !self.jit.translated(self.ee.pc))
                        {
                            from = self.ee.pc;
                            self.step_ee(slice_end);
                        }
                    }
                    if self.ee.pc != from.wrapping_add(4) { self.jit.arrived = self.ee.pc; }
                    if horizon > slice_end && !self.bus.kick && self.ee.cycles < slice_end {
                        // Revalidate after an instruction that could enable DMA
                        // or reschedule a timer. Deadlines use last device time.
                        horizon = self.native_horizon(slice_end, _limit);
                    }
                }
            }
        }
        self.lend_iop_ram();
        false
    }

    /// Moves the real IOP's RAM into the EE's map for one EE slice and
    /// back (a pointer swap; called before and after the slice).
    fn lend_iop_ram(&mut self) {
        if let Some(r) = self.iop.as_real() {
            std::mem::swap(&mut r.hw.ram, &mut self.bus.iop_ram);
        }
    }

    /// Brings every unit up to the EE's clock.
    fn retire_devices<const PROFILE: bool>(&mut self, now: u64) {
        timed!(crate::observe::Activity::Retire);
        observe!(Retire { cycle: now });
        let dt = now - self.synced;
        self.synced = now;
        self.bus.now = now;
        // The EE may have asked for VU1 itself meanwhile.
        #[cfg(target_arch = "x86_64")]
        if self.bus.pipe.as_ref().is_some_and(|p| p.renderer.is_some()) { self.reclaim(); }
        let b = &mut self.bus;
        let tirq = b.timers.advance(dt);
        raise_timers(b, tirq);

        let start = PROFILE.then(Instant::now);
        self.run_vu(0, now);
        let vu_start = PROFILE.then(Instant::now);
        if let (Some(a), Some(b)) = (start, vu_start) {
            self.prof.vu0 += (b - a).as_nanos() as u64;
        }

        // SIF can exchange FIFO data with the IOP during the DMA pump.
        // A sleeping SIF0 cannot transfer this slice. Hold new words
        // until after the pump so it wakes on the next slice as usual.
        let iop_start = self.prof.iop;
        #[cfg(target_arch = "x86_64")]
        // Creating an EE worker does not opt into per-IOP-interval jobs.
        if self.vu_iop_overlap && self.vu_worker.is_none() {
            self.vu_worker = crate::vujit::Worker::open();
            self.vu_iop_overlap = self.vu_worker.is_some();
        }
        #[cfg(target_arch = "x86_64")]
        let overlap = self.vu_iop_overlap && self.vu_jit.enabled()
            && self.bus.vu1.running() && self.bus.vu1.cycle.saturating_add(1024) <= now
            && self.bus.vu1_end.is_none()
            && self.bus.dma_requests() & ((1 << dmac::CH_SIF0)
                | (1 << dmac::CH_SIF1) | (1 << dmac::CH_SIF2)) == 0;
        #[cfg(not(target_arch = "x86_64"))]
        let overlap = false;
        #[cfg(target_arch = "x86_64")]
        if overlap {
            let b = &mut self.bus;
            let generation = b.micro_gen[1];
            self.vu_worker.as_mut().unwrap().begin(&mut b.vu1, &mut b.gif, now, generation);
            self.dispatch_iop::<PROFILE>(now);
            let b = &mut self.bus;
            let stop = self.vu_worker.as_mut().unwrap().finish(&mut b.vu1, &mut b.gif);
            self.finish_vu(1, now, Some(stop));
        }
        if !overlap && !self.bus.piped() { self.run_vu(1, now); }
        observe!(Devices {start:now-dt,end:now,overlap});
        let dma_start = PROFILE.then(Instant::now);
        if let (Some(a), Some(b)) = (vu_start, dma_start) {
            // Account for the critical path once, charging only exposed
            // worker time after the overlapping IOP interval.
            self.prof.vu1 += ((b - a).as_nanos() as u64).saturating_sub(self.prof.iop - iop_start);
        }
        let incoming = overlap.then(|| std::mem::take(&mut self.bus.sif.fifo0));
        let rest = self.pump_elapsed(dt);
        if !self.bus.piped() {
            // A program the VIF just started goes to VU1's thread at once, so it
            // runs while the EE and the IOP catch up to the next service point.
            self.hand_to_thread(now);
            self.chain_vu1(now, rest);
            if self.bus.dmac.ch[dmac::CH_VIF1].running() {
                let until = self.video.next.min(now + self.quantum());
                self.bus.feed_ahead(until.saturating_sub(now) / crate::timer::EE_PER_BUSCLK);
            }
            #[cfg(target_arch = "x86_64")]
            self.engage(now);
        }
        if let Some(words) = incoming {
            debug_assert!(self.bus.sif.fifo0.is_empty());
            self.bus.sif.fifo0 = words;
        }
        if let Some(t) = dma_start {
            let elapsed = t.elapsed().as_nanos() as u64;
            let waited = self.count_waits();
            self.prof.gs += elapsed.saturating_sub(waited);
        }
        if !overlap && self.iop_due(now) { self.dispatch_iop::<PROFILE>(now); }
        self.lines();
    }

    /// While VIF1 is fed the service points lie much closer together than
    /// the IOP needs: it follows a whole service interval behind, unless
    /// the SIF has something for it.
    pub(crate) fn iop_due(&self, now: u64) -> bool {
        let b = &self.bus;
        b.pace.base(now).saturating_sub(self.iop.cycles() * IOP_DIV) * b.pace.rate >= self.quantum()
            || b.sif.sbus_to_iop || !b.sif.fifo1.is_empty() || !b.sif.fifo0.is_empty()
            || b.dma_requests() & (1 << dmac::CH_SIF0 | 1 << dmac::CH_SIF1 | 1 << dmac::CH_SIF2) != 0
    }

    /// The IOP at the last service point.
    fn settle_iop(&mut self) {
        if self.iop.cycles() < self.bus.pace.base(self.synced) / IOP_DIV {
            self.run_iop(self.synced);
            self.lines();
        }
    }

    #[inline]
    fn dispatch_iop<const PROFILE: bool>(&mut self, now: u64) {
        let start = PROFILE.then(Instant::now);
        self.run_iop(now);
        if let Some(t) = start { self.prof.iop += t.elapsed().as_nanos() as u64; }
    }

    fn pump_elapsed(&mut self, dt: u64) -> u64 {
        timed!(crate::observe::Activity::Pump);
        let b = &mut self.bus;
        b.dmac.frac += dt * dmac::QW_PER_BUSCLK;
        let slots = b.dmac.frac / crate::timer::EE_PER_BUSCLK;
        b.dmac.frac %= crate::timer::EE_PER_BUSCLK;
        // Conversion time passes alongside the DMA slots. Granting a whole
        // slice of it up front would let CSC overtake a PATH3 upload that
        // started first (Final Fantasy X reuses the strip buffer).
        let mut left = slots;
        while left > IPU_STEP_SLOTS && self.bus.ipu.converting() {
            self.pump_slots(IPU_STEP_SLOTS);
            left -= IPU_STEP_SLOTS;
        }
        self.pump_slots(left)
    }

    /// Returns the slots nothing asked for.
    fn pump_slots(&mut self, mut slots: u64) -> u64 {
        let b = &mut self.bus;
        b.ipu_tick(slots / dmac::QW_PER_BUSCLK);
        if b.dmac.started() & 1 << dmac::CH_IPU_TO != 0 {
            // Also right after the start, with no bus cycle gone by.
            slots = slots.saturating_sub(b.fill_ipu(&mut self.ee.scratchpad[..]));
        }
        #[cfg(target_arch = "x86_64")]
        if b.piped() { return self.pump_piped(slots); }
        // VIF FIFO writes, active DMA, XGKICK and queued GS work wake
        // the pump. Avoid servicing empty devices on each EE slice.
        let requests = b.dma_requests();
        // Re-evaluate after VU execution so an end bit or an XGKICK
        // wakes the pump on the very same scheduler boundary.
        let blocked = b.vu1.running() && b.vif1.waiting_on_vector();
        if (requests != 0 && !(blocked && requests == 1 << dmac::CH_VIF1 && b.vif1_payload_blocked()))
            || !b.vif0.no_work() || (!blocked && !b.vif1.no_work())
        {
            return self.pump(slots);
        }
        // Only the GIF can move. It drains to the next stall in one
        // call and cannot unblock a VIF waiting for a running VU.
        b.gif.vif_mask = b.vif1.mskpath3;
        if b.gif.queued() { b.gif.service(&mut b.gs); }
        else { observe!(EmptyPump { slots }); }
        if self.attached && b.gs.events.as_ref().is_some_and(|ev| ev.len() != self.scanned) {
            self.gpu_watch();
        }
        slots
    }

    /// Interrupt lines sampled after a sync.
    fn lines(&mut self) {
        timed!(crate::observe::Activity::Lines);
        let b = &mut self.bus;
        let g = b.gs.irq();
        if g && !self.gs_irq {
            b.intc.raise(intc::INT_GS);
        }
        self.gs_irq = g;
        if std::mem::take(&mut b.vif0.irq) {
            b.intc.raise(intc::INT_VIF0);
        }
        if std::mem::take(&mut b.vif1.irq) {
            b.intc.raise(intc::INT_VIF1);
        }
        if std::mem::take(&mut b.sif.sbus_to_ee) {
            b.intc.raise(intc::INT_SBUS);
            b.timers.latch_hold();
        }
    }

    fn run_vu(&mut self, unit: usize, now: u64) {
        observe!(VuService {unit:unit as u8, start:if unit==0 {self.bus.vu0.cycle} else {self.bus.vu1.cycle}, end:now});
        timed!(if unit == 0 { crate::observe::Activity::VU0 } else { crate::observe::Activity::VU1 });
        #[cfg(target_arch = "x86_64")]
        if unit == 1 && self.bus.vu1_ahead.is_some() {
            let b = &mut self.bus;
            let ahead = b.vu1_ahead.as_mut().unwrap();
            if ahead.may_leave(&b.vu1) && b.vu1.cycle < now {
                ahead.checkout(now, &mut b.vu1, b.micro_gen[1], &mut b.vif1);
            }
            let out = ahead.out;
            let stop = ahead.settle(now, &mut b.vu1, &mut b.gif, &mut b.vif1);
            if out || stop.is_some() || !b.vu1.running() {
                self.finish_vu(1, now, stop);
                return;
            }
        }
        if unit == 1 { self.bus.gif.release(now); }
        if unit == 1 && let Some((end, tpc)) = self.bus.vu1_end {
            if end > now { return; }
            self.bus.vu1_end = None;
            self.bus.vu1.halt_at(tpc);
            self.finish_vu(1, now, Some(VuStop::Ended));
            return;
        }
        let b = &mut self.bus;
        let vu = if unit == 0 { &mut b.vu0 } else { &mut b.vu1 };
        if vu.running() && vu.cycle < now {
            let budget = now - vu.cycle;
            let stop = if unit == 0 {
                b.issue_vu0(budget)
            } else {
                let mut host = Vu1Host { gif: &mut b.gif };
                #[cfg(feature = "debug")]
                if let Some(h) = &mut b.ram.debug {
                    let stop = h.run(&mut b.vu1, budget, &mut host);
                    self.finish_vu(1, now, Some(stop));
                    return;
                }
                #[cfg(target_arch = "x86_64")]
                let stop = self.vu_jit.run_generation(&mut b.vu1, &mut host, budget, b.micro_gen[1]);
                #[cfg(not(target_arch = "x86_64"))]
                let stop = b.vu1.run(budget, &mut host);
                stop
            };
            self.finish_vu(unit,now,Some(stop));
        } else if !vu.running() && vu.cycle < now && !(unit == 1 && b.vif1.waiting_on_vector()) {
            vu.idle(now - vu.cycle);
        }
    }

    fn finish_vu(&mut self, unit: usize, now: u64, result: Option<VuStop>) {
        #[cfg(feature="observe")]
        crate::observe::flush_kicks();
        let b = &mut self.bus;
        if let Some(stop) = result { b.note_stop(unit, stop); }
        // What VIF1 waits to do at the end of a program happens at the end's
        // own clock, not at the service point after it: see `chain_vu1`.
        if unit == 1 && b.vif1.waiting_on_vector() { return; }
        let vu = if unit == 0 { &mut b.vu0 } else { &mut b.vu1 };
        if !vu.running() && vu.cycle < now {
            vu.idle(now - vu.cycle);
        }
    }

    /// VU1's thread after the pump at `now`: what the VIF wrote or started.
    fn hand_to_thread(&mut self, now: u64) {
        #[cfg(target_arch = "x86_64")]
        if self.bus.vu1_ahead.is_some() {
            let b = &mut self.bus;
            let ahead = b.vu1_ahead.as_mut().unwrap();
            if b.vu1.running() { ahead.confirm(&mut b.vu1, b.micro_gen[1], &mut b.vif1); }
            ahead.forward(now, &b.vu1, &mut b.vif1);
            if ahead.may_leave(&b.vu1) {
                ahead.checkout(now, &mut b.vu1, b.micro_gen[1], &mut b.vif1);
            }
            // The program after this one, once all of its input is in.
            if ahead.out && b.vu1.running() && b.vif1.waiting_on_vector() && let Some(next) = b.vif1.next_start() {
                ahead.expect(next, b.micro_gen[1], &b.vu1);
            }
        }
    }

    /// Programs VIF1 started within the interval up to `now`, one at the end
    /// of another: each runs and ends within it, and its successor follows.
    fn chain_vu1(&mut self, now: u64, mut slots: u64) {
        while self.bus.vu1.running() && self.bus.vu1.cycle < now {
            self.run_vu(1, now);
            if self.bus.vu1.running() { return; }
            // The bus moved nothing for VIF1 before this end.
            let left = now.saturating_sub(self.bus.vu1.cycle) * dmac::QW_PER_BUSCLK / crate::timer::EE_PER_BUSCLK;
            let given = slots.min(left);
            slots -= given - self.pump_slots(given);
            self.hand_to_thread(now);
        }
        let vu = &mut self.bus.vu1;
        if !vu.running() && vu.cycle < now { vu.idle(now - vu.cycle); }
    }

    /// As [`Ps2::pump`] with VIF1's stream going to the pipe's thread: it is
    /// followed ahead of the other units, up to the next vertical blank.
    ///
    /// A list that opens PATH3's mask for a moment lets one packet through.
    /// The bus cycles before that moment are lost for PATH3, and it has its
    /// turn before the mask closes: the other units come along from one
    /// change of the mask to the next. With all the cycles since the last
    /// service point PATH3 brought several textures at once, or none when
    /// both changes were in the same step (Shinobido draws with the textures
    /// that were there before).
    #[cfg(target_arch = "x86_64")]
    fn pump_piped(&mut self, mut slots: u64) -> u64 {
        let now = self.synced;
        let v = &self.video;
        let mut horizon = now + self.quantum();
        if !v.in_hblank && v.line == v.vblank_line { horizon = horizon.min(v.next); }
        let b = &mut self.bus;
        let masks = b.path3_shares() && b.pipe.as_ref().is_some_and(|p| p.masks);
        let mut there = if masks { now.saturating_sub(slots * crate::timer::EE_PER_BUSCLK / dmac::QW_PER_BUSCLK) } else { now };
        let mut open = there < now;
        loop {
            let b = &mut self.bus;
            let p = b.pipe.as_mut().expect("a pipe");
            p.there = there;
            p.gate = None;
            let mut until = now;
            if open {
                b.walk(&mut self.ee.scratchpad[..], now, now);
                let p = b.pipe.as_mut().expect("a pipe");
                if let Some(at) = p.gate.take() { until = at.clamp(there, now); }
            }
            let part = if until == now { slots } else { slots.min((until - there) * dmac::QW_PER_BUSCLK / crate::timer::EE_PER_BUSCLK) };
            slots -= part;
            let left = self.pump_along(part, until, if until == now { horizon } else { until });
            if !self.bus.piped() { return self.pump(left + slots); }
            let p = self.bus.pipe.as_mut().expect("a pipe");
            p.turned = false;
            if until == now && p.gate.is_none() {
                p.publish();
                return left;
            }
            (there, open) = (until, true);
        }
    }

    /// All units up to `now`, until nothing moves any more or the pipe closed.
    /// Returns the slots nobody took.
    #[cfg(target_arch = "x86_64")]
    fn pump_along(&mut self, mut slots: u64, now: u64, horizon: u64) -> u64 {
        let live = self.live_sif1();
        loop {
            let mut progress = false;
            if slots > 0 && self.bus.dma_requests() != 0 {
                timed!(crate::observe::Activity::Dma);
                let used = self.bus.dma_run(&mut self.ee.scratchpad[..], slots);
                slots -= used;
                progress |= used > 0;
            }
            if live {
                let before = self.bus.sif.fifo1.len();
                if before != 0 {
                    self.drain_sif1();
                    progress |= self.bus.sif.fifo1.len() < before;
                }
            }
            progress |= vif_run(&mut self.bus, 0);
            // A copy out of VU1's memory took it home.
            if !self.bus.piped() {
                self.reclaim();
                return slots;
            }
            progress |= self.bus.walk(&mut self.ee.scratchpad[..], now, horizon);
            let b = &mut self.bus;
            b.gif.vif_mask = b.vif1.mskpath3;
            let p = b.pipe.as_mut().expect("a pipe");
            if !p.readback && b.gif.queued() { progress |= b.gif.route(&mut b.gs, p, now); }
            if p.readback {
                self.fetch();
                if !self.bus.piped() { return slots; }
                progress = true;
            }
            if !progress { return slots; }
        }
    }

    /// DMAC, VIF0 / VIF1 and GIF until nothing moves.
    fn pump(&mut self, mut slots: u64) -> u64 {
        // A final burst may retire the EE channel before the IOP sees it.
        let live = self.live_sif1();
        loop {
            let mut progress = false;
            if slots > 0 && self.bus.dma_requests() != 0 {
                timed!(crate::observe::Activity::Dma);
                let used = self.bus.dma_run(&mut self.ee.scratchpad[..], slots);
                slots -= used;
                progress |= used > 0;
            }
            if live {
                // A list can exceed the eight-quadword FIFO. Make room
                // for the next burst while there are still bus slots.
                let before = self.bus.sif.fifo1.len();
                if before != 0 {
                    self.drain_sif1();
                    progress |= self.bus.sif.fifo1.len() < before;
                }
            }
            progress |= vif_run(&mut self.bus, 0);
            let b = &mut self.bus;
            if !(b.vu1.running() && b.vif1.waiting_on_vector()) {
                progress |= vif_run(b, 1);
            }
            b.gif.vif_mask = b.vif1.mskpath3;
            if b.gif.queued() { progress |= b.gif.service(&mut b.gs); }
            if self.attached && b.gs.events.as_ref().is_some_and(|ev| ev.len() != self.scanned) {
                self.gpu_watch();
            }
            if !progress {
                break;
            }
        }
        slots
    }

    fn iop_ctx<'a>(
        bus: &'a mut Bus,
        disc: Option<&'a mut Disc>,
        pads: &'a mut [Pad; 2],
    ) -> IopCtx<'a> {
        IopCtx {
            ee_ram: &bus.ram,
            sif: &mut bus.sif,
            rom: &bus.rom,
            rom1: &bus.rom1,
            rom2: &bus.rom2,
            cdvd: Some(&mut bus.cdvd),
            disc,
            pads,
        }
    }

    fn drain_sif1(&mut self) {
        let mut ctx = Self::iop_ctx(&mut self.bus, self.disc.as_mut(), &mut self.pads);
        self.iop.drain_sif1(&mut ctx);
    }

    fn run_iop(&mut self, now: u64) {
        observe!(IopService { start:self.iop.cycles()*IOP_DIV,end:now });
        #[cfg(feature="observe")]
        if let Some(pc) = self.iop.observed_pc() { observe!(IopBoundary {pc, cycle:self.iop.cycles()}); }
        timed!(crate::observe::Activity::Iop);
        let to = self.bus.pace.base(now) / IOP_DIV;
        let mut ctx = Self::iop_ctx(&mut self.bus, self.disc.as_mut(), &mut self.pads);
        #[cfg(target_arch="x86_64")]
        self.iop.run_scheduled(to, &mut ctx);
        #[cfg(not(target_arch="x86_64"))]
        self.iop.run(to, &mut ctx);
    }

    fn start_field(&mut self) {
        let v = &mut self.video;
        v.pal = (self.bus.gs.smode1 >> 13) & 3 == 3;
        v.interlaced = self.bus.gs.smode2 & 1 != 0;
        let base = if v.pal { 312 } else { 262 };
        let long = v.interlaced && (v.odd != LONG_FIELD_IS_EVEN);
        v.field_lines = base + long as u32;
        v.vblank_line = if v.pal {
            VBLANK_LINE_PAL
        } else {
            VBLANK_LINE_NTSC
        };
    }

    /// Processes the video event due now; true at V-BLANK start.
    fn video_event(&mut self) -> bool {
        self.settle_iop();
        #[cfg(target_arch="x86_64")]
        self.iop.flush_scheduled();
        let at = self.video.next;
        observe!(Video {cycle:at, vblank:!self.video.in_hblank && self.video.line == self.video.vblank_line});
        if self.video.in_hblank {
            self.bus.timers.hblank_end();
            self.video.in_hblank = false;
            self.video.next = self.video.line_end;
            self.video.line += 1;
            if self.video.line >= self.video.field_lines {
                self.video.line = 0;
                self.video.odd = !self.video.odd;
            }
            return false;
        }
        let mut vblank = false;
        if self.video.line == 0 {
            self.start_field();
            self.bus.intc.raise(intc::INT_VBOF);
            self.bus.timers.set_vblank(false);
            self.iop.vblank(false);
        }
        if self.video.line == self.video.vblank_line {
            self.vblank_start();
            vblank = true;
        }
        let b = &mut self.bus;
        let tirq = b.timers.hblank_start();
        raise_timers(b, tirq);
        b.gs.hsync();
        self.iop.hblank();
        let (num, den) = if self.video.pal { LINE_PAL } else { LINE_NTSC };
        let rate = self.bus.pace.rate;
        let total = self.video.frac + num * rate;
        self.video.frac = total % den;
        self.video.line_end = at + total / den;
        let hb = if self.video.pal {
            HBLANK_EE_PAL
        } else {
            HBLANK_EE_NTSC
        };
        self.video.next = at + hb * rate;
        self.video.in_hblank = true;
        self.lines();
        vblank
    }

    fn vblank_start(&mut self) {
        let b = &mut self.bus;
        b.intc.raise(intc::INT_VBON);
        b.timers.set_vblank(true);
        b.gs.vsync(self.video.odd);
        self.iop.vblank(true);
        self.take_picture();
        self.frames += 1;
        if let Some(mut h) = self.bus.hle.take() {
            h.vblank(&mut self.bus, &mut self.ee.scratchpad[..]);
            if self.bus.hle.is_none() {
                self.bus.hle = Some(h);
            }
        }
        // Switched off first: what one patch puts back, another may want.
        for on in [false, true] {
            for p in self.patches.iter().filter(|p| p.enabled == on) {
                p.apply(&mut self.bus.ram);
            }
        }
    }

    fn take_picture(&mut self) {
        let owned = self.bus.piped()
            || self.attached && self.renderer.as_ref().is_some_and(|r| r.owns_memory());
        if !owned {
            self.take_native_picture();
        }
        if self.attached {
            let t = Instant::now();
            self.gpu_present(!self.lazy);
            let waited = self.count_waits();
            self.prof.gs += (t.elapsed().as_nanos() as u64).saturating_sub(waited);
        }
    }

    /// The PCRTC picture of `Gs::mem` (the software renderer's picture).
    fn take_native_picture(&mut self) {
        let mut out = std::mem::take(&mut self.pic);
        let (w, h) = self.bus.gs.output(&mut out);
        if w == 0 || h == 0 {
            let (bw, bh) = BLANK_PICTURE;
            out.clear();
            out.resize(bw * bh, 0);
            self.pic_w = bw;
            self.pic_h = bh;
        } else {
            self.pic_w = w;
            self.pic_h = h;
        }
        self.pic = out;
    }

    // ---- savestates ----------------------------------------------------

    /// The whole machine (EE incl. TLB / scratchpad, IOP, VUs, GS memory
    /// and registers, GIF, DMAC, INTC, timers, VIFs, SIF, the picture on
    /// screen, the HLE hook's state). Not included: the boot ROM image
    /// and the disc (the front end installs them again).
    ///
    /// With the GPU renderer, its local memory is synced into `Gs` first
    /// (waits) and the picture stored is the PCRTC output of that memory:
    /// native, exactly the software renderer's, so states are the same
    /// bytes at every scale.
    pub fn save_state(&mut self) -> Vec<u8> {
        self.reclaim();
        self.vu1_quiesce();
        debug_assert!(self.bus.vu1_end.is_none() && self.bus.gif.next_kick().is_none(),
            "a run ends at or past what VU1 did ahead of it");
        if self.attached && !self.bus.gs.local_draw {
            self.gpu_sync();
            if self.attached {
                self.take_native_picture();
            }
        }
        let mut w = Writer::new();
        for &b in STATE_MAGIC {
            w.u8(b);
        }
        w.u32(STATE_VERSION);
        self.ee.save(&mut w);
        self.bus.save(&mut w);
        self.iop.save(&mut w);
        for p in &self.pads {
            p.save(&mut w);
        }
        self.video.save(&mut w);
        w.u64(self.frames);
        w.u32(self.pic_w as u32);
        w.u32(self.pic_h as u32);
        w.u32s(&self.pic[..self.pic_w * self.pic_h]);
        w.u64(self.synced);
        w.bool(self.gs_irq);
        match &self.bus.hle {
            Some(h) => {
                w.bool(true);
                h.save(&mut w);
            }
            None => w.bool(false),
        }
        self.bus.dcache.save(&mut w);
        w.bool(self.bios_fast_quantum);
        w.u64(self.bus.pace.base(self.synced));
        w.buf
    }

    /// Gzip wrapper around a raw [`Ps2::save_state`] snapshot.
    pub fn gzip_state(raw: &[u8]) -> Result<Vec<u8>, String> {
        use std::io::Write;
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder
            .write_all(raw)
            .map_err(|e| format!("savestate gzip: {e}"))?;
        encoder
            .finish()
            .map_err(|e| format!("savestate gzip: {e}"))
    }

    /// True when the snapshot was captured with the built-in IOP kernel.
    /// Those states need a BIOS-less boot. A real-BIOS snapshot needs the
    /// same BIOS dump that recorded it.
    pub fn savestate_uses_iop_kernel(data: &[u8]) -> Result<bool, String> {
        Ok(iop_kernel_snapshot(&raw_state_bytes(data)?))
    }

    /// Restores a state from [`Ps2::save_state`], or from a gzip of those
    /// bytes. A wrong magic, an old version, a truncated or corrupt state
    /// is refused with an error and the machine is left unchanged.
    pub fn load_state(&mut self, data: &[u8]) -> Result<(), String> {
        self.load_raw_state(&raw_state_bytes(data)?)
    }

    fn load_raw_state(&mut self, data: &[u8]) -> Result<(), String> {
        if data.len() < 12 || &data[..8] != STATE_MAGIC {
            return Err("not an AruanPS2 savestate".into());
        }
        let mut r = Reader::new(&data[8..]);
        let v = r.u32()?;
        if !matches!(v, 4..=STATE_VERSION) {
            return Err(format!("AruanPS2 savestate version {v} is not supported"));
        }
        let mut ee = Ee::new();
        ee.load(&mut r)?;
        let mut bus = Bus::new();
        bus.load(&mut r)?;
        let mut iop = self.iop.clone_box();
        if v >= 6 {
            iop.load(&mut r)?;
        } else {
            iop.load_legacy(&mut r)?;
        }
        let mut pads = [Pad::new(), Pad::new()];
        for p in pads.iter_mut() {
            p.load(&mut r)?;
        }
        let mut video = Video::default();
        video.load(&mut r)?;
        let frames = r.u64()?;
        let pw = r.u32()? as usize;
        let ph = r.u32()? as usize;
        let pic = r.u32s()?;
        if pw == 0 || ph == 0 || pw > 4096 || ph > 4096 || pic.len() != pw * ph {
            return Err("savestate: bad picture".into());
        }
        let synced = r.u64()?;
        let gs_irq = r.bool()?;
        let has_hle = r.bool()?;
        let hle = match (has_hle, &self.bus.hle) {
            (false, _) => None,
            (true, Some(h)) => {
                let mut h = h.clone_box();
                h.load(&mut r)?;
                Some(h)
            }
            (true, None) => return Err("savestate needs the HLE layer".into()),
        };
        if v >= STATE_VERSION_LINES {
            let now = bus.clock();
            bus.dcache.restore_state(&mut r, now)?;
        }
        let bios_fast_quantum = if v >= 7 { r.bool()? } else { false };
        // Before there was a faster console, both clocks were the same.
        let base = if v >= 8 { r.u64()? } else { synced };
        if r.remaining() != 0 {
            return Err("savestate: trailing data".into());
        }
        if synced > ee.cycles || base > synced {
            return Err("savestate: bad schedule".into());
        }
        self.reclaim();
        #[cfg(target_arch = "x86_64")]
        if let Some(mut pipe) = self.bus.pipe.take() {
            pipe.forget();
            bus.pipe = Some(pipe);
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(mut ahead) = self.bus.vu1_ahead.take() {
            let b = &mut self.bus;
            ahead.drain(&mut b.vu1, &mut b.gif, &mut b.vif1);
            ahead.rewind(synced);
            bus.vu1_ahead = Some(ahead);
        }
        bus.rom = std::mem::take(&mut self.bus.rom);
        bus.rom1 = std::mem::take(&mut self.bus.rom1);
        bus.rom2 = std::mem::take(&mut self.bus.rom2);
        bus.trace = self.bus.trace.take();
        if let Some(mut h) = hle {
            h.after_load(&mut ee, &mut bus);
            bus.hle = Some(h);
        }
        // The rate is a setting of the host, not machine state.
        bus.pace = crate::timer::Pace::at(self.bus.pace.rate, synced, base);
        bus.timers.rate = self.bus.pace.rate;
        self.ee = ee;
        self.bus = bus;
        self.iop = iop;
        self.pads = pads;
        self.video = video;
        self.frames = frames;
        self.pic = pic;
        self.pic_w = pw;
        self.pic_h = ph;
        self.hires = None;
        // The new bus draws in software until the renderer takes it over
        // again: re-upload, then show the restored picture at once.
        if self.attached {
            self.attached = false;
            self.scanned = 0;
            self.attach();
            if self.attached {
                self.gpu_present(true);
                self.take_waited();
            }
        }
        // Audio already handed out is not machine state: start counting
        // from the loaded time.
        self.audio_done = self.bus.pace.base(self.ee.cycles) / EE_PER_SAMPLE;
        self.synced = synced;
        self.gs_irq = gs_irq;
        self.bios_fast_quantum = bios_fast_quantum;
        Ok(())
    }

    // ---- reports -------------------------------------------------------

    /// EE / IOP registers and the DMAC / VIF / GIF / INTC / timer state.
    pub fn debug_report(&self) -> String {
        use aruanps2_ee::reg;
        let e = &self.ee;
        let mut s = format!(
            "frame {} line {} ({}{}) EE cycles {}\n",
            self.frames,
            self.video.line,
            if self.video.pal { "PAL" } else { "NTSC" },
            if self.video.interlaced {
                ", interlaced"
            } else {
                ""
            },
            e.cycles
        );
        s += &format!(
            "EE pc {:08X} next {:08X}{} Status {:08X} Cause {:08X} EPC {:08X} ErrorEPC {:08X} BadVAddr {:08X}\n",
            e.pc,
            e.next_pc,
            if e.in_delay { " (delay slot)" } else { "" },
            e.cop0[reg::STATUS],
            e.cop0[reg::CAUSE],
            e.cop0[reg::EPC],
            e.cop0[reg::ERROREPC],
            e.cop0[reg::BADVADDR]
        );
        if let Some(j) = &self.jumps {
            s += "EE jumps (oldest first):\n";
            for &(a, b, n) in &j.ring {
                s += &format!("  {a:08X} -> {b:08X} x{n}\n");
            }
        }
        for row in 0..16 {
            for k in 0..2 {
                let r = row * 2 + k;
                s += &format!("r{r:<2} {:032X}  ", e.gpr[r]);
            }
            s += "\n";
        }
        s += &format!("HI {:032X} LO {:032X} SA {}\n", e.hi, e.lo, e.sa);
        s += &self.iop.report();
        let b = &self.bus;
        let names: Vec<&str> = (0..15)
            .filter(|&i| b.intc.stat & (1 << i) != 0)
            .map(|i| LINE_NAMES[i])
            .collect();
        s += &format!(
            "INTC stat {:04X} mask {:04X} [{}] INT0 {} INT1 {}\n",
            b.intc.stat,
            b.intc.mask,
            names.join(" "),
            b.intc.int0(),
            b.dmac.int1()
        );
        s += &b.ipu.report();
        let d = &b.dmac;
        s += &format!(
            "DMAC CTRL {:08X} STAT {:08X} PCR {:08X} SQWC {:08X} RBSR {:08X} RBOR {:08X} STADR {:08X} ENABLE {:08X}\n",
            d.ctrl, d.stat, d.pcr, d.sqwc, d.rbsr, d.rbor, d.stadr, d.enable
        );
        for (i, ch) in d.ch.iter().enumerate() {
            s += &format!(
                "  {:<7} CHCR {:08X} MADR {:08X} QWC {:04X} TADR {:08X} ASR {:08X} {:08X} SADR {:04X}\n",
                CH_NAMES[i], ch.chcr, ch.madr, ch.qwc, ch.tadr, ch.asr[0], ch.asr[1], ch.sadr
            );
        }
        for (n, v) in [("VIF0", &b.vif0), ("VIF1", &b.vif1)] {
            s += &vif_report(n, v);
        }
        s += &format!(
            "GIF STAT {:08X} CTRL {:X} MODE {:X} owner PATH{} queues P1 {} P2 {} P3 {} TAG {:08X} {:08X} {:08X} {:08X}\n",
            b.gif.stat(),
            b.gif.ctrl,
            b.gif.mode,
            b.gif.owner,
            b.gif.p1.len(),
            b.gif.p2.len(),
            b.gif.p3.len(),
            b.gif.tag[0],
            b.gif.tag[1],
            b.gif.tag[2],
            b.gif.tag[3]
        );
        s += &format!(
            "VU0 {} tpc {:04X} cycle {}  VU1 {} tpc {:04X} cycle {}  VPU-STAT {:08X} FBRST {:08X}\n",
            if b.vu0.running() { "running" } else { "idle" },
            b.vu0.tpc,
            b.vu0.cycle,
            if b.vu1.running() { "running" } else { "idle" },
            b.vu1.tpc,
            b.vu1.cycle,
            b.vpu_stat(),
            b.fbrst()
        );
        for (i, t) in b.timers.t.iter().enumerate() {
            s += &format!(
                "T{i} COUNT {:04X} MODE {:04X} COMP {:04X} HOLD {:04X}\n",
                t.count, t.mode, t.comp, t.hold
            );
        }
        s += &format!(
            "SIF MSCOM {:08X} SMCOM {:08X} MSFLG {:08X} SMFLG {:08X} CTRL {:08X} FIFO0 {} FIFO1 {}\n",
            b.sif.mscom,
            b.sif.smcom,
            b.sif.msflg,
            b.sif.smflg,
            b.sif.ctrl,
            b.sif.fifo0.len(),
            b.sif.fifo1.len()
        );
        s += &format!(
            "GS CSR {:016X} IMR {:016X} SMODE1 {:016X} SMODE2 {:016X} PMODE {:016X}\n",
            b.gs.csr, b.gs.imr, b.gs.smode1, b.gs.smode2, b.gs.pmode
        );
        match (&self.renderer, self.attached) {
            (Some(r), true) => s += &r.report(),
            _ => s += "renderer software (1x)\n",
        }
        if !self.gpu_note.is_empty() {
            s += &format!("GPU note: {}\n", self.gpu_note);
        }
        if let Some(h) = &b.hle {
            s += &h.report();
        }
        s
    }

    // ---- for the debug dump ---------------------------------------------

    /// Writes an attached GPU renderer's local memory back into `Gs`.
    pub(crate) fn sync_gs(&mut self) {
        self.gpu_sync();
    }
}

#[test]
fn recent_gpu_read_shortens_batches_only_until_the_next_field() {
    struct Owned;
    impl Renderer for Owned {
        fn name(&self) -> &str { "readback probe" }
        fn is_gpu(&self) -> bool { true }
        fn owns_memory(&self) -> bool { true }
        fn queue_batch(&mut self, events: &mut Vec<GsEvent>) -> bool {
            events.clear();
            true
        }
    }
    let mut p = Ps2::new();
    p.install_renderer(Box::new(Owned));
    p.set_renderer_gpu(true);
    p.set_scale(8);
    let half = GPU_FLUSH_EVENTS / 2;
    let batch = |p: &mut Ps2| {
        p.bus.gs.events.as_mut().unwrap().extend((0..half).map(|_| GsEvent::Image(0)));
        p.gpu_watch();
        p.bus.gs.events.as_ref().unwrap().len()
    };
    assert_eq!(batch(&mut p), half);
    p.bus.gs.events.as_mut().unwrap().push(GsEvent::Transfer {
        xdir: 1, bitbltbuf: 0, trxpos: 0, trxreg: 1 | (1 << 32),
    });
    p.gpu_watch();
    assert_eq!(batch(&mut p), 0);
    p.frames += 1;
    assert_eq!(batch(&mut p), 0);
    p.frames += 1;
    assert_eq!(batch(&mut p), half);
}

#[test]
fn real_bios_cross_keeps_adaptive_deadlines_when_entering_the_game() {
    use crate::timer::*;
    let mut p = Ps2::new();
    p.bios_stem = Some("test".into());
    p.video.next = 8192;
    p.bus.timers.write(T_BASE + T_COMP, 23);
    p.bus.timers.write(T_BASE + T_MODE, CUE | CMPE);
    p.set_pad(1, crate::pad::BTN_CROSS, 128, 128, 128, 128);
    assert_eq!(p.ee_deadline(0, 8192), BIOS_QUANTUM);
    p.set_pad(0, crate::pad::BTN_CROSS, 128, 128, 128, 128);
    p.set_pad(0, 0, 128, 128, 128, 128);
    assert_eq!(p.quantum(), QUANTUM);
    assert_eq!(p.ee_deadline(0, 8192), 46);
}

#[test]
fn adaptive_service_catches_timer_and_short_dma_boundaries() {
    use crate::{dmac::*, timer::*};
    let mut p = Ps2::new();
    p.video.next = 8192;
    let base = p.ee_deadline(0, 8192);
    assert_eq!(base, p.quantum());
    p.bus.timers.write(T_BASE + T_COMP, 23);
    p.bus.timers.write(T_BASE + T_MODE, CUE | CMPE);
    assert_eq!(p.ee_deadline(0, 8192), 46);
    assert_eq!(p.ee_deadline(0, 9), 9);
    p.bus.timers.write(T_BASE + T_MODE, 0);
    for c in [CH_SPR_FROM, CH_SPR_TO, CH_VIF0, CH_GIF] {
        let d = &mut p.bus.dmac;
        *d = Dmac::new();
        d.write(D_CTRL, CTRL_DMAE);
        d.write(CH_BASE[c] + MADR, 0x1000);
        d.write(CH_BASE[c] + QWC, 3);
        d.write(CH_BASE[c] + CHCR, CHCR_STR | CHCR_DIR);
        d.frac = 1;
        assert_eq!(p.ee_deadline(0, 8192), 5, "channel {c}");
        if c == CH_SPR_TO {
            let ch = &mut p.bus.dmac.ch[c];
            ch.qwc = 120;
            assert_eq!(p.ee_deadline(0, 8192), 127);
            p.bus.dmac.ch[c].sadr = 0x3fc0;
            assert_eq!(p.ee_deadline(0, 8192), 7);
        }
        p.bus.dmac.write(D_ENABLEW, ENABLE_CPND);
        assert_eq!(p.ee_deadline(0, 8192), base);
    }
}

#[test]
fn live_sif1_drains_multiple_fifo_loads_before_source_reuse() {
    use crate::dmac::*;
    use crate::iop_bus::{IopView, IOP_CHCR_START, SIF_TAG_END};
    use aruanps2_iop::IopBus;

    let mut p = Ps2::new();
    let mut ctx = Ps2::iop_ctx(&mut p.bus, None, &mut p.pads);
    let hw = &mut p.iop.as_real().unwrap().hw;
    IopView { hw, ctx: &mut ctx }.write32(0x1F80_1538, IOP_CHCR_START);
    // A chain tag followed by the IOP header and sixteen payload QWs.
    let words = [TAG_END << 28 | 17, 0, 0, 0, SIF_TAG_END | 0x8000, 64, 0, 0];
    let ram = &mut p.bus.ram;
    for (i, w) in words.into_iter().chain(1..=64).enumerate() {
        let at = 0x1000 + i * 4;
        ram[at..at + 4].copy_from_slice(&w.to_le_bytes());
    }
    let d = &mut p.bus.dmac;
    d.write(D_CTRL, CTRL_DMAE);
    d.write(CH_BASE[CH_SIF1] + TADR, 0x1000);
    d.write(CH_BASE[CH_SIF1] + CHCR, MOD_CHAIN << 2 | CHCR_DIR | CHCR_STR);
    assert!(p.live_sif1());
    p.pump(64);
    assert!(!p.live_sif1());
    p.bus.ram[0x1000..0x1120].fill(0);
    assert!(!p.bus.dmac.ch[CH_SIF1].running());
    assert!(p.bus.sif.fifo1.is_empty());
    let ram = &p.iop.as_real().unwrap().hw.ram;
    for (i, w) in (1u32..=64).enumerate() {
        let at = 0x8000 + i * 4;
        assert_eq!(ram[at..at + 4], w.to_le_bytes());
    }
}

/// Averages k x k blocks (0x00RRGGBB): a k x picture at the native size.
pub fn box_down(px: &[u32], w: usize, h: usize, k: usize) -> (Vec<u32>, usize, usize) {
    let (nw, nh) = (w / k, h / k);
    if k <= 1 || nw == 0 || nh == 0 {
        return (px[..w * h].to_vec(), w, h);
    }
    let n = (k * k) as u32;
    let mut out = Vec::with_capacity(nw * nh);
    for y in 0..nh {
        for x in 0..nw {
            let (mut r, mut g, mut b) = (0u32, 0u32, 0u32);
            for j in 0..k {
                let row = &px[(y * k + j) * w + x * k..][..k];
                for &c in row {
                    r += c >> 16 & 0xFF;
                    g += c >> 8 & 0xFF;
                    b += c & 0xFF;
                }
            }
            out.push((r + n / 2) / n << 16 | (g + n / 2) / n << 8 | (b + n / 2) / n);
        }
    }
    (out, nw, nh)
}

fn vif_report(name: &str, v: &Vif) -> String {
    format!(
        "{name} STAT {:08X} ERR {:X} MARK {:04X} CYCLE {:04X} MODE {} NUM {} MASK {:08X} CODE {:08X} ITOPS {:03X} BASE {:03X} OFST {:03X} TOPS {:03X} ITOP {:03X} TOP {:03X} R {:08X?} C {:08X?} FIFO {} words\n",
        v.read(crate::vif::R_STAT),
        v.err,
        v.mark,
        v.cycle,
        v.mode,
        v.num,
        v.mask,
        v.code,
        v.itops,
        v.base,
        v.ofst,
        v.tops,
        v.itop,
        v.top,
        v.r,
        v.c,
        v.fifo.len()
    )
}

fn raise_timers(b: &mut Bus, mask: u32) {
    for i in 0..4 {
        if mask & (1 << i) != 0 {
            b.intc.raise(intc::INT_TIM0 + i);
        }
    }
}

/// One VIF run with the machine's state lent to it.
pub(crate) fn vif_run(b: &mut Bus, unit: usize) -> bool {
    if (if unit == 0 { &b.vif0 } else { &b.vif1 }).no_work() {
        return false;
    }
    #[cfg(feature = "observe")]
    let started = crate::observe::clock();
    #[cfg(feature = "observe")]
    crate::observe::gs_prep(|s| s.vif[unit] += 1);
    let p12 = b.gif.p12_busy();
    let busy = b.gif.busy();
    let p3i = b.gif.p3_image();
    let progress;
    let written;
    if unit == 0 {
        let mut env = VifEnv {
            vu: &mut b.vu0,
            path2: None,
            path2_cap: 0,
            p12_busy: p12,
            gif_busy: busy,
            p3_image: p3i,
            micro_written: None,
        };
        progress = b.vif0.run(&mut env);
        written = env.micro_written.is_some();
    } else {
        let mut env = VifEnv {
            vu: &mut b.vu1,
            path2: Some(&mut b.gif.p2),
            path2_cap: gif::PATH2_QUEUE_QW,
            p12_busy: p12,
            gif_busy: busy,
            p3_image: p3i,
            micro_written: None,
        };
        progress = b.vif1.run(&mut env);
        written = env.micro_written.is_some();
    }
    if written {
        b.micro_gen[unit] += 1;
    }
    if progress {
        b.kick = true;
    }
    #[cfg(feature = "observe")]
    crate::observe::gs_prep(|s| s.vif_ns[unit] += crate::observe::since(started));
    progress
}

/// The step a channel's start asks for may come with no bus cycle gone by.
#[test]
fn a_started_ipu_channel_fills_the_fifo_at_once() {
    use crate::dmac::*;
    let mut p = Ps2::new();
    p.bus.dmac.write(D_CTRL, CTRL_DMAE);
    p.bus.ram[0x4000..0x4004].copy_from_slice(&[0, 0, 1, 0xb3]);
    p.bus.hw_write32(crate::bus::IPU_CMD, 0);
    p.bus.hw_write32(CH_BASE[CH_IPU_TO] + MADR, 0x4000);
    p.bus.hw_write32(CH_BASE[CH_IPU_TO] + QWC, 64);
    p.bus.hw_write32(CH_BASE[CH_IPU_TO] + CHCR, CHCR_DIR | CHCR_STR);
    p.pump_elapsed(0);
    assert_eq!(p.bus.hw_read32(crate::bus::IPU_CMD), 0x1b3);
}
