//! The GS GPU renderer (`gs::gpu::GsGpu`) behind the machine's
//! [`Renderer`] seam.
//!
//! The renderer owns GS drawing while it is attached: the machine turns
//! `Gs::local_draw` off and hands it the GS event stream; local memory
//! comes back into `Gs::mem` only at the sync points (`sync_to`). Every
//! call that waits for the GPU adds its time to `waited`, so the machine
//! can report it as `gpu_wait` instead of GS work.

use std::collections::VecDeque;
use std::time::Instant;

use super::{GpuWaitBreakdown, RenderedPicture, Renderer, UNSEEN};
use crate::gs::gpu::{Crtc, GsGpu, Picture, PresentOpts};
use crate::gs::{Gs, GsEvent};

/// Pictures in flight before `present` waits for the oldest one.
const MAX_IN_FLIGHT: usize = 2;

pub struct GpuRenderer {
    g: GsGpu,
    /// Nanoseconds spent waiting for the GPU since `take_waited`.
    waited: u64,
    waits: GpuWaitBreakdown,
    /// A finished picture collected while making room in `present`.
    done: Option<Picture>,
    previous: Option<(Crtc, u16, bool)>,
}

// Double-buffered field renderers can alternate XYOFFSET by half a
// native row. Scan out both buffers on the same vertical grid. Require
// matching display timing and opposite fields so a steady offset, a mode
// change or a progressive picture never triggers the correction.
fn field_shift(previous: Option<(Crtc, u16, bool)>, c: Crtc, y: u16) -> bool {
    previous.is_some_and(|(p, old, shifted)| {
        c.interlaced() && c.field_mode() && p.smode2 == c.smode2
            && p.odd != c.odd && p.pmode == c.pmode
            && p.display1 == c.display1 && p.display2 == c.display2
            // The producer can miss a flip. Retain the proven phase
            // while scanning the very same buffer, even as parity toggles.
            && ((old & 15 == 0 && y.checked_sub(old) == Some(8))
                || (shifted && old == y && p.dispfb1 == c.dispfb1 && p.dispfb2 == c.dispfb2))
    })
}

fn shown(p: Picture) -> RenderedPicture {
    RenderedPicture {
        texture: p.texture,
        pixels: p.pixels,
        w: p.w,
        h: p.h,
        k: p.k,
        tag: p.tag,
    }
}

impl GpuRenderer {
    pub fn new(mut g: GsGpu) -> Self {
        g.measure_waits = std::env::var_os("PS2PROF_GPU_WAITS").is_some();
        GpuRenderer {
            g,
            waited: 0,
            waits: GpuWaitBreakdown::default(),
            done: None,
            previous: None,
        }
    }

    /// Opens the GPU (`GsGpu::open`): Err when there is no usable
    /// adapter or the software renderer is forced.
    pub fn open() -> Result<Self, String> {
        GsGpu::open().map(Self::new)
    }

    pub fn open_with_surface(
        surface: wgpu::Surface<'static>,
        width: u32,
        height: u32,
    ) -> Result<Self, String> {
        let mut renderer = Self::open()?;
        renderer.g.set_direct_surface(surface, width, height)?;
        Ok(renderer)
    }

    pub fn gpu(&self) -> &GsGpu {
        &self.g
    }

    fn wait<T>(&mut self, bucket: fn(&mut GpuWaitBreakdown) -> &mut u64, f: impl FnOnce(&mut GsGpu) -> T) -> T {
        let t = Instant::now();
        let v = f(&mut self.g);
        let ns = t.elapsed().as_nanos() as u64;
        self.waited += ns;
        if self.g.measure_waits {
            *bucket(&mut self.waits) += ns;
        }
        v
    }
}

impl Renderer for GpuRenderer {
    fn name(&self) -> &str {
        self.g.name()
    }

    fn is_gpu(&self) -> bool {
        true
    }

    fn owns_memory(&self) -> bool {
        true
    }

    fn upload_all(&mut self, gs: &Gs) {
        self.previous = None;
        self.g.upload_all(gs);
    }

    fn submit(&mut self, events: &[GsEvent]) {
        self.g.submit(events);
    }

    fn sync_to(&mut self, gs: &mut Gs) {
        timed!(crate::observe::Activity::Readback);
        self.wait(|w| &mut w.readback_mixed_ns, |g| g.sync_to(gs));
    }

    fn sync_transfer(&mut self, gs: &mut Gs) {
        timed!(crate::observe::Activity::Readback);
        self.wait(|w| &mut w.readback_mixed_ns, |g| g.sync_transfer(gs));
    }

    fn set_smooth_textures(&mut self, enabled: bool) {
        self.g.set_smooth_textures(enabled);
    }

    fn resize_surface(&mut self, width: u32, height: u32) {
        self.g.resize_direct_surface(width, height);
    }

    fn set_scale(&mut self, k: u32) {
        self.g.set_scale(k);
    }

    fn actual_scale(&self) -> Option<u32> {
        Some(self.g.scale())
    }

    fn present(&mut self, gs: &Gs, opts: &PresentOpts) -> bool {
        // Make room first, timed as a wait (`GsGpu::present` would wait
        // for the oldest picture itself).
        while self.g.in_flight() >= MAX_IN_FLIGHT {
            timed!(crate::observe::Activity::Scanout);
            if let Some(p) = self.wait(|w| &mut w.queue_backpressure_ns, |g| g.finish()) {
                self.done = Some(p);
            }
        }
        let c = Crtc::from_gs(gs);
        let y = (gs.regs[crate::gs::regs::XYOFFSET_1 as usize] >> 32) as u16;
        self.scan_out(c, y, opts)
    }
    fn take_picture(&mut self) -> Option<RenderedPicture> {
        let newest = self.g.take_picture().or_else(|| self.done.take());
        if newest.is_some() {
            self.done = None;
        }
        newest.map(shown)
    }

    fn finish(&mut self) -> Option<RenderedPicture> {
        let mut last = self.done.take();
        while self.g.in_flight() > 0 {
            timed!(crate::observe::Activity::Scanout);
            if let Some(p) = self.wait(|w| &mut w.scanout_mixed_ns, |g| g.finish()) {
                last = Some(p);
            }
        }
        last.map(shown)
    }

    fn error(&self) -> Option<String> {
        self.g.error()
    }

    fn take_waited(&mut self) -> u64 {
        std::mem::take(&mut self.waited)
    }

    fn take_wait_breakdown(&mut self) -> GpuWaitBreakdown {
        let mut waits = std::mem::take(&mut self.waits);
        (waits.readback_poll_ns, waits.scanout_poll_ns) = self.g.take_wait_polls();
        waits
    }

    fn report(&self) -> String {
        let (batches, prims, ops) = self.g.stats;
        format!(
            "GPU renderer {} at {}x, last submit: {batches} batches, {prims} primitives, {ops} ops, {} pictures in flight\n",
            self.g.name(),
            self.g.scale(),
            self.g.in_flight()
        )
    }
}

impl GpuRenderer {
    fn scan_out(&mut self, c: Crtc, y: u16, opts: &PresentOpts) -> bool {
        // The position a frame was copied from says more than the window
        // offset, which any later drawing leaves behind.
        let copied = self.g.copy_phase(&c).filter(|_| c.interlaced() && c.field_mode());
        let shift = !opts.field_offset && copied.unwrap_or_else(|| field_shift(self.previous, c, y));
        self.previous = Some((c, y, shift));
        let stabilize = c.interlaced() && c.field_mode() && !opts.field_offset;
        self.g.present_field(&c, opts, shift, stabilize)
    }

}

use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};

/// Reusable command buffers. Drawing comes in bursts: with two of them the
/// machine waited for a GS worker that idles most of the field.
const BUFFERS: usize = 16;
/// Pictures on their way at a time. A second one lets the machine start the
/// next field while the last is still drawn and copied back.
const PICTURES: usize = 2;

// A batch without a display can return its storage as soon as the GS has
// encoded it. Only pictures and barriers need to wait on the scanout fence.
struct Batch {
    events: Vec<GsEvent>,
    display: Option<(Crtc, u16, PresentOpts)>,
}
enum Command {
    Submit(Option<Box<GpuRenderer>>, Batch),
    Barrier,
}
enum Reply {
    Complete(Batch, Option<RenderedPicture>, Option<String>, u64),
    Idle(Box<GpuRenderer>),
}
struct Parallel {
    measure_waits: bool,
    scale: u32,
    name: String,
    tx: SyncSender<Command>,
    rx: Receiver<Reply>,
    local: Option<Box<GpuRenderer>>,
    free: Vec<Vec<GsEvent>>,
    /// Pictures on their way.
    presenting: usize,
    /// The finished ones, oldest first.
    pictures: VecDeque<RenderedPicture>,
    error: Option<String>,
    waited: u64,
    waits: GpuWaitBreakdown,
}

pub(super) fn with_worker(gpu: GpuRenderer) -> Box<dyn Renderer> {
    if std::thread::available_parallelism().map_or(1, usize::from) < 2
        || std::env::var_os("ARUANPS2_SYNC_GS").is_some()
    {
        return Box::new(gpu);
    }
    // Room for every buffer and a barrier, so no side ever blocks on a
    // send while the other one does.
    let (tx, jobs) = sync_channel(BUFFERS + 1);
    let (reply, rx) = sync_channel(BUFFERS + 1);
    // Both producers together own at most BUFFERS replies plus the barrier.
    // The GS sends all picture replies and the barrier through the reader,
    // so collecting Idle still guarantees that all prior work is drained.
    let encoded = reply.clone();
    type Read = Box<dyn FnOnce() -> (Picture, wgpu::Buffer, u64) + Send>;
    let (send, ready) = sync_channel::<(Reply, Option<Read>)>(BUFFERS + 1);
    let (recycle, spare) = sync_channel(2);
    let reader = std::thread::Builder::new().name("PS2 scanout".into()).spawn(move || {
        while let Ok((mut result, read)) = ready.recv() {
            if let (Reply::Complete(_, pic, _, poll_ns), Some(read)) = (&mut result, read) {
                let (frame, buffer, ns) = read();
                *poll_ns = ns;
                *pic = Some(shown(frame));
                let _ = recycle.try_send(buffer);
            }
            if reply.send(result).is_err() { break; }
        }
    });
    if reader.is_err() { return Box::new(gpu); }
    let worker = std::thread::Builder::new().name("PS2 GS".into()).spawn(move || {
        crate::cores::busy_thread();
        let mut active = None;
        while let Ok(job) = jobs.recv() {
            let result = match job {
                Command::Barrier => (Reply::Idle(active.take().expect("GS owner")), None),
                Command::Submit(owner, mut batch) => {
                    if owner.is_some() {
                        debug_assert!(active.is_none());
                        active = owner;
                    }
                    let g = active.as_mut().expect("GS owner");
                    if !batch.events.is_empty() {
                        g.submit(&batch.events);
                        batch.events.clear();
                    }
                    let read = batch.display.as_ref().and_then(|(display,y,opts)| {
                        while let Ok(buf) = spare.try_recv() { g.g.recycle_buffer(buf); }
                        g.scan_out(*display, *y, opts);
                        g.g.pending_scanout().map(|f| Box::new(f) as Read)
                    });
                    g.take_waited();
                    (Reply::Complete(batch, None, g.error(), 0), read)
                }
            };
            if matches!(&result.0, Reply::Complete(batch, _, _, _) if batch.display.is_none()) {
                if encoded.send(result.0).is_err() { break; }
            } else if send.send(result).is_err() { break; }
        }
    });
    if worker.is_err() { return Box::new(gpu); }
    Box::new(Parallel {
        scale: gpu.g.scale(), name: gpu.name().to_owned(), tx, rx,
        measure_waits: gpu.g.measure_waits,
        waits: GpuWaitBreakdown::default(),
        waited: 0, pictures: VecDeque::new(), local: Some(Box::new(gpu)),
        free: (0..BUFFERS).map(|_| Vec::new()).collect(), presenting: 0, error: None,
    })
}

impl Parallel {
    fn collect(&mut self, bucket: Option<fn(&mut GpuWaitBreakdown) -> &mut u64>) -> bool {
        let result = if let Some(bucket) = bucket {
            let start = Instant::now();
            timed!(crate::observe::Activity::WorkerWait);
            let ready = self.rx.recv().expect("GS worker stopped");
            let ns = start.elapsed().as_nanos() as u64;
            self.waited += ns;
            if self.measure_waits {
                *bucket(&mut self.waits) += ns;
            }
            ready
        } else {
            let Ok(ready) = self.rx.try_recv() else { return false };
            ready
        };
        match result {
            Reply::Idle(g) => self.local = Some(g),
            Reply::Complete(batch, pic, error, poll_ns) => {
                self.waits.scanout_worker_poll_ns += poll_ns;
                if batch.display.is_some() {
                    if self.pictures.len() == UNSEEN { self.pictures.pop_front(); }
                    self.pictures.extend(pic);
                    self.presenting -= 1;
                }
                self.free.push(batch.events);
                if error.is_some() { self.error = error; }
            }
        }
        true
    }

    fn enqueue(&mut self, events:&mut Vec<GsEvent>, display:Option<(Crtc,u16,PresentOpts)>) -> bool {
        while self.free.is_empty() {
            timed!(crate::observe::Activity::Queue);
            self.collect(Some(|w| &mut w.queue_backpressure_ns));
        }
        if self.error().is_some() { return false; }
        // Keep caller waits with the caller when handing the renderer back
        // to the worker before the next machine profile drain.
        if self.measure_waits && let Some(g) = self.local.as_mut() {
            self.waited += g.take_waited();
            self.waits += g.take_wait_breakdown();
        }
        let show = display.is_some();
        let events = std::mem::replace(events,self.free.pop().unwrap());
        self.tx.send(Command::Submit(self.local.take(),Batch { events, display }))
            .expect("GS worker stopped");
        // Offer work before the rendezvous. A field that
        // is ready in time is shown as early as before.
        if show {
            timed!(crate::observe::Activity::Scanout);
            while self.presenting >= PICTURES { self.collect(Some(|w| &mut w.presentation_worker_mixed_ns)); }
            self.presenting += 1;
        }
        true
    }

    fn renderer(&mut self) -> &mut GpuRenderer {
        if self.local.is_none() {
            timed!(crate::observe::Activity::Barrier);
            if self.measure_waits {
                match self.tx.try_send(Command::Barrier) {
                    Ok(()) => {}
                    Err(TrySendError::Full(barrier)) => {
                        let start = Instant::now();
                        self.tx.send(barrier).expect("GS worker stopped");
                        let ns = start.elapsed().as_nanos() as u64;
                        self.waited += ns;
                        self.waits.queue_backpressure_ns += ns;
                    }
                    Err(TrySendError::Disconnected(_)) => panic!("GS worker stopped"),
                }
            } else {
                self.tx.send(Command::Barrier).expect("GS worker stopped");
            }
            while self.local.is_none() { self.collect(Some(|w| &mut w.barrier_worker_mixed_ns)); }
        }
        self.local.as_mut().unwrap()
    }
}

impl Renderer for Parallel {
    fn name(&self) -> &str { &self.name }
    fn is_gpu(&self) -> bool { true }
    fn owns_memory(&self) -> bool { true }
    fn submit(&mut self, events: &[GsEvent]) { self.renderer().submit(events); }
    fn sync_to(&mut self, gs: &mut Gs) { self.renderer().sync_to(gs); }
    fn sync_transfer(&mut self, gs: &mut Gs) { self.renderer().sync_transfer(gs); }
    fn upload_all(&mut self, gs: &Gs) {
        self.renderer().upload_all(gs);
        self.pictures.clear();
    }
    fn set_smooth_textures(&mut self, enabled: bool) {
        self.renderer().set_smooth_textures(enabled);
    }
    fn resize_surface(&mut self, width: u32, height: u32) {
        self.renderer().resize_surface(width, height);
    }
    fn actual_scale(&self) -> Option<u32> { Some(self.scale) }
    fn set_scale(&mut self, k: u32) {
        self.renderer().set_scale(k);
        self.scale = self.renderer().g.scale();
        self.pictures.clear();
    }
    fn queues(&self) -> bool { true }
    fn queue_batch(&mut self, events:&mut Vec<GsEvent>) -> bool {
        self.enqueue(events,None)
    }
    fn queue_field(&mut self, gs:&mut Gs, opts:&PresentOpts) -> bool {
        let c = Crtc::from_gs(gs);
        let layout = super::present::layout(&c);
        if layout.w == 0 || layout.h == 0 { return false; }
        let Some(events) = gs.events.as_mut() else { return false };
        let y = (gs.regs[crate::gs::regs::XYOFFSET_1 as usize] >> 32) as u16;
        self.enqueue(events,Some((c,y,*opts)))
    }
    fn present(&mut self, gs: &Gs, o: &PresentOpts) -> bool {
        self.renderer();
        self.pictures.clear();
        self.renderer().present(gs, o)
    }
    fn take_picture(&mut self) -> Option<RenderedPicture> {
        while self.collect(None) {}
        self.pictures.pop_front().or_else(|| self.local.as_mut()?.take_picture())
    }
    fn finish(&mut self) -> Option<RenderedPicture> {
        let last = self.renderer().finish();
        let queued = self.pictures.pop_back();
        self.pictures.clear();
        last.or(queued)
    }
    fn error(&self) -> Option<String> { self.error.clone().or_else(|| self.local.as_ref()?.error()) }
    fn take_waited(&mut self) -> u64 {
        std::mem::take(&mut self.waited) + self.local.as_mut().map_or(0, |g| g.take_waited())
    }
    fn take_wait_breakdown(&mut self) -> GpuWaitBreakdown {
        let mut waits = std::mem::take(&mut self.waits);
        if let Some(g) = &mut self.local {
            waits += g.take_wait_breakdown();
        }
        waits
    }
    fn report(&self) -> String {
        self.local.as_ref().map_or_else(|| format!("GPU renderer {} at {}x (worker owns renderer)\n", self.name, self.scale), |g| g.report())
    }
}

#[test]
fn queued_readback_keeps_the_caller_wait() {
    let mut gpu = match GpuRenderer::open() {
        Ok(g) => g,
        Err(e) if e.contains("adapter") || e.contains("64-bit") || e.contains("forced") => return,
        Err(e) => panic!("{e}"),
    };
    gpu.g.measure_waits = true;
    let mut renderer = with_worker(gpu);
    renderer.sync_to(&mut Gs::new());
    renderer.queue_batch(&mut Vec::new());

    let waits = renderer.take_wait_breakdown();
    assert_eq!(renderer.take_waited(), waits.readback_mixed_ns);
    assert!(waits.readback_poll_ns > 0);
    assert!(waits.readback_poll_ns <= waits.readback_mixed_ns);
    let _ = renderer.finish();
}

#[test]
fn queued_scanout_keeps_submission_order_across_a_barrier() {
    let gpu = match GpuRenderer::open() {
        Ok(g) => g,
        Err(e) if e.contains("adapter") || e.contains("64-bit") || e.contains("forced") => return,
        Err(e) => panic!("{e}"),
    };
    let mut r = with_worker(gpu);
    let mut gs = Gs::new();
    gs.events = Some(Vec::new());
    gs.pmode = 1 | (1 << 5) | (1 << 7);
    gs.dispfb1 = 1 << 9;
    gs.display1 = (63 << 32) | (63 << 44);
    let opts = PresentOpts::default();
    for color in [0x332211, 0x665544, 0x998877] {
        gs.bgcolor = color;
        if !r.queue_field(&mut gs, &opts) {
            assert!(r.present(&gs, &opts));
        }
    }
    let final_frame = r.finish().expect("last field before barrier");
    assert_eq!(final_frame.pixels[0], 0x778899);
    assert!(r.take_picture().is_none());
    gs.bgcolor = 0xefcdab;
    if !r.queue_field(&mut gs, &opts) {
        assert!(r.present(&gs, &opts));
    }
    assert_eq!(r.finish().unwrap().pixels[0], 0xabcdef);
    assert_eq!(final_frame.pixels[0], 0x778899);
}

#[test]
fn align_only_alternating_half_row_fields() {
    let a = Crtc { smode2: 3, ..Default::default() };
    let b = Crtc { odd: true, ..a };
    assert!(field_shift(Some((a, 0x7900, false)), b, 0x7908));
    assert!(!field_shift(Some((a, 0x7908, false)), b, 0x7908));
    assert!(!field_shift(Some((a, 0x7900, false)), a, 0x7908));
    assert!(!field_shift(Some((a, 0x7900, false)), b, 0x7910));
    for mode in [0, 1, 2] {
        let p = Crtc { smode2: mode, ..a };
        let q = Crtc { smode2: mode, ..b };
        assert!(!field_shift(Some((p, 0, false)), q, 8));
    }
}

#[test]
fn repeated_scanout_keeps_phase_only_on_the_same_buffer() {
    let a = Crtc { smode2: 3, ..Default::default() };
    let b = Crtc { odd: true, dispfb2: 32, ..a };
    let held = Crtc { odd: false, ..b };
    assert!(field_shift(Some((a, 0, false)), b, 8));
    assert!(field_shift(Some((b, 8, true)), held, 8));
    assert!(field_shift(Some((held, 8, true)), b, 8));
    assert!(!field_shift(Some((b, 8, true)), a, 8));
    assert!(!field_shift(Some((b, 8, true)), held, 0));
}
