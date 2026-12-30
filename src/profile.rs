//! Host-side profiling built on [`crate::observe`] events.
//!
//! The core publishes scheduler, JIT and device events. This module keeps
//! the counters, the bounded slice trace, the live host-range map used by
//! the sampler, and the report. Nothing here enters savestates.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use crate::observe::{Activity, ChainExit, Event, Unit, GATE_NAMES};
use crate::sampler::{named_helpers, resolve, SampleBlock, SampleReport, Sampler};

const TRACE_CAP: usize = 4096;

/// Upper bounds of [`Snapshot::slice_lengths`], in EE cycles.
pub const SLICE_LENGTHS: [u64; 7] = [32, 64, 128, 256, 512, 1024, u64::MAX];

/// Names for [`Snapshot::fallback_causes`]: at most one cycle was left, the
/// window met cold code, it ended in a delay slot, or how its last chain
/// ended (`no-chain`: it ran none).
pub const FALLBACK_NAMES: [&str; 13] = [
    "tail", "cold", "delay-slot", "no-chain",
    "guard", "budget", "code-changed", "collision", "no-link", "page-mapping", "protected-store", "device", "poll",
];

/// Set while [`with_profile`] counts. Otherwise only code ranges are kept:
/// the sampler needs those of everything translated before it started.
static COUNTING: AtomicBool = AtomicBool::new(false);

/// Aggregated host measurements for one observed run.
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    #[cfg(feature = "vu-fmac")]
    pub fmac: fmac::Census,
    #[cfg(feature = "ee-products")]
    pub products: products::Products,
    pub linked_issues: u64,
    pub standalone_ee_issues: u64,
    pub chain_calls: u64,
    pub chain_exits: [u64; 9],
    pub cold: u64,
    pub windows: u64,
    pub window_fallbacks: u64,
    pub slices: u64,
    pub slices_crossed: u64,
    pub ee_steps: u64,
    pub ee_waits: u64,
    pub iop_idle: u64,
    /// Pumps skipped with nothing to do, and the DMA slots they covered.
    pub empty_pump_calls: u64,
    pub empty_pump_slots: u64,
    /// Slices by the EE cycles they ran: see [`SLICE_LENGTHS`].
    pub slice_lengths: [u64; SLICE_LENGTHS.len()],
    /// Window fallbacks by cause: see [`FALLBACK_NAMES`].
    pub fallback_causes: [u64; FALLBACK_NAMES.len()],
    pub invalidations: u64,
    pub compiles: u64,
    pub unloads: u64,
    pub vu_paths: VuPaths,
    pub vu_runs: u64,
    pub vu_commits: u64,
    pub vu_rollbacks: u64,
    pub vu_fallbacks: u64,
    pub worker_starts: u64,
    pub worker_ends: u64,
    pub worker_rollbacks: u64,
    pub replays: u64,
    pub gpu_wait_ns: u64,
    pub gpu_submits: u64,
    pub ipu_calls: u64,
    pub ipu_words: u64,
    pub ipu_ns: u64,
    pub gs_prep: crate::observe::GsPrep,
    pub time_ns: [u64; 24],
    pub gates: [u64; GATE_NAMES.len()],
    pub dma_blocked: u64,
    pub samples: SampleReport,
    pub trace: Vec<TraceEvent>,
    pub trace_truncated: bool,
}

/// VU1 non-swift path counts collected from [`Event::VuPaths`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VuPaths {
    pub fmac: u64,
    pub exact: u64,
    pub itof: u64,
    pub division: u64,
    pub flags: u64,
    pub kick: u64,
    pub commits: u64,
}

/// One retained scheduler event for a bounded field trace.
#[derive(Clone, Copy, Debug)]
pub enum TraceEvent {
    Slice {
        start: u64,
        end: u64,
        crossed: bool,
        kick: bool,
    },
    Window {
        pc: u32,
        next: u32,
        done: bool,
        ns: u64,
    },
    Chain {
        pc: u32,
        next: u32,
        issued: u32,
        reason: ChainExit,
    },
    Gates {
        blocked: [bool; GATE_NAMES.len()],
        dma: u32,
    },
}

struct Live {
    unit: Unit,
    pc: Option<u32>,
    host: usize,
    len: usize,
    marks: Vec<(u32, u32)>,
}

struct Inner {
    snap: Snapshot,
    live: Vec<Live>,
    history: Vec<SampleBlock>,
    sampler: Sampler,
    /// How the last chain of the window under way ended, and whether the
    /// window met cold code.
    last_chain: Option<ChainExit>,
    met_cold: bool,
}

impl Inner {
    fn new() -> Self {
        Self {
            snap: Snapshot::default(),
            live: Vec::new(),
            history: Vec::new(),
            sampler: Sampler::default(),
            last_chain: None,
            met_cold: false,
        }
    }

    fn remember(&mut self, range: &Live) {
        self.history.push(block_of(range));
    }

    fn record(&mut self, event: Event) {
        match event {
            Event::Code { unit, pc, host, len } => {
                self.snap.compiles += 1;
                self.live.push(Live {
                    unit,
                    pc,
                    host,
                    len,
                    marks: Vec::new(),
                });
            }
            Event::Mark { host, offset, pc } => {
                if let Some(range) = self
                    .live
                    .iter_mut()
                    .rev()
                    .find(|range| host >= range.host && host < range.host.saturating_add(range.len))
                {
                    range.marks.push((offset as u32, pc));
                }
            }
            Event::Unload { host, len } => {
                self.snap.unloads += 1;
                if let Some(i) = self
                    .live
                    .iter()
                    .position(|range| range.host == host && range.len == len)
                {
                    let range = self.live.swap_remove(i);
                    self.remember(&range);
                }
            }
            Event::Chain {
                pc,
                next,
                issued,
                reason,
                ..
            } => {
                self.snap.chain_calls += 1;
                self.snap.linked_issues += u64::from(issued);
                self.snap.chain_exits[reason as usize] += 1;
                self.last_chain = Some(reason);
                self.push_trace(TraceEvent::Chain {
                    pc,
                    next,
                    issued,
                    reason,
                });
            }
            Event::Block {
                unit: Unit::Ee,
                issued,
                ..
            } => self.snap.standalone_ee_issues += u64::from(issued),
            Event::Cold { .. } => {
                self.snap.cold += 1;
                self.met_cold = true;
            }
            Event::Window {
                pc,
                next,
                done,
                ns,
                end,
                deadline,
                delay,
                ..
            } => {
                self.snap.windows += 1;
                let (chain, cold) = (self.last_chain.take(), std::mem::take(&mut self.met_cold));
                if !done {
                    self.snap.window_fallbacks += 1;
                    let cause = if deadline.saturating_sub(end) < 2 { 0 }
                        else if cold { 1 }
                        else if delay { 2 }
                        else { chain.map_or(3, |reason| 4 + reason as usize) };
                    self.snap.fallback_causes[cause] += 1;
                }
                self.push_trace(TraceEvent::Window { pc, next, done, ns });
            }
            Event::Slice {
                start,
                end,
                crossed,
                kick,
                ..
            } => {
                self.snap.slices += 1;
                self.snap.slices_crossed += u64::from(crossed);
                let length = SLICE_LENGTHS.iter().position(|&most| end - start <= most).unwrap();
                self.snap.slice_lengths[length] += 1;
                self.push_trace(TraceEvent::Slice {
                    start,
                    end,
                    crossed,
                    kick,
                });
            }
            Event::EeStep { .. } => self.snap.ee_steps += 1,
            Event::EeWait { start, end } if end > start => self.snap.ee_waits += 1,
            Event::IopIdle { .. } => self.snap.iop_idle += 1,
            Event::EmptyPump { slots } => {
                self.snap.empty_pump_calls += 1;
                self.snap.empty_pump_slots += slots;
            }
            Event::Invalidate { .. } => self.snap.invalidations += 1,
            Event::VuPaths {
                fmac,
                exact,
                itof,
                division,
                flags,
                kick,
                commits,
            } => {
                self.snap.vu_paths.fmac += fmac;
                self.snap.vu_paths.exact += exact;
                self.snap.vu_paths.itof += itof;
                self.snap.vu_paths.division += division;
                self.snap.vu_paths.flags += flags;
                self.snap.vu_paths.kick += kick;
                self.snap.vu_paths.commits += commits;
            }
            Event::VuRun {
                commits,
                rollbacks,
                fallback,
                ..
            } => {
                self.snap.vu_runs += 1;
                self.snap.vu_commits += u64::from(commits);
                self.snap.vu_rollbacks += u64::from(rollbacks);
                self.snap.vu_fallbacks += u64::from(fallback);
            }
            Event::WorkerStart { .. } => self.snap.worker_starts += 1,
            Event::WorkerEnd { .. } => self.snap.worker_ends += 1,
            Event::WorkerRollback { .. } => self.snap.worker_rollbacks += 1,
            Event::Replay { .. } => self.snap.replays += 1,
            Event::GpuWait { ns } => self.snap.gpu_wait_ns += ns,
            Event::GpuSubmit { .. } => self.snap.gpu_submits += 1,
            Event::IpuSample { calls, words, ns } => {
                self.snap.ipu_calls += calls;
                self.snap.ipu_words += words;
                self.snap.ipu_ns += ns;
            }
            Event::Time { activity, ns } => {
                self.snap.time_ns[activity as usize] += ns;
            }
            Event::Gates { blocked, dma } => {
                for (i, hit) in blocked.iter().enumerate() {
                    self.snap.gates[i] += u64::from(*hit);
                }
                self.snap.dma_blocked += u64::from(dma != 0);
                self.push_trace(TraceEvent::Gates { blocked, dma });
            }
            _ => {}
        }
    }

    fn push_trace(&mut self, event: TraceEvent) {
        if self.snap.trace.len() < TRACE_CAP {
            self.snap.trace.push(event);
        } else {
            self.snap.trace_truncated = true;
        }
    }

    fn finish(&mut self) -> Snapshot {
        self.sampler.set_enabled(false);
        let ips = self.sampler.take_ips();
        // Live ranges first: a freed address may have been used again. They
        // stay for the next run, whose machine keeps its translations.
        let mut blocks: Vec<SampleBlock> = self.live.iter().map(block_of).collect();
        blocks.append(&mut self.history);
        let mut snap = std::mem::take(&mut self.snap);
        snap.samples = resolve(&ips, &blocks, &named_helpers());
        snap.gs_prep = crate::observe::take_gs_prep();
        snap

    }
}

fn block_of(range: &Live) -> SampleBlock {
    SampleBlock {
        unit: unit_name(range.unit),
        start_pc: range.pc.unwrap_or(0),
        host_start: range.host as u64,
        host_len: range.len as u32,
        marks: range.marks.clone(),
    }
}

fn unit_name(unit: Unit) -> &'static str {
    match unit {
        Unit::Ee => "ee",
        Unit::Iop => "iop",
        Unit::Vu0 => "vu0",
        Unit::Vu1 => "vu1",
        Unit::Macro => "macro",
        Unit::Driver => "driver",
    }
}

fn inner() -> &'static Mutex<Inner> {
    static INNER: OnceLock<Mutex<Inner>> = OnceLock::new();
    INNER.get_or_init(|| Mutex::new(Inner::new()))
}

/// Process observer used by [`with_profile`]. Keep this short.
pub fn record(event: Event) {
    if !COUNTING.load(Relaxed) && !matches!(event, Event::Code { .. } | Event::Mark { .. } | Event::Unload { .. }) {
        return;
    }
    if let Ok(mut inner) = inner().lock() {
        inner.record(event);
    }
}

/// Collect events for `run`, or with `sample` CPU samples instead: counters
/// and activity timers stay off then, as they would show up in the samples.
/// Call [`crate::observe::install`] with [`record`] once before creating
/// machines, so that code translated before `run` can be named.
pub fn with_profile<R>(sample: bool, run: impl FnOnce() -> R) -> (R, Snapshot) {
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            COUNTING.store(false, Relaxed);
            crate::observe::TIMING.store(true, Relaxed);
        }
    }
    let restore = Restore;
    {
        let mut inner = inner().lock().expect("profile lock");
        inner.snap = Snapshot::default();
        inner.history.clear();
        (inner.last_chain, inner.met_cold) = (None, false);
        inner.sampler.set_enabled(sample);
    }
    let _ = crate::observe::take_gs_prep();
    #[cfg(feature = "ee-products")]
    products::take();
    #[cfg(feature = "vu-fmac")]
    fmac::take();
    COUNTING.store(!sample, Relaxed);
    crate::observe::TIMING.store(!sample, Relaxed);
    let result = crate::observe::with_observer(record, run);
    drop(restore);
    let snap = inner().lock().expect("profile lock").finish();
    #[cfg(feature = "ee-products")]
    let snap = Snapshot { products: products::take(), ..snap };
    #[cfg(feature = "vu-fmac")]
    let snap = Snapshot { fmac: fmac::take(), ..snap };
    (result, snap)
}

impl Snapshot {
    pub fn chain_exit(&self, reason: ChainExit) -> u64 {
        self.chain_exits[reason as usize]
    }

    pub fn time(&self, activity: Activity) -> u64 {
        self.time_ns[activity as usize]
    }

    pub fn line(&self) -> String {
        format!(
            "linked={} standalone={} chains={} windows={} slices={} ee_steps={} gpu_wait_ns={} {}",
            self.linked_issues,
            self.standalone_ee_issues,
            self.chain_calls,
            self.windows,
            self.slices,
            self.ee_steps,
            self.gpu_wait_ns,
            self.samples.line()
        )
    }
}

/// Names for [`Snapshot::chain_exits`].
pub const CHAIN_EXIT_NAMES: [&str; 9] = [
    "guard",
    "budget",
    "code-changed",
    "collision",
    "no-link",
    "page-mapping",
    "protected-store",
    "device",
    "poll",
];

/// Names for [`Snapshot::time_ns`], matching [`Activity`] discriminants.
pub const ACTIVITY_NAMES: [&str; 24] = [
    "ee",
    "interpreter",
    "hle",
    "retire",
    "vu0",
    "vu1",
    "iop",
    "pump",
    "lines",
    "dma",
    "gif",
    "kick",
    "compile-ee",
    "compile-iop",
    "compile-vu",
    "compile-macro",
    "join",
    "submit",
    "present",
    "readback",
    "scanout",
    "queue",
    "barrier",
    "worker-wait",
];

#[cfg(feature = "ee-products")]
pub mod products;

#[cfg(feature = "vu-fmac")]
pub mod fmac;
