//! VU1 on its own thread, run ahead of the machine.
//!
//! When a VU1 program starts, the whole unit (registers, pipeline, both
//! memories) moves to a worker thread, which runs the program in budget-sized
//! steps and publishes how far it got. The machine keeps a stand-in unit that
//! reads as running. At each service point the machine takes the GIF packets
//! whose XGKICK pair began issuing before that point (the packets a budget run
//! to that point would have queued), and it takes the unit back at the first
//! service point past the start of the pair that ended the program (where a
//! budget run stops it). It only waits when the worker has not got that far.
//!
//! Data the VIF unpacks into VU1 memory while a program runs goes to the
//! worker stamped with its service point. A step never crosses the stamp of a
//! write the worker holds. A write for a point the worker has already passed is
//! exact when the program has neither read nor written that quadword since
//! (the worker keeps the clock of every access): games unpack into the other
//! half of a double buffer. Otherwise the program raced the VIF (it polls data
//! still arriving): the worker goes back to the program's start and runs it
//! again with every write at its stamp, no longer ahead of the machine. The
//! machine waits for that verdict before it takes anything past the write, so
//! it only ever saw packets the repeated run queues again (they are skipped).
//! A program that does so again and again (see [`Habit`]) is held behind the
//! machine's clock from its start for a while, longer each time, unless VIF1
//! waits for the program's end: nothing it could race is left then
//! (RenderWare games start a program and send the last vertices of its input
//! right behind). Whether a race is noticed depends on the speed of the
//! threads. A held program's packets and end come at the same clocks, so the
//! machine does not.
//!
//! Reads of VU1 memory or registers from the EE, VU0 or DMA take the unit back
//! at once and see the end of the program.
//!
//! While a program runs, VIF1 usually gets as far as the start of the next one
//! and waits: that program's input is complete. The worker then goes straight
//! on to it, from a copy of the unit at the end of the first program. Nothing
//! is in flight when a program ends, so its successor runs the same whenever
//! it starts, only at other clocks: the worker keeps its own clock, on which
//! it starts at once, and the machine adds the difference ([`Ahead::shift`])
//! when it reaches the start itself. Until then none of it can be seen, and a
//! machine that wants the unit in between gets the copy.
use super::*;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex};

/// Cycles per published step while VIF writes may come: the machine waits for
/// a step's end to learn whether one raced. Each step is one budget run, and
/// its last blocks run pair by pair, so without writes to answer it is as long
/// as [`LEAD`].
const STEP: u64 = 1024;
/// While more input may come for a program, the machine takes its packets and
/// its end this many cycles late, so the worker has decided on a write by the
/// time anything after it is wanted. The delay is on the machine's clock:
/// which packet comes when does not depend on the threads.
const DELAY: u64 = 2048;
/// The worker waits once it is this far ahead of the machine's clock: a
/// program polling for data must not get far ahead of its arrival.
const LEAD: u64 = 8192;
/// Cycles a program is held behind the machine's clock after races (about a
/// field), doubled whenever it soon races again, up to 64 times that.
const REST: u64 = 5_000_000;
/// It does once its races outweigh its runs. Running again behind the
/// machine's clock costs about as much as this many runs ahead of it save,
const RACE: u32 = 16;
/// and running again what started early without all of its input as this many.
const MISS: u32 = 4;

/// A program somebody waits for that has not ended after this many cycles
/// may never do: it comes back in the middle, at the machine's clock.
const ENDLESS: u64 = 1 << 21;

const EMPTY: u32 = 0;
const POSTED: u32 = 1;
const RUNNING: u32 = 2;
const DONE: u32 = 3;

/// What the programs started at one pair did so far.
#[derive(Clone, Copy, Default)]
struct Habit {
    /// Runs lately and what their races cost, in runs.
    runs: u32,
    cost: u32,
    /// Such a program starts on the machine's thread up to this clock, after
    /// a rest this long.
    resume: u64,
    rest: u64,
    /// The pair the last one ended at: where MSCNT goes on.
    end: Option<u32>,
}

struct Job {
    vu: Vu,
    id: u64,
    /// The unit as the program started: for a second run, or for undoing a
    /// start the machine never made.
    start: Vu,
    /// The program to go on with: this one is through.
    next: Option<Next>,
    /// The access clocks, while the unit is with the machine.
    touch: Option<Box<aruanps2_vu::Touch>>,
    generation: u64,
    invalidate: bool,
    /// The program stays behind the machine's clock, where no write can come
    /// late.
    held: bool,
    stop: VuStop,
    /// The program ended before the writes in [`Shared::batches`] came and
    /// raced one of them: run it again.
    replay: bool,
    /// Writes the machine applied after the end.
    applied: Writes,
}

/// A start the machine is about to make: the pair (`None` = where the last
/// program ended), TOP and ITOP.
#[derive(Clone, Copy)]
struct Next { at: Option<u32>, top: u16, itop: u16, generation: u64, invalidate: bool }

/// A program that ended, with the worker on its successor: the clock its last
/// pair began issuing at and the clock, pair, TOP and ITOP it left.
#[derive(Clone, Copy)]
struct Ended { start: u64, cycle: u64, tpc: u32, top: u16, itop: u16, stop: VuStop }

impl Ended {
    fn new(vu: &Vu, stop: VuStop) -> Self {
        Self { start: vu.pair_start, cycle: vu.cycle, tpc: vu.tpc, top: vu.top, itop: vu.itop, stop }
    }
}

/// Neighbouring quadwords the VIF unpacked, each with the words of `mask` (bit
/// k = word k) written, and where their bytes begin.
#[derive(Clone, Copy)]
struct Span { q: u16, n: u16, mask: u8, at: u32 }

/// What the VIF unpacked, one batch per service point, in order. Whole
/// spans of memory change hands: every line of these buffers was last used
/// by the other thread, so few and wide stores matter.
#[derive(Default)]
struct Writes {
    /// Per batch the machine's clock and its end in `spans`.
    marks: Vec<(u64, usize)>,
    spans: Vec<Span>,
    bytes: Vec<u8>,
}

/// One batch, or a part of one.
#[derive(Clone, Copy)]
struct Batch<'a> { spans: &'a [Span], bytes: &'a [u8] }

impl Writes {
    fn len(&self) -> usize { self.marks.len() }

    /// Batch `i`: its stamp and its spans.
    fn get(&self, i: usize) -> Option<(u64, Batch<'_>)> {
        let &(stamp, end) = self.marks.get(i)?;
        let start = if i == 0 { 0 } else { self.marks[i - 1].1 };
        Some((stamp, Batch { spans: &self.spans[start..end], bytes: &self.bytes }))
    }

    fn iter(&self) -> impl Iterator<Item = (u64, Batch<'_>)> {
        (0..self.len()).map(|i| self.get(i).unwrap())
    }

    /// Adds a batch: the words the VIF wrote into the stand-in's memory.
    fn collect(&mut self, stamp: u64, vu: &Vu, vif1: &mut crate::vif::Vif) -> bool {
        let first = self.spans.len();
        // Most UNPACKs touch only a few of the 64 masks. Skip empty
        // groups without clearing them or making a separate emptiness pass.
        for (group, masks) in vif1.written.chunks_exact_mut(4).enumerate() {
            if masks[0] | masks[1] | masks[2] | masks[3] == 0 { continue; }
            for (offset, bits) in masks.iter_mut().enumerate() {
                if *bits != 0 {
                    self.collect_mask(first, vu, group * 4 + offset, std::mem::take(bits));
                }
            }
        }
        if self.spans.len() == first { return false; }
        self.marks.push((stamp, self.spans.len()));
        true
    }

    #[inline]
    fn collect_mask(&mut self, first: usize, vu: &Vu, i: usize, mut left: u64) {
        while left != 0 {
            let bit = left.trailing_zeros() & !3;
            let run = left >> bit;
            let mask = run as u8 & 15;
            // The common case overwrites every lane. Count its words
            // directly and skip the full run in the original group.
            let bits = if mask == 15 { run.trailing_ones() } else {
                (run ^ mask as u64 * 0x1111_1111_1111_1111).trailing_zeros()
            } & !3;
            left &= u64::MAX.checked_shl(bit + bits).unwrap_or(0);
            let n = bits as usize / 4;
            let q = i * 16 + bit as usize / 4;
            match self.spans[first..].last_mut() {
                Some(s) if s.mask == mask && s.q as usize + s.n as usize == q => s.n += n as u16,
                _ => self.spans.push(Span { q: q as u16, n: n as u16, mask, at: self.bytes.len() as u32 }),
            }
            if n == 1 {
                self.bytes.extend_from_slice(&vu.data[q * 16..][..16]);
            } else {
                self.bytes.extend_from_slice(&vu.data[q * 16..(q + n) * 16]);
            }
        }
    }

    /// Moves everything of `other` to the end.
    fn append(&mut self, other: &mut Writes) {
        if self.marks.is_empty() {
            std::mem::swap(self, other);
            return;
        }
        let (base, at) = (self.spans.len(), self.bytes.len() as u32);
        self.marks.extend(other.marks.drain(..).map(|(stamp, end)| (stamp, base + end)));
        self.spans.extend(other.spans.drain(..).map(|s| Span { at: at + s.at, ..s }));
        self.bytes.append(&mut other.bytes);
    }

    /// Moves the last batch, which is not empty, to the end of `other`.
    fn pop_into(&mut self, other: &mut Writes) {
        let (stamp, _) = self.marks.pop().expect("a batch");
        let start = self.marks.last().map_or(0, |m| m.1);
        let from = self.spans[start].at;
        let to = other.bytes.len() as u32;
        other.spans.extend(self.spans.drain(start..).map(|s| Span { at: s.at - from + to, ..s }));
        other.bytes.extend_from_slice(&self.bytes[from as usize..]);
        self.bytes.truncate(from as usize);
        other.marks.push((stamp, other.spans.len()));
    }

    /// The quadwords written, in runs.
    fn runs(&self) -> impl Iterator<Item = std::ops::Range<usize>> {
        self.spans.iter().map(|s| s.q as usize..s.q as usize + s.n as usize)
    }

    fn clear(&mut self) {
        self.marks.clear();
        self.spans.clear();
        self.bytes.clear();
    }
}

/// GIF packets queued by the worker: the XGKICKs, with their first quadword
/// in `qw`.
#[derive(Default)]
struct Kicks {
    marks: Vec<crate::machine::gif::Kick>,
    qw: Vec<[u32; 4]>,
    /// Quadwords before this one were delivered.
    head: usize,
}

/// On cache lines of its own (two: processors fetch them in pairs). One
/// thread polls most of these fields while the other works on its own.
#[repr(align(128))]
pub(crate) struct Apart<T>(pub T);
impl<T> std::ops::Deref for Apart<T> {
    type Target = T;
    fn deref(&self) -> &T { &self.0 }
}

struct Shared {
    state: Apart<AtomicU32>,
    /// Every pair that starts issuing below this clock has issued.
    progress: Apart<AtomicU64>,
    /// The machine's clock at its last service point.
    now: Apart<AtomicU64>,
    /// The number of the program whose end VIF1 waits for: it writes nothing
    /// before. The one after it, started early, still gets its writes.
    sealed: Apart<AtomicU64>,
    quit: AtomicBool,
    parked: AtomicBool,
    queued: Apart<AtomicUsize>,
    /// Timestamp of the first packet not yet delivered. `u64::MAX` means empty.
    next_kick: Apart<AtomicU64>,
    slot: Mutex<Option<Box<Job>>>,
    kicks: Apart<Mutex<Kicks>>,
    batches: Mutex<Writes>,
    /// Batches the worker has not decided on.
    pending: Apart<AtomicUsize>,
    /// Programs run again because they read VIF data before it arrived.
    races: AtomicU64,
    /// Programs started early and run again with input that came later.
    missed: AtomicU64,
    /// What to go on with after this program, and whether there is anything.
    next: Mutex<Option<Next>>,
    has_next: Apart<AtomicBool>,
    /// The worker went on: how the program before ended.
    ended: Mutex<Option<Ended>>,
    went_on: Apart<AtomicBool>,
    /// A worker completion or handoff is ready for the machine to receive.
    notified: Apart<AtomicBool>,
    /// The machine wants the unit back from the end of the program before.
    cancel: Apart<AtomicBool>,
    /// The program goes no further than this clock.
    fence: Apart<AtomicU64>,
    /// It stands at the fence: the machine wants the unit as it was at this
    /// clock.
    recall: AtomicU64,
}

pub struct Ahead {
    shared: Arc<Shared>,
    thread: Option<std::thread::JoinHandle<()>>,
    spare: Option<Box<Job>>,
    /// The finished job, kept until the machine reaches its end.
    done: Option<Box<Job>>,
    /// The unit is on the worker.
    pub(crate) out: bool,
    /// The worker's progress when the machine last had to look.
    seen: u64,
    /// Writes were forwarded and [`Ahead::answer`] has not run since.
    asked: bool,
    /// The stamps of those writes; the worker decides on them in order.
    stamps: std::collections::VecDeque<u64>,
    // Producer-owned storage. Packing masks and reading VU memory must
    // not block the worker from consuming an earlier stamped batch.
    outgoing: Writes,
    /// The machine's clock at its last service point.
    now: u64,
    /// Races seen.
    pub(crate) races: u64,
    missed: u64,
    /// By start, and the start of the program the machine is at.
    habits: Box<[Habit]>,
    entry: u32,
    /// What the worker was told last ([`Shared::sealed`]).
    sealed: u64,
    /// The number of the program the machine is at. The worker counts on
    /// from it when it goes on to the next one.
    id: u64,
    /// Programs that ran ahead on the thread.
    pub(crate) programs: u64,
    invalidate: bool,
    /// Taken back early (a read of VU1 state): the start of the ending pair
    /// and the stop reason, raised once the machine gets there.
    tail: Option<(u64, VuStop)>,
    /// What the worker's clock lacks to the machine's, for the program the
    /// machine is at.
    shift: u64,
    /// The start the worker was told, and how the program before it ended
    /// (once it has).
    next: Option<Next>,
    ended: Option<Ended>,
    /// The machine is past that end, but not yet at the start.
    between: bool,
    /// Programs the worker started before the machine.
    pub(crate) early: u64,
    /// Every program is held: a reference without races.
    #[cfg(test)]
    pub(crate) hold: bool,
}

impl Ahead {
    pub(crate) fn open() -> Option<Self> {
        let shared = Arc::new(Shared {
            state: Apart(AtomicU32::new(EMPTY)),
            progress: Apart(AtomicU64::new(0)),
            now: Apart(AtomicU64::new(0)),
            sealed: Apart(AtomicU64::new(0)),
            quit: AtomicBool::new(false),
            parked: AtomicBool::new(false),
            queued: Apart(AtomicUsize::new(0)),
            next_kick: Apart(AtomicU64::new(u64::MAX)),
            slot: Mutex::new(None),
            kicks: Apart(Mutex::new(Kicks::default())),
            batches: Mutex::new(Writes::default()),
            pending: Apart(AtomicUsize::new(0)),
            races: AtomicU64::new(0),
            missed: AtomicU64::new(0),
            next: Mutex::new(None),
            has_next: Apart(AtomicBool::new(false)),
            ended: Mutex::new(None),
            went_on: Apart(AtomicBool::new(false)),
            notified: Apart(AtomicBool::new(false)),
            cancel: Apart(AtomicBool::new(false)),
            fence: Apart(AtomicU64::new(u64::MAX)),
            recall: AtomicU64::new(u64::MAX),
        });
        let worker = shared.clone();
        let thread = std::thread::Builder::new()
            .name("AruanPS2 VU1".into())
            .spawn(move || run(&worker))
            .ok()?;
        let spare = Box::new(Job { vu: Vu::new(1), id: 0, start: Vu::new(1), next: None, touch: None, generation: 0, invalidate: true, held: false, stop: VuStop::Idle, replay: false, applied: Writes::default() });
        Some(Self { shared, thread: Some(thread), spare: Some(spare), done: None, out: false, seen: 0, asked: false, stamps: Default::default(), outgoing: Writes::default(), now: 0, races: 0, missed: 0, habits: vec![Habit::default(); 2048].into(), entry: 0, sealed: 0, id: 0, programs: 0, invalidate: true, tail: None,
            shift: 0, next: None, ended: None, between: false, early: 0,
            #[cfg(test)]
            hold: false })
    }

    pub fn invalidate_links(&mut self) {
        self.invalidate = true;
    }

    /// After draining, only the compiled blocks can survive a rewind.
    /// Access stamps from a future field would classify the next VIF
    /// write as late, even if the new program never touched that word.
    pub(crate) fn rewind(&mut self, now: u64) {
        debug_assert!(!self.out && self.done.is_none() && self.tail.is_none() && self.shift == 0);
        debug_assert_eq!(self.shared.state.load(Acquire), EMPTY);
        self.invalidate_links();
        self.shared.now.store(now, Relaxed);
        self.shared.progress.store(now, Relaxed);
        self.now = now;
        self.asked = false;
        self.stamps.clear();
        self.habits.fill(Habit::default());
        self.spare.as_mut().expect("drained VU1 job").touch = None;
    }

    /// The program started at `entry` does not run ahead at `now`, after races.
    /// Its packets and its end come at the same clock either way: whether a race
    /// is noticed depends on how fast the threads run, what the game sees must
    /// not.
    pub(crate) fn resting(&self, now: u64, entry: u32) -> bool {
        self.habits.get(entry as usize).is_some_and(|h| now < h.resume)
    }

    /// The program on `vu` may leave.
    pub(crate) fn may_leave(&self, vu: &Vu) -> bool {
        !self.out && vu.running()
    }

    /// A held program runs ahead as well once VIF1 waits for its end, when
    /// nothing can come for it any more.
    fn held(&self, now: u64, entry: u32, vif1: &crate::vif::Vif) -> bool {
        #[cfg(test)]
        if self.hold { return true; }
        self.resting(now, entry) && !vif1.waiting_on_vector()
    }

    fn seal(&mut self, vif1: &crate::vif::Vif) {
        let sealed = if vif1.waiting_on_vector() { self.id } else { 0 };
        if sealed != self.sealed {
            self.sealed = sealed;
            self.shared.sealed.store(sealed, Release);
        }
    }

    /// Hands a running `vu` to the worker. `vu` becomes the stand-in: it
    /// reads as running, with the same clock, PC, TOP / ITOP and break
    /// enables; `vif1` records what it unpacks into its data memory.
    pub(crate) fn checkout(&mut self, now: u64, vu: &mut Vu, generation: u64, vif1: &mut crate::vif::Vif) {
        debug_assert!(!self.out && vu.running() && self.shift == 0);
        let mut job = self.spare.take().expect("VU1 spare");
        job.held = self.held(now, vu.entry, vif1);
        self.programs += !job.held as u64;
        std::mem::swap(&mut job.vu, vu);
        let real = &job.vu;
        vu.cycle = real.cycle;
        vu.de = real.de;
        vu.te = real.te;
        vu.top = real.top;
        vu.itop = real.itop;
        vu.start(real.tpc);
        vu.entry = real.entry;
        self.entry = real.entry;
        // Not a number the worker may have counted on to.
        self.id += 2;
        job.id = self.id;
        job.generation = generation;
        job.invalidate = std::mem::take(&mut self.invalidate);
        vif1.written = [0; 64];
        vif1.unpacked = false;
        vif1.track = true;
        let s = &self.shared;
        // force_join lifts the lead bound for one program only. Publish
        // a fresh horizon before handing this job to the worker.
        let real_cycle = real.cycle;
        s.now.store(real_cycle, Relaxed);
        s.progress.store(real_cycle, Relaxed);
        self.seen = real_cycle;
        self.asked = false;
        self.stamps.clear();
        self.seal(vif1);
        post(&self.shared, job, &self.thread);
        self.out = true;
    }

    /// After the machine's devices ran at `now`: what the VIF unpacked into
    /// the stand-in goes to the worker, stamped `now`.
    pub(crate) fn forward(&mut self, now: u64, vu: &Vu, vif1: &mut crate::vif::Vif) {
        if !self.out { return; }
        self.send(now, vu, vif1);
        self.seal(vif1);
    }

    fn send(&mut self, now: u64, vu: &Vu, vif1: &mut crate::vif::Vif) {
        if !std::mem::take(&mut vif1.unpacked) { return; }
        debug_assert!(!self.between);
        let now = now - self.shift;
        self.poll();
        let s = &self.shared;
        // The program is through and everything before is answered: decide
        // here, as `answer` would.
        if !self.asked && self.ended.is_none() && let Some(job) = &mut self.done {
            if !job.applied.collect(now, vu, vif1) { return; }
            let (_, batch) = job.applied.get(job.applied.len() - 1).unwrap();
            let touch = job.touch.as_deref().expect("VU1 access clocks");
            if !races(touch, &job.vu.data, now, batch) {
                land(&mut job.vu.data, batch);
                return;
            }
            let mut job = self.done.take().unwrap();
            job.applied.pop_into(&mut s.batches.lock().unwrap());
            s.pending.fetch_add(1, Release);
            job.replay = true;
            post(s, job, &self.thread);
            self.stamps.push_back(now);
            self.asked = true;
            return;
        }
        if !self.outgoing.collect(now, vu, vif1) { return; }
        {
            let mut batches = s.batches.lock().unwrap();
            batches.append(&mut self.outgoing);
            s.pending.fetch_add(1, Release);
        }
        self.stamps.push_back(now);
        self.asked = true;
    }

    /// Waits until the writes stamped before `at` are decided on.
    fn answer_until(&mut self, at: u64) {
        if !self.asked || self.stamps.front().is_none_or(|&s| s >= at) { return; }
        self.seen = 0;
        loop {
            let left = self.shared.pending.load(Acquire);
            while self.stamps.len() > left { self.stamps.pop_front(); }
            if self.stamps.front().is_none_or(|&s| s >= at) { return; }
            self.poll();
            if self.done.is_some() || self.ended.is_some() { return self.answer(); }
            std::hint::spin_loop();
            std::hint::spin_loop();
        }
    }

    /// Waits until every forwarded write is in the program's memory, held for
    /// its stamp, or has sent the program back to its start.
    fn answer(&mut self) {
        if !std::mem::take(&mut self.asked) { return; }
        self.stamps.clear();
        // The progress seen so far may be of a run that is void now.
        self.seen = 0;
        loop {
            self.poll();
            let s = &self.shared;
            // The worker answers them all before it goes on.
            if self.ended.is_none() && let Some(job) = &mut self.done {
                // The worker is through: its access clocks are here.
                let mut batches = s.batches.lock().unwrap();
                let touch = job.touch.as_deref().expect("VU1 access clocks");
                if batches.iter().any(|(stamp, batch)| races(touch, &job.vu.data, stamp, batch)) {
                    drop(batches);
                    let mut job = self.done.take().unwrap();
                    job.replay = true;
                    post(s, job, &self.thread);
                    continue;
                }
                for (_, batch) in batches.iter() { land(&mut job.vu.data, batch); }
                job.applied.append(&mut batches);
                s.pending.store(0, Release);
                return;
            }
            if s.pending.load(Acquire) == 0 { return; }
            std::hint::spin_loop();
        }
    }

    /// The machine reached `now`: queues the GIF packets due before it and,
    /// when the program has ended by then, takes the unit back and returns
    /// the stop reason.
    pub(crate) fn settle(&mut self, now: u64, vu: &mut Vu, gif: &mut GifUnit, vif1: &mut crate::vif::Vif) -> Option<VuStop> {
        self.now = now;
        // The worker's clock.
        let mut at = now - self.shift;
        if self.out {
            self.shared.now.store(at, Relaxed);
            if self.between { return None; }
            // A write at `at` itself changes nothing before it.
            if !vif1.waiting_on_vector() { at = at.saturating_sub(DELAY); }
            self.answer_until(at);
            // A program that ended before `at` published no progress past
            // its end: at or past `at` there is nothing to look for, unless
            // that is the progress of the next one.
            while self.done.is_none() && self.ended.is_none() && self.seen < at {
                self.seen = self.seen.max(self.shared.progress.load(Acquire));
                self.poll();
                if self.done.is_none() && self.ended.is_none() && self.seen < at {
                    std::hint::spin_loop();
                    std::hint::spin_loop();
                }
            }
            // The next program starts from a unit that has every write.
            if self.done.is_some() { self.answer(); }
            self.hand_on();
        }
        self.deliver(self.ended.map_or(at, |e| at.min(e.cycle)), gif);
        if let Some(e) = self.ended {
            if e.start >= at { return None; }
            self.answer();
            self.between = true;
            self.learn(e.tpc);
            vu.halt_at(e.tpc);
            vu.cycle = e.cycle + self.shift;
            return Some(e.stop);
        }
        if self.done.as_ref().is_some_and(|job| job.vu.pair_start < at) {
            // What came after the end has raced nothing.
            self.answer();
            return Some(self.join(vu, vif1));
        }
        if !self.out && let Some((start, stop)) = self.tail && start < now {
            self.tail = None;
            return Some(stop);
        }
        None
    }

    /// The first point before `until` at which the machine finds something
    /// new: a packet kicked that has to arrive on time (any if `all`), or
    /// the program through. Only while VIF1 waits
    /// for that end: it writes nothing before, so the worker may go up to
    /// `until` at once.
    pub(crate) fn event_before(&mut self, until: u64, all: bool) -> Option<u64> {
        if !self.out || self.between { return None; }
        let at = until - self.shift;
        self.shared.now.store(at, Relaxed);
        self.answer();
        while self.done.is_none() && self.ended.is_none() && self.seen < at {
            let previous = self.seen;
            self.seen = self.seen.max(self.shared.progress.load(Acquire));
            self.poll();
            if self.seen >= at || self.done.is_some() || self.ended.is_some() { break; }
            // Progress is published after the kicks for that interval.
            // The first mandatory stop already decides this deadline.
            // Recheck the end first since a successor uses another clock.
            if self.seen > previous && self.shared.queued.load(Acquire) != 0 {
                let kicks = self.shared.kicks.lock().unwrap();
                if let Some(t) = crate::machine::gif::first_stop(&kicks.marks, self.seen, all) {
                    return Some(t + 1 + self.shift);
                }
            }
            std::hint::spin_loop();
            std::hint::spin_loop();
        }
        self.hand_on();
        let end = match (&self.ended, &self.done) {
            (Some(e), _) => Some((e.start, e.cycle)),
            (None, Some(job)) => Some((job.vu.pair_start, job.vu.cycle)),
            _ => None,
        }.filter(|&(start, _)| start < at).map(|e| e.1);
        // Packets from the end on are the next program's, on another clock.
        let s = &self.shared;
        let limit = end.unwrap_or(at).min(at);
        let kick = if s.next_kick.load(Acquire) < limit {
            crate::machine::gif::first_stop(&s.kicks.lock().unwrap().marks, limit, all)
        } else { None };
        kick.map(|k| k + 1).or(end).map(|c| c + self.shift)
    }

    /// Packets wait to be delivered.
    #[inline]
    pub(crate) fn kicked(&self) -> bool { self.shared.queued.load(Relaxed) != 0 }

    /// Queues the packets kicked before `now`, which lies within the slice
    /// of the last [`Ahead::event_before`].
    pub(crate) fn deliver_until(&mut self, now: u64, gif: &mut GifUnit) {
        if !self.out || self.between || self.asked { return; }
        let at = now - self.shift;
        self.deliver(self.ended.map_or(at, |e| at.min(e.cycle)), gif);
    }

    /// The unit, taken back before, was stopped at the last service point:
    /// what it did after that never happened.
    pub(crate) fn forget(&mut self) {
        debug_assert!(!self.out);
        self.tail = None;
        self.drop_from(self.now);
    }

    /// Drops the packets kicked at or after `now`.
    fn drop_from(&self, now: u64) {
        let s = &self.shared;
        let mut k = s.kicks.lock().unwrap();
        let keep = k.marks.partition_point(|m| m.0 < now);
        if let Some(&(_, end, _)) = k.marks.get(keep) {
            k.qw.truncate(end);
            k.marks.truncate(keep);
        }
        publish_next_kick(s, &k);
    }

    /// Looks how far the worker is. With `ended` set `done` is the next
    /// program.
    #[inline(always)]
    fn poll(&mut self) {
        let s = &self.shared;
        // A plain look first: writing would take the line from the worker each time.
        if !s.notified.load(Acquire) || !s.notified.swap(false, AcqRel) { return; }
        let done = self.done.is_none() && s.state.load(Acquire) == DONE;
        // Keep locks and slot transfers out of the progress polling loops.
        let advanced = s.went_on.load(Acquire);
        if done || advanced { self.receive(done, advanced); }
    }

    #[inline(never)]
    fn receive(&mut self, done: bool, advanced: bool) {
        let s = &self.shared;
        if advanced {
            s.went_on.store(false, Relaxed);
            self.ended = s.ended.lock().unwrap().take();
        }
        if done { self.done = s.slot.lock().unwrap().take(); }
    }

    /// VIF1 waits to make the start `next` once the program is through, and
    /// everything it unpacked before was forwarded: the worker may go on.
    pub(crate) fn expect(&mut self, next: (Option<u32>, u16, u16), generation: u64, vu: &Vu) {
        // A debug stop can leave the unit in mid-pair; a resting program has
        // to wait for what follows its start.
        let (at, top, itop) = next;
        let entry = at.or(self.habits.get(self.entry as usize).and_then(|h| h.end));
        if !self.out || self.next.is_some() || vu.de || vu.te
            || entry.is_some_and(|e| self.resting(self.now, e & vu.pair_mask()))
            || self.shared.races.load(Relaxed) != self.races { return; }
        let next = Next { at, top, itop, generation, invalidate: std::mem::take(&mut self.invalidate) };
        self.next = Some(next);
        *self.shared.next.lock().unwrap() = Some(next);
        self.shared.has_next.store(true, Release);
        self.poll();
        if self.done.is_some() { self.answer(); }
        self.hand_on();
    }

    /// The worker was through before it knew of the next program: sends it
    /// back with that.
    fn hand_on(&mut self) {
        if self.done.is_none() || self.ended.is_some() || !self.shared.has_next.load(Relaxed) { return; }
        self.shared.has_next.store(false, Relaxed);
        let mut job = self.done.take().unwrap();
        self.ended = Some(Ended::new(&job.vu, job.stop));
        job.next = self.shared.next.lock().unwrap().take();
        post(&self.shared, job, &self.thread);
    }

    /// The machine started `vu`, the stand-in: the program the worker is on
    /// already, or another one. Then `vu` is the unit again, just started.
    pub(crate) fn confirm(&mut self, vu: &mut Vu, generation: u64, vif1: &mut crate::vif::Vif) {
        if !self.between { return; }
        let (Some(e), Some(next)) = (self.ended, self.next) else { unreachable!("a start without an end") };
        if vu.tpc != next.at.unwrap_or(e.tpc) & vu.pair_mask() || (vu.top, vu.itop) != (next.top, next.itop)
            || generation != next.generation || self.resting(self.now, vu.tpc)
        {
            self.cancel(vu, vif1);
            return;
        }
        self.between = false;
        self.id += 1;
        self.entry = vu.entry;
        (self.next, self.ended) = (None, None);
        self.shift = vu.cycle - e.cycle;
        self.seen = e.cycle;
        self.shared.now.store(e.cycle, Relaxed);
        self.programs += 1;
        self.early += 1;
    }

    /// The unit at the end `e` of the program before the worker's.
    fn reclaim(&mut self, e: Ended) -> Box<Job> {
        let s = &self.shared;
        let mut job = self.done.take().unwrap_or_else(|| {
            s.cancel.store(true, Release);
            while s.state.load(Acquire) != DONE { std::hint::spin_loop(); }
            s.cancel.store(false, Release);
            s.slot.lock().unwrap().take().expect("cancelled VU1 job")
        });
        s.state.store(EMPTY, Release);
        let mut k = s.kicks.lock().unwrap();
        let keep = k.marks.partition_point(|m| m.0 < e.cycle);
        if let Some(&(_, end, _)) = k.marks.get(keep) {
            k.qw.truncate(end);
            k.marks.truncate(keep);
        }
        publish_next_kick(s, &k);
        let Job { vu, start, touch, stop, .. } = &mut *job;
        vu.rollback_from(start);
        vu.halt_at(e.tpc);
        (vu.top, vu.itop) = (e.top, e.itop);
        touch.as_mut().expect("VU1 access clocks").forget(e.cycle);
        *stop = e.stop;
        job
    }

    /// Takes the unit back between two programs. What the machine did to the
    /// stand-in since the end of the first one carries over.
    fn cancel(&mut self, vu: &mut Vu, vif1: &mut crate::vif::Vif) {
        let e = self.ended.take().expect("the end of a VU1 program");
        let mut job = self.reclaim(e);
        self.between = false;
        let real = &mut job.vu;
        real.shift_clock(self.shift);
        real.idle(vu.cycle - real.cycle);
        (real.top, real.itop) = (vu.top, vu.itop);
        if vu.running() { real.start(vu.tpc); }
        job.applied.clear();
        if job.applied.collect(0, vu, vif1) {
            land(&mut job.vu.data, job.applied.get(0).unwrap().1);
        }
        self.take_home(job, vu, vif1);
    }

    /// Takes the unit back now (its state at the end of the program), for a
    /// read of VU1 memory or registers. Packets and the stop are still
    /// delivered at their own times by [`Ahead::settle`]. A program without
    /// an end in sight comes back as it is at the machine's clock, running.
    pub(crate) fn force_join(&mut self, vu: &mut Vu, vif1: &mut crate::vif::Vif) {
        if !self.out { return; }
        if self.between {
            self.cancel(vu, vif1);
            return;
        }
        // What the VIF wrote since the last service point.
        self.forward(self.now, vu, vif1);
        // Nothing else arrives meanwhile: the program may run to its end,
        // but no further if the worker does not know what comes then.
        self.shared.has_next.swap(false, AcqRel);
        let now = self.now.max(vu.cycle) - self.shift;
        let fence = now + ENDLESS;
        self.shared.fence.store(fence, Release);
        self.shared.now.store(u64::MAX - LEAD, Relaxed);
        self.answer();
        while self.done.is_none() && self.ended.is_none() {
            std::hint::spin_loop();
            let at_fence = self.shared.progress.load(Acquire) == fence;
            self.poll();
            if at_fence && self.done.is_none() && self.ended.is_none() {
                self.shared.recall.store(now, Release);
                while self.done.is_none() {
                    std::hint::spin_loop();
                    self.poll();
                }
                self.shared.recall.store(u64::MAX, Release);
                self.shared.fence.store(u64::MAX, Release);
                let mut job = self.done.take().unwrap();
                if self.shift != 0 { job.vu.shift_clock(self.shift); }
                self.take_home(job, vu, vif1);
                return;
            }
        }
        self.shared.fence.store(u64::MAX, Release);
        if let Some(e) = self.ended.take() { self.done = Some(self.reclaim(e)); }
        let start = self.done.as_ref().unwrap().vu.pair_start + self.shift;
        let stop = self.join(vu, vif1);
        self.tail = Some((start, stop));
    }

    /// Everything still pending goes out at once (savestates).
    pub(crate) fn drain(&mut self, vu: &mut Vu, gif: &mut GifUnit, vif1: &mut crate::vif::Vif) -> Option<VuStop> {
        self.force_join(vu, vif1);
        self.deliver(u64::MAX, gif);
        self.tail.take().map(|t| t.1)
    }

    fn join(&mut self, vu: &mut Vu, vif1: &mut crate::vif::Vif) -> VuStop {
        let mut job = self.done.take().expect("finished VU1 job");
        debug_assert!(!self.asked && self.shared.pending.load(Relaxed) == 0);
        if self.shift != 0 { job.vu.shift_clock(self.shift); }
        let stop = job.stop;
        self.learn(job.vu.tpc);
        self.take_home(job, vu, vif1);
        stop
    }

    /// `vu` is the unit of `job` again, on the machine's clock.
    fn take_home(&mut self, mut job: Box<Job>, vu: &mut Vu, vif1: &mut crate::vif::Vif) {
        let s = &self.shared;
        job.applied.clear();
        // The program had every write; the stand-in's memory is scratch.
        vif1.track = false;
        vif1.written = [0; 64];
        vif1.unpacked = false;
        std::mem::swap(&mut job.vu, vu);
        self.spare = Some(job);
        self.out = false;
        if self.next.take().is_some_and(|n| n.invalidate) { self.invalidate = true; }
        // Packets still to deliver.
        let shift = std::mem::take(&mut self.shift);
        if shift != 0 && s.queued.load(Acquire) != 0 {
            let mut kicks = s.kicks.lock().unwrap();
            for m in &mut kicks.marks { m.0 += shift; }
            publish_next_kick(s, &kicks);
        }
        s.state.store(EMPTY, Release);
    }

    /// The machine's program is through, at pair `end`: whether the next one
    /// started there may leave at once.
    fn learn(&mut self, end: u32) {
        let races = self.shared.races.load(Relaxed);
        let missed = self.shared.missed.load(Relaxed);
        let cost = if races != self.races { RACE } else if missed != self.missed { MISS } else { 0 };
        (self.races, self.missed) = (races, missed);
        let Some(h) = self.habits.get_mut(self.entry as usize) else { return };
        h.end = Some(end);
        h.runs += 1;
        h.cost += cost;
        if cost != 0 && h.cost > h.runs {
            // A long time without: start over with a short rest.
            if self.now > h.resume.saturating_add(4 * h.rest) { h.rest = 0; }
            h.rest = (2 * h.rest).clamp(REST, 64 * REST);
            h.resume = self.now + h.rest;
            (h.runs, h.cost) = (0, 0);
        } else if h.runs == 1024 {
            h.runs /= 2;
            h.cost /= 2;
        }
    }

    fn deliver(&mut self, now: u64, gif: &mut GifUnit) {
        let s = &self.shared;
        if s.queued.load(Acquire) == 0 || s.next_kick.load(Acquire) >= now { return; }
        let mut k = s.kicks.lock().unwrap();
        let n = k.marks.partition_point(|m| m.0 < now);
        if n == 0 { return; }
        let end = k.marks.get(n).map_or(k.qw.len(), |m| m.1);
        let head = k.head;
        if head == 0 && n == k.marks.len() && gif.p1.is_empty() && gif.p1.exchange(&mut k.qw) {
            k.marks.clear();
            s.queued.store(0, Release);
            return;
        }
        gif.p1.push_slice(&k.qw[head..end]);
        k.head = end;
        k.marks.drain(..n);
        if k.marks.is_empty() {
            k.qw.clear();
            k.head = 0;
        } else if k.head > 1 << 16 && 2 * k.head > k.qw.len() {
            let head = std::mem::take(&mut k.head);
            k.qw.drain(..head);
            for m in &mut k.marks { m.1 -= head; }
        }
        publish_next_kick(s, &k);
    }
}

impl Drop for Ahead {
    fn drop(&mut self) {
        self.shared.quit.store(true, Release);
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            let _ = t.join();
        }
    }
}

fn post(s: &Shared, job: Box<Job>, thread: &Option<std::thread::JoinHandle<()>>) {
    *s.slot.lock().unwrap() = Some(job);
    s.state.store(POSTED, Release);
    if s.parked.load(Acquire) && let Some(t) = thread { t.thread().unpark(); }
}

/// The program read or wrote one of the quadwords, written at a `stamp` it
/// has already run past, at or after that clock. A read that found the very
/// words the write brings is none: games send the same constants again and
/// again.
fn races(touch: &aruanps2_vu::Touch, data: &[u8], stamp: u64, batch: Batch) -> bool {
    batch.spans.iter().any(|s| (0..s.n as usize).any(|k| {
        let q = s.q as usize + k;
        touch.written[q] >= stamp || touch.read[q] >= stamp && {
            let new = &batch.bytes[s.at as usize + 16 * k..][..16];
            let old = &data[16 * q..][..16];
            old != new && (s.mask == 15 || (0..4).any(|w| {
                s.mask >> w & 1 != 0 && old[w*4..][..4] != new[w*4..][..4]
            }))
        }
    }))
}

/// Lands a write at its stamp, or later when the program did not race it.
fn land(data: &mut [u8], batch: Batch) {
    for s in batch.spans {
        let bytes = 16 * s.n as usize;
        let to = &mut data[16 * s.q as usize..][..bytes];
        let from = &batch.bytes[s.at as usize..][..bytes];
        if s.mask == 15 {
            to.copy_from_slice(from);
            continue;
        }
        let words = (0..4).filter(|k| s.mask >> k & 1 != 0).fold(0, |m, k| m | 0xFFFF_FFFFu128 << (32 * k));
        for (to, from) in to.chunks_exact_mut(16).zip(from.chunks_exact(16)) {
            let (old, new): (&[u8; 16], &[u8; 16]) = ((&*to).try_into().unwrap(), from.try_into().unwrap());
            let v = u128::from_le_bytes(*old) & !words | u128::from_le_bytes(*new) & words;
            to.copy_from_slice(&v.to_le_bytes());
        }
    }
}

/// The worker's side of one program.
struct Run {
    /// The VIF's writes since the program started, by stamp, and how many are applied.
    writes: Writes,
    next: usize,
    /// Swapped with the shared buffer.
    new: Writes,
    /// This is a run after a race, or a held one: it stays behind the machine's clock, where no
    /// write can come late, and packets starting below `mute` are out.
    again: bool,
    mute: u64,
}

impl Run {
    /// Takes the new writes. Those for points the program has not reached
    /// wait for their stamp; a late one it raced starts the program over.
    /// Returns the clock the program goes on from.
    fn take(&mut self, s: &Shared, job: &mut Job, at: u64, replay: bool) -> u64 {
        let mut at = at;
        if s.pending.load(Acquire) != 0 {
            let new = &mut self.new;
            std::mem::swap(new, &mut *s.batches.lock().unwrap());
            let count = new.len();
            let first = new.marks[0].0;
            // What came along with the start belongs to the program's input.
            // One started early just missed it, and needs no more care than
            // to run again with it.
            let (mut raced, mut late) = (replay, false);
            let touch = job.vu.touch.as_deref().unwrap();
            for (stamp, batch) in new.iter() {
                if (replay || stamp < at) && races(touch, &job.vu.data, stamp, batch) {
                    raced = true;
                    late |= stamp > job.start.cycle;
                }
            }
            self.writes.append(new);
            if raced {
                at = self.restart(s, job, first);
                self.again |= late;
                (if late { &s.races } else { &s.missed }).fetch_add(1, Relaxed);
                s.progress.store(at, Release);
            }
            s.pending.fetch_sub(count, Release);
        }
        while let Some((stamp, batch)) = self.writes.get(self.next) && stamp <= at {
            land(&mut job.vu.data, batch);
            self.next += 1;
        }
        at
    }

    /// Runs the program once more, from its start up to the clock `to`,
    /// where the machine is. Its packets from before are out already.
    fn return_to(&mut self, s: &Shared, job: &mut Job, to: u64, jit: &mut Cache, gif: &mut GifUnit) {
        let mut at = self.restart(s, job, to);
        while at < to && job.vu.running() {
            at = self.take(s, job, at, false);
            let end = self.writes.get(self.next).map_or(at + STEP, |(stamp, _)| stamp.min(at + STEP)).min(to);
            if job.vu.cycle < end {
                let budget = end - job.vu.cycle;
                jit.run_generation(&mut job.vu, &mut crate::bus::Vu1Host { gif }, budget, job.generation);
            }
            publish(s, gif, self.mute);
            at = end;
        }
    }

    /// Goes on with the program `next` from the end of the last one, which
    /// left its access clocks in `touch`.
    fn follow(&mut self, job: &mut Job, touch: &aruanps2_vu::Touch, next: Next) {
        let vu = &mut job.vu;
        debug_assert!(vu.touch.is_none());
        (vu.top, vu.itop) = (next.top, next.itop);
        vu.start(next.at.unwrap_or(vu.tpc));
        job.generation = next.generation;
        job.id += 1;
        // Every write of the VIF to the last program: held here, or landed by
        // the machine after its end.
        vu.checkpoint_onto(&mut job.start, touch, self.writes.runs().chain(job.applied.runs()));
        #[cfg(test)]
        assert!(job.start.data == vu.data);
        job.applied.clear();
        self.reset();
    }

    fn reset(&mut self) {
        self.writes.clear();
        (self.next, self.again, self.mute) = (0, false, 0);
    }

    /// A program starts, on a unit without its access clocks.
    fn begin(&mut self, job: &mut Job) {
        debug_assert!(job.vu.touch.is_none());
        job.vu.checkpoint_into(&mut job.start);
        self.reset();
        self.again = job.held;
    }

    /// Back to the start. The machine has taken the packets that started
    /// before `stamp`, the first write it still waits for, or will take them
    /// as they are: nothing before that write can change.
    fn restart(&mut self, s: &Shared, job: &mut Job, stamp: u64) -> u64 {
        observe!(Replay { stamp });
        let Job { vu, start, .. } = job;
        let mut touch = vu.touch.take().unwrap();
        vu.rollback_from(start);
        vu.checkpoint_into(start);
        let start = vu.cycle;
        touch.forget(start);
        vu.touch = Some(touch);
        let mut k = s.kicks.lock().unwrap();
        let keep = k.marks.partition_point(|m| m.0 < stamp);
        if let Some(&(_, end, _)) = k.marks.get(keep) {
            k.qw.truncate(end);
            k.marks.truncate(keep);
        }
        publish_next_kick(s, &k);
        self.next = 0;
        self.mute = stamp;
        start
    }
}

fn run(s: &Shared) {
    let mut jit = Cache::touching();
    let mut gif = GifUnit::new();
    gif.p1_marks = Some(Vec::new());
    let mut run = Run { writes: Writes::default(), next: 0, new: Writes::default(), again: false, mute: 0 };
    loop {
        let mut spins = 0u32;
        while s.state.load(Acquire) != POSTED {
            if s.quit.load(Acquire) { return; }
            spins += 1;
            if spins < 1 << 16 {
                std::hint::spin_loop();
            } else {
                s.parked.store(true, Release);
                if s.state.load(Acquire) != POSTED && !s.quit.load(Acquire) {
                    std::thread::park_timeout(std::time::Duration::from_millis(1));
                }
                s.parked.store(false, Release);
            }
        }
        let mut job = s.slot.lock().unwrap().take().expect("posted VU1 job");
        s.state.store(RUNNING, Release);
        if job.invalidate { jit.invalidate_links(); }
        let mut replay = std::mem::take(&mut job.replay);
        if let Some(next) = job.next.take() {
            if next.invalidate { jit.invalidate_links(); }
            let touch = job.touch.take().expect("VU1 access clocks");
            run.follow(&mut job, &touch, next);
            job.touch = Some(touch);
        } else if replay {
            run.writes.append(&mut job.applied);
        } else {
            run.begin(&mut job);
        }
        let mut next: Option<Next> = None;
        job.vu.touch = Some(job.touch.take().unwrap_or_else(aruanps2_vu::Touch::new));
        // Every pair starting below `at` has issued; none at or after it.
        let mut at = job.vu.cycle;
        let stop = loop {
            // The program before ended otherwise than the machine goes on.
            if s.cancel.load(Relaxed) { break VuStop::Budget; }
            let recall = s.recall.load(Acquire);
            if recall != u64::MAX {
                run.return_to(s, &mut job, recall, &mut jit, &mut gif);
                break VuStop::Budget;
            }
            // Told after the last write: once it is set, `take` sees them all.
            let sealed = s.sealed.load(Acquire) == job.id;
            at = run.take(s, &mut job, at, std::mem::take(&mut replay));
            let now = s.now.load(Relaxed);
            // With nothing more to come there is nothing to wait for.
            let behind = run.again && !sealed;
            let fence = s.fence.load(Acquire);
            let limit = if behind { now } else { now.saturating_add(LEAD) }.min(fence);
            if at >= limit {
                if s.quit.load(Acquire) { return; }
                std::hint::spin_loop();
                continue;
            }
            let step = if sealed { LEAD } else { STEP };
            let mut end = run.writes.get(run.next).map_or(at + step, |(stamp, _)| stamp.min(at + step));
            if behind { end = end.min(now); }
            end = end.min(fence);
            let stop = if job.vu.cycle < end {
                let budget = end - job.vu.cycle;
                jit.run_generation(&mut job.vu, &mut crate::bus::Vu1Host { gif: &mut gif }, budget, job.generation)
            } else {
                VuStop::Budget
            };
            publish(s, &mut gif, run.mute);
            if stop != VuStop::Budget || !job.vu.running() {
                if next.is_none() && s.has_next.swap(false, AcqRel) { next = s.next.lock().unwrap().take(); }
                let Some(then) = next else { break stop; };
                // Every write came before the machine told what is next.
                at = run.take(s, &mut job, u64::MAX, false);
                if at != u64::MAX { continue; }
                *s.ended.lock().unwrap() = Some(Ended::new(&job.vu, stop));
                s.went_on.store(true, Release);
                s.notified.store(true, Release);
                next = None;
                if then.invalidate { jit.invalidate_links(); }
                let touch = job.vu.touch.take().expect("VU1 access clocks");
                run.follow(&mut job, &touch, then);
                job.vu.touch = Some(touch);
                at = job.vu.cycle;
                continue;
            }
            at = end;
            s.progress.store(at, Release);
        };
        // Writes held for points the program never reached land after it.
        while let Some((_, batch)) = run.writes.get(run.next) {
            land(&mut job.vu.data, batch);
            run.next += 1;
        }
        job.stop = stop;
        job.touch = job.vu.touch.take();
        *s.slot.lock().unwrap() = Some(job);
        s.state.store(DONE, Release);
        s.notified.store(true, Release);
    }
}

/// Queues the packets of one step, but for those starting below `mute`.
fn publish(s: &Shared, gif: &mut GifUnit, mute: u64) {
    let marks = gif.p1_marks.as_mut().unwrap();
    if marks.is_empty() { return; }
    let skip = marks.partition_point(|m| m.0 < mute);
    let from = marks.get(skip).map_or(gif.p1.len(), |m| m.1);
    let mut k = s.kicks.lock().unwrap();
    let base = k.qw.len();
    if skip == 0 && base == 0 && k.marks.is_empty() && gif.p1.exchange(&mut k.qw) {
        std::mem::swap(marks, &mut k.marks);
    } else {
        k.marks.extend(marks.drain(..).skip(skip).map(|(start, at, noticed)| (start, base + at - from, noticed)));
        k.qw.extend_from_slice(&gif.p1.as_slice()[from..]);
        gif.p1.clear();
    }
    publish_next_kick(s, &k);
}

#[inline]
fn publish_next_kick(s: &Shared, kicks: &Kicks) {
    s.next_kick.store(kicks.marks.first().map_or(u64::MAX, |m| m.0), Release);
    s.queued.store(kicks.marks.len(), Release);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A read of VU1 memory takes the unit back in the middle of the VIF's
    /// turn: what the VIF wrote since the last service point comes along.
    #[test]
    fn a_forced_join_keeps_what_the_vif_wrote_just_before() {
        let mut a = Ahead::open().unwrap();
        let mut vu = Vu::new(1);
        let mut vif = crate::vif::Vif::new(1);
        for pair in vu.micro.chunks_exact_mut(8).take(8) {
            pair.copy_from_slice(&[0x3c, 3, 0, 0x80, 0xff, 2, 0, 0]);
        }
        vu.micro[6 * 8 + 7] = 0x40;
        vu.start(0);
        a.checkout(0, &mut vu, 0, &mut vif);
        vu.data[20..24].copy_from_slice(&[1, 2, 3, 4]);
        vif.written[0] |= 1 << 5;
        vif.unpacked = true;
        a.force_join(&mut vu, &mut vif);
        assert_eq!(vu.data[16..28], [0, 0, 0, 0, 1, 2, 3, 4, 0, 0, 0, 0]);
        assert!(!a.out && !vif.track);
    }

    /// A program that never ends, wanted back: it comes home running, at the
    /// machine's clock.
    #[test]
    fn a_forced_join_of_an_endless_program_comes_back() {
        let mut a = Ahead::open().unwrap();
        let mut vu = Vu::new(1);
        let mut vif = crate::vif::Vif::new(1);
        // iaddiu vi1, vi1, 1; b -2; nop
        for (at, (u, l)) in vu.micro.chunks_exact_mut(8)
            .zip([(0x2FFu32, 0x08 << 25 | 1 << 16 | 1 << 11 | 1), (0x2FF, 0x20 << 25 | 0x7FE), (0x2FF, 0x8000_033Cu32)]) {
            at[..4].copy_from_slice(&u32::to_le_bytes(l));
            at[4..].copy_from_slice(&u32::to_le_bytes(u));
        }
        let mut reference = vu.clone();
        vu.start(0);
        reference.start(0);
        a.checkout(0, &mut vu, 0, &mut vif);
        a.settle(5000, &mut vu, &mut GifUnit::new(), &mut vif);
        a.force_join(&mut vu, &mut vif);
        assert!(!a.out && vu.running());
        assert!((5000..5200).contains(&vu.cycle), "{}", vu.cycle);
        while reference.cycle < vu.cycle { reference.run(1, &mut aruanps2_vu::NullHost); }
        assert_eq!(vu.vi[1], reference.vi[1]);
    }

    /// Stores vf02 with the first pair, counts down in vi03, then adds what
    /// TOP points at into vf02 and kicks.
    fn load(vu: &mut Vu) {
        let words = [
            (0x2FF, 1 << 25 | 15 << 21 | 2 << 11 | 600),
            (0x2FF, 0x8000_06BCu32 | 1 << 16),
            (0x2FF, 0x08 << 25 | 3 << 16 | 100),
            (0x2FF, 15 << 21 | 1 << 16 | 1 << 11),
            (0x2FF, 0x09 << 25 | 3 << 16 | 3 << 11 | 1),
            (15 << 21 | 1 << 16 | 2 << 11 | 2 << 6 | 0x28, 0x8000_033C),
            (0x2FF, 0x29 << 25 | 3 << 11 | 0x7FD),
            (0x2FF, 0x8000_033C),
            (0x2FF | 1 << 30, 0x8000_06FC | 1 << 11),
            (0x2FF, 0x8000_033C),
        ];
        for (at, (u, l)) in vu.micro.chunks_exact_mut(8).zip(words) {
            at[..4].copy_from_slice(&u32::to_le_bytes(l));
            at[4..].copy_from_slice(&u32::to_le_bytes(u));
        }
        for q in 0..1024 {
            // Each buffer is a packet of one register, EOP.
            vu.data[q * 16..q * 16 + 4].copy_from_slice(&0x8000u32.to_le_bytes());
            vu.data[q * 16 + 4..q * 16 + 8].copy_from_slice(&0x3F80_0000u32.to_le_bytes());
        }
    }

    /// The unit between two programs, and after a start other than the one
    /// the worker was told: as if it had never gone on. A start it was told
    /// counts from the machine's clock, and sees what the VIF wrote at once.
    #[test]
    fn a_program_started_early_is_undone_or_taken_over() {
        let saved = |vu: &Vu| { let mut w = aruan_snap::Writer::new(); vu.save(&mut w); w.buf };
        // Patient: the worker is through with the next program as well before
        // the machine decides about it.
        for (case, patient) in (0..7).flat_map(|c| [(c, false), (c, true)]) {
            let run = |threaded: bool| {
                let mut vif = crate::vif::Vif::new(1);
                let mut gif = GifUnit::new();
                let mut vu = Vu::new(1);
                load(&mut vu);
                vu.start(0);
                let mut jit = Cache::new();
                let mut a = Ahead::open().unwrap();
                let mut now = 0;
                let mut stops = Vec::new();
                let mut starts = 0;
                if threaded { a.checkout(now, &mut vu, 0, &mut vif); }
                vif.wait_for_vector(true);
                for turn in 0..60u32 {
                    now += 97;
                    let stop = if threaded && a.out {
                        a.settle(now, &mut vu, &mut gif, &mut vif)
                    } else if vu.running() {
                        let budget = now - vu.cycle.min(now);
                        Some(jit.run_generation(&mut vu, &mut crate::bus::Vu1Host { gif: &mut gif }, budget, 0)).filter(|s| *s != VuStop::Budget)
                    } else { None };
                    if stop.is_some() { stops.push((turn, stop)); }
                    if !vu.running() && vu.cycle < now { vu.idle(now - vu.cycle); }
                    let told = (Some(0), 16, 3);
                    if threaded && a.out && vu.running() && !a.between { a.expect(told, 0, &vu); }
                    // A few service points after the end.
                    if !vu.running() && turn % 5 == 4 {
                        while patient && a.between && a.shared.state.load(Acquire) != DONE { std::thread::yield_now(); }
                        if case == 1 || case == 5 && starts == 1 {
                            a.force_join(&mut vu, &mut vif);
                            vu.data[260] ^= 1;
                        }
                        vu.top = if case == 2 { 32 } else { 16 };
                        vu.itop = if case == 3 { 4 } else { 3 };
                        // Case 4: past the count, so the program is a short one.
                        vu.start(if case == 4 && starts == 1 { 5 } else { 0 });
                        // The next packet begins to arrive at once.
                        // Case 6: to the quadword the program reads and kicks.
                        let q = if case == 6 { 16 } else { 64 };
                        let word = q * 16 + 4 * (starts as usize % 3 + 1);
                        vu.data[word..word + 4].copy_from_slice(&[7, 0, 0, starts]);
                        if threaded && a.out { vif.unpacked = true; vif.written[q / 16] |= 1 << (starts % 3 + 1); }
                        starts += 1;
                        if threaded {
                            vif.wait_for_vector(false);
                            a.confirm(&mut vu, 0, &mut vif);
                            a.forward(now, &vu, &mut vif);
                            if !a.out { a.checkout(now, &mut vu, 0, &mut vif); }
                            // As where the machine tells the next start.
                            vif.wait_for_vector(true);
                        }
                    }
                }
                if threaded {
                    assert!(a.races == 0);
                    assert_eq!(a.early > 0, !matches!(case, 1..=3), "case {case}: {} early", a.early);
                    if let Some(stop) = a.drain(&mut vu, &mut gif, &mut vif) { stops.push((60, Some(stop))); }
                    assert!(!a.out && a.shift == 0);
                    if vu.cycle < now { vu.idle(now - vu.cycle); }
                } else if vu.running() {
                    stops.push((60, Some(jit.run_generation(&mut vu, &mut crate::bus::Vu1Host { gif: &mut gif }, 1 << 20, 0))));
                }
                assert!(starts >= 3);
                (saved(&vu), stops, gif.p1.as_slice().to_vec())
            };
            let (plain, threaded) = (run(false), run(true));
            assert_eq!(plain.1, threaded.1, "case {case}: stops");
            assert!(plain.2 == threaded.2, "case {case}: packets");
            assert!(!plain.2.is_empty());
            assert!(plain.0 == threaded.0, "case {case}: the unit");
        }
    }

    /// What lands is every word marked and no other, whatever the pattern,
    /// also after moving between buffers.
    #[test]
    fn batches_carry_exactly_the_marked_words() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let mut vif = crate::vif::Vif::new(1);
        let mut vu = Vu::new(1);
        let (mut kept, mut other) = (Writes::default(), Writes::default());
        let mut want = vec![0u8; 16384];
        let mut got = want.clone();
        for round in 0..400u64 {
            for b in vu.data.iter_mut() { *b = next() as u8; }
            for w in vif.written.iter_mut() {
                let (a, b) = (next(), next());
                *w = match a % 7 { 0 => !0, 1 => b, 2 => b & 15 | b << 60, 3 => (b & 15) * 0x1111_1111_1111_1111, 4 => !0 << (b & 60), 5 => !0 >> (b & 60), _ => 0 };
            }
            vif.written[0] |= 1;
            for (i, w) in vif.written.iter().enumerate() {
                for bit in (0..64).filter(|b| w >> b & 1 != 0) {
                    let at = 4 * (64 * i + bit);
                    want[at..at + 4].copy_from_slice(&vu.data[at..at + 4]);
                }
            }
            kept.collect(round, &vu, &mut vif);
            assert!(vif.written.iter().all(|&w| w == 0));
            if round % 3 == 2 { kept.pop_into(&mut other); }
            if round % 3 == 2 { kept.append(&mut other); }
            if round % 5 == 4 {
                other.append(&mut kept);
                for (i, (stamp, batch)) in other.iter().enumerate() {
                    assert_eq!(stamp, round - 4 + i as u64);
                    land(&mut got, batch);
                }
                other.clear();
                assert!(got == want, "round {round}");
            }
        }
    }

    #[test]
    fn rewind_drops_future_access_stamps_and_restores_the_lead_bound() {
        let mut a = Ahead::open().unwrap();
        let mut touch = aruanps2_vu::Touch::new();
        touch.read[2] = 9000;
        touch.written[5] = 9001;
        a.spare.as_mut().unwrap().touch = Some(touch);
        a.habits[7] = Habit { resume: 1 << 40, rest: REST, ..Habit::default() };
        a.shared.now.store(u64::MAX - LEAD, Relaxed);
        a.shared.progress.store(9100, Relaxed);
        a.rewind(40);
        assert!(a.spare.as_ref().unwrap().touch.is_none());
        assert_eq!(a.shared.now.load(Relaxed), 40);
        assert_eq!(a.shared.progress.load(Relaxed), 40);
        assert!(!a.resting(40, 7) && a.habits[7].rest == 0 && a.invalidate);
    }
}
