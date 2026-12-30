//! VU1 beside the machine. VIF1's data, the programs and the GIF's packets go
//! to a thread of their own, in the order of the stream, and the machine does
//! not wait for them.
//!
//! The machine only follows the stream ([`Bus::walk`]): DMA channel 1, the
//! VIFcodes and the GIFtags of PATH2 and PATH3. It does so in the machine's
//! time but ahead of the EE, up to the first thing the EE could notice: the
//! end of a transfer, an interrupt, a mark, a write to SIGNAL, FINISH or LABEL.
//! That becomes a service point and happens at its own clock.
//!
//! How long a program takes is known only when it ran, so the machine reckons
//! with the time programs started at the same pair took lately. The thread
//! reports it once a field, and the machine takes a report over at the second
//! vertical blank after its field began: nothing depends on the threads' speed.
//! PATH1 packets reach the GS at the clock of their XGKICK, which cannot lie
//! outside the time the machine gave the program.
//!
//! VIF1 goes on unpacking while a program runs, so its data carries the clock
//! at which it arrives. Most of it goes to the half of the double buffer the
//! program does not have; then the thread runs the program at once and to its
//! end. A program during which data came for any other place runs in step with
//! the data the next times, and so does one not known yet (see [`Habit`]).
//!
//! Whatever needs the unit itself (the EE or VU0 reading VU1's memory, a saved
//! state, a transfer back from the GS) takes everything home first
//! ([`Bus::unpipe`]); the machine then goes on as without the thread until the
//! next [`Bus::engage`].

use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use aruanps2_vu::{Vu, VuStop};

use crate::bus::{Bus, RAM_MASK, VU_BASE, Vu1Host};
use crate::dmac::{self, CH_GIF, CH_VIF1, Dmac, Phase};
use crate::gs::regs::TRXDIR;
use crate::gs::{Gs, GsEvent};
use crate::machine::gif::{CTRL_PSE, GifUnit, PATH2_QUEUE_QW};
use crate::machine::{Batch, PresentOpts, RenderedPicture, Renderer, UNSEEN};
use crate::timer::EE_PER_BUSCLK;
use crate::vif::{self, State, Vif, VifEnv, Wait};
use crate::vujit::{Apart, Cache};

/// Words in flight between the two sides, a power of two: several fields.
const RING: usize = 1 << 22;
/// Words of a command before its payload.
const HEAD: usize = 6;
/// Longest payload in words.
const LONGEST: usize = 1 << 15;

/// The ring goes on at its start.
const SKIP: u32 = 0;
/// Words for VIF1.
const DATA: u32 = 1;
/// The same, and the last one starts a program.
const START: u32 = 2;
/// Quadwords for the GIF.
const PACKET: u32 = 3;
/// A vertical blank.
const FIELD: u32 = 4;
/// Everything is to be done: the machine takes the units back.
const HOME_NOW: u32 = 5;
/// With START: nothing arrived along with the program.
const ALONE: u32 = 1 << 8;

/// A program that runs longer than this does not end by itself.
const ENDLESS: u64 = 1 << 22;
/// Cycles a program goes on past the time it was given while data may still
/// come that it waits for.
const PATIENT: u64 = 1 << 15;
/// A program goes in step with its data until so many in a row had no need to.
const CLEAN: u16 = 32;
/// Words of data that arrive in one go.
const PIECE: usize = 64;
/// Cycles without data after which a command does not go on.
const GAP: u64 = 64;
/// Cycles of a program nothing is known about yet.
const UNKNOWN: u32 = 512;
/// Quadwords VIF1's FIFO holds, as bus time.
const FIFO: u64 = vif::VIF1_FIFO_QW as u64 * EE_PER_BUSCLK;

struct Shared {
    ring: Box<[UnsafeCell<u32>]>,
    /// The end of the commands given away, and of those carried out.
    tail: Apart<AtomicU64>,
    head: Apart<AtomicU64>,
    /// The machine sleeps until `head` gets there.
    wanted: Apart<AtomicU64>,
    machine: Mutex<Option<std::thread::Thread>>,
    asleep: AtomicBool,
    quit: AtomicBool,
    fields: Mutex<VecDeque<Field>>,
    reports: Mutex<VecDeque<Report>>,
    shown: Mutex<Shown>,
    /// The thread holds it while it has commands; without any it is free.
    engine: Mutex<Engine>,
}

// SAFETY: the words before `tail` belong to the thread until `head` passed
// them, all others to the machine.
unsafe impl Sync for Shared {}

impl Shared {
    fn at(&self, at: u64) -> *mut u32 { self.ring[at as usize & (RING - 1)].get() }
}

/// Pictures on their way to the screen, oldest first. None: both read circuits
/// were off.
type Shown = VecDeque<Option<RenderedPicture>>;

/// What a vertical blank takes along.
struct Field {
    display: [u64; 9],
    opts: PresentOpts,
    batch: Batch,
}

/// The programs started at one pair since the last report.
#[derive(Clone, Copy, Default)]
struct Ran {
    count: u32,
    cycles: u64,
    end: u16,
}

#[derive(Default)]
struct Report {
    ran: Vec<(u16, Ran)>,
    /// PATH1 wrote registers the EE can notice.
    noticed: Vec<(u8, u64)>,
    /// A program does not end.
    stuck: bool,
    /// A program stopped at its D or T bit.
    stop: Option<VuStop>,
    /// The renderer gave up.
    failed: bool,
    /// Nanoseconds the renderer waited for the device.
    waited: u64,
}

/// How far VU1 is with a program.
#[derive(Clone, Copy, PartialEq)]
enum Stage {
    /// Not begun: the data that arrived along with the start comes first.
    Posted,
    /// It goes on in step with the data.
    InStep,
    Through,
}

/// The program started last.
struct Program {
    stage: Stage,
    entry: usize,
    /// From when to when the machine takes it to run.
    stamp: u64,
    end: u64,
    /// Its start on the unit's own clock.
    from: u64,
    /// No report has it yet.
    fresh: bool,
    /// Data came for a place it may be looking at.
    met: bool,
}

impl Program {
    const NONE: Program = Program { stage: Stage::Through, entry: 0, stamp: 0, end: 0, from: 0, fresh: false, met: false };
}

/// The programs started at one pair. Data for a place they may be looking at
/// came during none of the last `clean`; they run ahead of their data once
/// that are `need`.
#[derive(Clone, Copy)]
struct Habit { clean: u16, need: u16 }

/// The thread's side of the machine.
struct Engine {
    vu: Vu,
    /// Counts the changes of its micro memory.
    generation: u64,
    program: Program,
    habits: Box<[Habit; 2048]>,
    vif: Vif,
    gif: GifUnit,
    gs: Gs,
    renderer: Option<Box<dyn Renderer>>,
    /// GS work already looked at, and its weight.
    scanned: usize,
    queued: usize,
    /// The events end in a transfer to the EE, which the machine fetches.
    held: bool,
    batch: Batch,
    ran: Box<[Ran; 2048]>,
    report: Report,
}

impl Engine {
    fn new() -> Self {
        let mut gs = Gs::new();
        // Local memory stays with the machine.
        gs.mem = Vec::new();
        Engine {
            vu: Vu::new(1),
            generation: 0,
            program: Program::NONE,
            habits: Box::new([Habit { clean: 0, need: CLEAN }; 2048]),
            vif: Vif::new(1),
            gif: GifUnit::new(),
            gs,
            renderer: None,
            scanned: 0,
            queued: 0,
            held: false,
            batch: Batch { enough: usize::MAX, most: usize::MAX },
            ran: Box::new([Ran::default(); 2048]),
            report: Report::default(),
        }
    }

    /// VIF1 decodes `words`. While a program runs beside it (`beside`) it is
    /// noticed when they aim at something the program may use.
    fn unpack(&mut self, code: &mut Cache, words: &[u32], beside: bool) {
        self.vif.fifo.push_slice(words);
        self.vif.guard = beside;
        loop {
            let mut env = VifEnv {
                vu: &mut self.vu,
                path2: None,
                path2_cap: 0,
                p12_busy: false,
                gif_busy: false,
                p3_image: false,
                micro_written: None,
            };
            self.vif.run(&mut env);
            if env.micro_written.is_some() { self.generation += 1; }
            // It waits for the unit.
            if !self.vif.waiting_on_vector() || !self.vu.running() { break; }
            self.finish(code);
        }
        if beside && !self.vif.guard { self.program.met = true; }
        self.vif.guard = false;
    }

    /// VIF1 gets `words`, the first ones at `at`.
    fn data(&mut self, code: &mut Cache, words: &[u32], at: u64) {
        if at > self.program.stamp { self.reach(code, at); }
        let p = &self.program;
        if at >= p.end || p.stage == Stage::Posted { return self.unpack(code, words, false); }
        if p.stage == Stage::Through { return self.unpack(code, words, true); }
        for (k, piece) in words.chunks(PIECE).enumerate() {
            if k != 0 { self.reach(code, at + (k * PIECE / 4) as u64 * EE_PER_BUSCLK); }
            self.unpack(code, piece, true);
        }
    }

    /// VIF1's last word starts a program at `stamp`, which the machine takes
    /// to run for `length` cycles.
    fn start(&mut self, code: &mut Cache, words: &[u32], at: u64, stamp: u64, length: u32) {
        let (command, before) = words.split_last().expect("the start itself");
        if !before.is_empty() { self.data(code, before, at); }
        self.close(code);
        self.deliver(code, stamp);
        if self.vu.cycle < stamp { self.vu.idle(stamp - self.vu.cycle); }
        self.unpack(code, std::slice::from_ref(command), false);
        self.program = Program {
            stage: Stage::Posted,
            entry: self.vu.entry as usize & 2047,
            stamp,
            end: stamp + length.max(1) as u64,
            from: self.vu.cycle,
            fresh: true,
            met: false,
        };
    }

    /// What the program does before `at` is done.
    fn reach(&mut self, code: &mut Cache, at: u64) {
        let p = &mut self.program;
        if p.stage == Stage::Posted {
            let habit = self.habits[p.entry];
            p.stage = Stage::InStep;
            if habit.clean >= habit.need {
                // If that is not enough it waits for data.
                let most = 16 * (p.end - p.stamp) + (1 << 17);
                self.step(code, most);
            }
        }
        let p = &self.program;
        if p.stage != Stage::InStep { return; }
        let to = if at >= p.end { self.vu.cycle + PATIENT } else { p.from + at.saturating_sub(p.stamp) };
        if to > self.vu.cycle { self.step(code, to - self.vu.cycle); }
    }

    /// The program runs for `cycles` at most.
    fn step(&mut self, code: &mut Cache, cycles: u64) {
        let held = self.gif.held();
        let (vu, generation) = (&mut self.vu, self.generation);
        let stop = self.gif.ahead(|gif| code.run_generation(vu, &mut Vu1Host { gif }, cycles, generation));
        let p = &mut self.program;
        let (stamp, from, last) = (p.stamp, p.from, p.end - 1 - p.stamp);
        self.gif.restamp(held, |at| stamp + at.saturating_sub(from).min(last));
        if matches!(stop, VuStop::DBit | VuStop::TBit) { self.report.stop = Some(stop); }
        if !self.vu.running() { p.stage = Stage::Through; }
    }

    /// The program goes to its end.
    fn finish(&mut self, code: &mut Cache) {
        self.reach(code, u64::MAX);
        if !self.vu.running() { return; }
        self.step(code, ENDLESS);
        if !self.vu.running() { return; }
        self.report.stuck = true;
        self.vu.force_break();
        self.program.stage = Stage::Through;
    }

    /// The program is through, and nothing more came beside it.
    fn close(&mut self, code: &mut Cache) {
        self.finish(code);
        let p = &mut self.program;
        if !std::mem::take(&mut p.fresh) { return; }
        let habit = &mut self.habits[p.entry];
        if p.met {
            // It had run ahead: that takes more to happen again.
            if habit.clean >= habit.need { habit.need = habit.need.saturating_mul(8); }
            habit.clean = 0;
        } else {
            habit.clean = habit.clean.saturating_add(1).min(habit.need);
        }
        let ran = &mut self.ran[p.entry];
        ran.count += 1;
        ran.cycles += self.vu.cycle - p.from;
        ran.end = self.vu.tpc as u16;
    }

    /// The packets kicked before `until` go to the GS.
    fn deliver(&mut self, code: &mut Cache, until: u64) {
        if until > self.program.stamp { self.reach(code, until); }
        if self.gif.next_kick().is_none_or(|at| at >= until) { return; }
        self.report.noticed.extend(self.gif.early_noticed(until));
        self.gif.release(until);
        self.service();
    }

    fn service(&mut self) {
        // What the EE sees of the GS is the machine's: nothing stops here.
        loop {
            self.gif.service(&mut self.gs);
            self.gs.csr = 0;
            if self.gs.signal_held.take().is_none() { break; }
        }
        self.watch();
    }

    /// Hands enough GS work to the renderer while the field still runs.
    fn watch(&mut self) {
        let (Some(r), Some(events)) = (self.renderer.as_mut(), self.gs.events.as_mut()) else { return };
        // A list handed on or emptied elsewhere starts over.
        if self.scanned > events.len() { (self.scanned, self.queued, self.held) = (0, 0, false); }
        for e in &events[self.scanned..] {
            self.queued += e.weight();
            self.held |= matches!(e, GsEvent::Transfer { xdir: 1, .. });
        }
        self.scanned = events.len();
        if self.held || self.queued < self.batch.enough { return; }
        // A cut inside a run of primitives costs the renderer a pass: wait
        // for a real one a while.
        if self.queued < self.batch.most
            && matches!(events.last(), Some(GsEvent::RunStart(_) | GsEvent::RunData(_) | GsEvent::ClutLoad { .. })) { return; }
        if !r.queue_batch(events) {
            r.submit(events);
            events.clear();
        }
        (self.scanned, self.queued) = (0, 0);
    }

    fn field(&mut self, code: &mut Cache, stamp: u64, field: Field, shown: &Mutex<Shown>) -> Report {
        self.deliver(code, stamp);
        self.gs.set_display(field.display);
        self.batch = field.batch;
        if let Some(r) = self.renderer.as_mut() {
            if !r.queue_field(&mut self.gs, &field.opts) {
                if let Some(events) = self.gs.events.as_mut() && !self.held {
                    r.submit(events);
                    events.clear();
                }
                let mut shown = shown.lock().unwrap();
                if !matches!(shown.back(), Some(None)) { shown.push_back(None); }
            }
            if !self.held { (self.scanned, self.queued) = (0, 0); }
            self.report.waited = r.take_waited();
            self.report.failed = r.error().is_some();
        }
        let mut report = std::mem::take(&mut self.report);
        (self.report.stuck, self.report.stop) = (report.stuck, report.stop);
        for (pair, ran) in self.ran.iter_mut().enumerate().filter(|(_, r)| r.count != 0) {
            report.ran.push((pair as u16, std::mem::take(ran)));
        }
        report
    }

    /// Passes finished pictures on.
    fn poll(&mut self, shown: &Mutex<Shown>) {
        while let Some(p) = self.renderer.as_mut().and_then(|r| r.take_picture()) {
            let mut shown = shown.lock().unwrap();
            shown.push_back(Some(p));
            // Nobody has looked for a while.
            while shown.len() > UNSEEN {
                let _old = shown.pop_front();
                #[cfg(feature = "host-gpu")]
                if let Some(Some(old)) = _old { crate::gs::gpu::recycle_scanout(old.pixels); }
            }
        }
    }
}

/// The thread.
fn work(s: &Shared) {
    /// Looks at the ring before it goes to sleep.
    const PATIENCE: u32 = 1 << 13;
    let mut code = Cache::new();
    let (mut head, mut idle) = (0u64, 0u32);
    loop {
        let mut tail = s.tail.load(Acquire);
        if tail == head {
            if s.quit.load(Acquire) { return; }
            idle += 1;
            if idle < PATIENCE {
                std::hint::spin_loop();
                continue;
            }
            s.asleep.store(true, SeqCst);
            if s.tail.load(SeqCst) == head && !s.quit.load(SeqCst) { std::thread::park_timeout(Duration::from_millis(100)); }
            s.asleep.store(false, SeqCst);
            idle = 0;
            continue;
        }
        idle = 0;
        let mut e = s.engine.lock().unwrap();
        let mut turns = 0u32;
        while head != tail {
            // SAFETY: the machine wrote it before `tail` and leaves it alone
            // until `head` has passed. No command reaches over the ring's end.
            let word = |i: usize| unsafe { *s.at(head).add(i) };
            if word(0) == SKIP {
                head = (head | (RING as u64 - 1)) + 1;
            } else {
                let (kind, n) = (word(0) & 0xFF, word(1) as usize);
                let stamp = word(2) as u64 | (word(3) as u64) << 32;
                // SAFETY: as above.
                let payload = unsafe { std::slice::from_raw_parts(s.at(head).add(HEAD).cast_const(), n) };
                match kind {
                    DATA => e.data(&mut code, payload, stamp),
                    START => {
                        e.start(&mut code, payload, stamp - word(5) as u64, stamp, word(4));
                        if word(0) & ALONE != 0 { e.reach(&mut code, stamp + 1); }
                    }
                    PACKET => {
                        e.deliver(&mut code, stamp);
                        e.gif.give(word(0) as usize >> 8, payload.as_chunks::<4>().0);
                        e.service();
                    }
                    HOME_NOW => {
                        e.close(&mut code);
                        e.deliver(&mut code, u64::MAX);
                    }
                    _ => {
                        let field = s.fields.lock().unwrap().pop_front().expect("a field's registers");
                        let report = e.field(&mut code, stamp, field, &s.shown);
                        s.reports.lock().unwrap().push_back(report);
                        e.poll(&s.shown);
                    }
                }
                head += (HEAD + n) as u64;
            }
            s.head.store(head, SeqCst);
            if head >= s.wanted.load(SeqCst) && let Some(t) = &*s.machine.lock().unwrap() { t.unpark(); }
            turns += 1;
            if turns & 63 == 0 { e.poll(&s.shown); }
            if head == tail { tail = s.tail.load(Acquire); }
        }
    }
}

/// The machine's end of the ring.
struct Out {
    shared: Arc<Shared>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// The end of what is written, and of what the thread may have.
    at: u64,
    sent: u64,
    /// The command VIF1's words go to at the moment, the clock of its first
    /// one and the clock at which its next one is due.
    open: Option<u64>,
    from: u64,
    due: u64,
    /// From when to when the last program runs.
    ran: (u64, u64),
    /// Its start is the last command.
    alone: Option<u64>,
    /// `at` can go as far as here.
    bound: u64,
    /// Nanoseconds the machine waited for the thread.
    waited: u64,
}

impl Out {
    /// `n` words in one piece from `at` on.
    fn reserve(&mut self, n: usize) {
        let to_end = RING - (self.at as usize & (RING - 1));
        if n > to_end {
            self.room(self.at + to_end as u64);
            // SAFETY: not given away yet.
            unsafe { *self.shared.at(self.at) = SKIP; }
            self.at += to_end as u64;
        }
        self.room(self.at + n as u64);
    }

    #[inline]
    fn room(&mut self, end: u64) {
        if end > self.bound { self.make_room(end); }
    }

    #[cold]
    fn make_room(&mut self, end: u64) {
        self.bound = self.shared.head.load(Acquire) + RING as u64;
        if end <= self.bound { return; }
        self.give(self.open.unwrap_or(self.at));
        self.wait(end - RING as u64);
        self.bound = self.shared.head.load(Acquire) + RING as u64;
    }

    /// Writes `words` at the end; there is room.
    #[inline]
    fn copy(&mut self, words: &[u32]) {
        debug_assert!(self.at + words.len() as u64 <= self.bound);
        // SAFETY: reserved in one piece, not given away yet.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), self.shared.at(self.at), words.len()); }
        self.at += words.len() as u64;
    }

    #[inline]
    fn head(&mut self, at: u64, head: [u32; HEAD]) {
        // SAFETY: reserved in one piece, not given away yet.
        unsafe { std::ptr::copy_nonoverlapping(head.as_ptr(), self.shared.at(at), HEAD); }
    }

    /// Words VIF1 takes from `since` on, though not before they arrive: the
    /// first at `first`, then four a bus cycle. Those that came with a program,
    /// while it runs and after it are commands of their own.
    fn words(&mut self, mut words: &[u32], since: u64, mut first: u64) {
        while !words.is_empty() {
            let at = since.max(first);
            let (start, end) = self.ran;
            let until = if at <= start { start } else if at < end { end - 1 } else { u64::MAX };
            let from = self.from;
            if self.open.is_some() && from < end && (at > self.due + GAP || at >= end || from <= start && at > start) { self.close(); }
            let n = (((until - first) / EE_PER_BUSCLK) as usize).saturating_add(1).saturating_mul(4).min(words.len());
            self.append(&words[..n], at);
            words = &words[n..];
            first += EE_PER_BUSCLK * (n / 4) as u64;
        }
    }

    fn append(&mut self, mut words: &[u32], mut at: u64) {
        while !words.is_empty() {
            let space = self.open.map_or(0, |from| {
                (LONGEST + HEAD - (self.at - from) as usize).min(RING - (self.at as usize & (RING - 1)))
            });
            // Right at the ring's end the next command would start over.
            if space == 0 || self.at & (RING as u64 - 1) == 0 {
                self.close();
                self.reserve(HEAD + 64);
                self.open = Some(self.at);
                self.from = at;
                self.at += HEAD as u64;
                self.alone = None;
                continue;
            }
            let n = words.len().min(space);
            self.room(self.at + n as u64);
            self.copy(&words[..n]);
            words = &words[n..];
            at += EE_PER_BUSCLK * (n / 4) as u64;
        }
        self.due = at;
    }

    fn close(&mut self) {
        let Some(open) = self.open.take() else { return };
        let n = (self.at - open) as usize - HEAD;
        if n == 0 { self.at = open; } else { self.head(open, [DATA, n as u32, self.from as u32, (self.from >> 32) as u32, 0, 0]); }
    }

    /// VIF1's next word starts a program.
    fn start(&mut self, code: u32, stamp: u64, length: u32) {
        self.words(&[code], stamp, stamp);
        let open = self.open.take().expect("just written");
        let n = (self.at - open) as usize - HEAD;
        let lead = (stamp - self.from.min(stamp)).min(u32::MAX as u64) as u32;
        self.head(open, [START, n as u32, stamp as u32, (stamp >> 32) as u32, length, lead]);
        self.ran = (stamp, stamp + length.max(1) as u64);
        self.alone = Some(open);
    }

    fn put(&mut self, kind: u32, stamp: u64, payload: &[u32]) {
        self.close();
        self.alone = None;
        self.reserve(HEAD + payload.len());
        self.head(self.at, [kind, payload.len() as u32, stamp as u32, (stamp >> 32) as u32, 0, 0]);
        self.at += HEAD as u64;
        self.copy(payload);
    }

    fn give(&mut self, end: u64) {
        if self.sent == end { return; }
        self.sent = end;
        self.shared.tail.store(end, SeqCst);
        if self.shared.asleep.load(SeqCst) { self.wake(); }
    }

    fn wake(&self) {
        if let Some(t) = &self.thread { t.thread().unpark(); }
    }

    /// The thread may have all there is.
    fn publish(&mut self) {
        self.close();
        if let Some(at) = self.alone.take() && at >= self.sent {
            // SAFETY: a command not given away yet.
            unsafe { *self.shared.at(at) |= ALONE; }
        }
        self.give(self.at);
    }

    /// Until the thread got to `until`.
    fn wait(&mut self, until: u64) {
        let s = &self.shared;
        if s.head.load(Acquire) >= until { return; }
        let start = Instant::now();
        let mut turns = 0u32;
        while s.head.load(Acquire) < until {
            turns += 1;
            if turns < 1 << 12 {
                std::hint::spin_loop();
                continue;
            }
            if s.machine.lock().unwrap().as_ref().is_none_or(|t| t.id() != std::thread::current().id()) {
                *s.machine.lock().unwrap() = Some(std::thread::current());
            }
            s.wanted.store(until, SeqCst);
            if s.head.load(SeqCst) < until { std::thread::park_timeout(Duration::from_millis(20)); }
            s.wanted.store(u64::MAX, SeqCst);
            assert!(self.thread.as_ref().is_some_and(|t| !t.is_finished()), "VU1's thread stopped");
        }
        self.waited += start.elapsed().as_nanos() as u64;
    }
}

/// What is known about a program: the cycles it takes and the pair it ends at.
#[derive(Clone, Copy, Default)]
struct Known {
    cycles: u32,
    end: u16,
    seen: bool,
}

struct Model {
    known: Box<[Known; 2048]>,
    /// The average of all of them.
    usual: u32,
    /// Where VU1 will stand.
    at: Option<u16>,
}

impl Model {
    fn new() -> Self { Model { known: Box::new([Known::default(); 2048]), usual: UNKNOWN, at: None } }

    /// The length of the program that starts at `pair` (`None`: where the last
    /// one ended).
    fn start(&mut self, pair: Option<u16>) -> u32 {
        let known = pair.or(self.at).map_or(Known::default(), |p| self.known[p as usize & 2047]);
        self.at = known.seen.then_some(known.end);
        if known.seen { known.cycles } else { self.usual }
    }

    fn learn(&mut self, ran: &[(u16, Ran)]) {
        let (count, cycles) = ran.iter().fold((0, 0), |(n, c), (_, r)| (n + r.count as u64, c + r.cycles));
        if count != 0 { self.usual = (cycles / count).max(1) as u32; }
        for (pair, r) in ran {
            let cycles = (r.cycles / r.count as u64).max(1) as u32;
            self.known[*pair as usize & 2047] = Known { cycles, end: r.end, seen: true };
        }
    }
}

/// The machine's side.
pub(crate) struct Pipe {
    /// The thread has VU1, the GIF's paths, the GS's drawing side and the
    /// renderer.
    pub(crate) on: bool,
    out: Out,
    model: Model,
    /// The channel's last quadword arrived; the next needs a bus cycle more.
    dma: u64,
    /// The channel was running when it was last looked at.
    moving: bool,
    /// VIF1 finished what it has, and VU1 its last program.
    vif: u64,
    idle: u64,
    /// The programs of the near future: from, to.
    runs: VecDeque<(u64, u64)>,
    /// The next service point the stream needs.
    pub(crate) next: u64,
    /// The stream did something other units can go on from.
    seen: bool,
    /// VIF1 is held up, and not for want of words.
    held: bool,
    /// The clock the other units were brought to: what VIF1 does with PATH3's
    /// mask, or waits for on PATH3, comes after what they did by then.
    pub(crate) there: u64,
    /// VIF1 needs them at this clock before it goes on.
    pub(crate) gate: Option<u64>,
    /// The mask changed, and PATH3 had no turn since.
    pub(crate) turned: bool,
    /// The game works with the mask.
    pub(crate) masks: bool,
    /// The GS shall send data to the EE: everything home first.
    pub(crate) readback: bool,
    /// The ring's end after each field not reported yet.
    marks: VecDeque<u64>,
    /// Not on before this clock.
    pub(crate) rest: u64,
    /// The renderer on its way home.
    pub(crate) renderer: Option<Box<dyn Renderer>>,
    /// What the renderer says about itself.
    pub(crate) name: String,
    pub(crate) scale: Option<u32>,
    /// Nanoseconds of the last field in which the renderer waited for the device.
    device: u64,
}

/// What a vertical blank brought back.
pub(crate) enum Outcome {
    Fine,
    /// The machine has to see to it itself, with these PATH1 writes, and VU1
    /// stopped at a D or T bit.
    Home(Vec<(u8, u64)>, Option<VuStop>),
}

/// The machine's units VIF1 feeds.
struct Ends<'a> {
    vif: &'a mut Vif,
    gif: &'a mut GifUnit,
    gs: &'a mut Gs,
}

impl Pipe {
    pub(crate) fn open() -> Option<Self> {
        let shared = Arc::new(Shared {
            ring: (0..RING).map(|_| UnsafeCell::new(0)).collect(),
            tail: Apart(AtomicU64::new(0)),
            head: Apart(AtomicU64::new(0)),
            wanted: Apart(AtomicU64::new(u64::MAX)),
            machine: Mutex::new(None),
            asleep: AtomicBool::new(false),
            quit: AtomicBool::new(false),
            fields: Mutex::default(),
            reports: Mutex::default(),
            shown: Mutex::default(),
            engine: Mutex::new(Engine::new()),
        });
        let worker = shared.clone();
        let thread = std::thread::Builder::new().name("AruanPS2 pipe".into()).spawn(move || {
            crate::cores::busy_thread();
            work(&worker)
        }).ok()?;
        Some(Pipe {
            on: false,
            out: Out { shared, thread: Some(thread), at: 0, sent: 0, open: None, from: 0, due: 0, ran: (0, 0), alone: None, bound: RING as u64, waited: 0 },
            model: Model::new(),
            dma: 0,
            moving: false,
            vif: 0,
            idle: 0,
            runs: VecDeque::new(),
            next: 0,
            seen: false,
            held: false,
            there: 0,
            gate: None,
            turned: false,
            masks: false,
            readback: false,
            marks: VecDeque::new(),
            rest: 0,
            renderer: None,
            name: String::new(),
            scale: None,
            device: 0,
        })
    }

    /// Another machine: nothing it learned holds any more.
    pub(crate) fn forget(&mut self) {
        debug_assert!(!self.on);
        self.model = Model::new();
        self.rest = 0;
        self.masks = false;
    }

    pub(crate) fn publish(&mut self) { self.out.publish(); }

    /// Nanoseconds the machine waited for the thread, and those of them in
    /// which the thread did not wait for the device either: VU1's own.
    pub(crate) fn take_waited(&mut self) -> (u64, u64) {
        let all = std::mem::take(&mut self.out.waited);
        let device = all.min(self.device);
        self.device -= device;
        (all, all - device)
    }

    /// VU1 is at a program at `now`.
    pub(crate) fn busy(&self, now: u64) -> bool {
        self.runs.iter().any(|&(from, to)| from <= now && now < to)
    }

    /// VIF1 still works on what it got.
    pub(crate) fn decoding(&self, now: u64) -> bool { now < self.vif }

    /// The next clock at which one of the two changes.
    pub(crate) fn edge(&self, now: u64) -> u64 {
        let vif = if self.vif > now { self.vif } else { u64::MAX };
        self.runs.iter().flat_map(|r| [r.0, r.1]).filter(|&t| t > now).fold(vif, u64::min)
    }

    /// The EE wrote to VIF1's FIFO.
    pub(crate) fn pushed(&mut self, now: u64) {
        self.vif = self.vif.max(now);
        self.next = 0;
    }

    /// Quadwords of a packet on `path` (1 or 2, counted from 0) for the GS.
    pub(crate) fn packet(&mut self, path: usize, stamp: u64, q: &[[u32; 4]]) {
        for part in q.chunks(LONGEST / 4) { self.out.put(PACKET | (path as u32) << 8, stamp, part.as_flattened()); }
    }

    /// A vertical blank at `now`.
    pub(crate) fn field(&mut self, now: u64, gs: &Gs, opts: PresentOpts, batch: Batch) -> Outcome {
        self.out.shared.fields.lock().unwrap().push_back(Field { display: gs.display(), opts, batch });
        self.out.put(FIELD, now, &[]);
        self.out.publish();
        self.marks.push_back(self.out.at);
        if self.marks.len() < 2 { return Outcome::Fine; }
        self.out.wait(self.marks.pop_front().unwrap());
        let report = self.out.shared.reports.lock().unwrap().pop_front().expect("a report per field");
        self.model.learn(&report.ran);
        self.device = report.waited;
        if report.stuck || report.failed || report.stop.is_some() || !report.noticed.is_empty() {
            return Outcome::Home(report.noticed, report.stop);
        }
        Outcome::Fine
    }

    /// The next picture in order: `None` when there is no new one,
    /// `Some(None)` for a blank screen.
    pub(crate) fn take_picture(&mut self) -> Option<Option<RenderedPicture>> {
        let s = &self.out.shared;
        // The thread looks after it itself as long as it works.
        if let Ok(mut e) = s.engine.try_lock() { e.poll(&s.shown); }
        s.shown.lock().unwrap().pop_front()
    }

    /// VIF1 goes no further before `at`.
    fn stop(&mut self, at: u64) {
        self.vif = self.vif.max(at);
        self.next = self.next.min(at);
        self.held = true;
    }

    /// VIF1 is at something at `at` that has to do with PATH3. True when the
    /// other units are there already; if not they go first.
    fn meet(&mut self, at: u64) -> bool {
        if at <= self.there && !self.turned { return true; }
        self.gate = Some(at.max(self.there));
        self.held = true;
        false
    }

    /// VIF1 takes `words`: the first four arrive a bus cycle after `base`, and
    /// so on (0: all are in the FIFO). Returns how many it took by `limit`.
    fn decode(&mut self, ends: Ends, words: &[u32], base: &mut u64, now: u64, limit: u64) -> usize {
        let Ends { vif, gif, gs } = ends;
        let fit = |base: u64, until: u64| {
            ((until.saturating_sub(base) / EE_PER_BUSCLK) as usize).saturating_mul(4).min(words.len())
        };
        // The clock word `i` arrives at.
        let arrival = |base: u64, i: usize| base + EE_PER_BUSCLK * (i as u64 / 4 + 1);
        // The first word not passed on, and from when VIF1 takes it.
        let (mut i, mut from, mut since) = (0, 0, self.vif);
        let mut cap = fit(*base, if vif.ibit { now } else { limit });
        self.held = false;
        loop {
            match vif.state {
                State::Idle => {}
                State::Wait(wait) => {
                    let mut at = self.vif;
                    if i != 0 { at = at.max(arrival(*base, i - 1)); }
                    if wait != Wait::NoP3Image { at = at.max(self.idle); }
                    // The other paths' state is only known up to now.
                    let (over, until) = match wait {
                        Wait::Interrupt => (false, now),
                        Wait::VuIdle => (true, limit),
                        Wait::Flush | Wait::PathsThenStart => (!gif.p12_busy() && gif.p2.is_empty(), limit),
                        Wait::FlushA => (!gif.busy() && gif.p2.is_empty(), now),
                        Wait::NoP3Image => (!gif.p3_image(), now),
                    };
                    if at > until {
                        self.stop(at);
                        break;
                    }
                    if matches!(wait, Wait::FlushA | Wait::NoP3Image) {
                        if !self.meet(at) { break; }
                        if !over {
                            // Not before the next look.
                            self.stop(self.there + FIFO);
                            break;
                        }
                    }
                    if !over {
                        if wait != Wait::Interrupt { self.next = self.next.min(now + FIFO); }
                        self.held = true;
                        break;
                    }
                    (self.vif, since) = (at, at);
                    // Behind the command there is room for a FIFO's worth.
                    *base = (*base).max(at.saturating_sub(EE_PER_BUSCLK * i.div_ceil(4) as u64 + FIFO));
                    cap = fit(*base, if vif.ibit { now } else { limit }).max(i);
                    let code = vif.code;
                    match (code >> 24) & 0x7F {
                        cmd @ (vif::CMD_MSCAL | vif::CMD_MSCALF | vif::CMD_MSCNT) => {
                            vif.flip();
                            let length = self.model.start((cmd != vif::CMD_MSCNT).then_some(code as u16 & 2047));
                            self.out.start(code, at, length);
                            self.idle = at + length as u64;
                            self.runs.push_back((at, self.idle));
                        }
                        vif::CMD_MPG => {
                            self.out.words(&[code], at, at);
                            let n = match (code >> 16) & 0xFF { 0 => 256, n => n };
                            vif.num = n;
                            vif.state = State::Mpg { addr: (code & 0xFFFF) * 8, left: n * 2 };
                            continue;
                        }
                        vif::CMD_DIRECTHL => {
                            vif.start_direct();
                            continue;
                        }
                        _ => {}
                    }
                }
                State::Direct { left } => {
                    let took = if vif.dn != 0 || cap - i < 4 {
                        // In two pieces.
                        while vif.dn < 4 && i < cap {
                            vif.dq[vif.dn as usize] = words[i];
                            vif.dn += 1;
                            i += 1;
                        }
                        from = i;
                        if vif.dn < 4 { break; }
                        let at = if i == 0 { self.vif } else { arrival(*base, i - 1) };
                        let q = vif.dq;
                        let took = self.direct(gif, gs, &[q], |_| at, now);
                        if took != 0 { vif.dn = 0; }
                        took
                    } else {
                        let q = &words[i..cap].as_chunks::<4>().0;
                        let q = &q[..q.len().min(left as usize)];
                        let (base, first) = (*base, i + 3);
                        let took = self.direct(gif, gs, q, |k| arrival(base, first + 4 * k), now);
                        i += 4 * took;
                        from = i;
                        took
                    } as u32;
                    vif.num = left - took;
                    if took < left {
                        vif.state = State::Direct { left: left - took };
                        if took == 0 || self.readback || gs.stalled() {
                            self.held = true;
                            break;
                        }
                        continue;
                    }
                }
                state => {
                    let left = match state {
                        State::Unpack => vif.up.words_left,
                        State::Mpg { left, .. } => left,
                        State::StMask => 1,
                        State::StRow(k) | State::StCol(k) => 4 - k as u32,
                        _ => unreachable!("handled above"),
                    };
                    let n = left.min((cap - i) as u32);
                    i += n as usize;
                    if n < left {
                        match &mut vif.state {
                            State::Unpack => vif.up.words_left -= n,
                            State::Mpg { left, .. } => *left -= n,
                            State::StRow(k) | State::StCol(k) => *k += n as u8,
                            _ => {}
                        }
                        break;
                    }
                }
            }
            // The command is through.
            if vif.state != State::Idle {
                vif.num = 0;
                let flagged = vif.ibit;
                vif.done();
                if flagged {
                    self.seen = true;
                    if vif.stalled() { break; }
                    cap = fit(*base, limit).max(i);
                }
                if self.readback { break; }
            }
            if vif.stop_req {
                vif.stop_req = false;
                vif.stat |= vif::STAT_VSS;
                self.seen = true;
                break;
            }
            // Codes that take no time, with the data that follows them.
            let mut code = vif.code;
            while i < cap {
                code = words[i];
                if code >> 31 != 0 && vif.err & vif::ERR_MII == 0 { break; }
                let imm = code & 0xFFFF;
                match (code >> 24) & 0x7F {
                    vif::CMD_NOP => i += 1,
                    vif::CMD_STCYCL => {
                        vif.cycle = imm;
                        i += 1;
                    }
                    vif::CMD_STMASK if cap - i >= 2 => i += 2,
                    vif::CMD_STROW | vif::CMD_STCOL if cap - i >= 5 => i += 5,
                    cmd @ 0x60..=0x7F if cmd & 3 != 3 || cmd & 0xC == 0xC => {
                        let n = unpack_words(code, vif.cycle);
                        if cap - i <= n { break; }
                        i += 1 + n;
                    }
                    _ => break,
                }
            }
            if i >= cap {
                vif.code = code;
                break;
            }
            let (cmd, imm) = ((code >> 24) & 0x7F, code & 0xFFFF);
            let flagged = code >> 31 != 0 && vif.err & vif::ERR_MII == 0;
            let valid = matches!(cmd, vif::CMD_NOP..=vif::CMD_MARK | vif::CMD_FLUSHE | vif::CMD_FLUSH | vif::CMD_FLUSHA
                | vif::CMD_MSCAL | vif::CMD_MSCALF | vif::CMD_MSCNT | vif::CMD_STMASK | vif::CMD_STROW | vif::CMD_STCOL
                | vif::CMD_MPG | vif::CMD_DIRECT | vif::CMD_DIRECTHL) || cmd >= 0x60 && (cmd & 3 != 3 || cmd & 0xC == 0xC);
            if flagged || !valid || matches!(cmd, vif::CMD_MARK | vif::CMD_MSKPATH3) {
                let at = self.vif.max(arrival(*base, i));
                if at > now {
                    self.stop(at);
                    break;
                }
                if cmd == vif::CMD_MSKPATH3 && (imm & 0x8000 != 0) != vif.mskpath3 {
                    if !self.meet(at) { break; }
                    if self.vif < self.there {
                        // It was held up until then, and so was what follows.
                        self.vif = self.there;
                        *base = (*base).max(self.there.saturating_sub(EE_PER_BUSCLK * i.div_ceil(4) as u64 + FIFO));
                        cap = fit(*base, if vif.ibit { now } else { limit }).max(i + 1);
                    }
                    self.turned = true;
                    self.masks = true;
                }
                if flagged {
                    vif.ibit = true;
                    cap = fit(*base, now).max(i + 1);
                }
            }
            vif.code = code;
            i += 1;
            // The other side sees neither waits nor what only concerns the EE
            // and the GIF; a program's start and MPG go when their wait ends.
            if !valid || !matches!(cmd, vif::CMD_NOP..=vif::CMD_STMOD | vif::CMD_STMASK | vif::CMD_STROW | vif::CMD_STCOL | 0x60..=0x7F) {
                self.out.words(&words[from..i - 1], since, arrival(*base, from));
                (from, since) = (i, self.vif);
            }
            match cmd {
                _ if !valid => {
                    vif.invalid();
                    self.seen = true;
                    if vif.stalled() { break; }
                    continue;
                }
                vif::CMD_OFFSET => {
                    vif.ofst = imm & 0x3FF;
                    vif.stat &= !vif::STAT_DBF;
                    vif.tops = vif.base;
                }
                vif::CMD_BASE => vif.base = imm & 0x3FF,
                vif::CMD_ITOP => vif.itops = imm & 0x3FF,
                vif::CMD_STMOD => vif.mode = imm & 3,
                vif::CMD_STCYCL => vif.cycle = imm,
                vif::CMD_MSKPATH3 => {
                    vif.mskpath3 = imm & 0x8000 != 0;
                    gif.vif_mask = vif.mskpath3;
                    self.seen = true;
                }
                vif::CMD_MARK => {
                    vif.mark = imm;
                    vif.stat |= vif::STAT_MRK;
                    self.seen = true;
                }
                vif::CMD_FLUSHE | vif::CMD_MSCAL | vif::CMD_MSCNT | vif::CMD_MPG => vif.state = State::Wait(Wait::VuIdle),
                vif::CMD_FLUSH => vif.state = State::Wait(Wait::Flush),
                vif::CMD_FLUSHA => vif.state = State::Wait(Wait::FlushA),
                vif::CMD_MSCALF => vif.state = State::Wait(Wait::PathsThenStart),
                vif::CMD_DIRECTHL => vif.state = State::Wait(Wait::NoP3Image),
                vif::CMD_DIRECT => vif.start_direct(),
                vif::CMD_STMASK => vif.state = State::StMask,
                vif::CMD_STROW => vif.state = State::StRow(0),
                vif::CMD_STCOL => vif.state = State::StCol(0),
                0x60..=0x7F => {
                    vif.up.words_left = unpack_words(code, vif.cycle) as u32;
                    vif.num = match (code >> 16) & 0xFF { 0 => 256, n => n };
                    vif.state = State::Unpack;
                }
                _ => {}
            }
            // One without data that carries the i bit is through here.
            if vif.ibit && vif.state == State::Idle {
                vif.done();
                self.seen = true;
                if vif.stalled() { break; }
                cap = fit(*base, limit).max(i);
            }
        }
        self.out.words(&words[from..i], since, arrival(*base, from));
        if i != 0 { self.vif = self.vif.max(arrival(*base, i - 1)); }
        // The rest has not arrived by then.
        if i == cap && cap < words.len() {
            self.next = self.next.min(if vif.ibit { now + FIFO } else { limit.max(now + FIFO) });
        }
        i
    }

    /// PATH2 data, quadword k at `at(k)`: returns how many the GIF took. Ends
    /// before one the EE will notice later than `now`.
    fn direct(&mut self, gif: &mut GifUnit, gs: &mut Gs, q: &[[u32; 4]], at: impl Fn(usize) -> u64, now: u64) -> usize {
        if !gif.p2.is_empty() || !matches!(gif.owner, 0 | 2) || gif.ctrl & CTRL_PSE != 0 || gs.stalled() {
            let n = q.len().min(PATH2_QUEUE_QW.saturating_sub(gif.p2.len()));
            gif.p2.push_slice(&q[..n]);
            self.seen |= n != 0;
            self.next = self.next.min(now + FIFO);
            return n;
        }
        let mut i = 0;
        while i < q.len() {
            gif.owner = 2;
            let t = self.vif.max(at(i));
            // Packets of a program still running come between those of PATH2.
            let (n, noticed) = gif.follow(1, &q[i..], self.idle > t);
            self.packet(1, t, &q[i..i + n]);
            i += n;
            if noticed {
                let t = self.vif.max(at(i));
                if t > now {
                    self.stop(t);
                    break;
                }
                let (reg, value) = gif.pass_noticed(1, &q[i]);
                self.packet(1, t, &q[i..i + 1]);
                i += 1;
                self.seen = true;
                if reg == TRXDIR { self.readback = true; } else { gs.write_reg(reg, value); }
                if self.readback || gs.stalled() { break; }
            }
        }
        if !gif.parser.in_packet(1) { gif.owner = 0; }
        i
    }
}

impl Drop for Pipe {
    fn drop(&mut self) {
        self.out.shared.quit.store(true, SeqCst);
        self.out.wake();
        if let Some(t) = self.out.thread.take() { let _ = t.join(); }
    }
}

/// Words of data that follow the UNPACK `code` (a valid one).
#[inline]
fn unpack_words(code: u32, cycle: u32) -> usize {
    let n = match (code >> 16) & 0xFF { 0 => 256, n => n };
    let (cl, wl) = vif::cycle_regs(cycle);
    (vif::data_vectors(n, cl, wl) * vif::vector_bits((code >> 26) & 3, (code >> 24) & 3)).div_ceil(32) as usize
}

/// The machine's units that change hands, beside VU1.
pub(crate) struct Home<'a> {
    pub vif1: &'a mut Vif,
    pub gif: &'a mut GifUnit,
    pub gs: &'a mut Gs,
    pub dmac: &'a mut Dmac,
    pub generation: &'a mut u64,
}

impl Pipe {
    /// Everything goes to the thread at `now`; VU1 is idle.
    fn engage(&mut self, now: u64, vu1: &mut Vu, home: Home, renderer: Box<dyn Renderer>, batch: Batch) {
        debug_assert!(!self.on && !vu1.running());
        self.name = renderer.name().to_owned();
        self.scale = renderer.actual_scale();
        let mut e = self.out.shared.engine.lock().unwrap();
        self.model.at = Some(vu1.tpc as u16);
        std::mem::swap(&mut e.vu, vu1);
        vu1.reset();
        vu1.cycle = now;
        (vu1.de, vu1.te) = (e.vu.de, e.vu.te);
        let e = &mut *e;
        e.generation += 1;
        e.program = Program::NONE;
        e.vif = home.vif1.lend();
        e.gif = home.gif.lend();
        e.gs.reset_drawing();
        home.gs.exchange_drawing(&mut e.gs);
        e.renderer = Some(renderer);
        e.batch = batch;
        (e.scanned, e.queued, e.held) = (0, 0, false);
        e.report = Report::default();
        e.ran.fill(Ran::default());
        self.out.ran = (0, 0);
        home.dmac.walked = true;
        self.dma = now + home.dmac.fed as u64 * EE_PER_BUSCLK;
        home.dmac.fed = 0;
        self.moving = false;
        (self.vif, self.idle, self.next) = (now, now, 0);
        (self.there, self.gate, self.turned) = (now, None, false);
        self.masks |= home.vif1.mskpath3;
        self.runs.clear();
        self.readback = false;
        self.on = true;
    }

    /// Everything comes home at `now`. What the thread was given is done, with
    /// all its packets.
    pub(crate) fn release(&mut self, now: u64, vu1: &mut Vu, home: Home) {
        if !self.on { return; }
        self.on = false;
        self.out.put(HOME_NOW, now, &[]);
        self.out.publish();
        self.out.wait(self.out.at);
        let mut e = self.out.shared.engine.lock().unwrap();
        std::mem::swap(&mut e.vu, vu1);
        vu1.rebase(now);
        *home.generation += 1;
        home.vif1.take_back(&mut e.vif);
        home.gif.take_back(&mut e.gif);
        home.gs.exchange_drawing(&mut e.gs);
        for (reg, value) in e.report.noticed.drain(..) { home.gs.write_reg(reg, value); }
        self.renderer = e.renderer.take();
        drop(e);
        home.dmac.walked = false;
        home.dmac.fed = (self.dma.saturating_sub(now) / EE_PER_BUSCLK) as u32;
        self.marks.clear();
        self.out.shared.reports.lock().unwrap().clear();
        self.next = u64::MAX;
    }
}

impl Bus {
    pub(crate) fn engage(&mut self, now: u64, renderer: Box<dyn Renderer>, batch: Batch) {
        let p = self.pipe.as_mut().expect("a pipe");
        let home = Home { vif1: &mut self.vif1, gif: &mut self.gif, gs: &mut self.gs, dmac: &mut self.dmac, generation: &mut self.micro_gen[1] };
        p.engage(now, &mut self.vu1, home, renderer, batch);
    }

    /// VU1 and all that went with it are the machine's own again.
    pub(crate) fn unpipe(&mut self) {
        let now = self.clock();
        if let Some(p) = self.pipe.as_mut().filter(|p| p.on) {
            let home = Home { vif1: &mut self.vif1, gif: &mut self.gif, gs: &mut self.gs, dmac: &mut self.dmac, generation: &mut self.micro_gen[1] };
            p.release(now, &mut self.vu1, home);
        }
    }

    /// PATH3 has something for the GIF, or will have.
    pub(crate) fn path3_shares(&self) -> bool {
        self.dmac.ch[CH_GIF].running() || !self.gif.p3.is_empty() || self.gif.owner == 3 || self.gif.ip3
    }

    /// Follows VIF1's stream up to `horizon` at most. True when other units may
    /// go on now or the GS has to send data to the EE.
    pub(crate) fn walk(&mut self, spr: &mut [u8], now: u64, horizon: u64) -> bool {
        let mut p = self.pipe.take().expect("a pipe");
        p.next = u64::MAX;
        p.seen = false;
        while p.runs.front().is_some_and(|r| r.1 <= now) { p.runs.pop_front(); }
        // PATH3 competes for the GIF: everything at its own time.
        let limit = if self.path3_shares() { now } else { horizon.max(now) };
        self.stream(&mut p, spr, now, limit);
        let seen = p.seen || p.readback;
        self.pipe = Some(p);
        seen
    }

    fn stream(&mut self, p: &mut Pipe, spr: &mut [u8], now: u64, limit: u64) {
        let later = limit.max(now + FIFO);
        loop {
            // First what is in the FIFO, or waits to be done.
            let mut held = false;
            if !self.vif1.stalled() && (!self.vif1.fifo.is_empty() || self.vif1.stop_req || self.vif1.dn == 4
                || matches!(self.vif1.state, State::Wait(_)))
            {
                let mut fifo = std::mem::take(&mut self.vif1.fifo);
                let quads = fifo.len().div_ceil(4) as u64;
                let mut base = 0;
                let ends = Ends { vif: &mut self.vif1, gif: &mut self.gif, gs: &mut self.gs };
                let n = p.decode(ends, &fifo, &mut base, now, limit);
                p.dma = p.dma.max(base + EE_PER_BUSCLK * quads);
                fifo.skip(n);
                self.vif1.fifo = fifo;
                if p.readback { return; }
                held = p.held || !self.vif1.fifo.is_empty();
            }
            // The channel.
            let ch = &self.dmac.ch[CH_VIF1];
            let on = self.dmac.runnable(CH_VIF1) && !dmac::to_memory(CH_VIF1, ch.chcr);
            if on && !p.moving { p.dma = p.dma.max(now); }
            p.moving = on;
            if !on { return; }
            let drain = self.dmac.mfifo_drain() == Some(CH_VIF1);
            let plain = |a: u32| a & 0x8000_0000 != 0 || !dmac::in_vu_window(a);
            if held || self.vif1.stalled() || ch.stall_ctl || ch.in_ring || drain || !plain(ch.madr) || !plain(ch.tadr) {
                if self.trickle(p, spr, now, held) { continue; }
                return;
            }
            match ch.phase {
                Phase::Off => return,
                Phase::Data if ch.qwc == 0 => {
                    let last = ch.end_after || ch.mode() != dmac::MOD_CHAIN;
                    if last && p.dma > now {
                        p.next = p.next.min(p.dma);
                        return;
                    }
                    self.block_done(CH_VIF1);
                    p.seen |= last;
                }
                Phase::Data => {
                    let ahead = limit.saturating_sub(p.dma) / EE_PER_BUSCLK;
                    if ahead == 0 {
                        p.next = p.next.min(later);
                        return;
                    }
                    let (mem, at) = if ch.madr & 0x8000_0000 != 0 {
                        (&spr[..], (ch.madr & 0x3FF0) as usize)
                    } else {
                        (&self.ram[..], (ch.madr & RAM_MASK & !15) as usize)
                    };
                    let mut n = (ch.qwc as usize).min((mem.len() - at) / 16).min(ahead as usize);
                    // VU memory can interrupt a mirrored RAM span.
                    if ch.madr < VU_BASE { n = n.min(((VU_BASE - (ch.madr & !15)) / 16) as usize); }
                    // SAFETY: any bits are a word.
                    let (before, words, _) = unsafe { mem[at..at + 16 * n].align_to::<u32>() };
                    assert!(before.is_empty() && words.len() == 4 * n, "RAM is aligned");
                    let mut base = p.dma;
                    let ends = Ends { vif: &mut self.vif1, gif: &mut self.gif, gs: &mut self.gs };
                    let took = p.decode(ends, words, &mut base, now, limit);
                    let quads = took.div_ceil(4);
                    self.vif1.fifo.push_slice(&words[took..4 * quads]);
                    let ch = &mut self.dmac.ch[CH_VIF1];
                    ch.sis_seen = false;
                    ch.madr = ch.madr.wrapping_add(16 * quads as u32);
                    ch.qwc -= quads as u32;
                    p.dma = base + EE_PER_BUSCLK * quads as u64;
                    // A command with the i bit waits for its own time.
                    if quads == 0 && !p.held && !p.readback {
                        p.next = p.next.min(later);
                        return;
                    }
                }
                Phase::Tag => {
                    let at = p.dma + EE_PER_BUSCLK;
                    if at > limit {
                        p.next = p.next.min(later);
                        return;
                    }
                    let (tadr, chcr) = (ch.tadr, ch.chcr);
                    let q = self.dma_read(spr, tadr);
                    let id = (q[0] >> 28) & 7;
                    let last = matches!(id, dmac::TAG_REFE | dmac::TAG_END)
                        || id == dmac::TAG_RET && chcr & dmac::CHCR_ASP == 0
                        || q[0] >> 31 != 0 && chcr & dmac::CHCR_TIE != 0;
                    // The EE may still add to a list until its end is read.
                    if last && at > now {
                        p.next = p.next.min(at);
                        return;
                    }
                    self.dmac.take_tag(CH_VIF1, q, tadr, false);
                    p.dma = at;
                    if chcr & dmac::CHCR_TTE == 0 { continue; }
                    let mut base = at - EE_PER_BUSCLK;
                    let ends = Ends { vif: &mut self.vif1, gif: &mut self.gif, gs: &mut self.gs };
                    let took = p.decode(ends, &q[2..], &mut base, now, limit);
                    self.vif1.fifo.push_slice(&q[2 + took..]);
                    p.dma = base + EE_PER_BUSCLK;
                }
            }
            if p.readback { return; }
            if p.held && matches!(self.dmac.ch[CH_VIF1].phase, Phase::Data) {
                self.trickle(p, spr, now, true);
                return;
            }
        }
    }

    /// Channel 1 the ordinary way: up to `now`, through VIF1's FIFO. True when
    /// VIF1 can go on.
    fn trickle(&mut self, p: &mut Pipe, spr: &mut [u8], now: u64, held: bool) -> bool {
        let slots = (now.saturating_sub(p.dma) / EE_PER_BUSCLK) as u32;
        let mut used = if slots == 0 { 0 } else { self.ch_run(CH_VIF1, spr, slots) };
        // After an error VIF1 lets everything pass, a quadword at a time.
        while used < slots && self.vif1.failed() && self.ch_run(CH_VIF1, spr, 1) != 0 { used += 1; }
        p.dma += used as u64 * EE_PER_BUSCLK;
        // Nothing came, or nothing fit in.
        if used < slots { p.dma = now; }
        let ch = &self.dmac.ch[CH_VIF1];
        if used != 0 {
            p.seen |= !ch.running();
            if !held {
                p.vif = p.vif.max(p.dma);
                return true;
            }
        }
        if !ch.running() {
            p.moving = false;
            return false;
        }
        const ROOM: u32 = vif::VIF1_FIFO_QW as u32;
        let room = ROOM.saturating_sub(self.vif1.fifo.len().div_ceil(4) as u32);
        let full = room == 0 && if ch.phase == Phase::Data { ch.qwc != 0 } else { ch.chcr & dmac::CHCR_TTE != 0 };
        // While VIF1 is held up only the end of the transfer can be seen.
        let turn = if held {
            if full || ch.qwc > room { return false; }
            ch.qwc.max(1)
        } else if used == 0 && slots != 0 { ROOM } else { ch.qwc.clamp(1, ROOM) };
        p.next = p.next.min(p.dma.max(now) + turn as u64 * EE_PER_BUSCLK);
        false
    }
}

/// A list handed on elsewhere leaves nothing to look through.
#[test]
fn the_watch_starts_over_with_a_shorter_list() {
    struct Sink;
    impl Renderer for Sink {
        fn name(&self) -> &str { "sink" }
        fn is_gpu(&self) -> bool { true }
    }
    let mut e = Engine::new();
    e.renderer = Some(Box::new(Sink));
    e.gs.events = Some(vec![GsEvent::Image(0); 2]);
    (e.scanned, e.queued) = (5, 5);
    e.watch();
    assert_eq!(e.scanned, 2);
}
