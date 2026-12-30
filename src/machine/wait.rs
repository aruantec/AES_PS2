//! Wait loops of the EE, proven instead of executed.
//!
//! Games spend much of a field in short loops that poll a register or count
//! down while a transfer runs, and the scheduler then hands the EE one 16-QW
//! slice after the other. [`Wait::prove`] follows one trip of the loop the EE
//! stands in and shows that every further trip repeats it: each register and
//! each stored word is constant or moves by a fixed amount per trip, and no
//! branch changes its mind for [`Wait::limit`] cycles. Until then the EE's
//! state is known at every cycle without running it. The machine keeps its
//! service points, writes the loop's stores at each of them, and drops the
//! proof as soon as a value the loop reads, its code or an interrupt line
//! changes. Every instruction accepted here takes one cycle, but for system
//! calls that only return a value or count a semaphore ([`PlainCall`]): the
//! idle thread of a game may ask an empty queue for work all the time.
//!
//! [`PlainCall`]: crate::hle::PlainCall
use crate::bus::{Bus, RAM_MASK, RAM_WINDOW_END};
use aruanps2_ee::{EXCEPTION_CYCLES, Ee, HLE_CYCLES, Inst, Op, decode, reg, status};

/// Longest trip in instructions.
const TRIP: usize = 192;
const SLOTS: usize = 24;
const LOADS: usize = 40;
/// Pages its code lies in.
const PAGES: usize = 8;

/// A register or stored word on trip n: `v + n * d`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Line {
    v: i64,
    d: i64,
    /// Holds the unchanged value of load `raw - 1`.
    raw: u8,
}

fn fixed(v: i64) -> Line { Line { v, d: 0, raw: 0 } }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Place {
    Ram(u32),
    Scratch(u32),
    Device(u32),
}

#[derive(Clone, Copy)]
struct Step {
    pc: u32,
    inst: Inst,
    /// Cycles from the start of the trip.
    at: u32,
}

/// A value the loop reads and never writes.
#[derive(Clone, Copy)]
struct Load {
    step: usize,
    place: Place,
    size: u32,
    /// The bits the loop depends on.
    mask: u64,
    seen: u64,
}

/// A word the loop stores.
#[derive(Clone, Copy)]
struct Slot {
    place: Place,
    size: u32,
    /// At the start of trip 0, and per trip.
    first: i64,
    d: i64,
    now: Line,
    /// Last value written to memory.
    kept: i64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    /// One trip on the current state.
    First,
    /// The same trip for every n.
    Proof,
    /// The last, partial trip, whose first instruction is at this cycle.
    Tail(u64),
}

pub(super) struct Wait {
    steps: Vec<Step>,
    /// Length of a trip in instructions, and in cycles.
    trip: usize,
    span: u64,
    /// The instructions that are system calls.
    calls: Vec<usize>,
    /// Semaphores and how far this trip moved their counts so far.
    counts: Vec<(u32, i32)>,
    regs: [Line; 32],
    base: [Line; 32],
    from: (u32, u32, bool),
    start: u64,
    slots: Vec<Slot>,
    /// Instruction, slot and value of every store.
    stores: Vec<(usize, usize, Line)>,
    loads: Vec<Load>,
    /// Bits outside a load's mask that changed: cycle, load, value before.
    changes: Vec<(u64, usize, u64)>,
    /// Physical address and stamp of the code pages.
    pages: Vec<(u32, u64)>,
    /// Trips the proof holds for.
    trips: u64,
    /// Cycles from `start` the EE can stand here.
    pub limit: u64,
    /// The loop reads device registers.
    pub devices: bool,
    /// What the data cache hid at the proof (`crate::dcache`).
    apart: u64,
    /// Where the last slices ended.
    last: [u32; 4],
    skip: [u8; 256],
    back: [u8; 256],
    /// Cycles the EE did not have to execute.
    #[cfg(test)]
    pub stood: u64,
}

impl Default for Wait {
    fn default() -> Self {
        Wait {
            steps: Vec::with_capacity(TRIP),
            trip: 0,
            span: 0,
            calls: Vec::new(),
            counts: Vec::new(),
            regs: [Line::default(); 32],
            base: [Line::default(); 32],
            from: (0, 0, false),
            start: 0,
            slots: Vec::with_capacity(SLOTS),
            stores: Vec::with_capacity(SLOTS),
            loads: Vec::with_capacity(LOADS),
            changes: Vec::new(),
            pages: Vec::with_capacity(PAGES),
            trips: 0,
            limit: 0,
            devices: false,
            apart: 0,
            last: [0; 4],
            skip: [0; 256],
            back: [0; 256],
            #[cfg(test)]
            stood: 0,
        }
    }
}

/// `v + n * d` stays within `lo..=hi` for n below the shrunk `trips`.
fn within(v: i128, d: i128, lo: i128, hi: i128, trips: &mut u64) -> Option<()> {
    if v < lo || v > hi { return None; }
    if d != 0 {
        let n = if d > 0 { (hi - v) / d } else { (v - lo) / -d } + 1;
        *trips = (*trips).min(n.min(u64::MAX as i128) as u64);
    }
    Some(())
}

/// The sign-extended 32-bit result `v + n * d`.
fn word(v: i64, d: i64, trips: &mut u64) -> Option<Line> {
    if d == 0 { return Some(fixed(v as i32 as i64)); }
    within(v as i128, d as i128, i32::MIN as i128, i32::MAX as i128, trips)?;
    Some(Line { v, d, raw: 0 })
}

fn long(v: i64, d: i64, trips: &mut u64) -> Option<Line> {
    if d != 0 { within(v as i128, d as i128, -(1 << 62), 1 << 62, trips)?; }
    Some(Line { v, d, raw: 0 })
}

/// `a < b` (signed) on every trip.
fn less(a: Line, b: Line, trips: &mut u64) -> Option<bool> {
    let (v, d) = (a.v as i128 - b.v as i128, a.d as i128 - b.d as i128);
    if v < 0 {
        if d > 0 { within(v, d, v, -1, trips)?; }
    } else if d < 0 {
        within(v, d, 0, v, trips)?;
    }
    Some(v < 0)
}

fn below(a: Line, b: Line, trips: &mut u64) -> Option<bool> {
    if a.d == 0 && b.d == 0 { return Some((a.v as u64) < b.v as u64); }
    for l in [a, b] { within(l.v as i128, l.d as i128, 0, i64::MAX as i128, trips)?; }
    less(a, b, trips)
}

fn equal(a: Line, b: Line, trips: &mut u64) -> Option<bool> {
    let (v, d) = (a.v as i128 - b.v as i128, a.d as i128 - b.d as i128);
    if d == 0 { return Some(v == 0); }
    if v == 0 { return None; }
    if v % d == 0 && -v / d > 0 { *trips = (*trips).min((-v / d).min(u64::MAX as i128) as u64); }
    Some(false)
}

/// Registers whose reads have no effect and whose value stays until the
/// machine's next service point.
fn readable(pa: u32, size: u32) -> bool {
    match pa {
        0x1200_0000..=0x1200_1fff => true,
        0x1000_3000..=0x1000_3fff | 0x1000_8000..=0x1000_e0ff
            | crate::intc::I_STAT | crate::intc::I_MASK => size <= 4,
        _ => false,
    }
}

fn read(place: Place, size: u32, bus: &mut Bus, scratch: &[u8]) -> u64 {
    let bytes = match place {
        Place::Ram(at) => &bus.ram[at as usize..][..size as usize],
        Place::Scratch(at) => &scratch[at as usize..][..size as usize],
        Place::Device(pa) => {
            let v = if pa >= 0x1200_0000 { bus.gs.priv_read((pa - 0x1200_0000) & !7) >> (8 * (pa & 7)) }
                else { bus.hw_read32(pa) as u64 >> (8 * (pa & 3)) };
            return v & (u64::MAX >> (64 - 8 * size));
        }
    };
    bytes.iter().rev().fold(0, |v, &b| v << 8 | b as u64)
}

fn write(place: Place, size: u32, v: i64, bus: &mut Bus, scratch: &mut [u8]) {
    let bytes = &v.to_le_bytes()[..size as usize];
    match place {
        Place::Ram(at) => bus.ram.write_span(at as usize, size as usize).copy_from_slice(bytes),
        Place::Scratch(at) => scratch[at as usize..][..size as usize].copy_from_slice(bytes),
        Place::Device(_) => unreachable!(),
    }
}

fn overlap(a: Place, n: u32, b: Place, m: u32) -> bool {
    match (a, b) {
        (Place::Ram(a), Place::Ram(b)) | (Place::Scratch(a), Place::Scratch(b)) => a < b + m && b < a + n,
        _ => false,
    }
}

impl Wait {
    /// The EE ended this slice next to where it ended one of the last (a loop
    /// may lead through a few functions), and the loop around `pc` did not
    /// just turn out to be something else.
    #[inline]
    pub fn likely(&mut self, pc: u32) -> bool {
        let near = self.last.iter().any(|l| pc.wrapping_sub(*l).wrapping_add(128) <= 256);
        self.last = [pc, self.last[0], self.last[1], self.last[2]];
        if !near { return false; }
        let skip = &mut self.skip[(pc >> 2) as usize & 255];
        if *skip == 0 { return true; }
        *skip -= 1;
        false
    }

    pub fn reads_gif(&self) -> bool {
        self.devices && self.loads.iter().any(|l| matches!(l.place, Place::Device(0x1000_3000..=0x1000_37ff)))
    }

    /// Shows that the EE repeats the trip that starts at its current state.
    pub fn prove(&mut self, ee: &Ee, bus: &mut Bus) -> bool {
        let done = self.try_prove(ee, bus).is_some();
        let slot = (ee.pc >> 2) as usize & 255;
        self.back[slot] = if done { 0 } else { (2 * self.back[slot] + 1).min(63) };
        self.skip[slot] = self.back[slot];
        done
    }

    fn try_prove(&mut self, ee: &Ee, bus: &mut Bus) -> Option<()> {
        if !ee.quiet() || bus.trace.is_some() { return None; }
        self.apart = bus.dcache.turn();
        self.from = (ee.pc, ee.next_pc, ee.in_delay);
        self.start = ee.cycles;
        self.slots.clear();
        self.stores.clear();
        self.loads.clear();
        self.changes.clear();
        self.pages.clear();
        self.trips = 1 << 31;
        self.devices = false;
        for (l, g) in self.regs.iter_mut().zip(&ee.gpr) { *l = fixed(*g as u64 as i64); }
        self.base = self.regs;
        self.trip = 0;
        self.span = 0;
        self.calls.clear();
        self.counts.clear();
        let mut at = self.from;
        loop {
            at = self.step(self.trip, at, Pass::First, ee, bus)?;
            self.trip += 1;
            // Elsewhere in the trip the same function may have been called
            // from another place.
            if at == self.from && self.regs[31].v == self.base[31].v { break; }
            if self.trip == TRIP { return None; }
        }
        if self.counts.iter().any(|c| c.1 != 0) { return None; }
        self.counts.clear();
        // What one trip changed is the step per trip, if the proof agrees.
        for (b, l) in self.base.iter_mut().zip(&self.regs) { b.d = l.v.checked_sub(b.v)?; }
        for s in &mut self.slots {
            s.d = s.now.v.checked_sub(s.first)?;
            s.now = Line { v: s.first, d: s.d, raw: 0 };
        }
        self.regs = self.base;
        for n in 0..self.trip { at = self.step(n, at, Pass::Proof, ee, bus)?; }
        if at != self.from { return None; }
        for i in 0..32 {
            let (b, l) = (self.base[i], self.regs[i]);
            if (l.v, l.d) != (b.v + b.d, b.d) { return None; }
            self.uses(l);
        }
        if self.slots.iter().any(|s| (s.now.v, s.now.d) != (s.first + s.d, s.d)) { return None; }
        let compare = ee.cop0[reg::COMPARE].wrapping_sub(ee.cop0[reg::COUNT]);
        self.limit = self.trips.saturating_mul(self.span).min(1 << 31);
        if compare != 0 { self.limit = self.limit.min(compare as u64); }
        if let Some(h) = &bus.hle { self.limit = self.limit.min(h.block_budget(&ee.r)); }
        Some(())
    }

    /// The loop holds system calls: not every cycle ends an instruction.
    pub fn calls(&self) -> bool {
        !self.calls.is_empty()
    }

    /// How many instructions of a trip begin before its cycle `r`.
    fn begun(&self, r: u64) -> usize {
        self.steps[..self.trip].partition_point(|s| (s.at as u64) < r)
    }

    /// The first cycle from `done` on, counted from the start of the proof,
    /// at which the EE would end a run: with the instruction it executes, or
    /// between the exception of a system call and the call itself.
    pub fn stop(&self, done: u64) -> u64 {
        let r = done % self.span;
        let n = self.begun(r);
        if n == 0 || self.steps[n - 1].at as u64 + 1 == r { return done; }
        done - r + if n == self.trip { self.span } else { self.steps[n].at as u64 }
    }

    /// A value is used as a whole: the load behind it may not change.
    fn uses(&mut self, l: Line) {
        if l.raw != 0 { self.loads[l.raw as usize - 1].mask = !0; }
    }

    fn place(&self, base: Line, imm: u32, size: u32, store: bool, pass: Pass, ee: &Ee, bus: &Bus) -> Option<Place> {
        if base.d != 0 { return None; }
        let va = (base.v as u32).wrapping_add(imm);
        if va & (size - 1) != 0 { return None; }
        let (pa, scratch) = ee.native_address(va, store)?;
        if scratch { return Some(Place::Scratch(pa)); }
        // The last trip still saw what was there before it ended the wait.
        if !matches!(pass, Pass::Tail(_)) && crate::jit::under_cache(ee, bus, va, pa, size) { return None; }
        if pa < RAM_WINDOW_END {
            let at = pa & RAM_MASK;
            return ((at + size) as usize <= bus.ram.len()).then_some(Place::Ram(at));
        }
        (!store && readable(pa, size)).then_some(Place::Device(pa))
    }

    /// Executes instruction `n` of the trip at `at` (address, next address,
    /// in a delay slot) and returns the next one's.
    fn step(&mut self, n: usize, at: (u32, u32, bool), pass: Pass, ee: &Ee, bus: &mut Bus) -> Option<(u32, u32, bool)> {
        let (pc, next, _) = at;
        if pass == Pass::First {
            if pc & 3 != 0 || (bus.hle.is_some() && pc & 0xffff_e000 == 0x8000_0000) { return None; }
            let (pa, false) = ee.native_address(pc, false)? else { return None };
            if pa >= RAM_WINDOW_END { return None; }
            let page = pa & RAM_MASK & !4095;
            if !self.pages.iter().any(|p| p.0 == page) {
                if self.pages.len() == PAGES { return None; }
                self.pages.push((page, bus.ram.protect(page)));
            }
            let raw = u32::from_le_bytes(bus.ram[(pa & RAM_MASK) as usize..][..4].try_into().unwrap());
            if self.steps.get(n).is_none_or(|s| s.pc != pc || s.inst.raw != raw) {
                self.steps.truncate(n);
                self.steps.push(Step { pc, inst: decode(raw), at: 0 });
            }
            self.steps[n].at = self.span as u32;
            self.span += 1;
        }
        let i = self.steps[n].inst;
        debug_assert_eq!(self.steps[n].pc, pc);
        let s = self.regs[i.rs as usize];
        let t = self.regs[i.rt as usize];
        let mut trips = self.trips;
        let zero = fixed(0);
        let on = Some((next, next.wrapping_add(4), false));
        let mut go = on;
        let target = pc.wrapping_add(4).wrapping_add(i.imm << 2);
        let mut out = (i.rd, None);
        // Whole-value uses, but for the operands an operation ignores and
        // the plain copies and masks below.
        let mut used = [Some(s), Some(t)];
        use Op::*;
        match i.op {
            Sll if i.rd == 0 => used = [None; 2],
            Sll | Srl | Sra | Dsll | Dsrl | Dsra | Dsll32 | Dsrl32 | Dsra32 => {
                if t.d != 0 { return None; }
                let (w, l) = (t.v as u32, t.v as u64);
                let sa = i.sa as u32;
                out.1 = Some(fixed(match i.op {
                    Sll => (w << sa) as i32 as i64,
                    Srl => (w >> sa) as i32 as i64,
                    Sra => (w as i32 >> sa) as i64,
                    Dsll => (l << sa) as i64,
                    Dsrl => (l >> sa) as i64,
                    Dsra => t.v >> sa,
                    Dsll32 => (l << (sa + 32)) as i64,
                    Dsrl32 => (l >> (sa + 32)) as i64,
                    _ => t.v >> (sa + 32),
                }));
                used[0] = None;
            }
            Addu => out.1 = Some(word(s.v.wrapping_add(t.v), s.d.checked_add(t.d)?, &mut trips)?),
            Subu => out.1 = Some(word(s.v.wrapping_sub(t.v), s.d.checked_sub(t.d)?, &mut trips)?),
            Daddu => out.1 = Some(long(s.v.wrapping_add(t.v), s.d.checked_add(t.d)?, &mut trips)?),
            And | Or | Xor => {
                out.1 = Some(if s.d == 0 && t.d == 0 {
                    fixed(match i.op { And => s.v & t.v, Or => s.v | t.v, _ => s.v ^ t.v })
                } else if i.op == Or && (s == zero || t == zero) {
                    if s == zero { t } else { s }
                } else {
                    return None;
                });
            }
            Slt | Sltu | Slti | Sltiu => {
                let b = if matches!(i.op, Slt | Sltu) { t } else { used[1] = None; out.0 = i.rt; fixed(i.imm as i32 as i64) };
                let f = if matches!(i.op, Slt | Slti) { less } else { below };
                out.1 = Some(fixed(f(s, b, &mut trips)? as i64));
            }
            Addiu | Daddiu => {
                let v = s.v.wrapping_add(i.imm as i32 as i64);
                out = (i.rt, Some(if i.op == Addiu { word(v, s.d, &mut trips)? } else { long(v, s.d, &mut trips)? }));
                used[1] = None;
            }
            Andi | Ori | Xori => {
                if s.d != 0 { return None; }
                let m = (i.imm & 0xffff) as i64;
                if i.op == Andi && s.raw != 0 {
                    let l = &mut self.loads[s.raw as usize - 1];
                    // Past a byte lies its sign.
                    l.mask |= if l.size > 1 || m < 0x100 { m as u64 } else { !0 };
                    used[0] = None;
                }
                out = (i.rt, Some(fixed(match i.op { Andi => s.v & m, Ori => s.v | m, _ => s.v ^ m })));
                used[1] = None;
            }
            Lui => {
                out = (i.rt, Some(fixed((i.imm << 16) as i32 as i64)));
                used = [None; 2];
            }
            Sync => used = [None; 2],
            J | Jal => {
                if i.op == Jal { out = (31, Some(fixed(pc.wrapping_add(8) as i32 as i64))); }
                go = Some((next, (pc.wrapping_add(4) & 0xf000_0000) | i.imm << 2, true));
                used = [None; 2];
            }
            Jr => {
                if s.d != 0 { return None; }
                go = Some((next, s.v as u32, true));
                used[1] = None;
            }
            Beq | Bne | Blez | Bgtz | Bltz | Bgez | Beql | Bnel | Blezl | Bgtzl | Bltzl | Bgezl => {
                if !matches!(i.op, Beq | Bne | Beql | Bnel) { used[1] = None; }
                let taken = match i.op {
                    Beq | Beql => equal(s, t, &mut trips)?,
                    Bne | Bnel => !equal(s, t, &mut trips)?,
                    Blez | Blezl => !less(zero, s, &mut trips)?,
                    Bgtz | Bgtzl => less(zero, s, &mut trips)?,
                    Bltz | Bltzl => less(s, zero, &mut trips)?,
                    _ => !less(s, zero, &mut trips)?,
                };
                go = if taken {
                    Some((next, target, true))
                } else if matches!(i.op, Beq | Bne | Blez | Bgtz | Bltz | Bgez) {
                    Some((next, next.wrapping_add(4), true))
                } else {
                    // The delay slot is nullified and takes no cycle.
                    Some((next.wrapping_add(4), next.wrapping_add(8), false))
                };
            }
            Lb | Lbu | Lh | Lhu | Lw | Lwu | Ld => {
                let size = match i.op { Lb | Lbu => 1, Lh | Lhu => 2, Ld => 8, _ => 4 };
                let place = self.place(s, i.imm, size, false, pass, ee, bus)?;
                used[1] = None;
                let slot = self.slots.iter().find(|x| overlap(x.place, x.size, place, size));
                let value = if let Some(x) = slot {
                    // Only the stored word itself, sign-extended as stored.
                    if x.place != place || x.size != size || i.op == Lwu { return None; }
                    x.now
                } else {
                    let v = if let Pass::Tail(start) = pass {
                        let l = self.loads.iter().position(|l| l.step == n)?;
                        let t = start + self.steps[n].at as u64;
                        self.changes.iter().find(|c| c.1 == l && c.0 > t).map_or(self.loads[l].seen, |c| c.2)
                    } else { read(place, size, bus, &ee.scratchpad[..]) };
                    let mut value = fixed(match i.op {
                        Lb => v as i8 as i64,
                        Lh => v as i16 as i64,
                        Lw => v as i32 as i64,
                        _ => v as i64,
                    });
                    if pass == Pass::Proof {
                        if self.loads.len() == LOADS { return None; }
                        // Its bits count once something uses them.
                        self.loads.push(Load { step: n, place, size, mask: 0, seen: v });
                        self.devices |= matches!(place, Place::Device(_));
                        value.raw = self.loads.len() as u8;
                    }
                    value
                };
                out = (i.rt, Some(value));
            }
            Sw | Sd => {
                let size = if i.op == Sw { 4 } else { 8 };
                let place = self.place(s, i.imm, size, true, pass, ee, bus)?;
                let value = if i.op == Sw { word(t.v, t.d, &mut trips)? } else { Line { raw: 0, ..t } };
                let k = match self.slots.iter().position(|x| overlap(x.place, x.size, place, size)) {
                    Some(k) if self.slots[k].place == place && self.slots[k].size == size => k,
                    None if pass == Pass::First && self.slots.len() < SLOTS => {
                        if let Place::Ram(at) = place && self.pages.iter().any(|p| p.0 == at & !4095) { return None; }
                        let v = read(place, size, bus, &ee.scratchpad[..]);
                        let first = if size == 4 { v as i32 as i64 } else { v as i64 };
                        self.slots.push(Slot { place, size, first, d: 0, now: fixed(first), kept: first });
                        self.slots.len() - 1
                    }
                    _ => return None,
                };
                self.slots[k].now = value;
                if pass == Pass::Proof { self.stores.push((n, k, value)); }
            }
            Syscall => {
                if at.2 || ee.cop0[reg::STATUS] & (status::EXL | status::ERL | status::BEV) != 0 { return None; }
                let (num, arg) = (self.regs[3], self.regs[4]);
                let k = self.counts.iter().position(|c| c.0 == arg.v as u32);
                let moved = k.map_or(0, |k| self.counts[k].1);
                let call = bus.hle.as_ref()?.plain_call(num.v as i32, arg.v as u32, moved)?;
                if num.d != 0 || call.count.is_some() && arg.d != 0 { return None; }
                used = [Some(num), call.count.and(Some(arg))];
                match (k, call.count) {
                    (Some(k), Some(by)) => self.counts[k].1 += by,
                    (None, Some(by)) => self.counts.push((arg.v as u32, by)),
                    _ => {}
                }
                match pass {
                    Pass::First => self.span += (EXCEPTION_CYCLES + HLE_CYCLES + call.cycles) as u64 - 1,
                    Pass::Proof => {
                        // The kernel looks whether the game has a handler.
                        let place = Place::Ram(call.handler);
                        if self.loads.len() == LOADS || read(place, 4, bus, &[]) != 0 { return None; }
                        self.loads.push(Load { step: n, place, size: 4, mask: !0, seen: 0 });
                        self.calls.push(n);
                    }
                    Pass::Tail(_) => {}
                }
                out = (2, Some(fixed(call.result as i64)));
            }
            _ => return None,
        }
        for l in used.into_iter().flatten() { self.uses(l); }
        if let (r @ 1.., Some(v)) = out { self.regs[r as usize] = v; }
        self.trips = trips;
        // Code or a slot page the first pass met after a store to it.
        if pass == Pass::Proof && n == 0 && self.slots.iter().any(|s|
            matches!(s.place, Place::Ram(at) if self.pages.iter().any(|p| p.0 == at & !4095))) { return None; }
        go
    }

    /// At the service point `now`: everything the loop depends on is as it
    /// was, so the EE can stand in it until the next one.
    pub fn holds(&mut self, now: u64, bus: &mut Bus, scratch: &[u8]) -> bool {
        if self.apart != bus.dcache.turn() { return false; }
        if self.pages.iter().any(|&(pa, stamp)| bus.ram.protect(pa) != stamp) { return false; }
        for s in &self.slots {
            let v = read(s.place, s.size, bus, scratch);
            if v != s.kept as u64 & (u64::MAX >> (64 - 8 * s.size)) { return false; }
        }
        for (k, l) in self.loads.iter_mut().enumerate() {
            let v = read(l.place, l.size, bus, scratch);
            if v == l.seen { continue; }
            if (v ^ l.seen) & l.mask != 0 { return false; }
            self.changes.push((now, k, l.seen));
            l.seen = v;
        }
        // Only the last trip's loads can still be asked for.
        if self.changes.len() > 64 {
            let keep = now.saturating_sub(self.span);
            self.changes.retain(|c| c.0 >= keep);
        }
        true
    }

    /// Memory as the loop leaves it `done` cycles after its start.
    pub fn store(&mut self, done: u64, bus: &mut Bus, scratch: &mut [u8]) {
        if self.stores.is_empty() { return; }
        let (n, r) = ((done / self.span) as i64, self.begun(done % self.span));
        for (k, s) in self.slots.iter_mut().enumerate() {
            let this = self.stores.iter().rev().find(|x| x.1 == k && x.0 < r).map(|x| (x.2, n));
            let last = self.stores.iter().rev().find(|x| x.1 == k).map(|x| (x.2, n - 1));
            if let Some((l, n)) = this.or(last) && n >= 0 {
                let v = l.v + n * l.d;
                if v != s.kept {
                    write(s.place, s.size, v, bus, scratch);
                    s.kept = v;
                }
            }
        }
    }

    /// The EE's registers `done` cycles after the start of the proof.
    pub fn finish(&mut self, done: u64, ee: &mut Ee, bus: &mut Bus) {
        if done == 0 { return; }
        #[cfg(test)]
        { self.stood += done; }
        let (trips, r) = (done / self.span, done % self.span);
        let n = trips as i64;
        // The last one begun may be a system call that got no further than
        // its exception.
        let begun = self.begun(r);
        let entered = self.calls.iter().copied().find(|c| c + 1 == begun && self.steps[*c].at as u64 + 1 == r);
        let ended = begun - entered.is_some() as usize;
        for (l, b) in self.regs.iter_mut().zip(&self.base) { *l = fixed(b.v + n * b.d); }
        for s in &mut self.slots { s.now = fixed(s.first + n * s.d); }
        self.counts.clear();
        let mut at = self.from;
        for k in 0..ended {
            at = self.step(k, at, Pass::Tail(self.start + done - r), ee, bus).expect("a proven trip");
        }
        for (i, l) in self.regs.iter().enumerate().skip(1) { ee.r.set_gpr64(i, l.v as u64); }
        // A system call is an exception, no instruction that completes.
        let tail = self.calls.partition_point(|c| *c < ended);
        let made = trips * self.calls.len() as u64 + tail as u64;
        ee.retire_timed_block((trips * self.trip as u64 + ended as u64 - made) as u32, done as u32, at.0);
        ee.r.next_pc = at.1;
        ee.r.in_delay = at.2;
        if made != 0 {
            let last = self.calls[if tail != 0 { tail } else { self.calls.len() } - 1];
            ee.note_syscall(self.steps[last].pc);
            if let Some(h) = &mut bus.hle { h.made_plain_calls(made, &self.counts); }
        }
        if let Some(c) = entered { ee.enter_syscall(self.steps[c].pc); }
    }
}

#[cfg(test)]
mod tests {
    use crate::Ps2;
    use aruanps2_ee::EeBus;
    use crate::dmac::{CH_BASE, CH_VIF1, CHCR, CHCR_DIR, CTRL_DMAE, D_CTRL, MADR, QWC};

    const PROG: u32 = 0x0010_0000;
    const STACK: u32 = 0x8008_0000;
    const NOP: u32 = 0;

    fn i(op: u32, rs: u32, rt: u32, imm: i32) -> u32 { op << 26 | rs << 21 | rt << 16 | (imm as u32 & 0xffff) }
    fn r(funct: u32, rd: u32, rs: u32, rt: u32) -> u32 { rs << 21 | rt << 16 | rd << 11 | funct }
    fn addiu(rt: u32, rs: u32, imm: i32) -> u32 { i(9, rs, rt, imm) }

    /// A machine at `code` with a long VIF1 transfer under way: UNPACKs
    /// between runs of VIF NOPs, in tags of different lengths, so the
    /// channel's registers change all the time.
    fn machine(code: &[u32], fast: bool, quadwords: u32) -> Ps2 {
        let mut p = Ps2::new();
        p.set_recompilers(fast);
        for (k, w) in code.iter().enumerate() { p.bus.write32(PROG + 4 * k as u32, *w); }
        let (mut at, mut left, mut n) = (0x0030_0000u32, quadwords, 0u32);
        while left != 0 {
            let len = (3 + n * 7 % 40).min(left);
            left -= len;
            // CNT, the last tag END; the ID also shows in CHCR.
            let id = if left == 0 { 7 } else { 1 };
            p.bus.write32(at, len | id << 28 | (n & 3) << 26);
            for q in 1..=len {
                // UNPACK V4-32 of one vector, else NOPs.
                if q % 5 == 1 && q < len {
                    p.bus.write32(at + 16 * q + 12, 0x6c01_0000 | (n * 5 + q) & 0xff);
                } else if q % 5 == 2 {
                    for k in 0..4 { p.bus.write32(at + 16 * q + 4 * k, n * 0x10001 + q + k); }
                }
            }
            at += 16 * (len + 1);
            n += 1;
        }
        p.bus.dmac.write(D_CTRL, CTRL_DMAE);
        let ch = CH_BASE[CH_VIF1];
        p.bus.dmac.write(ch + MADR, 0);
        p.bus.dmac.write(ch + QWC, 0);
        p.bus.dmac.write(ch + crate::dmac::TADR, 0x0030_0000);
        p.bus.dmac.write(ch + CHCR, CHCR_DIR | 1 << 2 | 1 << 8);
        p.ee.jump(0x8000_0000 | PROG);
        p.ee.gpr[29] = STACK as i32 as i64 as u64 as u128;
        p
    }

    fn same(a: &Ps2, b: &Ps2, what: &str) {
        let regs = |p: &Ps2| (p.ee.gpr, p.ee.cop0, p.ee.pc, p.ee.next_pc, p.ee.in_delay, p.ee.cycles);
        let (x, y) = (regs(a), regs(b));
        assert_eq!((x.2, x.3, x.4, x.5), (y.2, y.3, y.4, y.5), "{what}: place");
        assert_eq!(x.0, y.0, "{what}: registers");
        assert_eq!(x.1, y.1, "{what}: COP0");
        let stack = (STACK & 0x1fff_ffff) as usize;
        assert_eq!(a.bus.ram[stack..stack + 64], b.bus.ram[stack..stack + 64], "{what}: stack");
        let ch = |p: &Ps2| { let c = &p.bus.dmac.ch[CH_VIF1]; (c.madr, c.tadr, c.qwc, c.chcr) };
        assert_eq!(ch(a), ch(b), "{what}: VIF1 channel");
        assert!(a.bus.vu1.data == b.bus.vu1.data, "{what}: VU1 memory");
    }

    /// The loops real games stand in during a transfer: the machine ends
    /// every run as when each instruction is executed, hardly executing any.
    #[test]
    fn loops_games_wait_in_end_like_executed_ones() {
        let chcr = [i(15, 0, 4, 0x1000), i(13, 4, 4, 0x9000)];
        // With the least share of cycles skipped, in percent. After the
        // transfer a native chain covers most of a long delay by itself.
        let loops: [(&str, Vec<u32>, u64); 5] = [
            // RenderWare's frame sync: two words equal, a flag and a hook,
            // with a branch likely that is or is not taken.
            ("likely", [&[addiu(8, 0, 1), i(43, 29, 8, 0)][..], &[i(35, 29, 3, 0), r(0x2d, 16, 0, 0), i(35, 29, 2, 4), i(21, 3, 2, 5), addiu(16, 0, 1),
                i(36, 29, 2, 8), i(4, 2, 0, 3), i(35, 29, 2, 12), addiu(16, 0, 1), i(35, 29, 2, 12),
                i(4, 2, 0, 3), r(0x2d, 4, 16, 0), NOP, NOP, i(20, 16, 0, 3), addiu(9, 9, 1), i(4, 0, 0, -17), i(15, 0, 16, 1),
                i(4, 0, 0, -19), addiu(10, 10, 1)]].concat(), 90),
            // A count of polls bounds the wait for the channel.
            ("poll", [&chcr[..], &[i(15, 0, 5, 0x100), addiu(6, 0, 0),
                r(0x2b, 2, 5, 3), i(5, 2, 0, 7), addiu(6, 6, 1), i(35, 4, 2, 0), i(12, 2, 2, 0x100),
                i(5, 2, 0, -6), r(0x2d, 3, 6, 0), addiu(9, 9, 1), i(4, 0, 0, -12), NOP]].concat(), 70),
            // A delay between two looks at a word.
            ("delay", vec![addiu(2, 0, 20000), addiu(2, 2, -1), NOP, NOP, NOP, NOP, i(5, 2, 0, -6), NOP,
                i(35, 29, 3, 32), i(4, 3, 0, -10), addiu(9, 9, 1), i(4, 0, 0, -12), NOP], 90),
            // The delay's counter lives on the stack.
            ("stack", [&chcr[..], &[addiu(6, 0, 1234), addiu(5, 0, -1), i(43, 29, 6, 4),
                NOP, i(35, 29, 2, 4), addiu(2, 2, -1), i(43, 29, 2, 4), i(35, 29, 3, 4), NOP,
                i(5, 3, 5, -6), NOP, i(35, 4, 3, 0), i(12, 3, 3, 0x100), i(4, 0, 0, -12), addiu(9, 9, 1)]].concat(), 20),
            // V-BLANK in the interrupt controller, acknowledged.
            ("vblank", vec![addiu(3, 0, 4), i(15, 0, 2, 0x1001), i(35, 2, 2, -4096), i(12, 2, 2, 4), NOP, NOP, NOP,
                i(4, 2, 0, -7), NOP, i(15, 0, 1, 0x1001), i(43, 1, 3, -4096), i(4, 0, 0, -11), addiu(9, 9, 1)], 90),
        ];
        for (name, code, share) in loops {
            let (mut a, mut b) = (machine(&code, true, 9000), machine(&code, false, 9000));
            let mut total = 0;
            for (k, n) in [17, 900, 31, 33, 5000, 1, 2, 77, 40_000, 3001, 260_000, 1023, 700_000].into_iter().enumerate() {
                a.run_cycles(n);
                b.run_cycles(n);
                total += n;
                same(&a, &b, &format!("{name}, run {k}"));
            }
            assert!(b.wait.stood == 0);
            assert!(a.wait.stood * 100 >= total * share, "{name}: only {} of {total} cycles", a.wait.stood);
            assert!(a.save_state() == b.save_state(), "{name}: machine state");
        }
    }

    /// What ends a wait: another master writes the polled word, the counter
    /// or the loop's code, and an interrupt arrives in the middle.
    #[test]
    fn a_wait_ends_with_the_value_code_or_interrupt_it_depends_on() {
        // t9 counts trips in a register, t8 those seen after the change.
        let code = [i(35, 29, 2, 16), i(43, 29, 25, 8), i(35, 29, 25, 8), i(5, 2, 0, 4), addiu(25, 25, 1),
            i(4, 0, 0, -6), NOP, NOP, addiu(24, 24, 1), i(4, 0, 0, -10), NOP];
        // toSPR / fromSPR would do; the VIF's reverse path is not needed: a
        // second normal DMA from the scratchpad writes RAM mid-wait.
        // The counter is read before it is stored: what lies there counts,
        // if it arrives between two trips (hence the length).
        let counter = [i(35, 29, 25, 8), i(35, 29, 2, 16), addiu(25, 25, 1), i(43, 29, 25, 8), NOP, NOP, i(4, 0, 0, -7), NOP];
        for (code, dest, words) in [
            (&code[..], STACK + 16, [1u32, 0, 0, 0]),
            (&code[..], STACK, [7, 0, 50, 0]),
            (&counter[..], STACK, [7, 0, 50, 0]),
            (&code[..], 0x8000_0000 | PROG, [i(35, 29, 2, 16), i(43, 29, 25, 8), addiu(24, 24, 3), i(5, 2, 0, 4)]),
        ] {
            let run = |fast| {
                let mut p = machine(code, fast, 3000);
                for (k, w) in words.iter().enumerate() {
                    p.ee.scratchpad[0x3f0 * 4 + 4 * k..][..4].copy_from_slice(&w.to_le_bytes());
                }
                // A long copy whose last quadword is the one that counts.
                use crate::dmac::{CH_SPR_FROM, SADR};
                let ch = CH_BASE[CH_SPR_FROM];
                let (n, last) = (200u32, dest & 0x1fff_ffff);
                for k in 0..(n - 1) * 16 { p.ee.scratchpad[(0x3f0 * 4 + 16 + k as usize) & 0x3fff] = 0; }
                let from = 0x0040_0000;
                p.bus.dmac.write(ch + MADR, from);
                p.bus.dmac.write(ch + SADR, 0x1000);
                p.bus.dmac.write(ch + QWC, n);
                p.bus.dmac.write(ch + CHCR, 1 << 8);
                p.run_cycles(3000);
                // Late in this one: the loop has long been stood in.
                let ahead = 16 * 899;
                p.bus.dmac.write(ch + MADR, last - ahead);
                p.bus.dmac.write(ch + SADR, 0xfc0u32.wrapping_sub(ahead) & 0x3ff0);
                p.bus.dmac.write(ch + QWC, 900);
                p.bus.dmac.write(ch + CHCR, 1 << 8);
                p.run_cycles(9001);
                p
            };
            let (mut a, mut b) = (run(true), run(false));
            assert!(a.wait.stood > 4000, "{dest:x}: {}", a.wait.stood);
            same(&a, &b, &format!("{dest:x}"));
            assert!(a.save_state() == b.save_state(), "{dest:x}");
        }
        // A timer interrupt with a handler that counts and returns.
        let run = |fast| {
            let mut p = machine(&code, fast, 3000);
            use crate::timer::{CMPE, CUE, T_BASE, T_COMP, T_MODE};
            for (k, w) in [0x3c1b_b000u32, i(35, 27, 26, 0x10), i(43, 27, 26, 0x10), 0x3c1b_b001, i(35, 27, 26, -4096),
                i(43, 27, 26, -4096), addiu(23, 23, 1), 0x4200_0018, NOP].into_iter().enumerate() {
                p.bus.write32(0x200 + 4 * k as u32, w);
            }
            p.bus.timers.write(T_BASE + T_COMP, 1777);
            p.bus.timers.write(T_BASE + T_MODE, CUE | CMPE | 1 << 6);
            p.bus.intc.mask = 1 << crate::intc::INT_TIM0;
            p.ee.cop0[aruanps2_ee::reg::STATUS] = 0x0001_0401;
            p.ee.refresh();
            for _ in 0..40 { p.run_cycles(777); }
            p
        };
        let (mut a, mut b) = (run(true), run(false));
        assert!(a.ee.gpr[23] >= 5, "{} interrupts", a.ee.gpr[23]);
        assert!(a.wait.stood > 20_000, "{}", a.wait.stood);
        same(&a, &b, "interrupt");
        assert!(a.save_state() == b.save_state());
    }

    /// An idle thread that asks an empty queue for work, through the calls of
    /// the kernel that guard it: every run ends as when all of it is executed,
    /// also in the middle of a call, with an interrupt on its way, and when
    /// that wakes a thread.
    #[test]
    fn an_idle_thread_that_calls_the_kernel_is_proven_as_well() {
        use crate::kernel::tests::{A0, A1, A2, A3, Asm, BASE, PARAM, RA, S0, S1, S2, STACKS, T0, V0, elf, log_of};
        const SP: u32 = 29;
        const QUEUE: u32 = PARAM + 0x200;
        let (look, irq, work) = (BASE + 0x1000, BASE + 0x2000, BASE + 0x3000);
        let sd = |a: &mut Asm, r, at| a.i(0x3f, SP, r, at);
        let ld = |a: &mut Asm, r, at| a.i(0x37, SP, r, at);
        // The queue: a mutex, the owner, how much there is.
        let mut q = Asm::new();
        q.addiu(SP, SP, -48);
        for (r, at) in [(RA, 0), (S0, 8), (S1, 16)] { sd(&mut q, r, at); }
        q.mov(S0, A0);
        q.lw(A0, S0, 0);
        q.sys(0x44);
        q.sys(0x2f);
        q.sw(V0, S0, 4);
        q.lw(S1, S0, 8);
        // Nothing comes from this one.
        q.lw(A0, S0, 12);
        q.sys(0x45);
        q.lw(A0, S0, 0);
        q.sys(0x42);
        q.mov(V0, S1);
        for (r, at) in [(RA, 0), (S0, 8), (S1, 16)] { ld(&mut q, r, at); }
        q.addiu(SP, SP, 48);
        q.jr(RA);
        // The V-BLANK: iSignalSema for the thread that works.
        let mut h = Asm::new();
        h.li(T0, QUEUE);
        h.lw(A0, T0, 16);
        h.sys(-0x43);
        h.i(9, 0, V0, 0);
        h.jr(RA);
        let mut w = Asm::new();
        w.li(S2, QUEUE);
        let again = w.here();
        w.lw(A0, S2, 16);
        w.sys(0x44);
        w.log_imm(7);
        w.br(4, 0, 0, again);
        let mut m = Asm::new();
        m.li(S2, QUEUE);
        for (init, to) in [(1, 0), (0, 12), (0, 16)] {
            m.li(A0, PARAM + 0x100);
            m.li(T0, init);
            m.sw(T0, A0, 8);
            m.li(T0, 1);
            m.sw(T0, A0, 4);
            m.sys(0x40);
            m.sw(V0, S2, to);
        }
        // CreateThread: function, stack, its size and the priority.
        m.li(A0, PARAM);
        for (v, at) in [(work, 4), (STACKS, 8), (0x1000, 12), (20, 20)] { m.li(T0, v); m.sw(T0, A0, at); }
        m.sys(0x20);
        m.mov(A0, V0);
        m.i(9, 0, A1, 0);
        m.sys(0x22);
        for (r, v) in [(A0, 2), (A1, irq), (A2, 0), (A3, 0)] { m.li(r, v); }
        m.sys(0x10);
        m.li(A0, 2);
        m.sys(0x14);
        // Below the thread from here on.
        m.sys(0x2f);
        m.mov(A0, V0);
        m.i(9, 0, A1, 100);
        m.sys(0x29);
        m.i(9, 0, S0, 0);
        let idle = m.here();
        m.mov(A0, S2);
        m.i(3, 0, 0, 0);
        *m.code.last_mut().unwrap() |= look >> 2;
        m.addiu(S0, S0, 1);
        m.br(4, V0, 0, idle);
        m.log_imm(9);
        m.spin();
        let image = elf(&[(BASE, &m), (look, &q), (irq, &h), (work, &w)], 0);
        let machine = |fast| {
            let mut p = Ps2::load_elf(&image).unwrap();
            p.set_recompilers(fast);
            p
        };
        let (mut a, mut b) = (machine(true), machine(false));
        let mut total = 0;
        let runs = (0..700u64).map(|n| 1 + n * 7919 % 613).chain([400_000, 3_000_001, 77, 6_000_000, 4096, 1_234_567]);
        for (k, n) in runs.enumerate() {
            a.run_cycles(n);
            b.run_cycles(n);
            total += n;
            same(&a, &b, &format!("run {k}"));
            if k % 100 == 0 { assert!(a.save_state() == b.save_state(), "run {k}"); }
        }
        assert!(a.save_state() == b.save_state());
        assert_eq!(log_of(&a), [7, 7]);
        assert_eq!(b.wait.stood, 0);
        assert!(a.wait.stood * 100 > total * 95, "only {} of {total} cycles", a.wait.stood);
    }

    /// An answer of the IOP reaches memory below a line the data cache holds,
    /// next to a word that is polled past the cache: the wait is over, and its
    /// last trip ends as begun.
    #[test]
    fn a_wait_ends_when_the_data_cache_begins_to_hide_something() {
        let code = [i(35, 28, 2, 80), addiu(25, 25, 1), i(4, 0, 0, -3), addiu(24, 2, 1)];
        for done in 1..=9 {
            let ready = |fast| {
                let mut p = machine(&code, fast, 0);
                p.ee.set_gpr32(28, STACK | 0x2000_0000);
                p.run_cycles(20_000);
                p
            };
            let (mut a, mut b) = (ready(true), ready(false));
            assert!(a.wait.stood > 0 && a.wait.prove(&a.ee, &mut a.bus));
            let line = (STACK & 0x1fff_ffff) + 64;
            let bus = &mut a.bus;
            bus.dcache.cache_op(0x18, line, &mut bus.ram);
            bus.ram.write_span(line as usize, 16).fill(0x11);
            assert!(bus.dcache.sif0(line, &[0x22; 16], &bus.ram));
            assert!(!a.wait.holds(a.ee.cycles + done, &mut a.bus, &a.ee.scratchpad[..]));
            a.wait.finish(done, &mut a.ee, &mut a.bus);
            b.run_cycles(done);
            same(&a, &b, &format!("{done} cycles"));
        }
    }

    /// Random loops: counters, copies, masks, comparisons, words on the
    /// stack, polls and early exits.
    #[test]
    fn random_loops_end_like_executed_ones() {
        let mut seed = 0x1234_5678u32;
        let mut rnd = move |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 3) % n
        };
        let mut stood = 0;
        for round in 0..400 {
            let mut code = vec![i(15, 0, 4, 0x1000), i(13, 4, 4, 0x9000)];
            for g in 8..16 {
                code.push(match rnd(4) {
                    0 => addiu(g, 0, rnd(400) as i32 - 200),
                    1 => i(15, 0, g, [0x7fff, 0x8000, 1, 0][rnd(4) as usize]),
                    2 => addiu(g, 0, [-1, 0, 1][rnd(3) as usize]),
                    _ => i(43, 29, g - 1, 4 * rnd(4) as i32),
                });
            }
            let head = code.len();
            let len = 2 + rnd(9);
            let mut exits = Vec::new();
            for _ in 0..len {
                let (a, b, c) = (8 + rnd(8), 8 + rnd(8), 8 + rnd(8));
                let small = rnd(9) as i32 - 4;
                code.push(match rnd(20) {
                    0..=4 => addiu(a, a, small),
                    5 => i(25, b, a, small),
                    6 => r(0x21, a, b, c),
                    7 => r(0x23, a, b, c),
                    8 => r([0x2d, 0x25][rnd(2) as usize], a, b, 0),
                    9 => i(12, b, a, [1, 0xff, 0x100, 0xffff][rnd(4) as usize]),
                    10 => i([10, 11][rnd(2) as usize], b, a, rnd(300) as i32 - 100),
                    11 => r([0x2a, 0x2b][rnd(2) as usize], a, b, c),
                    12 => i(43, 29, b, 4 * rnd(4) as i32),
                    13 => i(35, 29, a, 4 * rnd(4) as i32),
                    14 => i([63, 55][rnd(2) as usize], 29, b, 8 * rnd(2) as i32),
                    15 => i([32, 36, 33, 37][rnd(4) as usize], 29, a, 2 * rnd(8) as i32),
                    16 => i(35, 4, a, [0, 0x10, 0x20][rnd(3) as usize]),
                    17 => b << 16 | a << 11 | rnd(32) << 6 | [0, 2, 3, 0x38, 0x3c, 0x3f][rnd(6) as usize],
                    18 => i([4, 5, 20, 21][rnd(4) as usize], a, if rnd(2) == 0 { 0 } else { b }, 0),
                    _ => NOP,
                });
                if matches!(code.last().unwrap() >> 26, 4 | 5 | 20 | 21) {
                    exits.push(code.len() - 1);
                    code.push(if rnd(2) == 0 { NOP } else { addiu(c, c, small) });
                }
            }
            let (a, b) = (8 + rnd(8), if rnd(3) == 0 { 8 + rnd(8) } else { 0 });
            let back = head as i32 - code.len() as i32 - 1;
            let likely = rnd(2);
            code.push(match rnd(7) {
                0..=2 => i(5 + 16 * likely, a, b, back),
                3 => i(4 + 16 * likely, a, b, back),
                4 => i(6 + 16 * likely + rnd(2), a, 0, back),
                _ => i(1, a, 2 * likely + rnd(2), back),
            });
            code.push(if rnd(3) == 0 { addiu(a, a, -1) } else { NOP });
            for e in exits { code[e] |= (code.len() - e - 1) as u32; }
            // Leave, sometimes start over, and count it.
            code.push(addiu(25, 25, 1));
            let restart = -(code.len() as i32) - 1;
            code.extend([i(4, 0, 0, restart), NOP]);
            let (mut x, mut y) = (machine(&code, true, 900), machine(&code, false, 900));
            for k in 0..6 {
                let n = [40, 700, 9000][rnd(3) as usize] + rnd(64) as u64;
                x.run_cycles(n);
                y.run_cycles(n);
                same(&x, &y, &format!("round {round}, run {k}: {code:08x?}"));
            }
            stood += x.wait.stood;
        }
        assert!(stood > 1_000_000, "{stood}");
    }
}
