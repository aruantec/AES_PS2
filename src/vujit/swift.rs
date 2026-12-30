//! The swift form of a VU1 block: no check per operation, no clocks, no flag
//! records nobody can read, registers kept in the host's.
//!
//! The host runs with rounding toward zero, denormals read as zero and tiny
//! results flushed to zero, which is the VU's arithmetic for every value
//! below exponent 255. What is left is caught once, before the block leaves:
//! the host collects underflow, overflow and invalid operations in MXCSR, and
//! exponent 255 (a number to the VU, infinity or NaN to the host) survives
//! every sum and product, so looking at the last result of a chain finds it.
//! Until then the block only changes host registers, its stack frame and what
//! it can put back: in the rare bad case everything is undone and the block
//! runs again in the exact form.
//!
//! It is entered when nothing it does not keep can matter: enough budget, no
//! branch or end pending, both sticky sign / zero flags set already (they
//! nearly always are), and every operand read in its first cycles ready.
//! From there every issue clock is known at translation time.
use super::*;
use super::encode::*;
use super::native::{self, vf, vi, RESULT, ACC, CLIP_ISSUED, CLIP_JUDGED, CLIP_KNOWN, I, PC, Label};
use aruanps2_vu::{Upper, Lower, decode::{Cond, Efu, FcOp, FlOp, Fmac, IOp, Src}, E_BIT, D_BIT, I_BIT, M_BIT, T_BIT};
use std::mem::offset_of;

/// Shorter stretches are not worth the entry checks.
const LEAST: usize = 4;
/// Register numbers past the VFs: ACC.
const A: u8 = 32;

// Host registers. XMM0 - 2 are scratch, XMM3 gathers the largest result.
const SEEN: u8 = 3;
const FIRST: u8 = 4;
const LAST: u8 = 29;
const WIDE: u8 = 30; // and 31: scratch at 256 and 512 bits
/// AVX2 keeps XMM4 - 13 for values and XMM14 - 15 as the wide scratch.
const LAST_AVX2: u8 = 13;
const WIDE_AVX2: u8 = 14;
const RBX: u8 = 3;
const RSP: u8 = 4;
const RBP: u8 = 5; // the VI registers
const R10: u8 = 10; // data memory
const R12: u8 = 12; // the end of the issue log
const R11: u8 = 11; // CONSTANTS, and R15: the access clocks
const MASK: u8 = 7; // the scratch lane mask

/// Constants by offset from R11.
#[repr(C, align(64))]
struct Constants {
    magnitude: u32,
    sign: u32,
    /// The largest denormal.
    tiny: u32,
    /// Exponent 255 without the sign.
    limit: [u32; 4],
    /// 2^n and 2^-n for n = 4, 12, 15.
    up: [u32; 3],
    down: [u32; 3],
    /// The lane masks.
    masks: [u8; 16],
    reversed: [u8; 256],
}
static CONSTANTS: Constants = Constants {
    magnitude: 0x7fff_ffff,
    sign: 1 << 31,
    tiny: 0x7f_ffff,
    limit: [0xff00_0000; 4],
    up: [(127 + 4) << 23, (127 + 12) << 23, (127 + 15) << 23],
    down: [(127 - 4) << 23, (127 - 12) << 23, (127 - 15) << 23],
    masks: { let mut m = [0; 16]; let mut i = 0; while i < 16 { m[i] = i as u8; i += 1; } m },
    reversed: { let mut m = [0; 256]; let mut i = 0; while i < 256 { m[i] = (i as u8).reverse_bits(); i += 1; } m },
};

/// MXCSR while VU1 code runs: exceptions masked, rounding toward zero, tiny
/// results and denormal operands zero.
pub(super) const MXCSR: u32 = 0x1f80 | 3 << 13 | 1 << 15 | 1 << 6;
/// Invalid, overflow, underflow.
const TROUBLE: i8 = 0x19;

// The block's stack frame above the issue log and the 32 bytes of `TEMP`.
const FRAME: i32 = native::TEMP + 32;
const NOW: i32 = FRAME + 8; // MXCSR as the block leaves
const LOADED: i32 = FRAME + 12; // the I register, after a load in the block
const START: i32 = FRAME + 16; // the clock at the entry
/// Tests and observers count the blocks that made it, past the bails.
pub(super) const TABLE: i32 = FRAME + 24;
const KEPT: i32 = FRAME + 32; // what `undo` puts back: VI registers, and
const SCALARS: i32 = KEPT + 32; // [`Kept`] ranges, 16 bytes each
const SPILL: i32 = SCALARS + 16 * 8;
const OLD: i32 = SPILL + 33 * 16; // quadwords before each store
const OLD_AT: i32 = OLD + 16 * PAIRS as i32; // and their addresses
/// By pair: results and clip judgements a record needs later.
const STASH: i32 = OLD_AT + 4 * PAIRS as i32;
const CLIPS: i32 = STASH + 16 * PAIRS as i32;
/// See [`native::keep_log`].
pub(super) const BASE: i32 = CLIPS + 4 * PAIRS as i32;
/// The results behind [`RESULT`] records: one for each in the issue log.
pub(super) const RESULTS: i32 = BASE + 16;
/// AVX2 keeps a MOVE / MR32 source here while the upper op runs.
const COPY: i32 = RESULTS + 16 * LOG_PAIRS as i32;
pub(super) const SIZE: i32 = COPY + 16 - FRAME + 15 & !15;

pub(super) fn available() -> bool {
    encode::avx512() || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
}

fn last() -> u8 { if encode::avx512() { LAST } else { LAST_AVX2 } }
fn wide() -> u8 { if encode::avx512() { WIDE } else { WIDE_AVX2 } }

fn lane_mask(dest: u8) -> u8 { dest.reverse_bits() >> 4 }

/// A flag-setting operation: whether it accumulates, its destination
/// (0 - 31, [`A`]) and lanes.
fn arithmetic(up: Upper) -> Option<(bool, u8, u8)> {
    match up {
        Upper::Arith { op, acc, dest, fd, .. } if op.flags() =>
            Some((matches!(op, Fmac::Madd | Fmac::Msub), if acc { A } else { fd }, lane_mask(dest))),
        Upper::Opmula { .. } => Some((false, A, 7)),
        Upper::Opmsub { fd, .. } => Some((true, fd, 7)),
        _ => None,
    }
}

/// The lanes of register `r` a flag-setting operation computes with.
fn consumes(up: Upper, r: u8) -> u8 {
    let Some((accumulates, _, lanes)) = arithmetic(up) else { return 0 };
    let mut m = 0;
    if r == A { return if accumulates { lanes } else { 0 }; }
    match up {
        Upper::Arith { src, fs, ft, .. } => {
            if fs == r { m |= lanes; }
            match src {
                Src::Ft if ft == r => m |= lanes,
                Src::Bc(c) if ft == r => m |= 1 << c,
                _ => {}
            }
        }
        Upper::Opmula { fs, ft } | Upper::Opmsub { fs, ft, .. } => if fs == r || ft == r { m = 7; },
        _ => {}
    }
    m
}

/// The VF register and lanes (or ACC) an upper / a lower operation writes.
fn upper_write(up: Upper) -> Option<(u8, u8)> {
    match up {
        Upper::Arith { acc, dest, fd, .. } => Some((if acc { A } else { fd }, lane_mask(dest))),
        Upper::Opmula { .. } => Some((A, 7)),
        Upper::Opmsub { fd, .. } => Some((fd, 7)),
        Upper::Abs { dest, ft, .. } | Upper::Ftoi { dest, ft, .. } | Upper::Itof { dest, ft, .. } => Some((ft, lane_mask(dest))),
        _ => None,
    }.filter(|&(r, m)| r != 0 && m != 0)
}
fn lower_write(lo: Lower) -> Option<(u8, u8)> {
    match lo {
        Lower::Lq { dest, ft, .. } | Lower::Lqi { dest, ft, .. } | Lower::Lqd { dest, ft, .. }
        | Lower::Move { dest, ft, .. } | Lower::Mr32 { dest, ft, .. } | Lower::Mfir { dest, ft, .. }
        | Lower::Mfp { dest, ft } => Some((ft, lane_mask(dest))),
        _ => None,
    }.filter(|&(r, m)| r != 0 && m != 0)
}

/// The VI register a lower operation writes.
fn integer_write(lo: Lower) -> Option<u8> {
    match lo {
        Lower::Lqi { is: r, .. } | Lower::Lqd { is: r, .. } | Lower::Sqi { it: r, .. } | Lower::Sqd { it: r, .. }
        | Lower::Ilw { it: r, .. } | Lower::Ilwr { it: r, .. } | Lower::Iaddiu { it: r, .. } | Lower::Isubiu { it: r, .. }
        | Lower::Iaddi { it: r, .. } | Lower::Ialu { id: r, .. } | Lower::Mtir { it: r, .. } | Lower::Xtop { it: r }
        | Lower::Xitop { it: r } | Lower::Fcget { it: r } | Lower::Fm { it: r, .. } | Lower::Bal { it: r, .. } | Lower::Jalr { it: r, .. } => Some(r),
        Lower::Fc { .. } => Some(1),
        _ => None,
    }
}

fn known(pair: &MicroPair) -> bool {
    let (up, lo, uw, _) = pair.pipes();
    if uw & (E_BIT | D_BIT | T_BIT | M_BIT) != 0 || arithmetic(up).is_some_and(|a| a.2 == 0) { return false; }
    // ADDi uses operand-dependent rounding and the exact native helper.
    let upper = !matches!(up, Upper::Invalid(_) | Upper::Arith { op: Fmac::Add, src: Src::I, .. });
    let lower = matches!(lo, Lower::Nop | Lower::Lq { .. } | Lower::Lqi { .. } | Lower::Lqd { .. } | Lower::Sq { .. }
        | Lower::Sqi { .. } | Lower::Sqd { .. } | Lower::Ilw { .. } | Lower::Ilwr { .. } | Lower::Isw { .. } | Lower::Iswr { .. }
        | Lower::Iaddiu { .. } | Lower::Isubiu { .. } | Lower::Iaddi { .. } | Lower::Ialu { .. } | Lower::Move { .. }
        | Lower::Mr32 { .. } | Lower::Mtir { .. } | Lower::Mfir { .. } | Lower::Div { .. } | Lower::Sqrt { .. } | Lower::Rsqrt { .. }
        | Lower::Waitq | Lower::Xtop { .. } | Lower::Xitop { .. } | Lower::Fcget { .. } | Lower::Fm { .. } | Lower::Br { .. } | Lower::Bal { .. }
        | Lower::Jr { .. } | Lower::Jalr { .. } | Lower::Mfp { .. } | Lower::Waitp
        | Lower::Efu { op: Efu::Esadd | Efu::Ersadd | Efu::Eleng, .. })
        || matches!(lo, Lower::Fc { op, .. } if op != FcOp::Set);
    upper && lower
}

/// Where the Q result in flight stands.
#[derive(Clone, Copy, PartialEq)]
enum Q { Unknown, Due(i32), Landed }

fn waits(lo: Lower) -> bool { matches!(lo, Lower::Div { .. } | Lower::Sqrt { .. } | Lower::Rsqrt { .. } | Lower::Waitq) }

/// The newest P result in flight: from before the block, or due at a clock
/// and issued at another.
#[derive(Clone, Copy, PartialEq)]
enum P { Unknown, Due(i32, i32) }

/// The timetable of a block: when each pair issues, from the entry on.
struct Times {
    issue: Vec<i32>,
    /// The newest MAC result landed before each FMAND / FMEQ / FMOR.
    mac: Vec<Option<usize>>,
    /// Per register and lane: read in the cycle (0 - 2) of a pair before the
    /// block wrote it.
    early: Vec<(u8, u8, i32)>,
    /// The pair that waits for a division from before the block. If that is
    /// still under way, all that follows moves by a time only known then.
    fence: Option<usize>,
    /// When the first EFU operation issues: a P result from before the block
    /// must not hold it up then.
    elementary: Option<i32>,
}

/// The pairs from the first on that have a swift form, and their times.
fn timetable(pairs: &[MicroPair]) -> Times {
    let mut written = [None::<i32>; 128];
    let mut t = Times { issue: Vec::new(), mac: Vec::new(), early: Vec::new(), fence: None, elementary: None };
    // The clock of the pair at the fence, once past it.
    let mut fence = i32::MIN;
    let mut q = Q::Unknown;
    let mut p = P::Unknown;
    let mut flags: Vec<(usize, i32)> = Vec::new();
    for (n, pair) in pairs.iter().enumerate() {
        let (up, lo, ..) = pair.pipes();
        // A branch in a delay slot, or one whose slot is out of reach.
        if !known(pair) || native::delayed(pair) && (n > 0 && native::delayed(&pairs[n - 1]) || pairs.get(n + 1).is_none_or(|s| !known(s))) { break; }
        let first = t.issue.last().map_or(0, |&l| l + 1);
        let mut at = first;
        for lane in pair.read_lanes() {
            if let Some(w) = written[lane as usize] { at = at.max(w + 4); }
        }
        // How long this waits for something before the fence, and whether
        // that has set the flags a pair reads, depends on the move.
        let moved = |w: i32| w < fence && w + 4 > first;
        if pair.read_lanes().any(|l| written[l as usize].is_some_and(moved))
            || matches!(lo, Lower::Fm { .. }) && flags.iter().any(|f| moved(f.1)) { break; }
        // The same for a P result; one from before the block that WAITP
        // waits for could take any time. MFP takes what has landed.
        let elementary = match (lo, p) {
            (Lower::Efu { .. }, P::Due(due, from)) => Some((due - 1, from)),
            (Lower::Waitp, P::Due(due, from)) => Some((due, from)),
            (Lower::Waitp, P::Unknown) => break,
            _ => None,
        };
        if let Some((until, from)) = elementary {
            if from < fence && until > first { break; }
            at = at.max(until);
        }
        let early = t.early.len();
        for lane in pair.read_lanes().filter(|&l| written[l as usize].is_none()) {
            if at < 3 && !t.early.iter().any(|e| e.0 == lane / 4 && e.1 >> (lane & 3) & 1 != 0) {
                t.early.push((lane / 4, 1 << (lane & 3), at));
            }
        }
        if waits(lo) {
            match q {
                Q::Due(d) => at = at.max(d),
                Q::Unknown => { t.fence = Some(n); fence = at; }
                Q::Landed => {}
            }
            q = Q::Landed;
        } else if matches!(up, Upper::Arith { src: Src::Q, .. }) && matches!(q, Q::Due(d) if d <= at) {
            q = Q::Landed;
        }
        match lo {
            Lower::Efu { op, .. } => {
                if p == P::Unknown { t.elementary = Some(at); }
                p = P::Due(at + op.latency() as i32, at);
            }
            Lower::Div { .. } => q = Q::Due(at + aruanps2_vu::DIV_LATENCY as i32),
            Lower::Sqrt { .. } => q = Q::Due(at + aruanps2_vu::SQRT_LATENCY as i32),
            Lower::Rsqrt { .. } => q = Q::Due(at + aruanps2_vu::RSQRT_LATENCY as i32),
            _ => {}
        }
        let landed = flags.iter().rev().find(|f| f.1 + 4 <= at).map(|f| f.0);
        if matches!(lo, Lower::Fm { .. }) && landed.is_none() {
            t.early.truncate(early);
            break;
        }
        t.mac.push(landed.filter(|_| matches!(lo, Lower::Fm { .. })));
        t.issue.push(at);
        if arithmetic(up).is_some() { flags.push((n, at)); }
        for (r, m) in [upper_write(up), lower_write(lo)].into_iter().flatten().filter(|w| w.0 != A) {
            for l in (0..4).filter(|l| m >> l & 1 != 0) { written[4 * r as usize + l] = Some(at); }
        }
    }
    t
}

/// How to cut a block: the pairs it should have, and whether they have a
/// swift form.
pub(super) fn cut(pairs: &[MicroPair]) -> (usize, bool) {
    let stretch = |from: usize| {
        let mut n = timetable(&pairs[from..]).issue.len();
        // Never between a branch and its delay slot.
        if n > 0 && native::delayed(&pairs[from + n - 1]) { n -= 1; }
        n
    };
    let n = stretch(0);
    if n >= LEAST {
        // This path batches VI updates and can undo the entire batch.
        // Leave an exposed LQI pointer (branch operand or block exit)
        // to the native emitter with its issue-clock forwarding checks.
        let mut last_load = None;
        for (i, p) in pairs[..n].iter().enumerate() {
            let lo = p.pipes().1;
            if let Lower::Br { cond, is, it, .. } = lo
                && cond != Cond::Always
                && (i == 0 || last_load == Some(is) || last_load == Some(it))
            {
                return (n, false);
            }
            last_load = match lo {
                Lower::Lqi { is, .. } if is != 0 => Some(is),
                _ => None,
            };
            if last_load.is_some() && (i + 1 == n || i > 0 && native::delayed(&pairs[i - 1])) {
                return (n, false);
            }
        }
        return (n, true);
    }
    for from in n.max(1)..pairs.len() {
        if !native::delayed(&pairs[from - 1]) && stretch(from) >= LEAST { return (from, false); }
    }
    (pairs.len(), false)
}

/// Where a register's value is while the block runs.
#[derive(Clone, Copy, PartialEq)]
enum Home { Memory, Spilled, Host(u8) }

/// Where a result is that a flag record is made of.
#[derive(Clone, Copy)]
enum Held { In(Home, u8), Stashed(usize) }

#[derive(Clone, Copy)]
enum Record { Mac(Held, u8), Clip(usize) }

/// A way out of the block, as things stand there.
struct Exit {
    entry: Label,
    target: Target,
    dirty: Vec<(u8, Home)>,
    /// Clock the code has reached (R9), and the clock the unit leaves with.
    clock: i32,
    leaves: i32,
    stores: usize,
    loaded: Option<u32>,
    /// Lanes that become ready later than the unit leaves: register, lanes,
    /// clock, and whether that is before the fence: then it counts from the
    /// entry.
    late: Vec<(u8, u8, i32, bool)>,
    /// Results nothing has taken up yet: exponent 255 may hide there.
    open: Vec<(u8, Home, u8)>,
    /// Flag records the block leaves behind, with their clocks (and whether
    /// that is before the fence). `landed`: older MAC records are history.
    records: Vec<(i32, bool, Record)>,
    landed: bool,
}
#[derive(Clone, Copy)]
enum Target { Pc(i32), Register }

/// What becomes of the results of a block.
struct Flow<'a> {
    pairs: &'a [MicroPair],
    times: Times,
    /// Destination and lanes of the flag-setting operations.
    sums: Vec<Option<(u8, u8)>>,
}

impl Flow<'_> {
    fn overwrites(&self, m: usize, r: u8, lanes: u8) -> bool {
        let (up, lo, ..) = self.pairs[m].pipes();
        [upper_write(up), lower_write(lo)].into_iter().flatten().any(|w| w.0 == r && w.1 & lanes != 0)
    }

    /// The result of `n` is still where it was written after pair `end`.
    fn intact(&self, n: usize, end: usize) -> bool {
        let Some((r, lanes)) = self.sums[n] else { return false };
        r != 0 && !(n + 1..=end).any(|m| self.overwrites(m, r, lanes))
    }

    /// The lanes of the result of `n` that no sum up to pair `end` took up.
    /// Exponent 255 shows in whatever is computed from it, so only these
    /// need a look. None: some were overwritten first.
    fn open(&self, n: usize, end: usize) -> Option<u8> {
        let (r, mut lanes) = self.sums[n]?;
        if r == 0 { return None; }
        for m in n + 1..=end {
            lanes &= !consumes(self.pairs[m].pipes().0, r);
            if lanes == 0 { break; }
            if self.overwrites(m, r, lanes) { return None; }
        }
        Some(lanes)
    }

    /// A newer MAC result than that of `n` has landed by the issue of `end`.
    fn landed(&self, n: usize, end: usize) -> bool {
        (n + 1..=end).any(|m| self.sums[m].is_some() && self.times.issue[m] + 4 <= self.times.issue[end])
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Quotient { Div, Sqrt, Rsqrt }

struct Emit<'a> {
    a: &'a mut Assembler,
    home: [Home; 33],
    dirty: u64,
    owner: [Option<u8>; 32],
    used: [usize; 32],
    pinned: u32,
    tick: usize,
    /// Lane masks in K1 - K6.
    masks: Vec<u8>,
    clock: i32,
    stores: usize,
    loaded: Option<u32>,
    q: Q,
    flow: &'a Flow<'a>,
    written: [Option<i32>; 128],
    /// The clock of the pair at [`Times::fence`], once past it.
    fence: i32,
    exits: Vec<Exit>,
    /// See [`Emit::zeros`]: entry, way back, undo label.
    zero: Vec<(Label, Label, Label, Quotient)>,
    undo: Vec<Label>,
    touch: bool,
    /// Results to keep in the frame: a record needs them after their
    /// register is overwritten.
    stash: Vec<bool>,
}

/// Which register file a VF register or ACC lives at, from RBP.
fn place(r: u8) -> i32 { (if r == A { ACC } else { vf(r) }) - vi(0) }

impl Emit<'_> {
    fn put(&mut self, op: Op, reg: u8, v: u8, rm: Rm, with: With) { put(self.a, op, reg, v, rm, with); }

    fn constant(&mut self, field: usize) -> Rm { Rm::B { base: R11, disp: field as i32 } }

    /// Mask of these lanes: a K register on AVX-512, the lane bits on AVX2.
    /// 0 for all four.
    fn k(&self, lanes: u8) -> u8 {
        if lanes == 15 { 0 }
        else if encode::avx512() { self.masks.iter().position(|&m| m == lanes).expect("a lane mask") as u8 + 1 }
        else { lanes }
    }

    /// Brings R9 to the clock `at`.
    fn reach(&mut self, at: i32) {
        let by = at - self.clock;
        if by != 0 { dynasm!(self.a; add r9, by); }
        self.clock = at;
    }

    fn free(&mut self) -> u8 {
        self.tick += 1;
        let pick = (FIRST..=last()).find(|&h| self.owner[h as usize].is_none()).unwrap_or_else(|| {
            (FIRST..=last()).filter(|&h| self.pinned >> h & 1 == 0)
                .min_by_key(|&h| (self.dirty >> self.owner[h as usize].unwrap() & 1, self.used[h as usize])).expect("a host register")
        });
        if let Some(old) = self.owner[pick as usize].take() {
            self.home[old as usize] = if self.dirty >> old & 1 != 0 {
                self.put(STORE, pick, 0, Rm::M { base: RSP, index: None, disp: SPILL + 16 * old as i32 }, With::default());
                Home::Spilled
            } else { Home::Memory };
        }
        pick
    }

    fn pin(&mut self, h: u8) -> u8 {
        self.pinned |= 1 << h;
        self.used[h as usize] = self.tick;
        h
    }

    /// The host register with the value of `r`.
    fn read(&mut self, r: u8) -> u8 {
        if let Home::Host(h) = self.home[r as usize] { return self.pin(h); }
        let h = self.free();
        let from = match self.home[r as usize] {
            Home::Spilled => Rm::M { base: RSP, index: None, disp: SPILL + 16 * r as i32 },
            _ => Rm::M { base: RBP, index: None, disp: place(r) },
        };
        self.put(LOAD, h, 0, from, With::default());
        self.owner[h as usize] = Some(r);
        self.home[r as usize] = Home::Host(h);
        self.pin(h)
    }

    /// The host register to write `lanes` of `r` to: it holds the others.
    fn write(&mut self, r: u8, lanes: u8) -> u8 {
        let h = if lanes != 15 { self.read(r) } else if let Home::Host(h) = self.home[r as usize] { self.pin(h) } else {
            let h = self.free();
            self.owner[h as usize] = Some(r);
            self.home[r as usize] = Home::Host(h);
            self.pin(h)
        };
        self.dirty |= 1 << r;
        h
    }

    /// Lane `c` of `r` for all lanes: from memory while that is current.
    fn spread(&mut self, r: u8, c: u8, scratch: u8) -> Rm {
        if self.dirty >> r & 1 == 0 { return Rm::B { base: RBP, disp: place(r) + 4 * c as i32 }; }
        let h = self.read(r);
        self.put(PERMUTE, scratch, 0, Rm::R(h), imm(c * 85));
        Rm::R(scratch)
    }

    /// Lane `c` of `r` as an integer in a general register.
    fn field(&mut self, gpr: u8, r: u8, c: u8) {
        if self.dirty >> r & 1 == 0 {
            let at = place(r) + 4 * c as i32;
            dynasm!(self.a; mov Rd(gpr), [rbp + at]);
        } else {
            let h = self.read(r);
            if c == 0 { self.put(TO_GPR, h, 0, Rm::R(gpr), With::default()); }
            else { self.put(LANE, h, 0, Rm::R(gpr), imm(c)); }
        }
    }

    /// The undo label for the stores made so far.
    fn bad(&self) -> Label { self.undo[self.stores] }

    /// Q results: see [`native::land_q`]. A wait for one from before the
    /// block is the fence ([`Times`]).
    fn quotient_due(&mut self, wait: bool, at: i32) {
        let (live, due) = (Vu::Q_LIVE_OFFSET as i32, Vu::Q_DUE_OFFSET as i32);
        let (val, bits) = (Vu::Q_VAL_OFFSET as i32, Vu::Q_FLAGS_OFFSET as i32);
        let (q, status) = (offset_of!(Vu, q) as i32, offset_of!(Vu, status) as i32);
        let skip = self.a.new_dynamic_label();
        match self.q {
            Q::Landed => return,
            Q::Due(d) if !wait && d > at => return,
            Q::Due(_) => {}
            Q::Unknown => {
                self.reach(at);
                dynasm!(self.a; cmp WORD [rbx + live], 0; je =>skip; mov rax, [rbx + due]; cmp rax, r9);
                if wait { self.fence = at; dynasm!(self.a; cmova r9, rax); } else { dynasm!(self.a; ja =>skip); }
            }
        }
        dynasm!(self.a; mov eax, [rbx + val]; mov [rbx + q], eax
            ; movzx edx, WORD [rbx + bits]; mov ecx, edx; shl ecx, 6; or ecx, edx
            ; movzx eax, WORD [rbx + status]; and eax, 0xffcf; or eax, ecx; mov [rbx + status], ax
            ; mov WORD [rbx + live], 0; =>skip);
        if wait || self.q != Q::Unknown { self.q = Q::Landed; }
    }

    /// Lands the P results due at `at`.
    fn land_p(&mut self, at: i32) {
        let (due, val, live) = (Vu::P_DUE_OFFSET as i32, Vu::P_VAL_OFFSET as i32, Vu::P_LIVE_OFFSET as i32);
        let p = offset_of!(Vu, p) as i32;
        self.reach(at);
        dynasm!(self.a; again:; cmp DWORD [rbx + live], 0; je >none; cmp [rbx + due], r9; ja >none
            ; mov eax, [rbx + val]; mov [rbx + p], eax
            ; movups xmm0, [rbx + due + 16]; movups [rbx + due], xmm0; mov DWORD [rbx + live + 16], 0; jmp <again; none:);
    }

    /// ESADD / ERSADD / ELENG. The host does the sums, the root and the
    /// quotient as the unit does; what it does not shows in MXCSR or as
    /// exponent 255.
    fn elementary(&mut self, op: Efu, fs: u8, at: i32) {
        let (due, val, live) = (Vu::P_DUE_OFFSET as i32, Vu::P_VAL_OFFSET as i32, Vu::P_LIVE_OFFSET as i32);
        self.land_p(at);
        if self.dirty >> fs & 1 == 0 {
            let from = place(fs);
            dynasm!(self.a; vmovss xmm0, [rbp + from]; vmovss xmm1, [rbp + from + 4]; vmovss xmm2, [rbp + from + 8]);
        } else {
            let h = self.read(fs);
            self.put(STORE, h, 0, Rm::M { base: RSP, index: None, disp: COPY }, With::default());
            dynasm!(self.a; vmovss xmm0, [rsp + COPY]; vmovss xmm1, [rsp + COPY + 4]; vmovss xmm2, [rsp + COPY + 8]);
        }
        dynasm!(self.a; vmulss xmm0, xmm0, xmm0; vmulss xmm1, xmm1, xmm1; vaddss xmm0, xmm0, xmm1
            ; vmulss xmm2, xmm2, xmm2; vaddss xmm0, xmm0, xmm2);
        if matches!(op, Efu::Eleng | Efu::Ersadd) {
            // The scalar EFU rounds reciprocals to nearest, and does the
            // same for square roots with even unbiased exponents.
            let truncate = self.a.new_dynamic_label();
            if op == Efu::Eleng {
                dynasm!(self.a; movd eax, xmm0; test eax, 1 << 23; jz =>truncate);
            }
            dynasm!(self.a; stmxcsr [rsp + NOW]; and DWORD [rsp + NOW], !0x6000; ldmxcsr [rsp + NOW]; =>truncate);
            if op == Efu::Eleng {
                dynasm!(self.a; vsqrtss xmm0, xmm0, xmm0);
            } else {
                dynasm!(self.a; mov eax, 0x3f80_0000; movd xmm1, eax; vdivss xmm0, xmm1, xmm0);
            }
            dynasm!(self.a; stmxcsr [rsp + NOW]; or DWORD [rsp + NOW], 0x6000; ldmxcsr [rsp + NOW]);
        }
        let (bad, latency) = (self.bad(), op.latency() as i32);
        // Behind the one still in flight, if there is one.
        dynasm!(self.a; movd eax, xmm0; mov ecx, eax; shr ecx, 23; cmp cl, 255u8 as i8; je =>bad
            ; xor ecx, ecx; cmp DWORD [rbx + live], 0; setne cl; shl ecx, 4
            ; mov [rbx + rcx + val], eax; lea rax, [r9 + latency]; mov [rbx + rcx + due], rax
            ; mov DWORD [rbx + rcx + live], 1);
    }

    /// DIV / SQRT / RSQRT of ordinary numbers: see [`native::quotient`].
    /// Zeros go through [`Emit::zeros`].
    fn quotient(&mut self, op: Quotient, num: Option<(u8, u8)>, den: (u8, u8), at: i32) {
        let (live, due) = (Vu::Q_LIVE_OFFSET as i32, Vu::Q_DUE_OFFSET as i32);
        let (val, bits) = (Vu::Q_VAL_OFFSET as i32, Vu::Q_FLAGS_OFFSET as i32);
        self.field(2, den.0, den.1);
        if let Some(num) = num { self.field(0, num.0, num.1); }
        self.reach(at);
        let (bad, zero, have) = (self.bad(), self.a.new_dynamic_label(), self.a.new_dynamic_label());
        self.zero.push((zero, have, bad, op));
        dynasm!(self.a; mov ecx, edx; shr ecx, 23; and ecx, 255; dec ecx; cmp ecx, 253; ja =>zero);
        if num.is_some() { dynasm!(self.a; mov ecx, eax; shr ecx, 23; and ecx, 255; dec ecx; cmp ecx, 253; ja =>zero); }
        let latency = if op == Quotient::Rsqrt {
            // Q = A / sqrt(B) at double precision is off by less than 4 of its
            // last bits: C, its first 24 bits after adding those, is the
            // result or the number after it. It is too large if C * C * B is
            // above A * A, which one rounding cannot hide.
            dynasm!(self.a; mov ecx, edx; shr ecx, 31; shl ecx, 4; mov [rbx + bits], cx; and edx, 0x7fff_ffff
                ; movd xmm1, eax; movd xmm2, edx; vcvtss2sd xmm1, xmm1, xmm1; vcvtss2sd xmm2, xmm2, xmm2
                ; vsqrtsd xmm0, xmm2, xmm2; vdivsd xmm0, xmm1, xmm0
                ; vmovq rax, xmm0; add rax, 4; and rax, -(1 << 29)
                ; vmovq xmm0, rax; vmulsd xmm0, xmm0, xmm0; vmulsd xmm1, xmm1, xmm1; vfmsub213sd xmm0, xmm2, xmm1
                ; vmovq rcx, xmm0; xor edx, edx; test rcx, rcx; setg dl; shl edx, 29; sub rax, rdx
                ; vmovq xmm1, rax; vcvtsd2ss xmm1, xmm1, xmm1);
            aruanps2_vu::RSQRT_LATENCY
        } else if op == Quotient::Div {
            dynasm!(self.a; movd xmm1, eax; movd xmm2, edx; mov WORD [rbx + bits], 0);
            if encode::avx512() { self.a.extend([0x62u8, 0xf1, 0x76, 0x78, 0x5e, 0xca]); } // vdivss xmm1,xmm1,xmm2,{rz-sae}
            else { dynasm!(self.a; vdivss xmm1, xmm1, xmm2); }
            aruanps2_vu::DIV_LATENCY
        } else {
            dynasm!(self.a; mov ecx, edx; shr ecx, 31; shl ecx, 4; mov [rbx + bits], cx; and edx, 0x7fff_ffff; movd xmm2, edx);
            if encode::avx512() { self.a.extend([0x62u8, 0xf1, 0x76, 0x78, 0x51, 0xca]); } // vsqrtss xmm1,xmm1,xmm2,{rz-sae}
            else { dynasm!(self.a; vsqrtss xmm1, xmm1, xmm2); }
            aruanps2_vu::SQRT_LATENCY
        } as i32;
        dynasm!(self.a; movd eax, xmm1; mov ecx, eax; and ecx, 0x7fff_ffff
            ; cmp ecx, 0x7f7f_ffff; je =>bad; shr ecx, 23; dec ecx; cmp ecx, 253; ja =>bad; =>have
            ; mov [rbx + val], eax; lea rax, [r9 + latency]; mov [rbx + due], rax
            ; mov WORD [rbx + live], 1);
        self.q = Q::Due(at + latency);
    }

    /// Divisions with a zero (or denormal) operand, out of line: 0 / x is
    /// zero, x / 0 the largest magnitude with D raised, 0 / 0 with I (D for
    /// RSQRT, which raises I for a negative root as well).
    fn zeros(&mut self) {
        let bits = Vu::Q_FLAGS_OFFSET as i32;
        for (zero, have, bad, op) in std::mem::take(&mut self.zero) {
            dynasm!(self.a; =>zero; mov ecx, edx; shr ecx, 23; and ecx, 255; cmp ecx, 255; je =>bad);
            if op == Quotient::Rsqrt {
                dynasm!(self.a; test ecx, ecx; mov ecx, eax; jz >by_zero
                    ; shr ecx, 23; test cl, cl; jnz =>bad; and eax, i32::MIN
                    ; shr edx, 31; shl edx, 4; mov [rbx + bits], dx; jmp =>have
                    ; by_zero:; shr ecx, 23; cmp cl, 255u8 as i8; je =>bad
                    ; or eax, i32::MAX; mov WORD [rbx + bits], 32; jmp =>have);
                continue;
            }
            if op == Quotient::Sqrt {
                dynasm!(self.a; xor eax, eax; mov [rbx + bits], ax; jmp =>have);
                continue;
            }
            dynasm!(self.a; xor edx, eax; and edx, i32::MIN
                ; shr eax, 23; and eax, 255; cmp eax, 255; je =>bad
                ; test ecx, ecx; jz >by_zero
                ; mov WORD [rbx + bits], 0; mov eax, edx; jmp =>have
                ; by_zero:; test eax, eax; setz cl; mov eax, 32; shr eax, cl; mov [rbx + bits], ax
                ; mov eax, edx; or eax, i32::MAX; jmp =>have);
        }
    }

    /// RAX = the byte address of quadword VI[`base`] + `disp`.
    fn address(&mut self, base: u8, disp: i32, write: bool, at: i32) {
        let reg = 2 * base as i32;
        dynasm!(self.a; movzx eax, WORD [rbp + reg]);
        if disp != 0 { dynasm!(self.a; add eax, disp); }
        dynasm!(self.a; and eax, 1023);
        if self.touch {
            self.reach(at);
            let slot = if write { offset_of!(aruanps2_vu::Touch, written) } else { offset_of!(aruanps2_vu::Touch, read) } as i32;
            dynasm!(self.a; mov [r15 + rax * 8 + slot], r9);
        }
        dynasm!(self.a; shl eax, 4);
    }

    /// Keeps the quadword at RAX for `undo`.
    fn keep(&mut self) {
        let n = self.stores as i32;
        self.put(LOAD, 0, 0, DATA, With::default());
        self.put(STORE, 0, 0, Rm::M { base: RSP, index: None, disp: OLD + 16 * n }, With::default());
        dynasm!(self.a; mov [rsp + OLD_AT + 4 * n], eax);
        self.stores += 1;
    }

    fn step(&mut self, reg: u8, by: i16) {
        // add WORD [rbp + 2 * reg], BYTE by
        self.a.extend([0x66u8, 0x83, 0x45, 2 * reg, by as u8]);
    }

    /// Gathers what may be exponent 255 in `lanes` of `h`.
    fn look(&mut self, h: u8, lanes: u8) {
        self.put(ADD_D, 2, h, Rm::R(h), only(self.k(lanes)));
        self.put(MAX_U, SEEN, SEEN, Rm::R(2), With::default());
    }

    /// The host register a result is in, XMM0 if it has to be fetched.
    fn fetch(&mut self, held: Held) -> u8 {
        let disp = match held {
            Held::In(Home::Host(h), _) => return h,
            Held::In(_, r) => SPILL + 16 * r as i32,
            Held::Stashed(n) => STASH + 16 * n as i32,
        };
        self.put(LOAD, 0, 0, Rm::M { base: RSP, index: None, disp }, With::default());
        0
    }

    /// The result of the flag-setting operation of pair `n` is in `h`.
    fn check(&mut self, h: u8, lanes: u8, n: usize) {
        let end = self.flow.pairs.len() - 1;
        if self.flow.open(n, end).is_none() { self.look(h, lanes); }
        if self.stash[n] { self.put(STORE, h, 0, Rm::M { base: RSP, index: None, disp: STASH + 16 * n as i32 }, With::default()); }
    }

    fn upper(&mut self, n: usize, at: i32) {
        let pair = n;
        let up = self.flow.pairs[n].pipes().0;
        match up {
            Upper::Nop | Upper::Invalid(_) => {}
            Upper::Arith { op, src, acc, dest, fd, fs, ft } => {
                let (lanes, to) = (lane_mask(dest), if acc { A } else { fd });
                if op.flags() || (lanes != 0 && to != 0) {
                    let x = self.read(fs);
                    let y = match src {
                        Src::Ft => Rm::R(self.read(ft)),
                        Src::Bc(c) => self.spread(ft, c, 1),
                        Src::Q => Rm::B { base: RBX, disp: offset_of!(Vu, q) as i32 },
                        Src::I if self.loaded.is_some() => Rm::B { base: RSP, disp: LOADED },
                        Src::I => Rm::B { base: RBX, disp: I },
                    };
                    if op.flags() {
                        self.sum(op, to, lanes, x, y, pair);
                    } else {
                        let plain = matches!(src, Src::Bc(_)) && ft == 0 || src == Src::I && self.loaded.is_some_and(|v| v >> 31 == 0);
                        self.larger(op == Fmac::Max, to, lanes, x, y, plain);
                    }
                }
            }
            Upper::Opmula { fs, ft } | Upper::Opmsub { fs, ft, .. } => {
                let (x, y) = (self.read(fs), self.read(ft));
                self.put(PERMUTE, 1, 0, Rm::R(x), imm(9));
                self.put(PERMUTE, 2, 0, Rm::R(y), imm(18));
                let (op, to) = if let Upper::Opmsub { fd, .. } = up { (Fmac::Msub, fd) } else { (Fmac::Mul, A) };
                self.sum(op, to, 7, 1, Rm::R(2), pair);
            }
            Upper::Abs { dest, ft, fs } => if let Some((_, lanes)) = upper_write(up) {
                debug_assert_eq!(lanes, lane_mask(dest));
                let x = self.read(fs);
                let to = self.write(ft, lanes);
                let magnitude = self.constant(offset_of!(Constants, magnitude));
                self.put(AND_D, to, x, magnitude, super::encode::lanes(self.k(lanes)));
            },
            Upper::Itof { n, ft, fs, .. } => if let Some((_, lanes)) = upper_write(up) {
                let x = self.read(fs);
                let to = self.write(ft, lanes);
                let k = self.k(lanes);
                if n == 0 {
                    self.put(FROM_INT, to, 0, Rm::R(x), super::encode::lanes(k));
                } else {
                    let scale = self.constant(offset_of!(Constants, down) + 4 * scale(n));
                    self.put(FROM_INT, 0, 0, Rm::R(x), With::default());
                    self.put(MUL, to, 0, scale, super::encode::lanes(k));
                }
            },
            Upper::Ftoi { n, ft, fs, .. } => if let Some((_, lanes)) = upper_write(up) {
                // Out of range the host has 0x80000000 for either sign;
                // positive numbers clamp one below. No exceptions: these
                // are not trouble.
                let mut x = self.read(fs);
                let to = self.write(ft, lanes);
                if n != 0 {
                    let scale = self.constant(offset_of!(Constants, up) + 4 * scale(n));
                    let Rm::B { base, disp } = scale else { unreachable!() };
                    self.put(SPREAD, wide() + 1, 0, Rm::M { base, index: None, disp }, With::default());
                    self.put(MUL, wide() + 1, x, Rm::R(wide() + 1), With { len: 2, ..With::default() });
                    x = wide() + 1;
                }
                self.put(TO_INT, wide(), 0, Rm::R(x), With { len: 2, ..With::default() });
                let source = if n != 0 { self.read(fs) } else { x };
                self.put(AND_NOT_D, wide() + 1, source, Rm::R(wide()), With::default());
                self.put(SHIFT_D, 4, wide() + 1, Rm::R(wide() + 1), imm(31));
                self.put(ADD_D, to, wide(), Rm::R(wide() + 1), super::encode::lanes(self.k(lanes)));
            },
            Upper::Clip { fs, ft } => {
                // Sign and magnitude: x > |w|, and -x > |w|, as integers. No
                // denormal is beyond another.
                let y = self.spread(ft, 3, 1);
                if let Rm::B { base, disp } = y { self.put(SPREAD, 1, 0, Rm::M { base, index: None, disp }, With::default()); }
                let x = self.read(fs);
                let x = if x > 15 { self.put(MOVE, 0, 0, Rm::R(x), With::default()); 0 } else { x };
                let [magnitude, sign, tiny] = [offset_of!(Constants, magnitude), offset_of!(Constants, sign), offset_of!(Constants, tiny)].map(|c| self.constant(c));
                self.put(AND_D, 1, 1, magnitude, With::default());
                self.put(MAX_D, 1, 1, tiny, With::default());
                self.put(XOR_D, 2, x, sign, With::default());
                self.put(GREATER_D, 0, x, Rm::R(1), With::default());
                self.put(GREATER_D, 2, 2, Rm::R(1), With::default());
                self.put(UNPACK_LOW, 1, 0, Rm::R(2), With::default());
                self.put(UNPACK_HIGH, 0, 0, Rm::R(2), With::default());
                self.put(PACK_D, 1, 1, Rm::R(0), With::default());
                self.put(PACK_W, 1, 1, Rm::R(1), With::default());
                self.put(BYTES, 0, 0, Rm::R(1), With::default());
                self.reach(at);
                let slot = CLIPS + 4 * n as i32;
                dynasm!(self.a; and eax, 63; mov rcx, [rbx + CLIP_JUDGED]; shl rcx, 6; or rcx, rax; mov [rbx + CLIP_JUDGED], rcx
                    ; or eax, 256; mov [rsp + slot], eax
                    ; movdqu xmm0, [rbx + CLIP_ISSUED]; pslldq xmm0, 4; movd xmm1, r9d; por xmm0, xmm1
                    ; movdqu [rbx + CLIP_ISSUED], xmm0);
            }
        }
    }

    /// ADD, SUB, MUL, MADD, MSUB of XMM`x` and `y`.
    fn sum(&mut self, op: Fmac, to: u8, lanes: u8, x: u8, y: Rm, n: usize) {
        #[cfg(feature="vu-fmac")]
        super::census::arithmetic(self.a,self.flow.pairs[n].pipes().0,true,x,y);
        let k = self.k(lanes);
        let accumulates = matches!(op, Fmac::Madd | Fmac::Msub);
        let acc = if accumulates { self.read(A) } else { 0 };
        let dst = if to == 0 { 0 } else { self.write(to, lanes) };
        if accumulates {
            self.put(MUL, 0, x, y, only(k));
            let how = if to == 0 { only(k) } else { super::encode::lanes(k) };
            self.put(if op == Fmac::Madd { ADD } else { SUB }, dst, acc, Rm::R(0), how);
        } else {
            let op = match op { Fmac::Add => ADD, Fmac::Sub => SUB, _ => MUL };
            let how = if to == 0 { only(k) } else { super::encode::lanes(k) };
            self.put(op, dst, x, y, how);
        }
        self.check(dst, lanes, n);
    }

    /// MAX / MINI: numbers in order of sign and magnitude, exponent 255 and
    /// -0 included. As integers that is the order unless both are negative
    /// (`plain`: one is known not to be).
    fn larger(&mut self, max: bool, to: u8, lanes: u8, x: u8, y: Rm, plain: bool) {
        let op = if max { MAX_D } else { MIN_D };
        let k = self.k(lanes);
        if plain {
            let dst = self.write(to, lanes);
            self.put(op, dst, x, y, super::encode::lanes(k));
            return;
        }
        // t ^ (x >> 31 & magnitude): ascending as integers, its own inverse.
        const KEY: u8 = 0x6c;
        let magnitude = self.constant(offset_of!(Constants, magnitude));
        let y = match y {
            Rm::R(r) => r,
            Rm::B { base, disp } => {
                self.put(SPREAD, 1, 0, Rm::M { base, index: None, disp }, With::default());
                1
            }
            Rm::M { .. } => unreachable!(),
        };
        if !encode::avx512() {
            // Only two negative inputs reverse signed order. The sign
            // bit of the signed maximum selects exactly those lanes.
            self.put(MAX_D, 0, x, Rm::R(y), With::default());
            self.put(MIN_D, 2, x, Rm::R(y), With::default());
            let (normal, reversed) = if max { (0, 2) } else { (2, 0) };
            let dst = self.write(to, lanes);
            // VBLENDVPS takes the mask register (XMM0) in imm[7:4].
            self.put(SELECT, dst, normal, Rm::R(reversed), With { k, ..imm(0) });
            return;
        }
        self.put(SHIFT_D, 4, 0, Rm::R(x), imm(31));
        self.put(LOGIC, 0, x, magnitude, imm(KEY));
        self.put(SHIFT_D, 4, 2, Rm::R(y), imm(31));
        self.put(LOGIC, 2, y, magnitude, imm(KEY));
        self.put(op, 0, 0, Rm::R(2), With::default());
        self.put(SHIFT_D, 4, 2, Rm::R(0), imm(31));
        self.put(LOGIC, 2, 0, magnitude, imm(KEY));
        let dst = self.write(to, lanes);
        self.put(MOVE, dst, 0, Rm::R(2), super::encode::lanes(k));
    }

    /// The part of the lower operation that reads registers the upper one
    /// may write. A MOVE / MR32 source the upper one overwrites is returned
    /// as a copy.
    fn lower_before(&mut self, n: usize, at: i32) -> Option<u8> {
        let (up, lo, ..) = self.flow.pairs[n].pipes();
        match lo {
            Lower::Sq { dest, fs, it, .. } | Lower::Sqi { dest, fs, it } | Lower::Sqd { dest, fs, it } => {
                let (disp, by) = match lo {
                    Lower::Sq { imm, .. } => (imm as i32, 0),
                    Lower::Sqd { .. } if it != 0 => (-1, -1),
                    Lower::Sqd { .. } => (0, 0),
                    _ => (0, 1),
                };
                self.address(it, disp, true, at);
                let lanes = lane_mask(dest);
                if lanes != 0 {
                    self.keep();
                    let h = self.read(fs);
                    if lanes != 15 && !encode::avx512() {
                        // keep() already loaded the old quadword into XMM0.
                        self.put(BLEND_D, 0, 0, Rm::R(h), imm(lanes));
                        self.put(STORE, 0, 0, DATA, With::default());
                    } else {
                        self.put(STORE, h, 0, DATA, super::encode::lanes(self.k(lanes)));
                    }
                }
                if it != 0 && by != 0 { self.step(it, by); }
            }
            Lower::Isw { dest, it, is, .. } | Lower::Iswr { dest, it, is } => {
                let disp = if let Lower::Isw { imm, .. } = lo { imm as i32 } else { 0 };
                self.address(is, disp, true, at);
                if dest != 0 { self.keep(); }
                let reg = 2 * it as i32;
                dynasm!(self.a; movzx edx, WORD [rbp + reg]);
                for lane in (0..4).filter(|l| dest & 8 >> l != 0) { dynasm!(self.a; mov [r10 + rax + 4 * lane], edx); }
            }
            Lower::Mtir { it, fs, fsf } if it != 0 => {
                let to = 2 * it as i32;
                if self.dirty >> fs & 1 == 0 { self.field(0, fs, fsf); }
                else { let h = self.read(fs); self.put(WORD, 0, 0, Rm::R(h), imm(2 * fsf)); }
                dynasm!(self.a; mov [rbp + to], ax);
            }
            Lower::Div { fs, fsf, ft, ftf } => self.quotient(Quotient::Div, Some((fs, fsf)), (ft, ftf), at),
            Lower::Sqrt { ft, ftf } => self.quotient(Quotient::Sqrt, None, (ft, ftf), at),
            Lower::Rsqrt { fs, fsf, ft, ftf } => self.quotient(Quotient::Rsqrt, Some((fs, fsf)), (ft, ftf), at),
            Lower::Efu { op, fs, .. } => self.elementary(op, fs, at),
            Lower::Mfp { .. } | Lower::Waitp => self.land_p(at),
            Lower::Fm { op, it, is } if it != 0 => {
                let from = self.flow.times.mac[n].expect("a landed MAC result");
                let (r, lanes) = self.flow.sums[from].unwrap();
                let h = if self.flow.intact(from, n - 1) { self.read(r) } else { self.fetch(Held::Stashed(from)) };
                // Signs and zeros of either sign, as integers: the other
                // lanes may hold anything.
                self.put(ADD_D, 2, h, Rm::R(h), With::default());
                self.put(XOR, 1, 1, Rm::R(1), With::default());
                self.put(EQUAL_D, 2, 2, Rm::R(1), With::default());
                self.put(PACK_D, 2, h, Rm::R(2), With::default());
                self.put(PACK_W, 2, 2, Rm::R(2), With::default());
                self.put(BYTES, 0, 0, Rm::R(2), With::default());
                let bits = lanes as i32 * 17;
                let (to, with) = (2 * it as i32, 2 * is as i32);
                dynasm!(self.a; and eax, bits; movzx eax, BYTE [r11 + rax + offset_of!(Constants, reversed) as i32]);
                match op {
                    FlOp::Eq => dynasm!(self.a; cmp ax, [rbp + with]; sete al; movzx eax, al),
                    FlOp::And => dynasm!(self.a; and ax, [rbp + with]),
                    FlOp::Or => dynasm!(self.a; or ax, [rbp + with]),
                }
                dynasm!(self.a; mov [rbp + to], ax);
            }
            Lower::Fcget { .. } | Lower::Fc { .. } => {
                // See `native::clip_flags`; the entry checked the history.
                self.reach(at);
                dynasm!(self.a; movd xmm0, r9d; pshufd xmm0, xmm0, 0; psubd xmm0, [rbx + CLIP_ISSUED]
                    ; mov ecx, 4; movd xmm1, ecx; pshufd xmm1, xmm1, 0; pcmpgtd xmm1, xmm0
                    ; movmskps ecx, xmm1; popcnt ecx, ecx; lea ecx, [rcx + rcx * 2]; add ecx, ecx
                    ; mov rax, [rbx + CLIP_JUDGED]; shr rax, cl; and eax, 0xffffff);
                match lo {
                    Lower::Fcget { it } if it != 0 => {
                        let to = 2 * it as i32;
                        dynasm!(self.a; and eax, 4095; mov [rbp + to], ax);
                    }
                    Lower::Fc { op, imm } => {
                        let value = imm as i32;
                        match op {
                            FcOp::Eq => dynasm!(self.a; cmp eax, value; sete al),
                            FcOp::And => dynasm!(self.a; test eax, value; setne al),
                            _ => dynasm!(self.a; or eax, value; cmp eax, 0xffffff; sete al),
                        }
                        dynasm!(self.a; movzx eax, al; mov [rbp + 2], ax);
                    }
                    _ => {}
                }
            }
            Lower::Move { fs, .. } | Lower::Mr32 { fs, .. } if lower_write(lo).is_some() && upper_write(up).is_some_and(|w| w.0 == fs) => {
                let h = self.read(fs);
                if encode::avx512() {
                    self.put(MOVE, wide(), 0, Rm::R(h), With::default());
                    return Some(wide());
                }
                self.put(STORE, h, 0, Rm::M { base: RSP, index: None, disp: COPY }, With::default());
                return Some(0);
            }
            _ => {}
        }
        None
    }

    /// The rest of the lower operation. Where both write a lane, the upper
    /// result stays.
    fn lower_after(&mut self, n: usize, copy: Option<u8>, at: i32) {
        let pair = &self.flow.pairs[n];
        let (up, lo, ..) = pair.pipes();
        let target = lower_write(lo).map(|(r, m)| match upper_write(up) {
            Some((u, over)) if u == r => (r, m & !over),
            _ => (r, m),
        }).filter(|w| w.1 != 0);
        match lo {
            Lower::Lq { is, .. } | Lower::Lqi { is, .. } | Lower::Lqd { is, .. } => {
                let (disp, by) = match lo {
                    Lower::Lq { imm, .. } => (imm as i32, 0),
                    Lower::Lqd { .. } if is != 0 => (-1, -1),
                    _ => (0, 1),
                };
                self.address(is, disp, false, at);
                if let Some((r, m)) = target {
                    let h = self.write(r, m);
                    self.put(LOAD, h, 0, DATA, super::encode::lanes(self.k(m)));
                }
                if is != 0 && by != 0 { self.step(is, by); }
            }
            Lower::Move { fs, .. } | Lower::Mr32 { fs, .. } => if let Some((r, m)) = target {
                let from = match copy {
                    Some(c) if encode::avx512() => c,
                    Some(_) => {
                        self.put(LOAD, 0, 0, Rm::M { base: RSP, index: None, disp: COPY }, With::default());
                        0
                    }
                    None => self.read(fs),
                };
                let h = self.write(r, m);
                let k = self.k(m);
                if matches!(lo, Lower::Mr32 { .. }) { self.put(PERMUTE, h, 0, Rm::R(from), With { k, imm: Some(0x39), ..With::default() }); }
                else { self.put(MOVE, h, 0, Rm::R(from), super::encode::lanes(k)); }
            },
            Lower::Mfir { is, .. } => if let Some((r, m)) = target {
                let from = 2 * is as i32;
                dynasm!(self.a; movsx eax, WORD [rbp + from]);
                let h = self.write(r, m);
                self.put(SPREAD_GPR, h, 0, Rm::R(0), super::encode::lanes(self.k(m)));
            },
            Lower::Mfp { .. } => if let Some((r, m)) = target {
                let p = offset_of!(Vu, p) as i32;
                dynasm!(self.a; mov eax, [rbx + p]);
                let h = self.write(r, m);
                self.put(SPREAD_GPR, h, 0, Rm::R(0), super::encode::lanes(self.k(m)));
            },
            Lower::Ilw { dest, it, is, .. } | Lower::Ilwr { dest, it, is } => {
                let disp = if let Lower::Ilw { imm, .. } = lo { imm as i32 } else { 0 };
                self.address(is, disp, false, at);
                if it != 0 && dest != 0 {
                    let (lane, to) = ((dest.leading_zeros() as i32 - 4) * 4, 2 * it as i32);
                    dynasm!(self.a; movzx eax, WORD [r10 + rax + lane]; mov [rbp + to], ax);
                }
            }
            Lower::Iaddiu { .. } | Lower::Isubiu { .. } | Lower::Iaddi { .. } => {
                let (dst, src, by) = pair.clone().split_integer().unwrap();
                if dst != 0 {
                    let (from, to) = (2 * src as i32, 2 * dst as i32);
                    if dst == src && (by as i16) == by as i8 as i16 {
                        self.step(dst, by as i16);
                    } else {
                        dynasm!(self.a; movzx eax, WORD [rbp + from]; add eax, by as i32; mov [rbp + to], ax);
                    }
                }
            }
            Lower::Ialu { op, id, is, it } if id != 0 => {
                let (to, x, y) = (2 * id as i32, 2 * is as i32, 2 * it as i32);
                dynasm!(self.a; movzx eax, WORD [rbp + x]);
                match op {
                    IOp::Add => dynasm!(self.a; add ax, [rbp + y]),
                    IOp::Sub => dynasm!(self.a; sub ax, [rbp + y]),
                    IOp::And => dynasm!(self.a; and ax, [rbp + y]),
                    IOp::Or => dynasm!(self.a; or ax, [rbp + y]),
                }
                dynasm!(self.a; mov [rbp + to], ax);
            }
            Lower::Xtop { it } | Lower::Xitop { it } if it != 0 => {
                let from = if matches!(lo, Lower::Xtop { .. }) { offset_of!(Vu, top) } else { offset_of!(Vu, itop) } as i32;
                let to = 2 * it as i32;
                dynasm!(self.a; movzx eax, WORD [rbx + from]; and eax, 1023; mov [rbp + to], ax);
            }
            _ => {}
        }
    }

    /// R8D for the branch of pair `next` - 1: whether it is taken, or its
    /// target where that comes from a register.
    fn branch(&mut self, lo: Lower, next: i32) {
        let link = |it: u8, e: &mut Self| if it != 0 {
            let to = 2 * it as i32;
            dynasm!(e.a; mov eax, (next + 1) & 2047; mov [rbp + to], ax);
        };
        match lo {
            Lower::Br { cond, it, is, .. } => {
                let (x, y) = (2 * is as i32, 2 * it as i32);
                if cond == Cond::Always { return; }
                dynasm!(self.a; movzx eax, WORD [rbp + x]; xor r8d, r8d);
                match cond {
                    Cond::Always => {}
                    Cond::Eq => dynasm!(self.a; cmp ax, [rbp + y]; sete r8b),
                    Cond::Ne => dynasm!(self.a; cmp ax, [rbp + y]; setne r8b),
                    Cond::Ltz => dynasm!(self.a; test ax, ax; setl r8b),
                    Cond::Gtz => dynasm!(self.a; test ax, ax; setg r8b),
                    Cond::Lez => dynasm!(self.a; test ax, ax; setle r8b),
                    Cond::Gez => dynasm!(self.a; test ax, ax; setge r8b),
                }
            }
            Lower::Bal { it, .. } => link(it, self),
            Lower::Jr { is } | Lower::Jalr { is, .. } => {
                let from = 2 * is as i32;
                dynasm!(self.a; movzx r8d, WORD [rbp + from]; and r8d, 2047);
                if let Lower::Jalr { it, .. } = lo { link(it, self); }
            }
            _ => {}
        }
    }

    /// The state at an exit after pair `n`.
    fn exit(&mut self, target: Target, n: usize) -> Exit {
        let flow = self.flow;
        let last = flow.times.issue[n];
        let mut late: Vec<(u8, u8, i32, bool)> = Vec::new();
        for (lane, at) in self.written.iter().enumerate() {
            if let Some(at) = *at && at + 4 > last + 1 {
                let r = lane as u8 / 4;
                match late.iter_mut().find(|l| l.0 == r && l.2 == at + 4) {
                    Some(l) => l.1 |= 1 << (lane & 3),
                    None => late.push((r, 1 << (lane & 3), at + 4, at < self.fence)),
                }
            }
        }
        late.sort_by_key(|l| l.2);
        let mut open: Vec<(u8, Home, u8)> = Vec::new();
        let mut records = Vec::new();
        for m in 0..=n {
            let at = flow.times.issue[m];
            if matches!(flow.pairs[m].pipes().0, Upper::Clip { .. }) { records.push((at, at < self.fence, Record::Clip(m))); }
            let Some((r, lanes)) = flow.sums[m] else { continue };
            if !flow.landed(m, n) {
                let held = if self.stash[m] { Held::Stashed(m) } else { Held::In(self.home[r as usize], r) };
                records.push((at, at < self.fence, Record::Mac(held, lanes)));
            }
            // `check` has seen to the others.
            if let Some(left) = flow.open(m, n) && left != 0 && flow.open(m, flow.pairs.len() - 1).is_some() {
                if !open.iter().any(|o| o.0 == r && o.2 == lanes) { open.push((r, self.home[r as usize], lanes)); }
            }
        }
        Exit {
            entry: self.a.new_dynamic_label(), target, late,
            dirty: (0..33).filter(|r| self.dirty >> r & 1 != 0).map(|r| (r as u8, self.home[r])).collect(),
            clock: self.clock, leaves: last + 1, stores: self.stores, loaded: self.loaded, open, records,
            landed: (0..=n).any(|m| flow.sums[m].is_some() && flow.times.issue[m] + 4 <= last),
        }
    }

    /// Looks for trouble, then hands everything to the unit.
    fn leave(&mut self, e: &Exit, checked: bool, done: Label) {
        if checked {
            for &(r, home, lanes) in &e.open {
                let h = self.fetch(Held::In(home, r));
                self.look(h, lanes);
            }
            let bad = self.undo[e.stores];
            dynasm!(self.a; stmxcsr [rsp + NOW]; test BYTE [rsp + NOW], TROUBLE; jnz =>bad);
            self.put(MAX_U, 0, SEEN, Rm::M { base: R11, index: None, disp: offset_of!(Constants, limit) as i32 }, With::default());
            self.put(EQUAL_D, 0, 0, Rm::R(SEEN), With::default());
            self.put(SIGNS, 0, 0, Rm::R(0), With::default());
            dynasm!(self.a; test eax, eax; jnz =>bad);
        }
        for &(r, home) in &e.dirty {
            let h = if let Home::Host(h) = home { h } else {
                self.put(LOAD, 0, 0, Rm::M { base: RSP, index: None, disp: SPILL + 16 * r as i32 }, With::default());
                0
            };
            self.put(STORE, h, 0, Rm::M { base: RBP, index: None, disp: place(r) }, With::default());
        }
        if let Some(v) = e.loaded { dynasm!(self.a; mov DWORD [rbx + I], v as i32); }
        let by = e.leaves - e.clock;
        if by != 0 { dynasm!(self.a; add r9, by); }
        let mut at = None;
        for &(r, lanes, ready, before) in &e.late {
            if at != Some(ready) {
                at = Some(ready);
                let ahead = ready - e.leaves;
                if before { dynasm!(self.a; mov rax, [rsp + START]; add rax, ready); }
                else { dynasm!(self.a; lea rax, [r9 + ahead]); }
            }
            let slot = Vu::READY_OFFSET as i32 + 32 * r as i32;
            if lanes == 15 && encode::avx512() {
                self.put(SPREAD_GPR_Q, WIDE, 0, Rm::R(0), With { len: 1, ..With::default() });
                self.put(STORE_Q, WIDE, 0, Rm::M { base: RBX, index: None, disp: slot }, With { len: 1, ..With::default() });
            } else {
                for l in (0..4).filter(|l| lanes >> l & 1 != 0) { dynasm!(self.a; mov [rbx + slot + 8 * l], rax); }
            }
        }
        if e.landed { dynasm!(self.a; mov r12, [rsp + BASE]); }
        for (i, &(at, before, record)) in e.records.iter().enumerate() {
            let (i, back) = (i as i32, at - e.leaves);
            if before { dynasm!(self.a; mov eax, [rsp + START]; add eax, at); } else { dynasm!(self.a; lea eax, [r9 + back]); }
            dynasm!(self.a; mov [rsp + r12 + 48 + 8 * i], eax);
            match record {
                Record::Mac(held, lanes) => {
                    let h = self.fetch(held);
                    self.put(STORE, h, 0, Rm::M { base: RSP, index: Some((R12, 1)), disp: RESULTS + 16 * i }, With::default());
                    dynasm!(self.a; mov DWORD [rsp + r12 + 52 + 8 * i], (RESULT | lanes as u32) as i32);
                }
                Record::Clip(m) => {
                    let slot = CLIPS + 4 * m as i32;
                    dynasm!(self.a; mov eax, [rsp + slot]; mov [rsp + r12 + 52 + 8 * i], eax);
                }
            }
        }
        let count = e.records.len() as i32;
        if let Some(clip) = e.records.iter().rposition(|r| matches!(r.2, Record::Clip(_))) {
            let end = 8 * (clip as i32 + 1);
            dynasm!(self.a; lea rax, [r12 + end]; mov [rsp + BASE], rax);
        }
        if count != 0 { dynasm!(self.a; add r12, 8 * count); }
        match e.target {
            Target::Pc(pc) => dynasm!(self.a; mov DWORD [rbx + PC], pc),
            Target::Register => dynasm!(self.a; mov [rbx + PC], r8d),
        }
        if cfg!(any(test, feature = "observe")) { dynasm!(self.a; mov rdx, [rsp + TABLE]; inc DWORD [rdx + 8 * (2 * BAILS + 1) as i32]); }
        dynasm!(self.a; jmp =>done);
    }
}

const DATA: Rm = Rm::M { base: R10, index: Some((0, 0)), disp: 0 };

fn scale(n: u8) -> usize { match n { 4 => 0, 12 => 1, _ => 2 } }

/// What a block may change in the unit besides VI registers and memory, in
/// ranges of 16 bytes.
fn kept(pairs: &[MicroPair]) -> Vec<i32> {
    let q = pairs.iter().any(|p| waits(p.pipes().1) || matches!(p.pipes().0, Upper::Arith { src: Src::Q, .. }));
    let clips = pairs.iter().any(|p| matches!(p.pipes().0, Upper::Clip { .. }));
    let mut v = Vec::new();
    if q { v.extend([offset_of!(Vu, q) as i32, offset_of!(Vu, status) as i32, Vu::Q_DUE_OFFSET as i32]); }
    if clips { v.extend([CLIP_ISSUED, CLIP_JUDGED]); }
    if pairs.iter().any(|p| matches!(p.pipes().1, Lower::Efu { .. } | Lower::Mfp { .. } | Lower::Waitp)) {
        v.extend([offset_of!(Vu, p) as i32, Vu::P_DUE_OFFSET as i32, Vu::P_DUE_OFFSET as i32 + 16]);
    }
    v
}

/// Emits the swift form of `pairs`, all of them within reach (see [`cut`]).
/// It continues at `done`; `exact` is the block's other form. Bails out are
/// counted at `[links + 8 * count]`, where the link table is at
/// `[rsp + table]`.
pub(super) fn emit(a: &mut Assembler, pairs: &[MicroPair], pc: usize, touch: bool, exact: Label, done: Label, table: i32,
    #[cfg(feature="observe")] marks: &mut Vec<(usize,u32)>) {
    let count = pairs.len();
    let times = timetable(pairs);
    assert_eq!(times.issue.len(), count, "a block with a swift form");
    let flow = Flow { pairs, times, sums: pairs.iter().map(|p| arithmetic(p.pipes().0).map(|(_, r, m)| (r, m))).collect() };
    let times = &flow.times;
    let last = |n: usize| times.issue[n];
    // The pairs the block may leave after.
    let leaves: Vec<bool> = (0..count).map(|n| n + 1 == count || n > 0 && native::delayed(&pairs[n - 1])).collect();
    // Who looks at a MAC result, or may: the exits before the next one has
    // landed. By then its register may have moved on.
    let stash = (0..count).map(|n| flow.sums[n].is_some() && (n..count).any(|e|
        times.mac[e] == Some(n) && !flow.intact(n, e - 1) || leaves[e] && !flow.landed(n, e) && !flow.intact(n, e))).collect();
    let any = times.elementary.is_some() || flow.sums.iter().any(|s| s.is_some());

    let mut early: Vec<(u8, u8, i32)> = Vec::new();
    for &(r, m, at) in &times.early {
        if r == 0 { continue; }
        match early.iter_mut().find(|e| e.0 == r && e.2 == at) { Some(e) => e.1 |= m, None => early.push((r, m, at)) }
    }
    early.sort_by_key(|e| e.2);

    let mut masks: Vec<u8> = Vec::new();
    if encode::avx512() {
        let mut need = |m: u8| if m != 0 && m != 15 && !masks.contains(&m) { masks.push(m); };
        for p in pairs {
            let (up, lo, ..) = p.pipes();
            let over = upper_write(up);
            if let Some((_, _, m)) = arithmetic(up) { need(m); }
            if let Some((_, m)) = over { need(m); }
            if let Some((r, m)) = lower_write(lo) { need(match over { Some((u, o)) if u == r => m & !o, _ => m }); }
            if let Lower::Sq { dest, .. } | Lower::Sqi { dest, .. } | Lower::Sqd { dest, .. } = lo { need(lane_mask(dest)); }
        }
        // Few blocks use more K registers. They keep the other forms.
        if masks.len() > 6 { return; }
    }

    let sticky = offset_of!(Vu, status) as i32;
    let length = last(count - 1) + 1 + if times.fence.is_some() { aruanps2_vu::RSQRT_LATENCY as i32 } else { 0 };
    dynasm!(a; lea rax, [r9 + length]; cmp rax, rdi; ja =>exact; test r14d, r14d; jnz =>exact
        ; mov al, [rbx + sticky]; and al, 0xc0u8 as i8; cmp al, 0xc0u8 as i8; jne =>exact);
    if pairs.iter().any(|p| matches!(p.pipes().1, Lower::Fc { .. } | Lower::Fcget { .. })) {
        dynasm!(a; cmp DWORD [rbx + CLIP_KNOWN], 0; je =>exact);
    }
    if let Some(at) = times.elementary {
        // The next EFU operation may issue a cycle before P lands.
        let (due, live) = (Vu::P_DUE_OFFSET as i32, Vu::P_LIVE_OFFSET as i32);
        dynasm!(a; lea rax, [r9 + at + 1]);
        for slot in [0, 16] { dynasm!(a; cmp DWORD [rbx + live + slot], 0; je >idle; cmp [rbx + due + slot], rax; ja =>exact); }
        dynasm!(a; idle:);
    }
    // Operands read in cycle n have to be ready by then: gather the clocks,
    // each less its n (plus the highest n).
    let wide_k = |k: u8| With { k, len: 1, ..With::default() };
    if !early.is_empty() {
        if encode::avx512() {
            let ready = a.new_dynamic_label();
            let (mut at, mut minus_one) = (early[0].2, false);
            for (i, &(r, m, t)) in early.iter().enumerate() {
                let slot = Rm::M { base: RBX, index: None, disp: Vu::READY_OFFSET as i32 + 32 * r as i32 };
                let mut k = 0;
                if m != 15 {
                    k = MASK;
                    dynasm!(a; mov eax, m as i32);
                    a.extend([0xc5u8, 0xf9, 0x92, 0xf8]); // kmovb k7,eax
                }
                if i == 0 { put(a, LOAD_Q, WIDE, 0, slot, With { clear: k != 0, ..wide_k(k) }); continue; }
                if t != at && !std::mem::replace(&mut minus_one, true) {
                    put(a, LOGIC, WIDE + 1, WIDE + 1, Rm::R(WIDE + 1), With { imm: Some(255), ..wide_k(0) });
                }
                for _ in at..t { put(a, SUB_Q, WIDE, WIDE, Rm::R(WIDE + 1), wide_k(0)); }
                at = t;
                put(a, MAX_Q, WIDE, WIDE, slot, wide_k(k));
            }
            let late = |a: &mut Assembler| {
                dynasm!(a; lea rax, [r9 + at]);
                put(a, SPREAD_GPR_Q, WIDE + 1, 0, Rm::R(0), wide_k(0));
                put(a, COMPARE_Q, MASK, WIDE, Rm::R(WIDE + 1), With { imm: Some(6), ..wide_k(0) });
                a.extend([0xc5u8, 0xf9, 0x98, 0xff]); // kortestb k7,k7
            };
            late(a);
            if early[0].2 > 0 {
                dynasm!(a; jnz =>exact);
            } else {
                // The unit stands still until the first pair has its operands,
                // so all of the block moves. What is late even then would stall
                // a pair further down.
                dynasm!(a; jz =>ready; mov r8, r9);
                for &(r, m, _) in early.iter().take_while(|e| e.2 == 0) {
                    for l in (0..4).filter(|l| m >> l & 1 != 0) {
                        dynasm!(a; mov rax, [rbx + Vu::READY_OFFSET as i32 + 32 * r as i32 + 8 * l]; cmp rax, r9; cmova r9, rax);
                    }
                }
                dynasm!(a; lea rax, [r9 + length]; cmp rax, rdi; ja >stay);
                late(a);
                dynasm!(a; jz =>ready; stay: ; mov r9, r8; jmp =>exact; =>ready);
            }
        } else {
            // Only stalls on the first pair move the whole timetable.
            // Derive that start in R8, leaving R9 untouched on every exit
            // to the exact translation. Later pairs can share one deadline
            // per cycle, with a single memory compare per incoming lane.
            dynasm!(a; mov r8, r9);
            let mut cycle = 0;
            for &(r, m, t) in &early {
                if t != cycle {
                    dynasm!(a; lea rax, [r8 + t]);
                    cycle = t;
                }
                for l in (0..4).filter(|l| m >> l & 1 != 0) {
                    let slot = Vu::READY_OFFSET as i32 + 32 * r as i32 + 8 * l;
                    if t == 0 {
                        dynasm!(a; mov rcx, [rbx + slot]; cmp rcx, r8; cmova r8, rcx);
                    } else {
                        dynasm!(a; cmp rax, [rbx + slot]; jb =>exact);
                    }
                }
            }
            if early[0].2 == 0 {
                dynasm!(a; lea rax, [r8 + length]; cmp rax, rdi; ja =>exact; mov r9, r8);
            }
        }
    }
    // What `undo` needs.
    let ranges = kept(pairs);
    if cfg!(all(test, not(feature = "observe"))) { dynasm!(a; mov rdx, [rsp + table]; mov [rsp + TABLE], rdx); }
    let halves = [0, 1].map(|h| pairs.iter().any(|p| integer_write(p.pipes().1).is_some_and(|r| r / 8 == h)));
    dynasm!(a; mov [rsp + START], r9);
    for h in (0..2).filter(|&h| halves[h]) {
        let at = 16 * h as i32;
        dynasm!(a; movups xmm0, [rbp + at]; movups [rsp + KEPT + at], xmm0);
    }
    for (i, &at) in ranges.iter().enumerate() { dynasm!(a; movups xmm0, [rbx + at]; movups [rsp + SCALARS + 16 * i as i32], xmm0); }
    let constants = &CONSTANTS as *const Constants as i64;
    dynasm!(a; mov r11, QWORD constants; mov r10, [rsp + 32]);
    if touch { dynasm!(a; mov r15, [rbx + Vu::TOUCH_OFFSET as i32]); }
    if encode::avx512() {
        for (i, &m) in masks.iter().enumerate() {
            // kmovb k(i+1), [r11 + masks + m]
            a.extend([0xc4u8, 0xc1, 0x79, 0x90, 0x43 | (i as u8 + 1) << 3, offset_of!(Constants, masks) as u8 + m]);
        }
    }
    if any { put(a, XOR, SEEN, SEEN, Rm::R(SEEN), With::default()); }

    let undo: Vec<Label> = (0..=count).map(|_| a.new_dynamic_label()).collect();
    let mut e = Emit {
        a, home: [Home::Memory; 33], dirty: 0, owner: [None; 32], used: [0; 32], pinned: 0, tick: 0, masks,
        clock: 0, stores: 0, loaded: None, q: Q::Unknown, flow: &flow, written: [None; 128], fence: i32::MIN, exits: Vec::new(), zero: Vec::new(), undo, touch, stash,
    };
    for (n, pair) in pairs.iter().enumerate() {
        #[cfg(feature="observe")]
        marks.push((e.a.offset().0, (pc+n) as u32));
        let (up, lo, uw, lw) = pair.pipes();
        let at = last(n);
        e.pinned = 0;
        if waits(lo) { e.quotient_due(true, at); }
        else if matches!(up, Upper::Arith { src: Src::Q, .. }) { e.quotient_due(false, at); }
        #[cfg(feature="vu-fmac")]
        super::census::flags(e.a,lo,true);
        let copy = e.lower_before(n, at);
        e.upper(n, at);
        e.lower_after(n, copy, at);
        if uw & I_BIT != 0 {
            dynasm!(e.a; mov DWORD [rsp + LOADED], lw as i32);
            e.loaded = Some(lw);
        }
        for (r, m) in [upper_write(up), lower_write(lo)].into_iter().flatten().filter(|w| w.0 != A) {
            for l in (0..4).filter(|l| m >> l & 1 != 0) { e.written[4 * r as usize + l] = Some(at); }
        }
        let next = ((pc + n + 1) & 2047) as i32;
        if native::delayed(pair) { e.branch(lo, next); }
        if !leaves[n] { continue; }
        // The branch this is the delay slot of.
        let before = n.checked_sub(1).map(|b| pairs[b].pipes().1);
        let target = match before {
            Some(Lower::Br { imm, .. } | Lower::Bal { imm, .. }) => Target::Pc((next - 1 + imm as i32) & 2047),
            Some(Lower::Jr { .. } | Lower::Jalr { .. }) => Target::Register,
            _ => Target::Pc(next),
        };
        if let Some(Lower::Br { cond, .. }) = before && cond != Cond::Always {
            let out = e.exit(target, n);
            let entry = out.entry;
            dynasm!(e.a; test r8d, r8d; jnz =>entry);
            e.exits.push(out);
            if n + 1 < count { continue; }
            let end = e.exit(Target::Pc(next), n);
            e.leave(&end, any, done);
        } else {
            let end = e.exit(target, n);
            e.leave(&end, any, done);
        }
    }
    for out in std::mem::take(&mut e.exits) {
        let entry = out.entry;
        dynasm!(e.a; =>entry);
        e.leave(&out, any, done);
    }
    e.zeros();
    let Emit { a, undo, stores, .. } = e;
    for (n, &label) in undo.iter().enumerate().rev() {
        dynasm!(a; =>label);
        if n == 0 || n > stores { continue; }
        let i = n as i32 - 1;
        dynasm!(a; mov eax, [rsp + OLD_AT + 4 * i]; movups xmm0, [rsp + OLD + 16 * i]; movups [r10 + rax], xmm0);
    }
    for h in (0..2).filter(|&h| halves[h]) {
        let at = 16 * h as i32;
        dynasm!(a; movups xmm0, [rsp + KEPT + at]; movups [rbp + at], xmm0);
    }
    for (i, &at) in ranges.iter().enumerate().rev() { dynasm!(a; movups xmm0, [rsp + SCALARS + 16 * i as i32]; movups [rbx + at], xmm0); }
    #[cfg(feature="vu-fmac")]
    super::census::event(a,7,true);
    let bails = 8 * (BAILS + pc) as i32;
    dynasm!(a; mov r9, [rsp + START]; vldmxcsr [rsp + FpMode::ACTIVE]
        ; mov rdx, [rsp + table]; inc DWORD [rdx + bails]; inc DWORD [rdx + 16 * BAILS as i32]);
    dynasm!(a; jmp =>exact);
}
