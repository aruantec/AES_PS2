//! Hot EE and IOP blocks. Each machine exclusively leases its code, never serialized.
//! Native code accepts a GPR file and validated RAM offsets. All possible
//! faults are checked before entry. Native MMIO is restricted to stable samples and
//! a single deferred terminal store. Unsafe delay slots stay interpreted.
use crate::bus::{Bus, RAM_MASK, RAM_WINDOW_END, ROM_BASE};
use aruanps2_ee::{Ee, EeRegs, Inst, Op, decode};

// The generated EE entry sees one exclusive register file. Derive
// displacements from the actual layout, including fields before GPRs.
macro_rules! ee_offset {
    ($field:ident) => {
        std::mem::offset_of!(EeRegs, $field) as i32 - std::mem::offset_of!(EeRegs, gpr) as i32
    };
}
const FPR:i32 = ee_offset!(fpr);
const ACC:i32 = ee_offset!(acc);
const FCR:i32 = ee_offset!(fcr31);
const HI:i32 = ee_offset!(hi);
const LO:i32 = ee_offset!(lo);
const SA:i32 = ee_offset!(sa);
const TAGLO:i32 = ee_offset!(cop0) + 4 * aruanps2_ee::reg::TAGLO as i32;
const TAGHI:i32 = ee_offset!(cop0) + 4 * aruanps2_ee::reg::TAGHI as i32;
const COP0:i32 = ee_offset!(cop0);

/// COP0 registers MFC0 reads straight from storage: native code reads
/// them from the register file. Count advances with time and Random with
/// each instruction; Cause, Debug and the performance counters keep the
/// timed path (the interpreter derives or samples them).
fn stored_cop0(rd: u8) -> bool {
    use aruanps2_ee::reg::*;
    matches!(rd as usize, INDEX | ENTRYLO0 | ENTRYLO1 | CONTEXT | PAGEMASK | WIRED
        | BADVADDR | ENTRYHI | COMPARE | STATUS | EPC | PRID | CONFIG | TAGLO | TAGHI
        | ERROREPC)
}
use dynasmrt::{
    AssemblyOffset, DynasmApi, DynasmLabelApi, dynasm, VecAssembler, x64::X64Relocation,
};
mod alloc;
mod chain;
mod direct;
mod fpu;
mod stream;
use crate::code;
// Only the primary way is directly reachable from generated code.
// Cover a 256 KiB instruction footprint before folding higher bits.
// A conflict here exits a native chain even when the second way hits.
const SIZE: usize = 1 << 18;
const WAYS: usize = 2;
const HASH_SHIFT: u8 = 2 + SIZE.trailing_zeros() as u8;
const VISITS: usize = 1 << 18;
/// Visits an address collects before it is worth translating. Reached by a
/// jump or the end of a block it counts [`ARRIVED`]; where a time slice
/// merely stopped in the middle of a block, it counts one.
const ADMIT: u8 = 128;
/// Device accesses at one place in a block before it is split there.
const CUTS: u8 = 32;
const ARRIVED: u8 = 8;
const EE_HOT: u8 = 4;

#[inline]
fn visit_index(pc: u32) -> usize {
    // Not the table's own hash: blocks that share a slot count apart.
    ((pc >> 2) ^ (pc >> 18)) as usize & (VISITS - 1)
}

#[inline]
fn cache_index(pc: u32) -> usize {
    ((pc >> 2) ^ (pc >> HASH_SHIFT)) as usize & (SIZE - 1)
}
// One bit per possible internal EE branch exit. Keep the IOP's shorter
// window since its delayed loads use a separate issue model.
const MAX: usize = 40;
const IOP_MAX: usize = 24;
struct Access {
    base: u8,
    offset: u32,
    size: u8,
    span: u16,
    step: i16,
    store: bool,
    /// Index of the first instruction using this span. A device access
    /// the native call can not serve ends the block's prefix there.
    at: u8,
    /// LDL / LDR / SDL / SDR: the range starts 7 bytes before the address
    /// and spans 15, so it holds the aligned doubleword whatever the low
    /// address bits are. RAM only; it never joins a sized range.
    unaligned: bool,
}
#[derive(Default)]
struct Prefix {
    hits: u8,
    native: Option<Box<Block>>,
}
// Position-independent native blocks share pages to improve instruction
// TLB locality. Only this machine can invoke the code, synchronously.
use std::sync::Arc;
struct Native {
    #[cfg(feature = "observe")]
    _range: crate::observe::Range,
    // Host address of the optional guarded entry in this same slab.
    link: usize,
    slab: usize,
    offset: AssemblyOffset,
    _lease: Arc<()>,
}
struct Slab {
    code: Option<code::Slab>,
    lease: Arc<()>,
}
#[derive(Default)]
struct Arena { macros: crate::vujit::MacroCache, driver: Option<Native>, links_lost:bool, slabs: Vec<Slab>, current: usize }
impl Arena {
    /// Bytes per slab: what hosts map at least.
    const SLAB: usize = 65536;
    fn install(&mut self, bytes: Vec<u8>) -> Option<Native> {
        let fits = self.slabs.get(self.current).and_then(|s| s.code.as_ref())
            .is_some_and(|c| c.fits(bytes.len()));
        let index = if fits {
            self.current
        } else {
            // Reclaim slabs only after every block and prefix has expired.
            if let Some(i) = self.slabs.iter().position(|s| Arc::strong_count(&s.lease) == 1) {
                self.slabs[i].code = None;
                i
            } else {
                self.slabs.push(Slab { code: None, lease: Arc::new(()) });
                self.slabs.len()-1
            }
        };
        self.current = index;
        let slab = &mut self.slabs[index];
        // A failed protection change can invalidate cached entry pointers.
        // Fall back to offset-based lookup permanently in that case.
        let old=slab.code.as_ref().map(|b|b.base());
        let lost=self.links_lost;
        self.links_lost=true;
        let buf = match slab.code.take() {
            Some(code) => code,
            None => code::Slab::new(Self::SLAB.max(bytes.len()))?,
        };
        let (buf, start) = buf.push(&bytes)?;
        self.links_lost=lost || old.is_some_and(|p|p!=buf.base());
        slab.code = Some(buf);
        Some(Native {
            #[cfg(feature = "observe")]
            _range: crate::observe::Range(slab.code.as_ref()?.base().wrapping_add(start) as usize, bytes.len()),
            link:0, slab: index, offset: AssemblyOffset(start), _lease: slab.lease.clone() })
    }

    #[inline(always)]
    fn address(&self, native: &Native) -> Option<*const u8> {
        // SAFETY: `offset` lies in this slab.
        Some(unsafe { self.slabs[native.slab].code.as_ref()?.base().add(native.offset.0) })
    }
}
#[derive(Clone,Copy)]
enum Timed {
    HiLo { pipe: usize, latency: u64, move_to: bool },
    Divider(u32),
    Cop2(u8),
    Cop0 { rd: usize, word: u32 },
}
type Code = unsafe extern "win64" fn(*mut u128, usize, *const *mut u8, u32, *mut Bus, u32) -> u64;

/// Where compiled code finds VU0 in the bus: its VF registers and whether it
/// runs a program.
const VF: i32 = (std::mem::offset_of!(Bus, vu0) + std::mem::offset_of!(aruanps2_vu::Vu, vf)) as i32;
const RUNNING: i32 = (std::mem::offset_of!(Bus, vu0) + aruanps2_vu::Vu::RUNNING_OFFSET) as i32;
/// In a body's result: it left before an instruction that VU0 is not ready for.
const HELD: u32 = 0x2000_0000;

/// Instruction `at` of a block meets VU0 while that runs a program, or starts
/// one, or moves a control register. The program runs up to the instruction's
/// clock first. 0 if the instruction has to wait, or an interrupt comes first.
unsafe extern "win64" fn meet(bus: *mut Bus, at: u32, word: u32, gpr: *mut u128) -> u32 {
    use aruanps2_ee::EeBus;
    // SAFETY: the caller of the block lent both and touches neither until it
    // returns.
    let b = unsafe { &mut *bus };
    let now = b.block_clock + at as u64;
    let over = b.follow_vu0(now);
    if b.kick || !over && waits_for_vu0(word) { return 0; }
    let (rt, rd) = ((word >> 16 & 31) as usize, word >> 11 & 31);
    match word >> 21 & 31 {
        _ if word >> 26 != 0x12 => {}
        2 => {
            b.now = now;
            let v = b.cfc2(rd) as i32 as i64 as u64;
            // SAFETY: one of the 32 registers.
            if rt != 0 { unsafe { gpr.add(rt).cast::<u64>().write(v) } }
        }
        6 => {
            b.now = now;
            // SAFETY: as above.
            b.ctc2(rd, unsafe { *gpr.add(rt) } as u32);
        }
        16.. => {
            b.now = now;
            b.cop2_op(word);
        }
        _ => {}
    }
    1
}

/// A [`Batch`] of a block, whose first macro is instruction `first`.
unsafe extern "win64" fn pass(bus: *mut Bus, run: *const Macros, first: u32) {
    // SAFETY: as in `meet`; the block owns the macros.
    let (b, run) = unsafe { (&mut *bus, &*run) };
    let from = b.block_clock + first as u64;
    if b.vu0.cycle > from {
        // The last program ended in a stall that is not over yet. VU0 stands
        // still until the EE's clock has come that far, not ahead of it.
        for (n, op) in run.ops.iter().enumerate().filter(|(n, _)| run.own >> n & 1 != 0) {
            b.vu0.advance(b.block_clock + first as u64 + n as u64);
            b.block_clock += b.vu0.issue_macro(op) as u64 - 1;
        }
        return;
    }
    b.vu0.advance(from);
    let (issued, cost) = run.run(&mut b.vu0, i32::MAX as u32);
    // What follows in the block is that much later.
    b.block_clock += (cost - issued) as u64;
}

/// A device read native code may take once at block entry: side-effect
/// free, and stable until the next service point or EE device write
/// (neither happens inside a native call). `slot` receives the bytes
/// from `pa & !3`; the returned pointer is `pa`'s byte in it. The IPU
/// registers (polled several at a time from one base) also come as a
/// merged span; every other register only alone. `vu_busy`: a VU1 job on
/// the worker thread owns `bus.gif` (and VU1) right now, so the GIF
/// registers are neither present nor stable: they rendezvous instead.
fn sample_device(b: &mut Bus, pa: u32, size: u8, span: u16, slot: &mut [u32; 18], vu_busy: bool) -> Option<*mut u8> {
    if b.trace.is_some() { return None; }
    if (crate::bus::IPU_CMD..=0x1000_203f).contains(&pa) && pa + span as u32 <= 0x1000_2040 {
        let from = pa & !3;
        let n = (pa + span as u32 - from).div_ceil(4) as usize;
        #[cfg(feature="observe")]
        let timer = crate::observe::clock();
        for (k, w) in slot[..n].iter_mut().enumerate() {
            *w = b.hw_read32(from + 4 * k as u32);
        }
        #[cfg(feature="observe")]
        crate::observe::IPU.update(|[calls,words,ns]| [calls+1,words+n as u64,ns+crate::observe::since(timer)]);
        return Some(slot.as_mut_ptr().cast::<u8>().wrapping_add((pa & 3) as usize));
    }
    if span != size as u16 { return None; }
    // Nor while packets are due in the middle of the slice.
    if (0x1000_3000..=0x1000_37ff).contains(&pa) && (vu_busy || b.kicks_pending()) { return None; }
    let v = match (pa, size) {
        (0x1200_0000..=0x1200_1fff, 1|2|4|8) =>
            b.gs.priv_read((pa - 0x1200_0000) & !7) >> (8*(pa & 7)),
        (0x1000_0000..=0x1000_1fff | 0x1000_3000..=0x1000_3fff |
         0x1000_8000..=0x1000_e0ff | 0x1000_f200..=0x1000_f2ff |
         crate::intc::I_STAT | crate::intc::I_MASK, 1|2|4) =>
            (b.hw_read32(pa) >> (8*(pa & 3))) as u64,
        _ => return None,
    };
    slot[0] = v as u32;
    slot[1] = (v >> 32) as u32;
    Some(slot.as_mut_ptr().cast())
}

/// Registers native code may read past the slice end: no producer runs
/// before the next DMA, interrupt or video event. SIF registers, timers,
/// the IPU and shared IOP RAM still rendezvous.
fn stable_past_slice(pa: u32) -> bool {
    matches!(pa, ROM_BASE..=0x1fff_ffff | 0x1000_3000..=0x1000_3fff | 0x1000_8000..=0x1000_e0ff
        | crate::intc::I_STAT | crate::intc::I_MASK | 0x1200_0000..=0x1200_1fff)
}

#[inline(always)]
fn issued(packed:u64, loops:u32, count:u32) -> u32 {
    // Bit 63 signals a nullified branch-likely delay slot.
    let remaining = (packed >> 32) as u32;
    let completed = (loops - (remaining & 0xffff)) * count;
    // The taken edge of a linked conditional retires just the
    // prefix and delay slot. Its target uses the same event budget
    // and the usual fetch, register and memory guards.
    if remaining & 0x4000_0000 != 0 {
        completed + ((remaining >> 16) & 0xff) - 1
    } else {
        completed - (remaining >> 31)
    }
}

#[cfg(feature = "jit-metrics")]
impl NativeStats {
    fn record(&mut self, block:&Block, ran:u32, loops:u32) {
        self.calls += 1;
        self.issued += ran as u64;
        self.linked += block.linked as u64;
        self.memory += (!block.access.is_empty()) as u64;
        self.repeated += (loops > 1) as u64;
    }
}

struct Block {
    // Optional direct continuation. Source bytes before and after the
    // delay slot live on independently translated guest pages.
    continuation: Option<(usize,u32)>,
    /// Physical pages of the code and of the continuation (or the code
    /// again), which the linked form checks.
    place: [u32;2],
    scalar: bool,
    timed: Option<(u32,Timed)>,
    prefixes: Vec<Prefix>,
    code: Option<Native>,
    words: Vec<u8>,
    access: Vec<Access>,
    repeat: bool,
    #[cfg_attr(not(any(test,feature="jit-metrics")), allow(dead_code))]
    linked: bool,
    loop_base: Option<(usize, u32)>,
    stream: bool,
    fpu: bool,
    /// Contains CACHE: COP0 must be usable at entry.
    cop0: bool,
    fpu_first: [u8; 32],
    vu: bool,
    /// The first instruction that meets VU0, if the block can only do that
    /// while no program runs.
    alone: Option<u32>,
    /// Starts a program.
    starts: bool,
    /// Has to be over by the next service point: it reads or writes VU0's
    /// control registers, or takes a time that is not known before.
    within: bool,
    /// Its code has their addresses. How many cycles they can cost beyond one
    /// for each instruction.
    batches: Vec<Batch>,
    slack: u8,
    /// Where a device access ended it lately, and how often.
    cuts: (u32, u8),
    /// Ends in a store to a device, which only the dispatcher makes.
    device: bool,
    /// The macro in `upper` is the delay slot of the branch at the end.
    slot_macro: bool,
    /// The VU macros after the last scalar instruction. Linked code keeps the
    /// address of the box.
    upper: Box<Macros>,
}

impl Block {
    // Link::guards charges one slot for the first trailing macro.
    fn link_min(&self) -> u8 {
        let scalar = self.words.len() / 4 - self.upper.len();
        (scalar + usize::from(!self.upper.is_empty())) as u8 + self.slack
    }
}

/// Macros inside a block. Games alternate them with instructions for the other
/// pipeline, which VU0 does not notice. So they go there in one call, in front
/// of the first instruction that would, with a VNOP in the place of each of
/// the others. VU0 is idle at the block's entry, and nothing in it can leave
/// while macros are due.
struct Batch {
    first: usize,
    /// The instruction it goes in front of, or the block's end.
    stop: usize,
    /// VF registers.
    reads: u32,
    writes: u32,
    raw: Vec<u32>,
    /// Which of them are the block's own, by bit.
    own: u64,
    run: Box<Macros>,
}
const VNOP: u32 = 0x4A00_02FF;

impl Batch {
    /// Does it have to be over before `i`?
    fn before(&self, i: &Inst) -> bool {
        let used = |r: u8| 1 << r & !1 & (self.reads | self.writes) != 0;
        let written = |r: u8| 1 << r & !1 & self.writes != 0;
        match i.op {
            Op::Qmfc2 => written(i.rd),
            Op::Sqc2 => written(i.rt),
            Op::Qmtc2 => used(i.rd),
            Op::Lqc2 => used(i.rt),
            op => meets(op) || likely(op),
        }
    }

    /// Compiles it. The most cycles it takes beyond one for each instruction:
    /// what it waits for its own results, which does not depend on values, and
    /// at first for those of others.
    fn close(&mut self, arena: &mut Arena) -> Option<u32> {
        use aruanps2_vu::{Lower, Macro};
        let ops = self.raw.iter().map(|&w| aruanps2_vu::decode_macro(w)).collect::<Option<Vec<_>>>()?;
        let divides = ops.iter().any(|m| matches!(m, Macro::Lower(Lower::Div { .. } | Lower::Sqrt { .. } | Lower::Rsqrt { .. } | Lower::Waitq)));
        let first = if divides { aruanps2_vu::RSQRT_LATENCY } else { aruanps2_vu::FMAC_LATENCY } as u32;
        let (issued, cost) = aruanps2_vu::Vu::new(0).issue_run(&ops, u32::MAX);
        self.run = Box::new(Macros { ops, own: self.own, native: arena.macros.compile(&self.raw) });
        Some(cost - issued + first)
    }
}

/// A run of VU0 macros.
#[derive(Default)]
struct Macros {
    ops: Vec<aruanps2_vu::Macro>,
    /// See [`Batch::own`].
    own: u64,
    /// Compiled in the background, when the compiler knows every operation.
    native: Option<Arc<crate::vujit::MacroCode>>,
}

impl Macros {
    fn len(&self) -> usize { self.ops.len() }
    fn is_empty(&self) -> bool { self.ops.is_empty() }

    /// Issues operations while the clock is below `budget`: how many, and the
    /// cycles they took. The last one can stall past it.
    fn run(&self, vu: &mut aruanps2_vu::Vu, budget: u32) -> (u32, u32) {
        match self.native.as_ref().and_then(|s| s.get()).and_then(Option::as_ref) {
            Some(run) => run.run(vu, budget),
            None => vu.issue_run(&self.ops, budget),
        }
    }
}
#[derive(Default)]
#[repr(C)]
struct Entry {
    pc: u32,
    hot: u8,
    // Minimum issue budget checked at the linked entry, in existing padding.
    link_min: u8,
    link: usize,
    block: Option<Box<Block>>,
    stamps: [u64;2],
}
// Auto constructs the game before retiring the firmware machine.
// Separate CPU arenas prevent the game from evicting firmware on stop.
// No native pointer is stored on disk or shared with a running machine.
// A matching PC is only a hint. Every entry still passes its code guard.
type Spill = std::collections::HashMap<u32,Entry>;
struct Warm {
    visits: Box<[u8]>,
    arena: Arena,
    entries: Box<[Entry]>,
    spill: Spill,
}
type Pool = std::sync::Mutex<Option<Warm>>;
static EE: Pool = Pool::new(None);
static BIOS_EE: Pool = Pool::new(None);
static IOP: Pool = Pool::new(None);
static BIOS_IOP: Pool = Pool::new(None);
const SPILL_MAX: usize = 32768;

#[cfg(feature = "jit-metrics")]
#[derive(Default)]
struct NativeStats {
    // Successful Rust entries, including a single entry for each native chain.
    calls: u64,
    issued: u64,
    linked: u64,
    windows: u64,
    extended: u64,
    crossed: u64,
    memory: u64,
    fallback: u64,
    repeated: u64,
}

#[derive(Default)]
struct Stats {
    #[cfg(feature = "jit-metrics")]
    native: NativeStats,
    compiled: u64,
    elapsed: std::time::Duration,
    restored: usize,
}
pub struct Cache {
    // Cold PCs should not displace executable blocks. Use a compact
    // saturating admission table before spending a way on a new address.
    visits: Box<[u8]>,
    /// The interpreter jumped to this address (odd: it did not jump).
    pub(crate) arrived: u32,
    /// The last window met code not translated yet.
    cold: bool,
    pool: Option<&'static Pool>,
    spill: Spill,
    stats: Option<Stats>,
    arena: Arena,
    entries: Box<[Entry]>,
    enabled: bool,
    direct: direct::Direct,
    /// The mapping (`Ee::native_map_id`) all links rely on.
    map: u64,
}
// Short blocks dominate dispatch. Avoid a library call for their byte
// guard, while still catching self-modification and page remaps.
#[inline(always)]
fn unchanged(bytes: &[u8], words: &[u8]) -> bool {
    if words.len() > bytes.len() { return false; }
    // Two overlapping reads check all bytes without a size-dependent
    // jump table or reading past the translated page.
    let n=words.len();
    if (8..=16).contains(&n) {
        bytes[..8]==words[..8] && bytes[n-8..n]==words[n-8..]
    } else if (17..=32).contains(&n) {
        bytes[..16]==words[..16] && bytes[n-16..n]==words[n-16..]
    } else { bytes.starts_with(words) }
}
impl Drop for Cache {
    fn drop(&mut self) {
        let Some(pool) = self.pool else { return };
        let mut count = 0;
        for e in self.entries.iter_mut() {
            if e.block.is_none() { *e = Entry::default(); } else { count+=1; }
        }
        count += self.spill.len();
        if let Some(stats) = &self.stats {
            #[cfg(feature = "jit-metrics")]
            if stats.native.calls != 0 {
                eprintln!("EE native calls={} issued={} linked={} memory={} repeated={} windows={} eligible={} crossed={} fallback={}",
                    stats.native.calls,stats.native.issued,stats.native.linked,stats.native.memory,stats.native.repeated,stats.native.windows,
                    stats.native.extended,stats.native.crossed,stats.native.fallback);
            }
            eprintln!("{} JIT restored={} compiled={} translation_ms={:.2} retained={} spill={} slabs={}",
                if std::ptr::eq(pool,&EE) {"EE"} else if std::ptr::eq(pool,&BIOS_EE) {"BIOS-EE"} else if std::ptr::eq(pool,&BIOS_IOP) {"BIOS-IOP"} else {"IOP"}, stats.restored,
                stats.compiled,stats.elapsed.as_secs_f64()*1000.,count,self.spill.len(),self.arena.slabs.len());
        }
        // Never let an empty temporary machine displace a useful arena.
        // Cap retained executable memory at 32 MiB per processor.
        if count == 0 || self.arena.slabs.len() > 512 { return; }
        let warm = Warm { visits: std::mem::take(&mut self.visits), arena:std::mem::take(&mut self.arena),
            entries:std::mem::take(&mut self.entries), spill:std::mem::take(&mut self.spill) };
        if let Ok(mut idle) = pool.lock() {
            let previous = idle.replace(warm);
            drop(idle);
            drop(previous);
        }
    }
}

impl Cache {
    pub fn ee(firmware: bool) -> Self {
        Self::session(if firmware { &BIOS_EE } else { &EE })
    }
    pub fn firmware_iop() -> Self {
        Self::session(&BIOS_IOP)
    }
    fn session(pool: &'static Pool) -> Self {
        if cfg!(test) || std::env::var_os("ARUANPS2_COLD_JIT").is_some()
            || std::env::var_os("ARUANPS2_INTERPRETER").is_some() { return Self::new(); }
        Self::lease(pool)
    }
    fn lease(pool: &'static Pool) -> Self {
        let mut stats = std::env::var_os("ARUANPS2_JIT_STATS").map(|_| Stats::default());
        if let Some(w) = pool.lock().ok().and_then(|mut slot|slot.take()) {
            if let Some(s) = &mut stats {
                s.restored = w.entries.iter().filter(|e|e.block.is_some()).count()+w.spill.len();
            }
            return Self { direct: direct::Direct::new(), map: 0, visits: w.visits, arrived: 1, cold: false, arena:w.arena,entries:w.entries,spill:w.spill,enabled:true,pool:Some(pool),stats };
        }
        let mut c = Self::new();
        c.pool = Some(pool);
        c.stats = stats;
        c
    }
    /// Turns native blocks on or off (off = every instruction goes
    /// through the interpreter).
    pub fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
    }
    pub fn enabled(&self) -> bool { self.enabled }
    pub fn new() -> Self {
        Self {
            visits: vec![0; VISITS].into_boxed_slice(),
            arrived: 1,
            cold: false,
            pool:None, spill:Spill::new(), stats:None,
            arena: Arena::default(),
            entries: (0..SIZE * WAYS).map(|_| Entry::default()).collect(),
            enabled: std::env::var_os("ARUANPS2_INTERPRETER").is_none(),
            direct: direct::Direct::new(),
            map: 0,
        }
    }
    /// The window just left met cold code: step on without asking again
    /// until a jump or an address with a translation. Asking at every
    /// instruction would count, and in the end translate, each of them.
    #[inline]
    pub(crate) fn take_cold(&mut self) -> bool { std::mem::take(&mut self.cold) }

    /// Whether `pc` has a translation at hand.
    #[inline]
    pub(crate) fn translated(&self, pc: u32) -> bool {
        let slot = cache_index(pc);
        (0..WAYS).any(|n| self.entries.get(slot + n * SIZE).is_some_and(|e| e.pc == pc && e.block.is_some()))
    }

    // Keep the most recent block in the first way. A direct-mapped
    // table discarded native code whenever two hot loops shared a slot.
    #[inline]
    fn slot(&mut self, pc: u32) -> usize {
        let slot = cache_index(pc);
        if self.entries[slot].pc != pc {
            self.promote(slot, pc);
        }
        slot
    }

    #[cfg(test)]
    fn entry(&mut self, pc: u32) -> &mut Entry {
        let slot = self.slot(pc);
        &mut self.entries[slot]
    }

    #[cold]
    fn promote(&mut self, slot: usize, pc: u32) {
        let way = (1..WAYS).find(|&n| self.entries[slot + n * SIZE].pc == pc);
        let last = way.unwrap_or(WAYS - 1);
        if way.is_none() {
            let victim = &mut self.entries[slot + last * SIZE];
            let incoming = self.spill.remove(&pc).unwrap_or_else(|| Entry { pc, ..Entry::default() });
            let old = std::mem::replace(victim,incoming);
            if old.block.is_some() && self.spill.len()<SPILL_MAX {
                self.spill.insert(old.pc,old);
            }
        }
        for i in (1..=last).rev() {
            self.entries.swap(slot + i * SIZE, slot + (i - 1) * SIZE);
        }
    }

    #[cfg(test)]
    fn run(&mut self, cpu: &mut Ee, b: &mut Bus, end: u64) -> bool {
        let start = cpu.cycles;
        self.run_slice(cpu,b,end);
        cpu.cycles != start
    }

    /// True when the scheduler should recheck the horizon. False means
    /// the next instruction needs the interpreter, even if an earlier
    /// part of this chain ran natively. Avoid looking up that PC twice.
    #[inline]
    #[cfg(test)]
    pub fn run_slice(&mut self, cpu: &mut Ee, b: &mut Bus, end: u64) -> bool {
        let mut horizon = end;
        self.run_window(cpu, b, end, &mut horizon)
    }

    /// Only private, unit-cost operations may straddle a service point.
    /// The caller catches the IOP up before any shared access can issue.
    #[cfg(test)]
    #[inline]
    pub fn run_window(&mut self, cpu: &mut Ee, b: &mut Bus, end: u64, horizon: &mut u64) -> bool {
        // As the scheduler does at the start of a slice.
        b.kick = false;
        self.run_window_job(cpu, b, end, horizon, None).0
    }

    /// A native window with VU1 running beside it on the worker thread: the
    /// job starts before the window's first native call and is joined before
    /// this returns (with the stop reason, if the job ended VU1). Meanwhile
    /// the worker owns `bus.vu1` / `bus.gif`, so the loop refuses every read
    /// of VU1-observable state (the block is cut; the caller joins and the
    /// interpreter executes it) and answers VU1-running checks from `busy`.
    /// VU1 runs to `end`, the slice end the caller retires the devices at.
    pub(crate) fn run_window_job(
        &mut self,
        cpu: &mut Ee,
        b: &mut Bus,
        end: u64,
        horizon: &mut u64,
        mut worker: Option<&mut crate::vujit::Worker>,
    ) -> (bool, Option<aruanps2_vu::VuStop>) {
        let mut busy = false;
        let done = self.run_blocks(cpu, b, end, horizon, &mut busy, worker.as_deref_mut());
        #[cfg(feature="observe")]
        {
            let [calls,words,ns] = crate::observe::IPU.take();
            if calls != 0 { observe!(IpuSample {calls,words,ns}); }
        }
        let stop = if busy {
            worker.and_then(|w| w.finish_ee(&mut b.vu1, &mut b.gif, cpu.cycles >= end))
        } else {
            None
        };
        (done, stop)
    }

    fn run_blocks(
        &mut self,
        cpu: &mut Ee,
        b: &mut Bus,
        end: u64,
        horizon: &mut u64,
        busy: &mut bool,
        mut worker: Option<&mut crate::vujit::Worker>,
    ) -> bool {
        if !self.enabled { return false; }
        if cpu.in_delay {
            if cpu.pc & 3 != 0 || cpu.cycles >= end || b.trace.is_some()
                || b.hle.as_ref().is_some_and(|h| h.block_budget(cpu) == 0)
            { return false; }
            let Some((pa, false)) = cpu.native_address(cpu.pc, false) else { return false };
            if pa >= RAM_WINDOW_END { return false; }
            let offset = (pa & RAM_MASK) as usize;
            let Some(bytes) = b.ram.get(offset..offset + 4) else { return false };
            let word = u32::from_le_bytes(bytes.try_into().unwrap());
            if !cpu.native_delay(word, b.intc.int0(), b.dmac.int1()) { return false; }
            b.now = cpu.cycles - 1;
            if cpu.cycles >= end { return true; }
        }
        #[cfg(feature = "jit-metrics")]
        if let Some(stats) = self.stats.as_mut().map(|s| &mut s.native) {
            stats.windows += 1;
            stats.extended += (*horizon > end) as u64;
        }
        // RAM-only blocks cannot change interrupt inputs or coprocessor
        // access. Share one timer budget and retire once per uninterrupted
        // chain. Data addresses are checked before every native call.
        let mut pc = cpu.pc;
        // Chained operations cannot change address translation. A page is
        // stable until we exit to the interpreter or scheduler.
        let mut last_va = pc ^ 4096;
        let mut last_pa = 0u32;
        let mut budget = 0;
        let mut ran_total = 0;
        let mut stalls = 0;
        // Every memory operand consumes one preflight slot in program
        // order. Native code never reads the unused tail of this array.
        let mut offsets = [std::mem::MaybeUninit::<*mut u8>::uninit(); MAX];
        let mut attempt=true;
        // A block whose preflight met a device access no native call can
        // serve runs its prefix up to that instruction instead (pc, length).
        let mut cut_at: Option<(u32, u32)> = None;
        // A chain and a standalone block never run simultaneously.
        // Reuse one slot per operand across both calls, keeping almost
        // three KiB of duplicate scratch space off the dispatch stack.
        let mut poll = std::mem::MaybeUninit::uninit();
        let mut chain_samples = [std::mem::MaybeUninit::<[u32; 18]>::uninit(); MAX];
        let mut resumed = std::mem::replace(&mut self.arrived, 1) != pc;
        'blocks: loop {
            let weight = if std::mem::take(&mut resumed) { 1 } else { ARRIVED };
            // Every dispatch path, including a return from a native chain,
            // must yield before executing a built-in kernel trampoline.
            // A chain can arrive here with a nonzero budget from its caller.
            if pc & 0xffff_e000 == 0x8000_0000 && b.hle.is_some() {
                // A system call is served here by the same single step the
                // scheduler loop would take (no VU0 deadline applies while
                // VU0 is stopped), then the window goes on at the address
                // the kernel chose. Movie players yield to each other tens
                // of thousands of times per field; leaving and re-entering
                // the window for every call cost more than the call.
                // The hook is arbitrary bus code: with a VU1 job out, join
                // first (the caller's interpreter takes the call).
                if *busy { break; }
                if pc != crate::kernel::K_VEC_COMMON || b.vu0.running() { break; }
                if ran_total != 0 {
                    b.now = cpu.cycles + (ran_total + stalls) as u64 - 1;
                    cpu.retire_timed_block(ran_total, ran_total + stalls, pc);
                    ran_total = 0;
                    stalls = 0;
                }
                if cpu.cycles >= end || b.kick { return true; }
                observe!(EeStep { pc:cpu.pc, cycle:cpu.cycles });
                cpu.step(b);
                // The call may start DMA or change interrupt masks: native
                // code no longer crosses the next service point.
                *horizon = (*horizon).min(end);
                if cpu.cycles >= end || b.kick || cpu.in_delay { return true; }
                pc = cpu.pc;
                last_va = pc ^ 4096;
                budget = 0;
                attempt = true;
                continue;
            }
            let slot = cache_index(pc);
            if self.entries[slot].pc != pc {
                let key = visit_index(pc);
                if self.visits[key] < ADMIT {
                    self.visits[key] += weight.min(ADMIT - self.visits[key]);
                    observe!(Cold { pc });
                    self.cold = true;
                    break 'blocks;
                }
                self.promote(slot, pc);
            }
            // A previous block can leave too few cycles for the next link.
            // Use the normal prefix path without setting up the native driver.
            // Keep the first call and any pending worker launch unchanged.
            if attempt && self.entries[slot].link!=0 && !self.arena.links_lost
                && (ran_total == 0 || budget >= self.entries[slot].link_min as u32 || worker.is_some())
                && b.ram.len()>=crate::bus::RAM_SIZE && let Some(map)=cpu.native_map_id() {
                if self.map!=map {
                    // Links know where their code was, not that it still is.
                    self.map=map;
                    b.ram.invalidate_all();
                }
                let Some(driver) = self.arena.driver.as_ref() else {
                    self.arena.driver=chain::driver(&mut self.arena);
                    if self.arena.driver.is_none(){self.arena.links_lost=true;}
                    continue;
                };
                if ran_total == 0 && budget == 0 {
                    let mut limit=*horizon-cpu.cycles;
                    if let Some(h)=&b.hle {limit=limit.min(h.block_budget(cpu));}
                    budget=cpu.block_budget(b.intc.int0(),b.dmac.int1(),limit);
                }
                if budget<2 {break;}
                let Some(ptr)=self.arena.address(driver) else {break};
                // VU1 beside the chain: one job for the rest of the slice,
                // owned by the worker until the window is joined.
                if !*busy && let Some(w) = worker.take() {
                    if !b.vu0.running() && cpu.cycles + (ran_total + stalls) as u64 + 512 <= end {
                        *busy = w.begin_ee(&mut b.vu1, &mut b.gif, end, b.micro_gen[1]);
                    }
                }
                let owner=std::ptr::from_mut(cpu);
                let regs=std::ptr::addr_of_mut!(cpu.r).wrapping_byte_add(std::mem::offset_of!(EeRegs,gpr)).cast();
                let mut hilo = *cpu.native_hilo_clocks();
                let (pages,mask)=cpu.native_mapping();
                let ram=b.ram.jit_ptr();
                let stamps=b.ram.stamps();
                let direct=std::ptr::from_mut(self.direct.enter(&b.ram,direct::Key {
                    map, segments:mask, ram:ram as usize, scratch:cpu.scratchpad.as_ptr() as usize, apart:b.dcache.turn() }));
                let pages=pages.as_ptr();
                // SAFETY: just made from a reference.
                let table=unsafe { (*direct).table() };
                let extra=chain::Banks {
                    #[cfg(feature = "observe")]
                    exit: std::cell::Cell::new(crate::observe::ChainExit::Poll),
                    direct, pages, segments:mask, ram, stamps,
                    hilo: &raw mut hilo,
                    scratch:cpu.scratchpad.as_mut_ptr(),
                    trace:b.trace.is_some() || (*horizon > end && (*busy || b.vu1.running())),
                    busy:*busy,
                    intc:&raw const b.intc.stat,
                    vif:&raw const b.dmac.ch[crate::dmac::CH_VIF1].chcr,
                    gif:&raw const b.dmac.ch[crate::dmac::CH_GIF].chcr,
                    tag:&raw const b.dmac.ch[crate::dmac::CH_GIF].tadr,
                    ipu_to_qwc:&raw const b.dmac.ch[crate::dmac::CH_IPU_TO].qwc,
                    ipu_ctrl: std::cell::Cell::new(0),
                    ipu_bp: std::cell::Cell::new(0),
                    ipu_ready: std::cell::Cell::new(0),
                    bus:std::ptr::from_mut(b),
                    cpu:owner,
                    samples:chain_samples.as_mut_ptr(),
                    poll: &raw mut poll,
                    crossing:*horizon > end,
                    deadline:cpu.cycles + (ran_total + stalls + budget) as u64,
                    stalls:std::cell::Cell::new(0),
                };
                let idle=!b.vu0.running();
                let vector=cpu.cop0[aruanps2_ee::reg::STATUS] & aruanps2_ee::status::CU2 != 0
                    && (idle || !*busy);
                let mode=mask as u32 | ((cpu.block_fpu_available(u32::MAX,ran_total+stalls) as u32)<<8) | ((vector as u32)<<9)
                    | ((cpu.native_cop0_usable() as u32)<<10)
                    | (((vector && *horizon == end) as u32)<<11)
                    | if idle { chain::IDLE } else { 0 }
                    | if b.hle.is_none() { chain::FIRMWARE } else { 0 };
                // SAFETY: The first cache way owns all live link targets.
                // No entry, slab, or mapping can move during native execution.
                // Each target guards both its code and all RAM accesses before
                // modifying state. A miss returns at the unexecuted instruction.
                let packed=unsafe {
                    let enter:chain::Run=std::mem::transmute(ptr);
                    enter(regs,self.entries.as_ptr(),table,pc,budget,mode,stamps,extra.bus,&extra,self.entries[slot].link)
                };
                *cpu.native_hilo_clocks() = hilo;
                let left=(packed>>32) as u32;
                // The driver starts with at most 65535 cycles. A VU
                // interlock may spend more than the remaining budget.
                let extra_cycles = extra.stalls.get();
                let ran = budget.wrapping_sub(left) - extra_cycles;
                let left = (left as i32).max(0) as u32;
                observe!(Chain { pc, next: packed as u32, issued: ran, stalls: extra_cycles, left, reason: extra.exit.get() });
                stalls += extra_cycles;
                if ran!=0 {
                    #[cfg(feature="jit-metrics")]
                    if let Some(s)=self.stats.as_mut() {
                        s.native.calls+=1;
                        s.native.issued+=ran as u64;
                    }
                    pc=packed as u32;
                    // The native path may have skipped the first translation
                    // entirely and returned on the adjacent virtual page.
                    last_va=pc ^ 4096;
                    ran_total+=ran;
                    budget=left;
                    if budget<2 || b.kick {break;}
                    attempt=false;
                    continue;
                }
                if b.kick {break;}
            }
            attempt=true;
            let e = &mut self.entries[slot];
            if e.hot < EE_HOT {
                e.hot += 1;
                observe!(Cold { pc });
                self.cold = true;
                break 'blocks;
            }
            if e.hot == 255 {
                // A short control edge need not unwind the entire native
                // window. Re-fetch the live word even for a negative cache
                // entry so self-modifying code never executes stale data.
                if pc & 3 != 0 || b.trace.is_some() { break; }
                let Some((pa,false)) = cpu.native_address(pc,false) else { break };
                let bytes = if pa < RAM_WINDOW_END {
                    b.ram.get((pa & RAM_MASK) as usize..)
                } else if (ROM_BASE..=0x1fff_ffff).contains(&pa) {
                    b.rom.get((pa-ROM_BASE) as usize..)
                } else { None };
                let Some(bytes) = bytes.filter(|x|x.len()>=4) else {break};
                let w = u32::from_le_bytes(bytes[..4].try_into().unwrap());
                if !matches!(w>>26,0|9|16) {
                    // The scheduler would take one interpreted step here and
                    // open a new window. Take it (and a branch's delay slot)
                    // now: same operation, clock and event checks, without
                    // leaving. A VU1 job, a window past the service point or
                    // a wait for VU0 need the scheduler.
                    if *busy || *horizon > end { break; }
                    // A delay slot on the next page is not known yet.
                    let tail = match bytes.get(4..8) {
                        Some(t) if pc & 4095 < 4092 => u32::from_le_bytes(t.try_into().unwrap()),
                        _ => WAITS,
                    };
                    if ran_total != 0 {
                        b.now = cpu.cycles + (ran_total + stalls) as u64 - 1;
                        cpu.retire_timed_block(ran_total, ran_total + stalls, pc);
                        ran_total = 0;
                        stalls = 0;
                    }
                    for word in [w, tail] {
                        if cpu.cycles >= end || b.kick { return true; }
                        if b.vu0.running() {
                            // VU0 is where the access finds it, see `step_ee`.
                            if !b.follow_vu0(cpu.cycles) && waits_for_vu0(word) { return false; }
                            if b.kick { return true; }
                        }
                        observe!(EeStep { pc:cpu.pc, cycle:cpu.cycles });
                        cpu.step(b);
                        if !cpu.in_delay { break; }
                    }
                    if cpu.cycles >= end || b.kick || cpu.in_delay { return true; }
                    pc = cpu.pc;
                    last_va = pc ^ 4096;
                    budget = 0;
                    attempt = true;
                    continue;
                }
                let nop = pc & 4095 < 4092 && bytes.get(4..8)==Some(&[0;4]);
                if ran_total!=0 {
                    b.now=cpu.cycles+(ran_total+stalls) as u64-1;
                    cpu.retire_timed_block(ran_total,ran_total+stalls,pc);
                    ran_total=0;
                    stalls=0;
                }
                if cpu.cycles>=end {return true;}
                let mut limit=*horizon-cpu.cycles;
                if let Some(h)=&b.hle {limit=limit.min(h.block_budget(cpu));}
                budget=cpu.block_budget(b.intc.int0(),b.dmac.int1(),limit);
                let before=cpu.cycles;
                if !cpu.native_control(w,nop,b.dmac.cpcond0(),budget){return false;}
                b.now=cpu.cycles-1;
                if cpu.cycles>=end || cpu.cycles==before {return true;}
                pc=cpu.pc;
                last_va=pc^4096;
                budget=0;
                continue;
            }
            let a = if (pc ^ last_va) < 4096 {
                last_pa | (pc & 4095)
            } else {
                let Some((addr,false)) = cpu.native_address(pc,false) else { break };
                last_va = pc;
                last_pa = addr & !4095;
                addr
            };
            if pc & 3 != 0 {
                break 'blocks;
            }
            let len = ((4096 - (pc & 4095)) as usize).min(MAX * 4);
            let ram_base = b.ram.jit_ptr();
            let bytes = if a < RAM_WINDOW_END {
                let i = (a & RAM_MASK) as usize;
                b.ram.get(i..i + len)
            } else if (ROM_BASE..=0x1fff_ffff).contains(&a) {
                let i = (a - ROM_BASE) as usize;
                b.rom.get(i..i + len)
            } else {
                None
            };
            let Some(bytes) = bytes else { break };
            if e.block.is_none() {
                self.visits[visit_index(pc)] = ADMIT;
                let ordinary = measured(&mut self.stats,&mut self.arena,pc, a, bytes, Target::Ee);
                e.block = ordinary.map(|head| {
                    if let Some(mut joined) = join_call(&mut self.arena,cpu,b,pc,a,&head) {
                        // Retain the already compiled caller when the next
                        // event leaves no budget for its continuation.
                        let n = head.words.len()/4;
                        joined.prefixes.resize_with(n, Prefix::default);
                        joined.prefixes[n-1] = Prefix { hits:64, native:Some(Box::new(head)) };
                        Box::new(joined)
                    } else { Box::new(head) }
                });
                e.link_min = e.block.as_deref().map_or(0, Block::link_min);
                if e.block.is_none() {
                    e.hot = 255;
                    break 'blocks;
                }
            }
            let block = e.block.as_deref_mut().unwrap();
            // Each physical page has a unique nonzero version until the
            // next write. A remap, alias store or restore forces comparison.
            // ROM uses the byte check because the host can replace it.
            let stamp=if a<RAM_WINDOW_END {b.ram.protect(a)} else {0};
            if stamp==0 || stamp!=e.stamps[0] {
                let head=block.continuation.map_or(block.words.len(),|(n,_)|n*4);
                if !unchanged(bytes,&block.words[..head]) {
                    *e=Entry::default();
                    break 'blocks;
                }
                e.stamps[0]=stamp;
            }
            let mut other_page=u32::MAX;
            let mut place=[a & !4095;2];
            if let Some((n,target))=block.continuation {
                let Some((pa,tail))=call_target(cpu,b,target) else {break};
                let stamp=if pa<RAM_WINDOW_END {
                    other_page=(pa & RAM_MASK)>>12;
                    b.ram.protect(pa)
                } else {0};
                if stamp==0 || stamp!=e.stamps[1] {
                    if !unchanged(tail,&block.words[n*4..]) {
                        *e=Entry::default();
                        break 'blocks;
                    }
                    e.stamps[1]=stamp;
                }
                place[1]=pa & !4095;
            }
            // Only now both versions are those of the code compared, at the
            // place the linked form looks for them.
            e.link=match &block.code {
                Some(c) if place==block.place && !block.device && cpu.native_map_id().is_some() => c.link,
                _ => 0,
            };
            let count = (block.words.len() / 4 - block.upper.len()) as u32;
            // Transfers let VU0's program run up to their own cycle. A block
            // that needs it over goes as far as the first of them, if the
            // program is not through by now.
            if let Some(at) = block.alone && b.vu0.running() {
                let over = !*busy && b.follow_vu0(cpu.cycles + (ran_total + stalls) as u64);
                if b.kick { break; }
                if !over {
                    if at == 0 { break; }
                    if cut_at.is_none_or(|(p, n)| p != pc || n > at) { cut_at = Some((pc, at)); }
                }
            }
            // A program can touch VU1, which a job out has.
            if *busy && (block.starts || block.vu && b.vu0.running()) { break 'blocks; }
            if block.cop0 && !cpu.native_cop0_usable() {
                break 'blocks;
            }
            let (consumer, wait) = if block.fpu {
                if cpu.cop0[aruanps2_ee::reg::STATUS] & aruanps2_ee::status::CU1 == 0 {
                    break 'blocks;
                }
                cpu.block_fpu_wait(&block.fpu_first, ran_total + stalls)
            } else { (0, 0) };
            if block.vu && cpu.cop0[aruanps2_ee::reg::STATUS] & aruanps2_ee::status::CU2 == 0 {
                break 'blocks;
            }
            // A linked entry can decline before issuing anything. Its
            // interrupt and HLE horizon still apply to this prefix. All
            // interpreter/control transitions reset the cached budget.
            if ran_total == 0 && budget == 0 {
                let mut limit = *horizon - cpu.cycles;
                if let Some(h) = &b.hle {
                    limit = limit.min(h.block_budget(cpu));
                }
                budget = cpu.block_budget(b.intc.int0(), b.dmac.int1(), limit);
            }
            // The common successor has no timing, prefix or iteration
            // bookkeeping. Preflight RAM operands before entering native
            // code. Device accesses fall through to the full decoder.
            if block.scalar && budget >= count && cut_at.is_none_or(|(at, _)| at != pc) {
                let mut direct = std::ptr::null_mut();
                let mut ready = true;
                for (dst,m) in offsets.iter_mut().zip(&block.access) {
                    let va=cpu.gpr32(m.base as usize).wrapping_add(m.offset);
                    let va=if m.size==16 {va & !15} else {va};
                    let Some((pa,spr)) = cpu.native_address(va,m.store) else { break 'blocks };
                    let off=pa & RAM_MASK;
                    if pa >= RAM_WINDOW_END || spr {
                        ready=false;
                        break;
                    }
                    let Some(last) = span_end(cpu, va, pa, m) else { break 'blocks };
                    if under_cache(cpu, b, va, pa, m.span as u32) { break 'blocks; }
                    if pa & (m.size as u32 - 1)!=0
                        || off as usize + m.span as usize > b.ram.len()
                        || (m.store && [off >> 12, last >> 12].iter().any(|&p| p == other_page ||
                            (a < RAM_WINDOW_END && p == (a & RAM_MASK) >> 12))) {
                        break 'blocks;
                    }
                    if m.store {
                        b.ram.invalidate(off as usize);
                        b.ram.invalidate(last as usize);
                    }
                    direct=ram_base.wrapping_add(off as usize);
                    dst.write(direct);
                }
                if ready {
                    // A fixed-cost scalar block can retire one pending
                    // divider interlock. Never speculate past an event.
                    if wait > 0 {
                        if *horizon > end {
                            let left = end.saturating_sub(cpu.cycles + (ran_total + stalls) as u64);
                            if left < (count + wait) as u64 { break; }
                            budget = budget.min(left.min(u32::MAX as u64) as u32);
                            *horizon = end;
                        }
                        if wait > budget - count { break; }
                    }
                    let Some(code) = self.arena.address(block.code.as_ref().unwrap()) else { break };
                    let ptr=if block.access.len()<=1 {direct.cast()} else {offsets.as_mut_ptr().cast()};
                    // SAFETY: all operands are within guarded RAM spans.
                    // No VU or timed helper is reachable from this class.
                    let packed = unsafe {
                        let call: Code = std::mem::transmute(code);
                        call(std::ptr::addr_of_mut!(cpu.r).byte_add(std::mem::offset_of!(EeRegs,gpr)).cast(),
                            0,ptr,1,std::ptr::null_mut(),0)
                    };
                    let ran = issued(packed,1,count);
                    observe!(Block { unit: crate::observe::Unit::Ee, pc, next: packed as u32, issued: ran });
                    if ran == 0 { break; }
                    #[cfg(feature = "jit-metrics")]
                    self.stats.as_mut().map(|s| s.native.record(block,ran,1));
                    pc = packed as u32;
                    ran_total += ran;
                    budget -= ran;
                    // A trap or an annulled slot may leave the consumer unissued.
                    if wait > 0 && ran > consumer {
                        cpu.retire_fpu_wait();
                        stalls += wait;
                        budget -= wait;
                    }
                    if budget < 2 { break; }
                    continue;
                }
            }
            // A pending FPU divide result consumed in this block: the consumer
            // issues `wait` cycles late, as in single stepping, and so does
            // every later slot (including a final device store and a trailing
            // VU0 macro run). Only without timed operations or iterations,
            // never across a service point, and only if the whole stall fits
            // before the next event; it is charged once the consumer issued.
            // VU0 would see its transfers at other cycles, too.
            if wait > 0 && (*horizon > end || block.timed.is_some() || block.repeat || block.stream
                || block.starts || block.vu && b.vu0.running()
                || wait > budget.saturating_sub(count + block.upper.len() as u32)) { break; }
            // A pipeline stall could change which service point the
            // instruction crosses. Leave it on the ordinary clock.
            if *horizon > end && (matches!(block.timed, Some((_, Timed::Divider(_) | Timed::HiLo {..} | Timed::Cop2(_)))) || !block.upper.is_empty() || block.within) {
                let left = end.saturating_sub(cpu.cycles + (ran_total + stalls) as u64);
                if left == 0 { break; }
                *horizon = end;
                budget = budget.min(left as u32);
            }
            // Repeatedly ending a time slice inside the same block is
            // common in polling loops. Cache only hot prefixes. The parent
            // byte check also invalidates every prefix on code changes.
            let forced = cut_at.filter(|&(at, _)| at == pc).map(|(_, n)| n);
            let limit = forced.map_or(budget, |n| budget.min(n));
            // Nothing in a batch can stop at a deadline, or start later than
            // its place in the block says. A prefix has none, and ends with
            // its first macros.
            let plain = wait > 0 && !block.batches.is_empty();
            let (block, count) = if limit < count + (!block.upper.is_empty()) as u32 + block.slack as u32 || plain {
                if limit == 0 || (limit == 1 && forced.is_none()) { break 'blocks; }
                let words = (block.words.len() / 4) as u32;
                let whole = limit >= words;
                let limit = limit.min(words);
                let budget = block.continuation.map_or(limit, |(n,_)| limit.min(n as u32));
                let index = budget as usize - 1;
                if block.prefixes.len() <= index {
                    block.prefixes.resize_with(index + 1, Prefix::default);
                }
                // A scalar register tail is cheap to emit and can avoid
                // many interpreter steps. For heavier blocks wait for a
                // recurring cutoff before compiling a separate prefix.
                // Device cuts still need a prefix immediately. Repeated
                // loops keep the normal threshold for variable remainders.
                let threshold = if block.scalar && block.access.is_empty() { 0 } else { 7 };
                let first = !block.repeat && block.prefixes[index].hits == threshold
                    && !block.prefixes[..index].iter().any(|p| p.native.is_some());
                let prefix = &mut block.prefixes[index];
                if prefix.hits < 64 {
                    prefix.hits = if forced.is_some() || whole || first { 64 } else { prefix.hits + 1 };
                    if prefix.hits == 64 {
                        // compile drops a branch lacking its delay slot.
                        prefix.native = measured(&mut self.stats,&mut self.arena,pc, a, &block.words[..budget as usize * 4], Target::Prefix).map(Box::new);
                    }
                }
                // A previously compiled shorter prefix is also safe:
                // the parent guard covers it and it ends before the deadline.
                let Some(short) = block.prefixes[..=index].iter().rev()
                    .find_map(|p| p.native.as_deref()) else { break 'blocks };
                if short.alone.is_some() && b.vu0.running() { break 'blocks; }
                (short, (short.words.len() / 4 - short.upper.len()) as u32)
            } else { (&*block, count) };
            // Each sampled register needs its own stable slot until the
            // native call returns. Only the last instruction can write a
            // device, and only through this private, aligned staging slot.
            let mut store_value = 0u128;
            let mut device_store = None;
            let mut direct = std::ptr::null_mut::<u8>();
            let mut stream_runs = if block.stream { budget / count } else { 1 };
            let ram = (b.ram.jit_ptr(), b.ram.len());
            let spr_bank = (cpu.scratchpad.as_mut_ptr(), cpu.scratchpad.len());
            let iop_bank = (b.iop_ram.as_mut_ptr(), b.iop_ram.len());
            let (mut cut, mut stored) = (None, false);
            'operands: for (index,(dst, m)) in offsets.iter_mut().zip(&block.access).enumerate() {
                let va = cpu.gpr32(m.base as usize).wrapping_add(m.offset);
                // Quadword loads and stores discard the low four address bits.
                let va = if m.size == 16 { va & !15 } else { va };
                // A span across a page boundary: RAM only (see span_end),
                // never a stream, whose run count assumes one page.
                let crosses = m.span > m.size as u16 && (va & 4095) + m.span as u32 > 4096;
                if crosses && block.stream {
                    break 'blocks;
                }
                let Some((pa, spr)) = cpu.native_address(va, m.store) else {
                    break 'blocks;
                };
                if pa & (m.size as u32 - 1) != 0 { break 'blocks; }
                if pa >= RAM_WINDOW_END {
                    if crosses || m.unaligned { break 'blocks; }
                    stream_runs = 1;
                    use crate::bus::{IOP_RAM_EE, IOP_RAM_EE_END};
                    // These status registers have no producer before the
                    // scheduler's next DMA, IRQ or video event. SIF registers,
                    // timers and shared IOP RAM must still rendezvous.
                    if *horizon > end && (m.store || *busy || b.vu1.running() || !stable_past_slice(pa)) {
                        let left = end.saturating_sub(cpu.cycles + (ran_total + stalls) as u64);
                        if left < count as u64 { break 'blocks; }
                        *horizon = end;
                        budget = budget.min(left as u32);
                    }
                    if spr { break 'blocks; }
                    // ROM and the lent IOP window are stable for the lifetime
                    // of a native call. Never map a write to firmware.
                    let address = 'device: { Some(match pa {
                        ROM_BASE..=0x1fff_ffff if !m.store => {
                            let off = (pa - ROM_BASE) as usize;
                            if off + m.span as usize > b.rom.len() { break 'blocks; }
                            b.rom.as_ptr().wrapping_add(off).cast_mut()
                        }
                        IOP_RAM_EE..IOP_RAM_EE_END if iop_bank.1 != 0 => {
                            let off = pa as usize & (iop_bank.1-1);
                            if off + m.span as usize > iop_bank.1 { break 'blocks; }
                            iop_bank.0.wrapping_add(off)
                        }
                        // Split before a second access, including a merged
                        // span. A skipped branch or fault must never issue an
                        // MMIO write. No native pointer aliases a register.
                        0x1000_3000..=0x1000_6fff | 0x1000_8000..=0x1000_e0ff |
                        0x1200_0000..=0x1200_1fff if m.store && !*busy && b.trace.is_none()
                            && !((0x1000_3000..=0x1000_37ff).contains(&pa) && b.kicks_pending()) => {
                            let after = m.at as u32 + 1;
                            if after < count {
                                cut = Some(after);
                                stored = true;
                                break 'operands;
                            }
                            if after != count || m.span != m.size as u16 || block.stream
                                || !block.upper.is_empty() || block.timed.is_some() || !block.batches.is_empty() {
                                break 'device None;
                            }
                            device_store = Some((pa,m.size));
                            std::ptr::addr_of_mut!(store_value).cast()
                        }
                        // Only sample pure reads, including those after a
                        // conditional edge that might not execute. Streaming
                        // spans require an actual memory bank.
                        _ if !m.store && !block.stream => {
                            match sample_device(b, pa, m.size, m.span, chain_samples[index].write([0; 18]), *busy) {
                                Some(p) => p,
                                None => break 'device None,
                            }
                        }
                        _ => break 'device None,
                    }) };
                    // Device writes and registers without a stable sample go
                    // through the bus: end the native part before them.
                    let Some(address) = address else {
                        cut = Some(m.at as u32);
                        break;
                    };
                    if block.access.len()==1 { direct = address; } else { dst.write(address); }
                    continue;
                }
                let offset = pa & RAM_MASK;
                let last = if spr {
                    if crosses { break 'blocks; }
                    offset
                } else {
                    let Some(last) = span_end(cpu, va, pa, m) else { break 'blocks };
                    if under_cache(cpu, b, va, pa, m.span as u32) { break 'blocks; }
                    last
                };
                // A write into the code page could replace a later instruction.
                if !spr && m.store && [offset >> 12, last >> 12].iter().any(|&p| p == other_page ||
                    (a < RAM_WINDOW_END && p == (a & RAM_MASK) >> 12)) {
                    break 'blocks;
                }
                // Prevalidate both memory banks independently. No buffer
                // can move between preflight and the native call.
                let bank = if spr { spr_bank } else { ram };
                if offset as usize + m.span as usize > bank.1 { break 'blocks; }
                if block.stream && m.step != 0 {
                    // Stop at the first page boundary of any stream.
                    // Retry at the new PC with fresh translations, permissions
                    // and a physical code-page check, including RAM mirrors.
                    let off = offset & 4095;
                    let room = if m.step > 0 { 4096 - off - m.span as u32 } else { off };
                    let step = m.step.unsigned_abs() as u32;
                    if (offset as usize & !4095) + 4096 > bank.1 {
                        stream_runs = 1;
                    } else if (stream_runs - 1) * step > room {
                        stream_runs = room / step + 1;
                    }
                }
                if !spr && m.store {
                    b.ram.invalidate(offset as usize);
                    b.ram.invalidate(last as usize);
                }
                let address = bank.0.wrapping_add(offset as usize);
                if block.access.len()==1 { direct = address; } else { dst.write(address); }
            }
            if let Some(at) = cut {
                if at >= 1 && at < count {
                    // A register write in the middle of its block costs two
                    // looks at the block every time. One that keeps doing so
                    // is translated anew, up to there.
                    let e = &mut self.entries[slot];
                    if let Some(whole) = e.block.as_deref_mut().filter(|w| !w.repeat && !w.stream) {
                        if whole.cuts.0 != at { whole.cuts = (at, 0); }
                        whole.cuts.1 = whole.cuts.1.saturating_add(1);
                        if whole.cuts.1 == CUTS && whole.continuation.is_none_or(|(n, _)| at as usize <= n)
                            && let Some(mut head) = measured(&mut self.stats, &mut self.arena, pc, a, &whole.words[..at as usize * 4], Target::Ee)
                        {
                            head.device = stored;
                            e.link_min = head.link_min();
                            e.block = Some(Box::new(head));
                            e.link = 0;
                            continue 'blocks;
                        }
                    }
                    cut_at = Some((pc, at));
                    continue 'blocks;
                }
                break 'blocks;
            }
            // Win64 ABI on both hosts: RCX=GPR, RDX=zero, R8=direct base or validated address list, R9D=iterations.
            // Stack arguments are the bus and a sampled coprocessor value.
            let loops = if device_store.is_none() && block.repeat && block.loop_base.is_none_or(|(r,v)| cpu.gpr32(r) == v) {
                budget / count
            } else { stream_runs };
            let mut clock = b.block_clock;
            let packed = if count == 0 {
                // Vector-only blocks start immediately at the current PC.
                pc as u64
            } else {
                let Some(ptr) = self.arena.address(block.code.as_ref().unwrap()) else { break 'blocks };
                let mut cp0=0;
                if let Some((at,op))=block.timed {
                    let elapsed=ran_total+stalls+at;
                    match op {
                        Timed::Divider(_) => {}
                        Timed::HiLo { pipe, latency, move_to } => {
                            let slack = budget - count - u32::from(!block.upper.is_empty());
                            let Some(wait) = cpu.reserve_native_hilo(pipe, elapsed, latency, slack)
                                else { break 'blocks };
                            // MT clears a pending result only when it actually stalled.
                            if move_to && wait != 0 { cpu.native_hilo_clocks()[pipe] = 0; }
                            budget -= wait;
                            stalls += wait;
                        }
                        // VPU-STAT / FBRST stay stable within the current
                        // service slice. They show VU1 and its kick queue: a
                        // VU1 job on the worker owns both (join first).
                        Timed::Cop2(rd) => {
                            if *busy && crate::bus::cfc2_observes_vu1(rd as u32) { break 'blocks; }
                            cp0 = aruanps2_ee::EeBus::cfc2(b, rd as u32);
                        }
                        Timed::Cop0{rd,word}=>{
                            let Some(v)=cpu.native_cp0(rd,word,elapsed) else {break 'blocks};
                            cp0=v;
                        }
                    }
                }
                // VU1 beside this native call: one job per window, started at
                // the first block that runs native code (the worker owns
                // `bus.vu1` / `bus.gif` until the window is joined).
                if device_store.is_none() && !block.starts && !*busy && let Some(w) = worker.take() {
                    if !b.vu0.running() && cpu.cycles + (ran_total + stalls) as u64 + 512 <= end {
                        *busy = w.begin_ee(&mut b.vu1, &mut b.gif, end, b.micro_gen[1]);
                    }
                }
                clock = cpu.cycles + (ran_total + stalls) as u64;
                b.block_clock = clock;
                // SAFETY: the block's code guard passed and its arena lease is
                // held; the worker never touches the EE state passed here.
                let call: Code = unsafe { std::mem::transmute(ptr) };
                unsafe {
                    call(
                        // Keep provenance for the entire EeRegs allocation.
                        std::ptr::addr_of_mut!(cpu.r).byte_add(std::mem::offset_of!(EeRegs,gpr)).cast(),
                        0,
                        if block.access.len()==1 { direct.cast() } else { offsets.as_mut_ptr().cast() },
                        loops,
                        std::ptr::from_mut(b),cp0,
                    )
                }
            };
            let ran = issued(packed, loops, count);
            observe!(Block { unit: crate::observe::Unit::Ee, pc, next: packed as u32, issued: ran });
            cut_at = None;
            // A trap in the first instruction must return for precise
            // single-step handling, even after a successful predecessor.
            if ran == 0 && count != 0 { break; }
            #[cfg(feature = "jit-metrics")]
            self.stats.as_mut().map(|s| s.native.record(block,ran,loops));
            pc = packed as u32;
            ran_total += ran;
            budget -= ran;
            if wait > 0 && ran > consumer {
                cpu.retire_fpu_wait();
                stalls += wait;
                budget -= wait;
            }
            let late = (b.block_clock - clock) as u32;
            stalls += late;
            budget -= late;
            if (packed >> 32) as u32 & HELD != 0 { break; }
            if let Some((pa,size)) = device_store && ran == count {
                use aruanps2_ee::EeBus;
                b.now = cpu.cycles + (ran_total + stalls) as u64 - 1;
                match size {
                    1 => b.write8(pa,store_value as u8),
                    2 => b.write16(pa,store_value as u16),
                    4 => b.write32(pa,store_value as u32),
                    8 => b.write64(pa,store_value as u64),
                    16 => b.write128(pa,store_value),
                    _ => unreachable!(),
                }
                // Re-enter with fresh mapping, IRQ and DMA guards, even
                // for a write that didn't immediately wake the scheduler.
                cpu.retire_timed_block(ran_total, ran_total + stalls, pc);
                *horizon = end;
                return true;
            }
            if let Some((_, Timed::Divider(word))) = block.timed {
                // Earlier writes are visible now. A last-instruction stall
                // can cross the deadline just as it can in single stepping.
                let wait = cpu.native_divider(word, ran_total + stalls - 1);
                stalls += wait;
                budget = budget.saturating_sub(wait);
            }
            // A straight-line block can end in a run of dependent VU macros.
            // Issue one at a time up to the exact event horizon, including
            // the last instruction's pipeline stall just like step_until.
            if !block.upper.is_empty() {
                let mut now = cpu.cycles + (ran_total + stalls) as u64;
                if b.vu0.running() {
                    let wait = b.await_vu0(now, now + budget as u64);
                    now += wait;
                    stalls += wait as u32;
                    budget -= wait as u32;
                    if b.kick || b.vu0.running() { break; }
                }
                b.vu0.advance(now);
                let (issued,cost)=block.upper.run(&mut b.vu0,budget);
                stalls += cost-issued;
                ran_total += issued;
                if !block.slot_macro { pc = pc.wrapping_add(4*issued); }
                budget = budget.saturating_sub(cost);
                if budget == 0 {
                    b.now = cpu.cycles + (ran_total + stalls) as u64 - 1;
                    cpu.retire_timed_block(ran_total, ran_total + stalls, pc);
                    return true;
                }
            }
            if budget < 2 {
                break;
            }
        }
        #[cfg(feature = "jit-metrics")]
        if let Some(stats) = self.stats.as_mut().map(|s| &mut s.native) {
            stats.crossed += (*horizon > end && cpu.cycles + (ran_total + stalls) as u64 > end) as u64;
            stats.fallback += (ran_total == 0) as u64;
        }
        // A wait for VU0's program can end at an interrupt, before the first
        // instruction. Its cycles are over all the same.
        if ran_total + stalls == 0 {
            return false;
        }
        b.now = cpu.cycles + (ran_total + stalls) as u64 - 1;
        cpu.retire_timed_block(ran_total, ran_total + stalls, pc);
        // One remaining scalar cycle cannot start a second native chain.
        // Fall through directly to step_until, preserving the IRQ poll.
        cpu.cycles >= end || b.kick || budget == 0
    }
}
// RealIop derives Default. EE construction always requests its own pool.
impl Default for Cache {
    fn default() -> Self {
        Self::session(&IOP)
    }
}
impl Clone for Cache {
    fn clone(&self) -> Self {
        Self::new()
    }
}
impl Cache {
    #[inline]
    pub(crate) fn idle_iop_head(&self,cpu:&aruanps2_iop::Iop,ram:&[u8])->Option<u32> {
        use aruanps2_iop::*;
        let pc = cpu.pc;
        let sr = cpu.cop0[COP0_SR];
        if !self.enabled || cpu.load_reg != 0 || pc & 3 != 0
            || (sr & SR_KUC != 0 && pc >= 0x80000000)
            || (sr & SR_IEC != 0 && sr & cpu.cop0[COP0_CAUSE] & SR_IM != 0) {
            return None;
        }
        // Retire a side-effect-free branch to itself and its NOP up
        // to the exact device deadline. An odd slice leaves the slot
        // visible to the next interrupt. Check both words on every
        // invocation, even after DMA rewrites them or a state loads.
        let head = pc.wrapping_sub((cpu.in_delay as u32) * 4);
        let expected = if cpu.in_delay { head } else { head.wrapping_add(4) };
        let addr = phys(head);
        if cpu.next_pc == expected && addr < crate::iop_bus::IOP_RAM_WINDOW
            && (sr & SR_KUC == 0 || head < 0x7fff_fffc)
        {
            let at = addr as usize & (crate::iop_bus::IOP_RAM_SIZE - 1);
            if let Some(pair) = ram.get(at..at+8) {
                let words = u64::from_le_bytes(pair.try_into().unwrap());
                let jump = (2u32 << 26) | ((head >> 2) & 0x03ff_ffff);
                if words == 0x1000ffff ||
                    (words == jump as u64 && head & 0x0fff_ffff != 0x0fff_fffc) {
                    return Some(head);
                }
            }
        }
        None
    }
    #[inline]
    pub(crate) fn retire_idle(cpu:&mut aruanps2_iop::Iop, head:u32, until:u64) {
        observe!(IopIdle { pc: head, start: cpu.cycles, end: until });
        cpu.cop0[aruanps2_iop::COP0_CAUSE] &= !aruanps2_iop::CAUSE_IP2;
        cpu.in_delay ^= (until - cpu.cycles) & 1 != 0;
        cpu.pc = if cpu.in_delay { head.wrapping_add(4) } else { head };
        cpu.next_pc = if cpu.in_delay { head } else { head.wrapping_add(4) };
        cpu.cycles = until;
    }

    pub(crate) fn iop_run(
        &mut self,
        cpu: &mut aruanps2_iop::Iop,
        ram: &mut [u8],
        rom: &[u8],
        until: u64,
    ) -> bool {
        use aruanps2_iop::*;
        let pc = cpu.pc;
        let sr = cpu.cop0[COP0_SR];
        if !self.enabled || cpu.load_reg != 0 || pc & 3 != 0
            || until <= cpu.cycles
            || (sr & SR_KUC != 0 && pc >= 0x80000000)
            || (sr & SR_IEC != 0 && sr & cpu.cop0[COP0_CAUSE] & SR_IM != 0) {
            return false;
        }
        if let Some(head)=self.idle_iop_head(cpu,ram) {
            Self::retire_idle(cpu,head,until);
            return true;
        }
        let addr=phys(pc);
        if cpu.in_delay || cpu.next_pc != pc.wrapping_add(4) || until <= cpu.cycles + 1
        {
            return false;
        }
        let slot = self.slot(pc);
        let e = &mut self.entries[slot];
        if e.hot < 32 {
            e.hot += 1;
            return false;
        }
        if e.hot == 255 {
            return false;
        }
        let len = ((4096 - (pc & 4095)) as usize).min(IOP_MAX * 4);
        let bytes = if addr < crate::iop_bus::IOP_RAM_WINDOW {
            let i = addr as usize & (crate::iop_bus::IOP_RAM_SIZE - 1);
            ram.get(i..i + len)
        } else if (ROM_BASE..=0x1fff_ffff).contains(&addr) {
            let i = (addr - ROM_BASE) as usize;
            rom.get(i..i + len)
        } else {
            None
        };
        let Some(bytes) = bytes else { return false };
        if e.block.is_none() {
            e.block = measured(&mut self.stats,&mut self.arena,pc, pc, bytes, Target::Iop).map(Box::new);
            if e.block.is_none() {
                e.hot = 255;
                return false;
            }
        }
        let block = e.block.as_deref_mut().unwrap();
        if !unchanged(bytes,&block.words) {
            *e = Entry::default();
            return false;
        }
        let budget = until - cpu.cycles;
        // Typical EE windows leave only a handful of IOP cycles. A hot
        // prefix can run until the next event without interpreting the
        // entire tail. Compilation excludes unpaired branches and loads.
        let block = if budget < (block.words.len()/4) as u64 {
            let index = budget as usize - 2;
            if block.prefixes.len() <= index {
                block.prefixes.resize_with(index+1,Prefix::default);
            }
            let p = &mut block.prefixes[index];
            if p.hits < 64 {
                p.hits += 1;
                if p.hits == 64 {
                    p.native = measured(&mut self.stats,&mut self.arena,pc,pc,&bytes[..budget as usize*4],Target::Iop).map(Box::new);
                }
            }
            let Some(short) = p.native.as_deref() else { return false };
            short
        } else { &*block };
        let count = (block.words.len()/4) as u64;
        let loops = if block.repeat {
            (budget / count).min(65535) as u32
        } else {
            1
        };
        // Preflight every RAM access before issuing any instruction.
        // Leave cache isolation, MMIO and address faults to the interpreter.
        let mut offsets = [std::mem::MaybeUninit::<u32>::uninit(); MAX];
        for (off, m) in offsets.iter_mut().zip(&block.access) {
            let va = cpu.gpr[m.base as usize].wrapping_add(m.offset);
            let pa = phys(va);
            if sr & SR_ISC != 0 || (sr & SR_KUC != 0 && va >= 0x80000000)
                || pa >= crate::iop_bus::IOP_RAM_WINDOW || pa & (m.size as u32 - 1) != 0 {
                return false;
            }
            let mask = crate::iop_bus::IOP_RAM_SIZE as u32 - 1;
            let off = off.write(pa & mask);
            if *off as usize + m.size as usize > ram.len()
                || (m.store && addr < crate::iop_bus::IOP_RAM_WINDOW
                    && *off >> 12 == (addr & mask) >> 12) {
                return false;
            }
        }
        type Code = unsafe extern "win64" fn(*mut u32, *mut u8, *const u32, u32, *mut u32) -> u64;
        let packed = unsafe {
            let Some(ptr) = self.arena.address(block.code.as_ref().unwrap()) else { return false };
            let call: Code = std::mem::transmute(ptr);
            call(cpu.gpr.as_mut_ptr(), ram.as_mut_ptr(), offsets.as_mut_ptr().cast(), loops, &mut cpu.load_val)
        };
        cpu.cop0[COP0_CAUSE] &= !CAUSE_IP2;
        cpu.cycles += (loops - (packed >> 32) as u32) as u64 * count;
        observe!(Block { unit: crate::observe::Unit::Iop, pc, next: packed as u32, issued: ((loops - (packed >> 32) as u32) as u64 * count) as u32 });
        cpu.jump_to(packed as u32);
        true
    }
}
/// COP2 instructions that wait for VU0's program to end: transfers with the
/// interlock bit and all macro operations.
fn waits_for_vu0(w: u32) -> bool { w >> 26 == 0x12 && (w & 1 != 0 || w >> 25 & 1 != 0) }
/// One of them.
const WAITS: u32 = 0x4A00_0000;

/// VCALLMS and VCALLMSR.
fn starts_vu0(w: u32) -> bool { w >> 25 == 0x25 && matches!(w & 63, 0x38 | 0x39) }
/// Instructions that meet VU0, apart from its macros.
fn meets(op: Op) -> bool {
    matches!(op, Op::Qmfc2 | Op::Qmtc2 | Op::Lqc2 | Op::Sqc2 | Op::Cfc2 | Op::Ctc2 | Op::Cop2)
}

fn likely(op: Op) -> bool {
    use Op::*;
    matches!(op, Bc1tl | Bc1fl | Beql | Bnel | Blezl | Bgtzl | Bltzl | Bgezl)
}
fn arithmetic(op: Op) -> bool {
    use Op::*;
    matches!(op, AddS | SubS | MulS | AddaS | SubaS | MulaS |
        MaddS | MsubS | MaddaS | MsubaS | MinS | MaxS | CvtWS | CvtSW | CF | CEq | CLt | CLe)
}

// The EE's exponent range and rounding differ from IEEE single precision.
// Share the VU's exact math while keeping the register file in the block.
unsafe extern "win64" fn scalar(fpr: *mut u32, acc: *mut u32, flags: *mut u32, raw: u32) {
    use aruanps2_ee::fcr;
    use aruanps2_vu::float;
    // SAFETY: the block receives all 32 lanes and distinct ACC/FCR pointers.
    unsafe {
        let a = *fpr.add(((raw >> 11) & 31) as usize);
        let b = *fpr.add(((raw >> 16) & 31) as usize);
        let d = fpr.add(((raw >> 6) & 31) as usize);
        let op = raw & 63;
        let result = match op {
            0 | 24 => float::add_no_sticky(a, b),
            1 | 25 => float::sub_no_sticky(a, b),
            2 | 26 => {
                let power_fs = a & 0x007f_ffff == 0 && a & 0x7f80_0000 != 0;
                float::mul(a, if power_fs && b & 0x007f_ffff == 0x007f_ffff { b & !1 } else { b })
            }
            28 | 30 | 29 | 31 => {
                let power_fs = a & 0x007f_ffff == 0 && a & 0x7f80_0000 != 0;
                let product = float::mul(a, if power_fs && b & 0x007f_ffff == 0x007f_ffff { b & !1 } else { b });
                let subtract = matches!(op, 29 | 31);
                let ea = (a >> 23) & 0xff;
                let eb = (b >> 23) & 0xff;
                if product.o && ea + eb > 400 {
                    float::FRes { v: if subtract { product.v ^ float::SIGN } else { product.v }, ..product }
                } else {
                    let sum = if subtract {
                        float::sub_no_sticky(*acc, product.v)
                    } else {
                        float::add_no_sticky(*acc, product.v)
                    };
                    float::FRes { v: sum.v, o: sum.o || product.o, u: sum.u || product.u }
                }
            }
            32 => { *d = float::itof(a, 0); return; }
            36 => { *d = float::ftoi(a, 0); return; }
            40 => { *d = float::max(a, b); return; }
            41 => { *d = float::min(a, b); return; }
            48 | 50 | 52 | 54 => {
                let key = |x: u32| {
                    let mag = (x & 0x7fff_ffff) as i32;
                    if float::is_zero(x) { 0 } else if x >> 31 != 0 { -mag } else { mag }
                };
                let (x, y) = (key(a), key(b));
                let yes = match op { 50 => x == y, 52 => x < y, 54 => x <= y, _ => false };
                *flags = (*flags & !fcr::C) | if yes { fcr::C } else { 0 };
                return;
            }
            _ => unreachable!(),
        };
        *flags &= !(fcr::O | fcr::U);
        if result.o { *flags |= fcr::O | fcr::SO; }
        if result.u { *flags |= fcr::U | fcr::SU; }
        if matches!(op, 24..=26 | 30 | 31) { *acc = result.v; } else { *d = result.v; }
    }
}

fn uses_fpu(op: Op) -> bool {
    use Op::*;
    arithmetic(op) || matches!(op, Bc1f | Bc1fl | Bc1t | Bc1tl | Lwc1 | Swc1 | Mfc1 | Mtc1 | MovS | AbsS | NegS)
}
fn branch(op: Op) -> bool {
    use Op::*;
    likely(op) || matches!(op, Bc1f | Bc1t | Beq | Bne | Blez | Bgtz | Bltz | Bgez | J | Jal | Jr | Jalr)
}
/// Unaligned transfers: merged into the aligned word or doubleword that
/// holds the address (native only with BMI2's register shifts).
fn unaligned(op: Op) -> bool {
    use Op::*;
    matches!(op, Ldl | Ldr | Sdl | Sdr | Lwl | Lwr | Swl | Swr)
}
fn memory(op: Op) -> Option<(u32, bool)> {
    use Op::*;
    Some(match op {
        Ldl | Ldr => (8, false),
        Sdl | Sdr => (8, true),
        Lwl | Lwr => (4, false),
        Swl | Swr => (4, true),
        Lb | Lbu => (1, false),
        Lh | Lhu => (2, false),
        Lw | Lwu | Lwc1 => (4, false),
        Ld => (8, false),
        Lq | Lqc2 => (16, false),
        Sb => (1, true),
        Sh => (2, true),
        Sw | Swc1 => (4, true),
        Sd => (8, true),
        Sq | Sqc2 => (16, true),
        _ => return None,
    })
}
fn packed(i: Inst) -> bool {
    use Op::*;
    let op = i.op;
    if op == Pmfhl { return i.sa == 3; }
    matches!(op, Pmulth | Pmaddh | Pmsubh | Por | Pand | Pxor | Pnor
        | Paddw | Psubw | Paddh | Psubh | Paddb | Psubb | Paddsh | Psubsh | Paddsb
        | Psubsb | Padduh | Psubuh | Paddub | Psubub | Pcgtw | Pcgth | Pcgtb | Pceqw
        | Pceqh | Pceqb | Pmaxh | Pminh | Pextlb | Pextlh | Pextlw | Pextub | Pextuh | Pextuw
        | Psllh | Psrlh | Psrah | Psllw | Psrlw | Psraw
        | Pcpyh | Pexeh | Prevh | Pexch | Pexew | Pexcw | Prot3w
        | Pcpyld | Pcpyud | Pinth | Pinteh | Ppacb | Ppach | Ppacw | Qfsrv) || (matches!(op, Pmaxw | Pminw) && std::is_x86_feature_detected!("sse4.1"))
}

fn trapping(op: Op) -> bool {
    use Op::*;
    matches!(op, Addi | Daddi | Add | Dadd | Sub | Dsub)
}

fn dest(i: Inst) -> Option<u8> {
    use Op::*;
    Some(match i.op {
        Sync | Pref | Lwc1 | Mtc1 | Lqc2 => 0,
        // Data cache maintenance can exchange a line with DMA. Let the
        // interpreter check access and notify the bus in program order.
        Cache if matches!(i.rt, 0x14 | 0x16 | 0x18 | 0x1a | 0x1c) => return None,
        Cache => 0,
        Mtsa | Mtsab | Mtsah => 0,
        Mfsa => i.rd,
        Plzcw if std::is_x86_feature_detected!("lzcnt") => i.rd,
        Mfc0 if stored_cop0(i.rd) => i.rt,
        Qmtc2 => 0,
        Qmfc2 => i.rt,
        // Only VU0's own registers, and none that only read VU1.
        Ctc2 if i.rd < 28 => 0,
        Cfc2 if !crate::bus::cfc2_observes_vu1(i.rd as u32) => i.rt,
        Cop2 if starts_vu0(i.raw) => 0,
        Mfc1 => i.rt,
        op if uses_fpu(op) => 0,
        _ if packed(i) => i.rd,
        Add | Dadd | Sub | Dsub => i.rd,
        Addi | Daddi => i.rt,
        Movz | Movn | Dsll | Dsrl | Dsra | Dsll32 | Dsrl32 | Dsra32
        | Sllv | Srlv | Srav | Dsllv | Dsrlv | Dsrav
        | Sll | Srl | Sra | Addu | Subu | Daddu | Dsubu | And | Or | Xor | Nor | Slt | Sltu => i.rd,
        Addiu | Daddiu | Andi | Ori | Xori | Lui | Slti | Sltiu => i.rt,
        Jal => 31,
        Jalr => i.rd,
        op if branch(op) => 0,
        op => {
            if memory(op)?.1 {
                0
            } else {
                i.rt
            }
        }
    })
}
/// RAM offset of the last byte of a span starting at `va` (RAM address
/// `pa`). One base register's accesses share a span, and a span can reach
/// across a page boundary (measured: 0x724 bytes in a movie player's state
/// update); it is served when the next page follows in RAM, which the
/// translation of its last byte shows. Longer spans and other memory: None.
#[inline]
fn span_end(cpu: &Ee, va: u32, pa: u32, m: &Access) -> Option<u32> {
    let last = (pa & RAM_MASK) + m.span as u32 - 1;
    if (va & 4095) + m.span as u32 <= 4096 {
        return Some(last);
    }
    if m.span > 4096 {
        return None;
    }
    let (end, spr) = cpu.native_address(va.wrapping_add(m.span as u32 - 1), m.store)?;
    (!spr && end < RAM_WINDOW_END && end & RAM_MASK == last).then_some(last)
}

/// An access past the data cache to a page where a line hides what is in
/// memory ([`crate::dcache`]). Only the interpreter tells the two apart.
#[inline]
pub(crate) fn under_cache(cpu: &Ee, b: &Bus, va: u32, pa: u32, span: u32) -> bool {
    let apart = b.dcache.apart();
    if apart.is_empty() || pa >= RAM_WINDOW_END { return false; }
    [0, span - 1].into_iter().any(|k| cpu.past_cache(va.wrapping_add(k))
        && apart.contains(&((pa.wrapping_add(k) & RAM_MASK) >> 12)))
}

#[derive(Clone, Copy)]
enum Target { Ee, Plain, Prefix, Iop }

/// `pa` is the physical address of `pc`.
fn measured(stats: &mut Option<Stats>, arena: &mut Arena, pc: u32, pa: u32, bytes: &[u8], target: Target) -> Option<Block> {
    let Some(s) = stats else { return compile_path(arena,pc,[pa;2],bytes,target,None) };
    let start = std::time::Instant::now();
    let result = compile_path(arena,pc,[pa;2],bytes,target,None);
    s.elapsed += start.elapsed();
    s.compiled += result.is_some() as u64;
    result
}
fn call_target<'a>(cpu:&Ee, b:&'a Bus, target:u32) -> Option<(u32,&'a [u8])> {
    let (a,false) = cpu.native_address(target,false)? else {return None};
    let n = ((4096 - (target & 4095)) as usize).min(MAX * 4);
    let bytes = if a < RAM_WINDOW_END {
        let i = (a & RAM_MASK) as usize;
        b.ram.get(i..i+n)?
    } else {
        let i = a.checked_sub(ROM_BASE)? as usize;
        b.rom.get(i..i+n)?
    };
    Some((a,bytes))
}

// Compile at most one call across a delay slot. Use the same entry
// register analysis for operands on both sides. A slow or dependent
// load still ends the trace, and a short budget uses a caller prefix.
fn join_call(arena:&mut Arena,cpu:&Ee,b:&Bus,pc:u32,pa:u32,head:&Block)->Option<Block> {
    let n = head.words.len()/4;
    if !head.scalar || n<2 || n+2>MAX { return None; }
    let br=decode(u32::from_le_bytes(head.words[n*4-8..n*4-4].try_into().ok()?));
    if !matches!(br.op,Op::Jal|Op::J) {return None;}
    let target=(pc.wrapping_add(n as u32*4-4)&0xf0000000)|(br.imm<<2);
    if target & 0xffff_e000 == 0x8000_0000 || target == pc {return None;}
    let (other,bytes)=call_target(cpu,b,target)?;
    let mut source=head.words.clone();
    source.extend_from_slice(&bytes[..bytes.len().min((MAX-n)*4)]);
    let joined=compile_path(arena,pc,[pa,other],&source,Target::Ee,Some((n,target)))?;
    (joined.scalar && joined.words.len()>=head.words.len()+8).then_some(joined)
}

#[cold]
fn compile_path(arena: &mut Arena, pc:u32, at:[u32;2], bytes:&[u8], target:Target,
                continuation:Option<(usize,u32)>) -> Option<Block> {
    let iop = matches!(target, Target::Iop);
    timed!(if iop {crate::observe::Activity::CompileIop} else {crate::observe::Activity::CompileEe});
    let place = at.map(|pa| pa & !4095);
    // Short prefixes are called through their parent only. No cache
    // entry can jump to them, so omit the second guarded body.
    let link = matches!(target, Target::Ee | Target::Plain);
    let batching = matches!(target, Target::Ee) && continuation.is_none();
    let mut batches: Vec<Batch> = Vec::new();
    let mut timed=None;
    let mut ops: Vec<Inst> = Vec::new();
    let mut access = Vec::new();
    // Express each known address as an entry GPR plus a wrapping offset.
    // This lets stack adjustments and pointer bumps stay in the block.
    let mut bases: [Option<(usize, u32)>;32] = std::array::from_fn(|r| Some((r, 0)));
    let mut written = 0u32;
    let mut has_branch = false;
    let mut after_store = false;
    let mut exits = 0u64;
    // The block ended at an access whose base was produced inside it.
    // The block ends in a branch-likely over a BREAK (a check for zero
    // before a division): only the way around it runs here.
    let mut check = None;
    // The branch's delay slot is a VU0 macro: it runs like a trailing one,
    // and the branch's target follows it.
    let mut slot_macro = false;
    for chunk in bytes.chunks_exact(4) {
        let i = decode(u32::from_le_bytes(chunk.try_into().ok()?));
        let started = ops.iter().any(|o| o.op == Op::Cop2);
        if batching && timed.is_none() && exits == 0 && !started && !ops.iter().any(|o| trapping(o.op))
            && !(has_branch && likely(ops.last()?.op)) && let Some([reads, writes]) = crate::vujit::macro_use(i.raw)
        {
            let n = ops.len();
            if batches.last().is_none_or(|b| b.stop != usize::MAX) {
                batches.push(Batch { first: n, stop: usize::MAX, reads: 0, writes: 0, raw: Vec::new(), own: 0, run: Box::default() });
            }
            let b = batches.last_mut()?;
            b.raw.resize(n - b.first, VNOP);
            b.raw.push(i.raw);
            b.own |= 1 << (n - b.first);
            b.reads |= reads;
            b.writes |= writes;
            ops.push(decode(0));
            if has_branch { break; }
            continue;
        }
        if !iop && has_branch && batches.is_empty() && timed.is_none() && exits == 0 && continuation.is_none()
            && !likely(ops.last()?.op) && !ops.iter().any(|o| trapping(o.op) || o.op == Op::Cop2)
            && aruanps2_vu::decode_macro(i.raw).is_some() {
            slot_macro = true;
            ops.push(decode(0));
            break;
        }
        if !iop && !has_branch && likely(i.op) && matches!(timed, Some((_, Timed::HiLo {..}))) { break; }
        if !iop && !has_branch && batches.is_empty() && timed.is_none() && likely(i.op) && ops.len() + 2 <= MAX
            && let Some(w) = bytes.get((ops.len()+1)*4..).and_then(|b| b.first_chunk())
            && decode(u32::from_le_bytes(*w)).op == Op::Break
            && continuation.is_none_or(|(n,_)| ops.len() >= n || ops.len()+2 < n) {
            check = Some(ops.len());
            ops.push(i);
            ops.push(decode(u32::from_le_bytes(*w)));
            has_branch = true;
            break;
        }
        // A timed instruction must issue unconditionally. Keep a single
        // reservation per block and never speculate past a trapping op.
        let special = match i.op {
            Op::Cfc2 if crate::bus::cfc2_observes_vu1(i.rd as u32) => Some(Timed::Cop2(i.rd)),
            Op::DivS|Op::SqrtS|Op::RsqrtS => Some(Timed::Divider(i.raw)),
            Op::Mfc0 if i.rd as usize!=aruanps2_ee::reg::RANDOM && (iop || !stored_cop0(i.rd)) =>
                Some(Timed::Cop0{rd:i.rd as usize,word:i.raw}),
            Op::Mthi | Op::Mthi1 | Op::Mtlo | Op::Mtlo1 => Some(Timed::HiLo {
                pipe: matches!(i.op, Op::Mthi1 | Op::Mtlo1) as usize,
                latency: 0,
                move_to: true,
            }),
            Op::Mult|Op::Multu|Op::Mult1|Op::Multu1|Op::Mfhi|Op::Mfhi1|Op::Mflo|Op::Mflo1 =>
                Some(Timed::HiLo {
                    move_to: false,
                    pipe:matches!(i.op,Op::Mult1|Op::Multu1|Op::Mfhi1|Op::Mflo1) as usize,
                    latency: if matches!(i.op, Op::Mult|Op::Multu|Op::Mult1|Op::Multu1) {
                        aruanps2_ee::MULT_LATENCY
                    } else { 0 },
                }),
            Op::Madd|Op::Maddu|Op::Madd1|Op::Maddu1 => Some(Timed::HiLo {
                move_to: false,
                pipe: matches!(i.op, Op::Madd1|Op::Maddu1) as usize,
                latency: aruanps2_ee::MULT_LATENCY,
            }),
            Op::Div|Op::Divu|Op::Div1|Op::Divu1 => Some(Timed::HiLo {
                move_to: false,
                pipe: matches!(i.op, Op::Div1|Op::Divu1) as usize,
                latency: aruanps2_ee::DIV_LATENCY,
            }),
            _=>None,
        };
        // The clock of a program's start is its place in the block, and what
        // is read once at the block's entry may change with it.
        if started && special.is_some_and(|t| !matches!(t, Timed::Divider(_)))
            || i.op == Op::Cop2 && timed.is_some() { break; }
        // Macros can move the clock, and must not be due when a block ends
        // early.
        if !batches.is_empty() && (special.is_some() || trapping(i.op)) { break; }
        let d = if let Some(t)=special {
            if iop || has_branch || exits != 0 || timed.is_some()
                || ops.iter().any(|o|trapping(o.op)) {break;}
            timed=Some((ops.len() as u32,t));
            match i.op {
                Op::Mfc0 | Op::Cfc2 => i.rt,
                Op::DivS|Op::SqrtS|Op::RsqrtS => 0,
                Op::Div|Op::Divu|Op::Div1|Op::Divu1 => 0,
                Op::Mthi | Op::Mthi1 | Op::Mtlo | Op::Mtlo1 => 0,
                _ => i.rd,
            }
        } else if let Some(d)=dest(i) {d} else {break};
        // The fallthrough can use guarded RAM. A failed guard retries
        // from the head with no guest effects. Never speculate MMIO.
        if exits != 0 && (uses_fpu(i.op) ||
            meets(i.op) && memory(i.op).is_none() || trapping(i.op)) { break; }
        // Only admit an IOP load with an exception-free, non-branch delay
        // instruction. Both execute in the same validated block. No load
        // may be pending at either end of a block.
        if iop && matches!(i.op, Op::Lb | Op::Lbu | Op::Lh | Op::Lhu | Op::Lw) {
            if has_branch { break; }
            let pos = (ops.len() + 1) * 4;
            let Some(word) = bytes.get(pos..pos+4) else { break };
            let next = decode(u32::from_le_bytes(word.try_into().ok()?));
            // Consecutive independent transfers share a single RAM
            // preflight. Delay reads never see an early result: a transfer
            // consuming the pending register stays on the precise path.
            let independent = matches!(next.op, Op::Lb | Op::Lbu | Op::Lh | Op::Lhu |
                Op::Lw | Op::Sw | Op::Sh | Op::Sb)
                && next.rs != i.rt && next.rt != i.rt;
            if !independent && !matches!(next.op,
                Op::Addu | Op::Subu | Op::Addiu | Op::And | Op::Or | Op::Xor | Op::Nor |
                Op::Sll | Op::Srl | Op::Sra | Op::Andi | Op::Ori | Op::Xori | Op::Lui) {
                break;
            }
            after_store = false;
        }
        if iop && (i.op == Op::Jalr || packed(i) || trapping(i.op) || unaligned(i.op)
            || matches!(i.op, Op::Lwu | Op::Ld | Op::Lq | Op::Sd | Op::Sq | Op::Lqc2 | Op::Sqc2)
            || likely(i.op) || uses_fpu(i.op) || matches!(i.op,
            Op::Qmtc2 | Op::Qmfc2 | Op::Ctc2 | Op::Cfc2 | Op::Cop2 | Op::Cache | Op::Mtsa | Op::Mtsab | Op::Mtsah | Op::Mfsa | Op::Plzcw |
            Op::Daddu | Op::Dsubu | Op::Daddiu | Op::Movz | Op::Movn | Op::Sync | Op::Pref
            | Op::Dsll | Op::Dsrl | Op::Dsra | Op::Dsll32 | Op::Dsrl32 | Op::Dsra32
            | Op::Dsllv | Op::Dsrlv | Op::Dsrav)) {
            break;
        }
        // BEQ and BNE have no link-register side effect. On overflow
        // in their delay slot we can retry the pair from the branch.
        // The same goes for a transfer VU0 is not ready for, unless the
        // branch reads what it wrote.
        if has_branch && (branch(i.op) || (trapping(i.op)
            && !matches!(ops.last()?.op, Op::Beq | Op::Bne))
            || meets(i.op) && ops.last()?.op == Op::Jalr) {
            break;
        }
        // Stores cannot alias this code page. Keep the arithmetic and
        // return branch of a store sequence together, but stop at padding.
        // A NOP right before a branch is a compiler's load delay, not
        // padding: a spin counter kept on the stack must stay one loop.
        if after_store && !has_branch && i.raw == 0 && (iop
            || !bytes.get((ops.len() + 1) * 4..).and_then(|b| b.first_chunk())
                .is_some_and(|w| branch(decode(u32::from_le_bytes(*w)).op))) {
            break;
        }
        let mut store = false;
        if let Some((size, w)) = memory(i.op) {
            let wide = unaligned(i.op);
            if wide && !std::is_x86_feature_detected!("bmi2") { break; }
            // Fold a constant high half into the preflight address. The
            // actual LUI still executes, even if the load uses the same GPR.
            let Some((base, delta)) = bases[i.rs as usize] else { break };
            let offset = delta.wrapping_add(i.imm);
            access.push(Access {
                base: base as u8,
                offset: if wide { offset.wrapping_sub(size - 1) } else { offset },
                size: if wide { 1 } else { size as u8 },
                span: if wide { size as u16 * 2 - 1 } else { size as u16 },
                step: 0,
                store: w,
                at: ops.len() as u8,
                unaligned: wide,
            });
            store = w;
        }
        if d != 0 {
            bases[d as usize] = match i.op {
                Op::Lui => Some((0, i.imm << 16)),
                Op::Addiu | Op::Daddiu | Op::Addi | Op::Daddi =>
                    bases[i.rs as usize].map(|(r,v)| (r,v.wrapping_add(i.imm))),
                Op::Addu | Op::Daddu | Op::Or if i.rt == 0 => bases[i.rs as usize],
                Op::Addu | Op::Daddu | Op::Or if i.rs == 0 => bases[i.rt as usize],
                Op::Ori if matches!(bases[i.rs as usize], Some((0,_))) =>
                    bases[i.rs as usize].map(|(_,v)| (0,v | (i.imm & 65535))),
                _ => None,
            };
            written |= 1 << d
        }
        if let Some(b) = batches.last_mut() && b.stop == usize::MAX && b.before(&i) { b.stop = ops.len(); }
        ops.push(i);
        if matches!(special, Some(Timed::Divider(_))) { break; }
        after_store |= store;
        if let Some((n,_)) = continuation {
            if n == ops.len() {
                if !has_branch || !matches!(ops[n-2].op,Op::Jal|Op::J) { return None; }
                has_branch = false;
                after_store = false;
                continue;
            }
        }
        // Link either direction's fallthrough. Keep backedges to the
        // entry for the polling-loop emitter. A callee uses its own PC
        // and ends at the next branch, with no internal side exits.
        if has_branch && !iop && batches.is_empty() && timed.is_none() && continuation.is_none_or(|(n,_)| ops.len()<n) && exits.count_ones() < 4 && ops.len() + 2 <= MAX && pc & 0xffff_e000 != 0x8000_0000 {
            let br = ops[ops.len()-2];
            if matches!(br.op, Op::Beq | Op::Bne | Op::Blez | Op::Bgtz | Op::Bltz | Op::Bgez)
                && br.imm != 0 && br.imm.wrapping_add(ops.len() as u32-1) != 0 && !(br.op == Op::Beq && br.rs == br.rt)
                && bytes.len() >= (ops.len()+2)*4 {
                exits |= 1 << ops.len();
                has_branch = false;
                continue;
            }
        }
        if has_branch || (after_store && ops.len() >= 24 && !branch(i.op)) {
            break;
        }
        has_branch = branch(i.op);
    }
    // If the final transfer could not be admitted, back up to a
    // complete instruction group with no pending load at its boundary.
    if iop {
        while ops.last().is_some_and(|i| matches!(i.op,
            Op::Lb | Op::Lbu | Op::Lh | Op::Lhu | Op::Lw)) {
            ops.pop();
            access.pop();
        }
    }
    if ops.last().is_some_and(|i| branch(i.op)) {
        ops.pop();
        has_branch = false
    }
    if exits & (1 << ops.len()) != 0 {
        exits &= !(1 << ops.len());
        has_branch = true;
    }
    let mut slack = 0;
    for b in &mut batches { slack += b.close(arena)?; }
    // Too much for one budget check.
    if slack > 128 { return compile_path(arena, pc, at, bytes, Target::Plain, continuation); }
    let mut upper = Macros::default();
    let mut upper_raw = Vec::new();
    if slot_macro {
        let raw = u32::from_le_bytes(*bytes[(ops.len()-1)*4..].first_chunk()?);
        upper.ops.push(aruanps2_vu::decode_macro(raw)?);
        upper_raw.push(raw);
    }
    if !iop && exits == 0 && !has_branch && !matches!(timed, Some((_, Timed::Divider(_) | Timed::HiLo {..})))
        && !ops.iter().any(|i| trapping(i.op)) {
        for word in bytes[ops.len()*4..].chunks_exact(4) {
            let raw = u32::from_le_bytes(word.try_into().ok()?);
            let Some(op) = aruanps2_vu::decode_macro(raw) else { break };
            upper.ops.push(op);
            upper_raw.push(raw);
        }
    }
    // A dependent address can be produced by arithmetic as well as a
    // pointer load. Let the producer chain to the next block, where the
    // completed address can pass its own translation and bounds checks.
    let single = !iop && ops.len() == 1;
    if ops.len() < 2 && timed.is_none() && upper.is_empty() && !single {
        return None;
    }
    upper.native = arena.macros.compile(&upper_raw);
    let upper = Box::new(upper);
    let macros = (!upper.is_empty()).then_some(&*upper);
    // Words behind the scalar part, and what that part issues.
    let behind = if slot_macro { 0 } else { upper.len() };
    let issues = ops.len() - slot_macro as usize;
    if ops.is_empty() {
        let code = if link && let Some(run) = macros {
            let mut a = VecAssembler::<X64Relocation>::new(0);
            let next = pc.wrapping_add(4 * upper.len() as u32);
            chain::Link { pc,at:place,successor:Some((next,next)),macros:Some(run),..Default::default() }
                .emit(&mut a).and_then(|at| {
                    #[cfg(feature = "observe")]
                    let len = a.offset().0;
                    let mut code = arena.install(a.finalize().ok()?)?;
                    observe!(Code { unit: crate::observe::Unit::Ee, pc: Some(pc), host: arena.address(&code)? as usize, len });
                    code.link = arena.address(&code)?.wrapping_add(at) as usize;
                    Some(code)
                })
        } else { None };
        return Some(Block {
            continuation: None,
            place,
            scalar:false,
            timed:None,
            prefixes: Vec::new(),
            alone: None,
            starts: false,
            within: false,
            batches,
            slack: 0,
            cuts: (0, 0),
            device: false,
            vu: true,
            fpu: false,
            cop0: false,
            fpu_first: [u8::MAX; 32],
            code,
            words: bytes[..upper.len() * 4].to_vec(),
            upper,
            slot_macro: false,
            access,
            repeat: false,
            linked:false,
            loop_base: None,
            stream: false,
        });
    }
    // A branch delay slot may reload the high half of the polling
    // address. Reuse the preflight address only if it is already equal
    // on entry. The first iteration can still take a different address.
    let loop_base = if !iop && has_branch && access.len() == 1 {
        ops.last().filter(|i| i.op == Op::Lui && i.rt != 0
            && i.rt == access[0].base)
            .map(|i| (i.rt as usize, i.imm << 16))
    } else { None };
    // Only a back edge to this exact PC can use the native loop
    // counter. Avoid budget division and a redundant target comparison
    // for returns, forward branches and calls to other functions.
    let backedge = continuation.is_none() && has_branch && check.is_none() && !slot_macro && {
        let br=ops[ops.len()-2];
        let base=pc.wrapping_add((ops.len() as u32-1)*4);
        match br.op {
            Op::Jr | Op::Jalr => false,
            Op::J | Op::Jal => ((base & 0xf0000000) | (br.imm<<2)) == pc,
            _ => base.wrapping_add(br.imm<<2)==pc,
        }
    };
    // Every iteration sees the preceding stores through the same validated
    // addresses. Internal exits return the remaining iteration count plus
    // their prefix length, so they can end a loop without another dispatch.
    // A pure Count loop can use the native iteration budget. Each
    // completed trip costs exactly its instruction count. Compare and
    // the kernel's next event already bound the number of whole trips.
    let count_loop = matches!(timed, Some((_, Timed::Cop0 {rd: aruanps2_ee::reg::COUNT,..})))
        && exits == 0 && access.is_empty() && ops.iter().all(|i|
            !trapping(i.op) && !uses_fpu(i.op) && !likely(i.op)
            && !meets(i.op));
    // Within one service slice a CFC2-only poll sees one stable
    // value. Every branch and delay slot still executes on each trip.
    let vu_poll = matches!(timed, Some((_, Timed::Cop2(_)))) && exits == 0
        && access.is_empty() && !ops.iter().any(|i| uses_fpu(i.op) || likely(i.op)
            || meets(i.op) && i.op != Op::Cfc2);
    let starts = ops.iter().any(|i| i.op == Op::Cop2);
    let batched = !batches.is_empty();
    let repeat = (timed.is_none() || count_loop || vu_poll) && backedge && !starts && !batched && access.iter().all(|m|
        (!m.store || !iop) && (written & (1 << m.base) == 0 || loop_base.is_some()));
    // Map each memory instruction to a checked range. A stack spill can
    // share one translation even if unrelated loads occur between stores.
    // Each entry holds the pointer-table byte offset and the byte
    // displacement within that span, in original instruction order.
    let mut displacements = [(0i32,0i32); MAX];
    if !iop && access.len() > 1 {
        let mut spans: Vec<Access> = Vec::with_capacity(access.len());
        let operands = access.len();
        for (n,m) in access.drain(..).enumerate() {
            let at = m.offset as i32;
            if let Some((j,range)) = spans.iter_mut().enumerate().find(|(_,r)| {
                let base = r.offset as i32;
                let end = base as i64 + r.span as i64;
                r.base == m.base && r.size == m.size && !r.unaligned && !m.unaligned
                    && (r.offset ^ m.offset) & (m.size as u32 - 1) == 0
                    && end.max(at as i64 + m.size as i64) - (at.min(base) as i64) <= 4096
            }) {
                let old = range.offset as i32;
                let lo = old.min(at);
                range.span = ((old-lo) as u16 + range.span).max((at-lo) as u16 + m.size as u16);
                range.offset = lo as u32;
                range.store |= m.store;
                range.at = range.at.min(m.at);
                displacements[n] = (j as i32*8,at);
            } else {
                displacements[n] = (spans.len() as i32*8,at);
                spans.push(m);
            }
        }
        for (index,at) in &mut displacements[..operands] {
            *at = at.wrapping_sub(spans[*index as usize/8].offset as i32);
        }
        access = spans;
    }
    // A backedge can advance several independent streams. Require an
    // affine, alignment-preserving update for *every* data base, even
    // when several operands share the same register. Internal branches
    // may leave early, but only a full iteration updates the host bases.
    let stream = !iop && !repeat && backedge && timed.is_none() && !starts && !batched
        && !access.is_empty() && !ops.iter().any(|i| likely(i.op) || trapping(i.op) || unaligned(i.op))
        && access.iter_mut().all(|m| {
            let Some((r,delta)) = bases[m.base as usize] else { return false };
            if r != m.base as usize || delta & (m.size as u32-1) != 0
                || (delta as i32).unsigned_abs() >= 4096 { return false; }
            m.step = delta as i16;
            true
        });
    // A register-only loop with no writes cannot change its condition.
    // Once taken back to the start, consume whole iterations up to the
    // scheduler deadline. Annulled slots still leave via the annul path.
    // RAM polling is also stable when each changed input is overwritten
    // before use. RAM, scratchpad and device clocks stay fixed in a slice.
    let mut defined = 1u32;
    let inert = (timed.is_none() || vu_poll) && exits == 0 && !access.iter().any(|m| m.store) && repeat && ops.iter().all(|i| {
        if uses_fpu(i.op) || trapping(i.op) || packed(*i)
            || matches!(i.op, Op::Qmtc2 | Op::Qmfc2 | Op::Lqc2 | Op::Ctc2 | Op::Movz | Op::Movn)
            || unaligned(i.op) {
            return false;
        }
        // CFC2 consumes only the sampled control word. Repeated reads
        // in this slice redefine rt before a mask or branch uses it.
        if i.op == Op::Cfc2 {
            defined |= 1u32 << i.rt;
            return true;
        }
        let mut reads = 1u32 << i.rs;
        if memory(i.op).is_none() && i.op != Op::Lui {
            reads |= 1u32 << i.rt;
        }
        // A load only reads the low 32 bits of its base register.
        if memory(i.op).is_some() && loop_base.is_some() { reads = 0; }
        let stable = reads & written & !defined == 0;
        defined |= 1u32 << dest(*i).unwrap();
        stable
    });
    let scalar_block = !iop && timed.is_none() && upper.is_empty() && !repeat && !stream
            && !batched && !ops.iter().any(|i| meets(i.op));
    // Instructions that go to VU0 at their own clock.
    let transfer = |n: usize| meets(ops[n].op) && !matches!(timed, Some((at, Timed::Cop2(_))) if at as usize == n);
    let vector = batched || (0..ops.len()).any(transfer);
    let within = batched || (0..ops.len()).any(|n| transfer(n) && matches!(ops[n].op, Op::Cfc2 | Op::Ctc2 | Op::Cop2));
    // Loops and the wait for a multiplier have no such clock, a macro in a
    // delay slot cannot wait, and VPU-STAT was read at the block's entry.
    let alone = slot_macro || batched || matches!(timed, Some((_, Timed::Cop2(_))))
        || vector && (repeat || stream || matches!(timed, Some((_, Timed::HiLo {..}))));
    let fpu = ops.iter().any(|i|uses_fpu(i.op));
    let cop0 = ops.iter().any(|i| matches!(i.op, Op::Cache | Op::Mfc0));
    // Stable memory addresses can be guarded once for all iterations.
    // Exits with partial issue or a likely delay slot still use the
    // standalone path so their fractional trip can be retired precisely.
    let whole = exits == 0 && !ops.iter().any(|i| trapping(i.op) || likely(i.op));
    // Any other loop chains one trip at a time: a trip that leaves early
    // returns its prefix like a straight block, and a full trip jumps to
    // its own entry again under the same budget.
    let trips = repeat && (inert || whole);
    // A reservation is safe after the operand guards only when every
    // path issues the timed instruction and retires the whole block.
    let hilo = match timed {
        Some((at,Timed::HiLo {pipe, latency, move_to})) if whole && upper.is_empty() =>
            Some((at,pipe,latency,move_to)),
        _ => None,
    };
    // The same holds for a divide, which always ends its block.
    let divider = match timed {
        Some((_,Timed::Divider(word))) if whole => Some(word),
        _ => None,
    };
    // Mirror the operand checks of fpu_issue, including fd and
    // unused fields. Only the first use can incur a pending wait.
    let mut fpu_first = [u8::MAX; 32];
    for (n, i) in ops.iter().enumerate().rev() {
        match i.op {
            Op::Swc1 => fpu_first[i.rt as usize] = n as u8,
            Op::Mfc1 => fpu_first[i.rd as usize] = n as u8,
            op if arithmetic(op) || matches!(op, Op::MovS | Op::AbsS | Op::NegS) => {
                for r in [i.rd, i.rt, i.sa] { fpu_first[r as usize] = n as u8; }
            }
            _ => {}
        }
    }
    let fpu = fpu || matches!(timed, Some((_, Timed::Divider(_))));
    let uses = (fpu && whole && !repeat && hilo.is_none() && !starts && !batched)
        .then_some((&fpu_first, (ops.len() + behind) as u32));
    let pc_at = |n:usize| match continuation {
        Some((split,to)) if n >= split => to.wrapping_add((n-split) as u32 * 4),
        _ => pc.wrapping_add(n as u32 * 4),
    };
    let cop2 = match timed {
        Some((_, Timed::Cop2(rd))) if !repeat && !inert => Some(rd as u32),
        _ => None,
    };
    let linked = if link && (timed.is_none() || hilo.is_some() || divider.is_some() || cop2.is_some()) && !stream {
        let successor = if !has_branch {
            let next = pc_at(ops.len() + behind);
            Some((next, next))
        } else {
            let br = ops[ops.len()-2];
            let delay = pc_at(ops.len()-2).wrapping_add(4);
            match br.op {
                Op::Jr | Op::Jalr => None,
                Op::J | Op::Jal => {
                    let target = (delay & 0xf000_0000) | (br.imm << 2);
                    Some((target, target))
                }
                _ => Some((delay.wrapping_add(br.imm << 2), delay.wrapping_add(4))),
            }
        };
        // Only scalar paths with stable reads and no side effects outside
        // the GPR bank can participate in a linked polling cycle.
        let read_only = scalar_block && check.is_none() && !fpu && !cop0 && !access.iter().any(|m| m.store)
            && !ops.iter().any(|i| packed(*i) || trapping(i.op)
                || matches!(i.op, Op::Mfsa | Op::Mtsa | Op::Mtsab | Op::Mtsah));
        Some(chain::Link { pc,at:place,slot_macro,count:issues as i32,access:&access,split:continuation,successor,
            partial:exits!=0 || check.is_some() || ops.iter().any(|i|trapping(i.op)),likely:ops.iter().any(|i|likely(i.op)),
            fpu,cop0,vector,alone,starts,within,slack:slack as i32,inert,repeat:trips && !inert,loop_base:loop_base.filter(|_| trips),
            macros,hilo,read_only,uses,divider,cop2 })
    } else {None};
    let mut a = VecAssembler::<X64Relocation>::new(0);
    let annul = a.new_dynamic_label();
    // The linked form of a scalar block without early exits is one straight
    // line: its guards, the body, its way on. The body then runs with a trip
    // count of zero, which a standalone call never asks for. Everything else
    // calls the body.
    let tail_link = link && timed.is_none() && upper.is_empty() && !repeat && !stream && !batched
        && exits == 0 && ops.iter().all(|i| !trapping(i.op) && !likely(i.op)
            && !meets(i.op));
    let mut entry = None;
    let guards = linked.filter(|_| tail_link).and_then(|l| {
        let at = a.offset().0;
        let guards = l.guards(&mut a)?;
        entry = Some(at);
        dynasm!(a; .arch x64; xor edx,edx; xor r9d,r9d);
        Some(guards)
    });
    let start = a.offset().0;
    let mut slot = 0i32;
    // RAX retains the last scalar write-through result until an emitter
    // consumes it. Every exit still has a fully materialized register file.
    let mut delayed = None;
    let mut dependent_load = false;
    let mut cached = None;
    let mut allocated_until = 0;
    let mut fp = fpu::Fpu::default();
    // Transfers that find VU0 at work: the way there and back, and out.
    let mut met = Vec::new();
    let ask = a.new_dynamic_label();
    let give = a.new_dynamic_label();
    macro_rules! hand_over {
        ($b:expr) => {{
            let b: &Batch = $b;
            dynasm!(a;mov eax,b.first as i32;mov r11,QWORD std::ptr::from_ref(&*b.run) as i64;call =>give);
        }};
    }
    if stream && exits == 0 && std::is_x86_feature_detected!("avx2") {
        stream::copy_pairs(&mut a, &ops, &access);
    }
    dynasm!(a; .arch x64; start:);
    // Collapse ADDIU counter,-1 / BNE counter,zero / NOP. R9 holds
    // complete iterations before the nearest device or timer event.
    // A zero input wraps to -1, so it cannot exit in this slice.
    if !iop && repeat && ops.len()==3 && ops[0].op==Op::Addiu
        && ops[0].rs!=0 && ops[0].rs==ops[0].rt && ops[0].imm==u32::MAX
        && ops[1].op==Op::Bne && ops[1].rs==ops[0].rt && ops[1].rt==0
        && ops[2].raw==0 {
        let reg=16*ops[0].rt as i32;
        let exit=pc.wrapping_add(12) as i32;
        dynasm!(a; mov eax,[rcx+reg]; mov edx,r9d; cmp eax,edx; cmovb edx,eax
            ; test eax,eax; cmovz edx,r9d; sub r9d,edx; sub eax,edx
            ; movsxd rax,eax; mov [rcx+reg],rax; mov eax,pc as i32
            ; mov edx,exit; cmovz eax,edx; shl r9,32; or rax,r9; ret);
    }
    if exits != 0 {
        allocated_until = alloc::linked(&mut a, pc, &ops, exits, access.len() == 1,
                                        &mut slot, &displacements);
    } else if let Some((split,_))=continuation {
        allocated_until=alloc::transfer(&mut a,pc,&ops,split,access.len()==1,
                                         &mut slot,&displacements);
    }
    #[cfg(feature = "observe")]
    let mut marks = vec![(start, 0)];
    for (n, i) in ops.iter().enumerate() {
        use Op::*;
        if let Some(b) = batches.iter().find(|b| b.stop == n) {
            hand_over!(b);
            cached = None;
        }
        if n < allocated_until { continue; }
        #[cfg(feature = "observe")]
        if n != 0 { marks.push((a.offset().0, n)); }
        if let Some((at,reg)) = delayed {
            if n == at {
                dynasm!(a;movd DWORD [rcx+reg],xmm2);
                delayed = None;
            }
        }
        if n != allocated_until && exits & (1 << n) != 0 {
            let next = pc.wrapping_add(n as u32 * 4) as i32;
            // Exit before the successor if the branch was taken. Keep the
            // delay slot and account only the instructions actually issued.
            let prefix = ((n as i32 + 1) << 16) | 0x4000_0000;
            dynasm!(a;cmp r10d,next;je >linked;or r9d,prefix;shl r9,32
                ;mov eax,r10d;or rax,r9;ret;linked:);
        }
        if !iop && (n==0 || !branch(ops[n-1].op)) {
            let count = alloc::emit(&mut a,&ops[n..],access.len()==1,&mut slot,&displacements);
            if count != 0 {
                allocated_until = n+count;
                cached = None;
                continue;
            }
        }
        // A no-op still retires, but does not clobber the forwarded value.
        if i.raw == 0 { continue; }
        let previous = cached.take();
        if transfer(n) && (!alone || matches!(i.op, Cfc2 | Ctc2 | Cop2) || ops[..n].iter().any(|i| i.op == Cop2)) {
            let (slow, back, held) = (a.new_dynamic_label(), a.new_dynamic_label(), a.new_dynamic_label());
            if matches!(i.op, Cfc2 | Ctc2 | Cop2) {
                dynasm!(a;mov eax,n as i32;mov r11d,i.raw as i32;call =>ask;jz =>held);
                met.push((None, held, n));
                continue;
            }
            dynasm!(a;mov r11,[rsp+40];cmp BYTE [r11+RUNNING],0;jne =>slow;=>back);
            met.push((Some((slow, back)), held, n));
        }
        let stride = if iop { 4 } else { 16 };
        let s = i.rs as i32 * stride;
        let t = i.rt as i32 * stride;
        if check.is_some_and(|c| n == c + 1) { continue; }
        if let Some((at,special))=timed && at==n as u32 {
            let dst=i.rd as i32*16;
            match special {
                Timed::Divider(_) => {}
                Timed::Cop0{..} | Timed::Cop2(_) => {
                    if t!=0 {dynasm!(a; movsxd rax,DWORD [rsp+48]; mov [rcx+t],rax);}
                }
                Timed::HiLo { pipe, latency, move_to } => {
                    let off = pipe as i32 * 8;
                    if move_to {
                        let reg = if matches!(i.op, Mthi | Mthi1) { HI } else { LO };
                        dynasm!(a; mov rax,[rcx+s]; mov [rcx+reg+off],rax);
                        continue;
                    }
                    if matches!(i.op, Div|Div1|Divu|Divu1) {
                        // x86 faults on zero and signed MIN / -1. The EE
                        // defines quotient and remainder for both cases.
                        dynasm!(a; mov eax,[rcx+s]; mov r11d,[rcx+t]
                            ; test r11d,r11d; jnz >nonzero; mov edx,eax; mov eax,-1);
                        if matches!(i.op, Div|Div1) {
                            dynasm!(a; test edx,edx; jns >store_div; mov eax,1);
                        }
                        dynasm!(a; jmp >store_div; nonzero:);
                        if matches!(i.op, Div|Div1) {
                            dynasm!(a; cmp r11d,-1; jne >divide; neg eax; xor edx,edx
                                ; jmp >store_div; divide:; cdq; idiv r11d);
                        } else {
                            dynasm!(a; xor edx,edx; div r11d);
                        }
                        dynasm!(a; store_div:; movsxd rax,eax; movsxd rdx,edx
                            ; mov [rcx+HI+off],rdx; mov [rcx+LO+off],rax; xor edx,edx);
                        continue;
                    } else if latency != 0 {
                        dynasm!(a; mov eax,[rcx+s]);
                        if matches!(i.op,Mult|Mult1|Madd|Madd1) {dynasm!(a; imul DWORD [rcx+t]);}
                        else {dynasm!(a; mul DWORD [rcx+t]);}
                        if matches!(i.op,Madd|Maddu|Madd1|Maddu1) {
                            dynasm!(a; add eax,[rcx+LO+off]; adc edx,[rcx+HI+off]);
                        }
                        dynasm!(a; movsxd rax,eax; movsxd rdx,edx
                            ; mov [rcx+HI+off],rdx
                            ; mov [rcx+LO+off],rax; xor edx,edx);
                    } else {
                        let arg=if matches!(i.op,Mfhi|Mfhi1) {HI} else {LO};
                        dynasm!(a; mov rax,[rcx+arg+off]);
                    }
                    if dst!=0 {dynasm!(a; mov [rcx+dst],rax);}
                }
            }
            continue;
        }
        let d = dest(*i)? as i32 * stride;
        let imm = i.imm as i32;
        let z = imm & 65535;
        let shift = i.sa as i8;
        let here = pc_at(n);
        if branch(i.op) {
            let fall = here.wrapping_add(8) as i32;
            let target = here.wrapping_add(4).wrapping_add(i.imm << 2) as i32;
            if iop {
                dynasm!(a;mov r10d,fall;mov r11d,target;mov eax,[rcx+s]);
                match i.op {
                    Beq => dynasm!(a;cmp eax,[rcx+t];cmove r10d,r11d),
                    Bne => dynasm!(a;cmp eax,[rcx+t];cmovne r10d,r11d),
                    Blez => dynasm!(a;test eax,eax;cmovle r10d,r11d),
                    Bgtz => dynasm!(a;test eax,eax;cmovg r10d,r11d),
                    Bltz => dynasm!(a;test eax,eax;cmovl r10d,r11d),
                    Bgez => dynasm!(a;test eax,eax;cmovge r10d,r11d),
                    Jr => dynasm!(a;mov r10d,eax),
                    J | Jal => {
                        let addr = ((here.wrapping_add(4) & 0xf0000000) | (i.imm << 2)) as i32;
                        dynasm!(a;mov r10d,addr);
                        if i.op == Jal {
                            dynasm!(a;mov DWORD [rcx+124],fall)
                        }
                    }
                    _ => return None,
                }
                continue;
            }
            if matches!(i.op, Bc1f | Bc1t | Bc1fl | Bc1tl) {
                let bit = aruanps2_ee::fcr::C as i32;
                dynasm!(a;mov r10d,fall;mov r11d,target;test DWORD [rcx+FCR],bit);
                match i.op {
                    Bc1f => dynasm!(a;cmovz r10d,r11d),
                    Bc1t => dynasm!(a;cmovnz r10d,r11d),
                    Bc1fl => dynasm!(a;jnz =>annul;mov r10d,r11d),
                    _ => dynasm!(a;jz =>annul;mov r10d,r11d),
                }
                continue;
            }
            dynasm!(a;mov r10d,fall;mov r11d,target);
            if previous != Some(s) && !matches!(i.op, J | Jal) {
                if s == 0 { dynasm!(a;xor eax,eax); }
                else { dynasm!(a;mov rax,[rcx+s]); }
            }
            if likely(i.op) {
                // Branch condition selects whether to execute the delay instruction.
                match i.op {
                    Beql => dynasm!(a;cmp rax,[rcx+t];jne =>annul),
                    Bnel => dynasm!(a;cmp rax,[rcx+t];je =>annul),
                    Blezl => dynasm!(a;test rax,rax;jg =>annul),
                    Bgtzl => dynasm!(a;test rax,rax;jle =>annul),
                    Bltzl => dynasm!(a;test rax,rax;jge =>annul),
                    Bgezl => dynasm!(a;test rax,rax;jl =>annul),
                    _ => return None,
                }
                if check == Some(n) {
                    // Issue only what comes before the branch.
                    let prefix = ((n as i32 + 1) << 16) | 0x4000_0000;
                    dynasm!(a;or r9d,prefix;shl r9,32;mov eax,here as i32;or rax,r9;ret);
                    continue;
                }
                dynasm!(a;mov r10d,r11d);
                continue;
            }
            match i.op {
                Beq if t == 0 => dynasm!(a;test rax,rax;cmove r10d,r11d),
                Bne if t == 0 => dynasm!(a;test rax,rax;cmovne r10d,r11d),
                Beq => dynasm!(a;cmp rax,[rcx+t];cmove r10d,r11d),
                Bne => dynasm!(a;cmp rax,[rcx+t];cmovne r10d,r11d),
                Blez => dynasm!(a;test rax,rax;cmovle r10d,r11d),
                Bgtz => dynasm!(a;test rax,rax;cmovg r10d,r11d),
                Bltz => dynasm!(a;test rax,rax;cmovl r10d,r11d),
                Bgez => dynasm!(a;test rax,rax;cmovge r10d,r11d),
                Jr => dynasm!(a;mov r10d,eax),
                Jalr => {
                    dynasm!(a;mov r10d,eax);
                    if d != 0 { dynasm!(a;mov rax,QWORD fall as i64;mov [rcx+d],rax); }
                }
                J | Jal => {
                    let addr = ((here.wrapping_add(4) & 0xf0000000) | (i.imm << 2)) as i32;
                    dynasm!(a;mov r10d,addr);
                    if i.op == Jal {
                        dynasm!(a;mov rax,QWORD fall as i64;mov [rcx+496],rax)
                    }
                }
                _ => return None,
            }
            continue;
        }
        if memory(i.op).is_some() {
            if iop {
                dynasm!(a;mov r11d,[r8+slot]);
                slot += 4;
            } else {
                let (index,disp) = displacements[slot as usize/8];
                if access.len()==1 {
                    dynasm!(a;lea r11,[r8+disp]);
                } else {
                    dynasm!(a;mov r11,[r8+index]);
                    if disp != 0 { dynasm!(a;add r11,disp); }
                }
                slot += 8;
            }
            match i.op {
                Lqc2 => {
                    let vf = i.rt as i32 * 16;
                    if vf != 0 {
                        dynasm!(a;movdqu xmm0,[rdx+r11];mov rax,[rsp+40];movdqu [rax+VF+vf],xmm0);
                    }
                    continue;
                }
                Sqc2 => {
                    let vf = i.rt as i32 * 16;
                    dynasm!(a;mov rax,[rsp+40];movdqu xmm0,[rax+VF+vf];movdqu [rdx+r11],xmm0);
                    continue;
                }
                Lwc1 => {
                    let ft = i.rt as i32 * 4;
                    dynasm!(a;mov eax,[rdx+r11];mov [rcx+FPR+ft],eax);
                    continue;
                }
                Swc1 => {
                    let ft = i.rt as i32 * 4;
                    dynasm!(a;mov eax,[rcx+FPR+ft];mov [rdx+r11],eax);
                    continue;
                }
                Lq => {
                    if d != 0 {
                        dynasm!(a;movdqu xmm0,[rdx+r11];movdqu [rcx+d],xmm0);
                    }
                    continue;
                }
                Sq => {
                    dynasm!(a;movdqu xmm0,[rcx+t];movdqu [rdx+r11],xmm0);
                    continue;
                }
                Lb => dynasm!(a;movsx rax,BYTE [rdx+r11]),
                Lbu => dynasm!(a;movzx eax,BYTE [rdx+r11]),
                Lh => dynasm!(a;movsx rax,WORD [rdx+r11]),
                Lhu => dynasm!(a;movzx eax,WORD [rdx+r11]),
                Lw => dynasm!(a;movsxd rax,DWORD [rdx+r11]),
                Lwu => dynasm!(a;mov eax,[rdx+r11]),
                Ld => dynasm!(a;mov rax,[rdx+r11]),
                Ldl | Ldr | Sdl | Sdr => {
                    // R11 is 7 bytes before the address. The low address
                    // bits come from the guest address, not the host
                    // pointer; R10 = the aligned doubleword, R11 = the shift.
                    // R10 carries a taken branch's target across its delay
                    // slot: keep it.
                    dynasm!(a;push r10;mov eax,[rcx+s];add eax,imm;and eax,7
                        ;lea r10,[r11+7];sub r10,rax;shl eax,3);
                    if matches!(i.op, Ldl | Sdl) {
                        dynasm!(a;mov r11d,56;sub r11d,eax);
                    } else {
                        dynasm!(a;mov r11d,eax);
                    }
                    match i.op {
                        // rt = low (sh) bits of rt | doubleword << sh
                        Ldl => dynasm!(a;mov eax,1;shlx rax,rax,r11;dec rax;and rax,[rcx+t]
                            ;shlx r11,[rdx+r10],r11;or rax,r11;pop r10),
                        // rt = high (sh) bits of rt | doubleword >> sh
                        Ldr => dynasm!(a;mov rax,-1;shrx rax,rax,r11;not rax;and rax,[rcx+t]
                            ;shrx r11,[rdx+r10],r11;or rax,r11;pop r10),
                        // bytes 0..=k take rt >> sh
                        Sdl => {
                            dynasm!(a;mov rax,-1;shrx rax,rax,r11;not rax;and rax,[rdx+r10]
                                ;shrx r11,[rcx+t],r11;or rax,r11;mov [rdx+r10],rax;pop r10);
                            continue;
                        }
                        // bytes k..=7 take rt << sh
                        _ => {
                            dynasm!(a;mov rax,-1;shlx rax,rax,r11;not rax;and rax,[rdx+r10]
                                ;shlx r11,[rcx+t],r11;or rax,r11;mov [rdx+r10],rax;pop r10);
                            continue;
                        }
                    }
                }
                Lwl | Lwr | Swl | Swr => {
                    // The same with a word, 3 bytes before the address.
                    dynasm!(a;push r10;mov eax,[rcx+s];add eax,imm;and eax,3
                        ;lea r10,[r11+3];sub r10,rax;shl eax,3);
                    if matches!(i.op, Lwl | Swl) {
                        dynasm!(a;mov r11d,24;sub r11d,eax);
                    } else {
                        dynasm!(a;mov r11d,eax);
                    }
                    match i.op {
                        Lwl => dynasm!(a;mov eax,1;shlx eax,eax,r11d;dec eax;and eax,[rcx+t]
                            ;shlx r11d,[rdx+r10],r11d;or eax,r11d;cdqe;pop r10),
                        // Only a whole word reaches the upper half.
                        Lwr => dynasm!(a;test r11d,r11d;jnz >part
                            ;movsxd rax,DWORD [rdx+r10];jmp >done
                            ;part:;mov eax,-1;shrx eax,eax,r11d;not rax;and rax,[rcx+t]
                            ;shrx r11d,[rdx+r10],r11d;or rax,r11
                            ;done:;pop r10),
                        Swl => {
                            dynasm!(a;mov eax,-1;shrx eax,eax,r11d;not eax;and eax,[rdx+r10]
                                ;shrx r11d,[rcx+t],r11d;or eax,r11d;mov [rdx+r10],eax;pop r10);
                            continue;
                        }
                        _ => {
                            dynasm!(a;mov eax,-1;shlx eax,eax,r11d;not eax;and eax,[rdx+r10]
                                ;shlx r11d,[rcx+t],r11d;or eax,r11d;mov [rdx+r10],eax;pop r10);
                            continue;
                        }
                    }
                }
                Sb => dynasm!(a;mov eax,[rcx+t];mov [rdx+r11],al),
                Sh => dynasm!(a;mov eax,[rcx+t];mov [rdx+r11],ax),
                Sw => dynasm!(a;mov eax,[rcx+t];mov [rdx+r11],eax),
                Sd => dynasm!(a;mov rax,[rcx+t];mov [rdx+r11],rax),
                _ => return None,
            }
        } else {
            let foff = i.rd as i32 * 4;
            let fd = i.sa as i32 * 4;
            if arithmetic(i.op) {
                fp.emit(&mut a, &ops[n..], exits & (1 << (n+1)) != 0);
                continue;
            }
            if matches!(i.op, MovS | AbsS | NegS) {
                dynasm!(a;mov eax,[rcx+FPR+foff]);
                match i.op {
                    AbsS => dynasm!(a;and eax,0x7fff_ffff),
                    NegS => dynasm!(a;xor eax,i32::MIN),
                    _ => {}
                }
                dynasm!(a;mov [rcx+FPR+fd],eax);
                continue;
            }
            if matches!(i.op, Qmfc2 | Qmtc2) {
                let vf = i.rd as i32 * 16;
                if i.op == Qmtc2 && vf != 0 {
                    dynasm!(a;mov r11,[rsp+40];movdqu xmm0,[rcx+t];movdqu [r11+VF+vf],xmm0);
                } else if i.op == Qmfc2 && d != 0 {
                    dynasm!(a;mov r11,[rsp+40];movdqu xmm0,[r11+VF+vf];movdqu [rcx+d],xmm0);
                }
                continue;
            }
            if i.op == Mtc1 {
                dynasm!(a;mov eax,[rcx+t];mov [rcx+FPR+foff],eax);
                continue;
            }
            if i.op == Cache {
                if matches!(i.rt, 0x00 | 0x01 | 0x10 | 0x11) {
                    dynasm!(a;mov DWORD [rcx+TAGLO],0;mov DWORD [rcx+TAGHI],0);
                }
                continue;
            }
            if matches!(i.op, Mtsa | Mtsab | Mtsah) {
                if i.rs == 0 { dynasm!(a;xor eax,eax); } else { dynasm!(a;mov eax,[rcx+s]); }
                match i.op {
                    Mtsa => dynasm!(a;and eax,15),
                    Mtsab => dynasm!(a;xor eax,z;and eax,15),
                    Mtsah => dynasm!(a;xor eax,z;and eax,7;shl eax,1),
                    _ => {}
                }
                dynasm!(a;mov [rcx+SA],eax);
                continue;
            }
            if trapping(i.op) {
                // Commit only the safe prefix. At overflow, return the
                // faulting PC and prefix length for precise interpreter retry.
                if previous != Some(s) { dynasm!(a;mov rax,[rcx+s]); }
                match i.op {
                    Add => dynasm!(a;add eax,[rcx+t]),
                    Dadd => dynasm!(a;add rax,[rcx+t]),
                    Sub => dynasm!(a;sub eax,[rcx+t]),
                    Dsub => dynasm!(a;sub rax,[rcx+t]),
                    Addi => dynasm!(a;add eax,imm),
                    _ => dynasm!(a;add rax,imm),
                }
                // Retry a faulting delay slot together with its side-effect
                // free branch so the interpreter sets EPC and Cause.BD.
                let retry = if n > 0 && branch(ops[n-1].op) { n - 1 } else { n };
                let prefix = ((retry as i32 + 1) << 16) | 0x4000_0000;
                let fault = pc_at(retry) as i32;
                dynasm!(a;jno >safe;or r9d,prefix;shl r9,32;mov eax,fault;or rax,r9;ret;safe:);
                if d != 0 {
                    if matches!(i.op, Add | Sub | Addi) { dynasm!(a;cdqe); }
                    dynasm!(a;mov [rcx+d],rax);
                    cached = Some(d);
                }
                continue;
            }
            if matches!(i.op, Pmulth | Pmaddh | Pmsubh) {
                // Eight signed 16x16 products, interleaved into the two
                // HI/LO banks. Both accumulators change even for rd = zero.
                dynasm!(a; movdqu xmm0,[rcx+s]; movdqu xmm1,[rcx+t]
                    ; movdqa xmm3,xmm0; pmullw xmm0,xmm1; pmulhw xmm3,xmm1
                    ; movdqa xmm1,xmm0; punpcklwd xmm0,xmm3; punpckhwd xmm1,xmm3
                    ; movdqa xmm3,xmm0; punpcklqdq xmm0,xmm1; punpckhqdq xmm3,xmm1);
                if i.op == Pmaddh {
                    dynasm!(a; movdqu xmm1,[rcx+LO]; paddd xmm0,xmm1
                        ; movdqu xmm1,[rcx+HI]; paddd xmm3,xmm1);
                } else if i.op == Pmsubh {
                    dynasm!(a; movdqu xmm1,[rcx+LO]; psubd xmm1,xmm0; movdqa xmm0,xmm1
                        ; movdqu xmm1,[rcx+HI]; psubd xmm1,xmm3; movdqa xmm3,xmm1);
                }
                dynasm!(a; movdqu [rcx+LO],xmm0; movdqu [rcx+HI],xmm3);
                if d != 0 {
                    dynasm!(a; shufps xmm0,xmm3,0x88u8 as i8; pshufd xmm0,xmm0,0xd8u8 as i8
                        ; movdqu [rcx+d],xmm0);
                }
                continue;
            }
            if d == 0 {
                continue;
            }
            let (s,t) = if previous == Some(t) && matches!(i.op, Addu | Daddu | And | Or | Xor | Nor) {
                (t,s)
            } else { (s,t) };
            if previous != Some(s) && !matches!(i.op, Lui | Mfc1 | Mfc0 | Sll | Srl | Sra |
                Dsll | Dsrl | Dsra | Dsll32 | Dsrl32 | Dsra32) && !packed(*i) {
                if s == 0 { dynasm!(a;xor eax,eax); }
                else if iop { dynasm!(a;mov eax,[rcx+s]); }
                else { dynasm!(a;mov rax,[rcx+s]); }
            }
            match i.op {
                Mfc1 => dynasm!(a;movsxd rax,DWORD [rcx+FPR+foff]),
                Mfsa => dynasm!(a;mov eax,[rcx+SA]),
                Plzcw => {
                    // The first adjacent bit change ends the sign run.
                    // Bit zero caps a uniform word at 31. Both source
                    // words are in RAX, including when rd aliases rs.
                    dynasm!(a; push rdx
                        ; mov edx,eax; add edx,edx; xor edx,eax; or edx,1; lzcnt edx,edx
                        ; shr rax,32; mov r11d,eax; add eax,eax; xor eax,r11d
                        ; or eax,1; lzcnt eax,eax; shl rax,32; or rax,rdx
                        ; pop rdx);
                }
                Mfc0 => dynasm!(a;movsxd rax,DWORD [rcx+COP0+4*i.rd as i32]),
                Qfsrv => {
                    // (rs:rt) >> SA bits: pick three of the four 64-bit
                    // words by SA bit 6, then two double shifts by SA & 63.
                    dynasm!(a; push rdx; push r8; mov r11,rcx; mov ecx,[r11+SA]; and ecx,15; shl ecx,3
                        ; test ecx,64; jnz >upper
                        ; mov rax,[r11+t]; mov rdx,[r11+t+8]; mov r8,[r11+s]; jmp >shift
                        ; upper: ; mov rax,[r11+t+8]; mov rdx,[r11+s]; mov r8,[r11+s+8]
                        ; shift: ; shrd rax,rdx,cl; shrd rdx,r8,cl
                        ; mov [r11+d],rax; mov [r11+d+8],rdx; mov rcx,r11; pop r8; pop rdx);
                    continue;
                }
                Pmfhl => {
                    // PMFHL.LH takes the low halfword without saturation.
                    // Sign-extend first so the SSE pack never clamps it.
                    dynasm!(a; movdqu xmm0,[rcx+LO]; movdqu xmm1,[rcx+HI]
                        ; pslld xmm0,16; psrad xmm0,16; pslld xmm1,16; psrad xmm1,16
                        ; packssdw xmm0,xmm1; pshufd xmm0,xmm0,0xd8u8 as i8
                        ; movdqu [rcx+d],xmm0);
                    continue;
                }
                _ if packed(*i) => {
                    dynasm!(a;movdqu xmm0,[rcx+s];movdqu xmm1,[rcx+t]);
                    match i.op {
                        Paddw => dynasm!(a;paddd xmm0,xmm1),
                        Psubw => dynasm!(a;psubd xmm0,xmm1),
                        Paddh => dynasm!(a;paddw xmm0,xmm1),
                        Psubh => dynasm!(a;psubw xmm0,xmm1),
                        Paddb => dynasm!(a;paddb xmm0,xmm1),
                        Psubb => dynasm!(a;psubb xmm0,xmm1),
                        Paddsh => dynasm!(a;paddsw xmm0,xmm1),
                        Psubsh => dynasm!(a;psubsw xmm0,xmm1),
                        Paddsb => dynasm!(a;paddsb xmm0,xmm1),
                        Psubsb => dynasm!(a;psubsb xmm0,xmm1),
                        Padduh => dynasm!(a;paddusw xmm0,xmm1),
                        Psubuh => dynasm!(a;psubusw xmm0,xmm1),
                        Paddub => dynasm!(a;paddusb xmm0,xmm1),
                        Psubub => dynasm!(a;psubusb xmm0,xmm1),
                        Pcgtw => dynasm!(a;pcmpgtd xmm0,xmm1),
                        Pcgth => dynasm!(a;pcmpgtw xmm0,xmm1),
                        Pcgtb => dynasm!(a;pcmpgtb xmm0,xmm1),
                        Pceqw => dynasm!(a;pcmpeqd xmm0,xmm1),
                        Pceqh => dynasm!(a;pcmpeqw xmm0,xmm1),
                        Pceqb => dynasm!(a;pcmpeqb xmm0,xmm1),
                        Psllh => dynasm!(a;movdqa xmm0,xmm1;psllw xmm0,shift & 15),
                        Psrlh => dynasm!(a;movdqa xmm0,xmm1;psrlw xmm0,shift & 15),
                        Psrah => dynasm!(a;movdqa xmm0,xmm1;psraw xmm0,shift & 15),
                        Psllw => dynasm!(a;movdqa xmm0,xmm1;pslld xmm0,shift),
                        Psrlw => dynasm!(a;movdqa xmm0,xmm1;psrld xmm0,shift),
                        Psraw => dynasm!(a;movdqa xmm0,xmm1;psrad xmm0,shift),
                        Pcpyh | Pexeh | Prevh | Pexch => {
                            let mask = match i.op { Pcpyh=>0,Pexeh=>0xc6,Prevh=>0x1b,_=>0xd8 } as u8 as i8;
                            dynasm!(a;pshuflw xmm0,xmm1,mask;pshufhw xmm0,xmm0,mask);
                        }
                        Pexew | Pexcw | Prot3w => {
                            let mask = match i.op { Pexew=>0xc6,Pexcw=>0xd8,_=>0xc9 } as u8 as i8;
                            dynasm!(a;pshufd xmm0,xmm1,mask);
                        }
                        Pmaxw => dynasm!(a;pmaxsd xmm0,xmm1),
                        Pminw => dynasm!(a;pminsd xmm0,xmm1),
                        Pextlb => dynasm!(a;punpcklbw xmm1,xmm0;movdqa xmm0,xmm1),
                        Pextlh => dynasm!(a;punpcklwd xmm1,xmm0;movdqa xmm0,xmm1),
                        Pextlw => dynasm!(a;punpckldq xmm1,xmm0;movdqa xmm0,xmm1),
                        Pextub => dynasm!(a;punpckhbw xmm1,xmm0;movdqa xmm0,xmm1),
                        Pextuh => dynasm!(a;punpckhwd xmm1,xmm0;movdqa xmm0,xmm1),
                        Pextuw => dynasm!(a;punpckhdq xmm1,xmm0;movdqa xmm0,xmm1),
                        Pcpyld => dynasm!(a;punpcklqdq xmm1,xmm0;movdqa xmm0,xmm1),
                        Pcpyud => dynasm!(a;punpckhqdq xmm0,xmm1),
                        // Halfwords of rt and rs by turns: the lower four with
                        // the upper four, or the even ones.
                        Pinth => dynasm!(a;psrldq xmm0,8;punpcklwd xmm1,xmm0;movdqa xmm0,xmm1),
                        Pinteh => dynasm!(a;pslld xmm0,16;pslld xmm1,16;psrld xmm1,16;por xmm0,xmm1),
                        // Even words / halfwords / bytes of rt, then of rs.
                        Ppacw => dynasm!(a;pshufd xmm1,xmm1,0x08;pshufd xmm0,xmm0,0x08
                            ;punpcklqdq xmm1,xmm0;movdqa xmm0,xmm1),
                        Ppach => dynasm!(a;pshuflw xmm1,xmm1,0x08;pshufhw xmm1,xmm1,0x08;pshufd xmm1,xmm1,0x08
                            ;pshuflw xmm0,xmm0,0x08;pshufhw xmm0,xmm0,0x08;pshufd xmm0,xmm0,0x08
                            ;punpcklqdq xmm1,xmm0;movdqa xmm0,xmm1),
                        Ppacb => dynasm!(a;psllw xmm1,8;psrlw xmm1,8;psllw xmm0,8;psrlw xmm0,8
                            ;packuswb xmm1,xmm0;movdqa xmm0,xmm1),
                        Pmaxh => dynasm!(a;pmaxsw xmm0,xmm1),
                        Pminh => dynasm!(a;pminsw xmm0,xmm1),
                        Pand => dynasm!(a;pand xmm0,xmm1),
                        Pxor => dynasm!(a;pxor xmm0,xmm1),
                        Pnor => dynasm!(a;por xmm0,xmm1;pcmpeqd xmm1,xmm1;pxor xmm0,xmm1),
                        _ => dynasm!(a;por xmm0,xmm1),
                    }
                    dynasm!(a;movdqu [rcx+d],xmm0);
                    continue;
                }
                Movz => dynasm!(a;cmp QWORD [rcx+t],0;cmovne rax,[rcx+d]),
                Movn => dynasm!(a;cmp QWORD [rcx+t],0;cmove rax,[rcx+d]),
                Dsll => dynasm!(a;mov rax,[rcx+t];shl rax,shift),
                Dsrl => dynasm!(a;mov rax,[rcx+t];shr rax,shift),
                Dsra => dynasm!(a;mov rax,[rcx+t];sar rax,shift),
                Dsll32 => dynasm!(a;mov rax,[rcx+t];shl rax,shift+32),
                Dsrl32 => dynasm!(a;mov rax,[rcx+t];shr rax,shift+32),
                Dsra32 => dynasm!(a;mov rax,[rcx+t];sar rax,shift+32),
                Sllv | Srlv | Srav | Dsllv | Dsrlv | Dsrav => {
                    dynasm!(a;mov r11,rcx;mov ecx,eax);
                    if iop { dynasm!(a;mov eax,[r11+t]); }
                    else { dynasm!(a;mov rax,[r11+t]); }
                    match i.op {
                        Sllv => dynasm!(a;shl eax,cl;cdqe),
                        Srlv => dynasm!(a;shr eax,cl;cdqe),
                        Srav => dynasm!(a;sar eax,cl;cdqe),
                        Dsllv => dynasm!(a;shl rax,cl),
                        Dsrlv => dynasm!(a;shr rax,cl),
                        _ => dynasm!(a;sar rax,cl),
                    }
                    dynasm!(a;mov rcx,r11);
                }
                Sll => dynasm!(a;mov eax,[rcx+t];shl eax,shift;cdqe),
                Srl => dynasm!(a;mov eax,[rcx+t];shr eax,shift;cdqe),
                Sra => dynasm!(a;mov eax,[rcx+t];sar eax,shift;cdqe),
                Or | Xor | Daddu | Dsubu if t == 0 => {},
                Addu | Subu if t == 0 => dynasm!(a;cdqe),
                Addu => dynasm!(a;add eax,[rcx+t];cdqe),
                Subu => dynasm!(a;sub eax,[rcx+t];cdqe),
                Daddu => dynasm!(a;add rax,[rcx+t]),
                Dsubu => dynasm!(a;sub rax,[rcx+t]),
                Addiu => dynasm!(a;add eax,imm;cdqe),
                Daddiu => dynasm!(a;add rax,imm),
                And if iop => dynasm!(a;and eax,[rcx+t]),
                And => dynasm!(a;and rax,[rcx+t]),
                Or if iop => dynasm!(a;or eax,[rcx+t]),
                Or => dynasm!(a;or rax,[rcx+t]),
                Xor if iop => dynasm!(a;xor eax,[rcx+t]),
                Xor => dynasm!(a;xor rax,[rcx+t]),
                Nor if iop => dynasm!(a;or eax,[rcx+t];not eax),
                Nor => dynasm!(a;or rax,[rcx+t];not rax),
                Andi => dynasm!(a;and eax,z),
                Ori => dynasm!(a;or rax,z),
                Xori => dynasm!(a;xor rax,z),
                Lui => dynasm!(a;mov eax,z<<16;cdqe),
                Slt if iop => dynasm!(a;cmp eax,[rcx+t];setl al;movzx eax,al),
                Slt => dynasm!(a;cmp rax,[rcx+t];setl al;movzx eax,al),
                Sltu if iop => dynasm!(a;cmp eax,[rcx+t];setb al;movzx eax,al),
                Sltu => dynasm!(a;cmp rax,[rcx+t];setb al;movzx eax,al),
                Slti if iop => dynasm!(a;cmp eax,imm;setl al;movzx eax,al),
                Slti => dynasm!(a;cmp rax,imm;setl al;movzx eax,al),
                Sltiu if iop => dynasm!(a;cmp eax,imm;setb al;movzx eax,al),
                Sltiu => dynasm!(a;cmp rax,imm;setb al;movzx eax,al),
                _ => return None,
            }
        }
        if d != 0 {
            cached = Some(d);
            if iop {
                if memory(i.op).is_some() {
                    dynasm!(a;mov r11,[rsp+40];mov [r11],eax);
                    let next = *ops.get(n+1)?;
                    if next.rs == i.rt || next.rt == i.rt {
                        // R3000 delay instruction sees the old register.
                        // It can also overwrite the pending result.
                        dependent_load = true;
                        cached = None;
                        if dest(next)? != i.rt {
                            dynasm!(a;movd xmm2,eax);
                            delayed = Some((n+2,d));
                        }
                        continue;
                    }
                }
                dynasm!(a;mov [rcx+d],eax)
            } else {
                dynasm!(a;mov [rcx+d],rax);
            }
        }
    }
    if let Some((_,reg)) = delayed {
        dynasm!(a;movd DWORD [rcx+reg],xmm2);
    }
    if let Some(b) = batches.last().filter(|b| b.stop >= ops.len()) { hand_over!(b); }
    if !has_branch {
        let addr = pc_at(ops.len()) as i32;
        dynasm!(a;mov r10d,addr)
    }
    if let Some(guards) = guards {
        dynasm!(a;test r9d,r9d;jnz >alone;mov esi,r10d);
        linked.as_ref().unwrap().leave(&mut a,guards);
        dynasm!(a;alone:);
    }
    dynasm!(a;dec r9d);
    let inert = inert && !dependent_load;
    if inert {
        dynasm!(a;cmp r10d,pc as i32;jne >done;xor r9d,r9d;done:);
    } else if count_loop && repeat {
        let elapsed = ops.len() as i32;
        // The sixth argument is private to this entry. Count wraps at 32 bits.
        dynasm!(a;jz >done;cmp r10d,pc as i32;jne >done
            ;add DWORD [rsp+48],elapsed;jmp <start;done:);
    } else if stream {
        dynasm!(a;jz >done;cmp r10d,pc as i32;jne >done);
        for (i,m) in access.iter().enumerate() {
            if m.step == 0 { continue; }
            let step = m.step as i32;
            if access.len()==1 {
                dynasm!(a;add r8,step);
            } else {
                // R8 points into the caller's private preflight scratch.
                let at = i as i32 * 8;
                dynasm!(a;add QWORD [r8+at],step);
            }
        }
        dynasm!(a;jmp <start;done:);
    } else if repeat {
        dynasm!(a;jz >done;cmp r10d,pc as i32;je <start;done:);
    }
    dynasm!(a;mov eax,r10d;shl r9,32;or rax,r9;ret);
    if ops.iter().any(|i| likely(i.op)) {
        dynasm!(a;=>annul;dec r9d;bts r9d,31;mov eax,r10d;shl r9,32;or rax,r9;ret);
    }
    fp.finish(&mut a);
    if batched {
        // `pass` for the run at R11, from instruction EAX on. No vector
        // register is in use between two instructions.
        dynasm!(a;=>give;sub rsp,80;mov [rsp+32],rcx;mov [rsp+40],rdx;mov [rsp+48],r8;mov [rsp+56],r9;mov [rsp+64],r10
            ;mov r8d,eax;mov rdx,r11;mov rcx,[rsp+80+8+40]
            ;mov rax,QWORD pass as *const () as i64;call rax
            ;mov rcx,[rsp+32];mov rdx,[rsp+40];mov r8,[rsp+48];mov r9,[rsp+56];mov r10,[rsp+64]
            ;add rsp,80;ret);
    }
    if !met.is_empty() {
        for (way, held, n) in met {
            if let Some((slow, back)) = way {
                dynasm!(a;=>slow;mov eax,n as i32;mov r11d,ops[n].raw as i32;call =>ask;jnz =>back);
            }
            // A delay slot goes together with its branch, as after a trap.
            let retry = if n > 0 && branch(ops[n-1].op) { n - 1 } else { n };
            let prefix = ((retry as i32 + 1) << 16) | 0x4000_0000 | HELD as i32;
            dynasm!(a;=>held;or r9d,prefix;shl r9,32;mov eax,pc_at(retry) as i32;or rax,r9;ret);
        }
        // `meet` for instruction EAX, word R11D, with everything a body keeps
        // between instructions left alone. ZF set: leave.
        dynasm!(a;=>ask;sub rsp,176;mov [rsp+32],rcx;mov [rsp+40],rdx;mov [rsp+48],r8;mov [rsp+56],r9;mov [rsp+64],r10
            ;movups [rsp+80],xmm0;movups [rsp+96],xmm1;movups [rsp+112],xmm2;movups [rsp+128],xmm3
            ;movups [rsp+144],xmm4;movups [rsp+160],xmm5
            ;mov edx,eax;mov r8d,r11d;mov r9,rcx;mov rcx,[rsp+176+8+40]
            ;mov rax,QWORD meet as *const () as i64;call rax
            ;movups xmm0,[rsp+80];movups xmm1,[rsp+96];movups xmm2,[rsp+112];movups xmm3,[rsp+128]
            ;movups xmm4,[rsp+144];movups xmm5,[rsp+160]
            ;mov rcx,[rsp+32];mov rdx,[rsp+40];mov r8,[rsp+48];mov r9,[rsp+56];mov r10,[rsp+64]
            ;add rsp,176;test eax,eax;ret);
    }
    if let Some(l) = linked.filter(|_| !tail_link) { entry = l.emit(&mut a); }
    #[cfg(feature = "observe")]
    let len = a.offset().0;
    let mut native=arena.install(a.finalize().ok()?)?;
    #[cfg(feature = "observe")]
    {
        use crate::observe::Unit;
        let host = arena.address(&native)? as usize;
        observe!(Code { unit: if iop { Unit::Iop } else { Unit::Ee }, pc: Some(pc), host, len });
        for (offset, n) in marks {
            observe!(Mark { host, offset, pc: pc_at(n) });
        }
    }
    if let Some(at)=entry {
        native.link=arena.address(&native)?.wrapping_add(at) as usize;
    }
    native.offset.0 += start;
    Some(Block {
        continuation,
        place,
        scalar:scalar_block,
        timed,
        prefixes: Vec::new(),
        alone: alone.then(|| ops.iter().position(|i| meets(i.op)).unwrap_or(issues)
            .min(batches.first().map_or(usize::MAX, |b| b.first)) as u32),
        starts,
        within,
        batches,
        slack: slack as u8,
        vu: !upper.is_empty() || vector || matches!(timed, Some((_, Timed::Cop2(_)))),
        fpu,
        cop0,
        fpu_first,
        cuts: (0, 0),
        device: false,
        code: Some(native),
        words: bytes[..(ops.len()+behind) * 4].to_vec(),
        upper,
        slot_macro,
        access,
        repeat,
        linked:exits != 0,
        loop_base,
        stream,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use aruanps2_ee::{EeBus, reg};
    const COLLISION_STRIDE: u32 = (1 << HASH_SHIFT) + 4;
    #[cfg(feature = "observe")]
    #[test]
    fn observe_native_chain_and_code_lifetime() {
        use crate::observe::{ChainExit, Event, Unit, with_observer};
        use std::cell::RefCell;
        thread_local! { static EVENTS: RefCell<Vec<Event>> = const { RefCell::new(Vec::new()) }; }
        with_observer(|event| EVENTS.with_borrow_mut(|v| v.push(event)), || {
            let mut cache = Cache::new();
            cache.enabled = true;
            let mut cpu = running();
            let mut bus = Bus::new();
            let pc = 0x8000_4000;
            cpu.jump(pc);
            // Two branches with incrementing delay slots, both targets hot.
            for (i, word) in [0x10000001, 0x24210001, 0x1000fffd, 0x24420002].into_iter().enumerate() {
                bus.write32(0x4000 + i as u32 * 4, word);
            }
            cache.entry(pc).hot = 12;
            cache.entry(pc + 8).hot = 12;
            for end in [32, 64, 96] {
                assert!(cache.run(&mut cpu, &mut bus, end));
            }
            assert_eq!(cpu.cycles, 96);
        });
        let events = EVENTS.take();
        let host = events.iter().find_map(|e| match e {
            Event::Code { unit: Unit::Ee, host, .. } => Some(*host),
            _ => None,
        }).unwrap();
        assert!(events.iter().any(|e| matches!(e, Event::Mark { host: h, .. } if *h == host)));
        assert!(events.iter().any(|e| matches!(e, Event::Unload { host: h, .. } if *h == host)));
        assert!(events.iter().any(|e| matches!(e, Event::Chain { issued: 32, reason: ChainExit::Budget, .. })), "{events:?}");
    }


    /// A CPU past its reset, as a kernel leaves it: Status.ERL is clear, so
    /// chains are allowed, and the TLB maps the device registers.
    fn running() -> Ee {
        let mut e = Ee::new();
        e.cop0[reg::STATUS] &= !aruanps2_ee::status::ERL;
        for (n, page) in [0x1000_0000u32, 0x1200_0000].into_iter().enumerate() {
            // Two pages of 16 MiB, valid and writable.
            let lo = |pa: u32| pa >> 12 << 6 | 6;
            e.tlb[46 + n] = aruanps2_ee::TlbEntry { mask: 0x01ff_e000, hi: page, lo0: lo(page), lo1: lo(page + 0x100_0000), g: true };
        }
        e.refresh();
        e
    }

    #[test]
    fn native_mmio_store_retires_once_before_rechecking_devices() {
        let start=0x80004000;
        for (reg,store) in [(0x10003010,0xac220000),(0x10009010,0xac220000),
            (0x10005000,0x7c220000),(0x10006000,0x7c220000),(0x12000000,0xfc220000)] {
            let mut c=Cache::new();
            c.enabled=true;
            c.entry(start).hot=12;
            let (mut b,mut reference)=(Bus::new(),Bus::new());
            let (mut fast,mut slow)=(running(),running());
            for e in [&mut fast,&mut slow] {
                e.jump(start);
                e.gpr[1]=0xa0000000 | reg;
                e.gpr[2]=0x1234_5678_aaaa_bbbb_9876_5432_1122_3301;
            }
            for bus in [&mut b,&mut reference] {
                for (i,w) in [store,0x24420001,12].into_iter().enumerate() {
                    bus.write32(0x4000+4*i as u32,w);
                }
            }
            let mut horizon=400;
            assert!(c.run_window(&mut fast,&mut b,32,&mut horizon),"{reg:x}");
            slow.step(&mut reference);
            assert_same_ee(&fast,&slow);
            assert_eq!(horizon,32);
            assert_eq!(b.kick,reference.kick);
            assert_eq!(b.gif.p3.as_slice(),reference.gif.p3.as_slice());
            assert_eq!(b.gif.mode,reference.gif.mode);
            assert_eq!(b.dmac.ch[1].madr,reference.dmac.ch[1].madr);
            assert_eq!(b.gs.priv_read(0),reference.gs.priv_read(0));
            assert_eq!(b.vif1.can_accept(),reference.vif1.can_accept());
        }
    }

    #[test]
    fn native_loop_joins_vu1_at_deadline() {
        let mut c=Cache::new();
        c.enabled=true;
        let mut b=Bus::new();
        let mut e=running();
        let start=0x80004000;
        c.entry(start).hot=12;
        for (i,w) in [0x2421ffff,0x1420_fffe,0].into_iter().enumerate() {
            b.write32(0x4000+4*i as u32,w);
        }
        let mut worker=crate::vujit::Worker::open().unwrap();
        e.jump(start);
        e.gpr[1]=2000;
        c.run(&mut e,&mut b,6);
        for pair in b.vu1.micro.chunks_exact_mut(8) {
            pair[..4].copy_from_slice(&0x8000033cu32.to_le_bytes());
            pair[4..].copy_from_slice(&0x000002ffu32.to_le_bytes());
        }
        b.vu1.start(0);
        let mut end=e.cycles+1026;
        let deadline=end;
        let (_,stop)=c.run_window_job(&mut e,&mut b,deadline,&mut end,Some(&mut worker));
        assert_eq!(e.cycles,deadline);
        assert!(stop.is_some());
        assert_eq!(b.vu1.cycle,deadline);
    }

    #[test]
    fn early_native_exit_does_not_publish_future_vu1_work() {
        let mut c=Cache::new();
        c.enabled=true;
        let mut b=Bus::new();
        let mut e=running();
        let start=0x80004000;
        c.entry(start).hot=12;
        for (i,w) in [0x24210001,0x1420_0001,0,12].into_iter().enumerate() {
            b.write32(0x4000+4*i as u32,w);
        }
        let mut worker=crate::vujit::Worker::open().unwrap();
        // Warm the guarded chain entry to start the worker on dispatch.
        let mut warm=running();
        warm.jump(start);
        c.run(&mut warm,&mut b,1024);
        assert_ne!(c.entry(start).link,0);
        b.vu1.start(0);
        e.jump(start);
        let mut end=1024;
        let (_,stop)=c.run_window_job(&mut e,&mut b,1024,&mut end,Some(&mut worker));
        assert_eq!(e.cycles,3);
        assert!(stop.is_none());
        assert_eq!(b.vu1.cycle,0);
        assert!(b.vu1.running());
    }

    #[test]
    fn allocation_spans_multiple_bases_and_aliasing_stores() {
        let start=0x80004000;
        let mut b=Bus::new();
        let mut c=Cache::new();
        c.enabled=true;
        c.entry(start).hot=12;
        let words=[0x8c230000,0x8c440004,0x00642821,0xac450008,0x8c260008,0xa0230001,0x94270000];
        for (i,w) in words.iter().enumerate() { b.write32(0x4000+i as u32*4,*w); }
        b.write32(0x4000+words.len() as u32*4,0xc);
        for second in [0x80006000,0x80007000] {
            let mut cpu=running();
            cpu.jump(start);
            cpu.gpr[1]=0x80006000;
            cpu.gpr[2]=second;
            b.write32(0x6000,0x1234);
            b.write32((second as u32&0xffff)+4,7);
            assert!(c.run(&mut cpu,&mut b,words.len() as u64));
            assert_eq!((cpu.gpr[5],cpu.gpr[6],cpu.gpr[7]),(0x123b,0x123b,0x3434));
        }
    }

    #[test]
    fn chains_sample_device_registers_in_their_slow_path() {
        // Before, a chained block reading an IPU register (or any device
        // register but four fixed ones) left the chain for the Rust path.
        let mut b = Bus::new();
        b.ipu.write(0, 4 << 28); // FDEC with no data: busy
        let (cmd, ctrl, top) = (b.ipu.read(0), b.ipu.read(1) as u32, b.ipu.read(3));
        let mut slots = [std::mem::MaybeUninit::<[u32; 18]>::uninit(); MAX];
        let (intc, vif, gif, tag) = (&raw const b.intc.stat, &raw const b.dmac.ch[0].chcr,
            &raw const b.dmac.ch[0].chcr, &raw const b.dmac.ch[0].tadr);
        let access = |offset: u32, size: u8, span: u16| Access { base: 1, offset, size, span, step: 0, store: false, at: 0, unaligned: false };
        let read = |crossing: bool, b: &mut Bus, slots: &mut [std::mem::MaybeUninit<[u32; 18]>; MAX], va: u32, m: Access, i: usize| {
            let mut pages = vec![0; 1 << 20];
            pages[(va >> 12) as usize] = (va & !4095) | 1;
            let banks = chain::Banks {
                #[cfg(feature = "observe")]
                exit: std::cell::Cell::new(crate::observe::ChainExit::Poll),
                direct: std::ptr::null_mut(), pages: pages.as_ptr(), segments: 0xff, ram: std::ptr::null_mut(),
                stamps: std::ptr::null(), cpu: std::ptr::null_mut(), scratch: std::ptr::null_mut(), trace: false, busy: false, intc, vif, gif, tag,
                ipu_to_qwc: &raw const b.dmac.ch[crate::dmac::CH_IPU_TO].qwc,
                ipu_ctrl: std::cell::Cell::new(0), ipu_bp: std::cell::Cell::new(0), ipu_ready: std::cell::Cell::new(0),
                bus: std::ptr::from_mut(b), samples: slots.as_mut_ptr(), poll: std::ptr::null_mut(), crossing, hilo:std::ptr::null_mut(), deadline:0, stalls:std::cell::Cell::new(0) };
            chain::special(&banks, va, chain::mode(&m, i) as u32)
        };
        let p = read(false, &mut b, &mut slots, 0x1000_2000, access(0, 8, 8), 0);
        assert!(!p.is_null(), "IPU_CMD read in a chain");
        // The extra bytes guarding a merged doubleword are not an MMIO span.
        let wide = Access { unaligned: true, ..access(0, 1, 15) };
        assert!(read(false, &mut b, &mut slots, 0x1000_2000, wide, 4).is_null());
        assert_eq!(unsafe { p.cast::<u64>().read_unaligned() }, cmd);
        // ld CMD .. ld TOP from one base: one merged span, sampled whole.
        let p = read(false, &mut b, &mut slots, 0x1000_2000, access(0, 8, 56), 1);
        assert!(!p.is_null());
        assert_eq!(unsafe { p.add(0x10).cast::<u32>().read_unaligned() }, ctrl);
        assert_eq!(unsafe { p.add(0x30).cast::<u64>().read_unaligned() }, top);
        // Past the slice end the IPU can change at the service point.
        assert!(read(true, &mut b, &mut slots, 0x1000_2010, access(0x10, 4, 4), 2).is_null());
        // Aligned poll registers return a chain bank. The IPU words live in
        // Banks, so the pointers stay valid only while that Banks does.
        {
            let mut pages = vec![0; 1 << 20];
            pages[(0x1000_2010u32 >> 12) as usize] = 0x1000_2000 | 1;
            pages[(0x1000_b420u32 >> 12) as usize] = 0x1000_b000 | 1;
            let banks = chain::Banks {
                #[cfg(feature = "observe")]
                exit: std::cell::Cell::new(crate::observe::ChainExit::Poll),
                direct: std::ptr::null_mut(), pages: pages.as_ptr(), segments: 0xff, ram: std::ptr::null_mut(),
                stamps: std::ptr::null(), cpu: std::ptr::null_mut(), scratch: std::ptr::null_mut(), trace: false, busy: false, intc, vif, gif, tag,
                ipu_to_qwc: &raw const b.dmac.ch[crate::dmac::CH_IPU_TO].qwc,
                ipu_ctrl: std::cell::Cell::new(0), ipu_bp: std::cell::Cell::new(0), ipu_ready: std::cell::Cell::new(0),
                bus: std::ptr::from_mut(&mut b), samples: slots.as_mut_ptr(), poll: std::ptr::null_mut(), crossing: false, hilo:std::ptr::null_mut(), deadline:0, stalls:std::cell::Cell::new(0) };
            let ctrl = chain::special(&banks, 0x1000_2010, chain::mode(&access(0x10, 4, 4), 5) as u32);
            let bp = chain::special(&banks, 0x1000_2020, chain::mode(&access(0x20, 4, 4), 6) as u32);
            let qwc = chain::special(&banks, 0x1000_b420, chain::mode(&access(0x20, 4, 4), 7) as u32);
            assert!(!ctrl.is_null() && !bp.is_null() && !qwc.is_null());
            assert_eq!(unsafe { ctrl.cast::<u32>().read() }, b.ipu.read(1) as u32);
            assert_eq!(unsafe { bp.cast::<u32>().read() }, b.ipu.read(2) as u32);
            assert_eq!(unsafe { qwc.cast::<u32>().read() }, b.dmac.ch[crate::dmac::CH_IPU_TO].qwc);
        }
        assert!(!read(true, &mut b, &mut slots, 0x1000_b420, access(0x20, 4, 4), 8).is_null());
        // The GIF FIFO pops on reads: never sampled.
        assert!(read(false, &mut b, &mut slots, 0x1000_6000, access(0, 4, 4), 3).is_null());
    }

    #[test]
    fn native_chain_checks_scratchpad_mapping_and_device_status() {
        let mut b=Bus::new();
        let mut c=Cache::new();
        c.enabled=true;
        let mut e=running();
        e.cop0[reg::STATUS]=0; // ERL bypasses TLB entries in kuseg.
        e.tlb[0]=aruanps2_ee::TlbEntry{mask:0x6000,hi:0x70000000,lo0:0x80000006,lo1:0,g:true};
        e.refresh();
        let pc=0x80004000;
        c.entry(pc).hot=12;
        // SW, LW with a different virtual base, LW from a live status port.
        for (i,w) in [0xac220000,0x8c830000,0x8ca60000,0x0000000c].into_iter().enumerate() {
            b.write32(0x4000+i as u32*4,w);
        }
        for i in 1..=4 {
            e.jump(pc);
            e.gpr[1]=0x70003ffc;
            e.gpr[4]=e.gpr[1];
            e.gpr[2]=i;
            e.gpr[5]=0xb000f000;
            b.intc.stat=i as u32+2;
            let end=e.cycles+3;
            assert!(c.run(&mut e,&mut b,end));
            assert_eq!((e.gpr[3],e.gpr[6]),(i,i+2));
        }
        e.tlb[0].lo0 &= !4;
        e.refresh();
        e.jump(pc);
        e.gpr[2]=99;
        let end=e.cycles+3;
        assert!(!c.run(&mut e,&mut b,end));
        assert_eq!(e.scratchpad[0x3ffc],4);
    }

    #[test]
    fn linked_return_poll_matches_steps_and_resamples_after_the_window() {
        let start = 0x80004000;
        let mut b = Bus::new();
        let mut c = Cache::new();
        c.enabled = true;
        // A load with an indirect return, then an early exit and a
        // jump back. A snapshot of the PC alone misses a changing slot.
        for (off, words) in [
            (0x4000, &[0x8c220000, 0x00800008, 0][..]),
            (0x4100, &[0x14400003, 0, 0x08001000, 0, 12][..]),
        ] {
            for (i, &w) in words.iter().enumerate() {
                b.write32(off + 4*i as u32, w);
            }
        }
        let fresh = || {
            let mut e = running();
            e.jump(start);
            e.gpr[1] = 0x80006000;
            e.gpr[4] = 0x80004100;
            e
        };
        for delay in [0, 0x24630001] {
            b.write32(0x4104, delay);
            b.write32(0x6000, 0);
            let mut cpu = fresh();
            let mut check = fresh();
            for pc in [start, start+0x100] { c.entry(pc).hot = 12; }
            for end in [7, 7003] {
                while cpu.cycles < end {
                    if !c.run(&mut cpu, &mut b, end) { cpu.step(&mut b); }
                }
                while check.cycles < end { check.step(&mut b); }
                assert_eq!((cpu.cycles, cpu.pc), (check.cycles, check.pc));
                assert_eq!(cpu.gpr, check.gpr);
            }
            assert_ne!(c.entry(start).link, 0);
            assert_ne!(c.entry(start + 0x100).link, 0);
            b.write32(0x6000, 5);
            // Finish the old sample's test, then read the new word.
            while cpu.pc != start+0x110 && cpu.cycles < 7020 {
                if !c.run(&mut cpu, &mut b, 7020) { cpu.step(&mut b); }
            }
            assert_eq!((cpu.pc, cpu.cycles, cpu.gpr[2]), (start+0x110, 7012, 5));
        }
    }

    #[test]
    fn linked_return_poll_does_not_skip_stores_with_matching_registers() {
        // The helper always returns the same value. Its caller increments
        // a word and clears the temporary before jumping back to the helper.
        let mut b = Bus::new();
        let mut c = Cache::new();
        c.enabled = true;
        let mut cpu = running();
        cpu.jump(0x80004000);
        cpu.gpr[1] = 0x80006000;
        cpu.gpr[4] = 0x80004100;
        for (off, words) in [
            (0x4000, &[0x8c220000, 0x00800008, 0][..]),
            (0x4100, &[0x8c230004, 0x24630001, 0xac230004, 0x08001000, 0x24030000][..]),
        ] {
            for (i, &w) in words.iter().enumerate() {
                b.write32(off + 4*i as u32, w);
            }
            c.entry(0x80000000 + off).hot = 12;
        }
        while cpu.cycles < 8000 {
            if !c.run(&mut cpu, &mut b, 8000) { cpu.step(&mut b); }
        }
        assert_eq!((cpu.cycles, cpu.pc, cpu.gpr[3]), (8000, 0x80004000, 0));
        assert_eq!(b.read32(0x6004), 1000);
    }

    #[test]
    fn linked_status_poll_retires_only_complete_trips() {
        let start = 0x80004000;
        let mut b = Bus::new();
        let mut c = Cache::new();
        let mut e = running();
        c.enabled = true;
        c.entry(start).hot = 12;
        // LW I_STAT, BEQ to the load, LUI to restore its base.
        for (i,w) in [0x8c22f000,0x1040fffe,0x3c011001,0xc].into_iter().enumerate() {
            b.write32(0x4000+i as u32*4,w);
        }
        e.jump(start);
        e.gpr[1] = 0x10010000;
        assert!(c.run(&mut e,&mut b,6));
        assert_ne!(c.entry(start).link,0);
        assert!(c.run(&mut e,&mut b,127));
        assert_eq!((e.pc,e.cycles),(start,126));
        b.intc.raise(crate::intc::INT_VBON);
        assert!(c.run(&mut e,&mut b,129));
        assert_eq!((e.pc,e.gpr[2],e.cycles),(start+12,4,129));
    }

    #[test]
    fn native_bus_windows_recheck_each_slice() {
        let start = 0x80004000;
        let mut b = Bus::new();
        let mut c = Cache::new();
        c.enabled = true;
        b.iop_ram = vec![0; 2 << 20].into_boxed_slice();
        b.rom[0..4].copy_from_slice(&0x76543210u32.to_le_bytes());
        for (addr,op) in [(0xbfc00000,0x8c220000), (0xbc200000,0x8c220000),
                          (0xb2001000,0xdc220000), (0xb2001002,0x94220000),
                          (0xb000f200,0x8c220000)] {
            b.write32(0x4000,op);
            b.write32(0x4004,0x24430001);
            b.write32(0x4008,0x0000000c); // syscall ends block
            *c.entry(start) = Entry { pc: start, hot: 12, ..Entry::default() };
            for n in [12, 27] {
                b.iop_ram[0]=n;
                let mut fast=running();
                let mut slow=running();
                for cpu in [&mut fast,&mut slow] { cpu.jump(start); cpu.gpr[1]=addr; }
                assert!(c.run(&mut fast,&mut b,2));
                slow.step(&mut b);
                slow.step(&mut b);
                assert_eq!(fast.gpr,slow.gpr);
            }
        }
    }



    #[test]
    fn protected_ram_invalidates_mirrored_cpu_dma_and_bulk_writes() {
        let mut b=Bus::new();
        let a=b.ram.protect(0x4000);
        let bstamp=b.ram.protect(0x5000);
        assert_eq!(a,b.ram.protect(0x2004004));
        b.write32(0x2004004,0x24020003);
        assert_ne!(a,b.ram.protect(0x4000));
        assert_eq!(bstamp,b.ram.protect(0x5000));
        b.dma_write(&mut [],0x4005000,[1,2,3,4]);
        assert_ne!(bstamp,b.ram.protect(0x5000));
        let v=b.ram.protect(0x4000);
        b.ram[0x4001]=3;
        assert_ne!(v,b.ram.protect(0x4000));
    }

    #[test]
    fn firmware_links_stop_when_kernel_hooks_are_installed() {
        use crate::kernel::{Kernel, K_RET_THREAD};
        let mut bus = Bus::new();
        let mut jit = Cache::new();
        jit.enabled = true;
        let mut cpu = running();
        let start = 0x8000_4000;
        bus.write32(0x4000, 0x03e0_0008); // jr ra
        bus.write32(0x4004, 0);
        bus.write32(K_RET_THREAD & RAM_MASK, 0x2442_0001);
        bus.write32((K_RET_THREAD & RAM_MASK) + 4, 0x2442_0001);
        bus.write32((K_RET_THREAD & RAM_MASK) + 8, 12);
        jit.entry(start).hot = EE_HOT;
        jit.entry(K_RET_THREAD).hot = EE_HOT;
        cpu.gpr[31] = K_RET_THREAD as u128;
        for firmware in [true, true, false] {
            if !firmware { bus.hle = Some(Box::new(Kernel::new())); }
            cpu.jump(start);
            cpu.gpr[2] = 0;
            let end = cpu.cycles + 4;
            assert!(jit.run(&mut cpu, &mut bus, end));
            assert_ne!(jit.entry(K_RET_THREAD).link, 0);
            if firmware {
                assert_eq!((cpu.pc, cpu.gpr[2]), (K_RET_THREAD + 8, 2));
            } else {
                assert_eq!((cpu.pc, cpu.gpr[2]), (K_RET_THREAD, 0));
            }
        }
    }

    #[test]
    fn boot_boundary_linked_returns_stop_at_kernel_hooks() {
        use crate::kernel::{Kernel, K_IDLE, K_RET_HANDLER, K_RET_THREAD, K_RET_USYS};
        let mut b=Bus::new();
        let mut c=Cache::new();
        c.enabled=true;
        let mut cpu=running();
        let start=0x80004000;
        b.hle=Some(Box::new(Kernel::new()));
        b.write32(0x4000,0x03e00008); // jr ra
        b.write32(0x4004,0x24420001); // addiu v0,v0,1
        c.entry(start).hot=12;
        for hook in [K_RET_THREAD,K_RET_HANDLER,K_RET_USYS,K_IDLE] {
            c.entry(hook).hot=12;
            for _ in 0..2 {
                cpu.jump(start);
                cpu.gpr[31]=hook as u128;
                let before=cpu.cycles;
                assert!(c.run(&mut cpu,&mut b,before+100));
                assert_ne!(c.entry(start).link,0);
                assert_eq!((cpu.pc,cpu.cycles),(hook,before+2));
            }
        }
    }

    #[test]
    fn a_system_call_is_served_without_leaving_the_window() {
        use crate::kernel::Kernel;
        let start = 0x80100000;
        // li v1,1; addiu a0,1; SYSCALL (1 returns 0); addiu a1,1;
        // addiu a2,1; SYSCALL.
        let code = [0x24030001, 0x24840001, 0x0000000c, 0x24a50001, 0x24c60001, 0x0000000c];
        let mut b = Bus::new();
        let mut reference = Bus::new();
        for bus in [&mut b, &mut reference] {
            bus.hle = Some(Box::new(Kernel::new()));
            for (i, w) in code.into_iter().enumerate() { bus.write32(0x100000 + i as u32 * 4, w); }
        }
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        c.entry(start + 8).hot = 255;
        c.entry(start + 12).hot = 12;
        let mut cpu = running();
        cpu.jump(start);
        cpu.gpr[2] = 7;
        // Game code runs with the kernel's Status (no boot vectors).
        cpu.cop0[reg::STATUS] = crate::kernel::STATUS_GAME & !aruanps2_ee::status::IE;
        cpu.refresh();
        let mut check = running();
        check.r = cpu.r.clone();
        assert!(c.run(&mut cpu, &mut b, 1000));
        assert_eq!(cpu.pc, start + 20, "the window must go on after the call");
        while check.pc != start + 20 { check.step(&mut reference); }
        assert_same_ee(&cpu, &check);
        assert_eq!((cpu.gpr[2], cpu.gpr[5], cpu.gpr[6]), (0, 1, 1));
    }

    #[test]
    fn linked_coprocessor_transfers_check_availability_at_entry() {
        use aruanps2_ee::status::{CU1,CU2};
        let mut b=Bus::new();
        let mut c=Cache::new();
        c.enabled=true;
        let mut cpu=running();
        let start=0x80004000;
        // LQC2 vf1,0(a0); SQC2 vf1,16(a0); LWC1 f3,0(a0); SWC1 f3,32(a0).
        for (i,word) in [0xd8810000,0xf8810010,0xc4830000,0xe4830020,12].into_iter().enumerate() {
            b.write32(0x4000+i as u32*4,word);
        }
        c.entry(start).hot=12;
        cpu.gpr[4]=0x80006000;
        cpu.cop0[reg::STATUS]|=CU1|CU2;
        for i in 1..=2 {
            cpu.jump(start);
            b.write32(0x6000,i);
            b.write32(0x600c,i+8);
            let end=cpu.cycles+4;
            assert!(c.run(&mut cpu,&mut b,end));
            assert_ne!(c.entry(start).link,0);
            assert_eq!(b.vu0.vf[1],[i,0,0,i+8]);
            assert_eq!(b.read32(0x601c),i+8);
            assert_eq!(b.read32(0x6020),i);
        }
        for disabled in [CU1,CU2] {
            cpu.jump(start);
            cpu.cop0[reg::STATUS]=(cpu.cop0[reg::STATUS]|CU1|CU2)&!disabled;
            b.write32(0x6000,7);
            let end=cpu.cycles+4;
            assert!(!c.run(&mut cpu,&mut b,end));
            assert_eq!(cpu.pc,start);
            assert_eq!(b.vu0.vf[1][0],2);
        }
    }

    #[test]
    fn chain_observes_store_to_next_target_and_stack_page_change() {
        let mut b=Bus::new();
        let mut c=Cache::new();
        c.enabled=true;
        let mut cpu=running();
        let start=0x80004ff4;
        // SW v0,0(sp); ADDIU sp,sp,4096; ADDIU v1,zero,8.
        for (off,word) in [(0x4ff4,0xafa20000),(0x4ff8,0x27bd1000),(0x4ffc,0x24030008),
                           (0x5000,0x8fa40000),(0x5004,0x24850001),(0x5008,0xc)] {
            b.write32(off,word);
        }
        b.write32(0x7000,41);
        c.entry(start).hot=12;
        c.entry(start+12).hot=12;
        for i in 1..=2 {
            cpu.jump(start);
            cpu.gpr[29]=0x80006000;
            cpu.gpr[2]=30;
            assert!(c.run(&mut cpu,&mut b,i*5));
            assert_eq!(cpu.gpr[5],42);
        }
        cpu.jump(start);
        cpu.gpr[29]=0xa2005000;
        cpu.gpr[2]=0x24040001;
        assert!(c.run(&mut cpu,&mut b,15));
        assert_eq!(cpu.pc,0x80005000);
        assert_eq!(b.read32(0x5000),0x24040001);
        assert!(c.entry(start+12).block.is_none());
    }

    #[test]
    fn tail_transfer_reads_return_register_before_delay_slot() {
        let mut b=Bus::new();
        let mut c=Cache::new();
        c.enabled=true;
        let mut cpu=running();
        let start=0x80004000;
        c.entry(start).hot=12;
        for (off,word) in [(0x4000,0x2402000a),(0x4004,0x08001800),(0x4008,0x24420005),
                           (0x6000,0x24430001),(0x6004,0x03e00008),(0x6008,0x241f0001)] {
            b.write32(off,word);
        }
        for end in [6,12] {
            cpu.jump(start);
            cpu.gpr[31]=0x80007100;
            assert!(c.run(&mut cpu,&mut b,end));
            assert_eq!((cpu.pc,cpu.gpr[3],cpu.gpr[31]),(0x80007100,16,1));
            assert_eq!(c.entry(start).block.as_ref().unwrap().continuation,Some((3,0x80006000)));
        }
    }

    #[test]
    fn native_chain_exits_on_adjacent_untranslated_page() {
        let start=0x80004ff8;
        let mut b=Bus::new();
        let mut c=Cache::new();
        c.enabled=true;
        b.write32(0x4ff8,0x24420001);
        b.write32(0x4ffc,0x24420002);
        b.write32(0x5000,0x24420004);
        b.write32(0x5004,0x24420008);
        b.write32(0x5008,0xc);
        let mut cpu=running();
        cpu.jump(start);
        c.entry(start).hot=12;
        assert!(c.run(&mut cpu,&mut b,2));
        assert_ne!(c.entry(start).link,0);
        // The second page has no compiled target yet. Resume in the
        // ordinary dispatcher, translating this page for the first time.
        c.entry(start+8).hot=12;
        cpu.jump(start);
        assert!(c.run(&mut cpu,&mut b,6));
        assert_eq!((cpu.cycles,cpu.pc,cpu.gpr[2]),(6,start+16,18));
        cpu.jump(start);
        assert!(c.run(&mut cpu,&mut b,10));
        assert_eq!((cpu.cycles,cpu.pc,cpu.gpr[2]),(10,start+16,33));
        b.write32(0x5004,0x24420010);
        cpu.jump(start);
        assert!(c.run(&mut cpu,&mut b,14));
        assert_eq!((cpu.cycles,cpu.pc,cpu.gpr[2]),(12,start+8,36));
    }

    #[test]
    fn call_trace_guards_both_pages_and_respects_the_delay_slot() {
        let start = 0x80004ff8;
        let mut b = Bus::new();
        let mut c = Cache::new();
        c.enabled = true;
        b.write32(0x4ff8, 0x0c001800); // jal 0x80006000
        b.write32(0x4ffc, 0x24020007);
        b.write32(0x6000, 0x24430001);
        b.write32(0x6004, 0x03e00008);
        b.write32(0x6008, 0x24640001);
        let mut cpu = running();
        cpu.jump(start);
        c.entry(start).hot=12;
        assert!(c.run(&mut cpu,&mut b,5));
        assert_eq!(cpu.pc,0x80005000);
        assert_eq!(cpu.gpr[4],9);
        assert_eq!(c.entry(start).block.as_ref().unwrap().continuation, Some((2,0x80006000)));
        cpu.jump(start);
        b.write32(0x6000, 0x24430002);
        assert!(!c.run(&mut cpu,&mut b,10));
        assert_eq!(cpu.pc,start);
        c.entry(start).hot=12;
        assert!(c.run(&mut cpu,&mut b,10));
        assert_eq!(cpu.gpr[4],10);
        cpu.jump(start);
        assert!(c.run(&mut cpu,&mut b,13));
        assert_eq!((cpu.pc,cpu.cycles),(0x80006000,12));
    }

    #[test]
    fn idle_iop_branch_preserves_a_split_delay_slot() {
        let mut c=Cache::new();
        c.enabled=true;
        let mut cpu=aruanps2_iop::Iop::new();
        let mut ram=vec![0u8;4096];
        ram[..4].copy_from_slice(&0x1000ffffu32.to_le_bytes());
        for end in [16,17] {
            cpu.jump_to(0);
            cpu.cycles=0;
            c.entry(0).hot=32;
            assert!(c.iop_run(&mut cpu,&mut ram,&[],end));
            assert_eq!(cpu.in_delay,end==17);
            assert_eq!(cpu.cycles,end);
            assert_eq!((cpu.pc,cpu.next_pc), if end==17 {(4,0)} else {(0,4)});
        }
        assert!(c.iop_run(&mut cpu,&mut ram,&[],18));
        assert_eq!((cpu.pc,cpu.next_pc,cpu.in_delay),(0,4,false));
        assert!(c.iop_run(&mut cpu,&mut ram,&[],19));
        ram[4]=1;
        assert!(!c.iop_run(&mut cpu,&mut ram,&[],20));
        assert!(cpu.in_delay);
    }

    #[test]
    fn short_successor_uses_the_remaining_budget_and_rechecks_code() {
        let start = 0x8000_4000;
        let target = start + 0x40;
        let mut b = Bus::new();
        let mut c = Cache::new();
        c.enabled = true;
        let mut cpu = running();
        cpu.gpr[8] = target as u128;
        b.write32(0x4000, 0x0100_0008); // jr t0
        b.write32(0x4004, 0);
        for i in 0..8 { b.write32(0x4040 + 4 * i, 0x2421_0001); }
        b.write32(0x4060, 12);
        c.entry(target).hot = EE_HOT;
        cpu.jump(target);
        assert!(c.run(&mut cpu, &mut b, 8));
        assert_ne!(c.entry(target).link, 0);
        assert_eq!(c.entry(target).link_min, 8);
        for left in (2..=8).rev() {
            // A newly compiled predecessor reaches the cached successor
            // through Rust with a partially consumed issue budget.
            *c.entry(start) = Entry { pc: start, hot: EE_HOT, ..Default::default() };
            cpu.jump(start);
            cpu.gpr[1] = 0;
            let end = cpu.cycles + 2 + left;
            assert!(c.run(&mut cpu, &mut b, end));
            assert_eq!((cpu.cycles, cpu.pc, cpu.gpr[1]), (end, target + 4 * left as u32, left as u128));
        }
        b.write32(0x4040, 0x2421_0002);
        *c.entry(start) = Entry { pc: start, hot: EE_HOT, ..Default::default() };
        cpu.jump(start);
        let end = cpu.cycles + 5;
        assert!(c.run(&mut cpu, &mut b, end));
        assert_eq!((cpu.pc, cpu.gpr[1]), (target, 2));
        assert_eq!(c.entry(target).link, 0);
    }

    #[test]
    fn taken_link_chains_to_hot_target_then_requests_one_slow_step() {
        let start=0x80004000;
        let mut b=Bus::new();
        let mut c=Cache::new();
        c.enabled=true;
        let mut cpu=running();
        cpu.jump(start);
        cpu.gpr[1]=1;
        for (n,w) in [0x14200004,0x24020007,0x24430001,0x24640002,12,
                      0x24450001,0x24a60001,12].into_iter().enumerate() {
            b.write32(0x4000 + n as u32*4,w);
        }
        c.entry(start).hot=12;
        c.entry(start+20).hot=12;
        assert!(!c.run_slice(&mut cpu,&mut b,8));
        assert_eq!((cpu.pc,cpu.cycles,cpu.gpr[6]),(start+28,4,9));
        assert_eq!(cpu.gpr[3],0);
    }

    #[test]
    fn linked_branch_executes_delay_and_retires_only_selected_path() {
        for taken in [true,false] {
            let mut b = Bus::new();
            let start = 0x80004000;
            let mut c = Cache::new();
            c.enabled = true;
            c.entry(start).hot = 12;
            let mut cpu = running();
            cpu.jump(start);
            cpu.r.gpr[1] = taken as u128;
            for (n,w) in [0x14200004,0x24020007,0x24430001,0x24640002,12].into_iter().enumerate() {
                b.write32(0x4000 + n as u32*4,w);
            }
            assert!(c.run(&mut cpu,&mut b,4));
            assert_eq!(cpu.gpr32(2),7);
            assert_eq!(cpu.gpr32(4),if taken {0} else {10});
            assert_eq!(cpu.cycles,if taken {2} else {4});
            assert_eq!(cpu.pc,start + if taken {20} else {16});
            assert_eq!(c.entry(start).block.as_ref().unwrap().words.len(),16);
        }
    }

    #[test]
    fn multiple_exits_preserve_live_values_delays_and_cost() {
        let start = 0x80004000;
        for extra in [0x24420001, 0x00401025, 0x0040100b] {
            for (one,three,cycles,target,value) in [(1,1,2,32,7),(0,1,5,40,9),(0,0,7,28,12)] {
                let mut b = Bus::new();
                let mut c = Cache::new();
                c.enabled = true;
                c.entry(start).hot = 12;
                let mut cpu = running();
                cpu.jump(start);
                cpu.r.gpr[1] = one;
                cpu.r.gpr[3] = three;
                // The MOVN case forces a handoff to generic native emission.
                for (n,w) in [0x14200007,0x24020007,extra,0x14600006,0x24420002,
                              0x24420001,0x24420002,12].into_iter().enumerate() {
                    b.write32(0x4000+n as u32*4,w);
                }
                assert!(c.run(&mut cpu,&mut b,7));
                assert_eq!(c.entry(start).block.as_ref().unwrap().words.len(),28);
                assert_eq!(cpu.pc,start+target);
                assert_eq!(cpu.cycles,cycles);
                assert_eq!(cpu.gpr32(2),value + u32::from(one==0 && extra==0x24420001));
            }
        }
    }

    #[test]
    fn linked_loop_retires_partial_last_iteration_after_stores() {
        let start=0x80004000;
        let mut b=Bus::new();
        let mut c=Cache::new();
        c.enabled=true;
        c.entry(start).hot=12;
        let mut cpu=running();
        cpu.jump(start);
        cpu.gpr[1]=7;
        cpu.gpr[4]=0x80006000;
        for (n,w) in [0x2421ffff,0x10200005,0x24420001,0xac820000,0x1000fffb,0,12]
            .into_iter().enumerate() {
            b.write32(0x4000+n as u32*4,w);
        }
        assert!(c.run(&mut cpu,&mut b,128));
        let block=c.entry(start).block.as_ref().unwrap();
        assert!(block.repeat && block.linked);
        assert_eq!(cpu.pc,start+28);
        assert_eq!(cpu.cycles,39);
        assert_eq!(cpu.gpr32(2),7);
        assert_eq!(b.read32(0x6000),6);
    }

    #[test]
    fn linked_signed_branch_reads_before_delay_write() {
        for (opcode, value, taken) in [(0x04200004, -1i64, true), (0x04210004, -1, false),
                                      (0x04200004, 0, false), (0x04210004, 0, true)] {
            let start = 0x80004000;
            let mut b = Bus::new();
            let mut c = Cache::new();
            c.enabled = true;
            c.entry(start).hot = 12;
            let mut cpu = running();
            cpu.jump(start);
            cpu.r.gpr[1] = value as u128;
            for (n,w) in [opcode,0x24210001,0x24220007,0x24430001,12].into_iter().enumerate() {
                b.write32(0x4000+n as u32*4,w);
            }
            assert!(c.run(&mut cpu,&mut b,4));
            assert!(c.entry(start).block.as_ref().unwrap().linked);
            assert_eq!(cpu.gpr32(1),(value+1) as u32);
            assert_eq!(cpu.gpr32(3),if taken {0} else {(value+9) as u32});
            assert_eq!(cpu.pc,start + if taken {20} else {16});
        }
    }

    #[test]
    fn interleaved_streams_stop_before_a_mirrored_code_store() {
        let start = 0x80004000;
        let mut b = Bus::new();
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        let mut cpu = running();
        cpu.jump(start);
        cpu.gpr[2] = 0xa0003ff0;
        // Descending pairs of source words, ascending destination pairs.
        // The source crosses a page after one iteration, the destination
        // enters the mirrored code page after two.
        for (i,w) in [0x8c230004,0xac430000,0x8c240000,0xac440004,
                      0x2421fff8,0x1000fffa,0x24420008].into_iter().enumerate() {
            b.write32(0x4000+i as u32*4,w);
        }
        cpu.gpr[1] = 0x80007000;
        for i in 0..4 { b.write32(0x6ff8+i*4, i+10); }
        assert!(c.run(&mut cpu,&mut b,70));
        let compiled = c.entry(start).block.as_ref().unwrap();
        assert!(compiled.stream);
        assert_eq!(compiled.access.len(),2);
        assert_eq!((cpu.pc,cpu.cycles),(start,14));
        assert_eq!(cpu.gpr32(2),0xa0004000);
        assert_eq!(b.read32(0x4000),0x8c230004);
        assert_eq!([0,4,8,12].map(|i| b.read32(0x3ff0+i)),[13,12,11,10]);
    }

    #[test]
    fn two_base_loop_keeps_overlapping_load_store_order() {
        let start = 0x80004000;
        let mut b = Bus::new();
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        let mut cpu = running();
        cpu.jump(start);
        cpu.gpr[1] = 0x80006000;
        cpu.gpr[2] = 0x80006004;
        cpu.gpr[4] = 5;
        for (n,w) in [0x8c230000,0xac430000,0x24210004,0x2484ffff,
                      0x1480fffb,0x24420004,12].into_iter().enumerate() {
            b.write32(0x4000+n as u32*4,w);
        }
        b.write32(0x6000,0xabcd);
        assert!(c.run(&mut cpu,&mut b,300));
        assert!(c.entry(start).block.as_ref().unwrap().stream);
        assert_eq!((cpu.pc,cpu.cycles),(start+24,30));
        for n in 1..=5 { assert_eq!(b.read32(0x6000+n*4),0xabcd); }
    }

    #[test]
    fn native_stream_revalidates_on_entry_to_code_page() {
        for delta in [4i32, -4] {
            let start = 0x80004000;
            let mut b = Bus::new();
            let mut c = Cache::new();
            c.enabled = true;
            c.entry(start).hot = 12;
            let mut cpu = running();
            cpu.jump(start);
            let edge = if delta > 0 { 0x4000 } else { 0x4ffc };
            cpu.r.gpr[1] = (0xa0000000u32 + edge).wrapping_sub((delta*4) as u32) as u128;
            cpu.r.gpr[2] = 123;
            for (n,w) in [0xac220000,0x24210000 | delta as u16 as u32,0x1000fffd,0].into_iter().enumerate() {
                b.write32(0x4000+n as u32*4,w);
            }
            assert!(c.run(&mut cpu,&mut b,16));
            assert_eq!(c.entry(start).block.as_ref().unwrap().access[0].step as i32,delta);
            assert_eq!(cpu.pc,start);
            assert_eq!(cpu.gpr32(1),0xa0000000+edge);
            for j in 1..=4 {assert_eq!(b.read32(edge.wrapping_sub((delta*j) as u32)),123);}
            assert!(!c.run(&mut cpu,&mut b,32));
            assert_ne!(b.read32(edge),123);
        }
    }

    #[test]
    fn linked_memory_respects_branch_and_checks_aliases() {
        for taken in [true,false] {
            let start=0x80004000;
            let mut b=Bus::new();
            let mut c=Cache::new();
            c.enabled=true;
            c.entry(start).hot=12;
            let mut cpu=running();
            cpu.jump(start);
            cpu.r.gpr[1]=0x80006000;
            b.write32(0x6000,taken as u32);
            for (n,w) in [0x8c220000,0x14400003,0x24030009,0xac230004,12].into_iter().enumerate() {
                b.write32(0x4000+n as u32*4,w);
            }
            assert!(c.run(&mut cpu,&mut b,4));
            assert!(c.entry(start).block.as_ref().unwrap().linked);
            assert_eq!(cpu.gpr32(3),9);
            assert_eq!(b.read32(0x6004),if taken {0} else {9});
            assert_eq!(cpu.cycles,if taken {3} else {4});
            cpu.jump(start);
            cpu.r.gpr[1]=0xa0004000;
            let end=cpu.cycles+4;
            assert!(!c.run(&mut cpu,&mut b,end));
        }
    }

    #[test]
    fn native_translation_matches_fault_checked_path() {
        let cpu = running();
        for va in [0,0x70000001,0x80000000,0x9fffffff,0xbfc00010,0xffffffff] {
            for store in [true,false] {
                assert_eq!(cpu.native_address(va,store),cpu.block_data_address(va,store));
            }
        }
    }

    #[test]
    fn scalar_allocation_spills_and_aliases_match_interpreter() {
        let start = 0x80004000;
        let mut b = Bus::new();
        let mut c = Cache::new();
        c.enabled = true;
        let mut cpu = running();
        let mut reference = running();
        let mut seed = 193u32;
        for pass in 0..192 {
            cpu.jump(start);
            reference.jump(start);
            for r in 1..10 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let value = ((seed as u128)<<96) | (seed as i32 as i64 as u64 as u128);
                cpu.r.gpr[r]=value;
                reference.r.gpr[r]=value;
            }
            for n in 0..20 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let rs = (seed%10)<<21;
                let rt = ((seed>>8)%10)<<16;
                let rd = ((seed>>16)%10)<<11;
                let w = match seed>>30 {
                    0 => [9u32,25,12,13,14,10,11][n as usize%7]<<26 | rs | rt | seed&65535,
                    1 => rt | rd | (seed&31)<<6 | [0,2,3,56,58,59,60,62,63][n as usize%9],
                    _ => rs|rt|rd|[33,35,45,47,36,37,38,39,42,43][n as usize%10],
                };
                b.write32(0x4000+n*4,w);
            }
            b.write32(0x4050,12);
            *c.entry(start) = Entry { pc:start,hot:12,link_min:0,link:0,block:None,stamps:[0;2] };
            let end = cpu.cycles+20;
            assert!(c.run(&mut cpu,&mut b,end));
            for _ in 0..20 { reference.step(&mut b); }
            assert_eq!(cpu.r.gpr,reference.r.gpr,"case {pass}");
        }
    }

    #[test]
    fn live_registers_cross_direct_loads_and_stores() {
        let start=0x80004000;
        let mut c=Cache::new();
        c.enabled=true;
        c.entry(start).hot=12;
        let mut b=Bus::new();
        let mut cpu=running();
        cpu.jump(start);
        cpu.r.gpr[1]=0x80006000;
        b.write32(0x6000,0x7fff_ffff);
        for (n,op) in [0x8c220000,0x24430001,0xac230004,0x8c240004,0x00822821,0xac250008,12].into_iter().enumerate() {
            b.write32(0x4000+n as u32*4,op);
        }
        assert!(c.run(&mut cpu,&mut b,6));
        assert_eq!(cpu.pc,start+24);
        assert_eq!(cpu.r.gpr[4] as u64,0xffff_ffff_8000_0000);
        assert_eq!(b.read32(0x6008),u32::MAX);
    }

    #[test]
    fn direct_window_checks_page_and_code_alias() {
        let mut b = Bus::new();
        let mut cpu = running();
        let mut c = Cache::new();
        c.enabled = true;
        let start = 0x80004000;
        c.entry(start).hot=12;
        b.write32(0x4000,0x8c220000);
        b.write32(0x4004,0xac220004);
        b.write32(0x4008,12);
        b.write32(0x6000,0x12345678);
        cpu.jump(start);
        // A store into the block's own page through the uncached alias.
        cpu.r.gpr[1]=0xa0004000;
        assert!(!c.run(&mut cpu,&mut b,2));
        assert_eq!(cpu.pc,start);
        cpu.r.gpr[1]=0xa0006000;
        assert!(c.run(&mut cpu,&mut b,2));
        assert_eq!(b.read32(0x6004),0x12345678);
        assert_eq!(c.entry(start).block.as_ref().unwrap().access.len(),1);
        // The span across the page boundary into the next RAM page.
        b.write32(0x5ffc,0xcafe_f00d);
        cpu.jump(start);
        cpu.r.gpr[1]=0x80005ffc;
        let end=cpu.cycles+2;
        assert!(c.run(&mut cpu,&mut b,end));
        assert_eq!(b.read32(0x6000),0xcafe_f00d);
    }

    #[test]
    fn slab_reuse_preserves_live_blocks() {
        let mut a = Arena::default();
        let first = a.install(vec![0xc3; Arena::SLAB]).unwrap();
        let second = a.install(vec![0xc3]).unwrap();
        assert_ne!(first.slab,second.slab);
        let slot = first.slab;
        drop(first);
        let third = a.install(vec![0xc3;Arena::SLAB-4]).unwrap();
        assert_eq!(third.slab,slot);
        assert!(a.address(&second).is_some());
        assert!(a.address(&third).is_some());
    }

    #[test]
    fn adjusted_load_base_and_forwarded_result() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        let mut b = Bus::new();
        let mut cpu = running();
        cpu.jump(start);
        cpu.r.gpr[1] = 0x80001000;
        b.write32(0,0x24210004);
        b.write32(4,0x8c220000);
        b.write32(8,0x24430001);
        b.write32(12,0x0000000c);
        b.write32(0x1004,5);
        assert!(c.run(&mut cpu,&mut b,3));
        assert_eq!(cpu.gpr32(3),6);
        assert_eq!(cpu.pc,start+12);
    }

    #[test]
    fn a_pointer_chasing_load_is_compiled_on_its_own_and_matches_the_interpreter() {
        // lw r2,0(r2); lw r2,0(r2); addiu r3,r2,1; then a stop word.
        let start = 0x8000_4000;
        let program = [0x8c42_0000u32, 0x8c42_0000, 0x2443_0001, 0x0000_000c];
        let setup = |b: &mut Bus, cpu: &mut Ee| {
            for (k, w) in program.iter().enumerate() {
                b.write32(0x4000 + 4 * k as u32, *w);
            }
            b.write32(0x5000, 0x8000_5100);
            b.write32(0x5100, 41);
            cpu.jump(start);
            cpu.r.gpr[2] = 0x8000_5000;
        };
        let mut b = Bus::new();
        let mut cpu = running();
        setup(&mut b, &mut cpu);
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        let end = cpu.cycles + 16;
        assert!(c.run(&mut cpu, &mut b, end));
        // The first load alone (its successor's address comes from it) is
        // a compiled block that ran natively, not left to the interpreter.
        let slot = cache_index(start);
        assert!(c.entries[slot].pc == start && c.entries[slot].block.is_some());
        assert_eq!(cpu.pc, start + 4);
        // The rest as the machine runs it: native when it can, else a step.
        while cpu.pc != start + 12 {
            let end = cpu.cycles + 16;
            if !c.run(&mut cpu, &mut b, end) {
                cpu.step(&mut b);
            }
        }
        let mut rb = Bus::new();
        let mut reference = running();
        setup(&mut rb, &mut reference);
        while reference.pc != start + 12 {
            reference.step(&mut rb);
        }
        assert_eq!(cpu.gpr32(3), 42);
        assert_eq!(cpu.pc, reference.pc);
        assert_eq!(cpu.r.gpr, reference.r.gpr);
        assert_eq!(cpu.cycles, reference.cycles);
    }

    #[test]
    fn unaligned_transfers_match_the_interpreter() {
        if !std::is_x86_feature_detected!("bmi2") { return; }
        let start = 0x8000_4000u32;
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        // LDL, LDR, SDL, SDR, LWL, LWR, SWL, SWR rt=r3, base r2; then
        // ADDIU r4,r4,1 and a stop.
        for op in [0x1Au32, 0x1B, 0x2C, 0x2D, 0x22, 0x26, 0x2A, 0x2E] {
            for k in 0..8u32 {
                for imm in [0u32, 3, 7, 0xFFF9] {
                    let program = [op << 26 | 2 << 21 | 3 << 16 | imm, 0x2484_0001, 0x0000_000c];
                    let memory: Vec<u32> = (0..16).map(|_| next() as u32).collect();
                    let value = (next() as u128) << 64 | next() as u128;
                    let setup = |b: &mut Bus, cpu: &mut Ee| {
                        for (n, w) in program.iter().enumerate() {
                            b.write32(0x4000 + 4 * n as u32, *w);
                        }
                        for (n, w) in memory.iter().enumerate() {
                            b.write32(0x5000 + 4 * n as u32, *w);
                        }
                        cpu.jump(start);
                        cpu.r.gpr[2] = (0x8000_5018 + k) as i32 as i64 as u64 as u128;
                        cpu.r.gpr[3] = value;
                    };
                    let (mut b, mut cpu) = (Bus::new(), running());
                    setup(&mut b, &mut cpu);
                    let mut c = Cache::new();
                    c.enabled = true;
                    c.entry(start).hot = 12;
                    let end = cpu.cycles + 16;
                    assert!(c.run(&mut cpu, &mut b, end), "op {op:X} k {k} imm {imm:X}");
                    let slot = cache_index(start);
                    assert!(c.entries[slot].block.is_some(), "not compiled: op {op:X}");
                    assert_eq!(cpu.pc, start + 8, "not native: op {op:X} k {k} imm {imm:X}");
                    let (mut rb, mut reference) = (Bus::new(), running());
                    setup(&mut rb, &mut reference);
                    while reference.pc != start + 8 {
                        reference.step(&mut rb);
                    }
                    let case = format!("op {op:X} k {k} imm {imm:X}");
                    assert_eq!(cpu.r.gpr, reference.r.gpr, "{case}");
                    assert_eq!(cpu.cycles, reference.cycles, "{case}");
                    for n in 0..16u32 {
                        assert_eq!(b.read32(0x5000 + 4 * n), rb.read32(0x5000 + 4 * n), "{case} word {n}");
                    }
                }
            }
        }
    }

    #[test]
    fn an_unaligned_transfer_in_a_delay_slot_keeps_the_branch_target() {
        if !std::is_x86_feature_detected!("bmi2") { return; }
        let start = 0x8000_4000u32;
        // addiu r4,r4,1; bne r4,r0,+3 (to start+20); ldl/sdl/lwr/swl
        // r3,7(r2) in the delay slot; stop; stop; addiu r5,r5,1; stop.
        for (op, taken) in [(0x1Au32, true), (0x2C, true), (0x1A, false), (0x2C, false),
            (0x26, true), (0x2A, true), (0x26, false), (0x2A, false)] {
            let program = [0x2484_0001u32, 0x1480_0003, op << 26 | 2 << 21 | 3 << 16 | 7,
                0x0000_000c, 0x0000_000c, 0x24a5_0001, 0x0000_000c];
            let setup = |b: &mut Bus, cpu: &mut Ee| {
                for (n, w) in program.iter().enumerate() {
                    b.write32(0x4000 + 4 * n as u32, *w);
                }
                for n in 0..8u32 {
                    b.write32(0x5000 + 4 * n, 0x0102_0304u32.wrapping_mul(n + 3));
                }
                cpu.jump(start);
                cpu.r.gpr[2] = 0x8000_5003u32 as i32 as i64 as u64 as u128;
                cpu.r.gpr[3] = 0x1122_3344_5566_7788;
                // Not taken: r4 becomes 0 after the increment.
                cpu.r.gpr[4] = if taken { 0 } else { u64::MAX as u128 };
            };
            let stop = if taken { start + 24 } else { start + 12 };
            let (mut b, mut cpu) = (Bus::new(), running());
            setup(&mut b, &mut cpu);
            let mut c = Cache::new();
            c.enabled = true;
            c.entry(start).hot = 12;
            c.entry(start + 20).hot = 12;
            let mut guard = 0;
            while cpu.pc != stop {
                let end = cpu.cycles + 32;
                if !c.run(&mut cpu, &mut b, end) {
                    cpu.step(&mut b);
                }
                guard += 1;
                assert!(guard < 64, "op {op:X} taken {taken} pc {:08X}", cpu.pc);
            }
            let (mut rb, mut reference) = (Bus::new(), running());
            setup(&mut rb, &mut reference);
            while reference.pc != stop {
                reference.step(&mut rb);
            }
            assert_eq!(cpu.r.gpr, reference.r.gpr, "op {op:X} taken {taken}");
            for n in 0..8u32 {
                assert_eq!(b.read32(0x5000 + 4 * n), rb.read32(0x5000 + 4 * n));
            }
        }
    }

    #[test]
    fn unaligned_pairs_and_mixed_accesses_match_the_interpreter() {
        if !std::is_x86_feature_detected!("bmi2") { return; }
        let start = 0x8000_4000u32;
        let w = |op: u32, rt: u32, imm: u32| op << 26 | 2 << 21 | rt << 16 | imm;
        let programs: [[u32; 5]; 7] = [
            // lwl r3,3(r2); lwr r3,0(r2): an unaligned word load
            [w(0x22, 3, 3), w(0x26, 3, 0), 0x2484_0001, 0x0000_000c, 0],
            // swl r3,3(r2); swr r3,0(r2): an unaligned word store
            [w(0x2A, 3, 3), w(0x2E, 3, 0), 0x2484_0001, 0x0000_000c, 0],
            // a word copy: store pair, then load pair from the same bytes
            [w(0x2A, 3, 3), w(0x2E, 3, 0), w(0x22, 6, 3), w(0x26, 6, 0), 0x0000_000c],
            // ldl r3,7(r2); ldr r3,0(r2): an unaligned doubleword load
            [w(0x1A, 3, 7), w(0x1B, 3, 0), 0x2484_0001, 0x0000_000c, 0],
            // sdl r3,7(r2); sdr r3,0(r2): an unaligned doubleword store
            [w(0x2C, 3, 7), w(0x2D, 3, 0), 0x2484_0001, 0x0000_000c, 0],
            // lw r5,8(r7) (aligned base, same bytes) beside the store pair
            [0x23 << 26 | 7 << 21 | 5 << 16 | 8, w(0x2C, 3, 15), w(0x2D, 3, 8), 0x2484_0001, 0x0000_000c],
            // store pair, then load pair from the same bytes into r6
            [w(0x2C, 3, 7), w(0x2D, 3, 0), w(0x1A, 6, 7), w(0x1B, 6, 0), 0x0000_000c],
        ];
        for (p, program) in programs.iter().enumerate() {
            let stop = start + 4 * program.iter().position(|&x| x == 0x0000_000c).unwrap() as u32;
            for k in 0..8u32 {
                let setup = |b: &mut Bus, cpu: &mut Ee| {
                    for (n, x) in program.iter().enumerate() {
                        b.write32(0x4000 + 4 * n as u32, *x);
                    }
                    for n in 0..16u32 {
                        b.write32(0x5000 + 4 * n, 0x9E37_79B9u32.wrapping_mul(n + 1 + k));
                    }
                    cpu.jump(start);
                    cpu.r.gpr[2] = (0x8000_5010 + k) as i32 as i64 as u64 as u128;
                    cpu.r.gpr[3] = 0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210;
                    cpu.r.gpr[6] = 0x5555_5555_5555_5555_AAAA_AAAA_AAAA_AAAA;
                    cpu.r.gpr[7] = 0x8000_5010u32 as i32 as i64 as u64 as u128;
                };
                let (mut b, mut cpu) = (Bus::new(), running());
                setup(&mut b, &mut cpu);
                let mut c = Cache::new();
                c.enabled = true;
                c.entry(start).hot = 12;
                let end = cpu.cycles + 32;
                assert!(c.run(&mut cpu, &mut b, end), "program {p} k {k}");
                assert_eq!(cpu.pc, stop, "not native: program {p} k {k}");
                let (mut rb, mut reference) = (Bus::new(), running());
                setup(&mut rb, &mut reference);
                while reference.pc != stop {
                    reference.step(&mut rb);
                }
                assert_eq!(cpu.r.gpr, reference.r.gpr, "program {p} k {k}");
                assert_eq!(cpu.cycles, reference.cycles, "program {p} k {k}");
                for n in 0..16u32 {
                    assert_eq!(b.read32(0x5000 + 4 * n), rb.read32(0x5000 + 4 * n), "program {p} k {k} word {n}");
                }
            }
        }
    }

    #[test]
    fn an_unaligned_transfer_in_a_jump_delay_slot_keeps_the_jump_target() {
        if !std::is_x86_feature_detected!("bmi2") { return; }
        let start = 0x8000_4000u32;
        // addiu r4,r4,1; j / jr r31 to start+20; ldl or sdl r3,7(r2) in the
        // delay slot; two stops; addiu r5,r5,1 (the target); stop.
        for jump in [0x0800_1005u32, 0x03e0_0008] {
            for op in [0x1Au32, 0x2C] {
                let program = [0x2484_0001u32, jump, op << 26 | 2 << 21 | 3 << 16 | 7,
                    0x0000_000c, 0x0000_000c, 0x24a5_0001, 0x0000_000c];
                let setup = |b: &mut Bus, cpu: &mut Ee| {
                    for (n, w) in program.iter().enumerate() {
                        b.write32(0x4000 + 4 * n as u32, *w);
                    }
                    for n in 0..8u32 {
                        b.write32(0x5000 + 4 * n, 0x0102_0304u32.wrapping_mul(n + 3));
                    }
                    cpu.jump(start);
                    cpu.r.gpr[2] = 0x8000_5003u32 as i32 as i64 as u64 as u128;
                    cpu.r.gpr[3] = 0x1122_3344_5566_7788;
                    cpu.r.gpr[31] = (start + 20) as i32 as i64 as u64 as u128;
                };
                let (mut b, mut cpu) = (Bus::new(), running());
                setup(&mut b, &mut cpu);
                let mut c = Cache::new();
                c.enabled = true;
                c.entry(start).hot = 12;
                let end = cpu.cycles + 32;
                assert!(c.run(&mut cpu, &mut b, end));
                // The block ran natively through the jump and its delay slot.
                assert_eq!(cpu.pc, start + 20, "jump {jump:08X} op {op:X}");
                let (mut rb, mut reference) = (Bus::new(), running());
                setup(&mut rb, &mut reference);
                while reference.pc != start + 20 {
                    reference.step(&mut rb);
                }
                assert_eq!(cpu.r.gpr, reference.r.gpr, "jump {jump:08X} op {op:X}");
                for n in 0..8u32 {
                    assert_eq!(b.read32(0x5000 + 4 * n), rb.read32(0x5000 + 4 * n));
                }
            }
        }
    }

    #[test]
    fn dependent_vector_suffix_matches_interpreter() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        let mut b = Bus::new();
        let mut reference = Bus::new();
        let mut cpu = running();
        let mut check = running();
        for (e, bus) in [(&mut cpu,&mut b),(&mut check,&mut reference)] {
            e.jump(start);
            e.cop0[reg::STATUS] |= aruanps2_ee::status::CU2;
            bus.vu0.vf[2] = [1f32.to_bits();4];
            bus.write32(0,0x4be21068);
            bus.write32(4,0x4be108ec);
            bus.write32(8,0x0000000c);
        }
        assert!(c.run(&mut cpu,&mut b,2));
        check.step(&mut reference);
        check.step(&mut reference);
        assert!(cpu.cycles>2);
        assert_eq!(cpu.cycles,check.cycles);
        assert_eq!(cpu.pc,check.pc);
        assert_eq!(cpu.cop0,check.cop0);
        assert_eq!(b.vu0.vf,reference.vu0.vf);
    }

    /// A caller at 0x4000 that calls the user page 0x0010_0000 for ever:
    /// the callee adds the constant in its page to r2.
    fn calling_user_code() -> (Bus, Ee, impl Fn(&mut Ee, u32)) {
        let mut b = Bus::new();
        for (i, w) in [0x0c040000u32, 0x24630001, 0x08001000, 0].into_iter().enumerate() {
            b.write32(0x4000 + 4 * i as u32, w); // jal; addiu r3,1; j caller
        }
        for (page, w) in [(0x20000, 0x24420001u32), (0x30000, 0x24420100)] {
            b.write32(page, w); // addiu r2,r2,1 or 0x100
            b.write32(page + 4, 0xac820000); // sw r2,0(r4)
            b.write32(page + 8, 0x03e00008); // jr ra
            b.write32(page + 12, 0);
        }
        let map = |e: &mut Ee, pa: u32| {
            // `jal` and `j` stay in their 256 MiB: both run at user addresses.
            let lo = |pa: u32| pa >> 12 << 6 | 6;
            e.tlb[0] = aruanps2_ee::TlbEntry { mask: 0, hi: 0x10_0000, lo0: lo(pa), lo1: lo(pa + 0x1000), g: true };
            e.tlb[1] = aruanps2_ee::TlbEntry { mask: 0, hi: 0x4000, lo0: lo(0x4000), lo1: lo(0x5000), g: true };
            e.refresh();
        };
        let mut e = running();
        map(&mut e, 0x20000);
        e.gpr[4] = 0x8005_0000;
        e.jump(0x4000);
        (b, e, map)
    }

    #[test]
    fn links_look_again_when_the_mapping_changes() {
        let (mut b, mut e, map) = calling_user_code();
        let mut c = Cache::new();
        c.enabled = true;
        let mut go = |e: &mut Ee, b: &mut Bus| {
            let end = e.cycles + 800;
            while e.cycles < end { if !c.run(e, b, end) { e.step(b); } }
            c.entries[cache_index(0x10_0000)].link
        };
        for _ in 0..40 { go(&mut e, &mut b); }
        // The same address, other code: no byte of RAM changed.
        for (pa, step) in [(0x30000, 0x100), (0x20000, 1), (0x30000, 0x100)] {
            map(&mut e, pa);
            e.jump(0x4000);
            let (r2, r3) = (e.gpr[2], e.gpr[3]);
            go(&mut e, &mut b);
            assert_eq!(e.gpr[2] - r2, (e.gpr[3] - r3) * step, "{pa:x}");
        }
        map(&mut e, 0x20000);
        e.jump(0x4000);
        assert_ne!(go(&mut e, &mut b), 0, "linked again at its own place");
    }

    #[test]
    fn linked_code_in_user_mode_cannot_reach_kernel_addresses() {
        let (mut b, mut e, _) = calling_user_code();
        let mut c = Cache::new();
        c.enabled = true;
        let mut go = |e: &mut Ee, b: &mut Bus, cycles: u64| {
            let end = e.cycles + cycles;
            while e.cycles < end { if !c.run(e, b, end) { e.step(b); } }
        };
        // The callee alone, returning to itself: first in kernel mode with a
        // kernel address, then in user mode with one of its own.
        e.gpr[31] = 0x10_0000;
        e.jump(0x10_0000);
        for _ in 0..40 { go(&mut e, &mut b, 800); }
        assert_ne!(b.read32(0x50000), 0);
        e.cop0[reg::STATUS] |= aruanps2_ee::status::KSU_USER;
        e.gpr[4] = 0x5800;
        e.refresh();
        for _ in 0..4 { go(&mut e, &mut b, 800); }
        assert_ne!(b.read32(0x5800), 0);
        b.write32(0x50000, 7);
        e.gpr[4] = 0x8005_0000;
        e.jump(0x10_0000);
        go(&mut e, &mut b, 8);
        assert_eq!(b.read32(0x50000), 7);
        assert_ne!(e.cop0[reg::STATUS] & aruanps2_ee::status::EXL, 0, "an address error");
    }

    #[test]
    fn links_checked_under_erl_do_not_count_without_it() {
        let (mut b, mut e, map) = calling_user_code();
        let mut c = Cache::new();
        c.enabled = true;
        let mut go = |e: &mut Ee, b: &mut Bus| {
            let end = e.cycles + 800;
            while e.cycles < end { if !c.run(e, b, end) { e.step(b); } }
        };
        // Under ERL user addresses are physical ones: other code again.
        b.write32(0x10_0000, 0x24421000); // addiu r2,r2,0x1000
        b.write32(0x10_0004, 0x03e00008);
        b.write32(0x10_0008, 0);
        b.write32(0x6_0000, 0x4086_6000); // mtc0 r6,Status: both tables stay
        let erl = |e: &mut Ee, b: &mut Bus, on: bool| {
            let status = e.cop0[reg::STATUS] & !aruanps2_ee::status::ERL;
            e.gpr[6] = (status | if on { aruanps2_ee::status::ERL } else { 0 }) as u128;
            e.jump(0x8006_0000);
            e.step(b);
            assert_eq!(e.native_map_id().is_none(), on);
        };
        map(&mut e, 0x10_0000);
        for _ in 0..40 { go(&mut e, &mut b); }
        // From now on ERL chooses between two mappings that both stay.
        map(&mut e, 0x20000);
        for on in [false, true, false, true, false] {
            erl(&mut e, &mut b, on);
            e.jump(0x4000);
            let (r2, r3) = (e.gpr[2], e.gpr[3]);
            for _ in 0..4 { go(&mut e, &mut b); }
            assert_eq!(e.gpr[2] - r2, (e.gpr[3] - r3) * if on { 0x1000 } else { 1 }, "ERL {on}");
        }
    }

    #[test]
    fn a_page_written_by_linked_code_can_become_code() {
        let (mut b, mut e, _) = calling_user_code();
        let mut c = Cache::new();
        c.enabled = true;
        let mut go = |e: &mut Ee, b: &mut Bus, cycles: u64| {
            let end = e.cycles + cycles;
            while e.cycles < end { if !c.run(e, b, end) { e.step(b); } }
        };
        // The callee, returning to itself, writes to 0x50000 until it is
        // linked and the page has a table entry.
        e.gpr[31] = 0x10_0000;
        e.jump(0x10_0000);
        for _ in 0..40 { go(&mut e, &mut b, 800); }
        for n in 0..4u128 {
            // Code there, next to the word written: li r5,n; j self.
            b.write32(0x50000 + 4, 0x24050010 + n as u32);
            b.write32(0x50000 + 8, 0x08014001);
            b.write32(0x50000 + 12, 0);
            e.jump(0x8005_0004);
            for _ in 0..40 { go(&mut e, &mut b, 90); }
            assert_eq!(e.gpr[5], 0x10 + n);
            // The callee now replaces that instruction itself.
            e.gpr[2] = 0x24050070 + n;
            e.gpr[4] = 0x8005_0004;
            e.jump(0x10_0000);
            e.gpr[31] = 0x8005_0004;
            for _ in 0..3 { go(&mut e, &mut b, 90); }
            assert_eq!(e.gpr[5], 0x71 + n, "round {n}");
            e.gpr[4] = 0x8005_0000;
            e.gpr[31] = 0x10_0000;
            e.jump(0x10_0000);
            for _ in 0..4 { go(&mut e, &mut b, 800); }
        }
    }

    #[test]
    fn poll_reloaded_base_requires_matching_first_address() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        let mut b = Bus::new();
        let mut cpu = running();
        cpu.jump(start);
        cpu.gpr[1] = 0x80020000;
        b.write32(0, 0x8c220000); // lw r2,0(r1)
        b.write32(4, 0x1040fffe); // beq r2,zero,start
        b.write32(8, 0x3c018001); // lui r1,0x8001
        b.write32(0x10000, 42);
        assert!(c.run(&mut cpu, &mut b, 90));
        assert_eq!((cpu.pc, cpu.cycles, cpu.gpr[2]), (start + 12, 6, 42));
        cpu.jump(start);
        b.write32(0x10000, 0);
        assert!(c.run(&mut cpu, &mut b, 96));
        assert_eq!((cpu.pc, cpu.cycles), (start, 96));
    }

    #[test]
    fn native_status_reads_keep_independent_samples_and_resample() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        let mut b = Bus::new();
        let mut cpu = running();
        cpu.gpr[1] = 0x1000f000;
        cpu.gpr[4] = 0x1000f010;
        b.intc.raise(crate::intc::INT_VBON);
        for (i,w) in [0x8c220000,0x8c830000,0x00432825,0x0000000c].into_iter().enumerate() {
            b.write32(i as u32*4,w);
        }
        for mask in [0,8] {
            b.write32(0x1000f010,mask);
            cpu.jump(start);
            let end=cpu.cycles+3;
            assert!(c.run(&mut cpu,&mut b,end));
            assert_eq!((cpu.gpr[2],cpu.gpr[3],cpu.gpr[5]),(4,mask as u128,4|mask as u128));
        }
    }

    #[test]
    fn ipu_register_reads_run_natively_and_match_the_interpreter() {
        // The shape of a movie player's command poll: ld CMD, ld TOP,
        // lw BP, lw CTRL with ALU work between them, then a SYSCALL.
        let code = [0xdc220000u32, 0x3c081234, 0xdc250030, 0x35080005,
            0x8c260020, 0x24090001, 0x8c230010, 0x0000000c];
        let busy_fdec = |b: &mut Bus| { b.ipu.write(0, 4 << 28); };
        let idle_with_data = |b: &mut Bus| {
            b.ipu.write(0, 0);
            for q in 0..3u128 { b.ipu.feed(0x0123_4567_89ab_cdef_0011_2233_4455_6677 ^ q << 9); }
        };
        for setup in [&busy_fdec as &dyn Fn(&mut Bus), &idle_with_data] {
            let start = 0x80000000;
            let mut c = Cache::new();
            c.enabled = true;
            c.entry(start).hot = 12;
            let mut b = Bus::new();
            let mut reference = Bus::new();
            let mut cpu = running();
            let mut check = running();
            for (e, bus) in [(&mut cpu, &mut b), (&mut check, &mut reference)] {
                e.jump(start);
                e.gpr[1] = crate::bus::IPU_CMD as u128;
                for (i, w) in code.into_iter().enumerate() { bus.write32(i as u32 * 4, w); }
                setup(bus);
            }
            assert!(c.run(&mut cpu, &mut b, 7), "the block must run natively");
            for _ in 0..7 { check.step(&mut reference); }
            assert_eq!((cpu.pc, cpu.cycles), (check.pc, check.cycles));
            assert_eq!(cpu.gpr, check.gpr);
        }
    }

    #[test]
    fn ram_work_before_a_device_access_runs_natively_up_to_it() {
        // sd, daddu, sd, daddu, then a device access, then a SYSCALL.
        // Before, a device store at the end made every earlier instruction
        // single-step through the interpreter, one dispatch each.
        let device_store = 0xac250010; // sw r5,0x10(r1): IPU_CTRL
        let device_load = 0x8ce60000; // lw r6,0(r7): GIF FIFO, not sampled
        for device in [device_store, device_load] {
            let start = 0x80000000;
            let mut c = Cache::new();
            c.enabled = true;
            c.entry(start).hot = 12;
            let mut b = Bus::new();
            let mut cpu = running();
            cpu.jump(start);
            cpu.gpr[1] = crate::bus::IPU_CMD as u128;
            cpu.gpr[2] = 0x1111_2222_3333_4444;
            cpu.gpr[3] = 0x0101_0101_0101_0101;
            cpu.gpr[4] = 0x80001000;
            cpu.gpr[7] = 0x1000_6000;
            for (i, w) in [0xfc820000, 0x0043102d, 0xfc820008, 0x0043102d, device, 0x0000000c]
                .into_iter().enumerate() {
                b.write32(i as u32 * 4, w);
            }
            assert!(c.run(&mut cpu, &mut b, 64));
            assert_eq!((cpu.pc, cpu.cycles), (start + 16, 4));
            assert_eq!(b.read64(0x1000), 0x1111_2222_3333_4444);
            assert_eq!(b.read64(0x1008), 0x1212_2323_3434_4545);
            assert_eq!(cpu.gpr[2], 0x1313_2424_3535_4646);
        }
    }

    #[test]
    fn a_block_cut_at_a_register_write_every_time_is_split_there() {
        // addiu r4; sw r5,0x10(r1): GIF_CTRL; addiu r4 x2; j 0x40; nop
        // 0x40: j start; nop
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        let mut b = Bus::new();
        let mut cpu = running();
        cpu.jump(start);
        cpu.gpr[1] = 0x1000_2ff0;
        for (i, w) in [0x24840001, 0xac250010, 0x24840001, 0x24840001, 0x08000010, 0].into_iter().enumerate() {
            b.write32(i as u32 * 4, w);
        }
        b.write32(0x40, 0x08000000);
        let mut dispatches = Vec::new();
        for turn in 0..4 * CUTS as u64 {
            let (from, mut n) = (cpu.cycles, 0);
            while cpu.cycles < from + 8 {
                if !c.run(&mut cpu, &mut b, from + 8) { cpu.step(&mut b); }
                n += 1;
            }
            dispatches.push(n);
            assert_eq!((cpu.pc, cpu.gpr[4] as u64), (start, 3 * (turn + 1)));
        }
        let head = c.entry(start).block.as_deref().unwrap();
        assert_eq!((head.words.len(), head.device), (2 * 4, true), "the block ends behind the write");
        assert!(dispatches.last() < dispatches.iter().skip(20).next(), "{dispatches:?}");
    }

    #[test]
    fn a_span_across_a_page_runs_natively_unless_it_reaches_the_code() {
        // sw r2,0xf00(r1); sw r3,0x1100(r1) share one span across a page
        // boundary; addiu r4,r4,1; optionally mult r5,r6 (a timed block
        // takes the general path); then SYSCALL. Before, every such span
        // sent its block to the interpreter one instruction at a time.
        for timed in [false, true] {
            let mut words = vec![0xac220f00, 0xac231100, 0x24840001];
            if timed { words.push(0x00a60018); }
            words.push(0x0000000c);
            let n = words.len() as u32 - 1;
            // (code address, r1): the span is 0x80010f00..=0x80011103, or
            // reaches into the code page at 0x80001000.
            for (start, base, native) in [(0x8000_0000u32, 0x8001_0000u32, true), (0x8000_1000, 0x8000_0000, false)] {
                let mut c = Cache::new();
                c.enabled = true;
                c.entry(start).hot = 12;
                let mut b = Bus::new();
                let mut cpu = running();
                cpu.jump(start);
                cpu.gpr[1] = base as u128;
                cpu.gpr[2] = 0x1234_5678;
                cpu.gpr[3] = 0x9abc_def0;
                cpu.gpr[5] = 3;
                cpu.gpr[6] = 5;
                for (i, &w) in words.iter().enumerate() {
                    b.write32((start & 0x1fff_ffff) + i as u32 * 4, w);
                }
                let what = format!("timed {timed} start {start:08X}");
                assert_eq!(c.run(&mut cpu, &mut b, 64), native, "{what}");
                if native {
                    assert_eq!((cpu.pc, cpu.cycles), (start + 4 * n, n as u64), "{what}");
                    assert_eq!(b.read32((base & 0x1fff_ffff) + 0xf00), 0x1234_5678, "{what}");
                    assert_eq!(b.read32((base & 0x1fff_ffff) + 0x1100), 0x9abc_def0, "{what}");
                    assert_eq!(cpu.gpr[4], 1, "{what}");
                } else {
                    assert_eq!((cpu.pc, cpu.cycles), (start, 0), "{what}");
                }
            }
        }
    }

    #[test]
    fn a_linked_span_follows_each_page_to_its_own_place() {
        let mut b = Bus::new();
        // lw r2,0xf00(r1); lw r3,0x1100(r1); j self; addiu r4,r4,1
        for (i, w) in [0x8c220f00u32, 0x8c231100, 0x08001000, 0x24840001].into_iter().enumerate() {
            b.write32(0x4000 + 4 * i as u32, w);
        }
        let mut e = running();
        // Two neighbouring user pages that are none in RAM.
        let lo = |pa: u32| pa >> 12 << 6 | 6;
        e.tlb[0] = aruanps2_ee::TlbEntry { mask: 0, hi: 0x20_0000, lo0: lo(0x5_0000), lo1: lo(0x7_0000), g: true };
        e.refresh();
        for (at, v) in [(0x5_0000, 1), (0x5_0200, 2), (0x5_0f00, 3), (0x5_1100, 4), (0x7_0100, 5)] { b.write32(at, v); }
        let mut c = Cache::new();
        c.enabled = true;
        let mut go = |e: &mut Ee, b: &mut Bus| {
            let end = e.cycles + 800;
            while e.cycles < end { if !c.run(e, b, end) { e.step(b); } }
        };
        // Within the first page until the block is linked, then across.
        e.gpr[1] = 0x1f_f100;
        e.jump(0x8000_4000);
        for _ in 0..40 { go(&mut e, &mut b); }
        assert_eq!((e.gpr[2], e.gpr[3]), (1, 2));
        e.gpr[1] = 0x20_0000;
        go(&mut e, &mut b);
        assert_eq!((e.gpr[2], e.gpr[3]), (3, 5));
    }

    #[test]
    fn status_poll_folds_lui_and_observes_next_interrupt() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        let mut b = Bus::new();
        let mut cpu = running();
        cpu.jump(start);
        b.write32(0, 0x3c011001); // lui r1,0x1001
        b.write32(4, 0x8c22f000); // lw r2,-4096(r1)
        b.write32(8, 0x1040fffd);
        b.write32(12, 0);
        assert!(c.run(&mut cpu, &mut b, 128));
        assert_eq!((cpu.pc,cpu.cycles), (start,128));
        b.intc.raise(crate::intc::INT_VBON);
        assert!(c.run(&mut cpu, &mut b, 132));
        assert_eq!((cpu.pc,cpu.gpr[2]), (start+16,4));
    }

    #[test]
    fn ram_poll_rechecks_memory_and_keeps_delay_slot_side_effects() {
        let start = 0x80000000;
        for delay in [0, 0x24630001] {
            let mut c = Cache::new();
            c.enabled = true;
            c.entry(start).hot = 12;
            let mut b = Bus::new();
            let mut cpu = running();
            cpu.jump(start);
            cpu.gpr[1] = 0x80001000;
            b.write32(0, 0x8c220000); // lw r2,0(r1)
            b.write32(4, 0x1040fffe); // beq r2,zero,start
            b.write32(8, delay);
            assert!(c.run(&mut cpu, &mut b, 60));
            assert_eq!((cpu.pc, cpu.cycles), (start, 60));
            assert_eq!(cpu.gpr[3], if delay == 0 { 0 } else { 20 });
            b.write32(0x1000, 1);
            assert!(c.run(&mut cpu, &mut b, 63));
            assert_eq!((cpu.pc, cpu.gpr[2]), (start + 12, 1));
        }
    }

    #[test]
    fn floating_compare_branches_match_interpreter() {
        let start = 0x80000000;
        let mut b = Bus::new();
        let mut c = Cache::new();
        c.enabled = true;
        for branch in 0..4 {
            b.write32(0, 0x46020834); // c.lt.s f1,f2
            b.write32(4, 0x45000003 | (branch << 16));
            b.write32(8, 0x24210001);
            for x in [0x80000000, 0xbf800000, 1, 0xff800000] {
                let mut native = running();
                let mut reference = running();
                for cpu in [&mut native, &mut reference] {
                    cpu.jump(start);
                    cpu.cop0[reg::STATUS] |= aruanps2_ee::status::CU1;
                    cpu.fpr[1] = x;
                    cpu.fpr[2] = 0;
                }
                *c.entry(start) = Entry { pc: start, hot: 12, ..Entry::default() };
                assert!(c.run(&mut native, &mut b, 3));
                while reference.cycles < native.cycles { reference.step(&mut b); }
                assert_eq!((native.pc, native.fcr31, native.gpr[1]),
                    (reference.pc, reference.fcr31, reference.gpr[1]));
            }
        }
    }

    #[test]
    fn resumed_delay_uses_the_saved_target_and_preserves_faults() {
        let mut b = Bus::new();
        let mut cache = Cache::new();
        cache.enabled = true;
        for word in [0, 0x2421ffff, 0x34220004, 0x3c028000, 12] {
            b.write32(0x4000, 0x10000009);
            b.write32(0x4004, word);
            let (mut fast, mut slow) = (running(), running());
            for e in [&mut fast, &mut slow] {
                e.jump(0x80004000);
                e.gpr[1] = 1 << 109;
                e.step(&mut b);
                assert!(e.in_delay);
            }
            slow.step(&mut b);
            assert_eq!(cache.run(&mut fast, &mut b, 2), word != 12);
            if word == 12 { fast.step(&mut b); }
            assert_same_ee(&fast, &slow);
        }
    }

    #[test]
    fn short_ee_prefix_needs_no_link_target() {
        let mut arena = Arena::default();
        let bytes = [0x2421_0001u32, 0x2421_0001].map(u32::to_le_bytes).concat();
        let prefix = measured(&mut None, &mut arena, 0x8000_4000, 0x4000, &bytes, Target::Prefix).unwrap();
        let full = measured(&mut None, &mut arena, 0x8000_4000, 0x4000, &bytes, Target::Ee).unwrap();
        assert_eq!(prefix.code.unwrap().link, 0);
        assert_ne!(full.code.unwrap().link, 0);
    }

    #[test]
    fn first_short_window_reuses_hot_code_without_interpreting_the_tail() {
        let start = 0x80000000;
        let mut cache = Cache::new();
        cache.enabled = true;
        let mut b = Bus::new();
        let mut cpu = running();
        for i in 0..8 { b.write32(i * 4, 0x24210001); } // addiu r1,r1,1
        b.write32(32, 12);
        cache.entry(start).hot = EE_HOT;
        for n in [8, 5, 3] {
            cpu.jump(start);
            cpu.gpr[1] = 0;
            let end = cpu.cycles + n;
            assert!(cache.run(&mut cpu, &mut b, end));
            assert_eq!((cpu.cycles, cpu.pc, cpu.gpr[1]), (end, start + n as u32 * 4, n as u128));
        }
    }

    #[test]
    fn hot_prefix_stops_before_unpaired_branch_and_invalidates() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        let mut b = Bus::new();
        let mut cpu = running();
        b.write32(0, 0x24210001); // addiu r1,r1,1
        b.write32(4, 0x24210001);
        b.write32(8, 0x1000fffd);
        b.write32(12, 0x24210001);
        for _ in 0..ADMIT as u32 + 90 {
            cpu.jump(start);
            let end = cpu.cycles + 3;
            cpu.gpr[1] = 0;
            if c.run(&mut cpu, &mut b, end) {
                assert_eq!((cpu.pc, cpu.gpr[1]), (start + 8, 2));
            }
        }
        assert_eq!(cpu.gpr[1], 2);
        cpu.jump(start);
        b.write32(0, 0x24210002);
        let end = cpu.cycles + 3;
        assert!(!c.run(&mut cpu, &mut b, end));
    }

    fn assert_same_ee(a: &Ee, b: &Ee) {
        let (mut x, mut y) = (aruan_snap::Writer::new(), aruan_snap::Writer::new());
        a.save(&mut x);
        b.save(&mut y);
        assert!(x.buf == y.buf, "EE registers or pipeline state differ");
    }

    #[test]
    fn both_integer_dividers_and_dependent_reads_match() {
        let pc = 0x80004000;
        let mut bus = Bus::new();
        let mut cache = Cache::new();
        cache.enabled = true;
        for word in [0x0022001a, 0x0022001b, 0x7022001a, 0x7022001b] {
            for (n, d) in [(0, 0), (3, 0), (u32::MAX, 0), (0x80000000, u32::MAX),
                           (0x80000001, 7), (1234567, 33), (17, u32::MAX)] {
                let bank = word & 0x70000000;
                for (i, op) in [word, 0x24630001, bank | 0x2012, 0x24850001, 12].into_iter().enumerate() {
                    bus.write32(0x4000 + i as u32 * 4, op);
                }
                let (mut fast, mut slow) = (running(), running());
                for cpu in [&mut fast, &mut slow] {
                    cpu.jump(pc);
                    cpu.gpr[1] = n as u128;
                    cpu.gpr[2] = d as u128;
                    cpu.hi = u128::MAX;
                    cpu.lo = !0x11223344u128;
                }
                for at in [pc, pc + 8] {
                    *cache.entry(at) = Entry { pc: at, hot: 12, ..Default::default() };
                }
                assert!(cache.run(&mut fast, &mut bus, 2));
                for _ in 0..2 { slow.step(&mut bus); }
                assert_same_ee(&fast, &slow);
                // The wait would cross the horizon. No reservation may leak.
                assert!(!cache.run(&mut fast, &mut bus, 4));
                assert_same_ee(&fast, &slow);
                assert!(cache.run(&mut fast, &mut bus, 40));
                for _ in 0..2 { slow.step(&mut bus); }
                assert_same_ee(&fast, &slow);
            }
        }
    }

    #[test]
    fn branch_delay_addi_overflow_retries_pair_with_precise_epc() {
        let start = 0x80004000;
        let mut b = Bus::new();
        let mut cache = Cache::new();
        cache.enabled = true;
        for branch in [0x14200003, 0x10200003] {
            b.write32(0x4000, 0x24630001); // addiu r3,r3,1
            b.write32(0x4004, branch);     // bne or beq r1,r0
            b.write32(0x4008, 0x20210001); // addi r1,r1,1
            b.write32(0x400c, 12);
            b.write32(0x4014, 12);
            *cache.entry(start) = Entry { pc: start, hot: 12, ..Default::default() };
            for input in [0, 1, i32::MAX] {
                let (mut fast, mut slow) = (running(), running());
                for e in [&mut fast, &mut slow] {
                    e.jump(start);
                    e.gpr[1] = input as u128;
                }
                assert!(cache.run(&mut fast, &mut b, 3));
                if input == i32::MAX {
                    assert_eq!((fast.cycles, fast.pc), (1, start + 4));
                    fast.step(&mut b);
                    fast.step(&mut b);
                }
                for _ in 0..3 { slow.step(&mut b); }
                assert_same_ee(&fast, &slow);
            }
        }
    }

    #[test]
    fn divider_first_use_matches_interpreter_even_on_annul() {
        let start = 0x80004000;
        let mut b = Bus::new();
        let mut cache = Cache::new();
        cache.enabled = true;
        // DIV.S f3,f1,f2 followed by an independent ADD.S and the
        // consumer MFC1 r4,f3. BEQL with unequal arguments annuls it.
        for (gap, annul) in [(0, false), (3, false), (7, false), (10, false), (1, true)] {
            b.write32(0x4000, 0x460208c3);
            b.write32(0x4004, 0x46020940);
            for j in 0..gap {
                b.write32(0x4008 + j*4, if annul { 0x50200001 } else { 0x24630001 });
            }
            b.write32(0x4008 + gap*4, 0x44041800);
            b.write32(0x400c + gap*4, 12);
            let (mut fast, mut slow) = (running(), running());
            for e in [&mut fast, &mut slow] {
                e.jump(start);
                e.cop0[reg::STATUS] |= aruanps2_ee::status::CU1;
                e.gpr[1] = 1;
                e.fpr[1] = 6f32.to_bits();
                e.fpr[2] = 2f32.to_bits();
                e.step(&mut b);
            }
            let pc = start + 4;
            *cache.entry(pc) = Entry { pc, hot: 12, ..Default::default() };
            for _ in 0..gap+2-u32::from(annul) { slow.step(&mut b); }
            assert!(cache.run(&mut fast, &mut b, 40));
            assert_same_ee(&fast, &slow);
        }
    }

    #[test]
    fn native_plzcw_counts_two_sign_runs_in_place() {
        if !std::is_x86_feature_detected!("lzcnt") { return; }
        let pc = 0x80004000;
        let mut b = Bus::new();
        let mut cache = Cache::new();
        cache.enabled = true;
        b.write32(0x4000, 0x70200804); // plzcw r1,r1
        b.write32(0x4004, 0x24220001);
        b.write32(0x4008, 12);
        *cache.entry(pc) = Entry { pc, hot: 12, ..Default::default() };
        for x in [0u64, !0, 0xffff_ffff_0000_0000, 0x8000_0000_7fff_ffff,
                  0x7fff_fffc_ffff_fffe, 0x00ff_0000_f000_0001, 0x4000_0000_0000_0002] {
            let (mut fast, mut slow) = (running(), running());
            for e in [&mut fast, &mut slow] {
                e.jump(pc);
                e.gpr[1] = (0x12345678u128 << 64) | x as u128;
            }
            assert!(cache.run(&mut fast, &mut b, 2));
            slow.step(&mut b);
            slow.step(&mut b);
            assert_same_ee(&fast, &slow);
        }
    }

    #[test]
    fn stable_masked_control_poll_rechecks_after_slice() {
        let start = 0x80004000;
        let mut b = Bus::new();
        let mut cache = Cache::new();
        cache.enabled = true;
        for (i,w) in [0x48412800,0x30210020,0x1420fffd,0,12].into_iter().enumerate() {
            b.write32(0x4000 + 4*i as u32, w);
        }
        cache.entry(start).hot = 12;
        let (mut fast, mut slow) = (running(), running());
        for e in [&mut fast, &mut slow] {
            e.jump(start);
            e.cop0[reg::STATUS] |= aruanps2_ee::status::CU2;
        }
        for (status, count) in [(0x21, 1024), (0x01, 4)] {
            b.ctc2(5, status);
            let end = fast.cycles + count;
            let mut horizon = end + 128;
            assert!(cache.run_window(&mut fast, &mut b, end, &mut horizon));
            for _ in 0..count { slow.step(&mut b); }
            assert_same_ee(&fast, &slow);
        }
    }

    #[test]
    fn native_cfc2_poll_stops_and_resamples_at_device_boundary() {
        let start = 0x80004000;
        let mut b = Bus::new();
        let mut cache = Cache::new();
        cache.enabled = true;
        b.write32(0x4000, 0x48412800); // cfc2 r1,vi5
        b.write32(0x4004, 0x1420fffe); // bne r1,r0,start
        b.write32(0x4008, 0x20420001); // addi r2,r2,1
        b.write32(0x400c, 12);
        *cache.entry(start) = Entry { pc: start, hot: 12, ..Default::default() };
        let (mut fast, mut slow) = (running(), running());
        for e in [&mut fast, &mut slow] {
            e.jump(start);
            e.cop0[reg::STATUS] |= aruanps2_ee::status::CU2;
        }
        for (status, count) in [(1, 21), (0, 3)] {
            b.ctc2(5, status);
            let end = fast.cycles + count;
            let mut horizon = end + 128;
            assert!(cache.run_window(&mut fast, &mut b, end, &mut horizon));
            for _ in 0..count { slow.step(&mut b); }
            assert_same_ee(&fast, &slow);
        }
    }

    #[test]
    fn native_cfc2_samples_at_each_service_slice_and_checks_cu2() {
        let pc = 0x80004000;
        let mut b = Bus::new();
        let mut cache = Cache::new();
        cache.enabled = true;
        // Interlocked CFC2 r1,vi5 then addiu r2,r1,1
        b.write32(0x4000, 0x48412801);
        b.write32(0x4004, 0x24220001);
        b.write32(0x4008, 12);
        *cache.entry(pc) = Entry { pc, hot: 12, ..Default::default() };
        for v in [17, 0x8001, 0xffff] {
            b.ctc2(5, v);
            let (mut fast, mut slow) = (running(), running());
            for e in [&mut fast, &mut slow] {
                e.jump(pc);
                e.cop0[reg::STATUS] |= aruanps2_ee::status::CU2;
                e.gpr[1] = !0;
            }
            let mut horizon = 50;
            assert!(cache.run_window(&mut fast, &mut b, 2, &mut horizon));
            assert_eq!(horizon, 2);
            slow.step(&mut b);
            slow.step(&mut b);
            assert_same_ee(&fast, &slow);
        }
        let mut disabled = running();
        disabled.jump(pc);
        disabled.cop0[reg::STATUS] &= !aruanps2_ee::status::CU2;
        assert!(!cache.run(&mut disabled, &mut b, 2));
        disabled.cop0[reg::STATUS] |= aruanps2_ee::status::CU2;
        b.vu0.start(0);
        assert!(!cache.run(&mut disabled, &mut b, 2), "interlock while VU0 runs");
    }

    #[test]
    fn a_block_runs_up_to_its_interlock_while_vu0_runs() {
        let pc = 0x80004000;
        let mut b = Bus::new();
        let mut cache = Cache::new();
        cache.enabled = true;
        // Cold Fear: matrix set-up between VCALLMS and the QMFC2.I that
        // waits for the program.
        for (i, word) in [0x24A50001u32, 0x24A60002, 0x8CA70000, 0x24E80003, 0x4822B801, 0x24490001, 12].into_iter().enumerate() {
            b.write32(0x4000 + 4 * i as u32, word);
        }
        *cache.entry(pc) = Entry { pc, hot: 12, ..Default::default() };
        for running_vu0 in [false, true] {
            let (mut fast, mut slow) = (running(), running());
            for e in [&mut fast, &mut slow] {
                e.jump(pc);
                e.gpr[5] = 0x8000_4FFF;
                e.cop0[reg::STATUS] |= aruanps2_ee::status::CU2;
            }
            if running_vu0 { b.vu0.start(0); }
            let steps = if running_vu0 { 4 } else { 6 };
            let end = fast.cycles + 100;
            let mut horizon = end;
            cache.run_window(&mut fast, &mut b, end, &mut horizon);
            assert_eq!(fast.pc, pc + 4 * steps, "VU0 running: {running_vu0}");
            for _ in 0..steps { slow.step(&mut b); }
            assert_same_ee(&fast, &slow);
        }
    }

    #[test]
    fn divider_suffix_observes_writes_and_stalls_across_deadline() {
        let pc = 0x80004000;
        let mut bus = Bus::new();
        let mut cache = Cache::new();
        cache.enabled = true;
        for op in [3, 4, 0x16] {
            for bits in [0u32, 0x40000000, 0xc0000000, 0x7fffffff] {
                for (i, word) in [0x44811000, 0x460208c0 | op, 0x460208c3, 12].into_iter().enumerate() {
                    bus.write32(0x4000 + i as u32 * 4, word);
                }
                let (mut fast, mut slow) = (running(), running());
                for cpu in [&mut fast, &mut slow] {
                    cpu.jump(pc);
                    cpu.cop0[reg::STATUS] |= aruanps2_ee::status::CU1;
                    cpu.gpr[1] = bits as u128;
                    cpu.fpr[1] = 0x40400000;
                }
                for at in [pc, pc + 8] {
                    *cache.entry(at) = Entry { pc: at, hot: 12, ..Default::default() };
                }
                assert!(cache.run(&mut fast, &mut bus, 2));
                assert!(cache.run(&mut fast, &mut bus, 3));
                for _ in 0..3 { slow.step(&mut bus); }
                assert_same_ee(&fast, &slow);
            }
        }
    }

    #[test]
    fn native_chain_hilo_interlocks_match_step_at_deadlines() {
        let start = 0x8000_4000;
        for pipe in [0, 0x7000_0000] {
            for (op, next) in [(0x0022_1818, 0x0000_2012), (0x0022_001b, 0x0000_2012),
                               (0x0022_1818, 0x0020_0011), (0x0022_001b, 0x0020_0013)] {
                let mut bus = Bus::new();
                let mut jit = Cache::new();
                jit.enabled = true;
                for (i,word) in [0x2421_0001,op | pipe,next | pipe,0x2485_0001,12].into_iter().enumerate() {
                    bus.write32(0x4000 + 4*i as u32,word);
                }
                jit.entry(start).hot = 12;
                jit.entry(start+8).hot = 12;
                for budget in std::iter::once(64).chain(2..50) {
                    let (mut fast,mut reference) = (running(),running());
                    for e in [&mut fast,&mut reference] {
                        e.jump(start);
                        e.gpr[1] = 92;
                        e.gpr[2] = 3;
                    }
                    // Stop at the same boundary on every repetition, even
                    // once the trailing syscall would become a hot entry.
                    jit.entry(start+16).hot = 0;
                    jit.run(&mut fast,&mut bus,budget);
                    assert_ne!(jit.entry(start).link,0);
                    assert_ne!(jit.entry(start+8).link,0);
                    for _ in 0..4 {
                        if reference.pc == fast.pc { break; }
                        reference.step(&mut bus);
                    }
                    let (mut x, mut y) = (aruan_snap::Writer::new(), aruan_snap::Writer::new());
                    fast.save(&mut x);
                    reference.save(&mut y);
                    let diff: Vec<_> = x.buf.iter().zip(&y.buf).enumerate().filter(|(_, (a,b))| a!=b).take(16).collect();
                    assert!(diff.is_empty(), "op={op:x} pipe={pipe:x} budget={budget} pc={:x} cycles={}/{} diff={diff:?}", fast.pc,fast.cycles,reference.cycles);
                    if budget == 64 { assert_eq!(fast.pc,start+16); }
                }
            }
        }
    }

    #[test]
    fn timed_ops_preserve_issue_clock_and_hilo_halves() {
        let start=0x80004000;
        let mut b=Bus::new();
        let mut c=Cache::new();
        c.enabled=true;
        for word in [0x00221818,0x00221819,0x70221818,0x70221819,
                     0x00200011,0x00200013,0x70200011,0x70200013,
                     0x1810,0x1812,0x70001810,0x70001812,0x40034800,0x40036000] {
            b.write32(0x4000,0x24210001);
            b.write32(0x4004,word);
            b.write32(0x4008,0x24640001);
            b.write32(0x400c,0x0000000c);
            *c.entry(start)=Entry{pc:start,hot:12,..Default::default()};
            let (mut fast,mut slow)=(running(),running());
            for e in [&mut fast,&mut slow] {
                e.jump(start);
                e.gpr[1]=0x80000003;
                e.gpr[2]=0xffffffff;
                e.gpr[3]=u128::MAX;
                e.hi=0x1234_5678_9abc_def0_fedc_ba98_7654_3210;
                e.lo=!e.hi;
            }
            assert!(c.run(&mut fast,&mut b,3));
            for _ in 0..3 { slow.step(&mut b); }
            assert_eq!(fast.gpr,slow.gpr,"{word:x}");
            assert_eq!((fast.hi,fast.lo,fast.pc,fast.cycles),(slow.hi,slow.lo,slow.pc,slow.cycles));
            b.write32(0x400c,0x2812|(word&0x70000000));
            assert_eq!(fast.step(&mut b),slow.step(&mut b));
            assert_eq!(fast.gpr,slow.gpr);
        }
    }

    #[test]
    fn native_count_loop_rechecks_each_trip_and_stops_at_compare() {
        let start = 0x80004000;
        let mut b = Bus::new();
        // mfc0 t0,Count / bne t0,t1,head / addiu t2,t2,1
        for (i,w) in [0x40084800,0x1509fffe,0x254a0001,12].into_iter().enumerate() {
            b.write32(0x4000 + 4*i as u32,w);
        }
        let mut cache = Cache::new();
        cache.enabled = true;
        cache.entry(start).hot = 12;
        for exit in [6, 90] {
            let mut fast = running();
            fast.jump(start);
            fast.cop0[reg::COUNT] = u32::MAX - 2;
            fast.cop0[reg::COMPARE] = 15;
            fast.gpr[9] = exit;
            let mut reference = running();
            reference.r = fast.r.clone();
            assert!(cache.run(&mut fast, &mut b, 60));
            assert!(cache.entry(start).block.as_ref().unwrap().repeat);
            for _ in 0..if exit == 6 { 12 } else { 18 } { reference.step(&mut b); }
            assert_same_ee(&fast, &reference);
            assert_eq!(fast.cop0,reference.cop0);
        }
    }

    #[test]
    fn speculative_device_store_does_not_block_earlier_branch() {
        let start = 0x80004000;
        let mut b = Bus::new();
        // Taken BEQ skips the MMIO store. Keep the NOP delay slot.
        for (i,w) in [0x11090002,0,0xad6a0000,12].into_iter().enumerate() {
            b.write32(0x4000+4*i as u32,w);
        }
        let mut cache = Cache::new();
        cache.enabled = true;
        cache.entry(start).hot = 12;
        let mut fast = running();
        fast.gpr[11] = 0xb000f000;
        for x in [0,1] {
            fast.jump(start);
            fast.gpr[8]=x;
            let mut reference = running();
            reference.r = fast.r.clone();
            let end = fast.cycles + 32;
            assert!(cache.run(&mut fast,&mut b,end));
            reference.step(&mut b);
            reference.step(&mut b);
            assert_same_ee(&fast,&reference);
        }
    }

    #[test]
    fn countdown_stops_on_zero_or_timer_and_preserves_high_half() {
        let start=0x80000000;
        let mut b=Bus::new();
        b.write32(0,0x2421ffff);
        b.write32(4,0x1420fffe);
        b.write32(8,0);
        b.write32(12,0x0000000c);
        let mut c=Cache::new();
        c.enabled=true;
        c.entry(start).hot=12;
        for (initial,expected,cycles,next) in [(0,-4,12,0),(1,0,3,12),(4,0,12,12),(5,1,12,0)] {
            let mut cpu=running();
            cpu.jump(start);
            cpu.gpr[1]=(9u128<<64)|initial;
            cpu.cop0[reg::COMPARE]=cpu.cop0[reg::COUNT].wrapping_add(12);
            assert!(c.run(&mut cpu,&mut b,100));
            assert_eq!(cpu.gpr[1],(9u128<<64)|(expected as i64 as u64 as u128));
            assert_eq!((cpu.cycles,cpu.pc),(cycles,start+next));
        }
    }

    #[test]
    fn linked_repeat_keeps_partial_budget_and_returns_unspent_trips() {
        let start = 0x80004000;
        let mut b = Bus::new();
        // Count down by one, accumulating in the branch delay slot.
        for (i,w) in [0x2421ffff, 0x1420fffe, 0x24420001, 0x0000000c].into_iter().enumerate() {
            b.write32(0x4000+i as u32*4, w);
        }
        let mut cache = Cache::new();
        cache.enabled = true;
        cache.entry(start).hot = 12;
        for (counter, budget) in [(12, 17), (2, 55), (27, 82), (65535,65535)] {
            let mut cpu = running();
            cpu.jump(start);
            cpu.gpr[1] = counter;
            assert!(cache.run(&mut cpu, &mut b, budget));
            assert_ne!(cache.entry(start).link, 0);
            let trips = counter.min(budget as u128 / 3);
            assert_eq!(cpu.cycles, 3 * trips as u64);
            assert_eq!(cpu.gpr[2], trips);
            assert_eq!(cpu.gpr[1], counter - trips);
            assert_eq!(cpu.pc, if counter == trips { start + 12 } else { start });
        }
    }

    #[test]
    fn idle_loop_respects_budget_and_code_changes() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        let mut b = Bus::new();
        let mut cpu = running();
        cpu.jump(start);
        b.write32(24, 0x1000fff9);
        assert!(c.run(&mut cpu, &mut b, 127));
        assert_eq!((cpu.pc, cpu.cycles), (start, 120));
        b.write32(28, 0x24210001);
        assert!(!c.run(&mut cpu, &mut b, 256));
    }

    #[test]
    fn signed_overflow_retries_only_the_faulting_instruction() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        let mut b = Bus::new();
        let mut cpu = running();
        cpu.jump(start);
        cpu.gpr[1] = 0x7fffffff;
        b.write32(0, 0x24420001);
        b.write32(4, 0x20210001);
        b.write32(8, 0x24630001);
        b.write32(12, 0x0000000c);
        assert!(c.run(&mut cpu, &mut b, 3));
        assert_eq!((cpu.pc, cpu.cycles), (start + 4, 1));
        assert_eq!((cpu.gpr[1],cpu.gpr[2],cpu.gpr[3]), (0x7fffffff,1,0));
        cpu.step(&mut b);
        assert_eq!((cpu.cop0[reg::CAUSE] >> 2) & 31, 12);
    }

    #[test]
    fn first_instruction_overflow_after_hot_jump_returns_for_retry() {
        let start = 0x80004000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        c.entry(start + 16).hot = 12;
        let mut b = Bus::new();
        let mut cpu = running();
        cpu.jump(start);
        cpu.gpr[1] = 0x7fffffff;
        b.write32(0x4000, 0x10000003);
        b.write32(0x4004, 0x24420001);
        b.write32(0x4010, 0x20210001);
        b.write32(0x4014, 0x24630001);
        b.write32(0x4018, 12);
        assert!(!c.run_slice(&mut cpu,&mut b,128));
        assert_eq!((cpu.pc,cpu.cycles,cpu.gpr[2]), (start+16,2,1));
        cpu.step(&mut b);
        assert_eq!((cpu.cop0[reg::CAUSE] >> 2) & 31, 12);
    }

    #[test]
    fn packed_arithmetic_matches_interpreter() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        let mut b = Bus::new();
        b.write32(8, 0x0000000c);
        let mut tested = 0;
        for funct in [8, 9, 40, 41,0x30,0x34,0x36,0x37,0x3c,0x3e,0x3f] {
            for sa in 0..32 {
                let raw = 0x70221800 | (sa << 6) | funct;
                if !packed(decode(raw)) { continue; }
                b.write32(0, raw);
                *c.entry(start) = Entry { pc: start, hot: 12, ..Default::default() };
                let mut cpu = running();
                let mut check = running();
                for e in [&mut cpu, &mut check] {
                    e.jump(start);
                    e.gpr[1] = 0x80007fff0000ffff7f0080ff12345678;
                    e.gpr[2] = 0xffff0001000100017f0080ff87654321;
                    e.lo = 0x7fff_ffff_0123_4567_fedc_ba98_8000_0000;
                    e.hi = !e.lo;
                }
                assert!(c.run(&mut cpu, &mut b, 2));
                check.step(&mut b);
                check.step(&mut b);
                assert_eq!(cpu.gpr, check.gpr, "{raw:08x}");
                assert_eq!((cpu.hi, cpu.lo), (check.hi, check.lo), "{raw:08x}");
                tested += 1;
            }
        }
        assert_eq!(tested, 44 + 7 + 6*32 + 2 * std::is_x86_feature_detected!("sse4.1") as usize);
    }

    #[test]
    fn shift_amount_funnel_shift_packs_and_cache_ops_run_natively() {
        let start = 0x80000000u32;
        let mmi = |rd: u32, rs: u32, rt: u32, sa: u32, funct: u32| (0x1c << 26) | rs << 21 | rt << 16 | rd << 11 | sa << 6 | funct;
        let program = [
            (1 << 26) | 4 << 21 | 0x18 << 16 | 3, // mtsab r4, 3
            mmi(3, 1, 2, 27, 0x28),                // qfsrv r3, r1, r2
            (0x2f << 26) | 0x10 << 16,             // cache 0x10 (DXLTG), 0(r0)
            5 << 11 | 0x28,                        // mfsa r5
            mmi(6, 1, 2, 27, 8),                   // ppacb r6, r1, r2
            mmi(7, 1, 2, 23, 8),                   // ppach r7, r1, r2
            mmi(8, 1, 2, 19, 8),                   // ppacw r8, r1, r2
            (1 << 26) | 9 << 21 | 0x19 << 16 | 1, // mtsah r9, 1
            mmi(10, 2, 1, 27, 0x28),               // qfsrv r10, r2, r1
            11 << 21 | 0x29,                       // mtsa r11
            mmi(12, 1, 2, 27, 0x28),               // qfsrv r12, r1, r2
            (0x2f << 26) | 0x18 << 16,             // cache 0x18, 0(r0)
            0x0000000c,                            // syscall: ends the block
        ];
        let mut b = Bus::new();
        for (n, w) in program.iter().enumerate() {
            b.write32(n as u32 * 4, *w);
        }
        for (k, sa) in (0..20u32).zip([0u32, 1, 63, 64, 65, 100, 127, 128, 200, 37]).flat_map(|(k, s)| [(k, s), (k + 7, s ^ 0x55)]) {
            let mut c = Cache::new();
            c.enabled = true;
            *c.entry(start) = Entry { pc: start, hot: 12, ..Default::default() };
            let mut cpu = running();
            let mut check = running();
            for e in [&mut cpu, &mut check] {
                e.jump(start);
                e.gpr[1] = 0x80007fff0000ffff7f0080ff12345678;
                e.gpr[2] = 0xffff0001000100017f0080ff87654321 ^ (k as u128 * 0x0101_0203_0405_0607_0809);
                e.gpr[4] = k as u128;
                e.gpr[9] = (k as u128) << 1;
                e.gpr[11] = sa as u128;
                e.cop0[aruanps2_ee::reg::TAGLO] = 0xdead;
                e.cop0[aruanps2_ee::reg::TAGHI] = 0xbeef;
            }
            assert!(c.run(&mut cpu, &mut b, 11));
            assert_eq!(cpu.pc, start + 11 * 4);
            c.run(&mut cpu, &mut b, 12);
            assert_eq!(cpu.pc, start + 11 * 4, "DMA-visible CACHE ran natively");
            cpu.step(&mut b);
            assert!(c.entry(start).block.as_ref().is_some_and(|b| b.code.is_some() && b.cop0), "not compiled");
            for _ in 0..12 {
                check.step(&mut b);
            }
            assert_eq!((cpu.pc, cpu.cycles, cpu.sa), (check.pc, check.cycles, check.sa), "k {k} sa {sa}");
            assert_eq!(cpu.gpr, check.gpr, "k {k} sa {sa}");
            assert_eq!(cpu.cop0, check.cop0, "k {k} sa {sa}");
        }
        // User mode without CU0: CACHE must reach the interpreter's
        // coprocessor-unusable exception, never run natively.
        let mut c = Cache::new();
        c.enabled = true;
        let mut cpu = running();
        cpu.jump(start);
        *c.entry(start) = Entry { pc: start, hot: 12, ..Default::default() };
        assert!(c.run(&mut cpu, &mut b, 11));
        cpu.jump(start + 8);
        cpu.cop0[aruanps2_ee::reg::STATUS] = (cpu.cop0[aruanps2_ee::reg::STATUS]
            & !(aruanps2_ee::status::KSU | aruanps2_ee::status::EXL | aruanps2_ee::status::ERL | aruanps2_ee::status::CU0))
            | aruanps2_ee::status::KSU_USER;
        *c.entry(start + 8) = Entry { pc: start + 8, hot: 12, ..Default::default() };
        let before = cpu.cycles;
        c.run(&mut cpu, &mut b, before + 12);
        assert_eq!((cpu.pc, cpu.cycles), (start + 8, before), "user-mode CACHE ran natively");
        cpu.step(&mut b);
        assert_eq!((cpu.cop0[aruanps2_ee::reg::CAUSE] >> 2) & 31, 11);
    }

    #[test]
    fn a_stack_counter_with_a_load_delay_nop_is_one_native_loop() {
        // lw r2,4(r29); addiu r2,-1; sw r2,4(r29); lw r3,4(r29); nop;
        // bne r3,r5,start; nop; SYSCALL. The NOP after the reload ended the
        // block, so each trip left native code twice.
        let start = 0x80100000;
        let program = [0x8fa20004u32, 0x2442ffff, 0xafa20004, 0x8fa30004, 0, 0x1465fffa, 0, 0x0000000c];
        let mut b = Bus::new();
        for (n, w) in program.iter().enumerate() { b.write32(0x100000 + n as u32 * 4, *w); }
        let mut c = Cache::new();
        c.enabled = true;
        *c.entry(start) = Entry { pc: start, hot: 12, ..Default::default() };
        let prepare = |e: &mut Ee, b: &mut Bus| {
            e.jump(start);
            e.gpr[29] = 0x80200000;
            e.gpr[5] = u64::MAX as u128;
            b.write32(0x200004, 40);
        };
        // The first visit compiles the loop, the second runs it to its end.
        // A budget that ends inside a trip must stop at the same place.
        for budget in [400, 400, 100] {
            let (mut cpu, mut check) = (running(), running());
            prepare(&mut cpu, &mut b);
            assert!(c.run(&mut cpu, &mut b, budget));
            let left = b.read32(0x200004);
            prepare(&mut check, &mut b);
            while check.cycles < cpu.cycles { check.step(&mut b); }
            assert_eq!(b.read32(0x200004), left);
            assert_same_ee(&cpu, &check);
            if budget == 400 { assert_eq!((cpu.pc, cpu.cycles, left), (start + 28, 41 * 7, u32::MAX)); }
        }
        let block = c.entry(start).block.as_ref().unwrap();
        assert!(block.repeat && block.words.len() == 28, "the whole trip is one loop");
    }

    #[test]
    fn a_loop_with_an_early_exit_chains_one_trip_at_a_time() {
        // addiu r2,1; beq r2,r3,+4 (leave); nop; addiu r5,2;
        // bne r2,r4,start; nop; SYSCALL. Before, a loop with an exit had
        // no chain entry and every trip returned to the dispatcher.
        let start = 0x80100000;
        let program = [0x24420001u32, 0x10430004, 0, 0x24a50002, 0x1444fffb, 0, 0x0000000c];
        let mut b = Bus::new();
        for (n, w) in program.iter().enumerate() { b.write32(0x100000 + n as u32 * 4, *w); }
        let mut c = Cache::new();
        c.enabled = true;
        *c.entry(start) = Entry { pc: start, hot: 12, ..Default::default() };
        let prepare = |e: &mut Ee| {
            e.jump(start);
            e.gpr[2] = 0;
            e.gpr[3] = 7;
            e.gpr[4] = 100;
            e.gpr[5] = 0;
        };
        // The first visit compiles the loop.
        let mut cpu = running();
        prepare(&mut cpu);
        c.run(&mut cpu, &mut b, 400);
        let block = c.entry(start).block.as_ref().unwrap();
        assert!(block.repeat && block.linked, "a loop with an internal exit");
        assert_ne!(c.entry(start).link, 0, "the loop must be chainable");
        // The second run enters through the chain.
        let mut cpu = running();
        let mut check = running();
        prepare(&mut cpu);
        prepare(&mut check);
        assert!(c.run(&mut cpu, &mut b, 400));
        assert_eq!((cpu.pc, cpu.gpr[2], cpu.gpr[5]), (start + 24, 7, 12));
        while check.pc != start + 24 { check.step(&mut b); }
        assert_same_ee(&cpu, &check);
    }

    #[test]
    fn ei_and_di_stay_in_the_window_and_unmask_at_once() {
        use crate::kernel::STATUS_GAME;
        use aruanps2_ee::status::EIE;
        // addiu r2; addiu r3; EI; addiu r5; addiu r6; DI; addiu r7;
        // addiu r8; SYSCALL.
        let start = 0x80100000;
        let program = [0x24420001u32, 0x24630001, 0x42000038, 0x24a50001, 0x24c60001,
            0x42000039, 0x24e70001, 0x25080001, 0x0000000c];
        let setup = |b: &mut Bus, c: &mut Cache, e: &mut Ee, status: u32| {
            for (n, w) in program.iter().enumerate() { b.write32(0x100000 + n as u32 * 4, *w); }
            for (at, hot) in [(0, 12), (8, 255), (12, 12), (20, 255), (24, 12)] {
                *c.entry(start + at) = Entry { pc: start + at, hot, ..Default::default() };
            }
            e.jump(start);
            e.cop0[reg::STATUS] = status;
            e.refresh();
        };
        // Nothing pending: one window runs every block and both edges.
        let (mut b, mut reference) = (Bus::new(), Bus::new());
        let mut c = Cache::new();
        c.enabled = true;
        let (mut cpu, mut check) = (running(), running());
        setup(&mut b, &mut c, &mut cpu, STATUS_GAME & !EIE);
        setup(&mut reference, &mut Cache::new(), &mut check, STATUS_GAME & !EIE);
        assert!(c.run(&mut cpu, &mut b, 100));
        assert_eq!(cpu.pc, start + 32, "EI and DI must not end the window");
        for _ in 0..8 { check.step(&mut reference); }
        assert_same_ee(&cpu, &check);
        // A pending interrupt that EI unmasks is taken right after it.
        let mut b = Bus::new();
        let mut c = Cache::new();
        c.enabled = true;
        let mut cpu = running();
        setup(&mut b, &mut c, &mut cpu, STATUS_GAME & !EIE);
        b.intc.mask = 1 << crate::intc::INT_VBON;
        b.intc.raise(crate::intc::INT_VBON);
        c.run(&mut cpu, &mut b, 100);
        assert_eq!(cpu.pc, start + 12);
        assert_ne!(cpu.cop0[reg::STATUS] & EIE, 0);
        cpu.step(&mut b);
        assert_eq!(cpu.pc, 0x80000200, "the interrupt is taken before the next instruction");
    }

    #[test]
    fn stored_cop0_reads_run_natively_and_can_chain() {
        // A movie player's cache loop: cache DXLTG; mfc0 TagLo; mfc0
        // Status; addiu; then a SYSCALL. The MFC0s made the block "timed",
        // so it never chained and every pass went through the dispatcher.
        let start = 0x80100000;
        let program = [0xbc900000u32, 0x4002e000, 0x40036000, 0x24450001, 0x0000000c];
        let mut b = Bus::new();
        for (n, w) in program.iter().enumerate() {
            b.write32(0x100000 + n as u32 * 4, *w);
        }
        let mut c = Cache::new();
        c.enabled = true;
        *c.entry(start) = Entry { pc: start, hot: 12, ..Default::default() };
        let mut cpu = running();
        let mut check = running();
        for e in [&mut cpu, &mut check] {
            e.jump(start);
            e.gpr[2] = 0xaaaa_bbbb_cccc_dddd_eeee_ffff_1111_2222;
            e.gpr[3] = 0x3333_4444_5555_6666_7777_8888_9999_0000;
            e.gpr[4] = 0x80001000;
            e.cop0[aruanps2_ee::reg::TAGLO] = 0xdead;
        }
        assert!(c.run(&mut cpu, &mut b, 4));
        let block = c.entry(start).block.as_ref().unwrap();
        assert!(block.timed.is_none() && block.cop0, "MFC0 of a stored register is not timed");
        assert_ne!(c.entry(start).link, 0, "the block must be chainable");
        for _ in 0..4 {
            check.step(&mut b);
        }
        assert_same_ee(&cpu, &check);
        assert_eq!(cpu.gpr[2] as u32, 0, "CACHE cleared TagLo before the read");
        // Count still goes through the timed path.
        assert!(!stored_cop0(aruanps2_ee::reg::COUNT as u8) && !stored_cop0(aruanps2_ee::reg::RANDOM as u8));
        // User mode without CU0: the reads must reach the interpreter's
        // coprocessor-unusable exception, never run natively.
        cpu.jump(start + 4);
        cpu.cop0[aruanps2_ee::reg::STATUS] = (cpu.cop0[aruanps2_ee::reg::STATUS]
            & !(aruanps2_ee::status::KSU | aruanps2_ee::status::EXL | aruanps2_ee::status::ERL | aruanps2_ee::status::CU0))
            | aruanps2_ee::status::KSU_USER;
        *c.entry(start + 4) = Entry { pc: start + 4, hot: 12, ..Default::default() };
        let before = cpu.cycles;
        c.run(&mut cpu, &mut b, before + 4);
        assert_eq!((cpu.pc, cpu.cycles), (start + 4, before), "user-mode MFC0 ran natively");
        cpu.step(&mut b);
        assert_eq!((cpu.cop0[aruanps2_ee::reg::CAUSE] >> 2) & 31, 11);
    }

    #[test]
    fn idle_arena_reuses_translations_and_rejects_replaced_code() {
        static TEST: Pool=Pool::new(None);
        let mut b=Bus::new();
        let mut cpu=running();
        let start=0x80000000;
        for i in 0..8 {
            let pc=start+i*COLLISION_STRIDE;
            b.write32(pc-start,0x24020001);
            b.write32(pc-start+4,0x24420001);
            b.write32(pc-start+8,12);
        }
        let mut c=Cache::lease(&TEST);
        c.enabled=true;
        for i in 0..8 {
            let pc=start+i*COLLISION_STRIDE;
            cpu.jump(pc);
            c.entry(pc).hot=12;
            let end=cpu.cycles+2;
            assert!(c.run(&mut cpu,&mut b,end));
        }
        assert_eq!(c.spill.len(),8 - WAYS);
        assert!(Cache::lease(&TEST).arena.slabs.is_empty());
        drop(c);
        let mut next=Cache::lease(&TEST);
        next.stats=Some(Stats::default());
        for i in 0..8 {
            cpu.jump(start+i*COLLISION_STRIDE);
            let end=cpu.cycles+2;
            assert!(next.run(&mut cpu,&mut b,end));
            assert_eq!(cpu.gpr32(2),2);
        }
        assert_eq!(next.stats.as_ref().unwrap().compiled,0);
        cpu.jump(start);
        b.write32(0,0x24020005);
        let end=cpu.cycles+2;
        assert!(!next.run(&mut cpu,&mut b,end));
        assert_eq!(cpu.pc,start);
    }

    #[test]
    fn cold_collisions_leave_native_entry_resident() {
        let start = 0x80004000;
        let mut bus = Bus::new();
        let mut cpu = running();
        let mut cache = Cache::new();
        cache.enabled = true;
        bus.write32(0x4000, 0x24020001);
        bus.write32(0x4004, 0x24420001);
        bus.write32(0x4008, 12);
        cpu.jump(start);
        cache.entry(start).hot = 12;
        assert!(cache.run(&mut cpu, &mut bus, 2));
        for n in 1..10 {
            let other = start ^ (n * COLLISION_STRIDE);
            assert_eq!(cache_index(start), cache_index(other));
            cpu.jump(other);
            assert!(!cache.run(&mut cpu, &mut bus, 4));
            assert_eq!(cache.entries[cache_index(start)].pc, start);
        }
        assert!(cache.spill.is_empty());
    }

    #[test]
    fn colliding_hot_blocks_survive_alternating_execution() {
        let mut cache = Cache::new();
        // Both shifted components of the hash change by the same bits.
        let pcs: [u32; WAYS] = std::array::from_fn(|i| 0x80000000 + i as u32 * COLLISION_STRIDE);
        assert!(pcs.iter().all(|&pc| cache_index(pc) == cache_index(pcs[0])));
        for (i, &pc) in pcs.iter().enumerate() {
            cache.entry(pc).hot = 12 + i as u8;
        }
        for (i, &pc) in pcs.iter().enumerate() {
            assert_eq!(cache.entry(pc).hot, 12 + i as u8);
        }
    }

    #[test]
    fn branch_and_delay_respect_compare_and_code_changes() {
        let mut c = Cache::new();
        c.enabled = true;
        let mut b = Bus::new();
        let mut cpu = running();
        let mut check = running();
        let start = 0x80000000;
        for e in [&mut cpu, &mut check] {
            e.jump(start);
            e.gpr[1] = 100;
            e.cop0[reg::COMPARE] = 69;
            e.cop0[reg::WIRED] = 4;
        }
        // addiu r1,-1; bne r1,r0,start; addiu r2,2
        for (i, w) in [0x2421ffff, 0x1420fffe, 0x24420002].into_iter().enumerate() {
            b.write32(i as u32 * 4, w)
        }
        let mut blocks = 0;
        while cpu.cycles < 150 {
            if c.run(&mut cpu, &mut b, 150) {
                blocks += 1
            } else {
                cpu.step(&mut b);
            }
            while check.cycles < cpu.cycles {
                check.step(&mut b);
            }
            assert_eq!(cpu.gpr, check.gpr);
            assert_eq!(cpu.cop0, check.cop0);
            assert_eq!(cpu.pc, check.pc);
        }
        assert!(blocks > 0);
        b.write32(0, 0x2421fffe);
        assert!(!c.run(&mut cpu, &mut b, 300));
    }
    #[test]
    fn chained_blocks_share_a_compare_deadline() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        c.entry(start + 8).hot = 12;
        let mut b = Bus::new();
        let mut cpu = running();
        cpu.jump(start);
        cpu.cop0[reg::COMPARE] = 4;
        // Two pairs of branch and delay slot, then back to the start.
        for (i, w) in [0x10000001, 0x24210001, 0x1000fffd, 0x24420002].into_iter().enumerate() {
            b.write32(i as u32 * 4, w);
        }
        assert!(c.run(&mut cpu, &mut b, 64));
        assert_eq!((cpu.cycles, cpu.pc, cpu.gpr[1], cpu.gpr[2]), (4, start, 1, 2));
        // A modified second block must leave its replacement to the interpreter.
        b.write32(12, 0x24420003);
        assert!(c.run(&mut cpu, &mut b, 64));
        assert_eq!((cpu.cycles, cpu.pc, cpu.gpr[2]), (6, start + 8, 2));
    }

    #[test]
    fn likely_branches_retire_only_executed_slots() {
        for taken in [false, true] {
            let start = 0x80000000;
            let mut c = Cache::new();
            c.enabled = true;
            c.entry(start).hot = 12;
            let mut b = Bus::new();
            let mut cpu = running();
            cpu.jump(start);
            cpu.gpr[1] = u128::from(taken);
            b.write32(0, 0x54200002); // bnel r1,r0,+2
            b.write32(4, 0x24420001); // addiu r2,1
            assert!(c.run(&mut cpu, &mut b, 2));
            assert_eq!(cpu.pc, start + if taken { 12 } else { 8 });
            assert_eq!(cpu.gpr[2], u128::from(taken));
            assert_eq!(cpu.cycles, if taken { 2 } else { 1 });
        }
    }

    #[test]
    fn coprocessor_moves_and_packed_logic_match_interpreter() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        let mut b = Bus::new();
        let mut cpu = running();
        let mut check = running();
        for e in [&mut cpu, &mut check] {
            e.jump(start);
            e.gpr[1] = 0x80001000;
        }
        let words = [
            0xc4220000, // lwc1 f2,0(r1)
            0x44031000, // mfc1 r3,f2
            0x44832000, // mtc1 r3,f4
            0xd8250000, // lqc2 vf5,0(r1)
            0x48262800, // qmfc2 r6,vf5
            0x70663ca9, // por r7,r3,r6
            0x48a74000, // qmtc2 r7,vf8
            0xf8280010, // sqc2 vf8,16(r1)
            0xe4240020, // swc1 f4,32(r1)
        ];
        for (i, w) in words.iter().enumerate() {
            b.write32(i as u32 * 4, *w);
        }
        let value = 0x123456789abcdef00123456780001234;
        b.write128(0x1000, value);
        assert!(!c.run(&mut cpu, &mut b, 100));
        for e in [&mut cpu, &mut check] {
            e.cop0[reg::STATUS] |= aruanps2_ee::status::CU1 | aruanps2_ee::status::CU2;
        }
        assert!(c.run(&mut cpu, &mut b, 100));
        assert_eq!(b.read128(0x1010), value | 0xffffffff80001234);
        assert_eq!(b.read32(0x1020), 0x80001234);
        let vf = b.vu0.vf;
        b.vu0.vf[5] = [0; 4];
        b.vu0.vf[8] = [0; 4];
        for _ in words {
            check.step(&mut b);
        }
        assert_eq!(cpu.gpr, check.gpr);
        assert_eq!(cpu.fpr, check.fpr);
        assert_eq!(vf, b.vu0.vf);
        assert_eq!(cpu.pc, check.pc);
        assert_eq!(cpu.cycles, check.cycles);
    }

    #[test]
    fn quadwords_shifts_and_conditional_moves_match_interpreter() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        let mut b = Bus::new();
        let mut cpu = running();
        let mut check = running();
        for e in [&mut cpu, &mut check] {
            e.jump(start);
            e.gpr[1] = 0x80001007;
            e.gpr[3] = 37;
            e.gpr[4] = 1 << 112;
        }
        let words = [
            0x78220000, // lq r2,0(r1)
            0x00622004, // sllv r4,r2,r3
            0x00622817, // dsrav r5,r2,r3
            0x0002307c, // dsll32 r6,r2,1
            0x0043380b, // movn r7,r2,r3
            0x0043400a, // movz r8,r2,r3
            0x7c220010, // sq r2,16(r1)
        ];
        for (i, w) in words.iter().enumerate() {
            b.write32(i as u32 * 4, *w);
        }
        for i in 0..4 {
            b.write32(0x1000 + i * 4, 0x89abcdef + i);
        }
        assert!(c.run(&mut cpu, &mut b, 100));
        for i in 0..4 {
            assert_eq!(b.read32(0x1010 + i * 4), 0x89abcdef + i);
        }
        for _ in words {
            check.step(&mut b);
        }
        assert_eq!(cpu.gpr, check.gpr);
        assert_eq!(cpu.pc, check.pc);
        assert_eq!(cpu.cycles, check.cycles);
    }
    #[test]
    fn native_memory_access_checks_alignment_and_preserves_high_lanes() {
        let mut c = Cache::new();
        c.enabled = true;
        let mut b = Bus::new();
        let mut cpu = running();
        b.write32(0, 0x8c220000);
        b.write32(4, 0x24420001);
        b.write32(8, 0xac220004);
        b.write32(0x1000, 0x7fffffff);
        cpu.gpr[1] = 0x80001000;
        cpu.gpr[2] = 1 << 112;
        for _ in 0..(ADMIT + EE_HOT) {
            cpu.jump(0x80000000);
            assert!(!c.run(&mut cpu, &mut b, 100));
        }
        cpu.jump(0x80000000);
        assert!(c.run(&mut cpu, &mut b, 100));
        assert_eq!(cpu.gpr[2], (1 << 112) | 0xffffffff80000000);
        assert_eq!(b.read32(0x1004), 0x80000000);
        cpu.jump(0x80000000);
        cpu.gpr[1] += 1;
        assert!(!c.run(&mut cpu, &mut b, 100));
        cpu.gpr[1] = 0xb0002000;
        assert!(!c.run(&mut cpu, &mut b, 100));
    }
    #[test]
    fn native_float_moves_address_the_register_file() {
        let start = 0x80004000;
        let mut b = Bus::new();
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 12;
        let mut cpu = running();
        cpu.jump(start);
        cpu.cop0[reg::STATUS] |= aruanps2_ee::status::CU1;
        cpu.fpr[1] = 0xc1234567;
        for (i, op) in [6, 5, 7].into_iter().enumerate() {
            let src = i as u32 + 1;
            b.write32(0x4000 + i as u32 * 4, 0x46000000 | src<<11 | (src+1)<<6 | op);
        }
        b.write32(0x400c, 12);
        let end = cpu.cycles + 3;
        assert!(c.run(&mut cpu, &mut b, end));
        assert_eq!(&cpu.fpr[2..5], &[0xc1234567, 0x41234567, 0xc1234567]);
    }

    #[test]
    fn native_fpu_rounding_dependencies_and_escape() {
        let start = 0x80004000;
        let mut b=Bus::new();
        let mut c=Cache::new();
        c.enabled=true;
        c.entry(start).hot=12;
        let mut cpu=running();
        let mut other=running();
        for (n,(op,s,t,d)) in [(2,1,2,3),(0,3,2,4),(24,4,3,0),(28,3,4,5),
            (1,5,4,5),(29,5,6,7),(30,7,5,0),(31,1,3,0)].into_iter().enumerate() {
            b.write32(0x4000+n as u32*4,0x46000000 | t<<16 | s<<11 | d<<6 | op);
        }
        b.write32(0x4020,12);
        for value in [0x3f800001,0x80000000,0x7fffffff,0x3eaaabcd,1,0xc0123456] {
            for e in [&mut cpu,&mut other] {
                e.jump(start);
                e.cop0[reg::STATUS] |= aruanps2_ee::status::CU1;
                e.fpr[1]=value;
                e.fpr[2]=0xbfaaaaab;
                e.fpr[6]=0x7fffffff;
            }
            let end=cpu.cycles+8;
            assert!(c.run(&mut cpu,&mut b,end));
            for _ in 0..8 { other.step(&mut b); }
            assert_eq!((cpu.fpr,cpu.acc,cpu.fcr31),(other.fpr,other.acc,other.fcr31), "value {value:08x}");
        }
    }

    #[test]
    fn chained_vu_macros_retire_stalls_and_guard_rewrites() {
        use aruanps2_ee::status::CU2;
        const ADD: u32 = 0x4a00_0028 | 15 << 21 | 2 << 16 | 1 << 11 | 3 << 6;
        const MUL: u32 = 0x4a00_002a | 15 << 21 | 2 << 16 | 3 << 11 | 4 << 6;
        let start = 0x8000_4000;
        for prefix in [0, 2] {
            let mut c = Cache::new();
            c.enabled = true;
            c.entry(start).hot = 12;
            let mut b = Bus::new();
            let mut reference = Bus::new();
            // Two dependent macros compile synchronously even when the
            // optional worker handles longer runs in the background.
            for bus in [&mut b, &mut reference] {
                for n in 0..prefix { bus.write32(0x4000 + 4*n, 0x2508_0001); }
                for (n, w) in [ADD, MUL, 0x2508_0001, 0x2508_0001, 12].into_iter().enumerate() {
                    bus.write32(0x4000 + 4*(prefix+n as u32), w);
                }
            }
            c.entry(start + 4*(prefix+2)).hot = 12;
            // Populate the entry before trying every cut through the run.
            for budget in [16, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16] {
                let mut a = running();
                let mut r = running();
                for (cpu,bus) in [(&mut a,&mut b),(&mut r,&mut reference)] {
                    cpu.jump(start);
                    cpu.cop0[reg::STATUS] |= CU2;
                    bus.vu0.vf[1] = [1f32.to_bits();4];
                    bus.vu0.vf[2] = [2f32.to_bits();4];
                    cpu.cycles = bus.vu0.cycle.max(u32::MAX as u64 - 24) + 20;
                }
                let end = a.cycles + budget;
                c.run(&mut a,&mut b,end);
                if std::is_x86_feature_detected!("sse4.1") {
                    assert_ne!(c.entry(start).link, 0);
                }
                for _ in 0..16 {
                    if r.cycles >= a.cycles { break; }
                    r.step(&mut reference);
                }
                assert_same_ee(&a,&r);
                assert_eq!((b.vu0.cycle, b.vu0.vf), (reference.vu0.cycle, reference.vu0.vf));
            }
            let mut a = running();
            a.jump(start);
            assert!(!c.run(&mut a,&mut b,20));
            a.cop0[reg::STATUS] |= CU2;
            b.write32(0x4000 + 4*prefix, 12);
            assert!(!c.run(&mut a,&mut b,20));
            assert_eq!(a.pc, start);
        }
    }

    /// A block in the general path (here: ending in VU0 macros, optionally
    /// with a RAM load) whose FPU instruction consumes a pending DIV.S result
    /// stalls in native code exactly as single stepping does: every distance
    /// from the divide (zero to full wait) and budgets that do and do not
    /// fit the stall.
    #[test]
    fn pending_fpu_divide_in_general_blocks_matches_the_interpreter() {
        const DIV_S: u32 = 0x4600_0003 | 2 << 16 | 1 << 11 | 3 << 6; // div.s f3,f1,f2
        const ADD_S: u32 = 0x4600_0000 | 2 << 16 | 3 << 11 | 4 << 6; // add.s f4,f3,f2
        const ADDIU: u32 = 0x2508_0001; // addiu r8,r8,1
        const LW: u32 = 0x8d49_0000; // lw r9,0(r10)
        const VADD: u32 = 0x4a00_0028 | 15 << 21 | 2 << 16 | 1 << 11 | 3 << 6;
        const VMUL: u32 = 0x4a00_002a | 15 << 21 | 2 << 16 | 3 << 11 | 4 << 6;
        let start = 0x8000_4000u32;
        for gap in 0..8u32 {
            for load in [false, true] {
                for budget in [3u64, 6, 9, 14, 40] {
                    let mut words = vec![DIV_S];
                    words.extend(std::iter::repeat_n(ADDIU, gap as usize));
                    let block = start + 4 * words.len() as u32;
                    if load { words.push(LW); }
                    // b +1 ends the block, so that all of it fits the budget.
                    words.extend([ADD_S, ADDIU, VADD, VMUL, 0x1000_0001, 0]);
                    let mut buses = [Bus::new(), Bus::new()];
                    let mut cpus = [running(), running()];
                    for (b, e) in buses.iter_mut().zip(cpus.iter_mut()) {
                        for (n, &w) in words.iter().enumerate() { b.write32(0x4000 + 4 * n as u32, w); }
                        b.write32(0x1000, 0x1234_5678);
                        e.jump(start);
                        e.cop0[reg::STATUS] |= aruanps2_ee::status::CU1 | aruanps2_ee::status::CU2;
                        e.fpr[1] = 0x4040_0000;
                        e.fpr[2] = 0x3fc0_0000;
                        e.set_gpr32(10, 0x8000_1000);
                        b.vu0.vf[1] = [0x3f80_0000; 4];
                        b.vu0.vf[2] = [0x4000_0000; 4];
                        // The divide and the gap issue on the interpreter.
                        while e.pc != block { e.step(b); }
                    }
                    let [b0, b1] = &mut buses;
                    let [cpu, other] = &mut cpus;
                    let mut c = Cache::new();
                    c.enabled = true;
                    c.entry(block).hot = 12;
                    let end = cpu.cycles + budget;
                    c.run(cpu, b0, end);
                    if budget == 40 {
                        // The stall fits: the block ran natively instead of
                        // leaving its first instruction to the interpreter.
                        assert!(cpu.pc > block + 4, "gap {gap} load {load}: native block did not run");
                    }
                    for _ in 0..64 {
                        if other.pc == cpu.pc && other.cycles >= cpu.cycles { break; }
                        other.step(b1);
                    }
                    assert_eq!((other.pc, other.cycles), (cpu.pc, cpu.cycles), "gap {gap} load {load} budget {budget}");
                    assert_same_ee(cpu, other);
                    assert_eq!((b0.vu0.vf, b0.vu0.cycle), (b1.vu0.vf, b1.vu0.cycle), "gap {gap} load {load} budget {budget}");
                }
            }
        }
    }

    /// Divides end their block inside a native chain and later blocks wait
    /// for the result there: random runs of DIV.S / SQRT.S / RSQRT.S, their
    /// consumers and unrelated work, split by branches, at every budget and
    /// with zero, denormal and huge operands, against single steps.
    #[test]
    fn chained_divides_and_waits_match_the_interpreter() {
        let start = 0x8000_4000u32;
        let mut seed = 0x8EBC_6AF0_9C88_C6E3u64;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let mut chained = 0;
        for trial in 0..60 {
            let mut words = Vec::new();
            while words.len() < 28 {
                let r = next();
                let (fs, ft, fd) = (1 + (r >> 8) as u32 % 5, 1 + (r >> 12) as u32 % 5, 1 + (r >> 16) as u32 % 5);
                let fpu = |funct: u32| 0x4600_0000 | ft << 16 | fs << 11 | fd << 6 | funct;
                match r % 13 {
                    0 | 1 => words.push(fpu(3)),
                    2 => words.push(fpu(4) & !(31 << 11)),
                    3 => words.push(fpu(0x16)),
                    4 => words.push(fpu(0)),
                    5 => words.push(fpu(2)),
                    6 => words.push(0x4400_0000 | (12 + ft) << 16 | fs << 11), // mfc1
                    7 => words.push(0xe541_0000 | ft << 16 | (r >> 20) as u32 % 8 * 4), // swc1 f,n(r10)
                    // b +1 (the delay slot goes on to the next block).
                    8 => words.extend([0x1000_0001, 0x2508_0001]),
                    // add.s f6,f6,f6 leaves the result pending for the next block.
                    9 => words.extend([fpu(3), 0x4606_3180, 0x1000_0001, 0x2508_0001, 0x440c_0000 | fd << 11]),
                    _ => words.push(0x2508_0001 | (r >> 24) as u32 % 3 << 21 | 8 << 21),
                }
            }
            words.push(0x0000_000c);
            let mut c = Cache::new();
            c.enabled = true;
            let mut buses = [Bus::new(), Bus::new()];
            for b in &mut buses {
                for (n, &w) in words.iter().enumerate() { b.write32(0x4000 + 4 * n as u32, w); }
            }
            let end = start + 4 * (words.len() as u32 - 1);
            for pc in (start..end).step_by(4) { c.entry(pc).hot = 12; }
            let regs: [u32; 6] = std::array::from_fn(|_| {
                let r = next();
                [0, 1, 0x7fff_ffff, 0x8000_0000, 0xbf80_0000, 0x4040_0000 + (r >> 40) as u32, 0x3e00_0001, 0x4110_0000][r as usize % 8]
            });
            for budget in std::iter::once(400).chain(2..70) {
                let mut cpus = [running(), running()];
                for (e, b) in cpus.iter_mut().zip(&mut buses) {
                    e.jump(start);
                    e.cop0[reg::STATUS] |= aruanps2_ee::status::CU1;
                    for r in 0..6 { e.fpr[r + 1] = regs[r]; }
                    e.set_gpr32(10, 0x8000_1000);
                    for n in 0..8 { b.write32(0x1000 + 4 * n, 0); }
                }
                let [fast, slow] = &mut cpus;
                let [b0, b1] = &mut buses;
                c.entry(end).hot = 0;
                c.run(fast, b0, budget);
                let mut issued = 0;
                for _ in 0..80 {
                    if slow.pc == fast.pc && slow.cycles >= fast.cycles { break; }
                    issued = slow.cycles;
                    slow.step(b1);
                }
                let label = format!("trial {trial} budget {budget} pc {:x} {words:08x?}", fast.pc);
                assert!(issued < budget as u64, "issued at {issued}: {label}");
                assert_same_ee(fast, slow);
                assert_eq!((fast.pc, fast.cycles), (slow.pc, slow.cycles), "{label}");
                let (mut x, mut y) = (aruan_snap::Writer::new(), aruan_snap::Writer::new());
                fast.save(&mut x);
                slow.save(&mut y);
                assert!(x.buf == y.buf, "{label}");
                for n in 0..8 { assert_eq!(b0.read32(0x1000 + 4 * n), b1.read32(0x1000 + 4 * n), "{label}"); }
            }
            // Blocks a divide ends can be entered from a chain.
            chained += (0..words.len()).filter(|&n| words[n] & 0xffff_ffc0 >> 26 << 26 == 0x4400_0000
                && matches!(words[n] & 0x3f, 3 | 4 | 0x16) && c.entry(start + 4 * n as u32).link != 0).count();
        }
        assert!(chained > 50, "{chained} divide blocks linked");
    }

    /// Multiply-adds, moves to HI / LO, checks for a zero divisor, VU macros in
    /// a branch's delay slot and operands on both sides of a page border,
    /// linked in random order at every budget.
    #[test]
    fn chained_accumulators_division_checks_and_macro_delay_slots_match_the_interpreter() {
        let start = 0x8000_4000u32;
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let mut linked = [0; 4];
        for trial in 0..60 {
            let mut words = Vec::new();
            while words.len() < 28 {
                let r = next();
                let (s, t, d) = (12 + (r >> 8) as u32 % 5, 12 + (r >> 12) as u32 % 5, 12 + (r >> 16) as u32 % 5);
                let bank = [0, 0x7000_0000][(r >> 20) as usize % 2];
                let off = (r >> 24) as u32 % 16 * 4;
                let vector = 0x4be0_0028 | (t - 11) << 16 | (s - 11) << 11 | (d - 11) << 6; // vadd
                match r % 11 {
                    0 | 1 => words.push(0x7000_0000 | s << 21 | t << 16 | d << 11 | [0, 1, 0x20, 0x21][(r >> 20) as usize % 4]), // madd
                    2 | 3 => words.push(bank | s << 21 | [0x11, 0x13][(r >> 21) as usize % 2]), // mthi, mtlo
                    4 => words.push(bank | d << 11 | [0x10, 0x12][(r >> 21) as usize % 2]), // mfhi, mflo
                    5 => words.push(bank | s << 21 | t << 16 | d << 11 | 0x18), // mult
                    6 => words.extend([0x5000_0001 | t << 16, 0x0000_01cd, bank | s << 21 | t << 16 | 0x1a]), // beql t,zero; break; div
                    7 => words.extend([[0x1000_0001, 0x1000_0001 | s << 21 | t << 16, 0x1400_0001 | s << 21 | t << 16][(r >> 21) as usize % 3], vector]),
                    8 => words.extend([0x8d40_0000 | t << 16 | off, 0x8d40_0000 | d << 16 | (60 - off)]), // lw
                    9 => words.extend([0xad40_0000 | t << 16 | off, 0xad40_0000 | d << 16 | (60 - off)]), // sw
                    _ => words.push(0x2400_0001 | s << 21 | t << 16), // addiu
                }
            }
            words.extend([0, 0x0000_000c]);
            let mut c = Cache::new();
            c.enabled = true;
            let mut buses = [Bus::new(), Bus::new()];
            for b in &mut buses { for (n, &w) in words.iter().enumerate() { b.write32(0x4000 + 4 * n as u32, w); } }
            let end = start + 4 * words.len() as u32 - 4;
            for pc in (start..end).step_by(4) { c.entry(pc).hot = 12; }
            for budget in std::iter::once(400).chain(2..60) {
                let mut cpus = [running(), running()];
                for (e, b) in cpus.iter_mut().zip(&mut buses) {
                    e.jump(start);
                    e.cop0[reg::STATUS] |= aruanps2_ee::status::CU2;
                    // 64 bytes, half of them behind the border.
                    e.set_gpr32(10, 0x8000_1fe0);
                    for (n, v) in [7, 0x8000_0001, 0x1234_5678, u32::MAX, (trial % 4 != 0) as u32].into_iter().enumerate() { e.set_gpr32(12 + n, v); }
                    b.vu0 = aruanps2_vu::Vu::new(0);
                    for r in 1..6 { b.vu0.vf[r] = std::array::from_fn(|k| (r as f32 * 1.5 - k as f32 * 2.25).to_bits()); }
                    for n in 0..16 { b.write32(0x1fe0 + 4 * n, 0x0101_0101 * (n + 1)); }
                }
                let [fast, slow] = &mut cpus;
                let [b0, b1] = &mut buses;
                c.entry(end).hot = 0;
                c.run(fast, b0, budget);
                for _ in 0..100 {
                    if slow.pc == fast.pc && slow.cycles >= fast.cycles { break; }
                    let from = slow.pc;
                    slow.step(b1);
                    assert!(from != end, "past the end");
                }
                let label = format!("trial {trial} budget {budget} pc {:x} {words:08x?}", fast.pc);
                assert_eq!((fast.pc, fast.cycles), (slow.pc, slow.cycles), "{label}");
                assert_same_ee(fast, slow);
                assert!(b0.vu0.vf == b1.vu0.vf && b0.vu0.cycle == b1.vu0.cycle, "{label}");
                for n in 0..16 { assert_eq!(b0.read32(0x1fe0 + 4 * n), b1.read32(0x1fe0 + 4 * n), "{label}"); }
            }
            for (n, w) in words.windows(2).enumerate() {
                if c.entry(start + 4 * n as u32).link == 0 { continue; }
                linked[0] += (w[0] >> 26 == 0x1c && w[0] & 0x1e == 0) as u32;
                linked[1] += (matches!(w[0] >> 26, 0 | 0x1c) && matches!(w[0] & 63, 0x11 | 0x13)) as u32;
                linked[2] += (w[1] == 0x0000_01cd) as u32;
                linked[3] += (matches!(w[0] >> 26, 4 | 5) && w[1] >> 26 == 0x12) as u32;
            }
        }
        assert!(linked.iter().all(|&n| n > 20), "{linked:?} blocks linked");
    }

    /// CFC2 and VU0 macro runs, also of operations without native code, stay
    /// inside a native chain: random runs of them among loads, stores and
    /// branches, at every budget, against single steps.
    #[test]
    fn chained_cfc2_and_mixed_macros_match_the_interpreter() {
        let start = 0x8000_4000u32;
        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let mut linked = [0; 2];
        for trial in 0..60 {
            let mut words = Vec::new();
            while words.len() < 28 {
                let r = next();
                let (s, t, d) = (1 + (r >> 8) as u32 % 5, 1 + (r >> 12) as u32 % 5, 1 + (r >> 16) as u32 % 5);
                let upper = |funct: u32| 0x4a00_0000 | ((r >> 20) as u32 & 15) << 21 | t << 16 | s << 11 | d << 6 | funct;
                match r % 12 {
                    // Status, MAC, clip flag, VPU-STAT, TPC and VI registers.
                    0..=2 => words.push(0x4840_0000 | (12 + t) << 16 | [16, 17, 18, 29, 26, 1, 2, 3][(r >> 24) as usize % 8] << 11),
                    3 => words.push(upper(0x28)),
                    4 => words.extend([upper(0x2a), upper(0x2c)]),
                    5 => words.push(0x4bc0_01ff | t << 16 | s << 11), // vclipw
                    6 => words.push(0x4a00_0032 | (t % 4) << 16 | (s % 4) << 11 | d << 6), // viaddi
                    7 => words.push(0xd940_0000 | t << 16 | (r >> 24) as u32 % 4 * 16), // lqc2 t,n(r10)
                    8 => words.push(0xf940_0000 | t << 16 | (r >> 24) as u32 % 4 * 16), // sqc2 t,n(r10)
                    9 => words.push(0x8d40_0000 | (12 + t) << 16 | (r >> 24) as u32 % 16 * 4), // lw
                    10 => words.extend([0x1000_0001, 0x2508_0001]),
                    _ => words.push(0x2508_0001),
                }
            }
            words.push(0x0000_000c);
            let mut c = Cache::new();
            c.enabled = true;
            let mut buses = [Bus::new(), Bus::new()];
            for b in &mut buses { for (n, &w) in words.iter().enumerate() { b.write32(0x4000 + 4 * n as u32, w); } }
            let end = start + 4 * words.len() as u32 - 4;
            for pc in (start..end).step_by(4) { c.entry(pc).hot = 12; }
            for budget in std::iter::once(400).chain(2..60) {
                let mut cpus = [running(), running()];
                for (e, b) in cpus.iter_mut().zip(&mut buses) {
                    e.jump(start);
                    e.cop0[reg::STATUS] |= aruanps2_ee::status::CU2;
                    e.set_gpr32(10, 0x8000_1000);
                    b.vu0 = aruanps2_vu::Vu::new(0);
                    for r in 1..6 { b.vu0.vf[r] = std::array::from_fn(|k| (r as f32 * 1.5 - k as f32 * 2.25).to_bits()); }
                    for n in 0..16 { b.write32(0x1000 + 4 * n, (n as f32 - 7.5).to_bits()); }
                }
                let [fast, slow] = &mut cpus;
                let [b0, b1] = &mut buses;
                c.entry(end).hot = 0;
                c.run(fast, b0, budget);
                for _ in 0..80 {
                    if slow.pc == fast.pc && slow.cycles >= fast.cycles { break; }
                    let from = slow.pc;
                    slow.step(b1);
                    assert!(from != end, "past the end");
                }
                let label = format!("trial {trial} budget {budget} pc {:x} {words:08x?}", fast.pc);
                assert_eq!((fast.pc, fast.cycles), (slow.pc, slow.cycles), "{label}");
                assert_same_ee(fast, slow);
                let (mut x, mut y) = (aruan_snap::Writer::new(), aruan_snap::Writer::new());
                b0.vu0.save(&mut x);
                b1.vu0.save(&mut y);
                assert!(x.buf == y.buf, "{label}");
                for n in 0..16 { assert_eq!(b0.read32(0x1000 + 4 * n), b1.read32(0x1000 + 4 * n), "{label}"); }
            }
            for (n, w) in words.iter().enumerate() {
                let link = c.entry(start + 4 * n as u32).link != 0;
                linked[0] += (link && w >> 21 == 0x242) as u32;
                linked[1] += (link && *w & 0xfe00_003f == 0x4a00_0032) as u32;
            }
        }
        assert!(linked[0] > 50 && linked[1] > 20, "{linked:?} CFC2 / VIADDI blocks linked");
    }

    /// Everything the EE does with VU0, at random and in a loop that is hot:
    /// macros one by one between ordinary instructions, transfers and control
    /// registers with and without interlock beside a running program, starts
    /// of further programs, in delay slots as well. The programs end, stop at
    /// D and T bits, or release the interlock at M bits. A compiled machine
    /// and a stepped one agree wherever they are looked at.
    #[test]
    fn everything_with_vu0_matches_the_interpreter_beside_its_programs() {
        const CODE: u32 = 0x0010_0000;
        const DATA: u32 = 0x0012_0000;
        let mut seed = 0x6A09_E667_F3BC_C908u64;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let mut linked = [0; 6];
        for trial in 0..48 {
            let ordinary = |r: u64| ((r >> 63) as u32) << 31 | (122 + (r >> 8) as u32 % 9) << 23 | (r >> 20) as u32 & 0x7f_ffff;
            // Few registers: dependences. Many: longer batches.
            let regs = [4, 8, 24][trial % 3];
            let arith = |r: u64, s: u64| {
                let reg = |r: u64| 1 + (r % regs) as u32;
                (1 + (s >> 8) as u32 % 15) << 21 | reg(r >> 8) << 16 | reg(r >> 16) << 11 | reg(r >> 24) << 6
                    | [0x28, 0x28, 0x2c, 0x2a, 0x29, 0x2d, 0x2b, 0x18, 0x01, 0x1c, 0x20][s as usize % 11]
            };
            let micro: Vec<u32> = (0..512).flat_map(|n| {
                let (r, s, t) = (next(), next(), next());
                let (vi, vf) = (1 + (t >> 8) as u32 % 14, 1 + (t >> 16) as u32 % regs as u32);
                let lower = match t % 9 {
                    0 | 1 => 0x1000_0801 | vi << 16, // iaddiu vi,vi1,1
                    2 => 0x01e0_0000 | vf << 16 | (t >> 24) as u32 % 64, // lq vf,n(vi0)
                    3 => 0x03e0_0000 | vf << 11 | (t >> 24) as u32 % 64, // sq vf,n(vi0)
                    4 => 0x8000_03bc | vf << 16 | vf << 11, // div q,vfx,vfx
                    5 if n % 3 == 0 => 0x5200_0002 | vi << 16, // ibne vi,vi0,+2
                    _ => 0x8000_033c,
                };
                let stop = match (s >> 32) % 64 { 0..=4 => 1 << 30, 5 => 1 << 28, 6 => 1 << 27, 7..=12 => 1 << 29, _ => 0 };
                [lower, stop | if r >> 60 < 5 { 0x2ff } else { arith(r, s) }]
            }).collect();
            let mut code = Vec::new();
            let simple = |next: &mut dyn FnMut() -> u64| {
                let (r, s) = (next(), next());
                let (rs, rt, rd) = (8 + (r >> 8) as u32 % 6, 8 + (r >> 12) as u32 % 6, 8 + (r >> 16) as u32 % 6);
                let vf = 1 + (r >> 24) as u32 % regs as u32;
                let hold = (r >> 40 & 3 == 0) as u32;
                let off = (r >> 32) as u32 % 16 * 16;
                match r % 28 {
                    0..=9 => 0x4a00_0000 | arith(s, next()),
                    10 => 0x4a00_03bc | vf << 16 | vf << 11, // vdiv
                    11 => [0x4a00_03bf, 0x4a00_02ff, 0x4a01_1070][(r >> 44) as usize % 3], // vwaitq, vnop, viadd
                    12 => 0x4820_0000 | rt << 16 | vf << 11 | hold, // qmfc2
                    13 => 0x48a0_0000 | rt << 16 | vf << 11 | hold, // qmtc2
                    14 | 15 => 0xda00_0000 | vf << 16 | off, // lqc2
                    16 | 17 => 0xfa00_0000 | vf << 16 | off, // sqc2
                    18 => 0x4840_0000 | rt << 16 | [1, 2, 3, 16, 17, 18, 22, 26, 29][(r >> 44) as usize % 9] << 11 | hold, // cfc2
                    19 => 0x48c0_0000 | rt << 16 | [1, 2, 3, 16, 18, 21, 22, 27][(r >> 44) as usize % 8] << 11 | hold, // ctc2
                    20 | 21 => 0x8e00_0000 | rt << 16 | off, // lw
                    22 => 0xae00_0000 | rt << 16 | off, // sw
                    23 => 0x0000_0018 | rs << 21 | rt << 16 | rd << 11, // mult
                    _ => 0x0000_0021 | rs << 21 | rt << 16 | rd << 11, // addu
                }
            };
            while code.len() < 90 {
                let r = next();
                let (rs, rt) = (8 + (r >> 8) as u32 % 6, 8 + (r >> 12) as u32 % 6);
                match r % 16 {
                    0 => code.push(0x4a00_0038 | (r >> 20) as u32 % 512 << 6), // vcallms
                    1 if r >> 60 < 6 => code.push(0x4a00_d839), // vcallmsr
                    2 | 3 => {
                        // Forward over up to three, the slot can be a likely one.
                        let skip = 1 + (r >> 20) as u32 % 3;
                        code.push([0x1000_0000, 0x1400_0000, 0x5000_0000, 0x5400_0000][(r >> 24) as usize % 4] | rs << 21 | rt << 16 | skip);
                        for _ in 0..=skip { code.push(simple(&mut next)); }
                    }
                    _ => code.push(simple(&mut next)),
                }
            }
            code.extend([0x1000_0000 | (-(code.len() as i32) - 1) as u32 & 0xffff, 0x2508_0001]); // b start; addiu
            let mut machines = [crate::Ps2::new(), crate::Ps2::new()];
            let values: Vec<u32> = (0..4 * 32 + 256 + 6).map(|_| ordinary(next())).collect();
            for (p, compiled) in machines.iter_mut().zip([true, false]) {
                p.set_recompilers(compiled);
                for (n, &w) in code.iter().enumerate() { p.bus.write32(CODE + 4 * n as u32, w); }
                for (n, &w) in micro.iter().enumerate() { p.bus.vu0.micro[4 * n..4 * n + 4].copy_from_slice(&w.to_le_bytes()); }
                for (n, &v) in values[..128].iter().enumerate().skip(4) { p.bus.vu0.vf[n / 4][n % 4] = v; }
                for (n, &v) in values[128..384].iter().enumerate() { p.bus.write32(DATA + 4 * n as u32, v); }
                p.ee.cop0[reg::STATUS] = aruanps2_ee::status::CU0 | aruanps2_ee::status::CU1 | aruanps2_ee::status::CU2;
                p.ee.jump(0x8000_0000 | CODE);
                for n in 0..6 { p.ee.set_gpr32(8 + n, values[384 + n]); }
                p.ee.set_gpr32(16, 0x8000_0000 | DATA);
                if trial % 4 == 0 { aruanps2_ee::EeBus::ctc2(&mut p.bus, 28, 0xc); } // DE0, TE0
            }
            for look in 0..400 {
                let cycles = if look == 0 { 30_000 } else { 1 + next() % [12, 90, 700][look % 3] };
                for p in &mut machines { p.run_cycles(cycles); }
                let [fast, slow] = &machines;
                let label = format!("trial {trial} look {look} pc {:x} / {:x}, cycle {} / {}", fast.ee.pc, slow.ee.pc, fast.ee.cycles, slow.ee.cycles);
                assert_eq!((fast.ee.pc, fast.ee.in_delay, fast.ee.cycles), (slow.ee.pc, slow.ee.in_delay, slow.ee.cycles), "{label}");
                assert!(fast.ee.gpr == slow.ee.gpr, "{label}: {:x?} / {:x?}", &fast.ee.gpr[8..14], &slow.ee.gpr[8..14]);
                assert_eq!((fast.ee.hi, fast.ee.lo), (slow.ee.hi, slow.ee.lo), "{label}");
                let (a, b) = (&fast.bus.vu0, &slow.bus.vu0);
                assert_eq!((a.running(), a.cycle), (b.running(), b.cycle), "{label}: VU0");
                let [mut x, mut y] = [aruan_snap::Writer::new(), aruan_snap::Writer::new()];
                a.save(&mut x);
                b.save(&mut y);
                assert!(x.buf == y.buf, "{label}: VU0 {:x?} {:x?} / {:x?} {:x?}", a.vi, a.vf, b.vi, b.vf);
                for n in 0..256 { assert_eq!(fast.bus.ram[(DATA + n) as usize], slow.bus.ram[(DATA + n) as usize], "{label}"); }
            }
            for n in 0..code.len() {
                let Some(block) = machines[0].jit.entry((0x8000_0000 | CODE) + 4 * n as u32).block.as_deref() else { continue };
                linked[0] += (block.batches.len() > 1) as u32;
                linked[1] += block.starts as u32;
                linked[2] += block.alone.is_some() as u32;
                for w in block.words.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())) {
                    linked[3] += (w >> 21 == 0x242) as u32;
                    linked[4] += (w >> 21 == 0x246) as u32;
                    linked[5] += (w >> 26 == 0x36) as u32;
                }
            }
        }
        assert!(linked.iter().all(|&n| n > 40), "{linked:?} blocks");
    }

    /// Scratchpad operands of chained blocks: every size in every page and
    /// at both ends, several per block, with the page writable, read-only
    /// (a store must still fault) and unmapped, against single steps.
    #[test]
    fn chained_scratchpad_operands_match_the_interpreter() {
        let start = 0x8000_4000u32;
        // LB LH LW LD LQ then SB SH SW SD SQ: r3 = n(r1), then n(r2) = r3.
        for (load, store, size) in [(0x20u32, 0x28u32, 1u32), (0x21, 0x29, 2), (0x23, 0x2b, 4), (0x37, 0x3f, 8), (0x1e, 0x1f, 16)] {
            let words = [load << 26 | 1 << 21 | 3 << 16, 0x2508_0001, store << 26 | 2 << 21 | 3 << 16,
                load << 26 | 2 << 21 | 4 << 16, 0x1000_0001, 0, 0x2508_0001, store << 26 | 1 << 21 | 8 << 16, 12];
            let mut b = Bus::new();
            for (n, &w) in words.iter().enumerate() { b.write32(0x4000 + 4 * n as u32, w); }
            let mut c = Cache::new();
            c.enabled = true;
            c.entry(start).hot = 12;
            c.entry(start + 24).hot = 12;
            let ends = [0u32, 0xff0, 0x1000, 0x1ff0, 0x2340, 0x3000, 0x3ff0];
            for bits in [6u32, 2, 0] {
                for (i, from) in ends.into_iter().enumerate() {
                    let to = ends[(i + 3) % ends.len()];
                    let mut cpus = [running(), running()];
                    for e in &mut cpus {
                        e.cop0[reg::STATUS] = 0;
                        e.tlb[0] = aruanps2_ee::TlbEntry { mask: 0x6000, hi: 0x7000_0000, lo0: 0x8000_0000 | bits, lo1: 0, g: true };
                        e.refresh();
                        for (n, x) in e.scratchpad.iter_mut().enumerate() { *x = (n * 7 + n / 256) as u8; }
                        e.jump(start);
                        e.set_gpr32(1, 0x7000_0000 + from + (16 - size));
                        e.set_gpr32(2, 0x7000_0000 + to + (16 - size));
                    }
                    let [fast, slow] = &mut cpus;
                    c.entry(start + 32).hot = 0;
                    let ran = c.run(fast, &mut b, 8);
                    assert_eq!(ran, bits == 6, "size {size} bits {bits}");
                    if ran { assert_eq!(fast.pc, start + 32); }
                    while slow.cycles < fast.cycles { slow.step(&mut b); }
                    let (mut x, mut y) = (aruan_snap::Writer::new(), aruan_snap::Writer::new());
                    fast.save(&mut x);
                    slow.save(&mut y);
                    assert!(x.buf == y.buf, "size {size} bits {bits} from {from:x} to {to:x}: pc {:x} / {:x}", fast.pc, slow.pc);
                    assert!(fast.scratchpad == slow.scratchpad);
                }
            }
        }
    }

    /// An operation without a translation (here VU0 integer arithmetic,
    /// alone and in a delay slot) is stepped inside the window: the window
    /// goes on after it with the interpreter's clock and state.
    #[test]
    fn untranslated_operations_are_stepped_inside_the_window() {
        const VIADD: u32 = 0x4a01_1070;
        let start = 0x8000_4000u32;
        let words = [0x2508_0001, 0x2508_0001, VIADD, 0x2508_0001, 0x2508_0001,
            0x1500_0002, VIADD, 0x2508_0040, 0x2508_0001, 0x2508_0001, 12];
        let mut buses = [Bus::new(), Bus::new()];
        for b in &mut buses {
            for (n, &w) in words.iter().enumerate() { b.write32(0x4000 + 4 * n as u32, w); }
        }
        let mut c = Cache::new();
        c.enabled = true;
        for n in 0..10 { c.entry(start + 4 * n).hot = 12; }
        for (n, budget) in [100u64; 12].into_iter().chain(2..20).enumerate() {
            c.entry(start + 40).hot = 0;
            let mut cpus = [running(), running()];
            for (e, b) in cpus.iter_mut().zip(&mut buses) {
                e.jump(start);
                e.cop0[reg::STATUS] |= aruanps2_ee::status::CU2;
                b.vu0.vi[1] = 3;
                b.vu0.vi[2] = 5;
                let now = b.vu0.cycle + 100;
                e.cycles = now;
            }
            let [fast, slow] = &mut cpus;
            let [b0, b1] = &mut buses;
            c.run(fast, b0, fast.cycles + budget);
            // The first windows find out what has no translation.
            if n == 11 { assert_eq!(fast.pc, start + 40, "the window must go on after the operation"); }
            for _ in 0..20 {
                if slow.pc == fast.pc && slow.in_delay == fast.in_delay && slow.cycles >= fast.cycles { break; }
                slow.step(b1);
            }
            assert_same_ee(fast, slow);
            assert_eq!(fast.cycles, slow.cycles, "budget {budget}");
            assert_eq!((&b0.vu0.vi, b0.vu0.cycle), (&b1.vu0.vi, b1.vu0.cycle), "budget {budget}");
        }
    }

    #[test]
    fn scalar_paths_match_ee_flags_and_accumulator() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        let mut b = Bus::new();
        let mut cpu = running();
        let mut check = running();
        for e in [&mut cpu, &mut check] {
            e.jump(start);
            e.cop0[reg::STATUS] |= aruanps2_ee::status::CU1;
            e.fpr[1] = 0x7fffffff;
            e.fpr[2] = 0x40000000;
        }
        let ops = [0,1,2,24,25,26,28,29,30,31,32,36,40,41];
        for (n,fun) in ops.into_iter().enumerate() {
            let raw = (if fun == 32 { 0x46800800 } else { 0x46020800 }) |
                ((n as u32 + 3) << 6) | fun;
            assert!(arithmetic(decode(raw).op));
            b.write32(n as u32 * 4,raw);
        }
        b.write32(ops.len() as u32 * 4, 12);
        c.entry(start).hot = 12;
        assert!(c.run(&mut cpu, &mut b, ops.len() as u64));
        for _ in ops { check.step(&mut b); }
        assert_eq!(cpu.fpr,check.fpr);
        assert_eq!((cpu.acc,cpu.fcr31,cpu.pc),(check.acc,check.fcr31,check.pc));
    }

    #[test]
    fn iop_pipeline_pairs_independent_loads_and_stores() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 32;
        let mut cpu = aruanps2_iop::Iop::new();
        cpu.jump_to(start);
        cpu.gpr[1] = 0x1000;
        let mut ram = vec![0u8; 8192];
        // LW r2 / LW r3 / SW r2 / SW r3
        for (i,w) in [0x8c220000u32,0x8c230004,0xac220008,0xac23000c,12].into_iter().enumerate() {
            ram[i*4..i*4+4].copy_from_slice(&w.to_le_bytes());
        }
        ram[4096] = 42;
        ram[4100] = 93;
        assert!(!c.iop_run(&mut cpu, &mut ram, &[], 2));
        assert!(c.iop_run(&mut cpu, &mut ram, &[], 4));
        assert_eq!((cpu.cycles,cpu.load_reg,cpu.load_val), (4,0,93));
        assert_eq!((ram[4104],ram[4108]), (42,93));
        // A store in the delay slot reading the pending destination
        // needs its old value. Never forward the freshly loaded one.
        ram[4..8].copy_from_slice(&0xac220008u32.to_le_bytes());
        cpu.jump_to(start);
        c.entry(start).block = None;
        assert!(!c.iop_run(&mut cpu, &mut ram, &[], 8));
    }

    #[test]
    fn iop_memory_checks_delay_and_aliases() {
        let start = 0x80000000;
        let mut c = Cache::new();
        c.enabled = true;
        c.entry(start).hot = 32;
        let mut cpu = aruanps2_iop::Iop::new();
        cpu.jump_to(start);
        cpu.gpr[1] = 0x1000;
        let mut ram = vec![0u8; 8192];
        for (i,w) in [0x8c220000u32, 0, 0xac220004, 0x0000000c].into_iter().enumerate() {
            ram[i*4..i*4+4].copy_from_slice(&w.to_le_bytes());
        }
        ram[4096] = 42;
        assert!(c.iop_run(&mut cpu, &mut ram, &[], 3));
        assert_eq!((cpu.gpr[2], cpu.load_reg, cpu.load_val, ram[4100]), (42,0,42,42));
        cpu.jump_to(start);
        cpu.gpr[1] = 0x80200000;
        assert!(!c.iop_run(&mut cpu, &mut ram, &[], 6));
        ram[4..8].copy_from_slice(&0x24430001u32.to_le_bytes());
        for target in [2,3] {
            ram[4..8].copy_from_slice(&(0x24400001u32 | target << 16).to_le_bytes());
            cpu.jump_to(start);
            cpu.gpr[1] = 0x1000;
            cpu.gpr[2] = 10;
            c.entry(start).block = None;
            let end = cpu.cycles + 3;
            assert!(c.iop_run(&mut cpu,&mut ram,&[],end));
            assert_eq!(cpu.gpr[target as usize],11);
            assert_eq!(ram[4100], if target == 2 {11} else {42});
        }
    }

    #[test]
    fn iop_prefix_stops_before_pending_load_and_revalidates_code() {
        let mut c = Cache::new();
        c.enabled = true;
        let mut cpu = aruanps2_iop::Iop::new();
        let start = 0x80000000;
        cpu.jump_to(start);
        c.entry(start).hot = 32;
        let mut ram = vec![0;4096];
        for (i,w) in [0x24210001u32,0x24210002,0x8c020000,0,12].into_iter().enumerate() {
            ram[i*4..i*4+4].copy_from_slice(&w.to_le_bytes());
        }
        for _ in 0..63 { assert!(!c.iop_run(&mut cpu,&mut ram,&[],3)); }
        assert!(c.iop_run(&mut cpu,&mut ram,&[],3));
        assert_eq!((cpu.pc,cpu.gpr[1],cpu.load_reg),(start+8,3,0));
        cpu.jump_to(start);
        ram[0] = 4;
        assert!(!c.iop_run(&mut cpu,&mut ram,&[],5));
    }

    #[test]
    fn iop_loop_keeps_32bit_wrap_and_waits_for_pending_load() {
        let mut c = Cache::new();
        c.enabled = true;
        let mut cpu = aruanps2_iop::Iop::new();
        cpu.jump_to(0x80000000);
        cpu.gpr[1] = 8;
        cpu.gpr[2] = u32::MAX;
        let mut ram = vec![0; 4096];
        for (i, w) in [0x2421ffffu32, 0x1420fffe, 0x24420002]
            .into_iter()
            .enumerate()
        {
            ram[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes())
        }
        for _ in 0..32 {
            assert!(!c.iop_run(&mut cpu, &mut ram, &[], 50))
        }
        cpu.load_reg = 1;
        assert!(!c.iop_run(&mut cpu, &mut ram, &[], 50));
        cpu.load_reg = 0;
        assert!(c.iop_run(&mut cpu, &mut ram, &[], 50));
        assert_eq!((cpu.pc, cpu.cycles, cpu.gpr[2]), (0x8000000c, 24, 15));
    }
}
