//! Hot VU0 and VU1 micro blocks. No native pointers or cache state enter saves.
use crate::bus::Vu1Host;
use aruanps2_vu::{MathBackend, MicroPair, Vu, VuStop};
use crate::code::{Piece, Pool};
use dynasmrt::{AssemblyOffset, DynasmApi, DynasmLabelApi, VecAssembler, dynasm, x64::X64Relocation};
type Assembler = VecAssembler<X64Relocation>;

#[cfg(feature = "vu-fmac")]
mod census;
mod native;
use native::FpMode;
mod ahead;
mod encode;
mod swift;
pub use ahead::Ahead;
pub(crate) use ahead::Apart;
const PAIRS: usize = 48;
// Carry the arithmetic issue log over several native blocks. Every
// continuation reserves a whole block before it can append any entries.
// A full log costs a commit call.
const LOG_PAIRS: usize = PAIRS * 4;
// A macro run commits its log at this cadence (runs hold at most 128).
const MACRO_FLUSH: usize = 96;
/// Longer macro runs commit their flags themselves.
const MACRO_LATE: usize = 24;
struct Block {
    unit: u8,
    words: Box<[u8]>,
    _pairs: Box<[MicroPair]>,
    _fast_pairs: Box<[MicroPair]>,
    code: Piece,
    chain: AssemblyOffset,
}
#[derive(Default)]
struct Entry {
    block: Option<Box<Block>>,
    // Allocate extra ways only for PCs with competing MPG overlays.
    older: Vec<Box<Block>>,
    /// Pairs whose swift form was undone too often: they do without.
    plain: Vec<Box<[u8]>>,
}
const OVERLAYS: usize = 16;
/// Past the links: how often the swift form of the block at each PC was
/// undone lately, and the sum.
const BAILS: usize = 2048;
/// A look at those counts: so many within so many cycles. Each costs about
/// what the swift form saves twice, so only a block that does little else is
/// better off without.
const BAILS_LOOK: usize = 4096;
const BAILS_SPAN: u64 = 1 << 20;
pub struct Cache {
    entries: Vec<Entry>,
    pool: Pool,
    // Targets belong to one microprogram generation. Rebuild links on
    // writes, retaining all compiled overlays for subsequent use.
    generation: Option<(u8,u64)>,
    links: Box<[usize]>,
    /// When the counts past the links started.
    counted: u64,
    enabled: bool,
    /// VU1 blocks record data memory access clocks (`Vu::touch`).
    touch: bool,
}
impl Cache {
    pub fn new() -> Self {
        Self {
            generation: None,
            pool: Pool::default(),
            links: vec![0; 2 * BAILS + 1 + cfg!(any(test, feature = "observe")) as usize + 5 * cfg!(feature = "observe") as usize].into_boxed_slice(),
            counted: 0,
            entries: (0..2048).map(|_| Entry::default()).collect(),
            enabled: std::env::var_os("ARUANPS2_INTERPRETER").is_none(),
            touch: false,
        }
    }

    /// A cache whose VU1 blocks record when they read and write each data
    /// quadword (the unit must carry a `Touch`).
    pub fn touching() -> Self {
        Self { touch: true, ..Self::new() }
    }

    pub fn enabled(&self) -> bool { self.enabled }

    /// Turns native micro blocks on or off.
    pub fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
    }

    pub fn invalidate_links(&mut self) { self.generation = None; }

    #[cfg(test)]
    pub fn run(&mut self, vu: &mut Vu, host: &mut Vu1Host, cycles: u64) -> VuStop {
        // Standalone callers can replace any part of public micro RAM.
        self.invalidate_links();
        self.run_generation(vu, host, cycles, 0)
    }

    pub(crate) fn run_generation(&mut self, vu: &mut Vu, host: &mut Vu1Host, cycles: u64, generation:u64) -> VuStop {
        self.execute::<1,_>(vu,host,cycles,generation)
    }

    pub(crate) fn run_zero(&mut self, vu:&mut Vu, host:&mut crate::bus::Vu0Host, cycles:u64, generation:u64)->VuStop {
        self.execute::<0,_>(vu,host,cycles,generation)
    }

    fn execute<const UNIT:u8,H:aruanps2_vu::VuHost>(&mut self, vu:&mut Vu, host:&mut H, cycles:u64, generation:u64)->VuStop {
        let size=if UNIT==0 {4096} else {16384};
        if !self.enabled || !vu.running() || vu.unit != UNIT || vu.data.len()!=size
            || vu.micro.len()!=size || vu.tpc as usize>=size/8 { return vu.run(cycles, host); }
        let generation=(UNIT,generation);
        if self.generation != Some(generation) {
            self.links[..BAILS].fill(0);
            observe!(VuReset { unit: UNIT, generation: generation.1 });
            self.generation = Some(generation);
        }
        let end = vu.cycle.saturating_add(cycles);
        while vu.cycle < end {
            // A kick terminates the native block. Issue the transfer pair
            // through the shared path, including a branch target or a
            // second kick, and respect a budget split between the two.
            if UNIT == 1 && vu.kick_pending() {
                let reason = vu.run(1, host);
                if reason != VuStop::Budget { return reason; }
                continue;
            }
            let pc = vu.tpc as usize;
            let Some(entry) = self.entries.get_mut(pc) else { return vu.run(end - vu.cycle, host) };
            let bytes = &vu.micro[pc*8..];
            if self.links[pc] == 0 && !entry.block.as_ref().is_some_and(|b| b.unit==UNIT && bytes.starts_with(&b.words)) {
                self.links[pc] = 0;
                let found = entry.older.iter().rposition(|b| b.unit==UNIT && bytes.starts_with(&b.words));
                let next = found.map(|i| entry.older.remove(i));
                if let Some(old) = entry.block.take() {
                    if entry.older.len() == OVERLAYS { entry.older.remove(0); }
                    entry.older.push(old);
                }
                entry.block = next;
            }
            if entry.block.is_none() {
                let swift = !entry.plain.iter().any(|w| bytes.starts_with(w));
                entry.block = compile(&mut self.pool, UNIT, pc, &bytes[..bytes.len().min(PAIRS*8)], self.touch && UNIT == 1, swift).map(Box::new);
            }
            let Some(block) = &entry.block else { return vu.run(end - vu.cycle, host) };
            self.links[pc] = block.code.at(block.chain.0) as usize;
            // Swift blocks with a clip flag read need it from the start:
            // some programs only come through theirs once.
            if UNIT == 1 { vu.index_clips(); }
            type Code = unsafe extern "win64" fn(*mut Vu, *mut (), u64, *mut u8,
                u32, *mut usize) -> u32;
            // SAFETY: the pair array remains pinned for the lifetime of the
            // executable buffer. Both arguments are exclusive for this call.
            #[cfg(feature = "observe")]
            let before = (vu.cycle, self.links[2 * BAILS] as u32, self.links[2 * BAILS + 1] as u32);
            let stop = unsafe {
                let call: Code = std::mem::transmute(block.code.at(0));
                // Local data RAM has fixed size. No issue helper can
                // resize or replace it during execution of a micro block.
                let data = vu.data.as_mut_ptr();
                // Only unit 1 emits a host callback, and its sole entry
                // point supplies Vu1Host. VU0 peer accesses exit first.
                call(vu, (host as *mut H).cast(), end, data, vu.native_delay(), self.links.as_mut_ptr())
            };
            #[cfg(feature="observe")]
            if UNIT == 1 {
                let [exact,commits] = crate::observe::VU.take();
                crate::observe::flush_kicks();
                let mut paths = self.links[2 * BAILS + 2..].iter_mut().map(|v| std::mem::take(v) as u64);
                let [fmac,itof,division,flags,kick] = std::array::from_fn(|_| paths.next().unwrap());
                observe!(VuPaths {fmac,exact,itof,division,flags,kick,commits});
            }
            observe!(VuRun { unit: UNIT, pc: pc as u32, next: vu.tpc as u32, start: before.0, end: vu.cycle,
                commits: (self.links[2 * BAILS + 1] as u32).wrapping_sub(before.2),
                rollbacks: (self.links[2 * BAILS] as u32).wrapping_sub(before.1), fallback: stop >> 31 != 0 });
            if self.links[2 * BAILS] >= BAILS_LOOK { self.recount(vu.cycle); }
            if let Some(reason)=vu.native_exit(stop & 0x7fff_ffff) {
                if UNIT == 1 { vu.finish_kick(host); }
                return reason;
            }
            if stop>>31!=0 {
                let reason=vu.run(1,host);
                if reason!=VuStop::Budget { return reason; }
            }
        }
        VuStop::Budget
    }
}

impl Cache {
    /// Many swift blocks were undone. Whatever did it again and again within
    /// a short time does without that form from now on.
    #[cold]
    fn recount(&mut self, now: u64) {
        let counts = &mut self.links[BAILS..];
        if now.wrapping_sub(self.counted) < BAILS_SPAN {
            for pc in (0..BAILS).filter(|&pc| counts[pc] >= BAILS_LOOK / 2) {
                let entry = &mut self.entries[pc];
                if let Some(block) = entry.block.take() {
                    if entry.plain.len() == OVERLAYS { entry.plain.remove(0); }
                    entry.plain.push(block.words);
                }
            }
            // Blocks jump to each other through the links.
            self.generation = None;
        }
        counts.fill(0);
        self.counted = now;
    }
}

fn compile(pool: &mut Pool, unit:u8, pc: usize, bytes: &[u8], touch: bool, swift: bool) -> Option<Block> {
    timed!(crate::observe::Activity::CompileVu);
    let data_mask=if unit==0 {255i32} else {1023};
    let pc_mask=2*data_mask+1;
    // Stop the guard and generated body after an unconditional delay
    // slot. Uploads beyond that point cannot change this block.
    let mut len=bytes.len();
    for (n,b) in bytes.chunks_exact(8).enumerate() {
        let control=b[7];
        if control & 0x40 !=0 || (control & 0x80 ==0 && matches!(b[3]>>1,0x20|0x21|0x24|0x25)) {
            len=len.min((n+2)*8);
            break;
        }
    }
    let mut decoded = bytes[..len].chunks_exact(8).map(|b| MicroPair::decode(
        u32::from_le_bytes(b[4..].try_into().unwrap()),
        u32::from_le_bytes(b[..4].try_into().unwrap()),
    )).collect::<Vec<_>>();
    let is_kick = |p: &MicroPair| matches!(p.pipes().1, aruanps2_vu::decode::Lower::Xgkick { .. });
    if unit == 1 {
        if let Some(i) = decoded.iter().position(is_kick) {
            decoded.truncate(i + 1);
        }
    }
    let modal = unit == 1 && swift::available();
    let swift = modal && swift && {
        let (count, swift) = swift::cut(&decoded);
        decoded.truncate(count);
        swift
    };
    let decoded = decoded.into_boxed_slice();
    let words: Box<[u8]> = bytes[..decoded.len()*8].into();
    let mut pairs = decoded.clone();
    let mut fast_pairs = decoded.clone();
    let mut a = Assembler::new(0);
    let clock = std::mem::offset_of!(Vu, cycle) as i32;

    let vi = std::mem::offset_of!(Vu, vi) as i32;

    // R12 indexes the issue log, R13 holds the clock of the last flush.
    // 32 bytes of ABI shadow space, 16 bytes of locals, one record per pair.
    // Then what the swift form keeps, and the caller's XMM6 - XMM15 (unit 1
    // only).
    let stack = (48 + LOG_PAIRS * 8 + 32) as i32 + swift::SIZE + 160 + 8;
    let saved = stack - 168;
    // Eight saved registers, return address, shadow space, fifth argument.
    let delay = stack + 64 + 8 + 32;
    let backend = MathBackend::host();
    let mode = if modal { FpMode::Swift }
        else if backend == MathBackend::Avx2 { FpMode::Avx2 }
        else { FpMode::Host };
    // Preserve machine, host and event horizon in nonvolatile registers.
    dynasm!(a; .arch x64; push rbx; push rsi; push rdi; push r12; push r13; push r14; push r15; push rbp
        // The frame is longer than a page: touch those in between.
        ; mov eax,[rsp-4096]; mov eax,[rsp-8192]; sub rsp,stack; mov r14d,[rsp+delay]; mov [rsp+32],r9; xor r12d,r12d; mov r13,[rcx+clock]
        ; mov rbx,rcx; mov rsi,rdx; mov rdi,r8);
    native::enter_avx2(&mut a);
    // External calls enter with the bytes already verified. Chained jumps
    // reuse the caller's frame, issue clock, host, delay bits and deadline.
    // A nonzero link was byte-validated in the current generation.
    // Micro RAM is immutable while VU1 executes.
    let table = delay + 8;
    #[cfg(feature = "observe")]
    if unit == 1 { dynasm!(a; mov rax,[rsp+table]; mov [rsp+swift::TABLE],rax); }
    if unit == 1 {
        for n in 0..10u8 { dynasm!(a; movups [rsp+saved+16*n as i32],Rx(6+n)); }
        dynasm!(a; xorps xmm6,xmm6; xorps xmm7,xmm7; lea rbp,[rbx+native::vi(0)]);
        native::keep_log(&mut a);
    }
    mode.enter(&mut a);
    // The interpreter and the machine do not keep the clip history. For VU1
    // `execute` has just gathered it.
    if unit == 0 { dynasm!(a; mov DWORD [rbx+Vu::CLIP_KNOWN_OFFSET as i32],0); }
    dynasm!(a; mov r9,r13);
    let chain = a.offset();
    dynasm!(a; start:);
    let shape = Shape { unit, pc, data_mask, pc_mask, backend, vi, touch };
    // A VU1 block that fits in the budget runs a second translation without
    // budget checks, publishing pipeline state only where a later reader or
    // an exit can see it. Which in-block results a precise stall reads back
    // from memory comes from a first, discarded translation.
    let fast = (unit == 1).then(|| {
        let mut dry = Assembler::new(0);
        let mut scratch = decoded.clone();
        let deps = body(&mut dry, &mut scratch, &shape, None, &mut native::Exits::default(), #[cfg(feature="observe")] &mut Vec::new());
        native::Plan::new(&decoded, deps)
    });
    let mut fast_exits = native::Exits::new(mode);
    #[cfg(feature="observe")]
    let mut marks = Vec::new();
    let finish = a.new_dynamic_label();
    if let Some(plan) = &fast {
        let precise = a.new_dynamic_label();
        if swift {
            let exact = a.new_dynamic_label();
            swift::emit(&mut a, &decoded, pc, touch, exact, finish, table, #[cfg(feature="observe")] &mut marks);
            dynasm!(a; =>exact);
        }
        dynasm!(a; lea rax,[r9+plan.bound]; cmp rax,rdi; ja =>precise);
        body(&mut a, &mut fast_pairs, &shape, Some(plan), &mut fast_exits, #[cfg(feature="observe")] &mut marks);
        dynasm!(a; jmp >done; =>precise);
    }
    let mut exits=native::Exits::new(mode);
    body(&mut a, &mut pairs, &shape, None, &mut exits, #[cfg(feature="observe")] &mut marks);
    dynasm!(a; done:);
    // These forms compare whatever the unused lanes hold: the exceptions that
    // leaves are not the next swift block's.
    if modal { mode.resume(&mut a); }
    dynasm!(a; =>finish);
    // Continue with the same issue log until a pipeline observer,
    // a full log or the scheduler requires precise state.
    let room = ((LOG_PAIRS - PAIRS) * 8) as i32;
    let current=pc as i32;
    let tpc=std::mem::offset_of!(Vu,tpc) as i32;
    if unit == 1 && decoded.last().is_some_and(is_kick) {
        dynasm!(a; jmp >leave);
    }
    dynasm!(a; cmp r9,rdi; jae >leave; test r14d,0xffff0000u32 as i32; jnz >leave
        ; cmp r12,room; jbe >space);
    native::flush(&mut a);
    if modal { native::keep_log(&mut a); }
    dynasm!(a; space:
        ; mov eax,[rbx+tpc]; cmp eax,current; je <start
        ; mov rdx,[rsp+table]; mov rax,[rdx+rax*8]; test rax,rax; jz >leave
        ; jmp rax; leave:);
    mode.restore(&mut a);
    native::flush(&mut a);
    if unit == 1 {
        native::land_sticky(&mut a);
        for n in 0..10u8 { dynasm!(a; movups Rx(6+n),[rsp+saved+16*n as i32]); }
    }
    native::leave_avx2(&mut a);
    dynasm!(a; mov eax,r14d; add rsp,stack; pop rbp; pop r15; pop r14; pop r13; pop r12; pop rdi; pop rsi; pop rbx; ret);
    exits.emit(&mut a,&pairs);
    fast_exits.emit(&mut a,&fast_pairs);
    native::constants(&mut a);
    let bytes = a.finalize().ok()?;
    let code = pool.install(&bytes)?;
    observe!(Code { unit: if unit == 0 { crate::observe::Unit::Vu0 } else { crate::observe::Unit::Vu1 },
        pc: Some(pc as u32), host: code.at(0) as usize, len: bytes.len() });
    #[cfg(feature="observe")]
    for (offset,pc) in marks { observe!(Mark {host:code.at(0) as usize,offset,pc}); }
    Some(Block { unit, words, chain, _pairs: pairs, _fast_pairs: fast_pairs, code })
}

/// What a translated body depends on besides its pairs.
struct Shape { unit: u8, pc: usize, data_mask: i32, pc_mask: i32, backend: MathBackend, vi: i32, touch: bool }

/// Translates `pairs` once: the precise form (a budget check after every
/// pair) or, with a plan, the form for a block that fits in the budget.
/// Returns the dependency tracker (what the body waited for).
fn body(a: &mut Assembler, pairs: &mut [MicroPair], shape: &Shape, plan: Option<&native::Plan>, exits: &mut native::Exits,
    #[cfg(feature="observe")] marks: &mut Vec<(usize,u32)>) -> native::Dependencies {
    let Shape { unit, pc, data_mask, pc_mask, backend, vi, touch } = *shape;
    let mut deps = native::Dependencies::micro(unit);
    deps.plan = plan.cloned();
    deps.touch = touch;
    let count=pairs.len();
    let mut prev_control=false;
    let mut may_follow_lqi=true;
    for (n,pair) in pairs.iter_mut().enumerate() {
        #[cfg(feature="observe")]
        marks.push((a.offset().0, (pc+n) as u32));
        if unit==0 { native::guard_zero(a,pair,(pc+n) as i32); }
        // The issue clock before this pair's stalls: a budget end E runs the
        // pair iff it is below E. A VU1 on its own thread reports it for
        // GIF kicks and for the pair that ends the program (an E-bit delay
        // slot, which only follows a control pair or opens a block, or D / T).
        if unit==1 && (n==0 || prev_control || native::stamped(pair)) {
            dynasm!(a; mov [rbx+Vu::PAIR_START_OFFSET as i32],r9);
        }
        deps.stall(a,pair);
        let update = pair.split_integer();
        let binary = pair.split_binary();
        // SQ reads the old VF even when the upper operation writes the
        // same lanes. No host observes local RAM until this issue returns.
        if let Some((mask,fs,it,disp,step)) = pair.split_store() {
            let from = std::mem::offset_of!(Vu,vf) as i32 + 16*fs as i32;
            let base = vi+it as i32*2;
            dynasm!(a; movzx eax,WORD [rbx+base]; add eax,disp as i32; and eax,data_mask);
            if touch { native::touch(a,true); }
            dynasm!(a; shl eax,4; add rax,[rsp+32]);
            if mask == 15 {
                dynasm!(a;movdqu xmm0,[rbx+from];movdqu [rax],xmm0);
            } else {
                for lane in 0..4 {
                    if mask & (8 >> lane) != 0 {
                        let off = lane*4;
                        dynasm!(a;mov edx,[rbx+from+off];mov [rax+off],edx);
                    }
                }
            }
            if it!=0 && step!=0 { dynasm!(a;add WORD [rbx+base],step); }
        }
        let next = (pc+n+1) as i32;
        native::emit(&mut deps,a,pair,backend,exits,n,data_mask);
        if let Some((dst,src,imm)) = update.filter(|x| x.0 != 0) {
            let from = vi + 2 * src as i32;
            let to = vi + 2 * dst as i32;
            dynasm!(a; movzx edx, WORD [rbx+from]; add edx,imm as i32; mov [rbx+to],dx);
        }
        if let Some((op,d,s,t)) = binary.filter(|r| r.1 != 0) {
            use aruanps2_vu::decode::IOp;
            let (dst,lhs,rhs) = (vi+2*d as i32,vi+2*s as i32,vi+2*t as i32);
            dynasm!(a;mov dx,WORD [rbx+lhs]);
            match op {
                IOp::Add => dynasm!(a;add dx,WORD [rbx+rhs]),
                IOp::Sub => dynasm!(a;sub dx,WORD [rbx+rhs]),
                IOp::And => dynasm!(a;and dx,WORD [rbx+rhs]),
                IOp::Or => dynasm!(a;or dx,WORD [rbx+rhs]),
            }
            dynasm!(a;mov [rbx+dst],dx);
        }
        native::control(a,pair,next & pc_mask,pc_mask,n==0 || prev_control,n+1==count,exits,plan.is_some(),may_follow_lqi);
        may_follow_lqi=matches!(pair.pipes().1, aruanps2_vu::decode::Lower::Lqi{..});
        prev_control=native::delayed(pair);
    }
    deps
}

/// A run of VU0 macro-mode operations (COP2 arithmetic, divisions, register
/// moves) that ends an EE block, compiled with the micro-block emitter: each
/// operation is an instruction paired with a NOP, without branches, TPC or
/// end bits. It issues exactly like [`Vu::issue_run`]: an operation
/// starts only while the clock is below the budget, stalls for its
/// operands, and the issue log lands the flags as the interpreter does.
pub(crate) struct MacroRun {
    _pairs: Box<[MicroPair]>,
    code: Piece,
}

/// The VF registers that COP2 macro `w` reads and writes, if [`MacroRun`]
/// knows it.
pub(crate) fn macro_use(w: u32) -> Option<[u32; 2]> {
    use aruanps2_vu::{Lower, Upper};
    if !MacroRun::supported(&[w]) { return None; }
    let pair = MacroRun::pair(w)?;
    let (upper, lower, ..) = pair.pipes();
    let written = match upper {
        Upper::Arith { acc: false, fd, .. } | Upper::Opmsub { fd, .. } => 1 << fd,
        Upper::Abs { ft, .. } | Upper::Ftoi { ft, .. } | Upper::Itof { ft, .. } => 1 << ft,
        Upper::Arith { .. } | Upper::Opmula { .. } | Upper::Clip { .. } | Upper::Nop => 0,
        Upper::Invalid(_) => return None,
    } | match lower {
        Lower::Move { ft, .. } | Lower::Mr32 { ft, .. } | Lower::Mfir { ft, .. }
        | Lower::Rnext { ft, .. } | Lower::Rget { ft, .. } => 1 << ft,
        _ => 0,
    };
    Some([pair.read_lanes().fold(0, |m, lane| m | 1 << (lane / 4)), written])
}

/// Lower word of a micro NOP.
const LOWER_NOP: u32 = 0x8000_033c;
/// Upper word of a micro NOP.
const UPPER_NOP: u32 = 0x2ff;

// Macro code takes a VU register bank and a relative issue count. It
// contains no EE address or host pointer into an emulated machine. Blocks
// at unrelated PCs may therefore share it after their normal code guards.
use std::sync::{Arc, Mutex, OnceLock, Weak};
pub(crate) type MacroCode = OnceLock<Option<MacroRun>>;
type MacroJob = (Arc<[u32]>, Weak<MacroCode>);

#[derive(Default)]
pub(crate) struct MacroCache {
    runs: std::collections::HashMap<Arc<[u32]>, Weak<MacroCode>>,
    builder: OnceLock<Option<SyncSender<MacroJob>>>,
    pool: Arc<Mutex<Pool>>,
}

impl MacroCache {
    fn start(pool: Arc<Mutex<Pool>>) -> Option<SyncSender<MacroJob>> {
        if std::env::var_os("ARUANPS2_PARALLEL_MACROS").is_none() { return None; }
        let (send, jobs) = sync_channel::<MacroJob>(64);
        std::thread::Builder::new().name("EE macro compiler".into()).spawn(move || {
            while let Ok((words, slot)) = jobs.recv() {
                if slot.strong_count() == 0 { continue; }
                let run = MacroRun::build(&words, &pool);
                // A code change may already have retired the last caller.
                if let Some(slot) = slot.upgrade() { let _ = slot.set(run); }
            }
        }).ok()?;
        Some(send)
    }

    pub(crate) fn compile(&mut self, raw: &[u32]) -> Option<Arc<MacroCode>> {
        if raw.is_empty() { return None; }
        if let Some(slot) = self.runs.get(raw).and_then(Weak::upgrade) {
            return Some(slot);
        }
        if !MacroRun::supported(raw) { return None; }
        let words: Arc<[u32]> = raw.into();
        let slot = Arc::new(OnceLock::new());
        // The index owns no executable memory. A full table can forget
        // old keys without invalidating blocks that still use their code.
        if self.runs.len() >= 4096 { self.runs.clear(); }
        self.runs.insert(words.clone(), Arc::downgrade(&slot));
        // Never wait on the compiler. Short runs, saturated queues and
        // machines without a worker use synchronous compilation.
        if raw.len() < 3 || !self.builder.get_or_init(|| Self::start(self.pool.clone())).as_ref()
            .is_some_and(|tx| tx.try_send((words, Arc::downgrade(&slot))).is_ok())
        {
            let _ = slot.set(MacroRun::build(raw, &self.pool));
        }
        Some(slot)
    }
}

impl MacroRun {
    /// The pair that issues COP2 word `w` alone: an upper operation, or a
    /// lower one beside an upper NOP. None: VI arithmetic and accesses to
    /// data memory, which stay with the interpreter.
    fn pair(w: u32) -> Option<MicroPair> {
        use aruanps2_vu::{Lower, Macro};
        let low = w & 0x01ff_ffff;
        match aruanps2_vu::decode_macro(w)? {
            Macro::Upper(_) => Some(MicroPair::decode(low, LOWER_NOP)),
            Macro::Lower(Lower::Div { .. } | Lower::Sqrt { .. } | Lower::Rsqrt { .. } | Lower::Waitq
                | Lower::Move { .. } | Lower::Mr32 { .. } | Lower::Mtir { .. } | Lower::Mfir { .. }
                | Lower::Rnext { .. } | Lower::Rget { .. } | Lower::Rinit { .. } | Lower::Rxor { .. }) =>
                Some(MicroPair::decode(UPPER_NOP, 1 << 31 | low)),
            Macro::Lower(_) => None,
        }
    }

    /// `raw` are COP2 words `pair` accepts; any other word keeps the
    /// interpreter for the whole run.
    fn supported(raw: &[u32]) -> bool {
        // Dependencies count issues in a byte.
        !raw.is_empty() && raw.len() <= 128 && std::is_x86_feature_detected!("sse4.1")
            && raw.iter().all(|&w| Self::pair(w).is_some())
    }

    #[cfg(test)]
    fn compile(raw: &[u32]) -> Option<MacroRun> {
        if !Self::supported(raw) { return None; }
        Self::build(raw, &Mutex::default())
    }

    fn build(raw: &[u32], pool: &Mutex<Pool>) -> Option<MacroRun> {
        timed!(crate::observe::Activity::CompileMacro);
        let pairs = raw.iter().map(|&w| Self::pair(w)).collect::<Option<Box<[MicroPair]>>>()?;
        let mut a = Assembler::new(0);
        let clock = std::mem::offset_of!(Vu, cycle) as i32;
        let stack = (48 + LOG_PAIRS * 8 + 40) as i32;
        let backend = MathBackend::host();
        // RCX = machine, RDX = end clock. R14D counts issued operations.
        dynasm!(a; .arch x64; push rbx; push rsi; push rdi; push r12; push r13; push r14; sub rsp,stack
            ; mov rbx,rcx; mov rdi,rdx; xor esi,esi; xor r12d,r12d; xor r14d,r14d
            ; mov QWORD [rsp+32],0; mov r13,[rcx+clock]; mov r9,r13);
        native::enter_avx2(&mut a);
        // Short runs, nearly all of them, leave their flag records in the
        // unit until something looks. Most also start with every operand
        // ready and time to spare: one check replaces those of each operation.
        let nops = pairs.iter().filter(|p| matches!(p.pipes(), (aruanps2_vu::Upper::Nop, aruanps2_vu::Lower::Nop, ..))).count();
        let late = pairs.len() - nops <= MACRO_LATE;
        if late { native::open_late(&mut a, pairs.len()); }
        let mode = FpMode::for_macros(backend, &pairs);
        mode.enter(&mut a);
        let mut fast_exits = native::Exits::new(mode);
        if late && backend != MathBackend::Scalar {
            let busy = a.new_dynamic_label();
            native::all_ready(&mut a, &pairs, busy);
            let mut deps = native::Dependencies::ready();
            for (n, pair) in pairs.iter().enumerate() {
                native::emit(&mut deps, &mut a, pair, backend, &mut fast_exits, n, 255);
            }
            dynasm!(a; mov r14d,pairs.len() as i32; jmp ->leave; =>busy);
        }
        let mut deps = native::Dependencies::new();
        let mut exits = native::Exits::new(mode);
        for (n, pair) in pairs.iter().enumerate() {
            // One record per operation at most: the log only needs a commit
            // when it would be full, not every block.
            if n != 0 && n % MACRO_FLUSH == 0 { native::flush(&mut a); }
            dynasm!(a; mov r14d,n as i32; cmp r9,rdi; jae ->leave);
            native::emit(&mut deps, &mut a, pair, backend, &mut exits, n, 255);
        }
        dynasm!(a; mov r14d,pairs.len() as i32; ->leave:);
        mode.restore(&mut a);
        native::settled(&mut a);
        if late { native::close_late(&mut a); } else { native::flush(&mut a); }
        native::leave_avx2(&mut a);
        dynasm!(a; mov eax,r14d; add rsp,stack; pop r14; pop r13; pop r12; pop rdi; pop rsi; pop rbx; ret);
        fast_exits.emit(&mut a, &pairs);
        exits.emit(&mut a, &pairs);
        native::constants(&mut a);
        let code = a.finalize().ok()?;
        let piece = pool.lock().unwrap().install(&code)?;
        observe!(Code { unit: crate::observe::Unit::Macro, pc: None, host: piece.at(0) as usize, len: code.len() });
        Some(MacroRun { _pairs: pairs, code: piece })
    }

    /// Issue operations while the clock is below `start + budget`: returns
    /// (operations issued, cycles taken) like [`Vu::issue_run`].
    pub(crate) fn run(&self, vu: &mut Vu, budget: u32) -> (u32, u32) {
        let start = vu.cycle;
        type Code = unsafe extern "win64" fn(*mut Vu, u64) -> u32;
        // SAFETY: the decoded pairs the code points at live as long as the
        // buffer; the machine is exclusive for the call and no host is used.
        let issued = unsafe {
            let call: Code = std::mem::transmute(self.code.at(0));
            call(vu, start + budget as u64)
        };
        (issued, (vu.cycle - start) as u32)
    }
}

// VU1 can overlap IOP execution only when no EE DMA can observe a
// changed SIF FIFO. Transfer ownership, and join before servicing VIF/GIF.
// The worker never holds machine references or runs past its deadline.
use crate::machine::gif::GifUnit;
use std::sync::mpsc::{sync_channel,SyncSender,Receiver};
// Short handoffs often complete before the OS can park and wake a
// thread. Bound polling so a paused game never keeps a core spinning.
fn receive<T>(rx: &Receiver<T>) -> Result<T, std::sync::mpsc::RecvError> {
    for _ in 0..256 {
        if let Ok(value) = rx.try_recv() { return Ok(value); }
        std::hint::spin_loop();
    }
    rx.recv()
}

struct Job {
    vu: Vu,
    gif: GifUnit,
    end: u64,
    /// Micro memory generation the worker's links were compiled for.
    generation: u64,
    invalidate: bool,
}
pub struct Worker {
    tx: SyncSender<Box<Job>>,
    rx: Receiver<(Box<Job>,VuStop)>,
    spare: Option<Box<Job>>,
    invalidate: bool,
    backoff: u8,
}
impl Worker {
    pub(crate) fn open() -> Option<Self> {
        let (tx,jobs) = sync_channel::<Box<Job>>(1);
        let (reply,rx) = sync_channel(1);
        std::thread::Builder::new().name("AruanPS2 VU1".into()).spawn(move || {
            crate::cores::busy_thread();
            let mut jit = Cache::new();
            while let Ok(mut job) = receive(&jobs) {
                let Job { vu, gif, end, generation, invalidate } = &mut *job;
                if *invalidate { jit.invalidate_links(); }
                let budget = end.saturating_sub(vu.cycle);
                let host = &mut Vu1Host { gif };
                // The micro memory generation invalidates stale links; jobs
                // in a row reuse the compiled blocks instead of flushing the
                // whole link table (a per-slice job must not pay for it).
                let stop = jit.run_generation(vu, host, budget, *generation);
                if reply.send((job,stop)).is_err() { break; }
            }
        }).ok()?;
        let spare = Some(Box::new(Job { vu: Vu::new(1), gif: GifUnit::new(), end: 0, generation: 0, invalidate: true }));
        Some(Self { tx,rx,spare,invalidate:true,backoff:0 })
    }
    pub fn invalidate_links(&mut self) { self.invalidate = true; }

    /// The EE can exit on a failed guard before its predicted deadline.
    /// Keep a rollback point until the EE actually reaches that clock.
    /// XGKICK only appends to PATH1, so an empty input queue is enough.
    pub fn begin_ee(&mut self, vu:&mut Vu, gif:&mut GifUnit, end:u64, generation:u64) -> bool {
        if !vu.running() || end.saturating_sub(vu.cycle) < 1024 || !gif.p1.is_empty() {
            return false;
        }
        if self.backoff > 0 { self.backoff -= 1; return false; }
        vu.checkpoint_into(&mut self.spare.as_mut().unwrap().vu);
        self.begin(vu,gif,end,generation);
        true
    }

    pub fn finish_ee(&mut self, vu:&mut Vu, gif:&mut GifUnit, reached:bool) -> Option<VuStop> {
        let start = vu.cycle;
        let stop = self.finish(vu,gif);
        if !reached {
            observe!(WorkerRollback { cycle: start });
            vu.rollback_from(&mut self.spare.as_mut().unwrap().vu);
            gif.p1.clear();
            self.backoff = 32;
            return None;
        }
        if vu.cycle.saturating_sub(start) < 512 { self.backoff = 16; }
        Some(stop)
    }

    pub fn begin(&mut self, vu: &mut Vu, gif: &mut GifUnit, end: u64, generation: u64) {
        observe!(WorkerStart { cycle: vu.cycle, deadline: end });
        let mut job = self.spare.take().unwrap();
        std::mem::swap(&mut job.vu,vu);
        std::mem::swap(&mut job.gif,gif);
        job.end = end;
        job.generation = generation;
        job.invalidate = std::mem::take(&mut self.invalidate);
        self.tx.send(job).expect("VU1 worker stopped");
    }
    pub fn finish(&mut self, vu: &mut Vu, gif: &mut GifUnit) -> VuStop {
        timed!(crate::observe::Activity::Join);
        let (mut job,stop) = receive(&self.rx).expect("VU1 worker stopped");
        std::mem::swap(&mut job.vu,vu);
        std::mem::swap(&mut job.gif,gif);
        self.spare = Some(job);
        observe!(WorkerEnd { cycle: vu.cycle });
        stop
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ee_macro_cache_reuses_only_identical_live_sequences() {
        use std::sync::Arc;
        if !std::is_x86_feature_detected!("sse4.1") { return; }
        let mut cache = MacroCache::default();
        let add = 0x4be2_0868;
        let other = add ^ (1 << 6);
        let first = cache.compile(&[add, other]).unwrap();
        let again = cache.compile(&[add, other]).unwrap();
        assert!(Arc::ptr_eq(&first, &again));
        let changed = cache.compile(&[add, add]).unwrap();
        let shorter = cache.compile(&[add]).unwrap();
        assert!(!Arc::ptr_eq(&first, &changed));
        assert!(!Arc::ptr_eq(&first, &shorter));
        assert!(cache.compile(&[]).is_none());
        assert!(cache.compile(&[0]).is_none());
        let weak = Arc::downgrade(&first);
        drop((first, again));
        assert!(weak.upgrade().is_none());
        assert!(cache.compile(&[add, other]).is_some());
    }

    #[test]
    fn queued_macro_keeps_its_own_source_until_publication() {
        use std::sync::Arc;
        if !std::is_x86_feature_detected!("sse4.1") { return; }
        // Hold the queue locally to exercise the exact pending state
        // without relying on host scheduling or a timeout.
        let (tx, rx) = sync_channel(1);
        let mut cache = MacroCache::default();
        assert!(cache.builder.set(Some(tx)).is_ok());
        let mut words = [0x4be2_0868; 4];
        let pending = cache.compile(&words).unwrap();
        assert!(pending.get().is_none());
        assert!(Arc::ptr_eq(&pending, &cache.compile(&words).unwrap()));
        words[0] ^= 1 << 6;
        // A full queue compiles the replacement on the calling thread.
        let replacement = cache.compile(&words).unwrap();
        assert!(replacement.get().unwrap().is_some());
        let (original, weak) = rx.try_recv().unwrap();
        assert_ne!(original[0], words[0]);
        assert!(Arc::ptr_eq(&pending, &weak.upgrade().unwrap()));
        assert!(pending.set(MacroRun::compile(&original)).is_ok());
        let run = pending.get().unwrap().as_ref().unwrap();
        let mut vu = Vu::new(0);
        vu.vf[1] = [1f32.to_bits();4];
        vu.vf[2] = [2f32.to_bits();4];
        let mut slow = vu.clone();
        let ops: Vec<_> = original.iter().map(|&w| aruanps2_vu::decode_macro(w).unwrap()).collect();
        assert_eq!(run.run(&mut vu, 32), slow.issue_run(&ops, 32));
        assert_eq!(vu.vf, slow.vf);
    }

    #[test]
    fn vu0_wrap_and_peer_window_match_single_issue() {
        let mut cache=Cache::new();
        cache.enabled=true;
        for addr in [0xffu16,0x3ff,0x400,0xbff,0xc00,0xffff] {
            let mut vu=Vu::new(0);
            vu.vi[3]=addr;
            vu.vf[1]=[1f32.to_bits();4];
            vu.vf[2]=[2f32.to_bits();4];
            for (pc,lo) in [(511,0x8000033cu32),(0,(1<<25)|(15<<21)|(3<<16)|(1<<11)|1),
                             (1,(15<<21)|(4<<16)|(3<<11)|1),(2,0x8000033c)] {
                vu.micro[pc*8..pc*8+4].copy_from_slice(&lo.to_le_bytes());
                vu.micro[pc*8+4..pc*8+8].copy_from_slice(&0x01e20868u32.to_le_bytes());
            }
            vu.start(511);
            let mut slow=vu.clone();
            let (mut peer,mut other)=(Vu::new(1),Vu::new(1));
            cache.invalidate_links();
            for cycles in [2,1,1,8] {
                let reason=cache.run_zero(&mut vu,&mut crate::bus::Vu0Host{vu1:&mut peer,join:None},cycles,0);
                assert_eq!(reason,slow.run(cycles,&mut crate::bus::Vu0Host{vu1:&mut other,join:None}));
                let (mut a,mut b)=(aruan_snap::Writer::new(),aruan_snap::Writer::new());
                vu.save(&mut a); peer.save(&mut a);
                slow.save(&mut b); other.save(&mut b);
                assert!(a.buf==b.buf,"{addr:x} cycle {}",vu.cycle);
            }
            assert!(cache.links[511]!=0);
        }
    }

    /// Compiled VU0 macro runs against `Vu::issue_run`: random COP2 words
    /// (arithmetic, divisions and their waits, register moves, the random
    /// register) over a few registers (dependent stalls), operands of every
    /// class (zero, denormal, tiny, ordinary, huge, exponent 255), results
    /// and flags still in flight from earlier operations, every budget.
    #[test]
    fn macro_budgets_and_helpers_preserve_the_host_mode() {
        if !std::is_x86_feature_detected!("avx2") { return; }
        let words = [0x4be2_0868, 0x4bc4_196a, 0x4be1_20ed, 0x4be2_08e8];
        let ops: Vec<_> = words.iter().map(|&w| aruanps2_vu::decode_macro(w).unwrap()).collect();
        let run = MacroRun::compile(&words).unwrap();
        for value in [0x3e92_0123, 0x7fff_ffff, 0x0080_0000] {
            for budget in [0, 1, 2, 3, 20] {
                let mut fast = Vu::new(0);
                fast.vf[1] = [0x3f80_0123; 4];
                fast.vf[2] = [0x3f80_0765; 4];
                fast.vf[4] = [value; 4];
                let mut slow = fast.clone();
                let issued = crate::code::check_mxcsr(|| run.run(&mut fast, budget));
                assert_eq!(issued, slow.issue_run(&ops, budget));
                let (mut a, mut b) = (aruan_snap::Writer::new(), aruan_snap::Writer::new());
                fast.save(&mut a);
                slow.save(&mut b);
                assert!(a.buf == b.buf, "value {value:08x}, budget {budget}");
            }
        }
    }

    #[test]
    fn wider_guards_match_vu_results_and_delayed_flags() {
        if !native::avx2() { return; }
        // ADD, SUB, MULx and a partial MULx with the same operands. Include
        // opposite signs, close cancellation and exceptional inactive lanes.
        let words = [0x4be2_08e8, 0x4be2_092c, 0x4be2_0958, 0x4b82_0998];
        let ops: Vec<_> = words.iter().map(|&w| aruanps2_vu::decode_macro(w).unwrap()).collect();
        let run = MacroRun::compile(&words).unwrap();
        let check = |fs: [u32;4], ft: u32| {
            let mut fast = Vu::new(0);
            fast.vf[1] = fs;
            fast.vf[2] = [ft, ft ^ 0x8000_0000, ft, ft];
            let mut slow = fast.clone();
            let issued = crate::code::check_mxcsr(|| run.run(&mut fast, 100));
            assert_eq!(issued, slow.issue_run(&ops, 100));
            let (mut a, mut b) = (aruan_snap::Writer::new(), aruan_snap::Writer::new());
            fast.save(&mut a);
            slow.save(&mut b);
            assert!(a.buf == b.buf, "fs={fs:x?}, ft={ft:x}");
        };
        for e in 0..=255u32 {
            let ft = (e << 23) | 0x7f_ffff;
            for bound in [127u32,128,380,381] {
                let x = bound.saturating_sub(e).min(255) << 23;
                check([x, x | 0x807f_ffff, 0, 0x8000_0000], ft);
            }
            check([ft - 1, ft, ft ^ 0x8000_0000, 0], ft);
            check([ft, 1, 0xffff_ffff, 0x8000_0000], ft);
        }
        check([0, 0x8000_0000, 0x3eff_ffff, 0x3e80_0000], 0xff7f_fffe);
        check([0x7ef9_43a4, 0, 0x6a50_4e5c, 0xe83e_d12e], 0x3cef_1360);
    }

    #[test]
    fn immediate_add_alignment_matches_scalar_for_both_exponent_orders() {
        if !native::avx2() { return; }
        // ADDi.xyzw, ADDAi.xz and an ACC consumer. Compare the pending
        // pipeline and flags as well as the registers at each budget exit.
        let words = [0x4be0_08a2, 0x4b40_0a3e, 0x4be2_18c9];
        let ops: Vec<_> = words.iter().map(|&w| aruanps2_vu::decode_macro(w).unwrap()).collect();
        let run = MacroRun::compile(&words).unwrap();
        for gap in 0..=95 {
            let small = (80 + (95-gap)/2) << 23 | 0x55_5555;
            let large = small + (gap << 23);
            for (x, i) in [(small, large), (large, small), (large, 0x8000_0000),
                           (small, 0x7fff_ffff), (large, 1)] {
                let mut base = Vu::new(0);
                base.i = i;
                base.vf[1] = [x, x ^ 0x8000_0000, x | 0x7f_ffff, 0x8000_0000];
                base.vf[3] = [0x3f80_0000; 4];
                for budget in [1, 2, 16] {
                    let (mut fast, mut slow) = (base.clone(), base.clone());
                    let got = crate::code::check_mxcsr(|| run.run(&mut fast, budget));
                    assert_eq!(got, slow.issue_run(&ops, budget));
                    let (mut a, mut b) = (aruan_snap::Writer::new(), aruan_snap::Writer::new());
                    fast.save(&mut a);
                    slow.save(&mut b);
                    assert!(a.buf == b.buf, "fs={x:x}, i={i:x}, budget={budget}");
                }
            }
        }
    }

    #[test]
    fn compiled_macro_runs_issue_like_the_interpreter() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let value = |r: u64| {
            let exp = match r % 8 {
                0 => 0, 1 => (r >> 8) as u32 % 80, 2 => 176 + (r >> 8) as u32 % 80,
                3 if r & 0x100 != 0 => 255, _ => 110 + (r >> 8) as u32 % 36,
            };
            ((r >> 63) as u32) << 31 | exp << 23 | ((r >> 20) as u32 & 0x7f_ffff) * ((r >> 40) & 1) as u32
        };
        let (mut compiled, mut lower) = (0, 0);
        // Also cross the native issue log boundary with results in flight.
        let lengths = [MACRO_FLUSH-1, MACRO_FLUSH, MACRO_FLUSH+1, 98, 110, 120, 128];
        for trial in 0..400 + lengths.len() {
            let mut words = Vec::new();
            let long = trial.checked_sub(400).map(|i| lengths[i]);
            while words.len() < long.unwrap_or_else(|| 1 + (next() % 40) as usize) {
                let r = next();
                let funct = if r & 3 == 0 { 0x3c | (r >> 2) as u32 & 3 } else { (r >> 2) as u32 % 0x30 };
                let fields = 0x25 << 25 | ((r >> 8) as u32 & 15) << 21 | ((r >> 12) as u32 % 6) << 16
                    | ((r >> 16) as u32 % 6) << 11;
                let raw = if trial % 3 != 0 && r >> 32 & 1 == 0 {
                    // MOVE MR32 / DIV SQRT RSQRT WAITQ / MTIR MFIR / RNEXT RGET RINIT RXOR.
                    let code = [0x30, 0x31, 0x38, 0x38, 0x39, 0x3a, 0x3b, 0x3b, 0x3c, 0x3d, 0x40, 0x41, 0x42, 0x43]
                        [(r >> 34) as usize % 14];
                    fields | (code >> 2) << 6 | 0x3c | code & 3
                } else {
                    fields | ((r >> 20) as u32 & 31) << 6 | funct
                };
                match aruanps2_vu::decode_macro(raw) {
                    Some(aruanps2_vu::Macro::Upper(_)) => words.push(raw),
                    Some(_) if raw & 0x3c == 0x3c && MacroRun::pair(raw).is_some() => { lower += 1; words.push(raw); }
                    _ => {}
                }
            }
            let Some(run) = MacroRun::compile(&words) else {
                assert!(long.is_none(), "long upper run should compile");
                continue;
            };
            compiled += 1;
            let mut base = Vu::new(0);
            for r in 0..8 {
                base.vf[r] = std::array::from_fn(|_| value(next()));
                base.vi[r] = if r == 0 { 0 } else { next() as u16 };
            }
            base.r = 0x3f80_0000 | next() as u32 & 0x7f_ffff;
            base.vf[0] = [0, 0, 0, 0x3f80_0000];
            base.acc = std::array::from_fn(|_| value(next()));
            base.q = value(next());
            base.i = value(next());
            base.cycle = if trial % 2 == 0 { u32::MAX as u64 - 4 } else { next() % 1000 };
            // Leave results and flags in flight.
            let ops: Vec<_> = words.iter().map(|&w| aruanps2_vu::decode_macro(w).unwrap()).collect();
            base.issue_run(&ops[..ops.len().min(3)], 3);
            base.cycle += next() % 3;
            let short = [0, 1, 2, 3, 5, 9, (next() % 120) as u32, 1000];
            let budgets: &[u32] = if long.is_some() {
                &[0, 1, 5, 24, 25, 48, 95, 96, 97, 98, 120, 128, 1000]
            } else { &short };
            for &budget in budgets {
                let (mut fast, mut slow) = (base.clone(), base.clone());
                let want = slow.issue_run(&ops, budget);
                let got = if native::avx2() {
                    crate::code::check_mxcsr(|| run.run(&mut fast, budget))
                } else {
                    run.run(&mut fast, budget)
                };
                assert_eq!(got, want, "trial {trial} budget {budget}: issued / cycles");
                let (mut a, mut b) = (aruan_snap::Writer::new(), aruan_snap::Writer::new());
                fast.save(&mut a);
                slow.save(&mut b);
                assert!(a.buf == b.buf, "trial {trial} budget {budget} {words:08x?}: first mismatch {:?}",
                    a.buf.iter().zip(&b.buf).position(|(x, y)| x != y));
            }
        }
        assert!(compiled > 300 && lower > 1000, "{compiled} runs, {lower} lower operations");
        // VI arithmetic and data memory stay with the interpreter.
        for raw in [0x4a01_1070u32, 0x4a01_1072, 0x4be1_137c, 0x4be1_137d] {
            assert!(MacroRun::compile(&[raw]).is_none(), "{raw:08x}");
        }
    }

    /// MAC and CLIP reads answered from the issue log inside compiled code
    /// (FMAND / FMEQ / FMOR / FCGET) against the interpreter: random VU1
    /// programs mixing arithmetic with every operand class (plain and full
    /// MAC records), CLIP judgements, dependent stalls and flag reads at
    /// every distance from their producers, cut at many budgets.
    #[test]
    fn logged_flag_reads_match_the_interpreter() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let value = |r: u64| {
            let exp = match r % 8 {
                0 => 0, 1 => (r >> 8) as u32 % 80, 2 => 176 + (r >> 8) as u32 % 79,
                3 => [255, 1, 254, 80, 175, 176][(r >> 8) as usize % 6],
                _ => 110 + (r >> 8) as u32 % 36,
            };
            ((r >> 63) as u32) << 31 | exp << 23 | ((r >> 20) as u32 & 0x7f_ffff)
        };
        let mut gif = GifUnit::new();
        let mut host = Vu1Host { gif: &mut gif };
        let mut cache = Cache::new();
        cache.enabled = true;
        for trial in 0..400 {
            let mut vu = Vu::new(1);
            for r in 1..8 { vu.vf[r] = std::array::from_fn(|_| value(next())); }
            vu.acc = std::array::from_fn(|_| value(next()));
            for r in 1..8 { vu.vi[r] = next() as u16; }
            vu.mac = next() as u16;
            vu.clip = next() as u32 & 0xff_ffff;
            // Clocks near 0 (no wrap below the latency) and far from it.
            vu.cycle = if trial % 2 == 0 { 0 } else { next() % (1 << 40) };
            let base = (trial % 4) * 200;
            let len = 20 + (next() % 40) as usize;
            for n in 0..len {
                let r = next();
                let (fs, ft, fd) = (1 + (r >> 8) as u32 % 6, 1 + (r >> 12) as u32 % 6, 1 + (r >> 16) as u32 % 6);
                let dest = 1 + (r >> 20) as u32 % 15;
                let mut upper = match r % 6 {
                    0 => 0x02ff,
                    1 => 0xe << 21 | ft << 16 | fs << 11 | (0x1f >> 2) << 6 | 0x3c | 3,
                    k => dest << 21 | ft << 16 | fs << 11 | fd << 6 | [0x28, 0x2c, 0x2a, 0x29][k as usize - 2],
                };
                let (it, is) = (1 + (r >> 24) as u32 % 7, 1 + (r >> 28) as u32 % 7);
                let lower = match (r >> 32) % 6 {
                    0 => 0x1a << 25 | it << 16 | is << 11,
                    1 => 0x18 << 25 | it << 16 | is << 11,
                    2 => 0x1b << 25 | it << 16 | is << 11,
                    3 | 4 => 0x1c << 25 | it << 16,
                    _ => 0x8000_033c,
                };
                if n == len - 2 { upper |= aruanps2_vu::E_BIT; }
                let at = (base + n) * 8;
                vu.micro[at..at + 4].copy_from_slice(&lower.to_le_bytes());
                vu.micro[at + 4..at + 8].copy_from_slice(&upper.to_le_bytes());
            }
            vu.start(base as u32);
            let mut slow = vu.clone();
            cache.invalidate_links();
            for budget in [1, 2, 3, 5, 7, 11, 4, 30, 200] {
                let reason = cache.run(&mut vu, &mut host, budget);
                assert_eq!(reason, slow.run(budget, &mut host), "trial {trial}");
                let (mut a, mut b) = (aruan_snap::Writer::new(), aruan_snap::Writer::new());
                vu.save(&mut a);
                slow.save(&mut b);
                assert!(a.buf == b.buf, "trial {trial} budget {budget}: first mismatch {:?}, vi {:?} vs {:?}",
                    a.buf.iter().zip(&b.buf).position(|(x, y)| x != y), vu.vi, slow.vi);
                if reason == VuStop::Ended { break; }
            }
        }
    }

    /// Q results land inline in compiled code (DIV / SQRT / RSQRT / WAITQ
    /// stall for the result in flight, Q operands read it once due) and DIV
    /// / SQRT issue inline on normal operands; P consumers (MFP, WAITP, EFU)
    /// still take the helper. Random VU1 programs mixing them with every
    /// operand class (zero, denormal, exponent 255, quotients that overflow
    /// or underflow) at every distance, cut at many budgets, must leave the
    /// whole unit as the interpreter does.
    #[test]
    fn q_results_and_divisions_match_the_interpreter() {
        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let value = |r: u64| {
            let exp = match r % 8 {
                0 => 0, 1 => [255, 254, 1, 2, 253][(r >> 8) as usize % 5],
                2 => 1 + (r >> 8) as u32 % 30, 3 => 225 + (r >> 8) as u32 % 30,
                _ => 100 + (r >> 8) as u32 % 56,
            };
            let mantissa = if r % 16 == 9 { 0 } else { (r >> 20) as u32 & 0x7f_ffff };
            ((r >> 63) as u32) << 31 | exp << 23 | mantissa
        };
        let mut gif = GifUnit::new();
        let mut host = Vu1Host { gif: &mut gif };
        let mut cache = Cache::new();
        cache.enabled = true;
        for trial in 0..600 {
            let mut vu = Vu::new(1);
            for r in 1..8 { vu.vf[r] = std::array::from_fn(|_| value(next())); }
            vu.acc = std::array::from_fn(|_| value(next()));
            vu.q = value(next());
            vu.p = value(next());
            vu.cycle = if trial % 2 == 0 { 0 } else { next() % (1 << 40) };
            let base = (trial % 4) * 200;
            let len = 16 + (next() % 40) as usize;
            for n in 0..len {
                let r = next();
                let (fs, ft, fd) = (1 + (r >> 8) as u32 % 7, 1 + (r >> 12) as u32 % 7, 1 + (r >> 16) as u32 % 7);
                let dest = 1 + (r >> 20) as u32 % 15;
                let (fsf, ftf) = ((r >> 24) as u32 & 3, (r >> 26) as u32 & 3);
                let mut upper = match r % 7 {
                    0 | 1 => 0x02ff,
                    k @ 2..=4 => dest << 21 | fs << 11 | fd << 6 | [0x1c, 0x20, 0x21][k as usize - 2],
                    5 => dest << 21 | fs << 11 | fd << 6 | 0x24,
                    _ => dest << 21 | ft << 16 | fs << 11 | fd << 6 | 0x2a,
                };
                let field = ftf << 23 | fsf << 21 | ft << 16 | fs << 11;
                let lower = 0x8000_0000 | match (r >> 32) % 12 {
                    0 | 1 | 2 => field | 0x3bc,
                    3 | 4 => field | 0x3bd,
                    5 => field | 0x3be,
                    6 => 0x3bf,
                    7 => dest << 21 | ft << 16 | 0x67c,
                    8 => fsf << 21 | fs << 11 | 0x7be,
                    9 => 0x7bf,
                    _ => 0x33c,
                };
                if n == len - 2 { upper |= aruanps2_vu::E_BIT; }
                let at = (base + n) * 8;
                vu.micro[at..at + 4].copy_from_slice(&lower.to_le_bytes());
                vu.micro[at + 4..at + 8].copy_from_slice(&upper.to_le_bytes());
            }
            vu.start(base as u32);
            let mut slow = vu.clone();
            cache.invalidate_links();
            for budget in [1, 2, 3, 5, 7, 8, 13, 4, 30, 400] {
                let reason = cache.run(&mut vu, &mut host, budget);
                assert_eq!(reason, slow.run(budget, &mut host), "trial {trial}");
                let (mut a, mut b) = (aruan_snap::Writer::new(), aruan_snap::Writer::new());
                vu.save(&mut a);
                slow.save(&mut b);
                assert!(a.buf == b.buf, "trial {trial} budget {budget}: first mismatch {:?}, q {:08x} vs {:08x}, status {:04x} vs {:04x}, vf {:08x?} vs {:08x?}",
                    a.buf.iter().zip(&b.buf).position(|(x, y)| x != y), vu.q, slow.q, vu.status, slow.status, vu.vf, slow.vf);
                if reason == VuStop::Ended { break; }
            }
        }
    }

    /// The swift block form against the interpreter: random VU1 programs of
    /// everything it takes over (arithmetic with every operand source and
    /// lane mask, conversions, loads and stores of both kinds, integer
    /// operations, branches and loops, divisions, MAC and clip flag reads),
    /// with now and then an operand it has to give up on, on registers and
    /// memory that depend on each other.
    #[test]
    fn swift_blocks_match_the_interpreter() {
        if !swift::available() { return; }
        let mut seed = 0x3C6E_F372_FE94_F82Bu64;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let mut gif = GifUnit::new();
        let mut host = Vu1Host { gif: &mut gif };
        let (mut left, mut undone, mut compiled) = (0, 0, 0);
        for trial in 0..4000usize {
            let mut cache = Cache::touching();
            cache.enabled = true;
            // One value in `odd` is not an ordinary number.
            let odd = [1 << 20, 400, 60, 12][trial % 4];
            let value = |r: u64| {
                let exp = if (r >> 40) % odd == 0 {
                    [0, 0, 1, 3, 40, 200, 253, 254, 255][(r >> 8) as usize % 9]
                } else if r >> 60 == 0 { return 0 } else { 118 + (r >> 8) as u32 % 18 };
                let mantissa = if r & 0x30 == 0 { (r >> 20) as u32 & 0x7f_ffff } else { ((r >> 20) as u32 & 3) << 21 };
                ((r >> 63) as u32) << 31 | exp << 23 | mantissa
            };
            let mut vu = Vu::new(1);
            vu.touch = Some(aruanps2_vu::Touch::new());
            for r in 1..32 { vu.vf[r] = std::array::from_fn(|_| value(next())); }
            for q in vu.data.chunks_exact_mut(4) { q.copy_from_slice(&value(next()).to_le_bytes()); }
            vu.acc = std::array::from_fn(|_| value(next()));
            for r in 1..16 { vu.vi[r] = next() as u16 & 0x3ff; }
            vu.vi[15] = 3;
            vu.status = 0xc0 | next() as u16 & 0xf3f;
            vu.mac = next() as u16;
            vu.clip = next() as u32 & 0xff_ffff;
            (vu.i, vu.q, vu.p) = (value(next()), value(next()), value(next()));
            (vu.top, vu.itop) = (next() as u16 & 0x3ff, next() as u16 & 0x3ff);
            vu.cycle = match trial % 3 { 0 => 0, 1 => next() % (1 << 40), _ => (1 << 32) - next() % 48 };
            // Few registers: dependences. Many: evictions.
            let regs = [4, 9, 32][trial / 4 % 3];
            let len = 8 + (next() % 60) as usize;
            let mut slot = false;
            for n in 0..len {
                let (r, s) = (next(), next());
                let reg = |r: u64| (r % regs) as u32;
                let (fs, ft, fd) = (reg(r >> 8), reg(r >> 16), reg(r >> 24));
                let dest = if r >> 60 & 1 == 0 { 15 } else { [14, 14, 8, 4, 2, 1, 12, 3, 7, 13][(r >> 32) as usize % 10] };
                let plain = |op: u32| dest << 21 | ft << 16 | fs << 11 | fd << 6 | op;
                let wide = |code: u32| dest << 21 | ft << 16 | fs << 11 | (code >> 2) << 6 | 0x3c | code & 3;
                let mut upper = match r % 20 {
                    0 | 1 => 0x02ff,
                    2 => 0xe << 21 | ft << 16 | fs << 11 | 0x1ff,
                    // MAX / MINI: by field, whole, with I.
                    3 | 4 => plain([0x10, 0x13, 0x14, 0x17, 0x2b, 0x2f, 0x1d, 0x1f][(s >> 8) as usize % 8]),
                    // ITOF0 - 15, FTOI0 - 15, ABS.
                    5 | 6 => wide(if s >> 12 & 7 == 0 { 0x1d } else { 0x10 + (s >> 8) as u32 % 8 }),
                    // Into ACC: by field, with Q and I, whole, OPMULA.
                    7..=12 => wide([0, 5, 8, 0xb, 0xe, 0x18, 0x1b, 0x1a, 0x1c, 0x1e, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27,
                        0x28, 0x29, 0x2a, 0x2c, 0x2d, 0x2e][(s >> 8) as usize % 24]),
                    // The same into a register.
                    _ => plain([0, 3, 4, 6, 8, 9, 0xe, 0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1e, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27,
                        0x28, 0x29, 0x2a, 0x2c, 0x2d, 0x2e][(s >> 8) as usize % 27]),
                };
                if upper & 0x3f == 0x2e { upper |= 0xe << 21; upper &= !(1 << 21); }
                if upper & 0x7ff == 0x2fe { upper |= 0xe << 21; upper &= !(1 << 21); }
                let (it, is, id) = ((s >> 16) as u32 % 15, (s >> 20) as u32 % 16, (s >> 24) as u32 % 15);
                let far = (s >> 32) as u32;
                let two = |code: u32, t: u32, s: u32| 0x8000_003c | dest << 21 | t << 16 | s << 11 | (code >> 2) << 6 | code & 3;
                let mut lower = match (s >> 40) % 44 {
                    0..=4 => dest << 21 | ft << 16 | is << 11 | far & 0x7ff,
                    5..=7 => 1 << 25 | dest << 21 | it << 16 | fs << 11 | far & 0x7ff,
                    8 | 9 => two(0x34, ft, is),
                    10 => two(0x36, ft, is),
                    11 => two(0x35, is, fs),
                    12 => two(0x37, is, fs),
                    13 => two(0x30, ft, fs),
                    14 => two(0x31, ft, fs),
                    15 => two(0x3d, ft, is),
                    16 => 0x8000_03fc | (far & 3) << 21 | it << 16 | fs << 11,
                    17 | 18 => 0x8000_03bc | (far >> 4 & 1) << 1 | (far & 15) << 21 | ft << 16 | fs << 11,
                    19 => 0x8000_03bd | (far & 3) << 23 | ft << 16,
                    20 => 0x8000_03bf,
                    21 => (4 + (far & 1)) << 25 | (8 >> (far >> 1 & 3)) << 21 | it << 16 | is << 11 | far >> 3 & 0x7ff,
                    22 => 0x8000_003c | (0x3e + (far & 1)) >> 2 << 6 | 2 + (far & 1) | (8 >> (far >> 1 & 3)) << 21 | it << 16 | is << 11,
                    23 | 24 => (8 + (far & 1)) << 25 | (far >> 1 & 15) << 21 | it << 16 | is << 11 | far >> 5 & 0x7ff,
                    25 => 0x8000_0032 | it << 16 | is << 11 | (far & 31) << 6,
                    26 | 27 => 0x8000_0030 | [0, 1, 4, 5][far as usize & 3] | it << 16 | is << 11 | id << 6,
                    28 => 0x8000_06bc | far & 1 | it << 16,
                    29 | 30 => (0x18 + [0, 2, 3][far as usize % 3]) << 25 | it << 16 | is << 11,
                    31 => 0x1c << 25 | it << 16,
                    32 => [0x10, 0x12, 0x13][far as usize % 3] << 25 | (far >> 8) & 0xff_ffff,
                    // ESADD ERSADD ELENG, and ERLENG, which has no such form.
                    40 | 41 => 0x8000_0000 | fs << 11 | if far & 15 == 0 { 0x73f } else { [0x73c, 0x73d, 0x73e, 0x73e][(far >> 4) as usize & 3] },
                    // MFP, WAITP.
                    42 => two(0x64, ft, 0),
                    43 => if far & 3 == 0 { 0x8000_07bf } else { two(0x64, ft, 0) },
                    // Forward branches: any condition, BAL.
                    33..=35 if n + 8 < len => [0x20, 0x21, 0x28, 0x29, 0x2c, 0x2d, 0x2e, 0x2f][far as usize & 7] << 25 | it << 16 | is << 11 | 1 + (far >> 4) % 5,
                    // Back to the start three times.
                    36 if n + 6 == len => 0x29 << 25 | 15 << 16 | (0x7ff - n as u32) & 0x7ff,
                    _ => 0x8000_033c,
                };
                if n + 7 == len { lower = 9 << 25 | 15 << 16 | 15 << 11 | 1; }
                let branch = matches!(lower >> 25, 0x20 | 0x21 | 0x28..=0x2f);
                if branch && slot { lower = 0x8000_033c; }
                slot = branch && !slot;
                if s >> 56 == 0 && !slot { (upper, lower) = (upper | 1 << 31, value(next())); }
                if n == len - 2 { upper |= aruanps2_vu::E_BIT; }
                vu.micro[n * 8..n * 8 + 4].copy_from_slice(&lower.to_le_bytes());
                vu.micro[n * 8 + 4..n * 8 + 8].copy_from_slice(&upper.to_le_bytes());
            }
            vu.start(0);
            let budgets: &[u64] = [&[1 << 16][..], &[90, 5, 200, 31, 1 << 16], &[1, 40, 2, 1 << 16]][trial % 3];
            let (mut fast, mut slow) = (vu.clone(), vu);
            for &budget in budgets {
                let budget = budget.min(3000);
                let reason = cache.run(&mut fast, &mut host, budget);
                assert_eq!(reason, slow.run(budget, &mut host), "trial {trial}");
                let (mut a, mut b) = (aruan_snap::Writer::new(), aruan_snap::Writer::new());
                fast.save(&mut a);
                slow.save(&mut b);
                assert_eq!(fast.p, slow.p, "trial {trial}: P register");
                assert!(a.buf == b.buf, "trial {trial} budget {budget} of {len} pairs: first mismatch {:?}, clock {} vs {}, status {:03x} vs {:03x}, vi {:x?} vs {:x?}, vf {:?}, acc {:08x?} vs {:08x?}, q {:08x} vs {:08x}",
                    a.buf.iter().zip(&b.buf).position(|(x, y)| x != y), fast.cycle, slow.cycle, fast.status, slow.status, fast.vi, slow.vi,
                    (0..32).find(|&r| fast.vf[r] != slow.vf[r]).map(|r| format!("{r}: {:08x?} vs {:08x?}", fast.vf[r], slow.vf[r])),
                    fast.acc, slow.acc, fast.q, slow.q);
                if cache.links[2 * BAILS] == 0 {
                    let (a, b) = (fast.touch.as_ref().unwrap(), slow.touch.as_ref().unwrap());
                    assert!(a.read == b.read && a.written == b.written, "trial {trial}: access clocks");
                }
                if reason == VuStop::Ended { break; }
            }
            left += cache.links[2 * BAILS + 1];
            undone += cache.links[2 * BAILS];
            compiled += usize::from(cache.entries.iter().any(|e| e.block.is_some()));
        }
        // All hosts run the same 4,000 comparisons above. Only the wide
        // emitter uses speculative blocks and their rollback counters.
        assert!(compiled > 2_000, "{compiled} programs produced native blocks");
        if swift::available() {
            assert!(left > 2_000 && undone > 500, "{left} swift blocks, {undone} undone");
        } else {
            assert_eq!((left, undone), (0, 0));
        }
    }

    #[cfg(feature = "observe")]
    #[test]
    fn observe_vu_chain() {
        use crate::observe::{Event, with_observer};
        use std::cell::Cell;
        thread_local! { static TOTAL: Cell<Option<u32>> = const { Cell::new(None) }; }
        let mut vu = Vu::new(1);
        let committed = with_observer(|event| {
            if let Event::VuRun { commits, .. } = event {
                TOTAL.set(Some(TOTAL.get().unwrap_or(0) + commits));
            }
        }, || one_swift_program(&mut vu, &[0x8000_033c; 8]));
        assert_eq!(TOTAL.get(), Some(committed as u32));
    }

    #[test]
    fn swift_shifts_only_for_dependencies_of_the_first_pair() {
        if !swift::available() { return; }
        let mut gif = GifUnit::new();
        let mut host = Vu1Host { gif: &mut gif };
        // A producer just issued. VF1 is consumed at cycle 0, VF3 at
        // cycle 1. A stall on VF1 moves the six pairs before the E bit
        // by three cycles. A later stall needs the exact translation.
        for (reg, budget, swift) in [(1, 9, true), (1, 8, false), (3, 12, false), (5, 6, true)] {
            let mut cache = Cache::new();
            cache.enabled = true;
            let mut fast = Vu::new(1);
            fast.status = 0xc0;
            fast.cycle = u32::MAX as u64 - 1;
            for v in &mut fast.vf[1..] { *v = [0x3f80_0123; 4]; }
            let write = 0x4be7_3000 | reg << 6 | 0x28;
            fast.issue_macro(&aruanps2_vu::decode_macro(write).unwrap());
            for (n, pair) in fast.micro.chunks_exact_mut(8).take(8).enumerate() {
                let s = if n == 0 { 1 } else { 3 };
                let end = if n == 6 { aruanps2_vu::E_BIT } else { 0 };
                let up = end | 15 << 21 | 2 << 16 | s << 11 | (8 + n as u32) << 6 | 0x2a;
                pair[..4].copy_from_slice(&LOWER_NOP.to_le_bytes());
                pair[4..].copy_from_slice(&up.to_le_bytes());
            }
            fast.start(0);
            let mut slow = fast.clone();
            assert_eq!(cache.run(&mut fast, &mut host, budget), slow.run(budget, &mut host));
            let (mut a, mut b) = (aruan_snap::Writer::new(), aruan_snap::Writer::new());
            fast.save(&mut a);
            slow.save(&mut b);
            assert!(a.buf == b.buf, "vf{reg} budget {budget}");
            assert_eq!(cache.links[2 * BAILS + 1] > 0, swift, "vf{reg} budget {budget}");
        }
    }

    /// Runs `lowers` (no upper operations) as one VU1 program and hands out
    /// the unit with how many swift blocks made it.
    fn one_swift_program(vu: &mut Vu, lowers: &[u32]) -> usize {
        let mut cache = Cache::new();
        cache.enabled = true;
        let mut gif = GifUnit::new();
        for (n, &lower) in lowers.iter().enumerate() {
            let upper = 0x2ff | if n + 2 == lowers.len() { aruanps2_vu::E_BIT } else { 0 };
            vu.micro[n * 8..n * 8 + 4].copy_from_slice(&lower.to_le_bytes());
            vu.micro[n * 8 + 4..n * 8 + 8].copy_from_slice(&upper.to_le_bytes());
        }
        vu.status = 0xc0;
        vu.start(0);
        assert_eq!(cache.run(vu, &mut Vu1Host { gif: &mut gif }, 1000), VuStop::Ended);
        cache.links[2 * BAILS + 1]
    }

    /// RSQRT where double precision rounds up to a 24-bit number the exact
    /// result does not reach, and where the result is one.
    #[test]
    fn swift_rsqrt_truncates_at_the_very_boundary() {
        if !swift::available() { return; }
        const NOP: u32 = 0x8000_033c;
        for (a, b) in [(10469134, 27040612), (10105468, 14644810), (14837535, 13007848), (15454911, 19748164), (13523139, 8508410),
            (12705734, 10592153), (10222796, 33091090), (15773321, 25997360), (9699128, 1 << 24), (9708264, 9437184), (13576863, 23348224),
            (9524743, 8427409)] {
            let (a, b) = ((a as f32).to_bits(), (b as f32).to_bits());
            let mut vu = Vu::new(1);
            (vu.vf[1][0], vu.vf[2][0]) = (a, b);
            let swift = one_swift_program(&mut vu, &[NOP, 0x8000_03be | 2 << 16 | 1 << 11, 0x8000_03bf, NOP, NOP, NOP, NOP, NOP]);
            assert!(swift > 0);
            assert_eq!(vu.q, aruanps2_vu::float::rsqrt(a, b).v, "{a:08x} / sqrt({b:08x})");
        }
    }

    /// ELENG and the MFP that takes its result up stay in one swift block, as
    /// does a second one with the first still in flight, and P is what the
    /// interpreter makes of it.
    #[test]
    fn swift_blocks_keep_the_elementary_unit() {
        if !swift::available() { return; }
        const NOP: u32 = 0x8000_033c;
        const WAITP: u32 = 0x8000_07bf;
        let length = |fs: u32| 0x8000_073e | fs << 11;
        let mfp = |ft: u32| 0x8000_067c | 15 << 21 | ft << 16;
        for wait in [&[NOP; 20][..], &[WAITP], &[length(4), NOP, mfp(6), WAITP]] {
            let program = [&[NOP, length(3)][..], wait, &[mfp(5), NOP, NOP]].concat();
            let mut vu = Vu::new(1);
            vu.vf[3] = [3.0f32, 4.0, 12.0, 0.0].map(f32::to_bits);
            vu.vf[4] = [1.1f32, -2.3, 0.7, 9.0].map(f32::to_bits);
            let mut slow = vu.clone();
            assert_eq!(one_swift_program(&mut vu, &program), 1, "one block");
            slow.micro.copy_from_slice(&vu.micro);
            slow.status = 0xc0;
            slow.start(0);
            let mut gif = GifUnit::new();
            assert_eq!(slow.run(1000, &mut Vu1Host { gif: &mut gif }), VuStop::Ended);
            assert_eq!((vu.vf, vu.p, vu.cycle), (slow.vf, slow.p, slow.cycle));
            if wait.len() != 4 { assert_eq!(vu.vf[5], [13f32.to_bits(); 4]); } else { assert_eq!(vu.vf[6], [13f32.to_bits(); 4]); }
        }
    }

    /// A program that reads the clip flags in its first block needs no
    /// second round to do so in the swift form.
    #[test]
    fn the_first_clip_flag_read_of_a_program_is_swift() {
        if !swift::available() { return; }
        const NOP: u32 = 0x8000_033c;
        let mut vu = Vu::new(1);
        vu.clip = 0x123456;
        let swift = one_swift_program(&mut vu, &[NOP, NOP, 0x1c << 25 | 3 << 16, NOP, NOP, NOP, NOP, NOP]);
        assert!(swift > 0);
        assert_eq!(vu.vi[3], 0x456);
    }

    /// What the block translation leaves out or keeps to itself must not
    /// show: clip flags read from the judgements in flight, MAC records of
    /// operations nothing can look at (only their sticky flags survive) and
    /// ACC sums that skip the operand check. Random VU1 programs of two
    /// chained blocks, each leaning towards one of the three, with operands
    /// inside, at the edge of and outside the range the shortcuts allow,
    /// clocks that wrap in their low word, and every kind of flag reader and
    /// writer, cut at many budgets.
    #[test]
    fn hidden_flags_clip_history_and_acc_chains_match_the_interpreter() {
        let mut seed = 0xA076_1D64_78BD_642Fu64;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let mut gif = GifUnit::new();
        let mut host = Vu1Host { gif: &mut gif };
        let mut cache = Cache::new();
        cache.enabled = true;
        for trial in 0..1500usize {
            // Sticky flags only show what the others have not set already:
            // some programs start clean, on positive values.
            let negative = (trial % 5 != 0) as u32;
            // One operand in `odd` leaves the range (or sits at its edge).
            let odd = [4, 16, 64][trial / 3 % 3];
            let value = |r: u64| {
                let exp = if (r >> 40) % odd == 0 {
                    [0, 1, 254, 255, 75, 76, 77, 79, 80, 81, 174, 175, 176, 177, 185, 186, 187][(r >> 8) as usize % 17]
                } else { 118 + (r >> 8) as u32 % 18 };
                // Few mantissas, so sums cancel to zero now and then.
                let mantissa = if r & 0x30 == 0 { (r >> 20) as u32 & 0x7f_ffff } else { ((r >> 20) as u32 & 3) << 21 };
                (negative & (r >> 63) as u32) << 31 | exp << 23 | mantissa
            };
            let mut vu = Vu::new(1);
            for r in 1..8 { vu.vf[r] = std::array::from_fn(|_| value(next())); }
            for q in vu.data.chunks_exact_mut(4) { q.copy_from_slice(&value(next()).to_le_bytes()); }
            vu.acc = std::array::from_fn(|_| value(next()));
            for r in 1..8 { vu.vi[r] = next() as u16; }
            vu.mac = next() as u16;
            vu.status = if negative == 0 { 0 } else { next() as u16 & 0xfff };
            vu.clip = next() as u32 & 0xff_ffff;
            vu.i = value(next());
            vu.q = value(next());
            vu.cycle = match trial % 4 {
                0 => 0,
                1 => next() % (1 << 40),
                _ => (1 << 32) + (1 << 31) * (trial as u64 % 3) - next() % 48,
            };
            let base = (trial % 4) * 200;
            let first = 4 + (next() % 28) as usize;
            let len = first + 6 + (next() % 28) as usize;
            // How often a pair looks at flags, of 16.
            let readers = [1, 3, 8][trial % 3];
            for n in 0..len {
                let r = next();
                let (fs, ft, fd) = (1 + (r >> 8) as u32 % 7, 1 + (r >> 12) as u32 % 7, 1 + (r >> 16) as u32 % 7);
                let dest = if r >> 60 & 1 == 0 { 15 } else { 1 + (r >> 20) as u32 % 15 };
                let plain = |op: u32| dest << 21 | ft << 16 | fs << 11 | fd << 6 | op;
                let wide = |code: u32| dest << 21 | ft << 16 | fs << 11 | (code >> 2) << 6 | 0x3c | code & 3;
                let clip = 0xe << 21 | ft << 16 | fs << 11 | (0x1f >> 2) << 6 | 0x3c | 3;
                // Clean programs subtract rarely: one masked lane then
                // decides the sticky flags. ADD MADD MUL ADDA MADDA MULA.
                let calm = negative == 0 && (r >> 52) % 12 != 0;
                let mut upper = match (trial % 3, r % 16) {
                    (_, 0) => 0x02ff,
                    (0, 1..=6) | (_, 1) => clip,
                    (2, 2..=9) | (_, 2 | 3) if calm => wide([0x28, 0x29, 0x2a][(r >> 24) as usize % 3]),
                    _ if calm => plain([0x28, 0x29, 0x2a][(r >> 24) as usize % 3]),
                    // ADDA MADDA MULA SUBA MSUBA OPMULA, their broadcasts.
                    (2, 2..=9) => wide([0x28, 0x29, 0x2a, 0x2c, 0x2d, 0x2e, 0, 5, 0xa, 0xf, 0x19, 0x1c, 0x1e, 0x21, 0x27]
                        [(r >> 24) as usize % 15]),
                    (_, 2 | 3) => wide([0x28, 0x29, 0x2a, 0x2d][(r >> 24) as usize % 4]),
                    // ADD MADD MUL SUB MSUB OPMSUB MAX.
                    _ => plain([0x28, 0x29, 0x2a, 0x2c, 0x2d, 0x2e, 0x2b, 0x29][(r >> 24) as usize % 8]),
                };
                let (it, is) = (1 + (r >> 28) as u32 % 7, 1 + (r >> 31) as u32 % 7);
                let mask = (next() & next()) as u32;
                let mut lower = if (r >> 36) % 16 < readers {
                    match (r >> 40) % 14 {
                        0 => 0x10 << 25 | vu.clip,
                        1 => 0x11 << 25 | mask & 0xff_ffff,
                        2 | 3 => 0x12 << 25 | mask & 0xff_ffff,
                        4 => 0x13 << 25 | !mask & 0xff_ffff,
                        5 | 6 => 0x1c << 25 | it << 16,
                        // FSEQ FSSET FSAND FSOR: a 12-bit immediate in two parts.
                        k @ 7..=10 => (0x14 + k as u32 - 7) << 25 | (mask >> 11 & 1) << 21 | it << 16 | mask & 0x7ff,
                        k => (0x18 + [0, 2, 3][k as usize - 11]) << 25 | it << 16 | is << 11,
                    }
                } else {
                    match (r >> 40) % 12 {
                        // LQ, SQ, DIV, IADDIU.
                        0 => dest << 21 | ft << 16 | is << 11 | mask & 0x3ff,
                        1 => 1 << 25 | dest << 21 | it << 16 | fs << 11 | mask & 0x3ff,
                        2 => 0x8000_03bc | (mask & 15) << 21 | ft << 16 | fs << 11,
                        3 => 8 << 25 | it << 16 | is << 11 | mask & 0x7ff,
                        _ => 0x8000_033c,
                    }
                };
                // B +1: the second block follows the delay slot.
                if n == first { lower = 0x20 << 25 | 1; }
                if n == first + 1 && lower >> 30 == 1 { lower = 0x8000_033c; }
                if n == len - 2 { upper |= aruanps2_vu::E_BIT; }
                let at = (base + n) * 8;
                vu.micro[at..at + 4].copy_from_slice(&lower.to_le_bytes());
                vu.micro[at + 4..at + 8].copy_from_slice(&upper.to_le_bytes());
            }
            vu.start(base as u32);
            // Judgements and results of the interpreter in flight.
            for _ in 0..trial % 5 { vu.run(1, &mut host); }
            cache.invalidate_links();
            for budgets in [&[1000u64][..], &[1, 2, 3, 5, 7, 11, 4, 30, 9, 200, 1000], &[23, 180, 6, 1000]] {
                let (mut fast, mut slow) = (vu.clone(), vu.clone());
                for &budget in budgets {
                    let reason = cache.run(&mut fast, &mut host, budget);
                    assert_eq!(reason, slow.run(budget, &mut host), "trial {trial}");
                    let (mut a, mut b) = (aruan_snap::Writer::new(), aruan_snap::Writer::new());
                    fast.save(&mut a);
                    slow.save(&mut b);
                    assert!(a.buf == b.buf, "trial {trial} budget {budget} of {budgets:?}: first mismatch {:?}, status {:03x} vs {:03x}, clip {:06x} vs {:06x}, vi {:x?} vs {:x?}, acc {:08x?} vs {:08x?}",
                        a.buf.iter().zip(&b.buf).position(|(x, y)| x != y), fast.status, slow.status, fast.clip, slow.clip,
                        &fast.vi[..8], &slow.vi[..8], fast.acc, slow.acc);
                    if reason == VuStop::Ended { break; }
                    // The interpreter may judge clips in between.
                    if trial % 3 == 0 {
                        let reason = fast.run(3, &mut host);
                        assert_eq!(reason, slow.run(3, &mut host), "trial {trial}");
                        if reason == VuStop::Ended { break; }
                    }
                }
            }
        }
    }

    /// Compiled macro runs leave their flag records in the unit and skip
    /// the operand checks when nothing older is in flight. Runs back to
    /// back (more records than the unit holds back), after idle time, after
    /// interpreted operations whose results are still due, with flag reads
    /// and writes, savestates and micro programs in between.
    #[test]
    fn consecutive_macro_runs_hold_back_their_flags_unseen() {
        let mut seed = 0xE703_7ED1_A0B4_28DBu64;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let bytes = |v: &Vu| { let mut w = aruan_snap::Writer::new(); v.save(&mut w); w.buf };
        let mut held = 0;
        for trial in 0..300 {
            let mut runs = Vec::new();
            while runs.len() < 6 {
                // Now and then one of more than MACRO_LATE operations.
                let len = if runs.len() == 5 { 20 + next() % 20 } else { 1 + next() % 9 };
                let words: Vec<u32> = (0..len).map(|_| {
                    let r = next();
                    let field = 0x25 << 25 | (1 + (r >> 8) as u32 % 15) << 21 | (1 + (r >> 12) as u32 % 5) << 16
                        | (1 + (r >> 16) as u32 % 5) << 11;
                    match r % 3 {
                        // CLIP, MOVE MR32 DIV SQRT RSQRT WAITQ MTIR MFIR and
                        // the random register, ACC operations.
                        0 => {
                            let code = [0x1f, 0x30, 0x31, 0x38, 0x39, 0x3a, 0x3b, 0x3c, 0x3d, 0x40, 0x41, 0x42, 0x43,
                                0x28, 0x29, 0x2a, 0x2e, 0x10, 0x14, 0x1d][(r >> 20) as usize % 20];
                            field | (code >> 2) << 6 | 0x3c | code & 3
                        }
                        _ => field | (1 + (r >> 20) as u32 % 5) << 6 | (r >> 24) as u32 % 0x30,
                    }
                }).collect();
                let Some(run) = MacroRun::compile(&words) else { continue };
                let ops: Vec<_> = words.iter().map(|&w| aruanps2_vu::decode_macro(w).unwrap()).collect();
                runs.push((run, ops));
            }
            let mut fast = Vu::new(0);
            for r in 1..6 { fast.vf[r] = std::array::from_fn(|_| ((next() % 5) as f32 - 2.0).to_bits()); }
            fast.cycle = if trial % 2 == 0 { u32::MAX as u64 - next() % 200 } else { 0 };
            fast.micro[..8].copy_from_slice(&[0x3c, 3, 0, 0x80, 0xff, 2, 0, 0x40]);
            fast.micro[8..16].copy_from_slice(&[0x3c, 3, 0, 0x80, 0xff, 2, 0, 0]);
            let mut slow = fast.clone();
            for step in 0..60 {
                let r = next();
                let (run, ops) = &runs[(r >> 8) as usize % 6];
                let mut budget = if r % 5 == 0 { (r >> 16) as u32 % 24 } else { 1000 };
                // The EE moves the clock up right before a run: by a little,
                // or in sum past what the records' clocks can tell.
                let jumps = match (r >> 40) % 12 { 0 => 5, 1..=3 => 1, _ => 0 };
                for _ in 0..jumps {
                    let to = fast.cycle + if jumps == 1 { (r >> 48) % 6 } else { 1 << 30 };
                    fast.advance(to);
                    slow.cycle = to;
                    budget = budget.max(1);
                }
                assert_eq!(run.run(&mut fast, budget), slow.issue_run(ops, budget), "trial {trial} step {step}");
                held += 1;
                match (r >> 24) % 24 {
                    0 => { fast.idle(1 + (r >> 32) % 9); slow.idle(1 + (r >> 32) % 9); }
                    1 => { fast.idle(1 << 33); slow.idle(1 << 33); }
                    2 | 3 => for v in [&mut fast, &mut slow] { v.issue_run(&ops[..1], 100); },
                    4 => {
                        let reg = 16 + (r >> 32) as u32 % 3;
                        fast.absorb();
                        assert_eq!(fast.cfc2(reg), slow.cfc2(reg), "trial {trial} step {step} register {reg}");
                    }
                    5 => for v in [&mut fast, &mut slow] { v.ctc2(16 + (r >> 32) as u32 % 3, (r >> 40) as u32); },
                    6 => for v in [&mut fast, &mut slow] {
                        v.start(0);
                        while v.run(8, &mut crate::bus::Vu0Host { vu1: &mut Vu::new(1), join: None }) != VuStop::Ended {}
                    },
                    7 => {
                        let mut copy = Vu::new(0);
                        copy.load(&mut aruan_snap::Reader::new(&bytes(&fast))).unwrap();
                        fast = copy;
                    }
                    _ => {}
                }
                assert_eq!(fast.pending_cycles(), slow.pending_cycles(), "trial {trial} step {step}");
                if step % 7 == 6 || trial % 4 == 0 {
                    assert!(bytes(&fast) == bytes(&slow), "trial {trial} step {step}");
                }
            }
        }
        assert_eq!(held, 18_000);
    }

    #[test]
    fn stores_preserve_old_lanes_and_wrap_local_memory() {
        let mut vu = Vu::new(1);
        vu.vf[1]=[1f32.to_bits();4];
        vu.vf[2]=[2f32.to_bits();4];
        vu.vi[3]=1023;
        for (pair,(mask,off)) in vu.micro.chunks_exact_mut(8).zip([(15u32,1u32),(5,0),(10,2047)]) {
            let lower = (1<<25)|(mask<<21)|(3<<16)|(1<<11)|off;
            pair[..4].copy_from_slice(&lower.to_le_bytes());
            pair[4..].copy_from_slice(&0x01e20868u32.to_le_bytes());
        }
        vu.start(0);
        let mut reference=vu.clone();
        let mut cache=Cache::new();
        cache.enabled=true;
        let mut gif=GifUnit::new();
        let mut host=Vu1Host {gif:&mut gif};
        for _ in 0..3 {
            cache.run(&mut vu,&mut host,1);
            reference.run(1,&mut host);
            assert_eq!(vu.data,reference.data);
            assert_eq!((vu.tpc,vu.cycle,vu.vf),(reference.tpc,reference.cycle,reference.vf));
        }
        assert_eq!(&vu.data[..4],&1f32.to_le_bytes());
    }

    #[test]
    fn binary_pipe_matches_wrapping_vi_operations() {
        let mut vu = Vu::new(1);
        vu.vi[1]=65534;
        vu.vi[2]=5;
        for (pair,op) in vu.micro.chunks_exact_mut(8).zip([0x30u32,0x31,0x34,0x35]) {
            let lower = 0x80000000 | (2<<16) | (1<<11) | (1<<6) | op;
            pair[..4].copy_from_slice(&lower.to_le_bytes());
            pair[4..].copy_from_slice(&0x2ffu32.to_le_bytes());
        }
        vu.start(0);
        let mut other=vu.clone();
        let mut cache=Cache::new();
        cache.enabled=true;
        let mut gif=GifUnit::new();
        let mut host=Vu1Host {gif:&mut gif};
        for pc in 0..4 {
            cache.run(&mut vu,&mut host,1);
            other.run(1,&mut host);
            assert_eq!(vu.vi,other.vi);
            if pc==0 { assert_eq!(vu.vi[1],3); }
        }
    }

    #[test]
    fn native_scoreboard_honors_vector_dependencies() {
        let mut vu = Vu::new(1);
        vu.vf[2] = [1f32.to_bits();4];
        for pair in vu.micro.chunks_exact_mut(8).take(PAIRS) {
            pair[..4].copy_from_slice(&0x8000033cu32.to_le_bytes());
            pair[4..].copy_from_slice(&0x01e20868u32.to_le_bytes());
        }
        let mut gif = GifUnit::new();
        let mut host = Vu1Host { gif: &mut gif };
        vu.start(0);
        let mut reference = vu.clone();
        let mut cache = Cache::new();
        cache.enabled = true;
        assert_eq!(cache.run(&mut vu,&mut host,20),reference.run(20,&mut host));
        assert_eq!((vu.tpc,vu.cycle,vu.vf),(reference.tpc,reference.cycle,reference.vf));
        assert!(vu.tpc < 16);
    }

    #[test]
    fn worker_obeys_each_deadline() {
        let mut worker = Worker::open().unwrap();
        let mut vu = Vu::new(1);
        let mut gif = GifUnit::new();
        vu.start(0);
        let mut other = vu.clone();
        let mut other_gif = GifUnit::new();
        for end in [32,128,256] {
            worker.begin(&mut vu,&mut gif,end,0);
            let stop = other.run(end-other.cycle,&mut Vu1Host { gif: &mut other_gif });
            assert_eq!(worker.finish(&mut vu,&mut gif),stop);
            assert_eq!((vu.tpc,vu.cycle,vu.vi,vu.vf),(other.tpc,other.cycle,other.vi,other.vf));
        }
    }

    #[test]
    fn signed_vi_immediates_keep_bit_four() {
        let mut v=Vu::new(1);
        let mut cache=Cache::new();
        cache.enabled=true;
        let mut gif=GifUnit::new();
        for imm in -16i32..16 {
            let word=0x80010832u32|(((imm as u32)&31)<<6);
            v.micro[..4].copy_from_slice(&word.to_le_bytes());
            v.micro[4..8].copy_from_slice(&0x2ffu32.to_le_bytes());
            v.vi[1]=7;
            v.start(0);
            cache.run(&mut v,&mut Vu1Host{gif:&mut gif},1);
            assert_eq!(v.vi[1],(7+imm) as u16);
        }
    }

    #[test]
    fn native_control_and_device_pipes_match_across_deadlines() {
        use aruanps2_vu::{M_BIT,E_BIT,D_BIT,T_BIT};
        let reg=|code:u32| 0x81e2083c|((code>>2)<<6)|(code&3);
        let mut cases:Vec<u32>=(0x30..=0x43).chain(0x70..=0x7f)
            .chain([0x64,0x68,0x69,0x6c]).map(reg).collect();
        cases.extend((0x10..=0x1c).chain(0x20..=0x2f).map(|op| (op<<25)|0x20802));
        let mut cache=Cache::new();
        cache.enabled=true;
        for (i,word) in cases.into_iter().enumerate() {
            let mut v=Vu::new(1);
            v.vf[1]=[0x3f800000,0x40000000,0x40800000,0x41000000];
            v.vf[2]=[0x40800000,0x40000000,0x41000000,0x3f800000];
            v.vi[1]=4;
            v.vi[2]=0xffff;
            v.top=57;
            v.itop=123;
            v.de=true;
            v.te=true;
            v.clip=0x1234;
            v.status=0x357;
            v.mac=0x8642;
            let base=i*24;
            v.vi[1]=(base+4) as u16;
            for (n,pair) in v.micro[base*8..].chunks_exact_mut(8).take(16).enumerate() {
                let lower=match n {
                    0=>word,1=>reg(0x3b),2=>reg(0x64),3=>reg(0x7b),
                    5=>0x40000001,6=>0x40000002,_=>0x10021001,
                };
                let upper=0x01e2091cu32|match n {
                    0=>M_BIT,5=>D_BIT,8=>T_BIT,11=>E_BIT,_=>0,
                };
                pair[..4].copy_from_slice(&lower.to_le_bytes());
                pair[4..].copy_from_slice(&upper.to_le_bytes());
            }
            v.start(base as u32);
            let mut ga=GifUnit::new();
            let mut gb=GifUnit::new();
            let mut slow=v.clone();
            for budget in [1,1,3,7,30,30,30] {
                let reason=cache.run(&mut v,&mut Vu1Host{gif:&mut ga},budget);
                assert_eq!(reason,slow.run(budget,&mut Vu1Host{gif:&mut gb}),"{word:x}");
                let (mut a,mut b)=(aruan_snap::Writer::new(),aruan_snap::Writer::new());
                v.save(&mut a);
                slow.save(&mut b);
                assert!(a.buf==b.buf,"{word:x} budget {budget}, first mismatch {:?}",
                    a.buf.iter().zip(&b.buf).position(|(x,y)|x!=y));
                if matches!(reason,VuStop::DBit|VuStop::TBit) { v.resume(); slow.resume(); }
                if reason==VuStop::Ended {break;}
            }
        }
    }

    #[test]
    fn scalar_waits_and_flag_reads_preserve_pending_arithmetic() {
        let reg=|code:u32| 0x81e2083c|((code>>2)<<6)|(code&3);
        // DIV, Q consumers, WAITQ, status/MAC observers and another divide.
        // Cut the block at every budget, including stalls crossing a deadline.
        let lower=[reg(0x38),0x10021001,reg(0x3b),0x2c021003,reg(0x39),
            0x30020801,reg(0x38),0x2e020003,reg(0x3b),0x34020801];
        let mut cache=Cache::new();
        cache.enabled=true;
        let mut gif=GifUnit::new();
        let mut host=Vu1Host{gif:&mut gif};
        for value in [0,1,0x27ffffff,0x28000000,0x57ffffff,0x58000000,0xbf800000] {
            let mut original=Vu::new(1);
            original.vf[1]=[0x3f800000,0,0x40000000,0x40800000];
            original.vf[2]=[0x40000000,0x3f800000,0,value];
            for (n,word) in lower.iter().enumerate() {
                let upper=if n%2==0 {0x01e208e8u32} else {0x01e008dc};
                let pair=&mut original.micro[n*8..n*8+8];
                pair[..4].copy_from_slice(&word.to_le_bytes());
                pair[4..].copy_from_slice(&upper.to_le_bytes());
            }
            original.start(0);
            for budget in 1..=28 {
                let (mut fast,mut slow)=(original.clone(),original.clone());
                assert_eq!(cache.run(&mut fast,&mut host,budget),slow.run(budget,&mut host));
                let (mut a,mut b)=(aruan_snap::Writer::new(),aruan_snap::Writer::new());
                fast.save(&mut a);
                slow.save(&mut b);
                assert!(a.buf==b.buf,"input {value:x}, budget {budget}, first mismatch {:?}",
                    a.buf.iter().zip(&b.buf).position(|(x,y)|x!=y));
            }
        }
    }

    #[test]
    fn arithmetic_blocks_preserve_partial_lanes_stalls_and_delayed_flags() {
        let mut gif = crate::machine::gif::GifUnit::new();
        let mut host = Vu1Host { gif: &mut gif };
        for special in [0x80000000u32,0x40100000,0x7fffffff,1] {
            let mut original=Vu::new(1);
            original.vf[1]=[special,0xbf800000,0x40000000,0x40400000];
            original.vf[2]=[0x3fc00000,0x3f800000,0x40800000,0];
            original.acc=original.vf[1];
            original.vi[1]=1023;
            original.data.fill(0x40);
            for (n,pair) in original.micro.chunks_exact_mut(8).take(PAIRS).enumerate() {
                let op=[0x28u32,0x2c,0x2a,0x29,0x2d,0x2b,0x2f,0x1a][n%8];
                let mask=[15,14,12,5][n%4];
                let mut upper=(mask<<21)|(2<<16)|(1<<11)|(1<<6)|op;
                if n>=8 {
                    let code=[0x1f,0x10,0x11,0x12,0x13,0x15,0x16,0x17][(n-8)%8];
                    upper=(mask<<21)|(2<<16)|(1<<11)|((code>>2)<<6)|0x3c|(code&3);
                }
                let lower=match n {
                    4=>0x01e10801u32,
                    6=>0x10010801,
                    8=>0x0be10800,
                    9=>0x09e20800,
                    10=>0x81e20bfd,
                    11=>0x81e20bfc,
                    12=>0x81e20bff,
                    13=>0x81e20bfe,
                    _=>{upper|=aruanps2_vu::I_BIT;0x3f000000},
                };
                pair[..4].copy_from_slice(&lower.to_le_bytes());
                pair[4..].copy_from_slice(&upper.to_le_bytes());
            }
            original.start(0);
            let mut cache=Cache::new();
            cache.enabled=true;
            for budget in 1..=64 {
                let (mut fast,mut slow)=(original.clone(),original.clone());
                assert_eq!(cache.run(&mut fast,&mut host,budget),slow.run(budget,&mut host));
                let (mut a,mut b)=(aruan_snap::Writer::new(),aruan_snap::Writer::new());
                fast.save(&mut a);
                slow.save(&mut b);
                assert!(a.buf==b.buf,"input {special:x}, budget {budget}, first mismatch {:?}",
                    a.buf.iter().zip(&b.buf).position(|(x,y)|x!=y));
            }
        }
    }

    #[test]
    fn consecutive_lqi_branch_survives_native_block_boundaries() {
        let mut cache = Cache::new();
        cache.enabled = true;
        let mut gif = GifUnit::new();
        let mut host = Vu1Host { gif: &mut gif };
        for budget in [1, 2, 12] {
            let mut v = Vu::new(1);
            v.vi[1] = 9;
            v.vi[2] = 9;
            // LQI twice, IBNE vi1,vi2, then copy the updated VI on fallthrough.
            for (n, lower) in [0x81e40b7cu32, 0x81e50b7c, 0x52011002, 0x8000033c,
                0x10030800, 0x8000033c, 0x8000033c].into_iter().enumerate() {
                let upper = 0x2ffu32 | if n == 5 { aruanps2_vu::E_BIT } else { 0 };
                v.micro[8*n..8*n+4].copy_from_slice(&lower.to_le_bytes());
                v.micro[8*n+4..8*n+8].copy_from_slice(&upper.to_le_bytes());
            }
            v.start(0);
            cache.run(&mut v, &mut host, budget);
            if v.running() { cache.run(&mut v, &mut host, 20); }
            assert_eq!((v.vi[1], v.vi[3]), (11, 11));
        }
    }

    #[test]
    fn self_loop_respects_odd_budgets_and_overlay_changes() {
        let mut cache = Cache::new();
        cache.enabled = true;
        let mut vu = Vu::new(1);
        let mut gif = crate::machine::gif::GifUnit::new();
        let mut host = Vu1Host { gif: &mut gif };
        for increment in (1..=OVERLAYS + 3).chain([1, 7, 2]) {
            // B -1 with an integer increment in the delay slot.
            for (i, lower) in [0x400007ffu32, 0x10010800 | increment as u32]
                .into_iter().enumerate()
            {
                vu.micro[i*8..i*8+4].copy_from_slice(&lower.to_le_bytes());
                vu.micro[i*8+4..i*8+8].copy_from_slice(&0x01e2091cu32.to_le_bytes());
            }
            vu.start(0);
            let mut reference = vu.clone();
            for cycles in [1, 2, 19, 127, 3] {
                assert_eq!(cache.run(&mut vu,&mut host,cycles),reference.run(cycles,&mut host));
                let (mut a,mut b)=(aruan_snap::Writer::new(),aruan_snap::Writer::new());
                vu.save(&mut a);
                reference.save(&mut b);
                assert!(a.buf == b.buf, "overlay {increment}, budget {cycles}");
            }
            assert!(cache.entries[0].older.len() <= OVERLAYS);
        }
    }

    #[test]
    fn chained_blocks_revalidate_overlays_and_flush_at_deadlines() {
        let mut cache = Cache::new();
        cache.enabled = true;
        let mut vu = Vu::new(1);
        let mut gif = GifUnit::new();
        let mut host = Vu1Host { gif: &mut gif };
        for pair in vu.micro.chunks_exact_mut(8).take(160) {
            pair[..4].copy_from_slice(&0x10010801u32.to_le_bytes());
            pair[4..].copy_from_slice(&0x01e2091cu32.to_le_bytes());
        }
        // Keep the entry block constant while replacing a downstream
        // overlay. Exercise the last 8-byte guard in an odd-length block.
        vu.micro[101 * 8 + 7] |= 0x40;
        for value in [1, 3, 5, 1, 7] {
            vu.micro[102 * 8] = value;
            vu.start(0);
            let mut reference = vu.clone();
            for cycles in [512, 11, 1, 80] {
                assert_eq!(cache.run(&mut vu, &mut host, cycles), reference.run(cycles, &mut host));
                let (mut a, mut b) = (aruan_snap::Writer::new(), aruan_snap::Writer::new());
                vu.save(&mut a);
                reference.save(&mut b);
                assert!(a.buf == b.buf, "overlay {value}, budget {cycles}");
            }
        }
    }

    #[test]
    fn integer_block_end_budget_and_rewrite() {
        let mut gif = crate::machine::gif::GifUnit::new();
        let mut host = Vu1Host { gif: &mut gif };
        let mut vu = Vu::new(1);
        let mut cache = Cache::new();
        cache.enabled = true;
        for (n, pair) in vu.micro.chunks_exact_mut(8).take(PAIRS).enumerate() {
            pair[..4].copy_from_slice(&0x10010801u32.to_le_bytes());
            let upper = 0x2ffu32 | if n == 6 { aruanps2_vu::E_BIT } else { 0 };
            pair[4..].copy_from_slice(&upper.to_le_bytes());
        }
        vu.start(0);
        let mut reference = vu.clone();
        let stop = cache.run(&mut vu,&mut host,20);
        assert_eq!(stop,reference.run(20,&mut host));
        assert_eq!(vu.cycle,reference.cycle);
        assert_eq!(vu.vi,reference.vi);
        assert_eq!(vu.vi[1],8);
        assert!(cache.entries[0].block.is_some());
        vu.micro[0] = 5;
        vu.start(0);
        assert_eq!(cache.run(&mut vu,&mut host,1),VuStop::Budget);
        assert_eq!(vu.vi[1],13);
        assert_eq!(cache.entries[0].block.as_ref().unwrap().words[0],5);
        let original=cache.entries[0].older[0].as_ref() as *const Block;
        vu.micro[0]=1;
        vu.start(0);
        cache.run(&mut vu,&mut host,1);
        assert_eq!(vu.vi[1],14);
        assert_eq!(cache.entries[0].block.as_deref().unwrap() as *const Block, original);
    }
}
