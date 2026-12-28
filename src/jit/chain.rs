//! Win64 entry for linked paths. The table and RAM belong to the
//! current machine. Links live only as long as their executable slab lease.
use super::*;

// Permit real firmware code in the two pages reserved for HLE hooks.
pub(super) const FIRMWARE: u32 = 1 << 12;
/// VU0 runs no program.
pub(super) const IDLE: u32 = 1 << 13;

type Asm = VecAssembler<X64Relocation>;
pub(super) type Run = unsafe extern "win64" fn(*mut u128,*const Entry,*const usize,u32,u32,u32,*const std::sync::atomic::AtomicU64,*mut Bus,*const Banks,usize) -> u64;

// Additional data banks stable until the next hardware event. Pointers
// belong to this chain call only. No direct writes into device registers.
pub(super) struct Banks {
    #[cfg(feature = "observe")]
    pub exit: std::cell::Cell<crate::observe::ChainExit>,
    pub poll: *mut std::mem::MaybeUninit<[u128; 32]>,
    pub scratch:*mut u8,
    pub trace:bool,
    /// A VU1 job on the worker thread owns `bus.vu1` / `bus.gif`: GIF
    /// register reads rendezvous instead of being sampled here.
    pub busy:bool,
    pub intc:*const u32,
    pub vif:*const u32,
    pub gif:*const u32,
    pub tag:*const u32,
    /// toIPU QWC. DMA does not retire during a native chain, so the live
    /// field stays stable until the next pump, including past a slice.
    pub ipu_to_qwc:*const u32,
    /// IPU_CTRL and IPU_BP. Conversion does not run during a chain, and a
    /// device store leaves before it takes effect. Filled on the first
    /// aligned read of that register in this chain.
    pub ipu_ctrl: std::cell::Cell<u32>,
    pub ipu_bp: std::cell::Cell<u32>,
    pub ipu_ready: std::cell::Cell<u8>,
    /// The bus, for device reads sampled at block entry (`sample_device`):
    /// the caller does not touch it while the chain runs.
    pub bus:*mut Bus,
    /// The CPU, for the divider helpers. Everything else a block changes
    /// goes through the register pointer.
    pub cpu:*mut Ee,
    /// Where loads and stores find their pages, and what fills it.
    pub direct:*mut direct::Set,
    pub pages:*const u32,
    pub segments:u8,
    pub ram:*mut u8,
    pub stamps:*const std::sync::atomic::AtomicU64,
    /// One sample slot per memory operand of a block.
    pub samples:*mut std::mem::MaybeUninit<[u32;18]>,
    /// The window runs past the slice end: only `stable_past_slice`
    /// registers may be read.
    pub crossing:bool,
    /// Absolute deadline of this driver call. The native budget includes
    /// stalls, while the EE Random register advances only on issues.
    pub deadline: u64,
    pub hilo: *mut [u64; 2],
    pub stalls: std::cell::Cell<u32>,
}

/// Slow-path operand mode: store bit, span, operand size and index. Bit 31:
/// the guard is wider than the operand, which is fine in memory only.
pub(super) fn mode(m:&Access, index:usize) -> i32 {
    (m.store as i32) | (m.span as i32) << 1 | (m.size as i32) << 14 | (index as i32) << 19
        | (m.unaligned as i32) << 31
}

/// A page past the data cache with a line that hides what is in memory: the
/// interpreter tells them apart.
fn under(banks:&Banks, pte:u32)->bool {
    if pte & aruanps2_ee::P_U == 0 { return false; }
    // SAFETY: the chain driver lent the bus until it returns.
    let apart=unsafe { (*std::ptr::addr_of!((*banks.bus).dcache)).apart() };
    apart.contains(&((pte & RAM_MASK) >> 12))
}

/// The host bytes of a span over two pages, if they are neighbours in RAM
/// too. Each gets its entry, so the next access sees that without a call.
fn straddle(banks:&Banks, va:u32, span:u32, store:bool)->*mut u8 {
    let need=if store {3} else {1};
    if span>4096 { return std::ptr::null_mut(); }
    let mut host=[std::ptr::null_mut::<u8>();2];
    let mut page=[0usize;2];
    for (k,at) in [va,va.wrapping_add(span-1)].into_iter().enumerate() {
        if banks.segments & (1 << (at >> 29)) == 0 { return std::ptr::null_mut(); }
        // SAFETY: the table covers every guest page.
        let pte=unsafe { *banks.pages.add((at >> 12) as usize) };
        if pte & need != need || pte & 4 != 0 || pte >= RAM_WINDOW_END { return std::ptr::null_mut(); }
        page[k]=((pte & RAM_MASK) >> 12) as usize;
        if under(banks,pte) { return std::ptr::null_mut(); }
        // SAFETY: one stamp per RAM page.
        if store && unsafe { (*banks.stamps.add(page[k])).load(std::sync::atomic::Ordering::Relaxed) } != 0 {
            return std::ptr::null_mut();
        }
        host[k]=banks.ram.wrapping_add(page[k] << 12);
    }
    if page[1]!=page[0]+1 { return std::ptr::null_mut(); }
    // SAFETY: lent for this call; the native code only reads the table.
    let set=unsafe { &mut *banks.direct };
    for (k,at) in [va,va.wrapping_add(span-1)].into_iter().enumerate() {
        if store { set.store(at,host[k],Some(page[k])); } else { set.load(at,host[k]); }
    }
    host[0].wrapping_add((va & 4095) as usize)
}

/// A span that reaches the next page: R8 is the first page's table entry,
/// EAX the address. Goes back if the next page's entry is the same, which
/// means one piece of memory.
fn cross(a:&mut Asm,[cross,back,ready]:[dynasmrt::DynamicLabel;3],m:&Access) {
    let table = if m.store {(direct::PAGES*8) as i32} else {0};
    dynasm!(a; .arch x64; =>cross; lea r10d,[rax+m.span as i32-1]; shr r10d,12; cmp [r15+r10*8+table],r8; je =>back
        ; mov r9d,mode(m,0); call r12; jnz =>ready; ret);
}

/// An operand whose page has no entry in the table: its host address, or null
/// for an access the chain cannot make.
pub(super) extern "win64" fn special(banks:&Banks, va:u32, mode:u32)->*mut u8 {
    // This helper runs under the native ABI. Defer callback delivery until
    // the driver has returned to Rust.
    macro_rules! reject {
        ($reason:ident) => {{
            #[cfg(feature = "observe")]
            banks.exit.set(crate::observe::ChainExit::$reason);
            return std::ptr::null_mut();
        }};
    }
    let store=mode & 1 != 0;
    let span=(mode >> 1) & 0x1fff;
    let size=((mode >> 14) & 31) as u8;
    let index=(mode >> 19 & 0xfff) as usize;
    let off=va & 4095;
    let need=if store {3} else {1};
    if banks.segments & (1 << (va >> 29)) == 0 { reject!(PageMapping); }
    // SAFETY: the table covers every guest page.
    let pte=unsafe { *banks.pages.add((va >> 12) as usize) };
    if pte & need != need { reject!(PageMapping); }
    if off+span>4096 { return straddle(banks,va,span,store); }
    let (host,page)=if pte & 4 != 0 {
        (banks.scratch.wrapping_add((pte & 0x3000) as usize),None)
    } else if pte < RAM_WINDOW_END {
        let page=((pte & RAM_MASK) >> 12) as usize;
        if under(banks,pte) { reject!(Device); }
        // Protected destinations leave before any side effect. Rust checks
        // code overlap and disarms the page for ordinary stores.
        // SAFETY: one stamp per RAM page.
        if store && unsafe { (*banks.stamps.add(page)).load(std::sync::atomic::Ordering::Relaxed) } != 0 {
            reject!(ProtectedStore);
        }
        (banks.ram.wrapping_add(page << 12),Some(page))
    } else { (std::ptr::null_mut(),None) };
    if !host.is_null() {
        // SAFETY: lent for this call; the native code only reads the table.
        let set=unsafe { &mut *banks.direct };
        if store { set.store(va,host,page); } else { set.load(va,host); }
        return host.wrapping_add(off as usize);
    }
    if store || banks.trace || mode >> 31 != 0 { reject!(Device); }
    let pa=(pte & !4095) | off;
    let word=match pa {
        crate::intc::I_STAT if span<=4 =>banks.intc,
        0x10009000 if span<=4 =>banks.vif,
        0x1000a000 if span<=4 =>banks.gif,
        0x1000a030 if span<=4 =>banks.tag,
        0x1000_b420 if span<=4 =>banks.ipu_to_qwc,
        0x1000_2010 if span<=4 && !banks.crossing => ipu_bank(banks, 1),
        0x1000_2020 if span<=4 && !banks.crossing => ipu_bank(banks, 2),
        _=>{
            if banks.crossing && !stable_past_slice(pa) { reject!(Device); }
            // SAFETY: the caller lent the bus and the slots for this call.
            let (bus,slot)=unsafe { (&mut *banks.bus, (*banks.samples.add(index)).write([0;18])) };
            let Some(ptr) = sample_device(bus,pa,size,span as u16,slot,banks.busy) else { reject!(Device); };
            return ptr;
        }
    };
    word.cast_mut().cast()
}

/// IPU_CTRL (`index` 1) or IPU_BP (`index` 2) for this chain.
fn ipu_bank(banks: &Banks, index: u32) -> *const u32 {
    let bit = if index == 2 { 2 } else { 1 };
    let cell = if index == 2 { &banks.ipu_bp } else { &banks.ipu_ctrl };
    if banks.ipu_ready.get() & bit == 0 {
        // SAFETY: the chain driver lent the bus until it returns.
        let bus = unsafe { &*banks.bus };
        cell.set(bus.ipu.read(index) as u32);
        banks.ipu_ready.set(banks.ipu_ready.get() | bit);
    }
    cell.as_ptr().cast_const()
}

/// In the result of [`issue`]: an interrupt comes before the first macro.
const HALTED: u32 = 1 << 31;

/// The block owns the macro code for as long as its link is reachable.
/// No chain can swap entries while this call is active. Macros wait for the
/// end of a program.
unsafe extern "win64" fn issue(banks: &Banks, run: &Macros, left: u32) -> u64 {
    // SAFETY: the driver owns the bus until it returns, including VU0.
    // The optional parallel VU1 job uses separate storage.
    let bus = unsafe { &mut *banks.bus };
    let now = banks.deadline - left as u64;
    let mut wait = 0;
    if bus.vu0.running() {
        wait = bus.await_vu0(now, now + left as u64) as u32;
        if bus.kick || bus.vu0.running() {
            banks.stalls.set(banks.stalls.get() + wait);
            return (wait as u64) << 32 | if bus.kick { HALTED as u64 } else { 0 };
        }
    }
    bus.vu0.advance(now + wait as u64);
    let (issued, cost) = run.run(&mut bus.vu0, left - wait);
    banks.stalls.set(banks.stalls.get() + wait + cost - issued);
    (((wait + cost) as u64) << 32) | issued as u64
}

/// A block needs VU0 idle and the last program may be over by now.
unsafe extern "win64" fn settle(banks: &Banks, left: u32) -> u32 {
    // SAFETY: as in `issue`.
    let bus = unsafe { &mut *banks.bus };
    (bus.follow_vu0(banks.deadline - left as u64) && !bus.kick) as u32
}

/// CFC2 with VU0 idle: nothing in front of it in its block changes VU0.
unsafe extern "win64" fn control(banks: &Banks, rd: u32) -> u32 {
    // SAFETY: the driver owns the bus until it returns.
    aruanps2_ee::EeBus::cfc2(unsafe { &mut *banks.bus }, rd)
}

/// Set in the result of [`fpu_due`]: no divider result is pending any more.
const FPU_IDLE: u32 = 1 << 31;

/// An FPU block meets a divider that may still be busy: the cycles its first
/// consumer waits, charged here, or `u32::MAX` to leave the block to the
/// dispatcher. All other guards have passed. `first` holds the first use of
/// each register, `need` the cycles the block itself takes (bit 31: it ends
/// in a divide, which a wait before it would move).
unsafe extern "win64" fn fpu_due(banks: &Banks, first: &[u8; 32], left: u32, need: u32) -> u32 {
    // SAFETY: the driver's caller lent the CPU for this chain.
    let cpu = unsafe { &mut *banks.cpu };
    if !cpu.block_fpu_available(0, 0) { return u32::MAX; }
    let elapsed = (banks.deadline - left as u64 - cpu.cycles) as u32;
    if cpu.block_fpu_available(u32::MAX, elapsed) { return FPU_IDLE; }
    let (_, wait) = cpu.block_fpu_wait(first, elapsed);
    if wait == 0 { return 0; }
    // Transfers in the block would meet VU0 at other cycles.
    // SAFETY: the driver owns the bus until it returns.
    if unsafe { (*banks.bus).vu0.running() } { return u32::MAX; }
    if banks.crossing || wait > left.saturating_sub(need & !(1 << 31)) { return u32::MAX; }
    cpu.retire_fpu_wait();
    banks.stalls.set(banks.stalls.get() + wait);
    wait | FPU_IDLE
}

/// Issues the divide that ended a block, one cycle before the clock `left`
/// stands for. Returns its interlock, like the dispatcher charges it.
unsafe extern "win64" fn divide(banks: &Banks, word: u32, left: u32) -> u32 {
    // SAFETY: as in `fpu_due`.
    let cpu = unsafe { &mut *banks.cpu };
    let elapsed = (banks.deadline - left as u64 - cpu.cycles) as u32 - 1;
    let wait = cpu.native_divider(word, elapsed);
    banks.stalls.set(banks.stalls.get() + wait);
    wait
}

// The driver pushes eight registers and allocates 328 bytes. The first
// caller-provided Win64 home slot follows those and the return address.
// Link bodies have one additional return address on the stack.
const DRIVER_HOME: i32 = 8 * 8 + 328 + 8;
/// The [`Banks`] argument, from the driver's frame.
const BANKS: i32 = DRIVER_HOME + 64;
const POLL_PC: i32 = DRIVER_HOME + 8;
const POLL_BUDGET: i32 = POLL_PC + 4;

// A linked call/return poll can span several compiled paths. After
// observing the same return PC twice, capture all GPRs. The next visit
// must match exactly, including the high halves and delay slot results.
// No store, device advance, timed instruction or code change can occur
// between checkpoints. Zero previous budget means capture, not compare.
unsafe extern "win64" fn poll_left(regs: &[u128; 32], banks: &Banks, prev: u32, left: u32) -> u32 {
    // SAFETY: the driver has exclusive use of this scratch for its call.
    let saved = unsafe { &mut *banks.poll };
    if prev == 0 {
        saved.write(*regs);
    // SAFETY: the home slot starts at zero and is cleared on each new
    // target or impure path. Only the capture above arms a nonzero budget.
    } else if prev > left && unsafe { saved.assume_init_ref() } == regs {
        return left % (prev - left);
    }
    left
}

pub(super) fn driver(arena:&mut Arena)->Option<Native> {
    const _: () = assert!(MAX<=40); // 320 bytes of pointer scratch
    let mut a=Asm::new(0);
    const _: () = assert!(std::mem::size_of::<Entry>()==40 && std::mem::offset_of!(Entry,stamps)==24 && SIZE.is_power_of_two()
        && std::mem::offset_of!(Entry,link)==8);
    // Keep host pointers, access mode, budget and guest PC across
    // transitions. No mutable code or fixups in published slabs.
    dynasm!(a; .arch x64
        ; push rbx; push rbp; push rsi; push rdi
        ; push r12; push r13; push r14; push r15; sub rsp,328
        // The first Win64 home slot holds a candidate return PC and
        // remaining budget. Offsets in link bodies include the call.
        ; mov QWORD [rsp+DRIVER_HOME],0
        ; mov r14,rdx; mov r15,r8; mov esi,r9d; lea r12,[>slow]
        ; mov edi,[rsp+DRIVER_HOME+32]; mov ebp,[rsp+DRIVER_HOME+40]
        // The dispatcher already found the first link and verified
        // its PC. The last argument is that entry, still guarded by
        // the block's own code stamps and cycle budget.
        ; mov rbx,[rsp+DRIVER_HOME+48]; call QWORD [rsp+DRIVER_HOME+72]
        ; mov eax,edi; shl rax,32; or rax,rsi
        ; add rsp,328; pop r15; pop r14; pop r13; pop r12
        ; pop rdi; pop rsi; pop rbp; pop rbx; ret
        // R12: a link body's operand at guest address EAX with no entry in
        // the table, mode in R9D. R8 is its host address, ZF set for none.
        // Two return addresses lie on the driver's frame.
        ; slow:
        ; mov [rsp+336],rcx; mov rcx,[rsp+16+BANKS]; mov edx,eax; mov r8d,r9d
        ; mov rax,QWORD special as *const () as i64
        ; sub rsp,32; call rax; add rsp,32
        ; mov rcx,[rsp+336]; mov r8,rax; test r8,r8; ret
    );
    let bytes = a.finalize().ok()?;
    #[cfg(feature = "observe")]
    let len = bytes.len();
    let driver = arena.install(bytes)?;
    observe!(Code { unit: crate::observe::Unit::Driver, pc: None, host: arena.address(&driver)? as usize, len });
    Some(driver)
}

// The slot is still in the first way, since the table cannot change
// during a native chain. Compare against its validated physical version:
// `pa` is where the dispatcher found this code when it stored that. It looks
// again after any change of the mapping (`invalidate_all`), and a stored
// version is never zero.
fn fetch(a:&mut Asm,pc:u32,pa:u32,guard:i32,miss:dynasmrt::DynamicLabel) {
    if pc>=0x8000_0000 {
        let seg=1i32<<(pc>>29);
        dynasm!(a;test ebp,seg;jz =>miss);
    }
    let off=((pa&RAM_MASK)>>12)*8;
    dynasm!(a;mov rax,[r14+guard];cmp rax,[rbx+off as i32];jne >changed_exit);
}

/// What the linked form of a block has to know about it.
#[derive(Clone,Copy,Default)]
pub(super) struct Link<'a> {
    pub pc:u32,
    /// Physical pages of the code and of the part after `split`.
    pub at:[u32;2],
    /// Instructions, without a trailing macro run.
    pub count:i32,
    /// `macros` is the branch's delay slot.
    pub slot_macro:bool,
    pub access:&'a [Access],
    pub split:Option<(usize,u32)>,
    pub successor:Option<(u32,u32)>,
    pub partial:bool,
    pub likely:bool,
    pub fpu:bool,
    pub cop0:bool,
    pub vector:bool,
    /// Needs VU0 idle at the entry.
    pub alone:bool,
    /// Starts a program of VU0.
    pub starts:bool,
    /// Has to be over by the next service point.
    pub within:bool,
    /// The most cycles its macros cost beyond one for each instruction, if it
    /// has any inside.
    pub slack:i32,
    pub inert:bool,
    pub repeat:bool,
    pub loop_base:Option<(usize,u32)>,
    pub macros:Option<&'a Macros>,
    pub hilo:Option<(u32,usize,u64,bool)>,
    pub read_only:bool,
    pub uses:Option<(&'a [u8;32],u32)>,
    pub divider:Option<u32>,
    /// The register a CFC2 reads.
    pub cop2:Option<u32>,
}

/// The guards' loose ends: where a failed one leaves, the operands' slow
/// paths, and the table of register uses.
pub(super) struct Guards<'a> {
    miss:dynasmrt::DynamicLabel,
    settle:Option<[dynasmrt::DynamicLabel;2]>,
    slow:Vec<(dynasmrt::DynamicLabel,dynasmrt::DynamicLabel,&'a Access,usize)>,
    cross:Vec<([dynasmrt::DynamicLabel;3],&'a Access)>,
    table:Option<(dynasmrt::DynamicLabel,&'a [u8;32])>,
}

impl<'a> Link<'a> {
/// The linked form as a second entry that calls the body at `start`.
pub(super) fn emit(&self,a:&mut Asm)->Option<usize> {
    let offset=a.offset().0;
    let guards=self.guards(a)?;
    self.call(a);
    self.leave(a,guards);
    Some(offset)
}

/// Every check a block needs, in front of its first effect. On return R8
/// holds the operands as the body expects them.
pub(super) fn guards(&self,a:&mut Asm)->Option<Guards<'a>> {
    let Self { pc,at,count,access,split,fpu,cop0,vector,alone,starts,within,slack,loop_base,macros,hilo,uses,divider,cop2,.. }=*self;
    let ok=|p:u32| p&3==0
        && (p>>30!=2 || (p&0x1fff_ffff)<RAM_WINDOW_END);
    if !ok(pc) || split.is_some_and(|(_,p)| !ok(p)) || at.iter().any(|&pa| pa>=RAM_WINDOW_END) { return None; }
    let miss=a.new_dynamic_label();
    // A trailing macro needs one issue slot. The run itself stops at
    // the precise deadline, even when only part of the run will fit.
    let required = count + slack + i32::from(macros.is_some());
    dynasm!(a;cmp edi,required;jb >budget_exit);
    // Cached code can outlive a change of kernel. Check each linked entry
    // before it can execute either part of a joined block.
    let hook = |p: u32| p & 0xffff_e000 == 0x8000_0000;
    if hook(pc) || split.is_some_and(|(_, p)| hook(p)) {
        dynasm!(a;test ebp,FIRMWARE as i32;jz =>miss);
    }
    if macros.is_some() || cop2.is_some() || within {
        // Bit 11 requires CU2 and an unextended scheduler slice.
        dynasm!(a;test ebp,2048;jz =>miss);
    }
    if starts || cop2.is_some_and(crate::bus::cfc2_observes_vu1) {
        let busy = std::mem::offset_of!(Banks,busy) as i32;
        dynasm!(a;mov rax,[rsp+8+BANKS];cmp BYTE [rax+busy],0;jne =>miss);
    }
    let guard=(cache_index(pc)*std::mem::size_of::<Entry>()+24) as i32;
    // Bits 8 and 9 mark available coprocessors for the prefix.
    // Device writes, FPU divider issue and privilege changes exit first.
    // A block that knows its register uses can also wait for the divider.
    if fpu && uses.is_none() {dynasm!(a;test ebp,256;jz =>miss);}
    if cop0 {dynasm!(a;test ebp,1024;jz =>miss);}
    if vector {dynasm!(a;test ebp,512;jz =>miss);}
    let settle = alone.then(|| [a.new_dynamic_label(), a.new_dynamic_label()]);
    if let Some([slow,idle]) = settle {dynasm!(a;test ebp,IDLE as i32;jz =>slow;=>idle);}
    if let Some((r,value))=loop_base {
        // The delay slot restores this base. Only collapse trips starting
        // with that same address. Other entries use the one-trip path.
        dynasm!(a;cmp DWORD [rcx+16*r as i32],value as i32;jne =>miss);
    }
    fetch(a,pc,at[0],guard,miss);
    if let Some((_,target))=split {fetch(a,target,at[1],guard+8,miss);}
    // The driver reserves scratch after the return address. The body
    // additionally receives its own Win64 home space below this frame.
    let mut extended=Vec::new();
    let mut crossing_spans=Vec::new();
    for (i,m) in access.iter().enumerate() {
        let slow=a.new_dynamic_label();
        let ready=a.new_dynamic_label();
        extended.push((slow,ready,m,i));
        // RCX is invariant across integer bodies. The table holds only pages
        // this access may use as they are ([`direct`]).
        dynasm!(a;mov eax,[rcx+16*m.base as i32]);
        if m.offset!=0 {dynasm!(a;add eax,m.offset as i32);}
        if m.size==16 {dynasm!(a;and eax,BYTE -16);}
        else if m.size>1 {dynasm!(a;test al,m.size as i8-1;jnz =>miss);}
        dynasm!(a;mov edx,eax;shr edx,12);
        if m.store {dynasm!(a;mov r8,[r15+rdx*8+(direct::PAGES*8) as i32]);}
        else {dynasm!(a;mov r8,[r15+rdx*8]);}
        dynasm!(a;test r8,r8;jz =>slow);
        if m.span>m.size as u16 {
            // The first and the last byte on one page.
            dynasm!(a;lea r10d,[rax+m.span as i32-1];xor r10d,eax;shr r10d,12);
            let (cross,back)=(a.new_dynamic_label(),a.new_dynamic_label());
            crossing_spans.push(([cross,back,ready],m));
            dynasm!(a;jnz =>cross;=>back);
        }
        dynasm!(a;add r8,rax;=>ready);
        if access.len()>1 {
            match i8::try_from(8+8*i) {
                Ok(at) => dynasm!(a;mov [BYTE rsp+at],r8),
                Err(_) => dynasm!(a;mov [rsp+8+8*i as i32],r8),
            }
        }
    }
    if access.len()>1 {dynasm!(a;lea r8,[rsp+8]);}
    if let Some((at,pipe,latency,move_to)) = hilo {
        // Mirror reserve_native_hilo. All code and data guards have
        // succeeded. R8 still carries the validated memory operands.
        // On a miss neither the clocks nor the guest budget may change.
        let clocks = std::mem::offset_of!(Banks,hilo) as i32;
        let deadline = std::mem::offset_of!(Banks,deadline) as i32;
        let crossing = std::mem::offset_of!(Banks,crossing) as i32;
        let stalls = std::mem::offset_of!(Banks,stalls) as i32;
        let off = (8 * pipe) as i32;
        dynasm!(a;mov r11,[rsp+8+BANKS];cmp BYTE [r11+crossing],0;jne =>miss
            ;mov rax,[r11+deadline];sub rax,rdi;add rax,at as i32
            ;mov rdx,[r11+clocks];mov r10,[rdx+off];sub r10,rax;jbe >ready
            ;mov r9d,edi;sub r9d,count;cmp r10,r9;ja =>miss
            ;sub edi,r10d;add DWORD [r11+stalls],r10d;add rax,r10);
        if move_to { dynasm!(a;mov QWORD [rdx+off],0); }
        dynasm!(a;ready:);
        if latency != 0 {
            dynasm!(a;add rax,latency as i32;mov [rdx+off],rax);
        }
    }
    if divider.is_some() {
        // The interlock could move the divide past the service point.
        let crossing = std::mem::offset_of!(Banks,crossing) as i32;
        dynasm!(a;mov r11,[rsp+8+BANKS];cmp BYTE [r11+crossing],0;jne =>miss);
    }
    let table = uses.map(|(first,need)| {
        let table = a.new_dynamic_label();
        let helper = fpu_due as *const () as i64;
        let need = (need | (divider.is_some() as u32) << 31) as i32;
        // A single operand address travels in R8, the array has room for it.
        dynasm!(a;test ebp,256;jnz >ready;mov [rsp+328],rcx);
        if access.len()==1 {dynasm!(a;mov [rsp+8],r8);}
        dynasm!(a;mov rcx,[rsp+8+BANKS];lea rdx,[=>table];mov r8d,edi;mov r9d,need
            ;mov rax,QWORD helper;sub rsp,40;call rax;add rsp,40;mov rcx,[rsp+328]
            ;cmp eax,-1;je =>miss);
        if access.len()==1 {dynasm!(a;mov r8,[rsp+8]);}
        if access.len()>1 {dynasm!(a;lea r8,[rsp+8]);}
        dynasm!(a;btr eax,31;jnc >busy;or ebp,256;busy:;sub edi,eax;ready:);
        (table,first)
    });
    Some(Guards { miss,settle,slow:extended,cross:crossing_spans,table })
}

/// Calls the body and leaves its next PC in ESI.
fn call(&self,a:&mut Asm) {
    let Self { count,vector,slack,repeat,macros,cop2,access,.. }=*self;
    if count == 0 {
        // A pure macro entry already has its start PC in ESI.
        debug_assert!(macros.is_some());
    } else {
        // The value of a CFC2 is the body's sixth argument.
        let frame = if cop2.is_some() { 56 } else { 40 };
        if let Some(rd) = cop2 {
            let helper = control as *const () as i64;
            dynasm!(a;mov [rsp+328],rcx);
            if access.len()==1 {dynasm!(a;mov [rsp+8],r8);}
            dynasm!(a;mov rcx,[rsp+8+BANKS];mov edx,rd as i32
                ;mov rax,QWORD helper;sub rsp,40;call rax;add rsp,40;mov rcx,[rsp+328]);
            if access.len()==1 {dynasm!(a;mov r8,[rsp+8]);}
            if access.len()>1 {dynasm!(a;lea r8,[rsp+8]);}
        }
        dynasm!(a;xor edx,edx;sub rsp,frame);
        if cop2.is_some() {dynasm!(a;mov [rsp+40],eax);}
        if repeat {
            // ceil(2^32 / count) is exact for this 16-bit budget and
            // counts 2..40. EDI holds the unspent fractional iteration.
            let reciprocal = (1u64 << 32).div_ceil(count as u64) as i32;
            dynasm!(a;mov eax,reciprocal;mov r9d,edi;imul r9,rax;shr r9,32
                ;imul eax,r9d,count;sub edi,eax);
        } else {
            dynasm!(a;mov r9d,1);
        }
        if vector {
            // The eighth driver argument is the bus. The shared body
            // expects this as its fifth Win64 argument, and there the clock
            // of its first instruction.
            let (deadline,clock) = (std::mem::offset_of!(Banks,deadline) as i32, std::mem::offset_of!(Bus,block_clock) as i32);
            dynasm!(a;mov rax,[rsp+frame+8+DRIVER_HOME+56];mov [rsp+32],rax
                ;mov r11,[rsp+frame+8+BANKS];mov r11,[r11+deadline];mov r10d,edi;sub r11,r10;mov [rax+clock],r11);
        }
        dynasm!(a;call <start;add rsp,frame;mov esi,eax);
        if slack!=0 {
            // The block's clock moved by what its macros waited.
            let (deadline,clock,stalls) = (std::mem::offset_of!(Banks,deadline) as i32,
                std::mem::offset_of!(Bus,block_clock) as i32, std::mem::offset_of!(Banks,stalls) as i32);
            dynasm!(a;mov r8,[rsp+8+DRIVER_HOME+56];mov r11,[rsp+8+BANKS]
                ;mov r10d,[r8+clock];sub r10d,[r11+deadline];add r10d,edi
                ;sub edi,r10d;add [r11+stalls],r10d);
        }
    }
}

/// Pays for the body and goes on at ESI, RAX being what the call returned.
pub(super) fn leave(&self,a:&mut Asm,guards:Guards) {
    let Self { pc,count,access,successor,partial,likely,inert,repeat,macros,read_only,divider,vector,alone,starts,.. }=*self;
    let settle_helper = settle as *const () as i64;
    let Guards { miss,settle,slow:extended,cross:crossing_spans,table }=guards;
    if vector && (!alone || starts) {
        // An instruction that VU0 is not ready for: the scheduler's.
        dynasm!(a;bt rax,(32+HELD.trailing_zeros()) as i8;jc >held);
        if starts {dynasm!(a;and ebp,!(IDLE as i32));}
    }
    if inert {
        // A taken backedge here fully overwrites its loop-carried inputs.
        // Keep the first trip's results and spend only complete iterations
        // within the existing IRQ/device budget. Leave any tail to Rust.
        dynasm!(a;cmp esi,pc as i32;jne >fallthrough
            ;mov eax,edi;xor edx,edx;mov r8d,count;div r8d
            ;mov edi,edx;ret;fallthrough:);
    }
    if partial || likely {
        dynasm!(a;shr rax,32);
        if partial {
            dynasm!(a;bt eax,30;jc >part);
        }
        if likely {dynasm!(a;shr eax,31;add edi,eax);}
    }
    if repeat {
        dynasm!(a;shr rax,32;imul eax,eax,count;add edi,eax);
    } else {
        dynasm!(a;sub edi,count);
    }
    if partial {
        dynasm!(a;jmp >dispatch;part:;shr eax,16;movzx eax,al;dec eax;jz =>miss;sub edi,eax;dispatch:);
    }
    if let Some(word) = divider {
        // From here on a result is pending. The interlock can overshoot
        // the deadline like a macro's.
        let helper = divide as *const () as i64;
        dynasm!(a;mov [rsp+328],rcx;mov rcx,[rsp+8+BANKS];mov edx,word as i32;mov r8d,edi
            ;mov rax,QWORD helper;sub rsp,40;call rax;add rsp,40;mov rcx,[rsp+328]
            ;and ebp,!256;sub edi,eax;cmp edi,2;jl >budget_exit);
    }
    if let Some(run) = macros {
        // The helper returns issue count and cycles separately. A last
        // interlock can overshoot the deadline. Preserve the signed
        // remainder for the driver and never dispatch on that underflow.
        let ptr = std::ptr::from_ref(run) as i64;
        let helper = issue as *const () as i64;
        dynasm!(a;mov [rsp+328],rcx;mov rcx,[rsp+8+BANKS]
            ;mov rdx,QWORD ptr;mov r8d,edi;mov rax,QWORD helper
            ;sub rsp,40;call rax;add rsp,40;mov rcx,[rsp+328]
            ;test eax,eax;js >halted);
        if !self.slot_macro {dynasm!(a;lea esi,[rsi+rax*4]);}
        dynasm!(a;shr rax,32;sub edi,eax;cmp edi,2;jl >budget_exit);
    }
    if !read_only {
        dynasm!(a;mov QWORD [rsp+POLL_PC],0);
    } else if successor.is_none() && !access.is_empty() {
        // Only check repeated load/return paths with room for more trips.
        // Leave the fractional trip at its exact PC for normal dispatch.
        let helper = poll_left as *const () as i64;
        dynasm!(a;cmp edi,64;jb >dispatch
            ;cmp [rsp+POLL_PC],esi;jne >arm
            ;mov [rsp+328],rcx;mov rdx,[rsp+8+BANKS];mov r8d,[rsp+POLL_BUDGET];mov r9d,edi
            ;mov rax,QWORD helper;sub rsp,40;call rax;add rsp,40;mov rcx,[rsp+328]
            ;cmp eax,edi;je >check
            ;mov edi,eax;ret
            ;check:;cmp DWORD [rsp+POLL_BUDGET],0;jne >arm
            ;mov [rsp+POLL_BUDGET],edi;jmp >dispatch
            ;arm:;mov [rsp+POLL_PC],rsi
            ;dispatch:);
    }
    // Keep an indirect jump site local to its predecessor. Repeated
    // transitions can be predicted independently of unrelated branches.
    if let Some((taken, fall))=successor.filter(|_|!partial) {
        let stride = std::mem::size_of::<Entry>();
        let slot = (cache_index(taken)*stride) as i32;
        if cache_index(taken) != cache_index(fall) {
            // Give each path its own jump site and constant table offset.
            // A collision or replacement still returns at the actual PC.
            let alt = (cache_index(fall)*stride) as i32;
            dynasm!(a;cmp esi,taken as i32;je >taken
                ;cmp [r14+alt],esi;jne >collision_exit
                ;mov rax,[r14+alt+8];test rax,rax;jz >link_exit;jmp rax
                ;taken:);
        }
        dynasm!(a;cmp [r14+slot],esi;jne >collision_exit
            ;mov rax,[r14+slot+8];test rax,rax;jz >link_exit;jmp rax);
    } else {
        dynasm!(a;mov eax,esi;shr eax,2;mov edx,esi;shr edx,HASH_SHIFT as i8
        ;xor eax,edx;and eax,(SIZE-1) as i32;lea rax,[rax+rax*4]
        ;cmp [r14+rax*8],esi;jne >collision_exit
        ;mov rax,[r14+rax*8+8];test rax,rax;jz >link_exit;jmp rax);
    }

    if vector && (!alone || starts) {
        dynasm!(a;held:;shr rax,48;movzx eax,al;dec eax;jz =>miss;sub edi,eax;ret);
    }
    if macros.is_some() {
        dynasm!(a;halted:;shr rax,32;sub edi,eax;ret);
    }
    if let Some([slow,idle]) = settle {
        let helper = settle_helper;
        dynasm!(a;=>slow;mov [rsp+328],rcx;mov rcx,[rsp+8+BANKS];mov edx,edi
            ;mov rax,QWORD helper;sub rsp,40;call rax;add rsp,40;mov rcx,[rsp+328]
            ;test eax,eax;jz =>miss;or ebp,IDLE as i32;jmp =>idle);
    }
    for (at,m) in crossing_spans { cross(a,at,m); }
    for (slow,ready,m,index) in extended {
        let mode=mode(m,index);
        dynasm!(a;=>slow;mov r9d,mode;call r12;jnz =>ready;ret);
    }
    // In normal builds all named exits share the original return. In observed
    // builds write a valid repr(u32) discriminant into this invocation's Cell.
    // Only RAX is scratch here. No callback or thread address enters the slab.
    macro_rules! exit {
        ($label:ident, $reason:ident) => {{
            dynasm!(a; $label:);
            #[cfg(feature = "observe")]
            {
                let at = std::mem::offset_of!(Banks, exit) as i32;
                let reason = crate::observe::ChainExit::$reason as i32;
                dynasm!(a; mov rax,[rsp+8+BANKS]; mov DWORD [rax+at],reason; ret);
            }
        }};
    }
    exit!(budget_exit, Budget);
    exit!(changed_exit, CodeChanged);
    exit!(collision_exit, Collision);
    exit!(link_exit, NoLink);
    dynasm!(a;=>miss);
    exit!(guard_exit, Guard);
    #[cfg(not(feature = "observe"))]
    dynasm!(a;ret);
    if let Some((label,first)) = table {
        dynasm!(a;=>label);
        a.extend(first);
    }
}
}
