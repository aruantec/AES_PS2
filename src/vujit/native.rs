//! Inline independent VU1 pairs. Defer pipeline events until an instruction
//! can observe them, preserving the issue time of every MAC result.
use super::*;
use aruanps2_vu::{Upper,Lower,decode::{Fmac,Src},E_BIT,D_BIT,M_BIT,T_BIT,I_BIT};
use std::mem::offset_of;

const CLOCK:i32=offset_of!(Vu,cycle) as i32;
pub(super) const ACC:i32=offset_of!(Vu,acc) as i32;
pub(super) const I:i32=offset_of!(Vu,i) as i32;
pub(super) const CLIP_ISSUED:i32=Vu::CLIP_ISSUED_OFFSET as i32;
pub(super) const CLIP_JUDGED:i32=Vu::CLIP_JUDGED_OFFSET as i32;
pub(super) const CLIP_KNOWN:i32=Vu::CLIP_KNOWN_OFFSET as i32;
pub(super) const PC:i32=offset_of!(Vu,tpc) as i32;
pub(super) fn vf(r:u8)->i32 { offset_of!(Vu,vf) as i32 + 16*r as i32 }

/// A MAC record of a swift block: the lanes (bits 0 - 3) of the result itself,
/// which lies in the parallel log at `swift::RESULTS`.
pub(super) const RESULT:u32=1<<17;

/// Turns those into plain sign / zero records.
///
/// # Safety
/// `events` is the issue log of a frame, with `n` records. Only frames that
/// also have the parallel log hold such a record.
unsafe fn judge(events:*mut [u32;2],n:usize) {
    use std::arch::x86_64::*;
    for i in 0..n {
        // SAFETY: the caller's.
        unsafe {
            let bits=&mut (*events.add(i))[1];
            if *bits&RESULT==0 {continue;}
            let results=events.byte_add(super::swift::RESULTS as usize-48) as *const [u32;4];
            // The log already uses host lane order. Read sign and signed
            // zero as bits so unused lanes never affect host FP status.
            let v = _mm_loadu_si128(results.add(i).cast());
            let z = _mm_cmpeq_epi32(_mm_add_epi32(v, v), _mm_setzero_si128());
            let signs = _mm_movemask_ps(_mm_castsi128_ps(v)) as u32;
            let zeros = _mm_movemask_ps(_mm_castsi128_ps(z)) as u32;
            *bits = (signs | zeros << 4) & ((*bits & 15) * 17);
        }
    }
}

unsafe extern "win64" fn commit(v:*mut Vu, events:*mut [u32;2],bytes:usize) {
    #[cfg(feature="observe")]
    if unsafe { (*v).unit } == 1 { crate::observe::VU.update(|[e,c]| [e,c+1]); }
    // SAFETY: the block owns the machine and appends at most one initialized
    // record per pair into its aligned stack buffer, valid throughout this call.
    unsafe {
        judge(events,bytes/8);
        let end=(*v).cycle;
        (*v).retire_packed(std::slice::from_raw_parts(events,bytes/8),end-1);
        (*v).cycle=end;
    }
}


/// What the sticky Z and S flags of silent operations add up to (see
/// [`Plan`]): XMM6 holds a set sign, XMM7 a nonzero lane for each. Goes to
/// the status register before anything can look at it.
pub(super) fn land_sticky(a:&mut Assembler) {
    let status=offset_of!(Vu,status) as i32;
    dynasm!(a; movmskps eax,xmm7; movmskps edx,xmm6; neg eax; sbb eax,eax; and eax,64
        ; neg edx; sbb edx,edx; and edx,128; or eax,edx; or [rbx+status],ax
        ; xorps xmm6,xmm6; xorps xmm7,xmm7);
}

extern "win64" fn absorb(v:&mut Vu) { v.absorb(); }
extern "win64" fn land_scalars(v:&mut Vu) { v.land_scalars(); }

/// Makes R12 index the unit's own log of pending records instead of the one
/// on the stack ([RSP + 48 + R12] is the next record either way), after
/// making room for `n` more. For a run of macro operations, none of which
/// reads the flags.
pub(super) fn open_late(a:&mut Assembler,n:usize) {
    let (log,len)=(Vu::LATE_OFFSET as i32,Vu::LATE_LEN_OFFSET as i32);
    let room=(aruanps2_vu::LATE-n) as i32;
    dynasm!(a; mov eax,[rbx+len]; cmp eax,room; jbe >room
        ; mov rcx,rbx; mov rax,QWORD absorb as *const () as i64; call rax; mov r9,r13; xor eax,eax
        ; room:; mov rcx,[rbx+log]; lea r12,[rcx+rax*8-48]; sub r12,rsp);
}

/// Every result of a macro run is ready three cycles after its end.
pub(super) fn settled(a:&mut Assembler) {
    dynasm!(a; lea rax,[r9+3]; mov [rbx+Vu::SETTLED_OFFSET as i32],rax);
}

/// The end of such a run: counts the new records and publishes the clock.
pub(super) fn close_late(a:&mut Assembler) {
    let (log,len)=(Vu::LATE_OFFSET as i32,Vu::LATE_LEN_OFFSET as i32);
    dynasm!(a; lea rax,[rsp+r12+48]; sub rax,[rbx+log]; shr eax,3; mov [rbx+len],eax
        ; mov [rbx+CLOCK],r9; cmp r9,r13; je >done
        ; mov DWORD [rbx+Vu::BEHIND_OFFSET as i32],1; cmp WORD [rbx+Vu::Q_LIVE_OFFSET as i32],0; je >done
        ; mov rcx,rbx; mov rax,QWORD land_scalars as *const () as i64; call rax; done:);
}

/// Jumps to `busy` unless a run of macros starting now can neither meet a
/// result issued before it nor reach the deadline in RDI.
pub(super) fn all_ready(a:&mut Assembler,pairs:&[MicroPair],busy:Label) {
    let limit=bound(pairs);
    dynasm!(a; lea rax,[r9+limit]; cmp rax,rdi; ja =>busy);
    dynasm!(a; cmp r9,[rbx+Vu::SETTLED_OFFSET as i32]; jb =>busy);
}

/// Upper bound of the cycles `pairs` take: each pair one cycle, an operand
/// stall below the FMAC latency, and Q / P waits.
fn bound(pairs:&[MicroPair]) -> i32 {
    pairs.iter().map(|p| 4 + match p.pipes().1 {
        Lower::Div{..} | Lower::Sqrt{..} | Lower::Rsqrt{..} | Lower::Waitq => 32,
        Lower::Waitp | Lower::Efu{..} | Lower::Mfp{..} => 128,
        _ => 0,
    }).sum()
}

pub(super) fn flush(a:&mut Assembler) {
    let target=commit as *const () as i64;
    dynasm!(a; mov [rbx+CLOCK],r9; cmp r9,r13; je >clean
        ; mov rcx,rbx; lea rdx,[rsp+48]; mov r8,r12; mov rax,QWORD target
        ; call rax; xor r12d,r12d; mov r13,[rbx+CLOCK]; mov r9,r13; clean:);
}

pub(super) fn constants(a:&mut Assembler) {
    let abs=i32::MAX;
    let exp=0x7f80_0000;
    let top=0x7f7f_ffff;
    let sum_bias=(24i32<<24)^i32::MIN;
    let sum_limit=((230i32<<24)-1)^i32::MIN;
    let (lo, hi) = if avx2() { (76i32, 186i32) } else { (80, 175) };
    let bias=(lo<<24)^i32::MIN;
    let limit=(((hi - lo + 1)<<24)-1)^i32::MIN;
    dynasm!(a; .align 32; magnitude:; .i32 abs,abs,abs,abs,abs,abs,abs,abs
        ; exponent:; .i32 exp,exp,exp,exp,exp,exp,exp,exp
        ; bias_vec:; .i32 bias,bias,bias,bias,bias,bias,bias,bias
        ; limit_vec:; .i32 limit,limit,limit,limit,limit,limit,limit,limit
        ; sum_bias_vec:; .i32 sum_bias,sum_bias,sum_bias,sum_bias,sum_bias,sum_bias,sum_bias,sum_bias
        ; sum_limit_vec:; .i32 sum_limit,sum_limit,sum_limit,sum_limit,sum_limit,sum_limit,sum_limit,sum_limit
        ; zero:; .i32 0,0,0,0
        ; largest:; .i32 top,top,top,top
        ; reversed:);
    // Plain MAC records hold host-order sign / zero lane masks; the MAC
    // register is their byte with the bits reversed.
    a.extend((0..=255u8).map(u8::reverse_bits));
}

// The hot path accepts zero and normal operands whose products and sums
// stay in range (76..186 for AVX2 products and ACC, 24..253 for standalone
// AVX2 sums). In a single vector, shifting removes the sign and doubles both the magnitude and the
// range endpoints. Zero is also valid. AVX-512 can try `careful_guard`
// out of line. AVX2 broadcast products can check the joint exponent range.
fn guard(a:&mut Assembler,accumulate:bool,acc:Acc,wide_sum:bool,daz:bool) {
    dynasm!(a; vinserti128 ymm3,ymm0,xmm1,1; vpslld ymm3,ymm3,1
        ; vpxor ymm5,ymm5,ymm5);
    if daz {
        // Swift sets DAZ, so exponent-zero sources already behave as signed zero.
        dynasm!(a; vpsrld ymm4,ymm3,24; vpcmpeqd ymm4,ymm4,ymm5);
    } else {
        dynasm!(a; vpcmpeqd ymm4,ymm3,ymm5);
    }
    if wide_sum {
        dynasm!(a; vpsubd ymm3,ymm3,[>sum_bias_vec]; vpcmpgtd ymm3,ymm3,[>sum_limit_vec]);
    } else {
        dynasm!(a; vpsubd ymm3,ymm3,[>bias_vec]; vpcmpgtd ymm3,ymm3,[>limit_vec]);
    }
    dynasm!(a; vpandn ymm4,ymm4,ymm3);
    a.extend([0xc5u8,0xfc,0x50,0xc4]); // vmovmskps eax,ymm4
    if accumulate {
        if acc.held { dynasm!(a; vmovaps xmm2,xmm8); } else { dynasm!(a; vmovdqu xmm2,[rbx+ACC]); }
        if acc.bounded {
            dynasm!(a; or eax,r15d);
            return;
        }
        dynasm!(a; vpslld xmm3,xmm2,1
            ; vpcmpeqd xmm4,xmm3,xmm5; vpsubd xmm3,xmm3,[>bias_vec]
            ; vpcmpgtd xmm3,xmm3,[>limit_vec]; vpandn xmm4,xmm4,xmm3);
        a.extend([0xc5u8,0xf8,0x50,0xd4]); // vmovmskps edx,xmm4
        dynasm!(a; or eax,edx);
    }
}

/// What a fast translation knows about ACC at an operation that reads it.
///
/// `bounded`: earlier operations of the block wrote every lane it reads, on
/// the main path. Their operands passed `guard` (zero, or magnitudes from
/// 2^-51 to 2^60), so sums are multiples of 2^-74, products truncate to
/// multiples of 2^-125 below 2^120, and truncated sums of those stay
/// multiples of 2^-125 below 128 * 2^120: zero or normal, never near an
/// overflow. The host sum is exact without looking at ACC. The out of line
/// paths promise nothing; they leave R15D set, which sends every operation
/// relying on this out of line as well, until a main path starts ACC over.
/// `held`: XMM8 is a copy of ACC.
#[derive(Clone, Copy, Default)]
struct Acc { bounded: bool, held: bool }

// Out of line, the host computes in single precision with embedded round
// toward zero, which is the VU's arithmetic whenever every value is an
// IEEE normal or zero: denormal operands read as zero of their sign
// (flushed here), and
// exponent 255 (an ordinary VU number, Inf / NaN on the host) leaves for
// the exact helper. XMM0 = fs, XMM1 = ft, XMM2 = ACC; XMM5 marks the lanes
// where fs or ft is zero. EAX gets the lanes holding exponent 255.
fn careful_guard(a:&mut Assembler,accumulate:bool) {
    dynasm!(a; vinserti128 ymm3,ymm0,xmm1,1
        ; vpand ymm4,ymm3,[>exponent]; vpcmpeqd ymm5,ymm4,[>exponent]);
    a.extend([0xc5u8,0xfc,0x50,0xc5]); // vmovmskps eax,ymm5
    dynasm!(a; vpxor ymm5,ymm5,ymm5; vpcmpeqd ymm4,ymm4,ymm5
        ; vpand ymm4,ymm4,[>magnitude]; vpandn ymm3,ymm4,ymm3
        ; vpand ymm4,ymm3,[>magnitude]; vpcmpeqd ymm5,ymm4,ymm5
        ; vmovdqa xmm0,xmm3; vextracti128 xmm1,ymm3,1
        ; vextracti128 xmm4,ymm5,1; vpor xmm5,xmm5,xmm4);
    if accumulate {
        dynasm!(a; vmovdqu xmm2,[rbx+ACC]; vpand xmm4,xmm2,[>exponent]
            ; vpcmpeqd xmm3,xmm4,[>exponent]);
        a.extend([0xc5u8,0xf8,0x50,0xd3]); // vmovmskps edx,xmm3
        dynasm!(a; or eax,edx; vpcmpeqd xmm4,xmm4,[>zero]
            ; vpand xmm4,xmm4,[>magnitude]; vpandn xmm2,xmm4,xmm2);
    }
}

// Lanes of XMM0 the host cannot have computed like the VU, into EAX: a
// result of the largest host magnitude (round toward zero turns every
// overflow into it, and the VU continues to exponent 255), a denormal sum
// (the VU flushes it and raises U), and a zero or denormal product of two
// non-zero operands (an underflow). XMM1 / XMM3 / XMM4 are scratch.
fn unexact(a:&mut Assembler,product:bool) {
    dynasm!(a; vpand xmm1,xmm0,[>exponent]; vpcmpeqd xmm1,xmm1,[>zero]
        ; vpand xmm3,xmm0,[>magnitude]);
    if product {
        dynasm!(a; vpandn xmm1,xmm5,xmm1);
    } else {
        dynasm!(a; vpcmpeqd xmm4,xmm3,[>zero]; vpandn xmm1,xmm4,xmm1);
    }
    dynasm!(a; vpcmpeqd xmm4,xmm3,[>largest]; vpor xmm1,xmm1,xmm4);
    a.extend([0xc5u8,0xf8,0x50,0xc1]); // vmovmskps eax,xmm1
}

pub(super) type Label = dynasmrt::DynamicLabel;

/// All micro blocks in a chain share a frame and a floating-point mode.
/// Macro runs also have one entry and one common exit, even on a short
/// budget. Keep the saved word above the 16-byte helper result in TEMP.
#[derive(Clone, Copy, Default, PartialEq)]
pub(super) enum FpMode {
    #[default]
    Host,
    Avx2,
    Swift,
}

impl FpMode {
    const SAVED: i32 = TEMP + 16;
    pub(super) const ACTIVE: i32 = TEMP + 20;

    pub(super) fn for_macros(backend: MathBackend, pairs: &[MicroPair]) -> Self {
        if backend == MathBackend::Avx2 && pairs.iter().any(|pair| {
            let (up, lo, ..) = pair.pipes();
            matches!(up, Upper::Arith { op, .. } if op.flags())
                || matches!(up, Upper::Itof { .. } | Upper::Ftoi { .. } | Upper::Opmula { .. } | Upper::Opmsub { .. })
                || matches!(lo, Lower::Div { .. } | Lower::Sqrt { .. })
        }) { Self::Avx2 } else { Self::Host }
    }

    pub(super) fn enter(self, a: &mut Assembler) {
        if self == Self::Host { return; }
        dynasm!(a; vstmxcsr [rsp+Self::SAVED]);
        if self == Self::Swift {
            // Swift reads the exception flags on exit, so start clean.
            dynasm!(a; mov DWORD [rsp+Self::ACTIVE],swift::MXCSR as i32);
        } else {
            // Keep the caller's sticky flags. Clearing and restoring them
            // on every short macro run can cost more than the run itself.
            dynasm!(a; mov eax,[rsp+Self::SAVED]; or eax,0x7f80; mov [rsp+Self::ACTIVE],eax);
        }
        self.resume(a);
    }

    pub(super) fn resume(self, a: &mut Assembler) {
        if self != Self::Host { dynasm!(a; vldmxcsr [rsp+Self::ACTIVE]); }
    }

    pub(super) fn restore(self, a: &mut Assembler) {
        if self != Self::Host { dynasm!(a; vldmxcsr [rsp+Self::SAVED]); }
    }
}

#[derive(Default)]
pub(super) struct Exits {
    arithmetic: Vec<(Label,Label,usize,bool,bool)>,
    // (entry, tail, slow, op, lanes, writes ACC) of the out-of-line careful path.
    careful: Vec<(Label,Label,Label,Fmac,i32,bool)>,
    broadcast: Vec<(Label,Label,Label,i32)>,
    budgets: Vec<(Label,i32)>,
    mode: FpMode,
}

/// Swift blocks drop MAC records from the log once newer ones have landed.
/// Not those before this point: clip judgements, and full MAC values with
/// flags of their own.
pub(super) fn keep_log(a:&mut Assembler) { dynasm!(a; mov [rsp+super::swift::BASE],r12); }

impl Exits {
    pub fn new(mode: FpMode) -> Self { Self { mode, ..Self::default() } }

    // Keep exception helpers and precise mid-block budget exits outside
    // the sequential issue path. The native stack frame is still live.
    pub fn emit(self,a:&mut Assembler,pairs:&[MicroPair]) {
        // Cold broadcast checks leave EAX unchanged on rejection.
        for (entry,resume,reject,lanes) in self.broadcast {
            // For a broadcast product the possible result exponents are
            // eFS + eFT - 127 and one higher. Intersect 128..380 for the
            // sum with 1..254 for each input. Signed zero FS is safe too.
            dynasm!(a; =>entry
                ; vmovd edx,xmm1; shr edx,23; and edx,255
                ; dec edx; cmp edx,253; ja =>reject
                // EDX = eFT - 1. ECX becomes the inclusive upper bound,
                // EDX the exclusive lower bound for a normal FS.
                ; mov ecx,379; sub ecx,edx; sub edx,126; js >small_factor
                ; xor edx,edx; jmp >bounds
                ; small_factor:; mov ecx,254; neg edx
                ; bounds:; vmovd xmm2,edx; vpbroadcastd xmm2,xmm2
                ; vmovd xmm3,ecx; vpbroadcastd xmm3,xmm3
                ; vpslld xmm4,xmm0,1; vpcmpeqd xmm5,xmm4,xmm5
                ; vpsrld xmm4,xmm4,24
                ; vpcmpgtd xmm2,xmm4,xmm2; vpcmpgtd xmm3,xmm4,xmm3
                ; vpandn xmm2,xmm3,xmm2; vpor xmm2,xmm2,xmm5
                ; vpxor xmm5,xmm5,xmm5
                ; .bytes [0xc5u8,0xf8,0x50,0xd2] // vmovmskps edx,xmm2
                ; and edx,lanes; cmp edx,lanes; jne =>reject
                ; xor eax,eax; jmp =>resume);
        }
        for (entry,tail,slow,op,lanes,acc) in self.careful {
            // XMM0 / XMM1 still hold the unflushed sources.
            let accumulate=matches!(op,Fmac::Madd|Fmac::Msub);
            dynasm!(a; =>entry);
            self.mode.restore(a);
            careful_guard(a,accumulate);
            dynasm!(a; test eax,lanes*17; jnz =>slow);
            compute_packed(a,op);
            unexact(a,!matches!(op,Fmac::Add|Fmac::Sub));
            dynasm!(a; test eax,lanes; jnz =>slow);
            if accumulate {
                accumulate_packed(a,op);
                unexact(a,false);
                dynasm!(a; test eax,lanes; jnz =>slow);
            }
            // The main path's flag extraction compares with XMM5 = 0.
            if acc { dynasm!(a; mov r15d,255); }
            self.mode.resume(a);
            dynasm!(a; vpxor xmm5,xmm5,xmm5; jmp =>tail);
        }
        for (slow,resume,n,silent,acc) in self.arithmetic {
            dynasm!(a; =>slow; vzeroupper);
            self.mode.restore(a);
            exact(a,&pairs[n],if silent {Flags::Sticky} else {Flags::Record});
            self.mode.resume(a);
            if self.mode == FpMode::Swift && !silent { keep_log(a); }
            if acc { dynasm!(a; mov r15d,255); }
            dynasm!(a; jmp =>resume);
        }
        for (exit,next) in self.budgets {
            dynasm!(a; =>exit; mov DWORD [rbx+PC],next; jmp <leave);
        }
    }
}

// The first 16 bytes of TEMP hold one vector across a helper call.
// The next eight bytes belong to FpMode. Both frames reserve the outer save.
// Chained micro blocks share this save until their common exit.
const HOST_MODE: i32 = TEMP + 24;
const VU_MODE: i32 = TEMP + 28;

pub(super) fn avx2() -> bool {
    aruanps2_vu::MathBackend::host() == aruanps2_vu::MathBackend::Avx2
}

pub(super) fn enter_avx2(a: &mut Assembler) {
    if avx2() {
        // Truncate, mask all exceptions, keep tiny results for unexact().
        dynasm!(a; stmxcsr [rsp+HOST_MODE]; mov DWORD [rsp+VU_MODE],0x7f80
            ; ldmxcsr [rsp+VU_MODE]);
    }
}

pub(super) fn leave_avx2(a: &mut Assembler) {
    if avx2() { dynasm!(a; ldmxcsr [rsp+HOST_MODE]); }
}

// EVEX packed {rz-sae} leaves host rounding untouched. Round the product
// independently before adding or subtracting it from ACC.
fn compute_packed(a:&mut Assembler,op:Fmac) {
    if avx2() {
        match op {
            Fmac::Add => dynasm!(a; vaddps xmm0,xmm0,xmm1),
            Fmac::Sub => dynasm!(a; vsubps xmm0,xmm0,xmm1),
            _ => dynasm!(a; vmulps xmm0,xmm0,xmm1),
        }
        return;
    }
    let opcode=match op { Fmac::Add=>0x58, Fmac::Sub=>0x5c, _=>0x59 };
    a.extend([0x62u8,0xf1,0x7c,0x78,opcode,0xc1]);
}
fn accumulate_packed(a:&mut Assembler,op:Fmac) {
    if avx2() {
        if op == Fmac::Madd { dynasm!(a; vaddps xmm0,xmm2,xmm0); }
        else { dynasm!(a; vsubps xmm0,xmm2,xmm0); }
        return;
    }
    let second=if op==Fmac::Madd {0x58} else {0x5c};
    a.extend([0x62u8,0xf1,0x6c,0x78,second,0xc0]);
}

// ADDi/ADDAi retain one alignment bit below the larger significand.
// The guard has excluded denormals and left room for cancellation and carry.
// XMM5 remains zero for the MAC extraction following the packed add.
fn align_immediate(a: &mut Assembler) {
    dynasm!(a
        ; vpslld xmm2,xmm0,1; vpsrld xmm2,xmm2,24
        ; vpslld xmm3,xmm1,1; vpsrld xmm3,xmm3,24
        ; vpsubd xmm2,xmm2,xmm3
        ; vpabsd xmm3,xmm2; vpsrad xmm2,xmm2,31
        // Keep mask = all ones << max(abs(delta) - 1, 0).
        ; vpcmpeqd xmm4,xmm4,xmm4; vpaddd xmm3,xmm3,xmm4
        ; vpmaxsd xmm3,xmm3,xmm5; vpsllvd xmm4,xmm4,xmm3
        // If bit 23 was discarded, drop the entire smaller operand.
        // Its zero sign is immaterial since the larger value is nonzero.
        ; vpslld xmm3,xmm4,8; vpsrad xmm3,xmm3,31; vpand xmm4,xmm4,xmm3
        // XMM2 is all ones precisely where FS has the smaller exponent.
        ; vpandn xmm3,xmm4,xmm2; vpandn xmm0,xmm3,xmm0
        ; vpor xmm3,xmm4,xmm2; vpand xmm1,xmm1,xmm3);
}

fn math(deps:&mut Dependencies,a:&mut Assembler,up:Upper,slow:Option<Label>,exits:&mut Exits,silent:bool,backend:MathBackend) {
    let (op,mask,to_acc) = match up {
        Upper::Arith{op,dest,acc,..} => (op,dest,acc),
        Upper::Opmula{..} => (Fmac::Mul,14,true),
        Upper::Opmsub{..} => (Fmac::Msub,14,false),
        _ => unreachable!(),
    };
    if !op.flags() {
        if backend == MathBackend::Avx2 {
            // Signed order reverses only when both inputs are negative,
            // exactly when the signed maximum has its sign bit set.
            dynasm!(a; vpmaxsd xmm3,xmm0,xmm1; vpminsd xmm4,xmm0,xmm1);
            if op == Fmac::Max {
                dynasm!(a; vblendvps xmm0,xmm3,xmm4,xmm3);
            } else {
                dynasm!(a; vblendvps xmm0,xmm4,xmm3,xmm3);
            }
            return;
        }
        // Compare signed integer keys so exponent 255 and -0 keep VU order.
        dynasm!(a; movdqa xmm3,xmm0; psrad xmm3,31; psrld xmm3,1; pxor xmm3,xmm0
            ; movdqa xmm4,xmm1; psrad xmm4,31; psrld xmm4,1; pxor xmm4,xmm1
            ; pcmpgtd xmm3,xmm4);
        if op==Fmac::Max {
            dynasm!(a; pand xmm0,xmm3; pandn xmm3,xmm1; por xmm0,xmm3);
        } else {
            dynasm!(a; pand xmm1,xmm3; pandn xmm3,xmm0; por xmm1,xmm3; movdqa xmm0,xmm1);
        }
        return;
    }
    let lanes=(mask.reverse_bits()>>4) as i32;
    let accumulate=matches!(op,Fmac::Madd|Fmac::Msub);
    let to_acc=to_acc && deps.plan.is_some();
    let acc=Acc { bounded: lanes as u8 & !deps.acc_bounded==0, held: deps.acc_held };
    let slow = slow.unwrap();
    let tail = a.new_dynamic_label();
    let careful = if backend == MathBackend::Avx512 {
        let entry = a.new_dynamic_label();
        exits.careful.push((entry,tail,slow,op,lanes,to_acc));
        entry
    } else { slow };
    // For a standalone sum, exponent 24 gives a minimum spacing of 2^-126.
    // Even complete cancellation down to one ULP stays normal. Exponent
    // 253 leaves room for a carry. Keep the tighter bound for tracked ACC writes.
    let wide_sum = backend == MathBackend::Avx2 && matches!(op,Fmac::Add|Fmac::Sub) && !to_acc;
    guard(a,accumulate,acc,wide_sum,backend == MathBackend::Avx2 && exits.mode == FpMode::Swift);
    let broadcast = backend == MathBackend::Avx2
        && matches!(up, Upper::Arith { op: Fmac::Mul, src: Src::Bc(_), acc: false, .. });
    if broadcast {
        let entry = a.new_dynamic_label();
        let resume = a.new_dynamic_label();
        // Only instrumented builds rejoin before the probe on rejection.
        let reject = if cfg!(feature="vu-fmac") { resume } else { slow };
        exits.broadcast.push((entry,resume,reject,lanes));
        dynasm!(a; test eax,lanes*17; jnz =>entry; =>resume);
    }
    #[cfg(feature="vu-fmac")]
    super::census::arithmetic(a,up,false,0,super::encode::Rm::R(1));
    // A full-register write needs no lane mask: the record holds sign
    // bits 0-3 and zero bits 4-7 only, and so does the guard result.
    if !broadcast || cfg!(feature="vu-fmac") {
        if lanes == 15 {
            dynasm!(a; test eax,eax; jnz =>careful);
        } else {
            dynasm!(a; test eax,lanes*17; jnz =>careful);
        }
    }
    if to_acc && !(accumulate && acc.bounded) {
        dynasm!(a; xor r15d,r15d);
        deps.acc_bounded=lanes as u8;
    }
    if backend == MathBackend::Avx512 {
        compute_packed(a,op);
        if accumulate { accumulate_packed(a,op); }
    } else {
        // The caller has already installed round-toward-zero. The guard
        // guarantees that active lanes never need denormals or overflow.
        // Preserve both truncations even on hosts with FMA.
        if matches!(up, Upper::Arith { op: Fmac::Add, src: Src::I, .. }) {
            align_immediate(a);
        }
        match op {
            Fmac::Add => dynasm!(a; vaddps xmm0,xmm0,xmm1),
            Fmac::Sub => dynasm!(a; vsubps xmm0,xmm0,xmm1),
            Fmac::Mul => dynasm!(a; vmulps xmm0,xmm0,xmm1),
            Fmac::Madd => dynasm!(a; vmulps xmm0,xmm0,xmm1; vaddps xmm0,xmm2,xmm0),
            Fmac::Msub => dynasm!(a; vmulps xmm0,xmm0,xmm1; vsubps xmm0,xmm2,xmm0),
            _ => unreachable!(),
        }
    }
    dynasm!(a; =>tail);
    if silent {
        if lanes==15 {
            dynasm!(a; vorps xmm6,xmm6,xmm0; vcmpps xmm3,xmm0,xmm5,0);
        } else {
            // Raw: dynasm encodes the sources of VBLENDPS the other way round.
            a.extend([0xc4u8,0xe3,0x51,0x0c,0xd8,lanes as u8]); // vblendps xmm3,xmm5,xmm0,lanes
            dynasm!(a; vorps xmm6,xmm6,xmm3; vcmpps xmm3,xmm0,xmm5,0);
            a.extend([0xc4u8,0xe3,0x51,0x0c,0xdb,lanes as u8]); // vblendps xmm3,xmm5,xmm3,lanes
        }
        dynasm!(a; vorps xmm7,xmm7,xmm3; vzeroupper);
        return;
    }
    // Fuse sign and zero lanes in one extraction. The lower half
    // preserves the sign of -0, the upper half marks both zero signs.
    // XMM5 is still zero from the guard (the careful path restores it).
    dynasm!(a; vcmpps xmm3,xmm0,xmm5,0
        ; vinserti128 ymm3,ymm0,xmm3,1);
    a.extend([0xc5u8,0xfc,0x50,0xc3]); // vmovmskps eax,ymm3
    dynasm!(a; vzeroupper);
    if lanes != 15 {
        dynasm!(a; and eax,lanes*17);
    }
    dynasm!(a; mov [rsp+r12+48],r9d; mov [rsp+r12+52],eax; add r12,8);
}

// Relative issue times for straight-line VU1 code. Runtime stalls can
// only increase a gap. After an unknown wait, start a new exact interval
// but retain the lower bound across it. Each pair can append one record.
struct Schedule {
    time: [u8; PAIRS + 1],
    exact_from: u8,
    records: [(u8, bool); PAIRS], // pair number, CLIP rather than MAC
    count: usize,
}

impl Default for Schedule {
    fn default() -> Self { Self { time:[0; PAIRS + 1], exact_from:0, records:[(0,false); PAIRS], count:0 } }
}

impl Schedule {
    fn issue(&mut self, n: u8, unknown: bool, producer: u8) -> Option<u8> {
        let i = n as usize;
        let earliest = self.time[i-1] + 1;
        if unknown { self.exact_from = n; }
        self.time[i] = earliest;
        if producer == 0 { return Some(0); }
        let delay = (self.time[producer as usize] + 4).saturating_sub(earliest);
        if delay != 0 && producer < self.exact_from {
            self.exact_from = n;
            None
        } else {
            self.time[i] += delay;
            Some(delay)
        }
    }

    fn record(&mut self, n: u8, clip: bool) {
        self.records[self.count] = (n,clip);
        self.count += 1;
    }

    // Negative offsets from the log cursor. An intervening dynamic stall
    // can change which producer is newest, so use the general scan then.
    fn landed(&self, n: u8, clip: bool) -> Option<[i32; 2]> {
        let mut offsets = [0; 2];
        let mut found = 0;
        for (i, &(writer, kind)) in self.records[..self.count].iter().rev().enumerate() {
            if kind != clip { continue; }
            if self.time[n as usize] - self.time[writer as usize] < 4 {
                if writer < self.exact_from { return None; }
                continue;
            }
            offsets[found] = -8 * (i as i32 + 1);
            if !clip || found == 1 { return Some(offsets); }
            found += 1;
        }
        None
    }
}

#[test]
fn scheduled_flags_respect_unknown_stalls_and_mixed_records() {
    let mut s = Schedule::default();
    assert_eq!(s.issue(1, false, 0), Some(0));
    s.record(1, false);
    assert_eq!(s.issue(2, false, 1), Some(3));
    assert_eq!(s.landed(2, false), Some([-8,0]));
    s.record(2, true);
    s.issue(3, false, 0);
    s.record(3, true);
    s.issue(4, true, 0);
    assert_eq!(s.landed(4, true), None);
    assert_eq!(s.issue(5, false, 3), None);
    s.record(5, false);
    s.issue(6, false, 0);
    assert_eq!(s.landed(6, true), None);
    s.issue(7, false, 0);
    assert_eq!(s.landed(7, true), Some([-16,-24]));
    assert_eq!(s.landed(7, false), Some([-32,0]));
}

/// The translation of a VU1 block that fits in the budget: no budget
/// checks, so the block only leaves after a delay slot (a taken branch or the
/// program end), a D / T break, or its last pair. A lane's ready clock is
/// stored only where something can read it back: a stall in this block that
/// cannot be resolved at compile time, or an exit fewer than three issues
/// later (lanes issued earlier have landed by then: every issue takes a cycle).
#[derive(Clone)]
pub(super) struct Plan {
    /// Upper bound of the cycles the block takes.
    pub bound: i32,
    exit_near: Vec<bool>,
    /// (writer issue, lane) pairs a stall reads back from memory.
    waited: Vec<(u8, u8)>,
    /// Operations whose MAC flags nothing can read: at every later flag
    /// access and every exit a newer operation of the block has landed its
    /// own (so none pairs with a flag access, which follows its result in
    /// the code). Only their sticky flags are left, gathered in XMM6 / XMM7.
    silent: Vec<bool>,
}

impl Plan {
    pub fn new(pairs: &[MicroPair], dry: Dependencies) -> Self {
        let count = pairs.len();
        let exit: Vec<bool> = (0..count).map(|n| {
            let (_, _, uw, _) = pairs[n].pipes();
            n == 0 || delayed(&pairs[n - 1]) || uw & (D_BIT | T_BIT) != 0 || n + 1 == count
        }).collect();
        let exit_near = (0..count).map(|n| exit[n..(n + 3).min(count)].iter().any(|&e| e)).collect();
        let bound = bound(pairs);
        // Issue times are lower bounds and stalls only widen the gaps
        // between them, so four cycles here are four cycles at run time.
        let time = |n: usize| dry.schedule.as_ref().map_or(0, |s| s.time[n + 1]);
        let mac = |n: usize| match pairs[n].pipes().0 {
            Upper::Arith{op,..} => op.flags(),
            Upper::Opmula{..} | Upper::Opmsub{..} => true,
            _ => false,
        };
        let reads = |n: usize| matches!(pairs[n].pipes().1, Lower::Fm{..} | Lower::Fs{..} | Lower::Fsset{..});
        let silent = (0..count).map(|n| mac(n) && (n..count)
            .filter(|&p| exit[p] || reads(p))
            .all(|p| (n + 1..p).any(|m| mac(m) && time(p) - time(m) >= 4))).collect();
        Self { bound, exit_near, waited: dry.waited, silent }
    }

    /// The pair with this issue number writes `lane` (0..128): store its
    /// ready clock?
    fn publish(&self, issue: u8, lane: usize) -> bool {
        self.exit_near[issue as usize - 1] || self.waited.contains(&(issue, lane as u8))
    }
}

// Known issue numbers live only while emitting a straight-line block.
// Lane clocks from outside the block are unknown until read or replaced.
pub(super) struct Dependencies {
    writer: [u8; 128],
    issue: u8,
    observed: u128,
    schedule: Option<Schedule>,
    /// In-block results a stall read back from memory (writer issue, lane).
    pub waited: Vec<(u8, u8)>,
    pub plan: Option<Plan>,
    /// Record data memory access clocks (VU1 on its own thread).
    pub touch: bool,
    /// Lanes (host order) with a bounded ACC, and XMM8 = ACC: see [`Acc`].
    acc_bounded: u8,
    acc_held: bool,
    /// No result from before the block is in flight.
    ready: bool,
    /// The next pair's operand stall is emitted already.
    stalled: bool,
}
impl Dependencies {
    pub fn new() -> Self { Self { writer:[0;128], issue:0, observed:0, schedule:None, waited:Vec::new(), plan:None, touch:false, acc_bounded:0, acc_held:false, ready:false, stalled:false } }

    /// For a run [`all_ready`] let through.
    pub fn ready() -> Self {
        Self { schedule:Some(Schedule::default()), ready:true, ..Self::new() }
    }

    pub fn micro(unit:u8) -> Self {
        Self { schedule:(unit == 1).then(Schedule::default), ..Self::new() }
    }

    fn reads(&mut self, a:&mut Assembler, pair:&MicroPair) {
        self.issue += 1;
        let mut latest = 0;
        let mut incoming = false;
        let mut pending = None;
        for lane in pair.read_lanes() {
            let bit = 1u128 << lane;
            if self.observed & bit != 0 { continue; }
            self.observed |= bit;
            let writer = self.writer[lane as usize];
            if writer == 0 {
                // All incoming lanes were issued before this block.
                // With a four-cycle latency only the first three pairs
                // can still be waiting for an external producer.
                if self.issue < 4 && !self.ready { incoming = true; Self::wait(a,lane); }
            } else if writer > latest && self.issue - writer < 4 {
                // Both pipes publish at issue+4. Waiting for the newest
                // producer covers all earlier producers in this block.
                latest = writer;
                pending = Some(lane);
            }
        }
        if let Some(schedule) = &mut self.schedule
            && let Some(delay) = schedule.issue(self.issue, incoming, latest)
        {
            if delay != 0 { dynasm!(a; add r9,delay as i32); }
        } else if let Some(lane) = pending {
            self.waited.push((latest, lane));
            Self::wait(a,lane);
        }
    }

    /// Operand stalls of the next pair, ahead of [`emit`]: its store is
    /// made (and its clock taken) at the issue.
    pub fn stall(&mut self, a:&mut Assembler, pair:&MicroPair) {
        self.reads(a,pair);
        self.stalled=true;
    }

    fn wait(a:&mut Assembler,lane:u8) {
        let at=(Vu::READY_OFFSET+8*lane as usize) as i32;
        dynasm!(a; mov rcx,[rbx+at]; cmp rcx,r9; cmova r9,rcx);
    }
}

// None denotes ACC. R8 is the cycle at which the written lanes become readable.
fn store(deps:&mut Dependencies,a:&mut Assembler,target:Option<u8>,mask:u8,src:u8) {
    if target==Some(0) || mask==0 { return; }
    let dst=target.map_or(ACC,vf);
    if mask==15 { dynasm!(a; movdqu [rbx+dst],Rx(src)); }
    // Always store the whole register: the next reader usually loads all
    // four lanes, and the processor cannot forward a one-lane store to that
    // load (it waits until the store has reached the cache).
    let merge = mask!=15 && std::is_x86_feature_detected!("sse4.1");
    if merge {
        let lanes=(mask.reverse_bits()>>4) as i8;
        if std::is_x86_feature_detected!("avx2") {
            // Take inactive lanes from the old register in memory.
            let old = encode::Rm::M { base: 3, index: None, disp: dst }; // RBX
            encode::put(a, encode::BLEND_D, 4, src, old, encode::imm(lanes as u8 ^ 15));
            dynasm!(a; vmovdqu [rbx+dst],xmm4);
        } else {
            dynasm!(a; movdqu xmm4,[rbx+dst]; blendps xmm4,Rx(src),lanes; movdqu [rbx+dst],xmm4);
        }
    }
    if target.is_none() && deps.plan.is_some() {
        deps.acc_held = mask==15 || merge;
        if deps.acc_held { dynasm!(a; movaps xmm8,Rx(if merge {4} else {src})); }
    }
    // Full-register writes publish the same ready clock in every
    // lane. Two packed stores replace four scalar stores. XMM4 is
    // already the lane merge scratch and never carries an operand.
    // Fast translations publish ready clocks only where they can be read.
    let publish = |deps: &Dependencies, lane: usize| deps.plan.as_ref().is_none_or(|p| p.publish(deps.issue, lane));
    if let Some(r) = target && deps.plan.is_some()
        && (0..4).any(|l| mask & (8 >> l) != 0 && publish(deps, 4 * r as usize + l))
    {
        dynasm!(a; lea r8,[r9+4]);
    }
    if mask == 15 && let Some(r) = target {
        let at = Vu::READY_OFFSET as i32 + 32 * r as i32;
        if (0..4).any(|l| publish(deps, 4 * r as usize + l)) {
            dynasm!(a; movq xmm4,r8; punpcklqdq xmm4,xmm4
                ; movdqu [rbx+at],xmm4; movdqu [rbx+at+16],xmm4);
        }
        deps.writer[4*r as usize..4*r as usize+4].fill(deps.issue);
        deps.observed &= !(15u128 << (4*r));
        return;
    }
    for lane in 0..4 {
        if mask & (8>>lane)==0 {continue;}
        if mask!=15 && !merge {
            let at=dst+lane*4;
            dynasm!(a; pshufd xmm4,Rx(src),lane as i8; movd [rbx+at],xmm4);
        }
        if let Some(r)=target {
            let index = 4*r as usize + lane as usize;
            let stored = publish(deps, index);
            deps.writer[index] = deps.issue;
            deps.observed &= !(1u128 << index);
            if stored {
                let at=Vu::READY_OFFSET as i32+32*r as i32+8*lane;
                dynasm!(a; mov [rbx+at],r8);
            }
        }
    }
}

// VU0 addresses wrap locally except for the VU1 register window.
// Exit before issuing either pipe so delayed control and lane dependencies
// are consumed exactly once by the ordinary device-aware pair handler.
pub(super) fn guard_zero(a:&mut Assembler,pair:&MicroPair,pc:i32) {
    let (base,disp)=match pair.pipes().1 {
        Lower::Lq{is,imm,..}|Lower::Ilw{is,imm,..}|Lower::Isw{is,imm,..} => (is,imm as i32),
        Lower::Sq{it,imm,..} => (it,imm as i32),
        Lower::Lqi{is,..}|Lower::Ilwr{is,..}|Lower::Iswr{is,..} => (is,0),
        Lower::Sqi{it,..} => (it,0),
        Lower::Lqd{is,..} => (is,-i32::from(is!=0)),
        Lower::Sqd{it,..} => (it,-i32::from(it!=0)),
        _ => return,
    };
    dynasm!(a; movzx eax,WORD [rbx+vi(base)]; add eax,disp
        ; and eax,0x7c0; cmp eax,0x400; jne >local
        ; mov DWORD [rbx+PC],pc; or r14d,i32::MIN; jmp >done; local:);
}

pub(super) fn emit(deps:&mut Dependencies,a:&mut Assembler,pair:&MicroPair,backend:MathBackend,exits:&mut Exits,n:usize,data_mask:i32) {
    let simd = backend != MathBackend::Scalar;
    let wide = backend == MathBackend::Avx512;
    let (up,lo,uw,lw)=pair.pipes();
    let wait=match lo {
        Lower::Efu{..} if data_mask==255=>0,
        Lower::Div{..}|Lower::Sqrt{..}|Lower::Rsqrt{..}|Lower::Waitq=>1,
        Lower::Waitp=>2,
        Lower::Efu{..}=>3,
        _=>0,
    };
    let flags_due=matches!(lo,Lower::Fc{..}|Lower::Fcget{..}|Lower::Fm{..}
        |Lower::Fs{..}|Lower::Fsset{..});
    if !std::mem::take(&mut deps.stalled) { deps.reads(a,pair); }
    // FCGET and FMAND / FMEQ / FMOR read the newest flags landed by the
    // issue clock straight from the issue log when it holds them; the
    // helper (which also lands Q, so not with a Q operand) otherwise.
    let inline_read = !matches!(up,Upper::Arith{src:Src::Q,..})
        && matches!(lo,Lower::Fcget{it}|Lower::Fm{it,..} if it!=0);
    // Clip flag reads and FCSET on VU1 work on the clip history.
    let clips = data_mask==1023 && matches!(lo,Lower::Fc{..}|Lower::Fcget{..});
    let silent = simd && deps.plan.as_ref().is_some_and(|p| p.silent[deps.issue as usize - 1]);
    // A Q/P interlock can insert a variable gap before this pair.
    // A possible helper call consumes the log on at least one path.
    let mut direct = None;
    if let Some(schedule) = &mut deps.schedule {
        if wait != 0 { schedule.exact_from = deps.issue; }
        if inline_read {
            direct = schedule.landed(deps.issue, matches!(lo, Lower::Fcget{..}));
        }
        if flags_due && direct.is_none() { schedule.count = 0; }
        match up {
            _ if silent => {}
            Upper::Clip{..} => schedule.record(deps.issue, true),
            Upper::Arith{op,..} if op.flags() => schedule.record(deps.issue, false),
            Upper::Opmula{..} | Upper::Opmsub{..} => schedule.record(deps.issue, false),
            _ => {}
        }
    }
    #[cfg(feature="vu-fmac")]
    super::census::flags(a,lo,false);
    if let Some(offsets) = direct {
        direct_flags(a,lo,offsets);
    } else if clips {
        clip_flags(a,lo,!matches!(up,Upper::Arith{src:Src::Q,..}),exits.mode == FpMode::Swift);
    } else if flags_due {
        let done=a.new_dynamic_label();
        if inline_read {
            let fallback=a.new_dynamic_label();
            logged_flags(a,lo,fallback,exits.mode == FpMode::Swift);
            dynasm!(a; jmp =>done; =>fallback);
        }
        // The helper receives the post-stall issue time in R9. Combining
        // retirement with observation avoids a second pipeline walk.
        let target=observe_flags as *const () as i64;
        if data_mask==1023 { land_sticky(a); }
        dynasm!(a; mov rcx,rbx; lea rdx,[rsp+48]; mov r8,r12; mov rax,QWORD target
            ; call rax; xor r12d,r12d; mov r13,[rbx+CLOCK]; mov r9,r13);
        if exits.mode == FpMode::Swift { keep_log(a); }
        if inline_read { flags(a,lo); }
        dynasm!(a; =>done);
    } else if wait>=2 || matches!(lo,Lower::Mfp{..}) {
        // P consumers (EFU, WAITP, MFP): the helper lands P and Q.
        let sync=sync as *const () as i64;
        dynasm!(a; mov rcx,rbx; mov rdx,r9; mov r8d,wait; mov rax,QWORD sync
            ; call rax; mov r9,rax);
    } else if wait!=0 || matches!(up,Upper::Arith{src:Src::Q,..}) {
        // Q consumers only: DIV / SQRT / RSQRT / WAITQ wait for the result
        // in flight, a Q operand reads it once landed. P stays queued for
        // its own consumers (above) and the block-end commit.
        land_q(a,wait!=0);
    }
    let immediate_add = matches!(up, Upper::Arith { op: Fmac::Add, src: Src::I, .. });
    let guarded=matches!(up,Upper::Arith{op,..} if op.flags())
        && (!immediate_add || backend == MathBackend::Avx2)
        || matches!(up,Upper::Opmula{..}|Upper::Opmsub{..});
    let slow = (guarded && simd).then(|| a.new_dynamic_label());
    // Each VU1 chain has five counter words after the swift slots. Preserve
    // flags and the scratch register. VU0 macro callers use a different frame.
    #[cfg(feature = "observe")]
    if data_mask == 1023 {
        let count = [guarded, matches!(up,Upper::Itof{..}),
            matches!(lo,Lower::Div{..}|Lower::Sqrt{..}|Lower::Rsqrt{..}),
            flags_due, matches!(lo,Lower::Xgkick{..})];
        for (i, yes) in count.into_iter().enumerate() {
            if yes {
                let slot = (8 * (2 * super::BAILS + 2 + i)) as i32;
                dynasm!(a; pushfq; push rax; mov rax,[rsp+16+super::swift::TABLE]
                    ; inc QWORD [rax+slot]; pop rax; popfq);
            }
        }
    }
    let (target,mask)=match up {
        Upper::Invalid(_)=>(Some(0),0),
        Upper::Itof{ft,dest,..} if !simd=>{
            exact(a,pair,Flags::None);
            (Some(ft),dest)
        }
        Upper::Nop=>(Some(0),0),
        Upper::Abs{dest,fs,ft}=>{
            dynasm!(a; movdqu xmm0,[rbx+vf(fs)]; pand xmm0,[>magnitude]);
            (Some(ft),dest)
        }
        Upper::Itof{n,dest,ft,fs}=>{
            // VCVTDQ2PS with truncation, followed by an exact
            // power-of-two scale (all nonzero results remain normal).
            dynasm!(a; movdqu xmm0,[rbx+vf(fs)]);
            if wide {
                a.extend([0x62u8,0xf1,0x7c,0x78,0x5b,0xc0]);
                dynasm!(a; vzeroupper);
            } else {
                dynasm!(a; vcvtdq2ps xmm0,xmm0);
            }
            if n!=0 {
                let scale=(127-n as i32)<<23;
                dynasm!(a; mov eax,scale; movd xmm1,eax; pshufd xmm1,xmm1,0; mulps xmm0,xmm1);
            }
            (Some(ft),dest)
        }
        Upper::Ftoi{n,dest,ft,fs}=>{
            // Clamp using raw magnitude before converting. This includes
            // exponent 255, which on the VU is a finite number.
            let limit=((158-n as i32)<<23)-1;
            let scale=(127+n as i32)<<23;
            dynasm!(a; movdqu xmm0,[rbx+vf(fs)]; movdqa xmm2,xmm0
                ; psrad xmm2,31; pxor xmm2,[>magnitude]
                ; movdqa xmm3,xmm0; pand xmm3,[>magnitude]
                ; mov eax,limit; movd xmm1,eax; pshufd xmm1,xmm1,0
                ; pcmpgtd xmm3,xmm1; pand xmm2,xmm3; pandn xmm3,xmm0
                ; mov eax,scale; movd xmm1,eax; pshufd xmm1,xmm1,0
                ; mulps xmm3,xmm1; cvttps2dq xmm0,xmm3; por xmm0,xmm2);
            (Some(ft),dest)
        }
        Upper::Clip{fs,ft}=>{
            // Comparing against at least the largest subnormal folds both
            // signs of every VU denormal into zero.
            dynasm!(a; movdqu xmm0,[rbx+vf(fs)]; mov eax,[rbx+vf(ft)+12]
                ; and eax,i32::MAX; mov ecx,0x7fffff; cmp eax,ecx; cmovb eax,ecx
                ; movd xmm1,eax; pshufd xmm1,xmm1,0; movdqa xmm2,xmm0
                ; pand xmm0,[>magnitude]; pcmpgtd xmm0,xmm1; psrad xmm2,31
                ; movdqa xmm1,xmm0; pand xmm1,xmm2; pandn xmm2,xmm0
                ; punpckldq xmm2,xmm1; movmskps eax,xmm2
                ; movmskps edx,xmm0; and edx,4; movmskps ecx,xmm1
                ; and ecx,4; add edx,ecx; shl edx,2; or eax,edx; or eax,256
                ; mov [rsp+r12+48],r9d; mov [rsp+r12+52],eax; add r12,8);
            if data_mask==1023 {
                dynasm!(a; mov rcx,[rbx+CLIP_JUDGED]; and eax,63; shl rcx,6; or rcx,rax; mov [rbx+CLIP_JUDGED],rcx
                    ; movdqu xmm0,[rbx+CLIP_ISSUED]; pslldq xmm0,4; movd xmm1,r9d; por xmm0,xmm1
                    ; movdqu [rbx+CLIP_ISSUED],xmm0);
            }
            if exits.mode == FpMode::Swift { keep_log(a); }
            (Some(0),0)
        }
        Upper::Arith{op:Fmac::Add,src:Src::I,acc,dest,fd,..} if backend != MathBackend::Avx2 =>{
            exact(a,pair,Flags::Record);
            ((!acc).then_some(fd),dest)
        }
        Upper::Arith{op,src,acc,dest,fd,fs,ft}=>{
            dynasm!(a; movdqu xmm0,[rbx+vf(fs)]);
            match src {
                Src::Q if simd=>dynasm!(a; vbroadcastss xmm1,[rbx+offset_of!(Vu,q) as i32]),
                Src::I if simd=>dynasm!(a; vbroadcastss xmm1,[rbx+I]),
                Src::Bc(c) if simd=>dynasm!(a; vbroadcastss xmm1,[rbx+vf(ft)+4*c as i32]),
                Src::Q=>dynasm!(a; movd xmm1,[rbx+offset_of!(Vu,q) as i32]; pshufd xmm1,xmm1,0),
                Src::I=>dynasm!(a; movd xmm1,[rbx+I]; pshufd xmm1,xmm1,0),
                Src::Bc(c)=>dynasm!(a; movdqu xmm1,[rbx+vf(ft)]; pshufd xmm1,xmm1,(c*85) as i8),
                _=>dynasm!(a; movdqu xmm1,[rbx+vf(ft)]),
            }
            if simd || !op.flags() {math(deps,a,up,slow,exits,silent,backend);}
            ((!acc).then_some(fd),dest)
        }
        Upper::Opmula{fs,ft}|Upper::Opmsub{fs,ft,..}=>{
            dynasm!(a; movdqu xmm0,[rbx+vf(fs)]; movdqu xmm1,[rbx+vf(ft)]
                ; pshufd xmm0,xmm0,9; pshufd xmm1,xmm1,18);
            if simd { math(deps,a,up,slow,exits,silent,backend); }
            if let Upper::Opmsub{fd,..}=up { (Some(fd),14) } else { (None,14) }
        }
    };
    if let Some(slow)=slow {
        let resume=a.new_dynamic_label();
        let acc=deps.plan.is_some()
            && matches!(up,Upper::Arith{acc:true,..}|Upper::Opmula{..});
        exits.arithmetic.push((slow,resume,n,silent,acc));
        dynasm!(a; =>resume);
    } else if guarded {
        exact(a,pair,Flags::Record);
    }
    if deps.plan.is_none() { dynasm!(a; lea r8,[r9+4]); }
    // Both pipes read old registers. Commit the upper last on lane collisions.
    match lo {
        Lower::Lq{dest,ft,is,..}|Lower::Lqi{dest,ft,is}|Lower::Lqd{dest,ft,is}=>{
            let base=offset_of!(Vu,vi) as i32+is as i32*2;
            let (disp,step)=match lo {
                Lower::Lq{imm,..}=>(imm as i32,0i16),
                Lower::Lqd{..} if is!=0=>(-1,-1),
                _=>(0,1),
            };
            dynasm!(a; movzx eax,WORD [rbx+base]; add eax,disp; and eax,data_mask);
            if deps.touch { touch(a,false); }
            dynasm!(a; shl eax,4; add rax,[rsp+32]; movdqu xmm1,[rax]);
            if is != 0 && step == 1 {
                // Consecutive increments of one VI forward to address
                // generation but keep the earlier branch operand.
                let reg = offset_of!(Vu,lqi_reg) as i32;
                let clock = offset_of!(Vu,lqi_clock) as i32;
                let old = offset_of!(Vu,lqi_base) as i32;
                dynasm!(a; cmp r9,[rbx+clock]; jne >capture_vi
                    ; cmp BYTE [rbx+reg],is as i8; je >extend_vi
                    ; capture_vi:; mov ax,[rbx+base]; mov [rbx+old],ax
                    ; mov BYTE [rbx+reg],is as i8
                    ; extend_vi:; lea rax,[r9+1]; mov [rbx+clock],rax);
            }
            if is!=0 && step!=0 {dynasm!(a; add WORD [rbx+base],step);}
            store(deps,a,Some(ft),dest,1);
        }
        Lower::Ilw{dest,it,is,..}|Lower::Ilwr{dest,it,is}|
        Lower::Isw{dest,it,is,..}|Lower::Iswr{dest,it,is}=>{
            let base=offset_of!(Vu,vi) as i32+is as i32*2;
            let reg=offset_of!(Vu,vi) as i32+it as i32*2;
            let disp=match lo {
                Lower::Ilw{imm,..}|Lower::Isw{imm,..}=>imm as i32,
                _=>0,
            };
            dynasm!(a; movzx eax,WORD [rbx+base]; add eax,disp; and eax,data_mask);
            if deps.touch { touch(a,matches!(lo,Lower::Isw{..}|Lower::Iswr{..})); }
            dynasm!(a; shl eax,4; add rax,[rsp+32]);
            if matches!(lo,Lower::Isw{..}|Lower::Iswr{..}) {
                dynasm!(a; movzx edx,WORD [rbx+reg]);
                for lane in 0..4 {
                    if dest&(8>>lane)!=0 {
                        let at=lane*4;
                        dynasm!(a; mov [rax+at],edx);
                    }
                }
            } else if it!=0 && dest!=0 {
                let at=(dest.leading_zeros() as i32-4)*4;
                dynasm!(a; mov dx,[rax+at]; mov [rbx+reg],dx);
            }
        }
        Lower::Mtir{it,fs,fsf} if it!=0=>{
            let reg=offset_of!(Vu,vi) as i32+it as i32*2;
            let at=vf(fs)+4*fsf as i32;
            dynasm!(a; mov dx,[rbx+at]; mov [rbx+reg],dx);
        }
        // A lower NOP decodes as MOVE with no lanes. Dependencies were
        // checked before either pipe, so discard writes to VF0 here too.
        Lower::Move{dest,ft,..}|Lower::Mr32{dest,ft,..}|Lower::Mfir{dest,ft,..}
            if ft==0 || dest==0=>{}
        Lower::Mfir{dest,ft,is}=>{
            let reg=offset_of!(Vu,vi) as i32+is as i32*2;
            dynasm!(a; movsx edx,WORD [rbx+reg]; movd xmm1,edx; pshufd xmm1,xmm1,0);
            store(deps,a,Some(ft),dest,1);
        }
        Lower::Move{dest,ft,fs}|Lower::Mr32{dest,ft,fs}=>{
            dynasm!(a; movdqu xmm1,[rbx+vf(fs)]);
            if matches!(lo,Lower::Mr32{..}) {dynasm!(a; pshufd xmm1,xmm1,0x39);}
            store(deps,a,Some(ft),dest,1);
        }
        Lower::Nop|Lower::Invalid(_)|Lower::Mtir{..}|Lower::Waitp|Lower::Waitq|
        Lower::Br{..}|Lower::Bal{..}|Lower::Jr{..}|Lower::Jalr{..}=>{}
        Lower::Efu{..}|Lower::Xgkick{..} if data_mask==255=>{}
        Lower::Div{fs,fsf,ft,ftf} if simd=>quotient(a,pair,wide,Some((fs,fsf)),(ft,ftf),exits.mode),
        Lower::Sqrt{ft,ftf} if simd=>quotient(a,pair,wide,None,(ft,ftf),exits.mode),
        Lower::Div{..}|Lower::Rsqrt{..}|Lower::Sqrt{..}|Lower::Efu{..}|Lower::Xgkick{..}=>{
            // These read old vector values. Preserve the upper result over
            // the device call, then commit both pipes at the same clock.
            let function=match lo {
                Lower::Div{..}=>division::<0> as *const (),
                Lower::Sqrt{..}=>division::<1> as *const (),
                Lower::Rsqrt{..}=>division::<2> as *const (),
                Lower::Efu{..}=>elementary as *const (),
                _=>kick as *const (),
            } as i64;
            device(a,pair,function,exits.mode);
        }
        Lower::Mfp{dest,ft}=>{
            dynasm!(a; movd xmm1,[rbx+offset_of!(Vu,p) as i32]; pshufd xmm1,xmm1,0);
            store(deps,a,Some(ft),dest,1);
        }
        Lower::Rnext{dest,ft}|Lower::Rget{dest,ft}=>{
            dynasm!(a; mov eax,[rbx+RANDOM]);
            if matches!(lo,Lower::Rnext{..}) {
                dynasm!(a; mov edx,eax; mov ecx,eax; shr edx,22; shr ecx,4; xor edx,ecx
                    ; and edx,1; shl eax,1; or eax,edx; and eax,0x7fffff
                    ; or eax,0x3f800000; mov [rbx+RANDOM],eax);
            }
            dynasm!(a; movd xmm1,eax; pshufd xmm1,xmm1,0);
            store(deps,a,Some(ft),dest,1);
        }
        Lower::Rinit{fs,fsf}|Lower::Rxor{fs,fsf}=>{
            let at=vf(fs)+4*fsf as i32;
            dynasm!(a; mov eax,[rbx+at]);
            if matches!(lo,Lower::Rxor{..}) {dynasm!(a; xor eax,[rbx+RANDOM]);}
            dynasm!(a; and eax,0x7fffff; or eax,0x3f800000; mov [rbx+RANDOM],eax);
        }
        Lower::Xtop{it}|Lower::Xitop{it}=>{
            let at=if matches!(lo,Lower::Xtop{..}) {offset_of!(Vu,top)} else {offset_of!(Vu,itop)} as i32;
            let bits=if data_mask==255 && matches!(lo,Lower::Xtop{..}) {0i16} else {data_mask as i16};
            if it!=0 {dynasm!(a; mov ax,[rbx+at]; and ax,bits; mov [rbx+vi(it)],ax);}
        }
        Lower::Fc{..}|Lower::Fcget{..}|Lower::Fs{..}|Lower::Fsset{..}|Lower::Fm{..}=>{
            if !inline_read && !clips { flags(a,lo); }
        }
        // Already emitted by the caller before entering the vector pipe.
        Lower::Sq{..}|Lower::Sqi{..}|Lower::Sqd{..}|Lower::Iaddiu{..}|
        Lower::Isubiu{..}|Lower::Iaddi{..}|Lower::Ialu{..}=>unreachable!(),
    }
    store(deps,a,target,mask,0);
    if uw&I_BIT!=0 {dynasm!(a; mov DWORD [rbx+I],lw as i32);}
    dynasm!(a; inc r9);
}

// A lower-pipe helper (DIV / SQRT / RSQRT, EFU, XGKICK): it reads old
// vector values. Preserve the upper result over the call, then commit
// both pipes at the same clock. Queued results are due from the issue
// clock, published here (the inline Q landing does not store it).
fn device(a:&mut Assembler,pair:&MicroPair,function:i64,mode:FpMode) {
    let ptr=pair as *const MicroPair as i64;
    dynasm!(a; mov [rbx+CLOCK],r9; mov [rsp+40],r9; movdqu [rsp+TEMP],xmm0; mov rcx,rbx
        ; mov rdx,QWORD ptr; mov r8,rsi; mov rax,QWORD function);
    mode.restore(a);
    dynasm!(a; call rax);
    mode.resume(a);
    dynasm!(a; movdqu xmm0,[rsp+TEMP]; mov r9,[rsp+40]; lea r8,[r9+4]);
}

// Lands the Q result in flight like `Vu::native_scalar_sync` (a Q
// consumer): `wait` (DIV / SQRT / RSQRT / WAITQ) first stalls the issue
// clock R9 until it is due. Landing copies the value to Q, replaces status
// bits 4 / 5 and ORs them into the sticky bits 10 / 11. Clobbers RAX, RCX,
// RDX only (the helper call it replaces clobbered every volatile register).
fn land_q(a:&mut Assembler,wait:bool) {
    let (live,due)=(Vu::Q_LIVE_OFFSET as i32,Vu::Q_DUE_OFFSET as i32);
    let (val,bits)=(Vu::Q_VAL_OFFSET as i32,Vu::Q_FLAGS_OFFSET as i32);
    let (q,status)=(offset_of!(Vu,q) as i32,offset_of!(Vu,status) as i32);
    let skip=a.new_dynamic_label();
    dynasm!(a; cmp WORD [rbx+live],0; je =>skip; mov rax,[rbx+due]; cmp rax,r9);
    if wait { dynasm!(a; cmova r9,rax); } else { dynasm!(a; ja =>skip); }
    dynasm!(a; mov eax,[rbx+val]; mov [rbx+q],eax
        ; movzx edx,WORD [rbx+bits]; mov ecx,edx; shl ecx,6; or ecx,edx
        ; movzx eax,WORD [rbx+status]; and eax,0xffcf; or eax,ecx; mov [rbx+status],ax
        ; mov WORD [rbx+live],0; =>skip);
}

// DIV (num / den) and SQRT (den) issued inline. With both operands IEEE
// normals (exponents 1..254) the VU truncates the exact quotient or root
// to 24 bits, which is the host operation with round toward zero (EVEX
// embedded rounding). Zero / denormal / exponent-255 operands and results
// that are zero, denormal or at the largest host magnitude (where the
// host's saturated overflow and the VU's exponent-255 numbers part) take
// the exact helper. The Q slot was emptied by the WAITQ-style stall.
fn quotient(a:&mut Assembler,pair:&MicroPair,wide:bool,num:Option<(u8,u8)>,den:(u8,u8),mode:FpMode) {
    use aruanps2_vu::{DIV_LATENCY,SQRT_LATENCY};
    let (live,due)=(Vu::Q_LIVE_OFFSET as i32,Vu::Q_DUE_OFFSET as i32);
    let (val,bits)=(Vu::Q_VAL_OFFSET as i32,Vu::Q_FLAGS_OFFSET as i32);
    let field=|(r,f):(u8,u8)| vf(r)+4*f as i32;
    let (slow,done)=(a.new_dynamic_label(),a.new_dynamic_label());
    dynasm!(a; mov edx,[rbx+field(den)]; mov ecx,edx; shr ecx,23; and ecx,255
        ; dec ecx; cmp ecx,253; ja =>slow);
    let latency=if let Some(num)=num {
        dynasm!(a; mov eax,[rbx+field(num)]; mov ecx,eax; shr ecx,23; and ecx,255
            ; dec ecx; cmp ecx,253; ja =>slow; movd xmm1,eax; movd xmm2,edx; xor r10d,r10d);
        if wide {
            a.extend([0x62u8,0xf1,0x76,0x78,0x5e,0xca]); // vdivss xmm1,xmm1,xmm2,{rz-sae}
        } else {
            dynasm!(a; vdivss xmm1,xmm1,xmm2);
        }
        DIV_LATENCY
    } else {
        // The root of the magnitude; a negative radicand raises I (bit 4).
        dynasm!(a; mov r10d,edx; shr r10d,31; shl r10d,4; and edx,0x7fff_ffff; movd xmm2,edx);
        if wide {
            a.extend([0x62u8,0xf1,0x76,0x78,0x51,0xca]); // vsqrtss xmm1,xmm1,xmm2,{rz-sae}
        } else {
            dynasm!(a; vsqrtss xmm1,xmm1,xmm2);
        }
        SQRT_LATENCY
    };
    let lat=latency as i32;
    dynasm!(a; vzeroupper; movd eax,xmm1; mov ecx,eax; and ecx,0x7fff_ffff
        ; cmp ecx,0x7f7f_ffff; je =>slow; shr ecx,23; dec ecx; cmp ecx,253; ja =>slow
        ; mov [rbx+val],eax; mov [rbx+bits],r10w; lea rax,[r9+lat]; mov [rbx+due],rax
        ; mov WORD [rbx+live],1; jmp =>done; =>slow);
    let function=if num.is_some() {division::<0> as *const ()} else {division::<1> as *const ()} as i64;
    device(a,pair,function,mode);
    dynasm!(a; =>done);
}

pub(super) const TEMP:i32=48+super::LOG_PAIRS as i32*8;
const RANDOM:i32=offset_of!(Vu,r) as i32;
pub(super) fn vi(reg:u8)->i32 {offset_of!(Vu,vi) as i32+2*reg as i32}

// All helper arguments are valid only during the call. The immutable
// decoded pair is owned by the block. The machine and host are exclusive.
unsafe extern "win64" fn observe_flags(v:&mut Vu,events:*mut [u32;2],bytes:usize,at:u64) {
    // SAFETY: the same bounded issue log as commit(), live for this call.
    let events=unsafe {judge(events,bytes/8);std::slice::from_raw_parts(events,bytes/8)};
    v.retire_packed(events,at);
}
/// `observe_flags` for a pair that uses the clip flags: also starts the clip
/// history over. FCSET passes its value above bit 32 of `bytes`, with bit 63.
unsafe extern "win64" fn observe_clips(v:&mut Vu,events:*mut [u32;2],bytes:u64,at:u64) {
    // SAFETY: as in `observe_flags`.
    unsafe { observe_flags(v,events,bytes as u32 as usize,at); }
    if bytes>>63!=0 { v.clip=(bytes>>32) as u32&0xff_ffff; }
    v.index_clips();
}
extern "win64" fn sync(v:&mut Vu,ready:u64,wait:u32)->u64 {v.native_scalar_sync(ready,wait)}
extern "win64" fn compute(v:&Vu,pair:&MicroPair,out:&mut [u32;4])->u32 {
    #[cfg(feature="observe")]
    if v.unit == 1 && !matches!(pair.pipes().0,Upper::Itof{..}) { crate::observe::VU.update(|[e,c]| [e+1,c]); }
    v.native_result(pair,out) as u32
}
/// `compute` for a silent operation: nothing reads the status register
/// before the operation has landed, so its sticky flags may go in now.
extern "win64" fn compute_sticky(v:&mut Vu,pair:&MicroPair,out:&mut [u32;4])->u32 {
    #[cfg(feature="observe")]
    if v.unit == 1 { crate::observe::VU.update(|[e,c]| [e+1,c]); }
    let mac=v.native_result(pair,out);
    v.stick(mac);
    0
}
#[derive(PartialEq)]
enum Flags { None, Record, Sticky }
fn exact(a:&mut Assembler,pair:&MicroPair,flags:Flags) {
    let ptr=pair as *const MicroPair as i64;
    let func=if flags==Flags::Sticky {compute_sticky as *const ()} else {compute as *const ()} as i64;
    dynasm!(a; mov [rsp+40],r9; mov rcx,rbx; mov rdx,QWORD ptr; lea r8,[rsp+TEMP]
        ; mov rax,QWORD func; call rax; movdqu xmm0,[rsp+TEMP]; mov r9,[rsp+40]);
    if flags==Flags::Record {
        dynasm!(a; or eax,65536; mov [rsp+r12+48],r9d; mov [rsp+r12+52],eax; add r12,8);
    }
}
extern "win64" fn division<const OP:u8>(v:&mut Vu,pair:&MicroPair) {
    use aruanps2_vu::{float,DIV_LATENCY,SQRT_LATENCY,RSQRT_LATENCY};
    let word=pair.pipes().3;
    let b=v.vf[((word>>16)&31) as usize][((word>>23)&3) as usize];
    let a=v.vf[((word>>11)&31) as usize][((word>>21)&3) as usize];
    match OP {
        0=>v.queue_division(float::div(a,b),DIV_LATENCY),
        1=>v.queue_division(float::sqrt(b),SQRT_LATENCY),
        _=>v.queue_division(float::rsqrt(a,b),RSQRT_LATENCY),
    }
}
extern "win64" fn elementary(v:&mut Vu,pair:&MicroPair) {
    if let Lower::Efu{op,fs,fsf}=pair.pipes().1 { v.queue_efu(op,fs,fsf); }
}
extern "win64" fn kick(v:&mut Vu,pair:&MicroPair) {
    if let Lower::Xgkick{is}=pair.pipes().1 {
        v.queue_kick(v.vi[is as usize]);
    }
}

/// With VU1 on its own thread: the clock of this access goes to the
/// quadword's read (or written) slot. EAX holds the quadword index.
pub(super) fn touch(a:&mut Assembler,write:bool) {
    let at=Vu::TOUCH_OFFSET as i32;
    let slot=if write {std::mem::offset_of!(aruanps2_vu::Touch,written)} else {std::mem::offset_of!(aruanps2_vu::Touch,read)} as i32;
    dynasm!(a; mov rcx,[rbx+at]; mov [rcx+rax*8+slot],r9);
}

// Both the producer type and its distance from the cursor are fixed.
// The exact arithmetic exit writes one full MAC record in the same slot.
fn direct_flags(a:&mut Assembler,lo:Lower,offsets:[i32;2]) {
    let [recent,older] = offsets.map(|offset| 52 + offset);
    dynasm!(a; mov eax,[rsp+r12+recent]);
    match lo {
        Lower::Fm{..} => {
            let ready=a.new_dynamic_label();
            dynasm!(a; bt eax,16; jc =>ready
                ; lea rdx,[>reversed]; movzx eax,BYTE [rdx+rax]; =>ready);
            // The high marker bit is outside the 16-bit VI operand.
            apply_mac(a,lo);
        }
        Lower::Fcget{it} => {
            dynasm!(a; mov edx,[rsp+r12+older]; and eax,63; and edx,63
                ; shl edx,6; or eax,edx; mov [rbx+vi(it)],ax);
        }
        _ => unreachable!(),
    }
}

/// FCAND / FCEQ / FCOR / FCGET from the clip history when it is known
/// (`inline`: the pair needs nothing else landed), else through the helper.
/// FCSET always goes through it: the judgements before it have to land.
fn clip_flags(a:&mut Assembler,lo:Lower,inline:bool,modal:bool) {
    use aruanps2_vu::decode::FcOp;
    let set=if let Lower::Fc{op:FcOp::Set,imm}=lo {Some(imm)} else {None};
    let (helper,read)=(a.new_dynamic_label(),a.new_dynamic_label());
    if inline && set.is_none() {
        // Ages in cycles; a judgement younger than four has not landed.
        dynasm!(a; cmp DWORD [rbx+CLIP_KNOWN],0; je =>helper
            ; movd xmm0,r9d; pshufd xmm0,xmm0,0; psubd xmm0,[rbx+CLIP_ISSUED]
            ; mov ecx,4; movd xmm1,ecx; pshufd xmm1,xmm1,0; pcmpgtd xmm1,xmm0
            ; movmskps ecx,xmm1; popcnt ecx,ecx; lea ecx,[rcx+rcx*2]; add ecx,ecx
            ; mov rax,[rbx+CLIP_JUDGED]; shr rax,cl; and eax,0xffffff; jmp =>read; =>helper);
    }
    let arg=set.map_or(0,|imm| 1<<63|(imm as u64&0xff_ffff)<<32) as i64;
    dynasm!(a; mov rcx,rbx; lea rdx,[rsp+48]; mov r8,QWORD arg; or r8,r12
        ; mov rax,QWORD observe_clips as *const () as i64; call rax
        ; xor r12d,r12d; mov r13,[rbx+CLOCK]; mov r9,r13);
    if modal { keep_log(a); }
    dynasm!(a; mov eax,[rbx+offset_of!(Vu,clip) as i32]; and eax,0xffffff; =>read);
    match lo {
        Lower::Fcget{it} if it!=0=>dynasm!(a; and eax,4095; mov [rbx+vi(it)],ax),
        Lower::Fc{op,imm} if op!=FcOp::Set=>{
            let value=imm as i32;
            match op {
                FcOp::Eq=>dynasm!(a; cmp eax,value; sete al),
                FcOp::And=>dynasm!(a; test eax,value; setne al),
                _=>dynasm!(a; or eax,value; cmp eax,0xffffff; sete al),
            }
            dynasm!(a; movzx eax,al; mov [rbx+vi(1)],ax);
        }
        _=>{}
    }
}

fn apply_mac(a:&mut Assembler,lo:Lower) {
    use aruanps2_vu::decode::FlOp;
    let Lower::Fm{it,is,op,..} = lo else { unreachable!() };
    match op {
        FlOp::Eq=>dynasm!(a; cmp ax,[rbx+vi(is)]; sete al; movzx eax,al),
        FlOp::And=>dynasm!(a; and ax,[rbx+vi(is)]),
        FlOp::Or=>dynasm!(a; or ax,[rbx+vi(is)]),
    }
    dynasm!(a; mov [rbx+vi(it)],ax);
}

// Issue log records: [rsp+48+i] low clock, [rsp+52+i] masks. A record
// has landed when issue + 4 <= R9; records are in issue order. MAC records
// are plain sign / zero masks (< 256) or full MAC values (bit 16); CLIP
// records have bit 8 without bit 16 (unsigned age spans a clock wrap).
// Jumps to `fallback` when the log does
// not hold the answer (it lies in the queue or the registers).
fn logged_flags(a:&mut Assembler,lo:Lower,fallback:Label,modal:bool) {
    let (top,found)=(a.new_dynamic_label(),a.new_dynamic_label());
    dynasm!(a; mov rcx,r12);
    match lo {
        Lower::Fm{..}=>{
            let exact=a.new_dynamic_label();
            dynasm!(a; =>top; test rcx,rcx; jz =>fallback; sub rcx,8
                ; mov r10d,r9d; sub r10d,[rsp+rcx+48]; cmp r10d,4; jb =>top
                ; mov eax,[rsp+rcx+52]; bt eax,16; jc =>exact);
            let plain=a.new_dynamic_label();
            if modal {
                let ordinary=a.new_dynamic_label();
                // A swift block's: see `RESULT`.
                dynasm!(a; bt eax,17; jnc =>ordinary
                    ; movups xmm0,[rsp+rcx*2+super::swift::RESULTS]; movdqa xmm1,xmm0; paddd xmm1,xmm1
                    ; pxor xmm2,xmm2; pcmpeqd xmm1,xmm2; movmskps edx,xmm0; movmskps r10d,xmm1
                    ; shl r10d,4; or edx,r10d; and eax,15; imul eax,eax,17; and eax,edx; jmp =>plain
                    ; =>ordinary);
            }
            dynasm!(a; cmp eax,256; jae =>top; =>plain
                ; lea rdx,[>reversed]; movzx eax,BYTE [rdx+rax]; jmp =>found
                ; =>exact; =>found);
            apply_mac(a,lo);
        }
        Lower::Fcget{it}=>{
            // The two newest landed judgements, newest in bits 5-0.
            let second=a.new_dynamic_label();
            dynasm!(a; xor r11d,r11d
                ; =>top; test rcx,rcx; jz =>fallback; sub rcx,8
                ; mov r10d,r9d; sub r10d,[rsp+rcx+48]; cmp r10d,4; jb =>top
                ; mov eax,[rsp+rcx+52]; mov edx,eax; and edx,0x10100; cmp edx,0x100; jne =>top
                ; and eax,63; test r11d,r11d; jnz =>second
                ; lea r11d,[rax+64]; jmp =>top
                ; =>second; shl eax,6; and r11d,63; or eax,r11d; =>found
                ; mov [rbx+vi(it)],ax);
        }
        _=>unreachable!(),
    }
}

fn flags(a:&mut Assembler,lo:Lower) {
    use aruanps2_vu::decode::{FlOp,FcOp};
    let clip=offset_of!(Vu,clip) as i32;
    let status=offset_of!(Vu,status) as i32;
    let mac=offset_of!(Vu,mac) as i32;
    match lo {
        Lower::Fc{op,imm}=>{
            let value=imm as i32;
            dynasm!(a; mov eax,[rbx+clip]; and eax,0xffffff);
            match op {
                FcOp::Set=>{dynasm!(a; mov DWORD [rbx+clip],value);return;}
                FcOp::Eq=>dynasm!(a; cmp eax,value; sete al),
                FcOp::And=>dynasm!(a; test eax,value; setne al),
                FcOp::Or=>dynasm!(a; or eax,value; cmp eax,0xffffff; sete al),
            }
            dynasm!(a; movzx eax,al; mov [rbx+vi(1)],ax);
        }
        Lower::Fcget{it} if it!=0=>dynasm!(a; mov ax,[rbx+clip]; and ax,4095; mov [rbx+vi(it)],ax),
        Lower::Fsset{imm}=>dynasm!(a; and WORD [rbx+status],63; or WORD [rbx+status],(imm&0xfc0) as i16),
        Lower::Fs{it,op,..}|Lower::Fm{it,op,..} if it!=0=>{
            if let Lower::Fs{imm,..}=lo {
                dynasm!(a; movzx eax,WORD [rbx+status]; and eax,4095; mov edx,imm as i32);
            } else if let Lower::Fm{is,..}=lo {
                dynasm!(a; movzx eax,WORD [rbx+mac]; movzx edx,WORD [rbx+vi(is)]);
            }
            match op {
                FlOp::Eq=>dynasm!(a; cmp eax,edx; sete al; movzx eax,al),
                FlOp::And=>dynasm!(a; and eax,edx),
                FlOp::Or=>dynasm!(a; or eax,edx),
            }
            dynasm!(a; mov [rbx+vi(it)],ax);
        }
        _=>{}
    }
}

/// Pairs whose start clock the host needs: XGKICK, and a D / T break.
pub(super) fn stamped(pair:&MicroPair)->bool {
    let (_,lo,uw,_)=pair.pipes();
    matches!(lo,Lower::Xgkick{..}) || uw&(D_BIT|T_BIT)!=0
}

pub(super) fn delayed(pair:&MicroPair)->bool {
    let (_,lo,uw,_)=pair.pipes();
    uw&E_BIT!=0 || matches!(lo,Lower::Br{..}|Lower::Bal{..}|Lower::Jr{..}|Lower::Jalr{..})
}

// R14D carries the next branch target (bit 12 valid), end delay (bit
// 13), and stop code in the high half. Consume old delays before making
// new ones, including branches in a delay slot and a budget split.
pub(super) fn control(a:&mut Assembler,pair:&MicroPair,next:i32,pc_mask:i32,delay:bool,last:bool,exits:&mut Exits,fast:bool,may_follow_lqi:bool) {
    use aruanps2_vu::decode::Cond;
    let (_,lo,uw,_)=pair.pipes();
    let defer = !last && !delay && uw&(D_BIT|T_BIT)==0;
    if uw&M_BIT!=0 {dynasm!(a; mov BYTE [rbx+offset_of!(Vu,m_sync) as i32],1);}
    if delay {
        dynasm!(a; mov ecx,r14d; xor r14d,r14d; mov eax,next; test ecx,4096
            ; cmovnz eax,ecx; and eax,pc_mask; mov [rbx+PC],eax
            ; test ecx,8192; jz >active; mov r14d,65536; jmp >done; active:);
    } else if !defer {
        dynasm!(a; mov DWORD [rbx+PC],next);
    }
    let link=((next+1)&pc_mask) as i16;
    match lo {
        Lower::Br{cond,it,is,imm}=>{
            let target=4096|((next+imm as i32)&pc_mask);
            dynasm!(a; mov ax,[rbx+vi(is)]; mov cx,[rbx+vi(it)]);
            if may_follow_lqi && !matches!(cond, Cond::Always) {
                let reg = offset_of!(Vu,lqi_reg) as i32;
                let clock = offset_of!(Vu,lqi_clock) as i32;
                let old = offset_of!(Vu,lqi_base) as i32;
                // emit() already advanced the issue clock.
                dynasm!(a; lea rdx,[r9-1]; cmp rdx,[rbx+clock]; jne >ready_vi);
                if is != 0 { dynasm!(a; cmp BYTE [rbx+reg],is as i8; cmove ax,[rbx+old]); }
                if it != 0 { dynasm!(a; cmp BYTE [rbx+reg],it as i8; cmove cx,[rbx+old]); }
                dynasm!(a; ready_vi:);
            }
            dynasm!(a; mov edx,target);
            match cond {
                Cond::Always=>dynasm!(a; mov r14d,edx),
                Cond::Eq=>dynasm!(a; cmp ax,cx; cmove r14d,edx),
                Cond::Ne=>dynasm!(a; cmp ax,cx; cmovne r14d,edx),
                Cond::Ltz=>dynasm!(a; test ax,ax; cmovl r14d,edx),
                Cond::Gtz=>dynasm!(a; test ax,ax; cmovg r14d,edx),
                Cond::Lez=>dynasm!(a; test ax,ax; cmovle r14d,edx),
                Cond::Gez=>dynasm!(a; test ax,ax; cmovge r14d,edx),
            }
        }
        Lower::Bal{it,imm}=>{
            let target=4096|((next+imm as i32)&pc_mask);
            dynasm!(a; mov r14d,target);
            if it!=0 {dynasm!(a; mov WORD [rbx+vi(it)],link);}
        }
        Lower::Jr{is}|Lower::Jalr{is,..}=>{
            dynasm!(a; movzx r14d,WORD [rbx+vi(is)]; and r14d,pc_mask; or r14d,4096);
            if let Lower::Jalr{it,..}=lo && it!=0 {dynasm!(a; mov WORD [rbx+vi(it)],link);}
        }
        _=>{}
    }
    if uw&E_BIT!=0 {dynasm!(a; or r14d,8192);}
    for (flag,offset,code) in [(D_BIT,offset_of!(Vu,de),2),(T_BIT,offset_of!(Vu,te),3)] {
        if uw&flag!=0 {
            dynasm!(a; cmp BYTE [rbx+offset as i32],0; je >disabled
                ; or r14d,code<<16; jmp >done; disabled:);
        }
    }
    if delay {dynasm!(a; cmp DWORD [rbx+PC],next; jne >done);}
    if fast {
        // The block fits in the budget: it runs to an exit.
    } else if defer {
        let exit=a.new_dynamic_label();
        exits.budgets.push((exit,next));
        dynasm!(a; cmp r9,rdi; jae =>exit);
    } else if !last {
        dynasm!(a; cmp r9,rdi; jae >done);
    }
}
