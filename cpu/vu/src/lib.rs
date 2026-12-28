//! PlayStation 2 vector units VU0 / VU1, written from the VU User's
//! Manual (and the EE User's Manual for the COP2 / VIF side).
//!
//! One [`Vu`] type serves both units (`unit` 0 or 1): micro mode runs
//! 64-bit instruction pairs from the unit's micro memory with the
//! documented pipeline (FMAC latency 4 with data-hazard stalls, the FDIV
//! Q pipeline, the EFU P pipeline, delayed flag visibility, branch delay
//! slots, the I / E / M / D / T bits); macro mode ([`Vu::macro_op`])
//! executes VU0's COP2 instructions as the EE fetches them.
//!
//! Timing model: every unit keeps its own clock [`Vu::cycle`]. A pair
//! issues when all its sources are ready (one pair per cycle otherwise);
//! a VF write issued at cycle t is readable from cycle t + 4, a Q result
//! from t + 7 / 13, a P result from t + the EFU latency, MAC / status /
//! clip results from t + 4. Reads of Q, P and the flags never stall: they
//! see the value of the last operation that has completed. WAITQ / WAITP
//! and a new FDIV / EFU operation stall until the previous one is done
//! (EFU: until one cycle before, its throughput). See the `assumption`
//! comments and constants for everything the manual leaves open.

pub mod decode;
mod disasm;
pub mod efu;
pub mod float;

pub use decode::{Lower, Upper, decode_lower, decode_upper};

/// Macro instructions that cannot start microcode or touch VU1 memory.
pub enum Macro {
    Upper(Upper),
    Lower(Lower),
}

pub fn decode_macro(raw: u32) -> Option<Macro> {
    if raw >> 25 != 0x25 { return None; }
    let low = raw & 0x01ff_ffff;
    let code = if raw & 63 >= 60 {
        64 + ((raw >> 6) & 31) * 4 + (raw & 3)
    } else { raw & 63 };
    match code {
        0..=47 | 64..=111 => Some(Macro::Upper(decode_upper(low))),
        48..=50 | 52..=53 | 112..=113 | 120..=125 | 128..=131 =>
            Some(Macro::Lower(decode::decode_lower_reg(low))),
        _ => None,
    }
}
pub use disasm::{disasm_lower, disasm_pair, disasm_upper};

use aruan_snap::{Reader, Writer};
use decode::{Cond, FcOp, FlOp, Fmac, IOp, Src, fbit};
use float::FRes;

/// FMAC (and lower-pipe VF write) latency.
pub const FMAC_LATENCY: u64 = 4;
/// Latency after which MAC / status / clipping results become visible.
pub const FLAG_LATENCY: u64 = 4;
pub const DIV_LATENCY: u64 = 7;
pub const SQRT_LATENCY: u64 = 7;
pub const RSQRT_LATENCY: u64 = 13;

/// Upper-word control bits.
pub const I_BIT: u32 = 1 << 31;
pub const E_BIT: u32 = 1 << 30;
pub const M_BIT: u32 = 1 << 29;
pub const D_BIT: u32 = 1 << 28;
pub const T_BIT: u32 = 1 << 27;

/// Assumption: with the I bit set, the upper instruction of the same pair
/// still reads the previous I (the new value is visible from the next
/// pair).
pub const IBIT_UPPER_SEES_NEW_I: bool = false;

/// Assumption: VU0 decodes data addresses modulo 0x800 quadwords; the
/// quadwords 0x400-0x43F of that space are VU1's registers (see
/// [`Vu::reg_read`]), everything else wraps into the 4 KiB data memory.
pub const VU0_ADDR_SPACE: u32 = 0x800;
pub const VU1_WINDOW: std::ops::Range<u32> = 0x400..0x440;

/// Assumption: RNEXT steps a 23-bit maximal-length LFSR,
/// x^23 + x^5 + 1 (the manual only says "M series"). An all-zero state
/// stays zero.
pub const fn rnext_step(r: u32) -> u32 {
    let s = r & 0x7F_FFFF;
    let fb = ((s >> 22) ^ (s >> 4)) & 1;
    (((s << 1) | fb) & 0x7F_FFFF) | 0x3F80_0000
}

/// Why [`Vu::run`] returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VuStop {
    /// The unit was not running.
    Idle,
    /// The cycle budget is used up; the unit is still running.
    Budget,
    /// The program ended (E bit + its delay slot).
    Ended,
    /// A pair with the D bit ran while debug breaks are enabled
    /// ([`Vu::de`]); the unit stopped, the system raises the interrupt.
    DBit,
    /// Same for the T bit and [`Vu::te`].
    TBit,
}

/// What the unit needs from the rest of the machine.
pub trait VuHost {
    /// XGKICK (VU1): a GIF packet starts at quadword `qaddr` (already
    /// wrapped to the data memory) of `data`.
    fn xgkick(&mut self, data: &[u8], qaddr: u16);
    /// VU0 data reads of quadwords 0x400-0x43F: VU1's registers.
    fn vu1_read(&mut self, qaddr: u16) -> [u32; 4];
    fn vu1_write(&mut self, qaddr: u16, v: [u32; 4]);
    /// XGKICK with the clock its transfer pair began issuing at, before any stall
    /// ([`Vu::pair_start`]): a run with budget end E issues the pair iff
    /// that clock is below E.
    /// Returns the quadwords the packet took when the host knows them.
    fn xgkick_at(&mut self, data: &[u8], qaddr: u16, _start: u64) -> u32 {
        self.xgkick(data, qaddr);
        0
    }
}

/// Last read / write clock of each VU1 data quadword (see [`Vu::touch`]).
#[derive(Clone)]
pub struct Touch {
    pub read: [u64; 1024],
    pub written: [u64; 1024],
}

/// A bit per quadword modified at or after the checkpoint. Dispatch once
/// for the full bank, so the vector loop can keep the cutoff in a register.
#[cfg(target_arch="x86_64")]
fn written_since(clocks: &[u64; 1024], since: u64) -> [u64; 16] {
    use std::arch::x86_64::*;
    #[target_feature(enable = "avx512f")]
    fn wide(clocks: &[u64; 1024], since: u64) -> [u64; 16] {
        let cutoff = _mm512_set1_epi64(since as i64);
        let mut masks = [0; 16];
        for (out, group) in masks.iter_mut().zip(clocks.as_chunks::<64>().0) {
            let bytes = group.as_chunks::<8>().0;
            *out = u64::from_le_bytes(std::array::from_fn(|i| {
                // SAFETY: exactly eight clocks, no alignment requirement.
                let v = unsafe { _mm512_loadu_si512(bytes[i].as_ptr().cast()) };
                _mm512_cmpge_epu64_mask(v, cutoff)
            }));
        }
        masks
    }
    #[target_feature(enable = "avx2")]
    fn packed(clocks: &[u64; 1024], since: u64) -> [u64; 16] {
        let before = _mm256_set1_epi64x(since as i64 - 1);
        let mut masks = [0; 16];
        for (out, group) in masks.iter_mut().zip(clocks.as_chunks::<64>().0) {
            for (i, c) in group.as_chunks::<4>().0.iter().enumerate() {
                // SAFETY: four clocks. All clocks are below 2^63.
                let v = unsafe { _mm256_loadu_si256(c.as_ptr().cast()) };
                let bits = _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(v, before)));
                *out |= (bits as u64) << (4 * i);
            }
        }
        masks
    }
    // SAFETY: both implementations are guarded by their feature check.
    if std::is_x86_feature_detected!("avx512f") { return unsafe { wide(clocks, since) }; }
    if std::is_x86_feature_detected!("avx2") { return unsafe { packed(clocks, since) }; }
    let mut masks = [0; 16];
    for (q, &at) in clocks.iter().enumerate() {
        masks[q / 64] |= ((at >= since) as u64) << (q % 64);
    }
    masks
}

impl Touch {
    pub fn new() -> Box<Self> {
        Box::new(Touch { read: [0; 1024], written: [0; 1024] })
    }

    /// Drops every access at clock `from` or later.
    pub fn forget(&mut self, from: u64) {
        for t in self.read.iter_mut().chain(&mut self.written) {
            if *t >= from { *t = 0; }
        }
    }
}

/// A host with nothing attached (no GIF, reads of VU1 give zero).
pub struct NullHost;

impl VuHost for NullHost {
    fn xgkick(&mut self, _: &[u8], _: u16) {}
    fn vu1_read(&mut self, _: u16) -> [u32; 4] {
        [0; 4]
    }
    fn vu1_write(&mut self, _: u16, _: [u32; 4]) {}
}

const EV_MAC: u8 = 0;
const EV_CLIP: u8 = 1;

/// A flag result in flight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FlagEv {
    due: u64,
    kind: u8,
    val: u32,
}

/// A Q result in flight: value and the status I / D bits (4 / 5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct QPend {
    due: u64,
    val: u32,
    sflags: u16,
}

/// The Q result in flight as compiled code reads and writes it: a fixed
/// layout with `live` nonzero while a result is pending (see the
/// `Q_*_OFFSET` constants).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct QSlot {
    due: u64,
    val: u32,
    sflags: u16,
    live: u16,
}

impl QSlot {
    #[inline]
    fn get(self) -> Option<QPend> {
        (self.live != 0).then_some(QPend { due: self.due, val: self.val, sflags: self.sflags })
    }
    #[inline]
    fn put(p: Option<QPend>) -> Self {
        p.map_or(Self::default(), |q| Self { due: q.due, val: q.val, sflags: q.sflags, live: 1 })
    }
}

/// A P result in flight, as compiled code reads and writes it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PSlot {
    due: u64,
    val: u32,
    live: u32,
}

/// The P results in flight, oldest first. An operation issues at the
/// earliest one cycle before the previous result lands, so two are enough;
/// the second is only live behind a live first one.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PQueue([PSlot; 2]);

impl PQueue {
    #[inline]
    fn live(&self) -> &[PSlot] { &self.0[..self.0.iter().take_while(|s| s.live != 0).count()] }
    #[inline]
    fn last(&self) -> Option<&PSlot> { self.live().last() }
    fn push(&mut self, due: u64, val: u32) {
        let n = self.live().len();
        self.0[n] = PSlot { due, val, live: 1 };
    }
    /// Takes the oldest result if it is due.
    #[inline]
    fn land(&mut self, now: u64) -> Option<u32> {
        let [first, second] = self.0;
        (first.live != 0 && first.due <= now).then(|| { self.0 = [second, PSlot::default()]; first.val })
    }
}

/// Where an upper result goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dst {
    None,
    Vf(u8),
    Acc,
}

/// An upper operation's results, computed before the lower operation runs
/// and written after it (both read the registers as they were before the
/// pair).
struct UpOut {
    dst: Dst,
    mask: u8,
    vals: [u32; 4],
    mac: Option<u16>,
    clip: Option<u32>,
}

impl UpOut {
    const NONE: UpOut = UpOut {
        dst: Dst::None,
        mask: 0,
        vals: [0; 4],
        mac: None,
        clip: None,
    };
}

/// Host-only dispatch, independent of emulated state. A lower ceiling
/// allows checking AVX2 on development machines with AVX-512.
#[cfg(target_arch = "x86_64")]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum MathBackend { Scalar, Avx2, Avx512 }

#[cfg(target_arch = "x86_64")]
impl MathBackend {
    #[inline]
    pub fn host() -> Self {
        static CHOICE: std::sync::OnceLock<MathBackend> = std::sync::OnceLock::new();
        *CHOICE.get_or_init(|| {
            if !std::is_x86_feature_detected!("avx2") { return Self::Scalar; }
            if std::is_x86_feature_detected!("avx512f")
                && std::env::var_os("ARUANPS2_FORCE_AVX2").is_none() {
                Self::Avx512
            } else {
                Self::Avx2
            }
        })
    }
}

#[derive(Clone)]
pub struct Vu {
    /// 0 = VU0, 1 = VU1.
    pub unit: u8,
    #[cfg(target_arch = "x86_64")]
    packed_math: bool,
    /// VF registers as float bit patterns, fields x y z w.
    pub vf: [[u32; 4]; 32],
    pub vi: [u16; 16],
    /// The branch pipe can still see the pointer from before a run of
    /// consecutive LQI increments. Address generation sees the new VI.
    pub lqi_clock: u64,
    pub lqi_reg: u8,
    pub lqi_base: u16,
    pub acc: [u32; 4],
    pub q: u32,
    pub p: u32,
    pub i: u32,
    /// R: 0x3F80_0000 | 23 random bits.
    pub r: u32,
    /// MAC flag: Z 3-0, S 7-4, U 11-8, O 15-12 (x is the high bit of each).
    pub mac: u16,
    /// Status: Z S U O I D (0-5) and their sticky copies (6-11).
    pub status: u16,
    /// Clipping flag: four 6-bit judgements, newest in bits 5-0.
    pub clip: u32,
    /// Program counter in instruction pairs (8 bytes).
    pub tpc: u32,
    /// Where the last program was started. Not part of the machine's state.
    pub entry: u32,
    /// CMSAR0 (control register 27): VCALLMSR start, in pairs.
    pub cmsar0: u16,
    pub micro: Vec<u8>,
    // Validate both words on every hit, including after MPG and state loads.
    decoded: Vec<Option<MicroPair>>,
    pub data: Vec<u8>,
    /// VIF TOP / ITOP, written by the VIF side (XTOP / XITOP read them).
    pub top: u16,
    pub itop: u16,
    /// Debug / trace break enables (FBRST DE / TE, owned by the system).
    pub de: bool,
    pub te: bool,
    /// Set when a pair with the M bit runs; the system clears it.
    pub m_sync: bool,
    /// The unit's clock, in cycles.
    pub cycle: u64,
    /// While VU1 runs on its own thread: when each data quadword was last
    /// read and written (the machine checks VIF writes against them).
    pub touch: Option<Box<Touch>>,
    /// The clock the latest pair began issuing at, before its stalls. Set
    /// by every interpreted pair; compiled code sets it for pairs that kick
    /// the GIF or can end the program. Not part of a saved state.
    pub pair_start: u64,
    // Address latched by VU1, waiting for the following pair's stores.
    pending_kick: Option<u16>,
    running: bool,
    ending: bool,
    branch: Option<u32>,
    vf_ready: [[u64; 4]; 32],
    /// Every VF result in flight is ready by this clock.
    settled: u64,
    q_pend: QSlot,
    p_pend: PQueue,
    flag_q: std::collections::VecDeque<FlagEv>,
    /// Flag records of compiled macro runs nothing has looked at yet, in
    /// issue order and all newer than `flag_q`. [`Vu::settle`] and every
    /// other reader of the flags lands them first. The box is only taken
    /// out while that happens.
    late: Option<Box<[[u32; 2]; LATE]>>,
    late_len: u32,
    /// Not zero after a compiled macro run: it lands no flags, neither its
    /// own nor older ones that came due while it issued.
    behind: u32,
    /// What compiled code needs for clip flag reads. Not machine state.
    clips: ClipHistory,
}

/// The newest CLIP judgements, landed or not, for compiled code: the clip
/// flags at some clock are the history without the judgements issued fewer
/// than four cycles before it (three at most: every issue takes a cycle).
#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct ClipHistory {
    /// Issue clocks (low word) of the newest judgements, newest first.
    issued: [u32; 4],
    /// Six bits each, newest in bits 5-0.
    judged: u64,
    /// Zero while something else may have changed the flags.
    known: u32,
}

/// Flag records compiled macro runs may hold back.
pub const LATE: usize = 64;
/// Cycles they may be held back for, far below what 32-bit clocks can tell.
const LATE_AGE: u32 = 1 << 24;

#[inline]
fn rd32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

#[inline]
fn wr32(b: &mut [u8], o: usize, v: u32) {
    b[o..o + 4].copy_from_slice(&v.to_le_bytes());
}

/// The fs fields MR32 reads for a destination mask.
#[inline]
const fn mr32_src(dest: u8) -> u8 {
    (dest >> 1) | ((dest & 1) << 3)
}

fn mac_bits(f: usize, r: &FRes) -> u16 {
    let b = 3 - f;
    (r.z() as u16) << b
        | (r.s() as u16) << (4 + b)
        | (r.u as u16) << (8 + b)
        | (r.o as u16) << (12 + b)
}

// Keep the arithmetic and both mode changes in one asm block. LLVM may
// otherwise hoist an intrinsic out of the round-toward-zero window. The
// constant also masks exceptions from unused lanes without depending on
// the caller's control word. Restore all of MXCSR, including sticky bits.
#[cfg(target_arch = "x86_64")]
macro_rules! round_toward_zero {
    ($($instruction:literal),+ ; $($operands:tt)*) => {{
        let mut saved = std::mem::MaybeUninit::<u32>::uninit();
        std::arch::asm!(
            "vstmxcsr [{saved}]",
            "vldmxcsr [{rz}]",
            $($instruction,)+
            "vldmxcsr [{saved}]",
            saved = in(reg) saved.as_mut_ptr(), rz = in(reg) &0x7f80u32,
            $($operands)*,
            options(nostack, preserves_flags)
        );
    }};
}

/// AVX2 form of [`packed_fmac`]. SSE arithmetic has no embedded rounding,
/// so this keeps a short MXCSR round-toward-zero window and restores the
/// caller's control word. Extreme operands use four packed doubles.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn packed_fmac_avx2(op: Fmac, a: [u32;4], b: [u32;4], acc: [u32;4], mask: u8)
    -> Option<([u32;4],u16)> {
    use std::arch::x86_64::*;
    unsafe {
        let x: __m128i = std::mem::transmute(a);
        let y: __m128i = std::mem::transmute(b);
        let z: __m128i = std::mem::transmute(acc);
        // Both sources in one YMM register. Doubling drops the sign.
        // Biasing the range check by INT_MIN makes the comparison unsigned.
        let pair = _mm256_set_m128i(y, x);
        const BIAS: i32 = (80 << 24) ^ i32::MIN;
        const LAST: i32 = ((96 << 24) - 1) ^ i32::MIN;
        let mag = _mm256_add_epi32(pair, pair);
        let out = _mm256_cmpgt_epi32(_mm256_sub_epi32(mag, _mm256_set1_epi32(BIAS)), _mm256_set1_epi32(LAST));
        let bad = _mm256_andnot_si256(_mm256_cmpeq_epi32(mag, _mm256_setzero_si256()), out);
        let mut refused = _mm256_movemask_ps(_mm256_castsi256_ps(bad)) as u8;
        if matches!(op, Fmac::Madd | Fmac::Msub) {
            let mag = _mm_add_epi32(z, z);
            let out = _mm_cmpgt_epi32(_mm_sub_epi32(mag, _mm_set1_epi32(BIAS)), _mm_set1_epi32(LAST));
            let bad = _mm_andnot_si128(_mm_cmpeq_epi32(mag, _mm_setzero_si128()), out);
            refused |= _mm_movemask_ps(_mm_castsi128_ps(bad)) as u8;
        }
        if refused & ((mask.reverse_bits() >> 4) * 17) != 0 {
            return exact_avx2(op, a, b, acc, mask);
        }
        // Never fuse the multiply. Both steps truncate independently.
        let v: __m128i;
        macro_rules! binary {
            ($ins:literal) => {
                round_toward_zero!($ins; x = in(xmm_reg) x, y = in(xmm_reg) y, v = lateout(xmm_reg) v)
            };
        }
        macro_rules! accumulate {
            ($ins:literal) => {
                round_toward_zero!("vmulps {v}, {x}, {y}", $ins;
                    x = in(xmm_reg) x, y = in(xmm_reg) y, z = in(xmm_reg) z, v = out(xmm_reg) v)
            };
        }
        match op {
            Fmac::Add => binary!("vaddps {v}, {x}, {y}"),
            Fmac::Sub => binary!("vsubps {v}, {x}, {y}"),
            Fmac::Mul => binary!("vmulps {v}, {x}, {y}"),
            Fmac::Madd => accumulate!("vaddps {v}, {z}, {v}"),
            Fmac::Msub => accumulate!("vsubps {v}, {z}, {v}"),
            _ => return None,
        }
        // Inactive lanes may contain signalling NaNs. Test zero as bits so
        // those lanes cannot raise a host exception after MXCSR is restored.
        let zeros = _mm_cmpeq_epi32(_mm_add_epi32(v, v), _mm_setzero_si128());
        let flags = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_set_m128i(zeros, v))) as u8;
        let bits = flags.reverse_bits() & (mask * 17);
        Some((std::mem::transmute::<__m128i, [u32; 4]>(v), bits as u16))
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn exact_avx2(op: Fmac, a: [u32;4], b: [u32;4], acc: [u32;4], mask: u8)
    -> Option<([u32;4],u16)> {
    use std::arch::x86_64::*;
    // All widened operands and results are finite normal doubles or signed
    // zeros. The product has at most 48 significant bits, so only the sum
    // needs an MXCSR window. MADD / MSUB must truncate the product first.
    unsafe {
        const BIAS: i64 = 896 << 52;
        const MIN: i64 = 897 << 52;
        const MAX: i64 = (1152 << 52) - (1 << 29);
        let zero = _mm256_setzero_si256();
        let sign = _mm256_set1_epi64x(i64::MIN);
        let widen = |v: [u32; 4]| {
            let v = _mm256_cvtepi32_epi64(std::mem::transmute::<[u32; 4], __m128i>(v));
            // Sign extension puts the sign in bit 63 and the low 31 bits
            // already contain the exponent and fraction in the right order.
            let mag = _mm256_and_si256(v, _mm256_set1_epi64x(float::MAX as i64));
            let normal = _mm256_cmpgt_epi64(mag, _mm256_set1_epi64x(0x7f_ffff));
            let bits = _mm256_add_epi64(_mm256_slli_epi64::<29>(mag), _mm256_set1_epi64x(BIAS));
            _mm256_castsi256_pd(_mm256_or_si256(_mm256_and_si256(v, sign), _mm256_and_si256(bits, normal)))
        };
        let clip = |d: __m256d| {
            let bits = _mm256_castpd_si256(d);
            // Drop the extra 29 fraction bits before checking the range.
            let mag = _mm256_and_si256(bits, _mm256_set1_epi64x(i64::MAX & !((1 << 29) - 1)));
            let tiny = _mm256_cmpgt_epi64(_mm256_set1_epi64x(MIN), mag);
            let under = _mm256_andnot_si256(_mm256_cmpeq_epi64(mag, zero), tiny);
            let max = _mm256_set1_epi64x(MAX);
            let over = _mm256_cmpgt_epi64(mag, max);
            let clamped = _mm256_min_pd(_mm256_castsi256_pd(mag), _mm256_castsi256_pd(max));
            let magnitude = _mm256_andnot_si256(tiny, _mm256_castpd_si256(clamped));
            (_mm256_and_si256(bits, sign), magnitude, over, under)
        };
        let (x, y) = (widen(a), widen(b));
        let (result, po, pu) = match op {
            Fmac::Mul => (_mm256_mul_pd(x, y), zero, zero),
            Fmac::Add | Fmac::Sub | Fmac::Madd | Fmac::Msub => {
                let (lhs, rhs, po, pu) = if matches!(op, Fmac::Madd | Fmac::Msub) {
                    let (s, m, o, u) = clip(_mm256_mul_pd(x, y));
                    // Keep the truncated product in double representation.
                    (widen(acc), _mm256_castsi256_pd(_mm256_or_si256(s, m)), o, u)
                } else { (x, y, zero, zero) };
                let sum: __m256d;
                if matches!(op, Fmac::Add | Fmac::Madd) {
                    round_toward_zero!("vaddpd {r}, {x}, {y}";
                        x = in(ymm_reg) lhs, y = in(ymm_reg) rhs, r = lateout(ymm_reg) sum);
                } else {
                    round_toward_zero!("vsubpd {r}, {x}, {y}";
                        x = in(ymm_reg) lhs, y = in(ymm_reg) rhs, r = lateout(ymm_reg) sum);
                }
                (sum, po, pu)
            }
            _ => return None,
        };
        let (s, m, o, u) = clip(result);
        let z = _mm256_cmpeq_epi64(m, zero);
        let mag = _mm256_andnot_si256(z, _mm256_sub_epi64(m, _mm256_set1_epi64x(BIAS)));
        let v = _mm256_or_si256(_mm256_srli_epi64::<29>(mag), _mm256_srli_epi64::<32>(s));
        let v = _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0));
        let vals = std::mem::transmute::<__m128i, [u32; 4]>(_mm256_castsi256_si128(v));
        // Reverse all four nibbles together into VU lane order.
        let lanes = |v| _mm256_movemask_pd(_mm256_castsi256_pd(v)) as u16;
        let flags = lanes(z) << 12 | lanes(s) << 8
            | lanes(_mm256_or_si256(u, pu)) << 4 | lanes(_mm256_or_si256(o, po));
        Some((vals, flags.reverse_bits() & (mask as u16 * 0x1111)))
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn packed_result(op: Fmac, a: [u32;4], b: [u32;4], acc: [u32;4], mask: u8)
    -> Option<([u32;4],u16)> {
    // SAFETY: host() checks CPU and OS support before selecting each path.
    match MathBackend::host() {
        MathBackend::Avx512 => unsafe {
            packed_fmac(op, a, b, acc, mask)
                .or_else(|| packed_fmac_exact(op, a, b, acc, mask))
        },
        MathBackend::Avx2 => unsafe { packed_fmac_avx2(op, a, b, acc, mask) },
        MathBackend::Scalar => None,
    }
}

// Embedded rounding keeps the host FP environment untouched. Restrict
// nonzero inputs to biased exponents 80..175. Even cancellation after
// multiplication stays normal, and the two operations round separately.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn packed_fmac(op: Fmac, a: [u32;4], b: [u32;4], acc: [u32;4], mask: u8)
    -> Option<([u32;4],u16)> {
    use std::arch::x86_64::*;
    unsafe {
        let x: __m128i = std::mem::transmute(a);
        let y: __m128i = std::mem::transmute(b);
        let z: __m128i = std::mem::transmute(acc);
        let invalid = |v| {
            let mag = _mm_and_si128(v, _mm_set1_epi32(i32::MAX));
            let small = _mm_cmpgt_epi32(_mm_set1_epi32(80<<23), mag);
            let large = _mm_cmpgt_epi32(mag, _mm_set1_epi32((176<<23)-1));
            _mm_andnot_si128(_mm_cmpeq_epi32(mag,_mm_setzero_si128()),_mm_or_si128(small,large))
        };
        let mut bad = _mm_or_si128(invalid(x), invalid(y));
        if matches!(op,Fmac::Madd|Fmac::Msub) { bad = _mm_or_si128(bad,invalid(z)); }
        if (_mm_movemask_ps(_mm_castsi128_ps(bad)) as u8) & (mask.reverse_bits() >> 4) != 0 { return None; }
        let wide = |v| _mm512_castps128_ps512(_mm_castsi128_ps(v));
        const R: i32 = _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC;
        let v = match op {
            Fmac::Add => _mm512_add_round_ps::<R>(wide(x),wide(y)),
            Fmac::Sub => _mm512_sub_round_ps::<R>(wide(x),wide(y)),
            Fmac::Mul => _mm512_mul_round_ps::<R>(wide(x),wide(y)),
            Fmac::Madd => _mm512_add_round_ps::<R>(wide(z),_mm512_mul_round_ps::<R>(wide(x),wide(y))),
            Fmac::Msub => _mm512_sub_round_ps::<R>(wide(z),_mm512_mul_round_ps::<R>(wide(x),wide(y))),
            _ => return None,
        };
        let low = _mm512_castps512_ps128(v);
        let sign = _mm_movemask_ps(low) as u8;
        let zero = _mm_movemask_ps(_mm_cmpeq_ps(low,_mm_setzero_ps())) as u8;
        let bits = ((zero << 4) | sign).reverse_bits() & (mask | mask << 4);
        Some((std::mem::transmute::<__m128,[u32;4]>(low),bits as u16))
    }
}

/// The lanes [`packed_fmac`] refuses (zero / denormal mixes, tiny or huge
/// exponents, exponent 255), computed exactly as [`float`] does in double
/// precision: every VU value (exponent 1-255 is a normal number, 0 reads
/// as zero of its sign) is exact as a double, a product of two 24-bit
/// mantissas is exact, and a sum truncated to 53 bits then to 24 bits is
/// the same as the exact sum truncated to 24 bits. The result is then
/// packed like [`float::pack`]: above the largest magnitude -> it with O,
/// below the smallest normal -> zero of its sign with U. MADD / MSUB pack
/// the product first and report O / U of either step.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn packed_fmac_exact(op: Fmac, a: [u32;4], b: [u32;4], acc: [u32;4], mask: u8)
    -> Option<([u32;4],u16)> {
    use std::arch::x86_64::*;
    const R: i32 = _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC;
    // SAFETY: AVX-512F is checked by the caller (packed_math); all
    // vectors are plain values.
    unsafe {
        // VU bits -> double (lanes 0-3 of eight; the rest are zero).
        let widen = |v: [u32;4]| -> __m512d {
            let q = _mm512_cvtepu32_epi64(_mm256_zextsi128_si256(std::mem::transmute::<[u32;4],__m128i>(v)));
            let sign = _mm512_slli_epi64::<63>(_mm512_srli_epi64::<31>(q));
            let exp = _mm512_and_epi64(_mm512_srli_epi64::<23>(q), _mm512_set1_epi64(255));
            let frac = _mm512_slli_epi64::<29>(_mm512_and_epi64(q, _mm512_set1_epi64(0x7F_FFFF)));
            let normal = _mm512_cmpneq_epi64_mask(exp, _mm512_setzero_si512());
            let bits = _mm512_or_epi64(_mm512_slli_epi64::<52>(_mm512_add_epi64(exp, _mm512_set1_epi64(896))), frac);
            _mm512_castsi512_pd(_mm512_or_epi64(sign, _mm512_maskz_mov_epi64(normal, bits)))
        };
        // Double -> VU bits with the O / U lane masks.
        let pack = |d: __m512d| -> (__m512i, u8, u8) {
            let q = _mm512_castpd_si512(d);
            let sign = _mm512_slli_epi64::<31>(_mm512_srli_epi64::<63>(q));
            let big = _mm512_and_epi64(_mm512_srli_epi64::<52>(q), _mm512_set1_epi64(0x7FF));
            let zero = _mm512_cmpeq_epi64_mask(big, _mm512_setzero_si512());
            let e = _mm512_sub_epi64(big, _mm512_set1_epi64(896));
            let over = _mm512_cmpgt_epi64_mask(e, _mm512_set1_epi64(255));
            let under = _mm512_cmplt_epi64_mask(e, _mm512_set1_epi64(1)) & !zero;
            let bits = _mm512_or_epi64(_mm512_slli_epi64::<23>(e),
                _mm512_and_epi64(_mm512_srli_epi64::<29>(q), _mm512_set1_epi64(0x7F_FFFF)));
            let bits = _mm512_mask_mov_epi64(bits, over, _mm512_set1_epi64(float::MAX as i64));
            let bits = _mm512_maskz_mov_epi64(!(zero | under), bits);
            (_mm512_or_epi64(sign, bits), over, under)
        };
        let (x, y) = (widen(a), widen(b));
        let (v, o, u) = match op {
            Fmac::Add => pack(_mm512_add_round_pd::<R>(x, y)),
            Fmac::Sub => pack(_mm512_sub_round_pd::<R>(x, y)),
            Fmac::Mul => pack(_mm512_mul_round_pd::<R>(x, y)),
            Fmac::Madd | Fmac::Msub => {
                let (p, po, pu) = pack(_mm512_mul_round_pd::<R>(x, y));
                let p = std::mem::transmute::<[u64;8],[u32;16]>(std::mem::transmute::<__m512i,[u64;8]>(p));
                let p = widen([p[0], p[2], p[4], p[6]]);
                let z = widen(acc);
                let r = if op == Fmac::Madd { _mm512_add_round_pd::<R>(z, p) } else { _mm512_sub_round_pd::<R>(z, p) };
                let (v, o, u) = pack(r);
                (v, o | po, u | pu)
            }
            _ => return None,
        };
        let v = std::mem::transmute::<__m512i,[u64;8]>(v);
        let vals = [v[0] as u32, v[1] as u32, v[2] as u32, v[3] as u32];
        // Lane masks in host order (bit 0 = x) -> MAC nibbles (bit 3 = x).
        let lanes = |m: u8| (((m & 15).reverse_bits() >> 4) & mask) as u16;
        let sign = lanes(vals.iter().enumerate().fold(0, |s, (i, &x)| s | ((x >> 31) as u8) << i));
        let zero = lanes(vals.iter().enumerate().fold(0, |s, (i, &x)| s | ((x & float::MAX == 0) as u8) << i));
        Some((vals, zero | sign << 4 | lanes(u) << 8 | lanes(o) << 12))
    }
}

#[cfg(all(test,target_arch="x86_64"))]
#[test]
fn exact_packed_fmac_matches_the_scalar_arithmetic_for_every_operand_class() {
    let backend = MathBackend::host();
    if backend == MathBackend::Scalar { return; }
    // Values from every class: zero, denormal, tiny, ordinary, huge,
    // exponent 255, both signs, plus the edges of each range.
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
    let mut value = || {
        let r = next();
        let exp = match r % 9 {
            0 => 0, 1 => 1 + (r >> 8) as u32 % 79, 2 => 80 + (r >> 8) as u32 % 96,
            3 => 176 + (r >> 8) as u32 % 79, 4 => 255, 5 => [1, 79, 80, 127, 128, 175, 176, 254][(r >> 8) as usize % 8],
            _ => 100 + (r >> 8) as u32 % 56,
        };
        let frac = match (r >> 20) % 4 { 0 => 0, 1 => 0x7F_FFFF, _ => (r >> 24) as u32 & 0x7F_FFFF };
        (((r >> 62) as u32 & 1) << 31) | exp << 23 | frac
    };
    for _ in 0..200_000 {
        let a: [u32;4] = std::array::from_fn(|_| value());
        let b: [u32;4] = std::array::from_fn(|_| value());
        let acc: [u32;4] = std::array::from_fn(|_| value());
        let mask = (value() % 15 + 1) as u8;
        for op in [Fmac::Add, Fmac::Sub, Fmac::Mul, Fmac::Madd, Fmac::Msub] {
            // SAFETY: host() checked the corresponding instruction set.
            let (vals, mac) = match backend {
                MathBackend::Avx512 => unsafe { packed_fmac_exact(op, a, b, acc, mask) },
                MathBackend::Avx2 => unsafe { exact_avx2(op, a, b, acc, mask) },
                MathBackend::Scalar => unreachable!(),
            }.unwrap();
            let mut want = 0u16;
            for lane in 0..4 {
                let r = match op {
                    Fmac::Add => float::add(a[lane], b[lane]),
                    Fmac::Sub => float::sub(a[lane], b[lane]),
                    Fmac::Mul => float::mul(a[lane], b[lane]),
                    Fmac::Madd => float::madd(acc[lane], a[lane], b[lane]),
                    _ => float::msub(acc[lane], a[lane], b[lane]),
                };
                let bit = 8 >> lane;
                if mask & bit == 0 { continue; }
                assert_eq!(vals[lane], r.v, "{op:?} lane {lane}: {:08X} {:08X} acc {:08X}", a[lane], b[lane], acc[lane]);
                want |= (r.z() as u16 * bit as u16) | (r.s() as u16 * bit as u16) << 4
                    | (r.u as u16 * bit as u16) << 8 | (r.o as u16 * bit as u16) << 12;
            }
            assert_eq!(mac, want, "{op:?} MAC: {a:08X?} {b:08X?} acc {acc:08X?} mask {mask:X}");
        }
    }
}

// Signed integer keys preserve raw VU ordering, including negative zero
// and exponent 255. Host floating-point min/max cannot do this.
#[cfg(target_arch = "x86_64")]
#[inline]
fn packed_extrema(a: [u32;4], b: [u32;4], max: bool) -> [u32;4] {
    use std::arch::x86_64::*;
    // SAFETY: SSE2 is baseline on x86-64. All casts are 128-bit values.
    unsafe {
        let x: __m128i = std::mem::transmute(a);
        let y: __m128i = std::mem::transmute(b);
        let key = |v| _mm_xor_si128(v, _mm_srli_epi32::<1>(_mm_srai_epi32::<31>(v)));
        let greater = _mm_cmpgt_epi32(key(x),key(y));
        let (yes,no) = if max { (x,y) } else { (y,x) };
        std::mem::transmute::<__m128i,[u32;4]>(_mm_or_si128(
            _mm_and_si128(greater,yes),_mm_andnot_si128(greater,no)))
    }
}

#[cfg(all(test,target_arch="x86_64"))]
#[test]
fn packed_extrema_preserve_raw_order() {
    let a = [0x80000000,0xffffffff,0x7f800001,0x80000001];
    let b = [0,0xff800000,0x7fffffff,0x80000002];
    assert_eq!(packed_extrema(a,b,true),std::array::from_fn(|i| float::max(a[i],b[i])));
    assert_eq!(packed_extrema(a,b,false),std::array::from_fn(|i| float::min(a[i],b[i])));
}

#[inline]
fn apply_ev(mac: &mut u16, status: &mut u16, clip: &mut u32, ev: FlagEv) {
    if ev.kind == EV_MAC {
        let m = ev.val as u16;
        *mac = m;
        // Collapse the four per-lane flag nibbles into Z/S/U/O.
        let merged = m | (m >> 2);
        let bits = (merged | (merged >> 1)) & 0x1111;
        let zsuo = bits.wrapping_mul(0x1248) >> 12;
        *status = (*status & !0xF) | zsuo | zsuo << 6;
    } else {
        *clip = ((*clip << 6) | ev.val) & 0xFF_FFFF;
    }
}

fn apply_q(q: &mut u32, status: &mut u16, p: QPend) {
    *q = p.val;
    *status = (*status & !0x30) | p.sflags | p.sflags << 6;
}

// Decode lane dependencies once per microcode pair. Index zero is a
// sentinel because VF00 is constant and never has a pending write.
#[derive(Clone, Copy)]
struct LaneReads([u8; 16]);

impl LaneReads {
    fn new(sources: [(u8, u8); 4]) -> Self {
        let mut lanes = [0;16];
        let mut n = 0;
        for (reg, mask) in sources {
            if reg == 0 { continue; }
            for f in 0..4 {
                if mask & fbit(f) != 0 {
                    lanes[n] = reg * 4 + f;
                    n += 1;
                }
            }
        }
        Self(lanes)
    }

    #[inline]
    fn ready(self, times: &[[u64;4];32], mut until: u64) -> u64 {
        for lane in self.0 {
            if lane == 0 { break; }
            until = until.max(times.as_flattened()[lane as usize]);
        }
        until
    }
}

/// Immutable instruction pair with precomputed pipeline dependencies.
#[derive(Clone, Copy)]
pub struct MicroPair {
    uw: u32,
    lw: u32,
    upper: Upper,
    lower: Lower,
    sources: LaneReads,
}

impl MicroPair {
    pub fn decode(uw: u32, lw: u32) -> Self {
        let upper = decode_upper(uw);
        let lower = if uw & I_BIT != 0 { Lower::Nop } else { decode_lower(lw) };
        let [a,b] = upper_srcs(&upper);
        let [c,d] = lower_srcs(&lower);
        Self { uw, lw, upper, lower, sources: LaneReads::new([a,b,c,d]) }
    }

    /// Decoder view used by native emitters. No guest state is embedded.
    pub fn pipes(&self) -> (Upper, Lower, u32, u32) {
        (self.upper,self.lower,self.uw,self.lw)
    }

    /// After splitting, an immediate or empty lower pipe needs no
    /// device access, divide wait or branch dispatch.
    pub fn empty_lower(&self) -> bool { matches!(self.lower,Lower::Nop) }

    /// Static lane indices for native scoreboard reads.
    pub fn read_lanes(&self) -> impl Iterator<Item=u8> {
        self.sources.0.into_iter().take_while(|&n| n != 0)
    }

    /// Capture the lower pipeline store before the upper pipeline writes
    /// VF. Preserve the original source lanes for scoreboard timing.
    pub fn split_store(&mut self) -> Option<(u8,u8,u8,i16,i16)> {
        let store = match self.lower {
            Lower::Sq { dest,fs,it,imm } => (dest,fs,it,imm,0),
            Lower::Sqi { dest,fs,it } => (dest,fs,it,0,1),
            Lower::Sqd { dest,fs,it } => (dest,fs,it,if it==0 {0} else {-1},-1),
            _ => return None,
        };
        self.lower = Lower::Nop;
        Some(store)
    }

    /// Separate a VI register operation from the vector pipeline. Its
    /// operands are unchanged by upper writes and by flag retirement.
    pub fn split_binary(&mut self) -> Option<(IOp,u8,u8,u8)> {
        let Lower::Ialu { op,id,is,it } = self.lower else { return None };
        self.lower = Lower::Nop;
        Some((op,id,is,it))
    }

    /// The lower integer pipe is independent of the upper VF/ACC write.
    /// A native block can issue these updates after the upper pipe.
    pub fn split_integer(&mut self) -> Option<(u8,u8,u16)> {
        let update = match self.lower {
            Lower::Iaddiu { it, is, imm } => (it,is,imm),
            Lower::Isubiu { it, is, imm } => (it,is,imm.wrapping_neg()),
            Lower::Iaddi { it, is, imm } => (it,is,imm as u16),
            _ => return None,
        };
        self.lower = Lower::Nop;
        Some(update)
    }
}

impl Vu {
    /// Save a rollback point for micro execution. The worker takes the
    /// program and decode cache with it. Only writable data needs copying.
    #[cfg(target_arch="x86_64")]
    pub fn checkpoint_into(&mut self, spare: &mut Self) {
        spare.data.clone_from(&self.data);
        self.checkpoint_registers(spare);
    }

    /// [`Vu::checkpoint_into`] for a unit that ran on from the checkpoint
    /// `spare` with its access clocks in `touch`: only the data written since
    /// differs. `landed` are the runs of quadwords somebody else wrote.
    #[cfg(target_arch="x86_64")]
    pub fn checkpoint_onto(&mut self, spare: &mut Self, touch: &Touch, landed: impl Iterator<Item = std::ops::Range<usize>>) {
        let since = spare.cycle;
        let mut copy = |q: std::ops::Range<usize>| {
            let bytes = q.start * 16..q.end * 16;
            spare.data[bytes.clone()].copy_from_slice(&self.data[bytes]);
        };
        landed.for_each(&mut copy);
        for (n, mut left) in written_since(&touch.written, since).into_iter().enumerate() {
            while left != 0 {
                let first = left.trailing_zeros();
                let count = (left >> first).trailing_ones();
                left &= left.wrapping_add(1 << first);
                let q = n * 64 + first as usize;
                copy(q..q + count as usize);
            }
        }
        self.checkpoint_registers(spare);
    }

    #[cfg(target_arch="x86_64")]
    fn checkpoint_registers(&mut self, spare: &mut Self) {
        let data = std::mem::take(&mut self.data);
        let micro = std::mem::take(&mut self.micro);
        let decoded = std::mem::take(&mut self.decoded);
        // The flag log and pending events have their own allocations.
        // Reuse the checkpoint's storage even on short back-to-back runs.
        spare.late.clone_from(&self.late);
        spare.flag_q.clone_from(&self.flag_q);
        let late = self.late.take();
        let pending = std::mem::take(&mut self.flag_q);
        *spare = Self {
            late: spare.late.take(),
            flag_q: std::mem::take(&mut spare.flag_q),
            data: std::mem::take(&mut spare.data),
            micro: std::mem::take(&mut spare.micro),
            decoded: std::mem::take(&mut spare.decoded),
            ..self.clone()
        };
        (self.data,self.micro,self.decoded) = (data,micro,decoded);
        self.late = late;
        self.flag_q = pending;
    }

    #[cfg(target_arch="x86_64")]
    pub fn rollback_from(&mut self, snapshot: &mut Self) {
        std::mem::swap(self,snapshot);
        std::mem::swap(&mut self.micro,&mut snapshot.micro);
        std::mem::swap(&mut self.decoded,&mut snapshot.decoded);
    }

    /// A unit after power-on: VU0 has 4 KiB micro + 4 KiB data memory,
    /// VU1 16 + 16 KiB.
    pub fn new(unit: u8) -> Self {
        let size = if unit == 0 { 4096 } else { 16384 };
        let mut vu = Vu {
            unit: (unit != 0) as u8,
            #[cfg(target_arch = "x86_64")]
            packed_math: MathBackend::host() != MathBackend::Scalar,
            vf: [[0; 4]; 32],
            vi: [0; 16],
            lqi_clock: 0,
            lqi_reg: 0,
            lqi_base: 0,
            acc: [0; 4],
            q: 0,
            p: 0,
            i: 0,
            r: 0,
            mac: 0,
            status: 0,
            clip: 0,
            tpc: 0,
            entry: 0,
            cmsar0: 0,
            micro: vec![0; size],
            decoded: vec![None; size / 8],
            data: vec![0; size],
            top: 0,
            itop: 0,
            de: false,
            te: false,
            m_sync: false,
            cycle: 0,
            pair_start: 0,
            pending_kick: None,
            touch: None,
            running: false,
            ending: false,
            branch: None,
            vf_ready: [[0; 4]; 32],
            settled: 0,
            q_pend: QSlot::default(),
            p_pend: PQueue::default(),
            flag_q: std::collections::VecDeque::with_capacity(8),
            late: Some(Box::new([[0; 2]; LATE])),
            late_len: 0,
            behind: 0,
            clips: ClipHistory::default(),
        };
        vu.reset();
        vu
    }

    /// Resets the registers, flags and pipeline. Assumption: the micro
    /// and data memories keep their contents (a reset is not a power
    /// cycle); [`Vu::new`] starts with them zeroed. The clock keeps
    /// counting.
    pub fn reset(&mut self) {
        self.pending_kick = None;
        self.vf = [[0; 4]; 32];
        self.vf[0][3] = float::ONE;
        self.vi = [0; 16];
        self.lqi_reg = 0;
        self.acc = [0; 4];
        self.q = 0;
        self.p = 0;
        self.i = 0;
        self.r = float::ONE;
        self.mac = 0;
        self.status = 0;
        self.clip = 0;
        self.tpc = 0;
        self.cmsar0 = 0;
        self.m_sync = false;
        self.running = false;
        self.ending = false;
        self.branch = None;
        self.vf_ready = [[0; 4]; 32];
        self.q_pend = QSlot::default();
        self.p_pend = PQueue::default();
        self.flag_q.clear();
        self.late_len = 0;
        self.behind = 0;
    }

    /// Mask of a micro-memory address in pairs.
    #[inline]
    pub fn pair_mask(&self) -> u32 {
        (self.micro.len() / 8 - 1) as u32
    }

    /// Mask of a data-memory address in quadwords.
    #[inline]
    pub fn qw_mask(&self) -> u32 {
        (self.data.len() / 16 - 1) as u32
    }

    /// Starts micro mode at `tpc` (in instruction pairs).
    pub fn start(&mut self, tpc: u32) {
        self.pending_kick = None;
        self.absorb();
        self.lqi_reg = 0;
        self.tpc = tpc & self.pair_mask();
        self.entry = self.tpc;
        self.running = true;
        self.ending = false;
        self.branch = None;
    }

    /// Continues after a D / T break at the next pair (a pending branch or
    /// E-bit delay slot is kept).
    pub fn resume(&mut self) {
        self.running = true;
    }

    /// The unit as it stood when its last program ended at pair `tpc`: a
    /// start since then is undone.
    pub fn halt_at(&mut self, tpc: u32) {
        self.tpc = tpc;
        self.running = false;
        self.ending = false;
        self.branch = None;
    }

    /// Moves the clock of a unit whose program ended (nothing is in flight).
    pub fn shift_clock(&mut self, by: u64) {
        debug_assert!(!self.running && self.pending_cycles() == 0);
        self.absorb();
        self.cycle += by;
        self.pair_start += by;
        self.settled += by;
    }

    /// Puts the clock at `to`, with everything in flight landed.
    pub fn rebase(&mut self, to: u64) {
        self.drain();
        (self.cycle, self.pair_start, self.settled) = (to, to, to);
        self.lqi_reg = 0;
        self.clips.known = 0;
    }

    /// Stops micro mode at once (FBRST force break), pipeline drained.
    pub fn force_break(&mut self) {
        self.running = false;
        self.ending = false;
        self.branch = None;
        self.drain();
    }

    pub fn running(&self) -> bool {
        self.running
    }

    /// Advances the clock without running (macro mode: the EE cycles
    /// between COP2 instructions), so later stalls are not overcounted.
    pub fn idle(&mut self, cycles: u64) {
        self.absorb();
        self.cycle += cycles;
    }

    /// Moves the clock up to `to` for a run of macro operations.
    #[inline]
    pub fn advance(&mut self, to: u64) {
        if to <= self.cycle { return; }
        // The records hold 32-bit clocks: land them while they are recent.
        if self.late_len != 0 && let Some(log) = &self.late
            && (to as u32).wrapping_sub(log[0][0]) > LATE_AGE { self.absorb(); }
        self.cycle = to;
    }

    /// Runs micro mode for up to `cycles` cycles. The last pair may end a
    /// few cycles past the budget when it stalled; [`Vu::cycle`] tells.
    pub fn run(&mut self, cycles: u64, host: &mut impl VuHost) -> VuStop {
        if !self.running {
            return VuStop::Idle;
        }
        let end = self.cycle.saturating_add(cycles);
        while self.cycle < end {
            if let Some(stop) = self.step(host) {
                return stop;
            }
        }
        VuStop::Budget
    }

    /// The pair at `pc` (in pairs): (upper word, lower word).
    pub fn fetch(&self, pc: u32) -> (u32, u32) {
        let base = ((pc & self.pair_mask()) * 8) as usize;
        (rd32(&self.micro, base + 4), rd32(&self.micro, base))
    }

    fn step(&mut self, host: &mut impl VuHost) -> Option<VuStop> {
        let mask = self.pair_mask();
        let pc = self.tpc & mask;
        let (uw, lw) = self.fetch(pc);
        let slot = &mut self.decoded[pc as usize];
        let pair = match *slot {
            Some(pair) if pair.uw == uw && pair.lw == lw => pair,
            _ => {
                let pair = MicroPair::decode(uw,lw);
                *slot = Some(pair);
                pair
            }
        };
        self.issue_pair(&pair, host)
    }

    /// Execute one validated micro-pair, including branch and end delays.
    #[inline]
    pub fn issue_pair(&mut self, pair: &MicroPair, host: &mut impl VuHost) -> Option<VuStop> {
        self.pair_start = self.cycle;
        let ready = pair.sources.ready(&self.vf_ready,self.cycle);
        self.issue_ready(pair,host,ready)
    }

    /// The native compiler uses the same repr(Rust) layout as this crate.
    pub const READY_OFFSET: usize = std::mem::offset_of!(Vu,vf_ready);
    pub const PAIR_START_OFFSET: usize = std::mem::offset_of!(Vu,pair_start);
    pub const RUNNING_OFFSET: usize = std::mem::offset_of!(Vu,running);
    pub const TOUCH_OFFSET: usize = std::mem::offset_of!(Vu,touch);

    #[inline]
    fn mark(&mut self, addr: u32, at: u64, write: bool) {
        let q = (addr & self.qw_mask()) as usize & 1023;
        if self.vu1_window(addr).is_none() && let Some(t) = &mut self.touch {
            if write { t.written[q] = at; } else { t.read[q] = at; }
        }
    }
    /// The Q result in flight for compiled code: due clock (u64), value
    /// (u32), status I / D bits 4 / 5 (u16), live flag (u16, nonzero while
    /// pending). Landing copies the value to `q`, replaces status bits 4 / 5
    /// with the bits and ORs them into the sticky bits 10 / 11.
    pub const Q_DUE_OFFSET: usize = std::mem::offset_of!(Vu,q_pend) + std::mem::offset_of!(QSlot,due);
    pub const Q_VAL_OFFSET: usize = std::mem::offset_of!(Vu,q_pend) + std::mem::offset_of!(QSlot,val);
    pub const Q_FLAGS_OFFSET: usize = std::mem::offset_of!(Vu,q_pend) + std::mem::offset_of!(QSlot,sflags);
    pub const Q_LIVE_OFFSET: usize = std::mem::offset_of!(Vu,q_pend) + std::mem::offset_of!(QSlot,live);
    /// The two P results in flight, oldest first, 16 bytes each: due clock
    /// (u64), value (u32), live flag (u32). Landing copies the value to `p` and
    /// moves the second into the place of the first.
    pub const P_DUE_OFFSET: usize = std::mem::offset_of!(Vu,p_pend) + std::mem::offset_of!(PSlot,due);
    pub const P_VAL_OFFSET: usize = std::mem::offset_of!(Vu,p_pend) + std::mem::offset_of!(PSlot,val);
    pub const P_LIVE_OFFSET: usize = std::mem::offset_of!(Vu,p_pend) + std::mem::offset_of!(PSlot,live);

    /// The clip history: issue clocks (4 x u32, newest first), judgements
    /// (u64, newest in bits 5-0) and whether they are known (u32).
    pub const CLIP_ISSUED_OFFSET: usize = std::mem::offset_of!(Vu,clips) + std::mem::offset_of!(ClipHistory,issued);
    pub const CLIP_JUDGED_OFFSET: usize = std::mem::offset_of!(Vu,clips) + std::mem::offset_of!(ClipHistory,judged);
    pub const CLIP_KNOWN_OFFSET: usize = std::mem::offset_of!(Vu,clips) + std::mem::offset_of!(ClipHistory,known);

    /// Starts the clip history over from the flags and the judgements in
    /// flight at the current clock, after everything due has landed.
    pub fn index_clips(&mut self) {
        // Clocks of judgements that landed long ago.
        let mut issued = [(self.cycle as u32).wrapping_sub(1 << 28); 4];
        let mut judged = (self.clip & 0xFF_FFFF) as u64;
        for ev in self.flag_q.iter().filter(|ev| ev.kind == EV_CLIP) {
            issued.rotate_right(1);
            issued[0] = ev.due.wrapping_sub(FLAG_LATENCY) as u32;
            judged = judged << 6 | ev.val as u64;
        }
        self.clips = ClipHistory { issued, judged, known: 1 };
    }

    /// Carry branch and end delays between native blocks without assuming
    /// any particular layout for Option or exposing pointers in savestates.
    pub fn native_delay(&self) -> u32 {
        self.branch.map_or(0, |pc| 0x1000 | pc) | ((self.ending as u32) << 13)
    }

    pub fn native_exit(&mut self, state: u32) -> Option<VuStop> {
        self.settled = self.cycle + FMAC_LATENCY;
        self.branch = (state & 0x1000 != 0).then_some(state & 2047);
        self.ending = state & 0x2000 != 0;
        match state >> 16 {
            1 => {
                self.running=false;
                self.ending=false;
                self.branch=None;
                self.drain();
                Some(VuStop::Ended)
            }
            2 => { self.running=false; Some(VuStop::DBit) }
            3 => { self.running=false; Some(VuStop::TBit) }
            _ => None,
        }
    }

    /// Retire pending results before issuing a pipeline observer.
    /// Q and P do not read MAC or CLIP. Q changes separate status bits,
    /// so scalar consumers may leave the arithmetic issue log pending.
    #[inline]
    pub fn native_scalar_sync(&mut self, ready:u64, wait:u32) -> u64 {
        let until = match wait {
            1 => self.q_pend.get().map_or(ready,|q| ready.max(q.due)),
            2 | 3 => self.p_pend.last().map_or(ready,|p| ready.max(p.due-(wait==3) as u64)),
            _ => ready,
        };
        self.cycle=until;
        self.settle_scalars(until);
        until
    }

    pub fn queue_division(&mut self, d:float::Div, latency:u64) {
        self.start_fdiv(d,self.cycle+latency);
    }

    pub fn queue_efu(&mut self, op:efu::Efu, fs:u8, field:u8) {
        let value=efu::eval(op,self.vf[fs as usize],field as usize);
        self.p_pend.push(self.cycle+op.latency(),value);
    }

    /// Exact result for exceptional arithmetic operands and baseline hosts.
    pub fn native_result(&self, pair:&MicroPair, out:&mut [u32;4])->u16 {
        let result=self.upper_compute(&pair.upper);
        *out=result.vals;
        result.mac.unwrap_or(0)
    }

    /// ORs the flags of a MAC result into the sticky status flags only.
    pub fn stick(&mut self, mac: u16) {
        let mut status = 0;
        apply_ev(&mut 0, &mut status, &mut 0, FlagEv { due: 0, kind: EV_MAC, val: mac as u32 });
        self.status |= status & 0x3C0;
    }

    /// A native arithmetic run may interleave independent scalar events.
    /// Land old events in order, preserving the four-cycle MAC latency.
    /// Each entry holds an issue clock and the two lane masks from
    /// movmskps (negative and zero) in host lane order.
    pub fn finish_arithmetic(&mut self, events: &[[u64;2]]) {
        let end = self.cycle;
        self.retire_arithmetic(events,end-1);
        self.cycle = end;
    }

    /// Retire through the issue clock of a flag observer. This includes
    /// writes that became ready during the observer's operand stall.
    pub fn retire_arithmetic(&mut self, events:&[[u64;2]], through:u64) {
        self.retire_log(events,through,|e| e);
    }

    /// The bounded native log cannot span half a 32-bit clock period.
    /// Reconstruct issue times relative to the observer, including a wrap
    /// inside the block. The architectural clock and queue stay 64-bit.
    pub fn retire_packed(&mut self, events:&[[u32;2]], through:u64) {
        let unpack = |[issue,bits]: [u32;2]| {
            let delta = issue.wrapping_sub(through as u32) as i32;
            [through.wrapping_add_signed(delta as i64),bits as u64]
        };
        if !(FLAG_LATENCY..u64::MAX - FLAG_LATENCY).contains(&through) {
            return self.retire_log(events,through,unpack);
        }
        // Same landing as `retire_log`, without rebuilding 64-bit clocks for
        // the plain sign / zero records that make up most of every commit.
        // A record has landed when issue + 4 < through + 1, which is
        // issue - through <= -4 in the log's 32-bit relative clock (the log
        // spans far less than half the 32-bit period, and every record was
        // issued at or after clock 0). Runs of them go four records a step.
        self.cycle = through;
        let end = through + 1;
        self.settle();
        let t = through as u32;
        let plain = |[issue,bits]: [u32;2]| bits < 256
            && issue.wrapping_sub(t) as i32 <= -(FLAG_LATENCY as i32);
        let mut i = 0;
        while let Some(&record) = events.get(i) {
            i += 1;
            if plain(record) {
                let (mut last, mut seen) = (record[1], record[1]);
                while let Some(four) = events.get(i..i + 4)
                    && four.iter().all(|&r| plain(r))
                {
                    seen |= four[0][1] | four[1][1] | four[2][1] | four[3][1];
                    last = four[3][1];
                    i += 4;
                }
                while let Some(&r) = events.get(i) && plain(r) {
                    seen |= r[1];
                    last = r[1];
                    i += 1;
                }
                self.mac = (last as u8).reverse_bits() as u16;
                let zs = |bits: u32| ((bits & 0xf0 != 0) as u16) | (((bits & 15 != 0) as u16) << 1);
                self.status = (self.status & !15) | zs(last) | (zs(seen) << 6);
                continue;
            }
            let [issue,masks] = unpack(record);
            let (kind,val) = if masks & (1<<16) != 0 {
                (EV_MAC,masks as u32 & 0xffff)
            } else if masks & 256 != 0 {
                (EV_CLIP, masks as u32 & 63)
            } else {
                (EV_MAC, (masks as u8).reverse_bits() as u32)
            };
            let ev = FlagEv { due: issue + FLAG_LATENCY, kind, val };
            if ev.due < end {
                apply_ev(&mut self.mac,&mut self.status,&mut self.clip,ev);
            } else {
                self.flag_q.push_back(ev);
            }
        }
    }

    /// Where compiled macro runs append their flag records: a pointer to
    /// [`LATE`] records and how many of them are in use (u32). Most runs are
    /// a few operations long and the next one starts before any flag landed.
    pub const LATE_OFFSET: usize = std::mem::offset_of!(Vu,late);
    pub const LATE_LEN_OFFSET: usize = std::mem::offset_of!(Vu,late_len);
    pub const BEHIND_OFFSET: usize = std::mem::offset_of!(Vu,behind);
    pub const SETTLED_OFFSET: usize = std::mem::offset_of!(Vu,settled);

    /// Lands the flag records held back, as of the last issue (nothing has
    /// moved the clock since). Changes nothing a reader can see; worth a
    /// call before `&self` readers.
    #[inline]
    pub fn absorb(&mut self) {
        if self.behind != 0 { self.absorb_late(); }
    }

    #[cold]
    #[inline(never)]
    fn absorb_late(&mut self) {
        self.behind = 0;
        let len = std::mem::take(&mut self.late_len) as usize;
        if let Some(log) = self.late.take() {
            let now = self.cycle;
            self.retire_packed(&log[..len], now - 1);
            self.cycle = now;
            self.late = Some(log);
        }
    }

    /// Lands a Q result due by the issue clock of the last operation.
    pub fn land_scalars(&mut self) {
        self.settle_scalars(self.cycle - 1);
    }

    #[inline]
    fn retire_log<T:Copy>(&mut self, events:&[T], through:u64, unpack:impl Fn(T)->[u64;2]) {
        self.cycle = through;
        let end = through.saturating_add(1);
        self.settle();
        // Pre-existing flag writes precede all writes from this run. Q
        // changes disjoint status bits. Only events still in flight need
        // queue storage, and no instruction in the run observes flags.
        // MAC writes replace the current flags but accumulate sticky
        // flags. Retire a run of ordinary sign/zero records with one
        // status update. CLIP, exceptional values and future writes
        // retain their exact order and individual issue clocks.
        let mut events = events;
        while let Some((&record, tail)) = events.split_first() {
            let [issue,masks] = unpack(record);
            if masks < 256 && issue + FLAG_LATENCY < end {
                let mut last = masks;
                let mut seen = masks;
                events = tail;
                while let Some((&record, rest)) = events.split_first() {
                    let [at,bits] = unpack(record);
                    if bits >= 256 || at + FLAG_LATENCY >= end { break; }
                    seen |= bits;
                    last = bits;
                    events = rest;
                }
                self.mac = (last as u8).reverse_bits() as u16;
                let zs = |bits: u64| ((bits & 0xf0 != 0) as u16) | (((bits & 15 != 0) as u16) << 1);
                self.status = (self.status & !15) | zs(last) | (zs(seen) << 6);
                continue;
            }
            events = tail;
            let (kind,val) = if masks & (1<<16) != 0 {
                (EV_MAC,masks as u32 & 0xffff)
            } else if masks & 256 != 0 {
                (EV_CLIP, masks as u32 & 63)
            } else {
                (EV_MAC, (masks as u8).reverse_bits() as u32)
            };
            let ev = FlagEv { due: issue + FLAG_LATENCY, kind, val };
            if ev.due < end {
                apply_ev(&mut self.mac,&mut self.status,&mut self.clip,ev);
            } else {
                self.flag_q.push_back(ev);
            }
        }
    }

    /// Issue after the native code has found the latest required lane.
    #[inline]
    pub fn issue_ready(&mut self, pair: &MicroPair, host: &mut impl VuHost, ready: u64) -> Option<VuStop> {
        self.issue_specialized::<false>(pair,host,ready)
    }

    #[inline(always)]
    pub fn issue_specialized<const EMPTY: bool>(&mut self, pair: &MicroPair, host: &mut impl VuHost, ready: u64) -> Option<VuStop> {
        debug_assert!(!EMPTY || pair.empty_lower());
        let mask = self.pair_mask();
        let pc = self.tpc & mask;
        let MicroPair { uw, lw, upper: up, lower: lo, .. } = *pair;
        let ibit = uw & I_BIT != 0;
        if EMPTY {
            self.cycle=self.cycle.max(ready);
        } else {
            self.cycle+=self.wait_stall(ready.max(self.cycle), &lo);
        }
        self.settle();
        let issue = self.cycle;
        if ibit && IBIT_UPPER_SEES_NEW_I {
            self.i = lw;
        }
        let out = if matches!(up, Upper::Nop) { UpOut::NONE } else { self.upper_compute(&up) };
        let mut target = None;
        let previous_kick = self.pending_kick.take();
        if ibit {
            self.i = lw;
        } else if !EMPTY && !matches!(lo, Lower::Nop) {
            target = self.exec_lower(lo, issue, pc, &out, host);
        }
        self.commit_upper(&out, issue);
        if let Some(addr) = previous_kick {
            self.send_kick(addr, host);
        }
        if self.kick_pending() && (self.ending || (uw & D_BIT != 0 && self.de) || (uw & T_BIT != 0 && self.te)) {
            self.finish_kick(host);
        }
        self.cycle += 1;
        let next = self.branch.take().unwrap_or(pc + 1) & mask;
        if let Some(t) = target {
            self.branch = Some(t & mask);
        }
        self.tpc = next;
        if uw & M_BIT != 0 {
            self.m_sync = true;
        }
        if self.ending {
            // Assumption: results still in flight when a program ends
            // land at once.
            self.ending = false;
            self.running = false;
            self.branch = None;
            self.drain();
            return Some(VuStop::Ended);
        }
        if uw & E_BIT != 0 {
            self.ending = true;
        }
        if uw & D_BIT != 0 && self.de {
            self.running = false;
            return Some(VuStop::DBit);
        }
        if uw & T_BIT != 0 && self.te {
            self.running = false;
            return Some(VuStop::TBit);
        }
        None
    }

    // ---- pipeline -------------------------------------------------------

    #[inline]
    fn ready_at(&self, reg: u8, mask: u8) -> u64 {
        if reg == 0 {
            return 0;
        }
        let r = &self.vf_ready[reg as usize];
        // XYZ and XY dominate vertex transforms and texture coordinates.
        if mask == 14 { return r[0].max(r[1]).max(r[2]); }
        if mask == 12 { return r[0].max(r[1]); }
        if mask == 15 { return r[0].max(r[1]).max(r[2].max(r[3])); }
        if mask.is_power_of_two() && mask <= 8 { return r[3 - mask.trailing_zeros() as usize]; }
        (0..4u8)
            .filter(|&f| mask & fbit(f) != 0)
            .map(|f| r[f as usize])
            .max()
            .unwrap_or(0)
    }

    /// Stall cycles before a pair can issue at the current cycle.
    fn stall_for(&self, up: &Upper, lo: &Lower) -> u64 {
        let [a,b] = upper_srcs(up);
        let [c,d] = lower_srcs(lo);
        self.source_stall([a,b,c,d], lo)
    }

    #[inline]
    fn source_stall(&self, sources: [(u8, u8); 4], lo: &Lower) -> u64 {
        let mut until = self.cycle;
        for (r, m) in sources {
            until = until.max(self.ready_at(r, m));
        }
        self.wait_stall(until, lo)
    }

    #[inline]
    fn wait_stall(&self, mut until: u64, lo: &Lower) -> u64 {
        match lo {
            Lower::Div { .. } | Lower::Sqrt { .. } | Lower::Rsqrt { .. } | Lower::Waitq => {
                if let Some(q) = self.q_pend.get() {
                    until = until.max(q.due);
                }
            }
            Lower::Efu { .. } if self.unit == 1 => {
                // Throughput = latency - 1: the next may issue one cycle
                // before the previous result lands.
                if let Some(&PSlot { due, .. }) = self.p_pend.last() {
                    until = until.max(due - 1);
                }
            }
            Lower::Waitp => {
                if let Some(&PSlot { due, .. }) = self.p_pend.last() {
                    until = until.max(due);
                }
            }
            _ => {}
        }
        until - self.cycle
    }

    /// Lands every result due at or before the current cycle.
    #[inline]
    fn settle(&mut self) {
        self.absorb();
        let now = self.cycle;
        while self.flag_q.front().is_some_and(|e| e.due <= now) {
            let ev = self.flag_q.pop_front().unwrap();
            apply_ev(&mut self.mac, &mut self.status, &mut self.clip, ev);
        }
        self.settle_scalars(now);
    }

    #[inline]
    fn settle_scalars(&mut self, now:u64) {
        if let Some(q) = self.q_pend.get()
            && q.due <= now
        {
            apply_q(&mut self.q, &mut self.status, q);
            self.q_pend = QSlot::default();
        }
        while let Some(v) = self.p_pend.land(now) { self.p = v; }
    }

    /// Lands everything in flight now.
    pub fn drain(&mut self) {
        self.absorb();
        for ev in self.flag_q.drain(..) {
            apply_ev(&mut self.mac, &mut self.status, &mut self.clip, ev);
        }
        if let Some(q) = std::mem::take(&mut self.q_pend).get() {
            apply_q(&mut self.q, &mut self.status, q);
        }
        if let Some(last) = self.p_pend.last() {
            self.p = last.val;
        }
        self.p_pend = PQueue::default();
        self.vf_ready = [[0; 4]; 32];
    }

    /// (MAC, status, clip, Q, P) with everything in flight landed,
    /// without changing the unit.
    fn drained_view(&self) -> (u16, u16, u32, u32, u32) {
        if self.late_len != 0 { return self.landed().drained_view(); }
        let (mut mac, mut status, mut clip, mut q) = (self.mac, self.status, self.clip, self.q);
        for &ev in &self.flag_q {
            apply_ev(&mut mac, &mut status, &mut clip, ev);
        }
        if let Some(p) = self.q_pend.get() {
            apply_q(&mut q, &mut status, p);
        }
        let p = self.p_pend.last().map_or(self.p, |p| p.val);
        (mac, status, clip, q, p)
    }

    /// A copy without held back flag records.
    #[cold]
    fn landed(&self) -> Self {
        let mut v = self.clone();
        v.absorb();
        v
    }

    /// Cycles until every result in flight has landed (0 when settled).
    pub fn pending_cycles(&self) -> u64 {
        if self.late_len != 0 { return self.landed().pending_cycles(); }
        let mut until = self.cycle;
        for r in &self.vf_ready {
            for &d in r {
                until = until.max(d);
            }
        }
        for e in &self.flag_q {
            until = until.max(e.due);
        }
        if let Some(q) = self.q_pend.get() {
            until = until.max(q.due);
        }
        if let Some(p) = self.p_pend.last() {
            until = until.max(p.due);
        }
        until - self.cycle
    }

    // ---- upper ----------------------------------------------------------

    #[inline(always)]
    fn upper_compute(&self, up: &Upper) -> UpOut {
        #[cfg(target_arch="x86_64")]
        if self.packed_math && !matches!(up, Upper::Arith { op: Fmac::Add, src: Src::I, .. }) {
            if let Upper::Arith { op, src, acc, dest, fd, fs, ft } = *up {
                if op.flags() && dest != 0 {
                    let a = self.vf[fs as usize];
                    let b = self.vf[ft as usize];
                    let rhs = match src {
                        Src::Ft => b,
                        Src::Bc(c) => [b[c as usize];4],
                        Src::Q => [self.q;4],
                        Src::I => [self.i;4],
                    };
                    let packed = packed_result(op, a, rhs, self.acc, dest);
                    if let Some((vals,mac)) = packed {
                        return UpOut { dst: if acc { Dst::Acc } else { Dst::Vf(fd) },
                            mask: dest, vals, mac: Some(mac), clip: None };
                    }
                }
            }
        }
        self.upper_general(up)
    }

    fn upper_general(&self, up: &Upper) -> UpOut {
        match *up {
            Upper::Arith {
                op,
                src,
                acc,
                dest,
                fd,
                fs,
                ft,
            } => {
                let a = self.vf[fs as usize];
                let b = self.vf[ft as usize];
                #[cfg(target_arch = "x86_64")]
                if dest.count_ones() >= 2 && matches!(op,Fmac::Max | Fmac::Mini) {
                    let rhs = match src {
                        Src::Ft => b,
                        Src::Bc(c) => [b[c as usize];4],
                        Src::Q => [self.q;4],
                        Src::I => [self.i;4],
                    };
                    return UpOut { dst: if acc { Dst::Acc } else { Dst::Vf(fd) },
                        mask: dest, vals: packed_extrema(a,rhs,matches!(op,Fmac::Max)),
                        mac: None, clip: None };
                }
                let mut vals = [0u32; 4];
                let mut mac = 0u16;
                for f in 0..4 {
                    if dest & fbit(f as u8) == 0 {
                        continue;
                    }
                    let bv = match src {
                        Src::Ft => b[f],
                        Src::Bc(c) => b[c as usize],
                        Src::Q => self.q,
                        Src::I => self.i,
                    };
                    let r = match op {
                        Fmac::Add if matches!(src, Src::I) => {
                            float::add_immediate(a[f], bv)
                        }
                        Fmac::Add => float::add(a[f], bv),
                        Fmac::Sub => float::sub(a[f], bv),
                        Fmac::Mul => float::mul(a[f], bv),
                        Fmac::Madd => float::madd(self.acc[f], a[f], bv),
                        Fmac::Msub => float::msub(self.acc[f], a[f], bv),
                        Fmac::Max => FRes::plain(float::max(a[f], bv)),
                        Fmac::Mini => FRes::plain(float::min(a[f], bv)),
                    };
                    vals[f] = r.v;
                    mac |= mac_bits(f, &r);
                }
                UpOut {
                    dst: if acc { Dst::Acc } else { Dst::Vf(fd) },
                    mask: dest,
                    vals,
                    mac: op.flags().then_some(mac),
                    clip: None,
                }
            }
            Upper::Opmula { fs, ft } | Upper::Opmsub { fs, ft, .. } => {
                let a = self.vf[fs as usize];
                let b = self.vf[ft as usize];
                let pairs = [(a[1], b[2]), (a[2], b[0]), (a[0], b[1])];
                let msub = matches!(up, Upper::Opmsub { .. });
                #[cfg(target_arch="x86_64")]
                if self.packed_math {
                    let lhs=[a[1],a[2],a[0],0];
                    let rhs=[b[2],b[0],b[1],0];
                    let acc=[self.acc[0],self.acc[1],self.acc[2],0];
                    let op=if msub { Fmac::Msub } else { Fmac::Mul };
                    if let Some((vals,mac))=packed_result(op,lhs,rhs,acc,14) {
                        let dst=match *up { Upper::Opmsub{fd,..}=>Dst::Vf(fd), _=>Dst::Acc };
                        return UpOut { dst, mask:14, vals, mac:Some(mac), clip:None };
                    }
                }
                let mut vals = [0u32; 4];
                let mut mac = 0u16;
                for f in 0..3 {
                    let (x, y) = pairs[f];
                    let r = if msub {
                        float::msub(self.acc[f], x, y)
                    } else {
                        float::mul(x, y)
                    };
                    vals[f] = r.v;
                    mac |= mac_bits(f, &r);
                }
                let dst = match *up {
                    Upper::Opmsub { fd, .. } => Dst::Vf(fd),
                    _ => Dst::Acc,
                };
                UpOut {
                    dst,
                    mask: 0xE,
                    vals,
                    mac: Some(mac),
                    clip: None,
                }
            }
            Upper::Abs { dest, ft, fs } => self.unary(dest, ft, fs, |x| x & float::MAX),
            Upper::Ftoi { n, dest, ft, fs } => {
                self.unary(dest, ft, fs, |x| float::ftoi(x, n as u32))
            }
            Upper::Itof { n, dest, ft, fs } => {
                self.unary(dest, ft, fs, |x| float::itof(x, n as u32))
            }
            Upper::Clip { fs, ft } => {
                let a = self.vf[fs as usize];
                let w = float::mag(self.vf[ft as usize][3]);
                let mut bits = 0u32;
                for c in 0..3 {
                    if float::mag(a[c]) > w {
                        let b = if a[c] & float::SIGN != 0 { 2 } else { 1 };
                        bits |= b << (2 * c);
                    }
                }
                UpOut {
                    clip: Some(bits),
                    ..UpOut::NONE
                }
            }
            Upper::Nop | Upper::Invalid(_) => UpOut::NONE,
        }
    }

    fn unary(&self, dest: u8, ft: u8, fs: u8, f: impl Fn(u32) -> u32) -> UpOut {
        let a = self.vf[fs as usize];
        let mut vals = [0u32; 4];
        for k in 0..4 {
            if dest & fbit(k as u8) != 0 {
                vals[k] = f(a[k]);
            }
        }
        UpOut {
            dst: Dst::Vf(ft),
            mask: dest,
            vals,
            mac: None,
            clip: None,
        }
    }

    #[inline(always)]
    fn commit_upper(&mut self, o: &UpOut, issue: u64) {
        self.settled = issue + FMAC_LATENCY;
        match o.dst {
            Dst::Vf(r) if r != 0 && o.mask == 15 => {
                self.vf[r as usize] = o.vals;
                self.vf_ready[r as usize] = [issue + FMAC_LATENCY; 4];
            }
            Dst::Acc if o.mask == 15 => self.acc = o.vals,
            Dst::Vf(r) if r != 0 && o.mask == 14 => {
                self.vf[r as usize][..3].copy_from_slice(&o.vals[..3]);
                self.vf_ready[r as usize][..3].fill(issue + FMAC_LATENCY);
            }
            Dst::Acc if o.mask == 14 => self.acc[..3].copy_from_slice(&o.vals[..3]),
            Dst::Vf(r) if r != 0 => {
                for f in 0..4 {
                    if o.mask & fbit(f as u8) != 0 {
                        self.vf[r as usize][f] = o.vals[f];
                        self.vf_ready[r as usize][f] = issue + FMAC_LATENCY;
                    }
                }
            }
            Dst::Acc => {
                for f in 0..4 {
                    if o.mask & fbit(f as u8) != 0 {
                        self.acc[f] = o.vals[f];
                    }
                }
            }
            _ => {}
        }
        if let Some(m) = o.mac {
            self.flag_q.push_back(FlagEv {
                due: issue + FLAG_LATENCY,
                kind: EV_MAC,
                val: m as u32,
            });
        }
        if let Some(c) = o.clip {
            self.flag_q.push_back(FlagEv {
                due: issue + FLAG_LATENCY,
                kind: EV_CLIP,
                val: c,
            });
        }
    }

    // ---- lower ----------------------------------------------------------

    /// Writes a lower-pipe VF result. Fields the upper instruction of the
    /// same pair writes are skipped: the upper result has priority when
    /// both name the same register (assumption for the field-wise form:
    /// only the overlapping fields of the lower write are dropped).
    fn lower_vf(&mut self, reg: u8, mask: u8, vals: [u32; 4], issue: u64, up: &UpOut) {
        if reg == 0 {
            return;
        }
        self.settled = issue + FMAC_LATENCY;
        let mask = if up.dst == Dst::Vf(reg) {
            mask & !up.mask
        } else {
            mask
        };
        for f in 0..4 {
            if mask & fbit(f as u8) != 0 {
                self.vf[reg as usize][f] = vals[f];
                self.vf_ready[reg as usize][f] = issue + FMAC_LATENCY;
            }
        }
    }

    #[inline]
    fn set_vi(&mut self, r: u8, v: u16) {
        if r != 0 {
            self.vi[r as usize] = v;
        }
    }

    fn vu1_window(&self, addr: u32) -> Option<u16> {
        if self.unit != 0 {
            return None;
        }
        let a = addr % VU0_ADDR_SPACE;
        VU1_WINDOW.contains(&a).then_some(a as u16)
    }

    /// Reads the quadword at `addr` (quadwords, wrapped).
    pub fn load_qw(&self, addr: u32, host: &mut impl VuHost) -> [u32; 4] {
        if let Some(a) = self.vu1_window(addr) {
            return host.vu1_read(a);
        }
        let base = ((addr & self.qw_mask()) * 16) as usize;
        [0, 1, 2, 3].map(|f| rd32(&self.data, base + 4 * f))
    }

    /// Writes the fields of `mask` at `addr` (quadwords, wrapped).
    pub fn store_qw(&mut self, addr: u32, v: [u32; 4], mask: u8, host: &mut impl VuHost) {
        if let Some(a) = self.vu1_window(addr) {
            let mut cur = host.vu1_read(a);
            for f in 0..4 {
                if mask & fbit(f as u8) != 0 {
                    cur[f] = v[f];
                }
            }
            host.vu1_write(a, cur);
            return;
        }
        let base = ((addr & self.qw_mask()) * 16) as usize;
        for f in 0..4 {
            if mask & fbit(f as u8) != 0 {
                wr32(&mut self.data, base + 4 * f, v[f]);
            }
        }
    }

    /// Integer load: the lower 16 bits of the first field named by `dest`
    /// (assumption: x first when several are named; none named = no load).
    fn int_load(&mut self, dest: u8, it: u8, addr: u32, host: &mut impl VuHost) {
        if let Some(f) = (0..4u8).find(|&f| dest & fbit(f) != 0) {
            let v = self.load_qw(addr, host)[f as usize];
            self.set_vi(it, v as u16);
        }
    }

    fn exec_lower(
        &mut self,
        lo: Lower,
        issue: u64,
        pc: u32,
        up: &UpOut,
        host: &mut impl VuHost,
    ) -> Option<u32> {
        let vi = |s: &Self, r: u8| s.vi[r as usize];
        let addr = |s: &Self, r: u8, imm: i16| (vi(s, r) as i32).wrapping_add(imm as i32) as u32;
        match lo {
            Lower::Nop | Lower::Invalid(_) | Lower::Waitq | Lower::Waitp => {}
            Lower::Lq { dest, ft, is, imm } => {
                self.mark(addr(self, is, imm), issue, false);
                let v = self.load_qw(addr(self, is, imm), host);
                self.lower_vf(ft, dest, v, issue, up);
            }
            Lower::Sq { dest, fs, it, imm } => {
                self.mark(addr(self, it, imm), issue, true);
                let v = self.vf[fs as usize];
                self.store_qw(addr(self, it, imm), v, dest, host);
            }
            Lower::Ilw { dest, it, is, imm } => {
                let a = addr(self, is, imm);
                self.mark(a, issue, false);
                self.int_load(dest, it, a, host);
            }
            Lower::Isw { dest, it, is, imm } => {
                let a = addr(self, is, imm);
                self.mark(a, issue, true);
                let v = vi(self, it) as u32;
                self.store_qw(a, [v; 4], dest, host);
            }
            Lower::Ilwr { dest, it, is } => {
                let a = vi(self, is) as u32;
                self.mark(a, issue, false);
                self.int_load(dest, it, a, host);
            }
            Lower::Iswr { dest, it, is } => {
                let a = vi(self, is) as u32;
                self.mark(a, issue, true);
                let v = vi(self, it) as u32;
                self.store_qw(a, [v; 4], dest, host);
            }
            Lower::Iaddiu { it, is, imm } => self.set_vi(it, vi(self, is).wrapping_add(imm)),
            Lower::Isubiu { it, is, imm } => self.set_vi(it, vi(self, is).wrapping_sub(imm)),
            Lower::Iaddi { it, is, imm } => self.set_vi(it, vi(self, is).wrapping_add(imm as u16)),
            Lower::Ialu { op, id, is, it } => {
                let (a, b) = (vi(self, is), vi(self, it));
                let v = match op {
                    IOp::Add => a.wrapping_add(b),
                    IOp::Sub => a.wrapping_sub(b),
                    IOp::And => a & b,
                    IOp::Or => a | b,
                };
                self.set_vi(id, v);
            }
            Lower::Fc { op, imm } => {
                let c = self.clip & 0xFF_FFFF;
                match op {
                    FcOp::Set => self.clip = imm,
                    FcOp::Eq => self.vi[1] = (c == imm) as u16,
                    FcOp::And => self.vi[1] = (c & imm != 0) as u16,
                    FcOp::Or => self.vi[1] = ((c | imm) == 0xFF_FFFF) as u16,
                }
            }
            Lower::Fcget { it } => self.set_vi(it, (self.clip & 0xFFF) as u16),
            Lower::Fs { op, it, imm } => {
                let s = self.status & 0xFFF;
                let v = match op {
                    FlOp::Eq => (s == imm) as u16,
                    FlOp::And => s & imm,
                    FlOp::Or => s | imm,
                };
                self.set_vi(it, v);
            }
            Lower::Fsset { imm } => self.status = (self.status & 0x3F) | (imm & 0xFC0),
            Lower::Fm { op, it, is } => {
                let (m, b) = (self.mac, vi(self, is));
                let v = match op {
                    FlOp::Eq => (m == b) as u16,
                    FlOp::And => m & b,
                    FlOp::Or => m | b,
                };
                self.set_vi(it, v);
            }
            Lower::Br { cond, it, is, imm } => {
                let read = |r| {
                    if r != 0 && self.lqi_clock == issue && self.lqi_reg == r {
                        self.lqi_base
                    } else {
                        vi(self, r)
                    }
                };
                let (a, b) = (read(is), read(it));
                let s = a as i16;
                let taken = match cond {
                    Cond::Always => true,
                    Cond::Eq => a == b,
                    Cond::Ne => a != b,
                    Cond::Ltz => s < 0,
                    Cond::Gtz => s > 0,
                    Cond::Lez => s <= 0,
                    Cond::Gez => s >= 0,
                };
                if taken {
                    return Some((pc as i32 + 1 + imm as i32) as u32);
                }
            }
            Lower::Bal { it, imm } => {
                self.set_vi(it, ((pc + 2) & self.pair_mask()) as u16);
                return Some((pc as i32 + 1 + imm as i32) as u32);
            }
            Lower::Jr { is } => return Some(vi(self, is) as u32),
            Lower::Jalr { it, is } => {
                let t = vi(self, is) as u32;
                self.set_vi(it, ((pc + 2) & self.pair_mask()) as u16);
                return Some(t);
            }
            Lower::Move { dest, ft, fs } => {
                let v = self.vf[fs as usize];
                self.lower_vf(ft, dest, v, issue, up);
            }
            Lower::Mr32 { dest, ft, fs } => {
                let v = self.vf[fs as usize];
                self.lower_vf(ft, dest, [v[1], v[2], v[3], v[0]], issue, up);
            }
            Lower::Lqi { dest, ft, is } => {
                if self.lqi_clock != issue || self.lqi_reg != is {
                    self.lqi_base = vi(self, is);
                }
                self.lqi_clock = issue + 1;
                self.lqi_reg = is;
                self.mark(vi(self, is) as u32, issue, false);
                let v = self.load_qw(vi(self, is) as u32, host);
                self.lower_vf(ft, dest, v, issue, up);
                self.set_vi(is, vi(self, is).wrapping_add(1));
            }
            Lower::Lqd { dest, ft, is } => {
                self.set_vi(is, vi(self, is).wrapping_sub(1));
                self.mark(vi(self, is) as u32, issue, false);
                let v = self.load_qw(vi(self, is) as u32, host);
                self.lower_vf(ft, dest, v, issue, up);
            }
            Lower::Sqi { dest, fs, it } => {
                self.mark(vi(self, it) as u32, issue, true);
                let v = self.vf[fs as usize];
                self.store_qw(vi(self, it) as u32, v, dest, host);
                self.set_vi(it, vi(self, it).wrapping_add(1));
            }
            Lower::Sqd { dest, fs, it } => {
                self.set_vi(it, vi(self, it).wrapping_sub(1));
                self.mark(vi(self, it) as u32, issue, true);
                let v = self.vf[fs as usize];
                self.store_qw(vi(self, it) as u32, v, dest, host);
            }
            Lower::Div { fs, fsf, ft, ftf } => {
                let d = float::div(
                    self.vf[fs as usize][fsf as usize],
                    self.vf[ft as usize][ftf as usize],
                );
                self.start_fdiv(d, issue + DIV_LATENCY);
            }
            Lower::Sqrt { ft, ftf } => {
                let d = float::sqrt(self.vf[ft as usize][ftf as usize]);
                self.start_fdiv(d, issue + SQRT_LATENCY);
            }
            Lower::Rsqrt { fs, fsf, ft, ftf } => {
                let d = float::rsqrt(
                    self.vf[fs as usize][fsf as usize],
                    self.vf[ft as usize][ftf as usize],
                );
                self.start_fdiv(d, issue + RSQRT_LATENCY);
            }
            Lower::Mtir { it, fs, fsf } => {
                self.set_vi(it, self.vf[fs as usize][fsf as usize] as u16)
            }
            Lower::Mfir { dest, ft, is } => {
                let v = vi(self, is) as i16 as i32 as u32;
                self.lower_vf(ft, dest, [v; 4], issue, up);
            }
            Lower::Rnext { dest, ft } => {
                self.r = rnext_step(self.r);
                let v = self.r;
                self.lower_vf(ft, dest, [v; 4], issue, up);
            }
            Lower::Rget { dest, ft } => {
                let v = self.r;
                self.lower_vf(ft, dest, [v; 4], issue, up);
            }
            Lower::Rinit { fs, fsf } => {
                self.r = float::ONE | (self.vf[fs as usize][fsf as usize] & 0x7F_FFFF);
            }
            Lower::Rxor { fs, fsf } => {
                self.r = float::ONE | ((self.r ^ self.vf[fs as usize][fsf as usize]) & 0x7F_FFFF);
            }
            Lower::Mfp { dest, ft } => {
                let v = self.p;
                self.lower_vf(ft, dest, [v; 4], issue, up);
            }
            Lower::Xtop { it } => {
                // Assumption: VU0 has no TOP; XTOP reads 0 there.
                let v = if self.unit == 1 { self.top & 0x3FF } else { 0 };
                self.set_vi(it, v);
            }
            Lower::Xitop { it } => {
                let m = if self.unit == 1 { 0x3FF } else { 0xFF };
                self.set_vi(it, self.itop & m);
            }
            Lower::Xgkick { is } => {
                // Assumption: XGKICK on VU0 (no GIF path) does nothing.
                if self.unit == 1 {
                    self.queue_kick(vi(self, is) as u16);
                }
            }
            Lower::Efu { op, fs, fsf } => {
                // Assumption: VU0 has no EFU; its EFU opcodes do nothing.
                if self.unit == 1 {
                    let v = efu::eval(op, self.vf[fs as usize], fsf as usize);
                    self.p_pend.push(issue + op.latency(), v);
                }
            }
        }
        None
    }

    /// Model the PATH1 transfer as one snapshot after the next issue.
    /// The last quadword may still be under construction at XGKICK.
    pub fn queue_kick(&mut self, addr: u16) {
        debug_assert!(self.unit == 1 && self.pending_kick.is_none());
        self.pending_kick = Some(addr & 1023);
    }

    pub fn kick_pending(&self) -> bool { self.pending_kick.is_some() }

    /// A stop in the kick pair leaves no subsequent pair to issue.
    pub fn finish_kick(&mut self, host: &mut impl VuHost) {
        if let Some(addr) = self.pending_kick.take() {
            self.send_kick(addr, host);
        }
    }

    fn send_kick(&mut self, addr: u16, host: &mut impl VuHost) {
        let n = host.xgkick_at(&self.data, addr, self.pair_start);
        if let Some(t) = &mut self.touch {
            for k in 0..n {
                t.read[((addr as u32 + k) & 1023) as usize] = self.pair_start;
            }
        }
    }

    fn start_fdiv(&mut self, d: float::Div, due: u64) {
        let sflags = (d.invalid as u16) << 4 | (d.div0 as u16) << 5;
        self.q_pend = QSlot::put(Some(QPend {
            due,
            val: d.v,
            sflags,
        }));
    }

    // ---- macro mode -----------------------------------------------------

    /// Executes one COP2 instruction with the CO bit set (opcode 0x12,
    /// bit 25) as fetched by the EE and returns its cycle cost (1 + the
    /// stall cycles). VU0 data accesses to the VU1 window read zero /
    /// are dropped here; use [`Vu::macro_op_with`] to route them.
    ///
    /// Encodings (EE Core Instruction Set Manual, COP2 macro
    /// instructions; VU User's Manual, "Macro Instruction Reference"):
    /// bits 24-0 equal the micro upper-word encodings for funct 0x00-0x2F
    /// (VADD..VMINI, all bc / q / i forms, VOPMSUB) and for the second
    /// table under funct 0x3C-0x3F with code 0x00-0x2F (VADDA..,
    /// VITOF / VFTOI, VABS, VCLIP, VOPMULA, VNOP); funct 0x30 VIADD,
    /// 0x31 VISUB, 0x32 VIADDI, 0x34 VIAND, 0x35 VIOR equal the lower
    /// register form; 0x38 VCALLMS (imm15 in bits 20-6, start address in
    /// pairs), 0x39 VCALLMSR (start at CMSAR0); second-table codes
    /// 0x30-0x43 equal the lower extended form: VMOVE, VMR32, VLQI, VSQI,
    /// VLQD, VSQD, VDIV, VSQRT, VRSQRT, VWAITQ, VMTIR, VMFIR, VILWR,
    /// VISWR, VRNEXT, VRGET, VRINIT, VRXOR. Anything else costs 1 cycle
    /// and does nothing. QMFC2 / QMTC2 / CFC2 / CTC2 / BC2x / LQC2 / SQC2
    /// are EE-side (they move data; use [`Vu::vf`], [`Vu::cfc2`],
    /// [`Vu::ctc2`]). The caller must not issue these while VU0 runs in
    /// micro mode (the EE waits for it; see [`Vu::running`]).
    pub fn macro_op(&mut self, op: u32) -> u32 {
        self.macro_op_with(op, &mut NullHost)
    }

    /// [`Vu::macro_op`] with a host for the VU1 register window.
    pub fn macro_op_with(&mut self, op: u32, host: &mut impl VuHost) -> u32 {
        if op >> 25 != (0x12 << 1 | 1) {
            return 1;
        }
        let low = op & 0x01FF_FFFF;
        let (up, lo) = match op & 0x3F {
            0x00..=0x2F => (decode_upper(low), Lower::Nop),
            0x30 | 0x31 | 0x32 | 0x34 | 0x35 => (Upper::Nop, decode::decode_lower_reg(low)),
            0x38 => {
                self.start((op >> 6) & 0x7FFF);
                return 1;
            }
            0x39 => {
                self.start(self.cmsar0 as u32);
                return 1;
            }
            0x3C..=0x3F => {
                let code = ((op >> 6) & 0x1F) << 2 | (op & 3);
                match code {
                    0x00..=0x2F => (decode_upper(low), Lower::Nop),
                    0x30..=0x43 => (Upper::Nop, decode::decode_lower_reg(low)),
                    _ => return 1,
                }
            }
            _ => return 1,
        };
        let stall = self.stall_for(&up, &lo);
        self.cycle += stall;
        self.settle();
        let issue = self.cycle;
        let out = self.upper_compute(&up);
        self.exec_lower(lo, issue, 0, &out, host);
        self.commit_upper(&out, issue);
        self.cycle += 1;
        (1 + stall) as u32
    }

    /// Execute a contiguous run inside the VU crate. The last operation
    /// can stall beyond the slice just as a single interpreter step can.
    pub fn issue_run(&mut self, ops: &[Macro], budget:u32) -> (u32,u32) {
        let start=self.cycle;
        let mut count=0;
        for op in ops {
            if self.cycle-start >= budget as u64 { break; }
            self.issue_macro(op);
            count+=1;
        }
        (count,(self.cycle-start) as u32)
    }

    #[inline]
    pub fn issue_macro(&mut self, op: &Macro) -> u32 {
        let start = self.cycle;
        match op {
            Macro::Upper(up) => return self.issue_upper(up),
            Macro::Lower(lo @ (Lower::Move { dest, ft, fs } | Lower::Mr32 { dest, ft, fs })) => {
                let rotate = matches!(lo, Lower::Mr32 { .. });
                let mask = if rotate { mr32_src(*dest) } else { *dest };
                self.cycle = start.max(self.ready_at(*fs, mask));
                self.settle();
                let mut v = self.vf[*fs as usize];
                if rotate { v.rotate_left(1); }
                self.lower_vf(*ft, *dest, v, self.cycle, &UpOut::NONE);
            }
            Macro::Lower(lo) => {
                self.cycle += self.stall_for(&Upper::Nop, lo);
                self.settle();
                self.exec_lower(*lo, self.cycle, 0, &UpOut::NONE, &mut NullHost);
            }
        }
        self.cycle += 1;
        (self.cycle - start) as u32
    }

    /// Execute an already decoded upper-pipe macro with no lower operation.
    /// The caller checks micro mode and synchronizes the EE clock at entry.
    #[inline]
    pub fn issue_upper(&mut self, up: &Upper) -> u32 {
        let [(a,m),(b,n)] = upper_srcs(up);
        let start = self.cycle;
        self.cycle = start.max(self.ready_at(a,m)).max(self.ready_at(b,n));
        self.settle();
        let out = self.upper_compute(up);
        self.commit_upper(&out, self.cycle);
        self.cycle += 1;
        (self.cycle - start) as u32
    }

    /// CFC2: control registers 0-15 (VI), 16 status, 17 MAC, 18 clipping,
    /// 20 R, 21 I, 22 Q, 26 TPC, 27 CMSAR0. Results in flight are seen as
    /// landed (assumption: the EE interlocks on COP2 control reads). 28
    /// FBRST, 29 VPU-STAT and 31 CMSAR1 belong to the system (they span
    /// both units) and read 0 here, like the reserved numbers.
    pub fn cfc2(&self, reg: u32) -> u32 {
        let (mac, status, clip, q, _) = self.drained_view();
        match reg {
            0..=15 => self.vi[reg as usize] as u32,
            // VI19 is the VU implementation ID register and is read-only.
            19 => 0x2E30,
            // VI24 is a read-only control alias with a fixed lane pattern.
            24 => 0x0C0C,
            16 => status as u32,
            17 => mac as u32,
            18 => clip,
            // CFC2 exposes R's writable fraction; the unit's internal
            // arithmetic keeps the implicit 1.0 exponent separately.
            20 => self.r & 0x7F_FFFF,
            21 => self.i,
            22 => q,
            26 => self.tpc,
            27 => self.cmsar0 as u32,
            _ => 0,
        }
    }

    /// CTC2 for the unit-local control registers (see [`Vu::cfc2`]). The
    /// pipeline is drained first. VI0, MAC (17) and TPC (26) are read
    /// only; status keeps bits 5-0 and takes the sticky bits 11-6
    /// (assumption: like FSSET); R keeps its 0x3F80_0000 exponent
    /// (assumption: like RINIT).
    pub fn ctc2(&mut self, reg: u32, v: u32) {
        self.drain();
        match reg {
            1..=15 => self.vi[reg as usize] = v as u16,
            16 => self.status = (self.status & 0x3F) | (v as u16 & 0xFC0),
            18 => self.clip = v & 0xFF_FFFF,
            20 => self.r = float::ONE | (v & 0x7F_FFFF),
            21 => self.i = v,
            22 => self.q = v,
            27 => self.cmsar0 = v as u16,
            _ => {}
        }
    }

    /// VU1's registers as VU0 sees them at data quadwords 0x400-0x43F
    /// (`qaddr` low 6 bits): 0x400-0x41F VF00-VF31, 0x420-0x42F VI00-VI15
    /// (in x, zero-extended), 0x420 + n for control register n >= 16:
    /// 0x430 status, 0x431 MAC, 0x432 clipping, 0x434 R, 0x435 I,
    /// 0x436 Q, 0x437 P, 0x43A TPC (in x); the rest reads 0. A host
    /// implements [`VuHost::vu1_read`] with this on VU1.
    pub fn reg_read(&self, qaddr: u16) -> [u32; 4] {
        let n = (qaddr & 0x3F) as usize;
        match n {
            0..=31 => self.vf[n],
            32..=47 => [self.vi[n - 32] as u32, 0, 0, 0],
            55 => [self.drained_view().4, 0, 0, 0],
            59 => [0; 4],
            _ => [self.cfc2((n - 32) as u32), 0, 0, 0],
        }
    }

    /// Writes for [`Vu::reg_read`]'s map: VF01-VF31, VI01-VI15, and the
    /// control registers writable through [`Vu::ctc2`] plus P (0x437).
    pub fn reg_write(&mut self, qaddr: u16, v: [u32; 4]) {
        let n = (qaddr & 0x3F) as usize;
        match n {
            0 => {}
            1..=31 => self.vf[n] = v,
            32..=47 => self.ctc2((n - 32) as u32, v[0] & 0xFFFF),
            55 => {
                self.drain();
                self.p = v[0];
            }
            59 => {}
            _ => self.ctc2((n - 32) as u32, v[0]),
        }
    }

    // ---- savestate ------------------------------------------------------

    const STATE_VERSION: u8 = 3;

    /// Saves registers, memories and the whole pipeline state.
    pub fn save(&self, w: &mut Writer) {
        if self.behind != 0 { return self.landed().save(w); }
        // Keep the existing layout unless a transfer is in flight.
        let pending = self.running && self.lqi_reg != 0 && self.lqi_clock == self.cycle;
        w.u8(if self.kick_pending() { Self::STATE_VERSION } else if pending { 2 } else { 1 });
        w.u8(self.unit);
        for r in &self.vf {
            for &x in r {
                w.u32(x);
            }
        }
        w.u16s(&self.vi);
        for &x in &self.acc {
            w.u32(x);
        }
        for x in [self.q, self.p, self.i, self.r, self.clip, self.tpc] {
            w.u32(x);
        }
        w.u16(self.mac);
        w.u16(self.status);
        w.u16(self.cmsar0);
        w.u16(self.top);
        w.u16(self.itop);
        w.bool(self.de);
        w.bool(self.te);
        w.bool(self.m_sync);
        w.u64(self.cycle);
        w.bool(self.running);
        w.bool(self.ending);
        w.bool(self.branch.is_some());
        w.u32(self.branch.unwrap_or(0));
        if let Some(addr) = self.pending_kick {
            w.u16(addr);
            w.bool(pending);
        }
        if pending {
            w.u8(self.lqi_reg);
            w.u16(self.lqi_base);
        }
        // A lane ready by now can no longer stall anything. Compiled code
        // skips publishing such clocks, so saves write them as 0.
        for r in &self.vf_ready {
            for &x in r {
                w.u64(if x <= self.cycle { 0 } else { x });
            }
        }
        w.bool(self.q_pend.get().is_some());
        let q = self.q_pend.get().unwrap_or(QPend {
            due: 0,
            val: 0,
            sflags: 0,
        });
        w.u64(q.due);
        w.u32(q.val);
        w.u16(q.sflags);
        w.u32(self.p_pend.live().len() as u32);
        for p in self.p_pend.live() {
            w.u64(p.due);
            w.u32(p.val);
        }
        w.u32(self.flag_q.len() as u32);
        for e in &self.flag_q {
            w.u64(e.due);
            w.u8(e.kind);
            w.u32(e.val);
        }
        w.bytes(&self.micro);
        w.bytes(&self.data);
    }

    /// Loads what [`Vu::save`] wrote (into a unit of the same kind).
    pub fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        let version = r.u8()?;
        if !(1..=Self::STATE_VERSION).contains(&version) {
            return Err("VU savestate version mismatch".into());
        }
        if r.u8()? != self.unit {
            return Err("VU savestate is for the other unit".into());
        }
        for reg in self.vf.iter_mut() {
            for x in reg.iter_mut() {
                *x = r.u32()?;
            }
        }
        self.vf[0] = [0, 0, 0, float::ONE];
        r.u16s_into(&mut self.vi)?;
        self.vi[0] = 0;
        for x in self.acc.iter_mut() {
            *x = r.u32()?;
        }
        self.q = r.u32()?;
        self.p = r.u32()?;
        self.i = r.u32()?;
        self.r = r.u32()?;
        self.clip = r.u32()?;
        self.tpc = r.u32()?;
        self.mac = r.u16()?;
        self.status = r.u16()?;
        self.cmsar0 = r.u16()?;
        self.top = r.u16()?;
        self.itop = r.u16()?;
        self.de = r.bool()?;
        self.te = r.bool()?;
        self.m_sync = r.bool()?;
        self.cycle = r.u64()?;
        self.running = r.bool()?;
        self.ending = r.bool()?;
        let has_branch = r.bool()?;
        let b = r.u32()?;
        self.branch = has_branch.then_some(b);
        self.lqi_reg = 0;
        self.pending_kick = None;
        if version >= 3 {
            let addr = r.u16()?;
            if self.unit != 1 || !self.running || addr >= 1024 {
                return Err("invalid VU transfer".into());
            }
            self.pending_kick = Some(addr);
        }
        if version == 2 || (version >= 3 && r.bool()?) {
            self.lqi_clock = self.cycle;
            self.lqi_reg = r.u8()?;
            self.lqi_base = r.u16()?;
            if !(1..16).contains(&self.lqi_reg) {
                return Err("invalid VU load pointer".into());
            }
        }
        for reg in self.vf_ready.iter_mut() {
            for x in reg.iter_mut() {
                *x = r.u64()?;
            }
        }
        self.settled = self.vf_ready.iter().flatten().copied().max().unwrap_or(0);
        let has_q = r.bool()?;
        let q = QPend {
            due: r.u64()?,
            val: r.u32()?,
            sflags: r.u16()?,
        };
        self.q_pend = QSlot::put(has_q.then_some(q));
        let n = r.u32()? as usize;
        if n > 2 {
            return Err("VU savestate: bad EFU queue".into());
        }
        self.p_pend = PQueue::default();
        for _ in 0..n {
            self.p_pend.push(r.u64()?, r.u32()?);
        }
        let n = r.u32()? as usize;
        if n > 16 {
            return Err("VU savestate: bad flag queue".into());
        }
        self.flag_q.clear();
        self.late_len = 0;
        self.behind = 0;
        for _ in 0..n {
            self.flag_q.push_back(FlagEv {
                due: r.u64()?,
                kind: r.u8()?,
                val: r.u32()?,
            });
        }
        r.bytes_into(&mut self.micro)?;
        r.bytes_into(&mut self.data)?;
        Ok(())
    }
}

/// VF registers / fields an upper operation reads (register, field mask).
fn upper_srcs(u: &Upper) -> [(u8, u8); 2] {
    match *u {
        Upper::Arith {
            src, dest, fs, ft, ..
        } => [
            (fs, dest),
            match src {
                Src::Ft => (ft, dest),
                Src::Bc(c) => (ft, fbit(c)),
                Src::Q | Src::I => (0, 0),
            },
        ],
        Upper::Opmula { fs, ft } | Upper::Opmsub { fs, ft, .. } => [(fs, 0xE), (ft, 0xE)],
        Upper::Abs { dest, fs, .. }
        | Upper::Ftoi { dest, fs, .. }
        | Upper::Itof { dest, fs, .. } => [(fs, dest), (0, 0)],
        Upper::Clip { fs, ft } => [(fs, 0xE), (ft, 1)],
        Upper::Nop | Upper::Invalid(_) => [(0, 0); 2],
    }
}

/// VF registers / fields a lower operation reads.
fn lower_srcs(l: &Lower) -> [(u8, u8); 2] {
    match *l {
        Lower::Sq { dest, fs, .. }
        | Lower::Sqi { dest, fs, .. }
        | Lower::Sqd { dest, fs, .. }
        | Lower::Move { dest, fs, .. } => [(fs, dest), (0, 0)],
        Lower::Mr32 { dest, fs, .. } => [(fs, mr32_src(dest)), (0, 0)],
        Lower::Div { fs, fsf, ft, ftf } | Lower::Rsqrt { fs, fsf, ft, ftf } => {
            [(fs, fbit(fsf)), (ft, fbit(ftf))]
        }
        Lower::Sqrt { ft, ftf } => [(ft, fbit(ftf)), (0, 0)],
        Lower::Mtir { fs, fsf, .. } | Lower::Rinit { fs, fsf } | Lower::Rxor { fs, fsf } => {
            [(fs, fbit(fsf)), (0, 0)]
        }
        Lower::Efu { op, fs, fsf } => [(fs, op.src_mask(fbit(fsf))), (0, 0)],
        _ => [(0, 0); 2],
    }
}

#[cfg(test)]
mod retire_tests {
    use super::*;

    /// The packed commit consumes landed plain sign / zero records four at a
    /// time with a 32-bit relative landing test. Long mostly-plain logs mixed
    /// with full MAC, CLIP and in-flight records, observers at every distance,
    /// clocks near zero, across the 32-bit wrap and far away: the result must
    /// equal landing each record in order and the 64-bit reference path.
    #[test]
    fn packed_retirement_matches_landing_each_record_on_long_plain_runs() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        for trial in 0..20_000u32 {
            let mut v = Vu::new(1);
            v.mac = next() as u16;
            v.status = next() as u16 & 0xFFF;
            v.clip = next() as u32 & 0xFF_FFFF;
            let start = match trial % 4 {
                0 => next() % 8,
                1 => (1u64 << 32) - 1 - next() % 400,
                2 => (5u64 << 32) - next() % 400,
                _ => next() % (1 << 40),
            };
            let plain_share = [97u64, 90, 75, 50][(trial / 4 % 4) as usize];
            let mut issue = start;
            let records: Vec<[u64; 2]> = (0..next() % 300).map(|_| {
                issue += 1 + next() % 3;
                let r = next();
                let masks = if r % 100 < plain_share { (r >> 8) & 0xFF }
                    else if r & 1 == 0 { 0x1_0000 | (r >> 8) & 0xFFFF }
                    else { 0x100 | (r >> 8) & 63 };
                [issue, masks]
            }).collect();
            let through = issue.saturating_sub(next() % 8);
            let mut want = v.clone();
            let end = through + 1;
            for &[at, m] in &records {
                let (kind, val) = if m & 0x1_0000 != 0 { (EV_MAC, m as u32 & 0xFFFF) }
                    else if m & 256 != 0 { (EV_CLIP, m as u32 & 63) }
                    else { (EV_MAC, (m as u8).reverse_bits() as u32) };
                let ev = FlagEv { due: at + FLAG_LATENCY, kind, val };
                if ev.due < end { apply_ev(&mut want.mac, &mut want.status, &mut want.clip, ev); }
                else { want.flag_q.push_back(ev); }
            }
            let mut packed = v.clone();
            let short: Vec<_> = records.iter().map(|&[at, bits]| [at as u32, bits as u32]).collect();
            packed.retire_packed(&short, through);
            v.retire_arithmetic(&records, through);
            for (name, got) in [("packed", &packed), ("reference", &v)] {
                assert_eq!((got.mac, got.status, got.clip, got.cycle), (want.mac, want.status, want.clip, through),
                    "{name} trial {trial} start {start} through {through}");
                assert!(got.flag_q.iter().map(|e| (e.due, e.kind, e.val))
                    .eq(want.flag_q.iter().map(|e| (e.due, e.kind, e.val))), "{name} trial {trial}");
            }
        }
    }
}

#[cfg(test)]
mod tests;
