//! VIF0 / VIF1, the VU interface units (EE User's Manual, VIF chapter).
//!
//! A VIF takes a stream of 32-bit words (VIFcodes and their data) from
//! its FIFO, fed by the DMAC (VIF0 ch0, VIF1 ch1) or by 128-bit stores to
//! the FIFO windows (0x1000_4000 / 0x1000_5000), and decodes it into
//! transfers to its VU's memories, VU program starts, and (VIF1) GIF
//! PATH2 data.
//!
//! Commands: NOP, STCYCL, OFFSET, BASE, ITOP, STMOD, MSKPATH3, MARK,
//! FLUSHE, FLUSH, FLUSHA, MSCAL, MSCALF, MSCNT, STMASK, STROW, STCOL, MPG,
//! DIRECT, DIRECTHL and UNPACK in all its vn / vl formats with USN, the
//! write mask, the addition modes and the CL / WL write cycle. Waits
//! (FLUSH*, MSCAL* on a busy VU, MPG on a busy VU, DIRECTHL behind PATH3
//! IMAGE data, DIRECT on a full PATH2 queue) are states the machine
//! re-evaluates after each slice: the VIF never blocks the host thread.
//!
//! Timing assumption: decoding and transfers to VU memory are instant;
//! only the DMAC's rate and the waits above pace a VIF.


use aruan_snap::{Reader, Writer};
use aruanps2_vu::Vu;

pub const VIF0_REGS: u32 = 0x1000_3800;
pub const VIF1_REGS: u32 = 0x1000_3C00;
pub const VIF0_FIFO: u32 = 0x1000_4000;
pub const VIF1_FIFO: u32 = 0x1000_5000;

// Register offsets.
pub const R_STAT: u32 = 0x00;
pub const R_FBRST: u32 = 0x10;
pub const R_ERR: u32 = 0x20;
pub const R_MARK: u32 = 0x30;
pub const R_CYCLE: u32 = 0x40;
pub const R_MODE: u32 = 0x50;
pub const R_NUM: u32 = 0x60;
pub const R_MASK: u32 = 0x70;
pub const R_CODE: u32 = 0x80;
pub const R_ITOPS: u32 = 0x90;
pub const R_BASE: u32 = 0xA0;
pub const R_OFST: u32 = 0xB0;
pub const R_TOPS: u32 = 0xC0;
pub const R_ITOP: u32 = 0xD0;
pub const R_TOP: u32 = 0xE0;
pub const R_R0: u32 = 0x100;
pub const R_C0: u32 = 0x140;

// STAT bits.
pub const STAT_VPS: u32 = 0x3;
pub const STAT_VEW: u32 = 1 << 2;
pub const STAT_VGW: u32 = 1 << 3;
pub const STAT_MRK: u32 = 1 << 6;
pub const STAT_DBF: u32 = 1 << 7;
pub const STAT_VSS: u32 = 1 << 8;
pub const STAT_VFS: u32 = 1 << 9;
pub const STAT_VIS: u32 = 1 << 10;
pub const STAT_INT: u32 = 1 << 11;
pub const STAT_ER0: u32 = 1 << 12;
pub const STAT_ER1: u32 = 1 << 13;
pub const STAT_FDR: u32 = 1 << 23;

// FBRST bits.
pub const FBRST_RST: u32 = 1 << 0;
pub const FBRST_FBK: u32 = 1 << 1;
pub const FBRST_STP: u32 = 1 << 2;
pub const FBRST_STC: u32 = 1 << 3;

// ERR bits.
pub const ERR_MII: u32 = 1 << 0;
pub const ERR_ME0: u32 = 1 << 1;
pub const ERR_ME1: u32 = 1 << 2;

// Command numbers (bits 30:24 of a VIFcode).
pub const CMD_NOP: u32 = 0x00;
pub const CMD_STCYCL: u32 = 0x01;
pub const CMD_OFFSET: u32 = 0x02;
pub const CMD_BASE: u32 = 0x03;
pub const CMD_ITOP: u32 = 0x04;
pub const CMD_STMOD: u32 = 0x05;
pub const CMD_MSKPATH3: u32 = 0x06;
pub const CMD_MARK: u32 = 0x07;
pub const CMD_FLUSHE: u32 = 0x10;
pub const CMD_FLUSH: u32 = 0x11;
pub const CMD_FLUSHA: u32 = 0x13;
pub const CMD_MSCAL: u32 = 0x14;
pub const CMD_MSCALF: u32 = 0x15;
pub const CMD_MSCNT: u32 = 0x17;
pub const CMD_STMASK: u32 = 0x20;
pub const CMD_STROW: u32 = 0x30;
pub const CMD_STCOL: u32 = 0x31;
pub const CMD_MPG: u32 = 0x4A;
pub const CMD_DIRECT: u32 = 0x50;
pub const CMD_DIRECTHL: u32 = 0x51;

/// Byte selectors for the SSSE3 UNPACK lane expansion, indexed by VN, VL,
/// and USN. Keeping these in static data avoids rebuilding the selector with
/// nested loops on each FIFO service.
#[cfg(target_arch = "x86_64")]
const fn build_unpack_shuffle_orders() -> [[[[u8; 16]; 2]; 3]; 4] {
    let mut table = [[[[0x80; 16]; 2]; 3]; 4];
    let mut vn = 0;
    while vn < 4 {
        let mut vl = 0;
        while vl < 3 {
            let element = 4 >> vl;
            let mut usn = 0;
            while usn < 2 {
                let shift = if usn != 0 { 0 } else { 4 - element };
                let output_lanes = if vn < 2 { 4 } else { vn + 1 };
                let mut lane = 0;
                while lane < output_lanes {
                    let source_lane = if vn == 0 { 0 } else if vn == 1 { lane % 2 } else { lane };
                    let mut byte = 0;
                    while byte < element {
                        table[vn][vl][usn][lane * 4 + shift + byte] = (source_lane * element + byte) as u8;
                        byte += 1;
                    }
                    lane += 1;
                }
                usn += 1;
            }
            vl += 1;
        }
        vn += 1;
    }
    table
}

#[cfg(target_arch = "x86_64")]
const UNPACK_SHUFFLE_ORDERS: [[[[u8; 16]; 2]; 3]; 4] = build_unpack_shuffle_orders();

/// Assumption: FIFO depths in quadwords (VIF0 8, VIF1 16). They only
/// change how far the DMAC runs ahead of decoding.
pub const VIF0_FIFO_QW: usize = 8;
pub const VIF1_FIFO_QW: usize = 16;

/// What the rest of the machine lends a VIF for one run.
pub struct VifEnv<'a> {
    pub vu: &'a mut Vu,
    /// GIF PATH2 queue (VIF1 DIRECT / DIRECTHL); `None` for VIF0.
    pub path2: Option<&'a mut crate::machine::gif::Qw>,
    /// Quadwords the PATH2 queue may hold.
    pub path2_cap: usize,
    /// PATH1 has data queued or in flight, or PATH2 owns the GIF.
    pub p12_busy: bool,
    /// Any GIF path has data queued or in flight.
    pub gif_busy: bool,
    /// PATH3 is inside an IMAGE-mode tag (DIRECTHL waits).
    pub p3_image: bool,
    /// Out: micro memory was written (MPG): decoded-program caches over
    /// this range are stale.
    pub micro_written: Option<(u32, u32)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wait {
    /// An I-bit command stops command decoding until FBRST.STC.
    Interrupt,
    VuIdle,
    /// FLUSH: VU idle and PATH1 / PATH2 done.
    Flush,
    /// FLUSHA: VU idle and the GIF idle.
    FlushA,
    /// MSCALF: as FLUSH, then MSCAL.
    PathsThenStart,
    /// DIRECTHL: PATH3 not inside IMAGE data.
    NoP3Image,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum State {
    /// The next word is a VIFcode.
    Idle,
    /// `self.code` waits for a condition before it runs.
    Wait(Wait),
    StMask,
    StRow(u8),
    StCol(u8),
    Mpg {
        addr: u32,
        left: u32,
    },
    Direct {
        left: u32,
    },
    Unpack,
}

/// An UNPACK in progress.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Up {
    base: u32,
    k: u32,
    n: u32,
    vn: u32,
    vl: u32,
    usn: bool,
    masked: bool,
    cl: u32,
    wl: u32,
    pub(crate) words_left: u32,
    buf: u128,
    nbits: u32,
}

/// Records the words of quadwords `qw..qw + n` in `written` (one bit per
/// word of VU1 data memory) while `track` is set.
#[inline(always)]
fn mark(written: &mut [u64; 64], track: bool, qw: usize, n: usize) {
    if track {
        for q in qw..qw + n {
            written[(q >> 4) & 63] |= 0xF << ((q & 15) * 4);
        }
    }
}

/// Records one word: a masked unpack leaves the protected words of a
/// quadword alone, so they must not travel with it.
#[inline(always)]
fn mark_word(written: &mut [u64; 64], track: bool, word: usize) {
    if track {
        written[(word >> 6) & 63] |= 1 << (word & 63);
    }
}

/// The words a VIF's FIFO holds, always in one piece, with at least four
/// more (of any value) behind them: whole vectors can be loaded from it.
#[derive(Clone, Debug, Default)]
pub struct Fifo {
    words: Vec<u32>,
    head: usize,
    tail: usize,
}

impl Fifo {
    /// Consumed words may take up this much before the rest moves down.
    const SLACK: usize = 1024;

    /// Room for `n` words at the end.
    #[inline]
    fn room(&mut self, n: usize) -> &mut [u32] {
        if self.head == self.tail {
            (self.head, self.tail) = (0, 0);
        } else if self.head >= Self::SLACK {
            self.words.copy_within(self.head..self.tail, 0);
            (self.head, self.tail) = (0, self.tail - self.head);
        }
        let end = self.tail + n;
        if self.words.len() < end + 4 { self.words.resize(2 * end + 4, 0); }
        let from = std::mem::replace(&mut self.tail, end);
        &mut self.words[from..end]
    }

    #[inline]
    pub fn push_slice(&mut self, words: &[u32]) {
        self.room(words.len()).copy_from_slice(words);
    }

    #[inline]
    pub fn pop_front(&mut self) -> Option<u32> {
        if self.head == self.tail { return None; }
        self.head += 1;
        Some(self.words[self.head - 1])
    }

    /// Drops the first `n` words.
    #[inline]
    pub fn skip(&mut self, n: usize) {
        assert!(n <= self.tail - self.head);
        self.head += n;
    }

    /// The words from the first on, with the four behind the last.
    #[inline]
    fn padded(&self) -> &[u32] {
        if self.words.is_empty() { &[0; 4] } else { &self.words[self.head..self.tail + 4] }
    }
}

impl std::ops::Deref for Fifo {
    type Target = [u32];
    #[inline]
    fn deref(&self) -> &[u32] { &self.words[self.head..self.tail] }
}

impl Extend<u32> for Fifo {
    fn extend<T: IntoIterator<Item = u32>>(&mut self, words: T) {
        for w in words { self.room(1)[0] = w; }
    }
}

impl From<Vec<u32>> for Fifo {
    fn from(words: Vec<u32>) -> Self {
        let mut f = Self::default();
        f.push_slice(&words);
        f
    }
}

impl PartialEq for Fifo {
    fn eq(&self, other: &Self) -> bool { self[..] == other[..] }
}
impl Eq for Fifo {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Vif {
    pub unit: u8,
    /// While VU1 runs on its own thread, unpacks write a stand-in data
    /// memory; the words marked here (one bit per word) go to the thread
    /// after each service point (`vujit::Ahead::forward`).
    pub(crate) track: bool,
    pub(crate) written: [u64; 64],
    /// A program runs beside this VIF1 (the pipe's). Off once an UNPACK aimed
    /// at a place the program may be looking at.
    pub(crate) guard: bool,
    /// An unpack ran since `vujit::Ahead::forward` last looked at `written`.
    pub(crate) unpacked: bool,
    pub fifo: Fifo,
    pub stat: u32,
    pub err: u32,
    pub mark: u32,
    pub cycle: u32,
    pub mode: u32,
    pub num: u32,
    pub mask: u32,
    pub code: u32,
    pub itops: u32,
    pub base: u32,
    pub ofst: u32,
    pub tops: u32,
    pub itop: u32,
    pub top: u32,
    pub r: [u32; 4],
    pub c: [u32; 4],
    /// MSKPATH3 state (VIF1).
    pub mskpath3: bool,
    /// Interrupt request for the INTC (taken by the machine).
    pub irq: bool,
    pub(crate) state: State,
    pub(crate) up: Up,
    /// The current VIFcode carries the i bit (and MII does not mask it).
    pub(crate) ibit: bool,
    /// STP: stop at the next VIFcode boundary.
    pub(crate) stop_req: bool,
    /// DIRECT: words of the quadword being gathered.
    pub(crate) dq: [u32; 4],
    pub(crate) dn: u8,
}

impl Vif {
    pub fn new(unit: u8) -> Self {
        Vif {
            unit,
            track: false,
            written: [0; 64],
            guard: false,
            unpacked: false,
            fifo: Fifo::default(),
            stat: 0,
            err: 0,
            mark: 0,
            cycle: 0,
            mode: 0,
            num: 0,
            mask: 0,
            code: 0,
            itops: 0,
            base: 0,
            ofst: 0,
            tops: 0,
            itop: 0,
            top: 0,
            r: [0; 4],
            c: [0; 4],
            mskpath3: false,
            irq: false,
            state: State::Idle,
            up: Up::default(),
            ibit: false,
            stop_req: false,
            dq: [0; 4],
            dn: 0,
        }
    }

    /// Assumption: FBRST.RST brings the whole VIF back to its power-on
    /// state (FIFO, command, registers); the manual only says "reset".
    pub fn reset(&mut self) {
        *self = Vif::new(self.unit);
    }

    fn fifo_cap_words(&self) -> usize {
        4 * if self.unit == 0 {
            VIF0_FIFO_QW
        } else {
            VIF1_FIFO_QW
        }
    }

    /// The FIFO has room for a quadword.
    pub fn can_accept(&self) -> bool {
        self.discards() || self.fifo.len() + 4 <= self.fifo_cap_words()
    }

    /// Data that comes now is lost. A VIF stopped by an interrupt keeps it:
    /// Jak and Daxter has one in the middle of its lists.
    fn discards(&self) -> bool { self.failed() }

    /// A data quadword from the DMAC or the FIFO window.
    pub fn push(&mut self, q: [u32; 4]) {
        if self.discards() { return; }
        self.fifo.push_slice(&q);
    }

    /// A DMAtag quadword transferred with CHCR.TTE: only its upper 64
    /// bits (two VIFcodes) enter the VIF.
    pub fn push_tag(&mut self, q: [u32; 4]) {
        if self.discards() { return; }
        self.fifo.push_slice(&q[2..]);
    }

    /// Stopped (STP, ForceBreak, i-bit) or stalled on an unmasked error.
    pub fn stalled(&self) -> bool {
        self.stat & (STAT_VSS | STAT_VFS | STAT_VIS) != 0
            || (self.stat & STAT_ER0 != 0 && self.err & ERR_ME0 == 0)
            || (self.stat & STAT_ER1 != 0 && self.err & ERR_ME1 == 0)
    }

    /// Stopped by an error, not by an interrupt or a register.
    pub(crate) fn failed(&self) -> bool {
        self.stalled() && self.stat & (STAT_ER0 | STAT_ER1) != 0
    }

    /// Nothing queued and no command in progress.
    pub fn idle(&self) -> bool {
        self.state == State::Idle && self.fifo.is_empty()
    }

    fn stat_value(&self) -> u32 {
        let vps = match self.state {
            State::Idle => 0,
            State::Wait(_) => 2,
            _ if self.fifo.is_empty() => 1,
            _ => 3,
        };
        let vew = matches!(
            self.state,
            State::Wait(Wait::VuIdle | Wait::Flush | Wait::FlushA | Wait::PathsThenStart)
        );
        let vgw = matches!(
            self.state,
            State::Wait(Wait::Flush | Wait::FlushA | Wait::PathsThenStart | Wait::NoP3Image)
        );
        // During an interrupt wait the hardware exposes FQC as zero while
        // retaining the queued words for STC to resume the packet.
        let fqc = if matches!(self.state, State::Wait(Wait::Interrupt)) {
            0
        } else {
            (self.fifo.len() as u32).div_ceil(4).min(31)
        };
        let mut s = self.stat & !(STAT_VPS | STAT_VEW | STAT_VGW) & !(0x1F << 24);
        s |= vps | (vew as u32) << 2 | ((vgw && self.unit == 1) as u32) << 3 | fqc << 24;
        if self.unit == 0 {
            s &= !(STAT_DBF | STAT_FDR);
        }
        s
    }

    /// Register read; `off` from the unit's register base.
    pub fn read(&self, off: u32) -> u32 {
        let v1 = self.unit == 1;
        match off & 0x3F0 {
            R_STAT => self.stat_value(),
            R_ERR => self.err,
            R_MARK => self.mark,
            R_CYCLE => self.cycle,
            R_MODE => self.mode,
            R_NUM => self.num,
            R_MASK => self.mask,
            R_CODE => self.code,
            R_ITOPS => self.itops,
            R_BASE if v1 => self.base,
            R_OFST if v1 => self.ofst,
            R_TOPS if v1 => self.tops,
            R_ITOP => self.itop,
            R_TOP if v1 => self.top,
            o @ 0x100..=0x130 => self.r[((o - R_R0) >> 4) as usize],
            o @ 0x140..=0x170 => self.c[((o - R_C0) >> 4) as usize],
            _ => 0,
        }
    }

    /// Register write. FBRST, ERR, MARK and STAT.FDR are the documented
    /// writable fields. Assumption: CYCLE, MODE, MASK, ITOPS, R0-R3 and
    /// C0-C3 are also writable from the EE (debug / restore use); the
    /// rest is read only.
    pub fn write(&mut self, off: u32, v: u32) {
        match off & 0x3F0 {
            R_STAT if self.unit == 1 => self.stat = (self.stat & !STAT_FDR) | (v & STAT_FDR),
            R_FBRST => {
                if v & FBRST_RST != 0 {
                    self.reset();
                    return;
                }
                if v & FBRST_FBK != 0 {
                    self.stat |= STAT_VFS;
                }
                if v & FBRST_STP != 0 {
                    self.stop_req = true;
                }
                if v & FBRST_STC != 0 {
                    self.stat &= !(STAT_VSS | STAT_VFS | STAT_VIS | STAT_INT | STAT_ER0 | STAT_ER1);
                    self.stop_req = false;
                    if self.state == State::Wait(Wait::Interrupt) {
                        self.state = State::Idle;
                    }
                }
            }
            R_ERR => self.err = v & 7,
            R_MARK => {
                self.mark = v & 0xFFFF;
                self.stat &= !STAT_MRK;
            }
            R_CYCLE => self.cycle = v & 0xFFFF,
            R_MODE => self.mode = v & 3,
            R_MASK => self.mask = v,
            R_ITOPS => self.itops = v & 0x3FF,
            o @ 0x100..=0x130 => self.r[((o - R_R0) >> 4) as usize] = v,
            o @ 0x140..=0x170 => self.c[((o - R_C0) >> 4) as usize] = v,
            _ => {}
        }
    }

    #[cfg(test)]
    pub(crate) fn wait_for_vector(&mut self, wait: bool) {
        self.state = if wait { State::Wait(Wait::VuIdle) } else { State::Idle };
    }

    #[inline]
    pub(crate) fn waiting_on_vector(&self) -> bool {
        matches!(self.state, State::Wait(Wait::VuIdle | Wait::Flush | Wait::FlushA | Wait::PathsThenStart))
    }

    /// The start VIF1 waits to make with nothing else to do before it: the
    /// pair (`None` = where the last program ended), TOP and ITOP.
    pub(crate) fn next_start(&self) -> Option<(Option<u32>, u16, u16)> {
        if self.stalled() || self.stop_req { return None; }
        let State::Wait(wait) = self.state else { return None; };
        let mut code = self.code;
        if matches!((code >> 24) & 0x7F, CMD_FLUSHE | CMD_FLUSH | CMD_FLUSHA) {
            if self.ibit || wait == Wait::NoP3Image { return None; }
            code = *self.fifo.iter().find(|&&c| c & 0xFF00_0000 != 0)?;
        }
        let at = match (code >> 24) & 0x7F {
            CMD_MSCAL | CMD_MSCALF => Some(code & 0xFFFF),
            CMD_MSCNT => None,
            _ => return None,
        };
        Some((at, self.tops as u16, self.itops as u16))
    }

    /// Quadwords a DIRECT still takes, with nothing else in the way.
    pub(crate) fn direct_left(&self) -> u32 {
        match self.state {
            State::Direct { left } if self.dn == 0 && self.fifo.is_empty() && !self.stop_req && !self.stalled() => left,
            _ => 0,
        }
    }

    /// `n` of them, but not the last, went to PATH2.
    pub(crate) fn direct_done(&mut self, n: u32) {
        let State::Direct { left } = &mut self.state else { unreachable!("not in a DIRECT") };
        *left -= n;
        self.num = *left;
    }

    #[inline]
    pub(crate) fn no_work(&self) -> bool {
        // An incomplete payload is still busy in STAT, but scheduling
        // it cannot make progress until new data arrives. A full DIRECT
        // quadword can still drain to PATH2. UNPACK may have a buffered
        // vector or fill writes which do not need any more input.
        self.fifo.is_empty() && !self.stop_req && match self.state {
            State::Wait(_) => false,
            State::Direct { .. } => self.dn < 4,
            State::Unpack => self.up.cl >= self.up.wl && self.up.k < self.up.n
                && self.up.nbits < vector_bits(self.up.vn, self.up.vl),
            _ => true,
        }
    }

    /// Decodes as much of the FIFO as the machine's state allows; true
    /// when anything happened.
    pub fn run(&mut self, env: &mut VifEnv) -> bool {
        let mut progress = false;
        loop {
            if self.stalled() {
                break;
            }
            match self.state {
                State::Idle => {
                    if self.stop_req {
                        self.stop_req = false;
                        self.stat |= STAT_VSS;
                        break;
                    }
                    let Some(code) = self.fifo.pop_front() else {
                        break;
                    };
                    progress = true;
                    self.code = code;
                    self.ibit = code >> 31 != 0 && self.err & ERR_MII == 0;
                    self.begin(code, env);
                }
                State::Wait(w) => {
                    if !self.wait_over(w, env) {
                        break;
                    }
                    progress = true;
                    self.after_wait(env);
                }
                State::StMask => {
                    let Some(w) = self.fifo.pop_front() else {
                        break;
                    };
                    progress = true;
                    self.mask = w;
                    self.done();
                }
                State::StRow(i) | State::StCol(i) => {
                    let Some(w) = self.fifo.pop_front() else {
                        break;
                    };
                    progress = true;
                    if matches!(self.state, State::StRow(_)) {
                        self.r[i as usize] = w;
                        self.state = State::StRow(i + 1);
                    } else {
                        self.c[i as usize] = w;
                        self.state = State::StCol(i + 1);
                    }
                    if i == 3 {
                        self.done();
                    }
                }
                State::Mpg { addr, left } => {
                    // Stop at either wrap and at the command boundary. The
                    // next iteration handles the other FIFO slice or address 0.
                    let input = &self.fifo[..];
                    if input.is_empty() { break; }
                    let len = env.vu.micro.len();
                    let o = addr as usize & (len - 1);
                    let n = input.len().min(left as usize).min((len - o) / 4);
                    let dst = &mut env.vu.micro[o..o + n * 4];
                    Self::copy_words(dst, &input[..n]);
                    self.fifo.skip(n);
                    progress = true;
                    let end = (o + n * 4) as u32;
                    let (lo, hi) = env.micro_written.unwrap_or((o as u32, end));
                    env.micro_written = Some((lo.min(o as u32), hi.max(end)));
                    let left = left - n as u32;
                    self.num = left.div_ceil(2);
                    if left == 0 {
                        self.done();
                    } else {
                        self.state = State::Mpg { addr: addr + 4 * n as u32, left };
                    }
                }
                State::Direct { left } => {
                    let Some(p2) = env.path2.as_deref_mut() else {
                        self.done();
                        continue;
                    };
                    // Whole quadwords move in one go while none is half
                    // assembled; the word path below handles the rest.
                    let room = env.path2_cap.saturating_sub(p2.len());
                    let available = (left as usize).min(room).min(self.fifo.len() / 4);
                    if self.dn == 0 && available != 0 {
                        p2.extend(self.fifo[..available * 4].as_chunks::<4>().0.iter().copied());
                        self.fifo.skip(available * 4);
                        progress = true;
                        let left = left - available as u32;
                        self.num = left;
                        if left == 0 {
                            self.done();
                        } else {
                            self.state = State::Direct { left };
                        }
                        continue;
                    }
                    if self.dn == 4 {
                        if p2.len() >= env.path2_cap {
                            break;
                        }
                        p2.push_back(self.dq);
                        self.dn = 0;
                        progress = true;
                        self.num = left - 1;
                        if left == 1 {
                            self.done();
                        } else {
                            self.state = State::Direct { left: left - 1 };
                        }
                        continue;
                    }
                    let Some(w) = self.fifo.pop_front() else {
                        break;
                    };
                    progress = true;
                    self.dq[self.dn as usize] = w;
                    self.dn += 1;
                }
                State::Unpack => {
                    self.unpacked |= self.track;
                    let (p, fin) = self.unpack_step(env.vu);
                    progress |= p;
                    if fin {
                        self.done();
                    } else {
                        break;
                    }
                }
            }
        }
        progress
    }

    /// The command in progress is complete: back to Idle; the i bit
    /// interrupt and stall happen here.
    pub(crate) fn done(&mut self) {
        self.state = State::Idle;
        if self.ibit {
            self.ibit = false;
            if (self.code >> 24) & 0x7F == CMD_MARK {
                // MARK(I) raises INT/MRK but does not assert VIS; VIF keeps
                // decoding commands after it, unlike ordinary I-bit codes.
                self.stat |= STAT_INT;
            } else {
                // Hardware presents the interrupt as VPS=wait. What waits in
                // the FIFO goes on after STC.
                self.state = State::Wait(Wait::Interrupt);
                self.stat |= STAT_INT | STAT_VIS;
            }
            self.irq = true;
        }
    }

    pub(crate) fn invalid(&mut self) {
        self.stat |= STAT_ER1;
        if self.err & ERR_ME1 == 0 {
            self.irq = true;
        }
        self.done();
    }

    fn begin(&mut self, code: u32, env: &mut VifEnv) {
        let cmd = (code >> 24) & 0x7F;
        let imm = code & 0xFFFF;
        let num = (code >> 16) & 0xFF;
        let v1 = self.unit == 1;
        match cmd {
            CMD_NOP => self.done(),
            CMD_STCYCL => {
                self.cycle = imm;
                self.done();
            }
            CMD_OFFSET => {
                if v1 {
                    self.ofst = imm & 0x3FF;
                    self.stat &= !STAT_DBF;
                    self.tops = self.base;
                }
                self.done();
            }
            CMD_BASE => {
                if v1 {
                    self.base = imm & 0x3FF;
                }
                self.done();
            }
            CMD_ITOP => {
                self.itops = imm & 0x3FF;
                self.done();
            }
            CMD_STMOD => {
                self.mode = imm & 3;
                self.done();
            }
            CMD_MSKPATH3 => {
                if v1 {
                    self.mskpath3 = imm & 0x8000 != 0;
                }
                self.done();
            }
            CMD_MARK => {
                self.mark = imm;
                self.stat |= STAT_MRK;
                self.done();
            }
            CMD_FLUSHE => self.state = State::Wait(Wait::VuIdle),
            // Assumption: on VIF0 FLUSH / FLUSHA wait like FLUSHE (VIF0
            // has no GIF path).
            CMD_FLUSH => self.state = State::Wait(if v1 { Wait::Flush } else { Wait::VuIdle }),
            CMD_FLUSHA => self.state = State::Wait(if v1 { Wait::FlushA } else { Wait::VuIdle }),
            CMD_MSCAL | CMD_MSCNT => self.state = State::Wait(Wait::VuIdle),
            CMD_MSCALF => {
                self.state = State::Wait(if v1 {
                    Wait::PathsThenStart
                } else {
                    Wait::VuIdle
                })
            }
            CMD_STMASK => self.state = State::StMask,
            CMD_STROW => self.state = State::StRow(0),
            CMD_STCOL => self.state = State::StCol(0),
            CMD_MPG => self.state = State::Wait(Wait::VuIdle),
            CMD_DIRECT | CMD_DIRECTHL => {
                if !v1 {
                    // Assumption: DIRECT / DIRECTHL on VIF0 are invalid
                    // commands (VIF0 has no PATH2); no data is consumed.
                    self.invalid();
                    return;
                }
                if cmd == CMD_DIRECTHL {
                    self.state = State::Wait(Wait::NoP3Image);
                } else {
                    self.start_direct();
                }
            }
            0x60..=0x7F => self.start_unpack(cmd, num, imm),
            _ => self.invalid(),
        }
        let _ = env;
    }

    pub(crate) fn start_direct(&mut self) {
        let imm = self.code & 0xFFFF;
        let n = if imm == 0 { 0x1_0000 } else { imm };
        self.num = n;
        self.dn = 0;
        self.state = State::Direct { left: n };
    }

    fn wait_over(&self, w: Wait, env: &VifEnv) -> bool {
        let vu_idle = !env.vu.running();
        let p2_empty = env.path2.as_ref().is_none_or(|q| q.is_empty());
        match w {
            Wait::Interrupt => false,
            Wait::VuIdle => vu_idle,
            Wait::Flush | Wait::PathsThenStart => vu_idle && !env.p12_busy && p2_empty,
            Wait::FlushA => vu_idle && !env.gif_busy && p2_empty,
            Wait::NoP3Image => !env.p3_image,
        }
    }

    fn after_wait(&mut self, env: &mut VifEnv) {
        let cmd = (self.code >> 24) & 0x7F;
        let imm = self.code & 0xFFFF;
        match cmd {
            CMD_MSCAL | CMD_MSCALF => {
                self.start_vu(env.vu, Some(imm));
                self.done();
            }
            CMD_MSCNT => {
                self.start_vu(env.vu, None);
                self.done();
            }
            CMD_MPG => {
                let n = match (self.code >> 16) & 0xFF {
                    0 => 256,
                    n => n,
                };
                self.num = n;
                self.state = State::Mpg {
                    addr: imm * 8,
                    left: n * 2,
                };
            }
            CMD_DIRECTHL => self.start_direct(),
            _ => self.done(),
        }
    }

    /// What a start does to the registers.
    pub(crate) fn flip(&mut self) {
        if self.unit == 1 {
            self.top = self.tops;
            self.stat ^= STAT_DBF;
            self.tops = if self.stat & STAT_DBF != 0 {
                self.base + self.ofst
            } else {
                self.base
            } & 0x3FF;
        }
        self.itop = self.itops;
    }

    /// VIF1 for the pipe's thread, where the data goes: in the middle of the
    /// same command, but with nothing of what the EE sees. Whatever waits or
    /// counts for PATH2 stays here.
    pub(crate) fn lend(&self) -> Vif {
        Vif {
            fifo: Fifo::default(),
            // No interrupt and no error stops it.
            err: ERR_MII | ERR_ME0 | ERR_ME1,
            stat: self.stat & STAT_DBF,
            state: match self.state {
                State::Wait(_) | State::Direct { .. } => State::Idle,
                s => s,
            },
            irq: false,
            ibit: false,
            stop_req: false,
            track: false,
            unpacked: false,
            written: [0; 64],
            ..self.clone()
        }
    }

    /// Takes the command and the registers its data went through back, with the
    /// words `there` could not use yet.
    pub(crate) fn take_back(&mut self, there: &mut Vif) {
        (self.r, self.c, self.mask, self.mode) = (there.r, there.c, there.mask, there.mode);
        if matches!(self.state, State::Unpack | State::Mpg { .. } | State::StMask | State::StRow(_) | State::StCol(_)) {
            (self.state, self.up, self.num) = (there.state, there.up, there.num);
        }
        if !there.fifo.is_empty() {
            there.fifo.push_slice(&self.fifo[..]);
            std::mem::swap(&mut self.fifo, &mut there.fifo);
            there.fifo = Fifo::default();
        }
    }

    /// MSCAL / MSCALF / MSCNT: TOP / ITOP handed over, the double buffer
    /// flipped (VIF1), the VU started (`None` = continue at its TPC).
    fn start_vu(&mut self, vu: &mut Vu, at: Option<u32>) {
        self.flip();
        if self.unit == 1 { vu.top = self.top as u16; }
        vu.itop = self.itop as u16;
        let pc = at.unwrap_or(vu.tpc);
        vu.start(pc);
    }

    /// The UNPACK writes somewhere else than into the half of the double
    /// buffer the program does not have.
    fn aims_at_program(&self, num: u32, imm: u32) -> bool {
        if imm & 0x8000 == 0 || self.tops == self.top { return true; }
        let n = if num == 0 { 256 } else { num };
        let (cl, wl) = cycle_regs(self.cycle);
        let span = if cl > wl { (n - 1) / wl * cl + (n - 1) % wl + 1 } else { n };
        (imm & 0x3FF) + span > self.ofst
    }

    fn start_unpack(&mut self, cmd: u32, num: u32, imm: u32) {
        if self.guard && self.aims_at_program(num, imm) { self.guard = false; }
        let vl = cmd & 3;
        let vn = (cmd >> 2) & 3;
        if vl == 3 && vn != 3 {
            // Assumption: S-5, V2-5 and V3-5 are invalid commands.
            self.invalid();
            return;
        }
        let n = if num == 0 { 256 } else { num };
        let mut addr = imm & 0x3FF;
        if self.unit == 1 && imm & 0x8000 != 0 {
            addr += self.tops;
        }
        let (cl, wl) = cycle_regs(self.cycle);
        let data = data_vectors(n, cl, wl);
        let bits = vector_bits(vn, vl);
        self.up = Up {
            base: addr,
            k: 0,
            n,
            vn,
            vl,
            usn: imm & 0x4000 != 0,
            masked: cmd & 0x10 != 0,
            cl,
            wl,
            words_left: (data * bits).div_ceil(32),
            buf: 0,
            nbits: 0,
        };
        // VIF0 exposes the raw NUM=0 encoding for 256 even when the command
        // has no payload; VIF1 exposes the expanded 256 count in that case.
        self.num = if self.unit == 0 { num } else { n };
        self.state = State::Unpack;
    }

    #[inline]
    fn copy_words(dst: &mut [u8], words: &[u32]) {
        #[cfg(target_endian="little")]
        {
            // SAFETY: u32 has no padding and the shared byte view is
            // limited to the initialized slice until the copy completes.
            let bytes = unsafe {
                std::slice::from_raw_parts(words.as_ptr().cast(), std::mem::size_of_val(words))
            };
            dst.copy_from_slice(bytes);
        }
        #[cfg(target_endian="big")]
        for (d, w) in dst.chunks_exact_mut(4).zip(words) {
            d.copy_from_slice(&w.to_le_bytes());
        }
    }

    /// Word-aligned fast path: whole vectors from the FIFO's first
    /// contiguous run, unmasked, any write cycle with `WL != 0`, and the
    /// write mode in `MODE` (0 overwrite, 1 offset: add R, 2 difference:
    /// add R and keep the sum). `FMT` is the command's VN field.
    ///
    /// `CL > WL` skips positions by advancing the address; `CL < WL`
    /// fills the positions past `CL` from R (the `fill_value`
    /// assumption). Every written vector is one 16-byte store, wrapping
    /// at the end of VU memory where it starts; only whole vectors
    /// already in the FIFO are consumed, so a partial vector stays for
    /// the bit reader.
    fn unpack_words<const WORDS: usize, const FMT: u8, const MODE: u8>(&mut self, vu: &mut Vu) {
        let u = &mut self.up;
        let input = &self.fifo[..];
        let mask = vu.qw_mask();
        let gap = if u.cl >= u.wl { u.cl - u.wl } else { 0 };
        let mut k = u.k;
        // A CL == WL cycle writes every vector: the whole run is one
        // contiguous span and the row position is never needed.
        let contiguous = u.cl == u.wl;
        let mut pos = if contiguous { 0 } else { k % u.wl };
        let mut addr = u
            .base
            .wrapping_add(k)
            .wrapping_add((k / u.wl).wrapping_mul(gap));
        let mut src = 0usize;
        let mut left = u.words_left;
        let mut r = self.r;
        while k < u.n {
            if pos >= u.cl {
                // Filling write: the position past CL takes R unchanged.
                let at = (addr & mask) as usize * 16;
                Self::copy_words(&mut vu.data[at..at + 16], &r);
                mark(&mut self.written, self.track, at / 16, 1);
                k += 1;
                addr = addr.wrapping_add(1);
                pos += 1;
                if pos == u.wl {
                    pos = 0;
                    addr = addr.wrapping_add(gap);
                }
                continue;
            }
            // One contiguous run of data vectors: the rest of the row (or
            // the whole command at CL == WL), capped by the command's
            // remaining input, whole vectors in the FIFO run and the end
            // of VU memory.
            let at = (addr & mask) as usize;
            let row = if contiguous { u.n } else { u.cl.min(u.wl) - pos };
            let take = row
                .min(u.n - k)
                .min(left / WORDS as u32)
                .min(((input.len() - src) / WORDS) as u32)
                .min(mask + 1 - at as u32) as usize;
            if take == 0 {
                break;
            }
            let raw = &input[src..src + take * WORDS];
            mark(&mut self.written, self.track, at, take);
            let dst = &mut vu.data[at * 16..(at + take) * 16];
            if WORDS == 4 && MODE == 0 {
                Self::copy_words(dst, raw);
            } else {
                let (quads, _) = raw.as_chunks::<WORDS>();
                for (w, d) in quads.iter().zip(dst.chunks_exact_mut(16)) {
                    let mut v = unpack_lanes::<WORDS, FMT>(w, u.usn);
                    if MODE == 1 {
                        for f in 0..4 {
                            v[f] = v[f].wrapping_add(r[f]);
                        }
                    } else if MODE == 2 {
                        for f in 0..4 {
                            r[f] = v[f].wrapping_add(r[f]);
                            v[f] = r[f];
                        }
                    } else if MODE == 3 {
                        // STMOD 3 writes normally and leaves ROW at the last
                        // unpacked vector for the next command.
                        r = v;
                    }
                    for (b, word) in d.chunks_exact_mut(4).zip(v) {
                        b.copy_from_slice(&word.to_le_bytes());
                    }
                }
            }
            k += take as u32;
            src += take * WORDS;
            left -= take as u32 * WORDS as u32;
            addr = addr.wrapping_add(take as u32);
            if !contiguous {
                pos += take as u32;
                if pos == u.wl {
                    pos = 0;
                    addr = addr.wrapping_add(gap);
                }
            }
        }
        if MODE == 2 || MODE == 3 {
            self.r = r;
        }
        if k != u.k {
            self.num = u.n - k;
        }
        u.k = k;
        u.words_left = left;
        self.fifo.skip(src);
    }

    /// `unpack_words` with the write mode selected at run time.
    #[inline]
    fn unpack_words_mode<const WORDS: usize, const FMT: u8>(&mut self, vu: &mut Vu, mode: u8) {
        match mode {
            1 => self.unpack_words::<WORDS, FMT, 1>(vu),
            2 => self.unpack_words::<WORDS, FMT, 2>(vu),
            3 => self.unpack_words::<WORDS, FMT, 3>(vu),
            _ => self.unpack_words::<WORDS, FMT, 0>(vu),
        }
    }

    /// Per row of the write cycle (0-2, then 3 for all later ones): the
    /// lanes MASK takes from the input, the values it puts in from R and C,
    /// the lanes it protects, and the written words (bit k = word k).
    /// Rows from `count` on are never read (the write cycle is shorter).
    fn mask_rows(&self, count: u32) -> [(u128, u128, u128, u64); 4] {
        let mut rows = [(0u128, 0u128, 0u128, 0u64); 4];
        let active = count.min(4) as usize;
        for row in 0..active.min(3) {
            let mut take = 0u128;
            let mut fill = 0u128;
            let mut hold = 0u128;
            let mut words = 0u64;
            let selectors = (self.mask >> (row * 8)) & 0xff;
            for j in 0..4 {
                let lane = (u32::MAX as u128) << (32 * j);
                match (selectors >> (j * 2)) & 3 {
                    0 => take |= lane,
                    1 => fill |= (self.r[j] as u128) << (32 * j),
                    2 => fill |= (self.c[row] as u128) << (32 * j),
                    _ => { hold |= lane; continue; }
                }
                words |= 1 << j;
            }
            rows[row] = (take, fill, hold, words);
        }
        if active == 4 {
            let selectors = (self.mask >> 24) & 0xff;
            let mut take = 0u128;
            let mut fill = 0u128;
            let mut hold = 0u128;
            let mut words = 0u64;
            for j in 0..4 {
                let lane = (u32::MAX as u128) << (32 * j);
                match (selectors >> (j * 2)) & 3 {
                    0 => take |= lane,
                    1 => fill |= (self.r[j] as u128) << (32 * j),
                    2 => fill |= (self.c[3] as u128) << (32 * j),
                    _ => { hold |= lane; continue; }
                }
                words |= 1 << j;
            }
            rows[3] = (take, fill, hold, words);
        }
        rows
    }

    /// Any other format in normal / offset / difference mode with
    /// skipping or plain writes (CL >= WL): the packed vectors are
    /// read straight from the FIFO's first contiguous run through the
    /// same bit buffer the per-word reader keeps, so a vector split
    /// across calls continues exactly as there. `BITS` specializes the
    /// V3 formats and V2-16 (32; zero selects the generic reader), `MODE`
    /// the write mode as in `unpack_words`. `MASKED` applies MASK, only
    /// with plain overwriting (`MODE` 0).
    fn unpack_packed<const BITS: u32, const MODE: u8, const MASKED: bool>(&mut self, vu: &mut Vu) {
        const { assert!(MODE == 0 || !MASKED) };
        let u = self.up;
        let rows = if MASKED { self.mask_rows(u.wl) } else { Default::default() };
        // Keep both V3 paths on the same carry/skip logic, with
        // constant shifts and extension for all three lanes.
        let bits = if BITS != 0 { BITS } else { vector_bits(u.vn, u.vl) };
        let qmask = vu.qw_mask();
        let input = &self.fifo[..];
        let (mut buf, mut nbits, mut used) = (u.buf, u.nbits, 0usize);
        let mut words_left = u.words_left;
        let mut k = u.k;
        let mut pos = k % u.wl;
        let mut addr = u.base + k / u.wl * u.cl + pos;
        let mut r = self.r;
        while k < u.n {
            // Whole words need no bit buffer. A vector the FIFO holds only in
            // part starts there and is finished by a later call.
            let size = (BITS / 32) as usize;
            let whole = (BITS != 0 && BITS % 32 == 0 && nbits == 0 && words_left as usize >= size)
                .then(|| input.get(used..used + size)).flatten()
                .map(|w| w.iter().rev().fold(0, |v, &x| v << 32 | x as u128));
            if whole.is_some() {
                used += size;
                words_left -= size as u32;
            }
            while whole.is_none() && nbits < bits && words_left > 0 && used < input.len() {
                buf |= (input[used] as u128) << nbits;
                nbits += 32;
                used += 1;
                words_left -= 1;
            }
            if whole.is_none() && nbits < bits { break; }
            let v = match whole {
                Some(v) => v,
                None => {
                    let v = buf & low_mask(bits);
                    buf = buf.checked_shr(bits).unwrap_or(0);
                    nbits -= bits;
                    v
                }
            };
            let mut lanes = if BITS == 24 {
                expand(v, 2, 2, u.usn)
            } else if BITS == 48 {
                expand(v, 2, 1, u.usn)
            } else if BITS == 96 {
                expand(v, 2, 0, u.usn)
            } else if BITS == 32 {
                expand(v, 1, 1, u.usn)
            } else {
                expand(v, u.vn, u.vl, u.usn)
            };
            if u.vn == 1 {
                // The packed reader's V2 path mirrors XY into ZW, matching
                // the console's lane expansion for every element width.
                lanes[2] = lanes[0];
                lanes[3] = lanes[1];
            }
            if MODE == 1 {
                for j in 0..4 {
                    lanes[j] = lanes[j].wrapping_add(r[j]);
                }
            } else if MODE == 2 {
                for j in 0..4 {
                    r[j] = lanes[j].wrapping_add(r[j]);
                    lanes[j] = r[j];
                }
            } else if MODE == 3 {
                // STMOD 3 copies each completed vector to ROW after packed
                // sign/zero extension has been applied.
                r = lanes;
            }
            let [x, y, z, w] = lanes;
            let q = x as u128 | (y as u128) << 32 | (z as u128) << 64 | (w as u128) << 96;
            let at = (addr & qmask) as usize * 16;
            let dst: &mut [u8; 16] = (&mut vu.data[at..at + 16]).try_into().unwrap();
            if MASKED {
                let (take, fill, hold, words) = rows[pos.min(3) as usize];
                let q = q & take | fill | u128::from_le_bytes(*dst) & hold;
                *dst = q.to_le_bytes();
                if self.track {
                    self.written[(at >> 8) & 63] |= words << ((at >> 4 & 15) * 4);
                }
            } else {
                *dst = q.to_le_bytes();
                mark(&mut self.written, self.track, at / 16, 1);
            }
            k += 1;
            addr += 1;
            pos += 1;
            if pos == u.wl { pos = 0; addr += u.cl - u.wl; }
        }
        if MODE == 2 || MODE == 3 {
            self.r = r;
        }
        self.fifo.skip(used);
        self.up.buf = buf;
        self.up.nbits = nbits;
        self.up.words_left = words_left;
        self.up.k = k;
        if k != u.k {
            self.num = u.n - k;
        }
    }

    /// Whole vectors of any byte-sized format with plain or skipping
    /// writes, one shuffle each: the carried bytes and the next words of
    /// the FIFO, in order. What is left over (part of a vector, the bits of
    /// its last word) stays exactly as the per-word reader leaves it.
    /// `MODE` as in `unpack_words`; `MASKED` only with plain overwriting.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "ssse3")]
    fn unpack_shuffled<const MODE: u8, const MASKED: bool>(&mut self, vu: &mut Vu) {
        use std::arch::x86_64::*;
        const { assert!(MODE == 0 || !MASKED) };
        let mut u = self.up;
        debug_assert!(u.vl != 3 && u.wl != 0 && u.cl >= u.wl && u.nbits % 8 == 0 && u.nbits <= 128);
        let size = (vector_bits(u.vn, u.vl) / 8) as usize;
        let element = 4usize >> u.vl;
        // Signed elements go to the top of their lane and shift down.
        let shift = if u.usn { 0 } else { 4 - element };
        let load = |b: &[u8; 16]| unsafe { _mm_loadu_si128(b.as_ptr().cast()) };
        let wide = |v: u128| _mm_set_epi64x((v >> 64) as i64, v as i64);
        let order = load(&UNPACK_SHUFFLE_ORDERS[u.vn as usize][u.vl as usize][u.usn as usize]);
        let shift = _mm_cvtsi32_si128(8 * shift as i32);
        let qmask = vu.qw_mask();
        // The bytes carried over, then the FIFO's: a vector that begins in
        // the former is put together, all others can be loaded in place.
        let carried = u.nbits as usize / 8;
        let words = (u.words_left as usize).min(self.fifo.len());
        let input = self.fifo.padded();
        assert!(input.len() >= words + 4 && vu.data.len() == (qmask as usize + 1) * 16);
        let input = input.as_ptr().cast::<u8>();
        let data = vu.data.as_mut_ptr().cast::<__m128i>();
        // 16 bytes from byte `at` on, which is at most the end of the input.
        let bytes = |at: usize| -> u128 {
            // SAFETY: at least 16 bytes follow the last word looked at.
            let word = |at: usize| unsafe { input.add(at).cast::<u128>().read_unaligned() };
            if at >= carried { return word(at - carried); }
            let kept = 8 * (carried - at) as u32;
            (u.buf >> (8 * at)) | word(0).checked_shl(kept).unwrap_or(0)
        };
        let count = ((carried + 4 * words) / size).min((u.n - u.k) as usize);
        if count == 0 && words == 0 { return; }
        let mut r = wide(self.r.iter().rev().fold(0, |v, &x| v << 32 | x as u128));
        let base = ((u.base + u.k * u.cl) & qmask) as usize;
        let stride = u.cl as usize;
        // A single row with no wrap has independent destinations. Leave
        // merging with protected lanes and multi-row cycles to the general loop.
        if MODE == 0 && u.wl == 1 && count != 0 && base + (count - 1) * stride <= qmask as usize
            && (!MASKED || self.mask & (self.mask >> 1) & 0x55 == 0)
        {
            let (take, fill) = if MASKED {
                // Compare both selector bits of all four lanes in parallel.
                let lo = _mm_set_epi32(64, 16, 4, 1);
                let hi = _mm_add_epi32(lo, lo);
                let mask = _mm_set1_epi32(self.mask as i32);
                let row = _mm_cmpeq_epi32(_mm_and_si128(mask, lo), lo);
                let col = _mm_cmpeq_epi32(_mm_and_si128(mask, hi), hi);
                let c = _mm_set1_epi32(self.c[0] as i32);
                (_mm_or_si128(row, col), _mm_or_si128(_mm_and_si128(row, r), _mm_and_si128(col, c)))
            } else { (_mm_setzero_si128(), _mm_setzero_si128()) };
            let store = |i: usize, v| {
                let v = _mm_sra_epi32(_mm_shuffle_epi8(v, order), shift);
                let v = if MASKED { _mm_or_si128(_mm_andnot_si128(take, v), fill) } else { v };
                // SAFETY: the last destination fits, and the stride is positive.
                unsafe { _mm_storeu_si128(data.add(base + i * stride), v) };
            };
            let mut i = 0;
            while i < count && i * size < carried {
                store(i, wide(bytes(i * size)));
                i += 1;
            }
            // SAFETY: each starts inside the padded FIFO after the carry.
            let load = |i: usize| unsafe { _mm_loadu_si128(input.add(i * size - carried).cast()) };
            while i + 4 <= count {
                store(i, load(i));
                store(i + 1, load(i + 1));
                store(i + 2, load(i + 2));
                store(i + 3, load(i + 3));
                i += 4;
            }
            while i < count {
                store(i, load(i));
                i += 1;
            }
            if self.track { mark_stride(&mut self.written, base, stride, count); }
        } else {
            let rows = if MASKED { self.mask_rows(u.wl) } else { Default::default() };
            let rows = rows.map(|(take, fill, hold, words)| (wide(take), wide(fill), wide(hold), words));
            let mut pos = u.k % u.wl;
            let mut addr = u.base + u.k / u.wl * u.cl + pos;
            // Written words of the 16 quadwords at `group`, stored on leaving it.
            let (mut group, mut marks) = (0usize, 0u64);
            // One row of MASK for every vector.
            let single = u.wl == 1;
            for i in 0..count {
                let at = i * size;
                // SAFETY: as in `bytes`.
                let v = if at >= carried { unsafe { _mm_loadu_si128(input.add(at - carried).cast()) } } else { wide(bytes(at)) };
                let mut v = _mm_sra_epi32(_mm_shuffle_epi8(v, order), shift);
                if MODE != 0 {
                    v = _mm_add_epi32(v, r);
                }
                if MODE == 2 {
                    r = v;
                }
                let q = (addr & qmask) as usize;
                // SAFETY: a quadword of the data memory (asserted above).
                let dst = unsafe { data.add(q) };
                let mut words = 0xF;
                if MASKED {
                    let (take, fill, hold, w) = if single { rows[0] } else { rows[pos.min(3) as usize] };
                    v = _mm_or_si128(_mm_or_si128(_mm_and_si128(v, take), fill), _mm_and_si128(unsafe { _mm_loadu_si128(dst) }, hold));
                    words = w;
                }
                unsafe { _mm_storeu_si128(dst, v) };
                if q >> 4 != group {
                    if self.track { self.written[group & 63] |= marks; }
                    (group, marks) = (q >> 4, 0);
                }
                marks |= words << ((q & 15) * 4);
                addr += 1;
                pos += 1;
                if pos == u.wl {
                    pos = 0;
                    addr += u.cl - u.wl;
                }
            }
            if self.track { self.written[group & 63] |= marks; }
        }
        // If the command is still short, all remaining words form the
        // partial vector. Consume them here instead of decoding them again.
        let end = count * size;
        u.k += count as u32;
        let taken = if u.k < u.n { words } else { end.saturating_sub(carried).div_ceil(4) };
        let rest = bytes(end);
        u.words_left -= taken as u32;
        u.nbits = 8 * (carried + 4 * taken - end) as u32;
        u.buf = rest & low_mask(u.nbits);
        self.fifo.skip(taken);
        if MODE == 2 {
            let mut v = [0u8; 16];
            unsafe { _mm_storeu_si128(v.as_mut_ptr().cast(), r) };
            self.r = std::array::from_fn(|i| u32::from_le_bytes(v[4 * i..4 * i + 4].try_into().unwrap()));
        }
        if count != 0 {
            self.num = u.n - u.k;
        }
        self.up = u;
    }

    /// Writes as many vectors as the FIFO's data allows; returns
    /// (progress, finished).
    fn unpack_step(&mut self, vu: &mut Vu) -> (bool, bool) {
        let mut progress = false;
        let bits = vector_bits(self.up.vn, self.up.vl);
        // Fast paths: no mask and WL != 0. The write mode is 0 overwrite,
        // 1 offset, 2 difference (3 behaves as overwrite, as in
        // `write_vector`). Word-aligned formats take `unpack_words`
        // (skipping and filling cycles); packed formats with CL >= WL
        // take the bit-buffer reader, also with a mask while overwriting.
        let unmasked = !self.up.masked;
        let mode = match self.mode {
            1 => 1u8,
            2 => 2,
            3 => 3,
            _ => 0,
        };
        let skipping = unmasked && self.up.cl >= self.up.wl;
        let words = unmasked && bits % 32 == 0;
        let masked = self.up.masked && mode == 0 && self.up.cl >= self.up.wl;
        // Whole V4-32 vectors in place are a plain copy (`unpack_words`), but
        // one split between two DMA slices leaves the rest out of step.
        #[cfg(target_arch = "x86_64")]
        if (skipping || masked) && mode != 3 && self.up.vl != 3 && self.up.nbits <= 128 && self.up.nbits % 8 == 0 && !(bits == 128 && mode == 0 && !masked && self.up.nbits == 0)
            && std::is_x86_feature_detected!("ssse3")
        {
            let old = self.up.k;
            let had_words = !self.fifo.is_empty() && self.up.words_left != 0;
            // SAFETY: the processor has SSSE3.
            unsafe {
                match mode {
                    _ if masked => self.unpack_shuffled::<0, true>(vu),
                    1 => self.unpack_shuffled::<1, false>(vu),
                    2 => self.unpack_shuffled::<2, false>(vu),
                    _ => self.unpack_shuffled::<0, false>(vu),
                }
            }
            progress |= old != self.up.k || had_words;
            if self.up.k < self.up.n { return (progress, false); }
        }
        while self.up.k < self.up.n {
            if words && self.up.nbits == 0 {
                let old = self.up.k;
                match (bits, self.up.vn) {
                    (128, _) => self.unpack_words_mode::<4, 3>(vu, mode),
                    (96, _) => self.unpack_words_mode::<3, 2>(vu, mode),
                    (64, 1) => self.unpack_words_mode::<2, 1>(vu, mode),
                    (64, _) => self.unpack_words_mode::<2, 3>(vu, mode),
                    (32, 0) => self.unpack_words_mode::<1, 0>(vu, mode),
                    (32, 1) => self.unpack_words_mode::<1, 1>(vu, mode),
                    (32, _) => self.unpack_words_mode::<1, 3>(vu, mode),
                    _ => unreachable!(),
                }
                progress |= old != self.up.k;
                if self.up.k == self.up.n { break; }
            }
            if skipping && !self.fifo.is_empty() {
                let old = self.up.k;
                match (bits, mode) {
                    (24, 1) => self.unpack_packed::<24, 1, false>(vu),
                    (24, 2) => self.unpack_packed::<24, 2, false>(vu),
                    (24, _) => self.unpack_packed::<24, 0, false>(vu),
                    (48, 1) => self.unpack_packed::<48, 1, false>(vu),
                    (48, 2) => self.unpack_packed::<48, 2, false>(vu),
                    (48, _) => self.unpack_packed::<48, 0, false>(vu),
                    (_, 1) => self.unpack_packed::<0, 1, false>(vu),
                    (_, 2) => self.unpack_packed::<0, 2, false>(vu),
                    _ => self.unpack_packed::<0, 0, false>(vu),
                }
                progress |= old != self.up.k;
                if self.up.k == self.up.n { break; }
            }
            if masked && !self.fifo.is_empty() {
                let old = self.up.k;
                match (bits, self.up.vn) {
                    (24, _) => self.unpack_packed::<24, 0, true>(vu),
                    (48, _) => self.unpack_packed::<48, 0, true>(vu),
                    (96, _) => self.unpack_packed::<96, 0, true>(vu),
                    (32, 1) => self.unpack_packed::<32, 0, true>(vu),
                    _ => self.unpack_packed::<0, 0, true>(vu),
                }
                progress |= old != self.up.k;
                if self.up.k == self.up.n { break; }
            }
            let u = self.up;
            let pos = u.k % u.wl;
            let fill = u.cl < u.wl && pos >= u.cl;
            let raw = if fill {
                None
            } else {
                while self.up.nbits < bits && self.up.words_left > 0 {
                    let Some(w) = self.fifo.pop_front() else {
                        break;
                    };
                    progress = true;
                    self.up.buf |= (w as u128) << self.up.nbits;
                    self.up.nbits += 32;
                    self.up.words_left -= 1;
                }
                if self.up.nbits < bits {
                    return (progress, false);
                }
                let v = self.up.buf & low_mask(bits);
                self.up.buf = self.up.buf.checked_shr(bits).unwrap_or(0);
                self.up.nbits -= bits;
                Some(v)
            };
            let addr = if u.cl >= u.wl {
                u.base + (u.k / u.wl) * u.cl + pos
            } else {
                u.base + u.k
            };
            let row = pos.min(3) as usize;
            let data = raw.map(|v| {
                let mut lanes = expand(v, u.vn, u.vl, u.usn);
                if u.vn == 1 {
                    // V2 UNPACK repeats its XY pair into the upper lanes.
                    lanes[2] = lanes[0];
                    lanes[3] = lanes[1];
                }
                lanes
            });
            self.write_vector(vu, addr, row, data, u.masked);
            self.up.k += 1;
            self.num = self.up.n - self.up.k;
            progress = true;
        }
        // Padding words up to the 32-bit boundary.
        while self.up.words_left > 0 {
            let Some(_) = self.fifo.pop_front() else {
                return (progress, false);
            };
            progress = true;
            self.up.words_left -= 1;
        }
        (progress, true)
    }

    /// One UNPACK output vector through the mask and the addition mode.
    fn write_vector(
        &mut self,
        vu: &mut Vu,
        addr: u32,
        row: usize,
        data: Option<[u32; 4]>,
        masked: bool,
    ) {
        let o = ((addr & vu.qw_mask()) * 16) as usize;
        for j in 0..4 {
            let m = if masked {
                (self.mask >> ((row * 4 + j) * 2)) & 3
            } else {
                0
            };
            let v = match (m, data) {
                (0, Some(d)) => match self.mode {
                    1 => d[j].wrapping_add(self.r[j]),
                    2 => {
                        let s = d[j].wrapping_add(self.r[j]);
                        self.r[j] = s;
                        s
                    }
                    _ => d[j],
                },
                (0, None) => fill_value(self, j),
                (1, _) => self.r[j],
                (2, _) => self.c[row],
                _ => continue,
            };
            let a = o + j * 4;
            vu.data[a..a + 4].copy_from_slice(&v.to_le_bytes());
            if self.mode == 3 {
                // STMOD 3 updates ROW with the vector as actually written,
                // including mask-selected R/C lanes.
                self.r[j] = v;
            }
            mark_word(&mut self.written, self.track, a / 4);
        }
    }

    pub fn save(&self, w: &mut Writer) {
        w.u8(self.unit);
        w.u32s(&self.fifo);
        for v in [
            self.stat, self.err, self.mark, self.cycle, self.mode, self.num, self.mask, self.code,
            self.itops, self.base, self.ofst, self.tops, self.itop, self.top,
        ] {
            w.u32(v);
        }
        w.u32s(&self.r);
        w.u32s(&self.c);
        w.bool(self.mskpath3);
        w.bool(self.irq);
        let (tag, a, b) = match self.state {
            State::Idle => (0u8, 0, 0),
            State::Wait(x) => (1, match x {
                Wait::Interrupt => 5,
                Wait::VuIdle => 0,
                Wait::Flush => 1,
                Wait::FlushA => 2,
                Wait::PathsThenStart => 3,
                Wait::NoP3Image => 4,
            }, 0),
            State::StMask => (2, 0, 0),
            State::StRow(i) => (3, i as u32, 0),
            State::StCol(i) => (4, i as u32, 0),
            State::Mpg { addr, left } => (5, addr, left),
            State::Direct { left } => (6, left, 0),
            State::Unpack => (7, 0, 0),
        };
        w.u8(tag);
        w.u32(a);
        w.u32(b);
        let u = &self.up;
        for v in [
            u.base,
            u.k,
            u.n,
            u.vn,
            u.vl,
            u.usn as u32,
            u.masked as u32,
            u.cl,
            u.wl,
            u.words_left,
            u.nbits,
        ] {
            w.u32(v);
        }
        w.u64(u.buf as u64);
        w.u64((u.buf >> 64) as u64);
        w.bool(self.ibit);
        w.bool(self.stop_req);
        w.u32s(&self.dq);
        w.u8(self.dn);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        let unit = r.u8()?;
        if unit != self.unit {
            return Err("vif: unit mismatch".into());
        }
        let fifo = r.u32s()?;
        if fifo.len() > self.fifo_cap_words() + 4 {
            return Err("vif: bad FIFO length".into());
        }
        self.fifo = fifo.into();
        let mut regs = [0u32; 14];
        for v in regs.iter_mut() {
            *v = r.u32()?;
        }
        [
            self.stat, self.err, self.mark, self.cycle, self.mode, self.num, self.mask, self.code,
            self.itops, self.base, self.ofst, self.tops, self.itop, self.top,
        ] = regs;
        let rr = r.u32s()?;
        let cc = r.u32s()?;
        if rr.len() != 4 || cc.len() != 4 {
            return Err("vif: bad row / column registers".into());
        }
        self.r.copy_from_slice(&rr);
        self.c.copy_from_slice(&cc);
        self.mskpath3 = r.bool()?;
        self.irq = r.bool()?;
        let tag = r.u8()?;
        let a = r.u32()?;
        let b = r.u32()?;
        self.state = match tag {
            0 => State::Idle,
            1 => State::Wait(match a {
                0 => Wait::VuIdle,
                1 => Wait::Flush,
                2 => Wait::FlushA,
                3 => Wait::PathsThenStart,
                4 => Wait::NoP3Image,
                5 => Wait::Interrupt,
                _ => return Err("vif: bad wait state".into()),
            }),
            2 => State::StMask,
            3 if a < 4 => State::StRow(a as u8),
            4 if a < 4 => State::StCol(a as u8),
            // Every pending upload must admit at least one aligned word
            // and finish without overflowing its byte address.
            5 if a & 3 == 0 && (1..=512).contains(&b) && a.checked_add(4 * b).is_some() =>
                State::Mpg { addr: a, left: b },
            6 => State::Direct { left: a },
            7 => State::Unpack,
            _ => return Err("vif: bad command state".into()),
        };
        let mut u = [0u32; 11];
        for v in u.iter_mut() {
            *v = r.u32()?;
        }
        let lo = r.u64()? as u128;
        let hi = r.u64()? as u128;
        self.up = Up {
            base: u[0],
            k: u[1],
            n: u[2],
            vn: u[3] & 3,
            vl: u[4] & 3,
            usn: u[5] != 0,
            masked: u[6] != 0,
            cl: u[7],
            wl: u[8],
            words_left: u[9],
            nbits: u[10].min(128),
            buf: lo | hi << 64,
        };
        if self.state == State::Unpack && (self.up.wl == 0 || self.up.vl > 3) {
            return Err("vif: bad UNPACK state".into());
        }
        self.ibit = r.bool()?;
        self.stop_req = r.bool()?;
        let dq = r.u32s()?;
        if dq.len() != 4 {
            return Err("vif: bad DIRECT buffer".into());
        }
        self.dq.copy_from_slice(&dq);
        self.dn = r.u8()?.min(4);
        Ok(())
    }
}

/// Full quadwords with one destination every 1, 2, 3 or 4 slots. Each
/// nibble records the four written lanes. Never crosses the end of VU RAM.
#[cfg(target_arch="x86_64")]
#[inline]
fn mark_stride(marks: &mut [u64; 64], base: usize, stride: usize, count: usize) {
    let pattern = match stride {
        1 => u64::MAX,
        2 => 0x0f0f_0f0f_0f0f_0f0f,
        3 => 0xf00f_00f0_0f00_f00f,
        4 => 0x000f_000f_000f_000f,
        _ => {
            for i in 0..count {
                let q = base + i * stride;
                marks[q / 16] |= 15 << ((q & 15) * 4);
            }
            return;
        }
    };
    let last = base + (count - 1) * stride;
    let mut group = base / 16;
    let mut start = base % 16;
    while group < last / 16 {
        marks[group] |= pattern << (start * 4);
        start = if stride == 3 { (start + 2) % 3 } else { start & (stride - 1) };
        group += 1;
    }
    marks[group] |= (pattern << (start * 4)) & (u64::MAX >> (4 * (15 - last % 16)));
}


/// The low `bits` bits set (1..=128).
fn low_mask(bits: u32) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

/// (CL, WL) from CYCLE. The write cycle counts in eight bits, WL = 0 is 256:
/// the hardware's rows then run on to the last one and the addresses are
/// linear, and with a CL below it the vectors after the first CL are filled.
/// Both 0, as after a reset, are equal, so a plain write of every vector
/// (Klonoa 2 unpacks before its first STCYCL).
pub fn cycle_regs(cycle: u32) -> (u32, u32) {
    let cl = cycle & 0xFF;
    let wl = (cycle >> 8) & 0xFF;
    match (cl, wl) {
        (0, 0) => (256, 256),
        (cl, 0) => (cl, 256),
        other => other,
    }
}

/// Input vectors an UNPACK of `n` written vectors consumes: all of them
/// in skipping / plain mode (CL >= WL), CL of every WL in filling mode.
pub fn data_vectors(n: u32, cl: u32, wl: u32) -> u32 {
    if cl >= wl {
        n
    } else {
        (n / wl) * cl + (n % wl).min(cl)
    }
}

/// Bits of one input vector: (vn + 1) elements of 32 >> vl bits; V4-5
/// is 16 bits.
pub fn vector_bits(vn: u32, vl: u32) -> u32 {
    if vl == 3 { 16 } else { (vn + 1) * (32 >> vl) }
}

/// One 16-bit field as a 32-bit value: unsigned (USN) or sign-extended.
#[inline(always)]
fn widen16(v: u32, usn: bool) -> u32 {
    if usn { v & 0xFFFF } else { v as u16 as i16 as i32 as u32 }
}

/// One 8-bit field as a 32-bit value: unsigned (USN) or sign-extended.
#[inline(always)]
fn widen8(b: u8, usn: bool) -> u32 {
    if usn { b as u32 } else { b as i8 as i32 as u32 }
}

/// One word-aligned input vector's four fields. `WORDS` is its size in
/// 32-bit words and `FMT` the command's VN field, which selects the
/// format: V4-32 (4 words); V3-32 (3); V2-32 / V4-16 (2); S-32 / V2-16 /
/// V4-8 (1). Same values as `expand` for the packed formats.
#[inline(always)]
fn unpack_lanes<const WORDS: usize, const FMT: u8>(src: &[u32; WORDS], usn: bool) -> [u32; 4] {
    let x = src[0];
    if WORDS == 4 {
        [x, src[1], src[2], src[3]]
    } else if WORDS == 3 {
        [x, src[1], src[2], 0]
    } else if WORDS == 2 {
        if FMT == 1 {
            // V2 input repeats its two components into Z/W on the VIF.
            [x, src[1], x, src[1]]
        } else {
            let y = src[1];
            [
                widen16(x, usn),
                widen16(x >> 16, usn),
                widen16(y, usn),
                widen16(y >> 16, usn),
            ]
        }
    } else if FMT == 1 {
        [widen16(x, usn), widen16(x >> 16, usn), widen16(x, usn), widen16(x >> 16, usn)]
    } else if FMT == 3 {
        let b = x.to_le_bytes();
        [
            widen8(b[0], usn),
            widen8(b[1], usn),
            widen8(b[2], usn),
            widen8(b[3], usn),
        ]
    } else {
        [x; 4]
    }
}

/// Expands one packed input vector to x y z w. S: the value in all four
/// fields. Assumption: the fields V2 (z, w) and V3 (w) do not supply are
/// written as 0 (the manual calls them indeterminate).
#[inline]
pub fn expand(raw: u128, vn: u32, vl: u32, usn: bool) -> [u32; 4] {
    if vl == 3 {
        let v = raw as u32;
        return [
            (v & 0x1F) << 3,
            ((v >> 5) & 0x1F) << 3,
            ((v >> 10) & 0x1F) << 3,
            ((v >> 15) & 1) << 7,
        ];
    }
    let eb = 32 >> vl;
    let el = |i: u32| -> u32 {
        let v = (raw >> (i * eb)) as u32;
        match eb {
            32 => v,
            16 if usn => v & 0xFFFF,
            16 => v as u16 as i16 as i32 as u32,
            _ if usn => v & 0xFF,
            _ => v as u8 as i8 as i32 as u32,
        }
    };
    match vn {
        0 => [el(0); 4],
        // The hardware's V2 expansion duplicates XY into ZW.
        1 => [el(0), el(1), el(0), el(1)],
        2 => [el(0), el(1), el(2), 0],
        _ => [el(0), el(1), el(2), el(3)],
    }
}

/// Assumption: in filling write (CL < WL) the positions past CL have no
/// input data; a field whose mask selects "data" there takes the row
/// register R (as if the mask said 01).
fn fill_value(v: &Vif, field: usize) -> u32 {
    v.r[field]
}

#[test]
fn mpg_restore_requires_a_bounded_word_aligned_transfer() {
    for (addr, left, valid) in [(0, 512, true), (4, 1, true), (0x3fff, 2, false),
                                (0, 0, false), (0, 513, false), (0xffff_fffc, 2, false)] {
        let mut vif = Vif::new(1);
        vif.state = State::Mpg { addr, left };
        let mut w = Writer::new();
        vif.save(&mut w);
        assert_eq!(Vif::new(1).load(&mut Reader::new(&w.buf)).is_ok(), valid);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn vcmd(cmd: u32, num: u32, imm: u32) -> u32 {
        cmd << 24 | num << 16 | imm
    }

    /// Feeds a VIF1 a word stream the way the DMAC does, at most `chunk`
    /// words (and never more than the FIFO holds) per run: `usize::MAX`
    /// fills the FIFO, 1 word at a time exercises every partial state.
    fn drive(vif: &mut Vif, vu: &mut Vu, stream: &[u32], chunk: usize) {
        let mut env = VifEnv {
            vu,
            path2: None,
            path2_cap: 0,
            p12_busy: false,
            gif_busy: false,
            p3_image: false,
            micro_written: None,
        };
        let cap = vif.fifo_cap_words();
        let mut pos = 0usize;
        let mut turns = 0usize;
        while pos < stream.len() || !vif.idle() {
            let room = cap.saturating_sub(vif.fifo.len());
            let n = chunk.min(room).min(stream.len() - pos);
            vif.fifo.push_slice(&stream[pos..pos + n]);
            pos += n;
            vif.run(&mut env);
            turns += 1;
            assert!(turns < 2_000_000, "the stream did not finish");
        }
    }

    /// One UNPACK decoded by a plain reference: every output vector from
    /// the bit stream (`expand`), the write cycle's address, the offset /
    /// difference addition and filling positions from R.
    #[allow(clippy::too_many_arguments)]
    fn reference(
        vn: u32,
        vl: u32,
        n: u32,
        usn: bool,
        mode: u32,
        cycle: u32,
        base: u32,
        data: &[u32],
        mem: &mut [u8],
        r: &mut [u32; 4],
    ) {
        let bits = vector_bits(vn, vl);
        let (cl, wl) = cycle_regs(cycle);
        let qmask = (mem.len() / 16 - 1) as u32;
        let mut v = 0u32;
        for k in 0..n {
            let pos = k % wl;
            let addr = if cl >= wl { base + k / wl * cl + pos } else { base + k };
            let filled = cl < wl && pos >= cl;
            let mut lanes = if filled {
                *r
            } else {
                let raw = (0..bits).fold(0u128, |acc, i| {
                    let b = v * bits + i;
                    acc | (((data[(b / 32) as usize] >> (b % 32)) & 1) as u128) << i
                });
                v += 1;
                expand(raw, vn, vl, usn)
            };
            if !filled {
                match mode {
                    1 => lanes = std::array::from_fn(|j| lanes[j].wrapping_add(r[j])),
                    2 => {
                        for j in 0..4 {
                            r[j] = lanes[j].wrapping_add(r[j]);
                            lanes[j] = r[j];
                        }
                    }
                    _ => {}
                }
            }
            let at = (addr & qmask) as usize * 16;
            for j in 0..4 {
                mem[at + j * 4..at + j * 4 + 4].copy_from_slice(&lanes[j].to_le_bytes());
            }
        }
    }

    /// A frame-like stream for one format / mode / cycle: STCYCL, STMOD,
    /// then 256-vector UNPACKs walking VU1 memory.
    fn stream(cmd: u32, mode: u32, cycle: u32, usn: bool, chunks: u32) -> Vec<u32> {
        let bits = vector_bits((cmd >> 2) & 3, cmd & 3);
        let (cl, wl) = cycle_regs(cycle);
        let per = (data_vectors(256, cl, wl) * bits).div_ceil(32) as usize;
        let mut s = Vec::with_capacity(2 + chunks as usize * (per + 1));
        s.push(vcmd(CMD_STCYCL, 0, cycle));
        s.push(vcmd(CMD_STMOD, 0, mode));
        let mut x = 0x9e37_79b9u32;
        for c in 0..chunks {
            let addr = (c * 41 + 7) & 0x3FF;
            s.push(vcmd(cmd, 0, addr | (usn as u32) << 14));
            for _ in 0..per {
                x = x.wrapping_mul(0x2545_f491) ^ 0x1234_5678;
                s.push(x);
            }
        }
        s
    }

    #[cfg(target_arch="x86_64")]
    #[test]
    fn strided_writes_mark_only_the_destination_lanes() {
        for base in 0..16 {
            for stride in 1..=7 {
                let mut expected = [0x1000; 64];
                for count in 1..=130 {
                    let q = base + (count - 1) * stride;
                    expected[q / 16] |= 15 << ((q & 15) * 4);
                    let mut marks = [0x1000; 64];
                    mark_stride(&mut marks, base, stride, count);
                    assert_eq!(marks, expected, "{base} {stride} {count}");
                }
            }
        }
    }

    /// Every format, write mode, write cycle, delivery size and memory
    /// wrap against the reference: the fast paths (word-aligned and
    /// packed) must write the same bytes, the same R registers and
    /// consume the command's input exactly.
    #[test]
    fn fast_unpacks_match_the_reference_in_every_mode_and_cycle() {
        let formats = [
            (0u32, 0u32), (0, 1), (0, 2),
            (1, 0), (1, 1), (1, 2),
            (2, 0), (2, 1), (2, 2),
            (3, 0), (3, 1), (3, 2), (3, 3),
        ];
        let cycles = [
            0x0101u32, 0x0404, 0x0102, 0x0104, 0x0307, 0x0201, 0x0301, 0x0302, 0x0200,
        ];
        let n = 37u32;
        let base = 1019u32;
        let r0 = [10u32, 20, 30, 40];
        for (vn, vl) in formats {
            let bits = vector_bits(vn, vl);
            let cmd = 0x60 | vn << 2 | vl;
            for mode in [0u32, 1, 2] {
                for cycle in cycles {
                    for usn in [false, true] {
                        let (cl, wl) = cycle_regs(cycle);
                        let dv = data_vectors(n, cl, wl);
                        let words = (dv * bits).div_ceil(32) as usize;
                        let data: Vec<u32> = (0..words as u32)
                            .map(|w| (w + 1).wrapping_mul(0x9e37_79b9) ^ 0x5a5a_0f0f)
                            .collect();
                        let mut mem = vec![0xEEu8; 16384];
                        let mut r = r0;
                        reference(vn, vl, n, usn, mode, cycle, base, &data, &mut mem, &mut r);
                        let mut s = vec![
                            vcmd(CMD_STROW, 0, 0),
                            r0[0],
                            r0[1],
                            r0[2],
                            r0[3],
                            vcmd(CMD_STCYCL, 0, cycle),
                            vcmd(CMD_STMOD, 0, mode),
                            vcmd(cmd, n, base | (usn as u32) << 14),
                        ];
                        s.extend(&data);
                        s.push(vcmd(CMD_MARK, 0, 3));
                        let label =
                            format!("vn {vn} vl {vl} mode {mode} cycle {cycle:04X} usn {usn}");
                        for chunk in [1usize, 3, 5, 64, usize::MAX] {
                            let mut vu = Vu::new(1);
                            vu.data.fill(0xEE);
                            let mut vif = Vif::new(1);
                            drive(&mut vif, &mut vu, &s, chunk);
                            assert!(vif.idle(), "{label} chunk {chunk}: not finished");
                            assert_eq!(vif.mark, 3, "{label} chunk {chunk}");
                            assert_eq!(vif.r, r, "{label} chunk {chunk}: R registers");
                            assert!(vu.data == mem, "{label} chunk {chunk}: VU data");
                        }
                    }
                }
            }
        }
    }

    /// The same with MASK: every lane selector in every row, for every
    /// format, write mode, skipping and filling cycle and delivery size.
    /// Protected words keep their bytes and are not reported as written.
    #[test]
    fn masked_unpacks_match_the_reference() {
        let formats = [
            (0u32, 0u32), (0, 1), (0, 2),
            (1, 0), (1, 1), (1, 2),
            (2, 0), (2, 1), (2, 2),
            (3, 0), (3, 1), (3, 2), (3, 3),
        ];
        let (n, base) = (37u32, 1019u32);
        let r0 = [10u32, 20, 30, 40];
        let c0 = [100u32, 200, 300, 400];
        for (f, (vn, vl)) in formats.into_iter().enumerate() {
            let cmd = 0x70 | vn << 2 | vl;
            for mode in [0u32, 1, 2, 3] {
                for cycle in [0x0101u32, 0x0404, 0x0506, 0x0103, 0x0104, 0x0307, 0x0301] {
                    for (m, mask) in [0xffff_ff40u32, 0x1b4e_b1e4, 0xe41b_27d8, 0x90, 0].into_iter().enumerate() {
                        let usn = (f + m) % 2 == 1;
                        let (cl, wl) = cycle_regs(cycle);
                        let words = (data_vectors(n, cl, wl) * vector_bits(vn, vl)).div_ceil(32);
                        let data: Vec<u32> = (0..words).map(|w| (w + 1).wrapping_mul(0x9e37_79b9) ^ 0x5a5a_0f0f).collect();
                        let sel = |k: u32, j: u32| mask >> (((k % wl).min(3) * 4 + j) * 2) & 3;
                        let at = |k: u32, j: u32| {
                            let addr = if cl >= wl { base + k / wl * cl + k % wl } else { base + k };
                            ((addr & 0x3ff) * 4 + j) as usize
                        };
                        // The plain vectors, then the mask. Difference mode
                        // accumulates R only in the lanes that take data.
                        let mut plain = vec![0u8; 16384];
                        reference(vn, vl, n, usn, 0, cycle, base, &data, &mut plain, &mut r0.clone());
                        let (mut mem, mut r, mut written) = (vec![0xEEu8; 16384], r0, [0u64; 64]);
                        for k in 0..n {
                            for j in 0..4 {
                                let w = at(k, j);
                                let filled = cl < wl && k % wl >= cl;
                                let d = u32::from_le_bytes(plain[w * 4..w * 4 + 4].try_into().unwrap());
                                let v = match sel(k, j) {
                                    0 if filled => r[j as usize],
                                    0 if mode == 1 => d.wrapping_add(r[j as usize]),
                                    0 if mode == 2 => { r[j as usize] = d.wrapping_add(r[j as usize]); r[j as usize] }
                                    0 => d,
                                    1 => r[j as usize],
                                    2 => c0[(k % wl).min(3) as usize],
                                    _ => continue,
                                };
                                if mode == 3 { r[j as usize] = v; }
                                mem[w * 4..w * 4 + 4].copy_from_slice(&v.to_le_bytes());
                                written[w >> 6] |= 1 << (w & 63);
                            }
                        }
                        let mut s = vec![vcmd(CMD_STROW, 0, 0), r0[0], r0[1], r0[2], r0[3],
                            vcmd(CMD_STCOL, 0, 0), c0[0], c0[1], c0[2], c0[3],
                            vcmd(CMD_STMASK, 0, 0), mask, vcmd(CMD_STCYCL, 0, cycle), vcmd(CMD_STMOD, 0, mode),
                            vcmd(cmd, n, base | (usn as u32) << 14)];
                        s.extend(&data);
                        s.push(vcmd(CMD_MARK, 0, 3));
                        for chunk in [1usize, 5, usize::MAX] {
                            let label = format!("vn {vn} vl {vl} mode {mode} cycle {cycle:04X} mask {mask:08X} chunk {chunk}");
                            let mut vu = Vu::new(1);
                            vu.data.fill(0xEE);
                            let mut vif = Vif::new(1);
                            vif.track = true;
                            drive(&mut vif, &mut vu, &s, chunk);
                            assert!(vif.idle() && vif.mark == 3, "{label}: not finished");
                            assert_eq!(vif.r, r, "{label}: R registers");
                            assert!(vu.data == mem, "{label}: VU data");
                            assert!(vif.written == written, "{label}: written words");
                        }
                    }
                }
            }
        }
    }

    /// GOW2-like UNPACK streams (256-vector commands, FIFO-fed): the time
    /// per vector of every common format, write mode and write cycle.
    /// Run with `--release -- --ignored --nocapture unpack_bench`.
    #[test]
    #[ignore = "timing benchmark"]
    fn unpack_bench() {
        // (label, UNPACK cmd, STMOD mode, STCYCL, USN)
        let cases: [(&str, u32, u32, u32, bool); 18] = [
            ("V3-8  normal  cl=1 wl=1", 0x6A, 0, 0x0101, false),
            ("V3-8  offset  cl=1 wl=1", 0x6A, 1, 0x0101, false),
            ("V3-8  diff    cl=1 wl=1", 0x6A, 2, 0x0101, false),
            ("V3-8  diff    cl=1 wl=2 fill", 0x6A, 2, 0x0201, false),
            ("V2-16 normal  cl=1 wl=1", 0x65, 0, 0x0101, false),
            ("V2-16 offset  cl=1 wl=1", 0x65, 1, 0x0101, false),
            ("V2-16 dir     cl=2 wl=1 skip", 0x65, 2, 0x0102, false),
            ("V2-16 normal  cl=1 wl=2 fill", 0x65, 0, 0x0201, false),
            ("V4-32 normal  cl=1 wl=1", 0x6C, 0, 0x0101, false),
            ("V4-32 offset  cl=1 wl=1", 0x6C, 1, 0x0101, false),
            ("V4-32 offset  cl=2 wl=1 skip", 0x6C, 1, 0x0102, false),
            ("V3-32 offset  cl=1 wl=1", 0x68, 1, 0x0101, false),
            ("V2-32 diff    cl=1 wl=1", 0x64, 2, 0x0101, false),
            ("S-32  offset  cl=1 wl=1", 0x60, 1, 0x0101, false),
            ("V3-16 diff    cl=1 wl=1", 0x69, 2, 0x0101, false),
            ("V3-16 normal  cl=4 wl=1", 0x69, 0, 0x0104, false),
            ("V4-16 normal  cl=1 wl=1", 0x6D, 0, 0x0101, false),
            ("V4-8  masked  cl=1 wl=1", 0x7E, 0, 0x0101, false),
        ];
        let chunks = 512u32;
        let n = 256.0 * chunks as f64;
        println!("{:34} {:>9} {:>11}  checksum", "case", "ms", "ns/vector");
        for (label, cmd, mode, cycle, usn) in cases {
            let s = stream(cmd, mode, cycle, usn, chunks);
            let mut best = f64::MAX;
            let mut sum = 0u32;
            for _ in 0..3 {
                let mut vu = Vu::new(1);
                let mut vif = Vif::new(1);
                let t = Instant::now();
                drive(&mut vif, &mut vu, &s, 64);
                best = best.min(t.elapsed().as_secs_f64() * 1e3);
                sum = vu
                    .data
                    .iter()
                    .fold(0u32, |a, &b| a.wrapping_mul(31).wrapping_add(b as u32));
            }
            println!(
                "{label:34} {best:9.3} {:11.2}  {sum:08x}",
                best * 1e6 / n
            );
        }
    }
}
