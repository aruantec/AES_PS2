//! GIF path arbitration (EE User's Manual, GIF chapter): PATH1 (VU1
//! XGKICK), PATH2 (VIF1 DIRECT / DIRECTHL) and PATH3 (GIF DMA ch2 or the
//! GIF FIFO window) share one packet parser ([`Gif`], a state per path)
//! and the GS.
//!
//! Rules: a path owns the GIF from its first tag until the end of the
//! packet (EOP); when the GIF is free the highest priority path with
//! data wins (PATH1 > PATH2 > PATH3). PATH3 IMAGE data in intermittent
//! mode (MODE.IMT) is given up every [`IMT_SLICE_QW`] quadwords when
//! PATH1 / PATH2 wait (STAT.IP3); DIRECTHL never interrupts it (the VIF
//! holds it back). PATH3 cannot start a new packet while masked (MODE.M3R
//! or VIF1 MSKPATH3); a packet already started is finished. CTRL.PSE
//! pauses the GIF; a held SIGNAL (`Gs::stalled`) stops it too.

use aruan_snap::{Reader, Writer};

use crate::gs::gif::{DESC_AD, FLG_IMAGE, FLG_PACKED, FLG_REGLIST};
use crate::gs::regs::{FINISH, LABEL, SIGNAL, TRXDIR};
use crate::gs::{Gif, GifEvent, Gs};

pub const GIF_CTRL: u32 = 0x1000_3000;
pub const GIF_MODE: u32 = 0x1000_3010;
pub const GIF_STAT: u32 = 0x1000_3020;
pub const GIF_TAG0: u32 = 0x1000_3040;
pub const GIF_TAG1: u32 = 0x1000_3050;
pub const GIF_TAG2: u32 = 0x1000_3060;
pub const GIF_TAG3: u32 = 0x1000_3070;
pub const GIF_CNT: u32 = 0x1000_3080;
pub const GIF_P3CNT: u32 = 0x1000_3090;
pub const GIF_P3TAG: u32 = 0x1000_30A0;
pub const GIF_FIFO: u32 = 0x1000_6000;

pub const CTRL_RST: u32 = 1 << 0;
pub const CTRL_PSE: u32 = 1 << 3;
pub const MODE_M3R: u32 = 1 << 0;
pub const MODE_IMT: u32 = 1 << 2;

/// Intermittent-mode slice of PATH3 IMAGE data, in quadwords.
pub const IMT_SLICE_QW: u32 = 8;
/// GIF FIFO depth (PATH3), in quadwords.
pub const GIF_FIFO_QW: usize = 16;
/// Assumption: PATH2 data buffered between VIF1 and the GIF, in
/// quadwords (the VIF waits when it is full).
pub const PATH2_QUEUE_QW: usize = 16;

/// A queue of GIF quadwords: a flat vector with a front index. Packets
/// are pushed at the back (XGKICK, VIF1 DIRECT, the GIF FIFO) and taken
/// from the front by [`GifUnit::service`], which consumes whole runs at
/// a time; the storage is reused once the queue empties.
#[derive(Default)]
pub struct Qw {
    q: Vec<[u32; 4]>,
    head: usize,
}

impl Qw {
    pub fn new() -> Qw {
        Qw::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.q.len() - self.head
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.head == self.q.len()
    }

    /// The queued quadwords, oldest first.
    #[inline]
    pub fn as_slice(&self) -> &[[u32; 4]] {
        &self.q[self.head..]
    }

    #[inline]
    pub fn push_back(&mut self, v: [u32; 4]) {
        self.q.push(v);
    }

    pub fn extend(&mut self, it: impl IntoIterator<Item = [u32; 4]>) {
        self.q.extend(it);
    }

    /// Hand a complete packet buffer between the VU worker and the GIF.
    /// Both sides retain reusable storage. A partially read queue must
    /// preserve its head offset, so it still uses the slice path.
    #[cfg(target_arch="x86_64")]
    pub(crate) fn exchange(&mut self, data: &mut Vec<[u32; 4]>) -> bool {
        if self.head != 0 { return false; }
        std::mem::swap(&mut self.q, data);
        true
    }

    /// Appends a whole block.
    pub fn push_slice(&mut self, block: &[[u32; 4]]) {
        self.q.extend_from_slice(block);
    }

    /// Transfers the backing allocation when the complete queue starts at
    /// the front. The caller leaves this queue empty and reusable.
    pub(crate) fn take_owned(&mut self) -> Option<Vec<[u32; 4]>> {
        (self.head == 0).then(|| std::mem::take(&mut self.q))
    }

    pub fn reserve(&mut self, n: usize) {
        if self.head > 0 && self.q.len() + n > self.q.capacity() {
            self.compact();
        }
        self.q.reserve(n);
    }

    #[inline]
    pub fn pop_front(&mut self) -> Option<[u32; 4]> {
        if self.head == self.q.len() {
            return None;
        }
        let v = self.q[self.head];
        self.head += 1;
        if self.head == self.q.len() {
            self.q.clear();
            self.head = 0;
        }
        Some(v)
    }

    /// Drops the oldest `n` quadwords (the GIF service consumed them).
    #[inline]
    pub fn drain_front(&mut self, n: usize) {
        self.head += n;
        if self.head >= self.q.len() {
            self.q.clear();
            self.head = 0;
        } else if self.head >= 512 {
            self.compact();
        }
    }

    fn compact(&mut self) {
        self.q.drain(..self.head);
        self.head = 0;
    }

    /// Takes everything that is queued, oldest first.
    pub fn drain_rest(&mut self) -> std::vec::Drain<'_, [u32; 4]> {
        self.head = 0;
        self.q.drain(..)
    }

    pub fn iter(&self) -> std::slice::Iter<'_, [u32; 4]> {
        self.q[self.head..].iter()
    }

    pub fn clear(&mut self) {
        self.q.clear();
        self.head = 0;
    }

    pub fn from_iter(it: impl IntoIterator<Item = [u32; 4]>) -> Qw {
        Qw {
            q: it.into_iter().collect(),
            head: 0,
        }
    }
}

/// An XGKICK: the clock its pair began issuing at, the length of the queue
/// before its packet, and whether the EE can notice when the packet arrives
/// (it writes SIGNAL, FINISH or LABEL).
pub type Kick = (u64, usize, bool);

/// The first of `kicks` before `end` that has to arrive on time: one the EE
/// can notice, or any if `all`.
pub(crate) fn first_stop(kicks: &[Kick], end: u64, all: bool) -> Option<u64> {
    kicks.iter().take_while(|k| k.0 < end).find(|k| all || k.2).map(|k| k.0)
}

/// The GIF: arbitration, registers, per-path input queues.
pub struct GifUnit {
    pub parser: Gif,
    /// PATH1: packets copied out of VU1 data memory by XGKICK.
    pub p1: Qw,
    /// When set (a VU1 that runs ahead of the machine): the XGKICKs.
    pub p1_marks: Option<Vec<Kick>>,
    /// Packets of a VU1 that ran ahead of the machine, and their marks:
    /// not kicked yet, see [`GifUnit::release`].
    early: Qw,
    early_marks: Vec<Kick>,
    /// PATH2: VIF1 DIRECT data.
    pub p2: Qw,
    /// PATH3: the GIF FIFO (DMA ch2, 0x1000_6000).
    pub p3: Qw,
    /// Path holding the GIF: 0 none, 1..=3.
    pub owner: u8,
    pub ctrl: u32,
    pub mode: u32,
    /// Last GIFtag read (TAG0-TAG3).
    pub tag: [u32; 4],
    /// VIF1 MSKPATH3, mirrored by the machine.
    pub vif_mask: bool,
    /// PATH3 was interrupted inside IMAGE data (STAT.IP3).
    pub ip3: bool,
    /// Per path: the next quadword is a GIFtag.
    expect_tag: [bool; 3],
    /// Per path: FLG, NREG and data units left of the current tag (the
    /// parser's view, kept here for STAT / CNT / P3CNT).
    flg: [u32; 3],
    nreg: [u32; 3],
    left: [u32; 3],
    eop: [bool; 3],
    /// PATH3 IMAGE quadwords since the last slice boundary.
    slice: u32,
    /// Per path, for [`GifUnit::follow`]: the descriptors of a PACKED tag that
    /// writes registers by address (0: none does).
    addressed: [u64; 3],
}

impl Default for GifUnit {
    fn default() -> Self {
        Self::new()
    }
}

impl GifUnit {
    pub fn new() -> Self {
        GifUnit {
            parser: Gif::new(),
            p1: Qw::new(),
            p1_marks: None,
            early: Qw::new(),
            early_marks: Vec::new(),
            p2: Qw::new(),
            p3: Qw::new(),
            owner: 0,
            ctrl: 0,
            mode: 0,
            tag: [0; 4],
            vif_mask: false,
            ip3: false,
            expect_tag: [true; 3],
            flg: [0; 3],
            nreg: [0; 3],
            left: [0; 3],
            eop: [false; 3],
            slice: 0,
            addressed: [0; 3],
        }
    }

    /// CTRL.RST: parser, queues and arbitration back to idle.
    /// Assumption: queued PATH1 / PATH2 data is dropped too.
    pub fn reset(&mut self) {
        let mask = self.vif_mask;
        // Not kicked yet: the reset comes before them.
        let (early, early_marks) = (std::mem::take(&mut self.early), std::mem::take(&mut self.early_marks));
        *self = GifUnit { early, early_marks, ..GifUnit::new() };
        self.vif_mask = mask;
    }

    /// Old states can have an XYZ payload latched as a sixteen-register
    /// PACKED tag. Require nonzero reserved bits and a length beyond a
    /// single DMA block. An ordinary split packet keeps ownership.
    pub(crate) fn orphaned_vertex(&self) -> bool {
        self.owner == 3 && self.p3.is_empty() && self.p1.is_empty()
            && self.ctrl == 0 && self.mode == 0 && !self.ip3
            && self.flg[2] == FLG_PACKED && self.nreg[2] == 16 && self.left[2] != 0
            && self.tag[0] & 0x7fff > 0xfff
            && self.tag[0] <= 0xffff && self.tag[1] <= 0xffff && self.tag[1] & 0x3fff != 0
            && self.tag[2] <= 0xff_ffff && self.tag[3] == 0
    }

    /// A legacy scratchpad DMA read the following draw's header twice.
    /// The duplicated prefix leaves exactly that many trailing QWs, then
    /// one final packet of the same size, both starting at SPR offset 0.
    /// A UV pair was decoded as sixteen PRIM descriptors with reserved
    /// bits set. Only the stopped kernel's load path may discard it.
    pub(crate) fn recover_scratch_tail(&mut self, packet_qw: u32) -> bool {
        let [u, v, z, w] = self.tag;
        if self.owner != 3 || !self.p1.is_empty() || !self.p3.is_empty()
            || self.ctrl != 0 || self.mode != 0 || self.ip3
            || self.parser.in_packet(0) || self.parser.in_packet(1)
            || self.expect_tag[2] || self.flg[2] != FLG_PACKED || self.nreg[2] != 16
            || u > 0x3fff || v == 0 || v > 0x3fff || z != 0 || w != 0
            || !(1..=0x3ff).contains(&packet_qw) || self.left[2] == 0
            || (u * 16).checked_sub(self.left[2]) != Some(2 * packet_qw - 1)
            || self.p2.len() != PATH2_QUEUE_QW
            || !matches!(self.p2.as_slice()[0], [1..=0xffff, 0x1000_0000, 0xe, 0])
        {
            return false;
        }
        // This DIRECT packet has not started yet. Keep every queue word
        // and let VIF1 and the DMAC finish it on the next service point.
        let queued = std::mem::take(&mut self.p2);
        self.reset();
        self.p2 = queued;
        true
    }

    /// Runs VU1 ahead of the machine: its packets are held back until
    /// [`GifUnit::release`] reaches the clock of their XGKICK.
    pub(crate) fn ahead<T>(&mut self, run: impl FnOnce(&mut GifUnit) -> T) -> T {
        std::mem::swap(&mut self.p1, &mut self.early);
        self.p1_marks = Some(std::mem::take(&mut self.early_marks));
        let result = run(self);
        self.early_marks = self.p1_marks.take().unwrap_or_default();
        std::mem::swap(&mut self.p1, &mut self.early);
        result
    }

    /// The clock of the first XGKICK still held back.
    #[inline]
    pub(crate) fn next_kick(&self) -> Option<u64> {
        self.early_marks.first().map(|m| m.0)
    }

    /// The first packet held back that has to arrive on time before `end`.
    #[inline]
    pub(crate) fn next_stop(&self, end: u64, all: bool) -> Option<u64> {
        first_stop(&self.early_marks, end, all)
    }

    /// A queued packet may stay queued where the EE can see it: the GIF is
    /// paused, or another path has it.
    #[inline]
    pub(crate) fn queues(&self) -> bool {
        self.owner != 0 || self.ctrl & CTRL_PSE != 0
    }

    /// The machine reached `now`: queues the packets kicked before it.
    #[inline]
    pub(crate) fn release(&mut self, now: u64) {
        if self.next_kick().is_none_or(|at| at >= now) { return; }
        let n = self.early_marks.partition_point(|m| m.0 < now);
        if n == self.early_marks.len() && self.p1.is_empty() && self.early.head == 0 {
            std::mem::swap(&mut self.p1, &mut self.early);
            self.early_marks.clear();
            return;
        }
        let end = self.early_marks.get(n).map_or(self.early.len(), |m| m.1);
        self.p1.push_slice(&self.early.as_slice()[..end]);
        self.early.drain_front(end);
        self.early_marks.drain(..n);
        for m in &mut self.early_marks { m.1 -= end; }
    }

    /// VU1 was stopped before it got to the packets held back.
    pub(crate) fn forget_early(&mut self) {
        self.early.clear();
        self.early_marks.clear();
    }

    pub fn p3_masked(&self) -> bool {
        self.mode & MODE_M3R != 0 || self.vif_mask
    }

    /// Queued PATH3 data stays where it is until the mask opens.
    pub(crate) fn p3_held(&self) -> bool {
        self.p3_masked() && self.owner != 3 && !self.parser.in_packet(2)
    }

    /// Room in the GIF FIFO (PATH3) for a quadword.
    pub fn p3_can_accept(&self) -> bool {
        self.p3.len() < GIF_FIFO_QW
    }

    /// PATH1 / PATH2 have data queued or own the GIF (FLUSH, MSCALF).
    pub fn p12_busy(&self) -> bool {
        !self.p1.is_empty() || self.parser.in_packet(0) || self.owner == 2
    }

    /// Anything FLUSHA waits for: a packet in flight, or one queued on a
    /// path that can start it. Masked PATH3 requests nothing: RenderWare
    /// (Cold Fear) starts its texture DMA under the mask, and the VIF1
    /// list that opens the mask begins with a FLUSHA.
    pub fn busy(&self) -> bool {
        !self.p1.is_empty()
            || !self.p2.is_empty()
            || (!self.p3.is_empty() && !self.p3_masked())
            || (0..3).any(|p| self.parser.in_packet(p))
    }

    /// PATH3 is inside IMAGE data.
    pub fn p3_image(&self) -> bool {
        !self.expect_tag[2] && self.flg[2] == FLG_IMAGE
    }

    /// Quadwords of IMAGE data PATH2 takes before the next tag, while it has
    /// the GIF and no data waits.
    pub(crate) fn p2_image_left(&self) -> u32 {
        if self.owner == 2 && self.p2.is_empty() && self.p1.is_empty() && self.ctrl & CTRL_PSE == 0
            && !self.expect_tag[1] && self.flg[1] == FLG_IMAGE { self.left[1] } else { 0 }
    }

    /// XGKICK: copies the packet starting at quadword `qaddr` of VU1's
    /// data memory into the PATH1 queue (tags followed to EOP).
    /// The VU supplies its snapshot at transfer time. A packet longer
    /// than the memory is cut there.
    pub fn xgkick(&mut self, data: &[u8], qaddr: u16) -> u32 {
        #[cfg(feature="observe")]
        let start = crate::observe::clock();
        let nq = (data.len() / 16) as u32;
        let rd = |q: u32| -> [u32; 4] {
            let o = ((q % nq) * 16) as usize;
            std::array::from_fn(|i| {
                u32::from_le_bytes(data[o + i * 4..o + i * 4 + 4].try_into().unwrap())
            })
        };
        let mut a = qaddr as u32;
        let mut total = 0u32;
        let mut noticed = false;
        loop {
            let t = rd(a);
            self.p1.push_back(t);
            total += 1;
            a += 1;
            let lo = t[0] as u64 | (t[1] as u64) << 32;
            let nloop = (lo & 0x7FFF) as u32;
            let eop = lo >> 15 & 1 != 0;
            let flg = ((lo >> 58) & 3) as u32;
            let nreg = match (lo >> 60) as u32 & 0xF {
                0 => 16,
                n => n,
            };
            let size = match flg {
                FLG_PACKED => nloop * nreg,
                FLG_REGLIST => (nloop * nreg).div_ceil(2),
                _ => nloop,
            };
            let count=size.min(nq-total);
            self.p1.reserve(count as usize);
            let mut left=count;
            while left!=0 {
                let offset=a%nq;
                let span=left.min(nq-offset);
                let bytes=&data[offset as usize*16..(offset+span) as usize*16];
                self.p1.extend(bytes.chunks_exact(16).map(|q| {
                    let bytes:[u8;16]=q.try_into().unwrap();
                    // SAFETY: identical sizes and every u32 bit pattern is valid.
                    let words=unsafe {std::mem::transmute::<[u8;16],[u32;4]>(bytes)};
                    words.map(u32::from_le)
                }));
                left-=span;
                a+=span;
            }
            total+=count;
            let regs = t[2] as u64 | (t[3] as u64) << 32;
            if flg == FLG_PACKED && self.p1_marks.is_some() {
                let packet = &self.p1.as_slice()[self.p1.len() - count as usize..];
                for r in (0..nreg).filter(|r| regs >> (4 * r) & 0xF == 0xE) {
                    noticed |= packet.iter().skip(r as usize).step_by(nreg as usize)
                        .any(|q| matches!(q[2] as u8, SIGNAL | FINISH | LABEL));
                }
            }
            if eop || total >= nq {
                if let Some(kick) = self.p1_marks.as_mut().and_then(|m| m.last_mut()) { kick.2 = noticed; }
                #[cfg(feature="observe")]
                crate::observe::KICK_NS.update(|ns| ns + crate::observe::since(start));
                return total;
            }
        }
    }

    fn source(&mut self, path: u8) -> &mut Qw {
        match path {
            1 => &mut self.p1,
            2 => &mut self.p2,
            _ => &mut self.p3,
        }
    }

    // An open packet without payload is busy but cannot make progress.
    #[inline]
    pub(crate) fn queued(&self) -> bool {
        !self.p1.is_empty() || !self.p2.is_empty() || !self.p3.is_empty()
    }

    /// Moves queued data into the GS until a path stalls.
    pub fn service(&mut self, gs: &mut Gs) -> bool {
        timed!(crate::observe::Activity::Gif);
        let mut progress = false;
        loop {
            if self.ctrl & CTRL_PSE != 0 || gs.stalled() {
                break;
            }
            if self.owner == 0 {
                self.owner = if !self.p1.is_empty() {
                    1
                } else if !self.p2.is_empty() {
                    2
                } else if !self.p3.is_empty() && (self.parser.in_packet(2) || !self.p3_masked()) {
                    3
                } else {
                    break;
                };
                if self.owner == 3 {
                    self.ip3 = false;
                }
            }
            let path = self.owner;
            if path == 1 && !self.expect_tag[0] && self.left[0] >= 9
                && let Some((n,event)) = self.parser.vertices(self.p1.as_slice(),gs) {
                self.p1.drain_front(n);
                self.left[0] -= n as u32;
                self.expect_tag[0] = event != GifEvent::InTag;
                if event == GifEvent::PacketEnd { self.owner = 0; }
                progress = true;
                continue;
            }
            let p = (path - 1) as usize;
            // Keep intermittent PATH3 on the scalar path so it still
            // yields to competing queues at each slice boundary.
            if (path == 2 || (path == 3 && self.mode & MODE_IMT == 0))
                && !self.expect_tag[p] && self.flg[p] == FLG_IMAGE && self.left[p] >= 2
                && let Some((n, event)) = self.parser.images(p,
                    if path == 2 { self.p2.as_slice() } else { self.p3.as_slice() }, gs)
            {
                self.source(path).drain_front(n);
                self.left[p] -= n as u32;
                self.expect_tag[p] = event != GifEvent::InTag;
                if event == GifEvent::PacketEnd { self.owner = 0; }
                progress = true;
                continue;
            }
            let Some(q) = self.source(path).pop_front() else {
                break;
            };
            progress = true;
            let was_tag = self.expect_tag[p];
            if was_tag {
                self.tag = q;
                let lo = q[0] as u64 | (q[1] as u64) << 32;
                self.flg[p] = ((lo >> 58) & 3).min(FLG_IMAGE as u64) as u32;
                self.nreg[p] = match (lo >> 60) as u32 & 0xF {
                    0 => 16,
                    n => n,
                };
                let nloop = (lo & 0x7FFF) as u32;
                self.eop[p] = lo >> 15 & 1 != 0;
                self.left[p] = match self.flg[p] {
                    FLG_IMAGE => nloop,
                    _ => nloop * self.nreg[p],
                };
                if path == 3 {
                    self.slice = 0;
                }
            } else {
                let used = if self.flg[p] == FLG_REGLIST { 2 } else { 1 };
                self.left[p] = self.left[p].saturating_sub(used);
            }
            match self.parser.qword(p, q, gs) {
                GifEvent::InTag => self.expect_tag[p] = false,
                GifEvent::TagEnd => self.expect_tag[p] = true,
                GifEvent::PacketEnd => {
                    self.expect_tag[p] = true;
                    self.owner = 0;
                    continue;
                }
            }
            if path == 3 && !was_tag && self.flg[2] == FLG_IMAGE && self.mode & MODE_IMT != 0 {
                self.slice += 1;
                if self.slice >= IMT_SLICE_QW {
                    self.slice = 0;
                    if !self.expect_tag[2] && (!self.p1.is_empty() || !self.p2.is_empty()) {
                        self.ip3 = true;
                        self.owner = 0;
                    }
                }
            }
        }
        progress
    }

    /// Follows the tags of path `p` (0-2) through `q` without drawing: the GS's
    /// registers are on the pipe's thread. Ends before a register write the EE
    /// can notice (true) and, if `cut`, behind the end of a packet. Returns the
    /// quadwords passed.
    pub(crate) fn follow(&mut self, p: usize, q: &[[u32; 4]], cut: bool) -> (usize, bool) {
        let mut i = 0;
        while i < q.len() {
            if self.expect_tag[p] {
                let t = q[i];
                i += 1;
                self.tag = t;
                self.flg[p] = (t[1] >> 26 & 3).min(FLG_IMAGE);
                self.nreg[p] = match t[1] >> 28 { 0 => 16, n => n };
                self.eop[p] = t[0] >> 15 & 1 != 0;
                let nloop = t[0] & 0x7FFF;
                self.left[p] = if self.flg[p] == FLG_IMAGE { nloop } else { nloop * self.nreg[p] };
                self.address(p, t[2] as u64 | (t[3] as u64) << 32);
                if p == 2 { self.slice = 0; }
                self.parser.note_packet(p, true);
                if self.left[p] == 0 { self.tag_done(p); } else { self.expect_tag[p] = false; }
            } else {
                let units = if self.flg[p] == FLG_REGLIST { self.left[p].div_ceil(2) } else { self.left[p] };
                let run = &q[i..i + (units as usize).min(q.len() - i)];
                let seen = if self.addressed[p] == 0 { None } else { self.noticed(p, run) };
                let n = seen.unwrap_or(run.len());
                self.pass(p, n as u32);
                i += n;
                if seen.is_some() { return (i, true); }
            }
            if cut && self.expect_tag[p] && self.eop[p] { break; }
        }
        (i, false)
    }

    /// The write [`GifUnit::follow`] ended before: its register and value.
    pub(crate) fn pass_noticed(&mut self, p: usize, q: &[u32; 4]) -> (u8, u64) {
        self.pass(p, 1);
        (q[2] as u8, q[0] as u64 | (q[1] as u64) << 32)
    }

    fn address(&mut self, p: usize, descs: u64) {
        let by_address = self.flg[p] == FLG_PACKED
            && (0..self.nreg[p]).any(|r| (descs >> (4 * r)) as u32 & 15 == DESC_AD);
        self.addressed[p] = if by_address { descs } else { 0 };
    }

    /// `n` quadwords of data on path `p`.
    #[inline]
    fn pass(&mut self, p: usize, n: u32) {
        if n == 0 { return; }
        self.left[p] = self.left[p].saturating_sub(if self.flg[p] == FLG_REGLIST { 2 * n } else { n });
        if self.left[p] == 0 { self.tag_done(p); }
    }

    #[inline]
    fn tag_done(&mut self, p: usize) {
        self.expect_tag[p] = true;
        if self.eop[p] { self.parser.note_packet(p, false); }
    }

    /// The first of `run` that writes a register the EE can notice.
    fn noticed(&self, p: usize, run: &[[u32; 4]]) -> Option<usize> {
        let seen = |q: &[u32; 4]| matches!(q[2] as u8, SIGNAL | FINISH | LABEL)
            || q[2] as u8 == TRXDIR && q[0] & 3 == 1;
        let (descs, n) = (self.addressed[p], self.nreg[p]);
        if n == 1 { return run.iter().position(seen); }
        let at = (n - self.left[p] % n) % n;
        run.iter().zip((0..n).cycle().skip(at as usize))
            .position(|(q, r)| (descs >> (4 * r)) as u32 & 15 == DESC_AD && seen(q))
    }

    /// As [`GifUnit::service`], with the data going to the pipe's thread. A
    /// transfer to the EE ends it: the machine fetches that first.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn route(&mut self, gs: &mut Gs, pipe: &mut crate::pipe::Pipe, now: u64) -> bool {
        let mut progress = false;
        while self.ctrl & CTRL_PSE == 0 && !gs.stalled() && !pipe.readback {
            if self.owner == 0 {
                self.owner = if !self.p2.is_empty() {
                    2
                } else if !self.p3.is_empty() && (self.parser.in_packet(2) || !self.p3_masked()) {
                    self.ip3 = false;
                    3
                } else {
                    break;
                };
            }
            let p = self.owner as usize - 1;
            let mut queue = std::mem::take(self.source(self.owner));
            // Intermittent PATH3 gives way inside its data.
            let slices = p == 2 && self.mode & MODE_IMT != 0;
            let data = !self.expect_tag[p];
            let q = if slices { &queue.as_slice()[..queue.len().min(1)] } else { queue.as_slice() };
            let (mut n, seen) = self.follow(p, q, true);
            if seen {
                let (reg, value) = self.pass_noticed(p, &q[n]);
                n += 1;
                if reg == TRXDIR { pipe.readback = true; } else { gs.write_reg(reg, value); }
            }
            pipe.packet(p, now, &q[..n]);
            queue.drain_front(n);
            *self.source(p as u8 + 1) = queue;
            if n == 0 { break; }
            progress = true;
            if !self.parser.in_packet(p) { self.owner = 0; }
            if slices && data && self.flg[2] == FLG_IMAGE {
                self.slice += 1;
                if self.slice >= IMT_SLICE_QW {
                    self.slice = 0;
                    if !self.expect_tag[2] && !self.p2.is_empty() {
                        self.ip3 = true;
                        self.owner = 0;
                    }
                }
            }
        }
        progress
    }

    /// XGKICKs held back.
    pub(crate) fn held(&self) -> usize { self.early_marks.len() }

    /// Moves the clocks of the XGKICKs held back from number `from` on.
    pub(crate) fn restamp(&mut self, from: usize, clock: impl Fn(u64) -> u64) {
        for m in &mut self.early_marks[from..] { m.0 = clock(m.0); }
    }

    /// The writes the EE can notice in the packets kicked before `now`.
    pub(crate) fn early_noticed(&self, now: u64) -> Vec<(u8, u64)> {
        let mut out = Vec::new();
        for (i, m) in self.early_marks.iter().enumerate().take_while(|(_, m)| m.0 < now) {
            if !m.2 { continue; }
            let end = self.early_marks.get(i + 1).map_or(self.early.len(), |n| n.1);
            let mut q = &self.early.as_slice()[m.1..end];
            let mut tags = GifUnit::new();
            while !q.is_empty() {
                let (n, seen) = tags.follow(0, q, false);
                if !seen { break; }
                out.push(tags.pass_noticed(0, &q[n]));
                q = &q[n + 1..];
            }
        }
        out
    }

    /// The unit for the pipe's thread, which takes the paths where they are;
    /// this one goes on following them, with what is still queued.
    pub(crate) fn lend(&mut self) -> GifUnit {
        let mut there = GifUnit::new();
        std::mem::swap(&mut there.parser, &mut self.parser);
        for p in 0..3 {
            self.parser.note_packet(p, p != 0 && there.parser.in_packet(p));
            self.address(p, there.parser.descriptors(p));
        }
        there.tag = self.tag;
        there.owner = self.owner;
        (there.expect_tag, there.flg, there.nreg) = (self.expect_tag, self.flg, self.nreg);
        (there.left, there.eop) = (self.left, self.eop);
        if self.owner == 1 { self.owner = 0; }
        there
    }

    /// Takes the paths back from `there`, with everything it still held.
    pub(crate) fn take_back(&mut self, there: &mut GifUnit) {
        std::mem::swap(&mut self.parser, &mut there.parser);
        (self.expect_tag, self.flg, self.nreg) = (there.expect_tag, there.flg, there.nreg);
        (self.left, self.eop) = (there.left, there.eop);
        if there.owner == 1 { self.owner = 1; }
        for (mine, theirs) in [(&mut self.p1, &mut there.p1), (&mut self.p2, &mut there.p2), (&mut self.p3, &mut there.p3)] {
            if theirs.is_empty() { continue; }
            theirs.push_slice(mine.as_slice());
            std::mem::swap(mine, theirs);
            theirs.clear();
        }
    }

    /// Data of path `p` (1 or 2) that already has the GIF.
    pub(crate) fn give(&mut self, p: usize, q: &[[u32; 4]]) {
        if self.owner != 1 && self.owner as usize != p + 1 { self.owner = 0; }
        self.source(p as u8 + 1).push_slice(q);
    }

    pub fn stat(&self) -> u32 {
        let mut s = 0;
        s |= (self.mode & MODE_M3R != 0) as u32;
        s |= (self.vif_mask as u32) << 1;
        s |= ((self.mode & MODE_IMT != 0) as u32) << 2;
        s |= ((self.ctrl & CTRL_PSE != 0) as u32) << 3;
        s |= (self.ip3 as u32) << 5;
        s |= (!self.p3.is_empty() as u32) << 6;
        s |= (!self.p2.is_empty() as u32) << 7;
        s |= (!self.p1.is_empty() as u32) << 8;
        s |= ((self.owner != 0) as u32) << 9;
        s |= (self.owner as u32) << 10;
        s |= (self.p3.len().min(31) as u32) << 24;
        s
    }

    fn loopcnt(&self, p: usize) -> u32 {
        match self.flg[p] {
            FLG_IMAGE => self.left[p],
            _ => self.left[p].div_ceil(self.nreg[p].max(1)),
        }
    }

    pub fn read(&self, addr: u32) -> u32 {
        match addr & !0xF {
            GIF_CTRL => self.ctrl & CTRL_PSE,
            GIF_MODE => self.mode,
            GIF_STAT => self.stat(),
            GIF_TAG0 => self.tag[0],
            GIF_TAG1 => self.tag[1],
            GIF_TAG2 => self.tag[2],
            GIF_TAG3 => self.tag[3],
            GIF_CNT => {
                let p = self.owner.max(1) as usize - 1;
                let regcnt = if self.flg[p] == FLG_IMAGE {
                    0
                } else {
                    let n = self.nreg[p].max(1);
                    (n - self.left[p] % n) % n
                };
                (self.loopcnt(p) & 0x7FFF) | (regcnt & 0xF) << 16
            }
            GIF_P3CNT => {
                if self.ip3 {
                    self.loopcnt(2) & 0x7FFF
                } else {
                    0
                }
            }
            GIF_P3TAG => (self.loopcnt(2) & 0x7FFF) | (self.eop[2] as u32) << 15,
            _ => 0,
        }
    }

    pub fn write(&mut self, addr: u32, v: u32) {
        match addr & !0xF {
            GIF_CTRL => {
                if v & CTRL_RST != 0 {
                    self.reset();
                }
                self.ctrl = v & CTRL_PSE;
            }
            GIF_MODE => self.mode = v & (MODE_M3R | MODE_IMT),
            _ => {}
        }
    }

    pub fn save(&self, w: &mut Writer) {
        self.parser.save(w);
        for q in [&self.p1, &self.p2, &self.p3] {
            w.u32(q.len() as u32);
            for x in q.iter() {
                w.u32s(x);
            }
        }
        w.u8(self.owner);
        w.u32(self.ctrl);
        w.u32(self.mode);
        w.u32s(&self.tag);
        w.bool(self.vif_mask);
        w.bool(self.ip3);
        for p in 0..3 {
            w.bool(self.expect_tag[p]);
            w.u32(self.flg[p]);
            w.u32(self.nreg[p]);
            w.u32(self.left[p]);
            w.bool(self.eop[p]);
        }
        w.u32(self.slice);
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        self.parser.load(r)?;
        for i in 0..3 {
            let n = r.u32()? as usize;
            if n > 1 << 20 {
                return Err("gif: bad queue length".into());
            }
            let mut q = Vec::with_capacity(n);
            for _ in 0..n {
                let v = r.u32s()?;
                if v.len() != 4 {
                    return Err("gif: bad queue entry".into());
                }
                q.push([v[0], v[1], v[2], v[3]]);
            }
            let q = Qw::from_iter(q);
            *self.source(i as u8 + 1) = q;
        }
        self.owner = r.u8()?;
        if self.owner > 3 {
            return Err("gif: bad owner".into());
        }
        self.ctrl = r.u32()?;
        self.mode = r.u32()?;
        let t = r.u32s()?;
        if t.len() != 4 {
            return Err("gif: bad tag".into());
        }
        self.tag.copy_from_slice(&t);
        self.vif_mask = r.bool()?;
        self.ip3 = r.bool()?;
        for p in 0..3 {
            self.expect_tag[p] = r.bool()?;
            self.flg[p] = r.u32()?.min(FLG_IMAGE);
            self.nreg[p] = r.u32()?;
            self.left[p] = r.u32()?;
            self.eop[p] = r.bool()?;
        }
        self.slice = r.u32()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::Qw;

    #[test]
    fn queue_ownership_transfer_preserves_only_front_aligned_contents() {
        let packet = [[1, 2, 3, 4], [5, 6, 7, 8]];
        let mut q = Qw::new();
        q.push_slice(&packet);
        let owned = q.take_owned().unwrap();
        assert_eq!(owned, packet);
        assert!(q.is_empty());
        q.push_back([9, 10, 11, 12]);
        assert_eq!(q.as_slice(), &[[9, 10, 11, 12]]);

        q.clear();
        q.push_back([0, 0, 0, 0]);
        q.push_slice(&packet);
        q.drain_front(1);
        assert!(q.take_owned().is_none());
        assert_eq!(q.as_slice(), &packet);
    }
}
