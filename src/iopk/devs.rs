//! Built-in device libraries: cdvdman (disc reads into IOP memory with the
//! drive's timing), libsd (the SPU2 registers / sound memory / auto-DMA
//! through the real SPU2 model), ioman / iomanX (cdrom0: files).
//! Function semantics from the ps2sdk headers (`cdvdman.h`,
//! `libcdvd-common.h`, `libsd-common.h`, `ioman.h`).

use super::*;
use aruanps2_iop::IopBus as _;

/// Bounce buffer for reads that do not land whole sectors in IOP memory
/// (EE destinations, partial sectors): sectors per piece and its size.
pub const BOUNCE_SECTORS: u32 = 16;
pub const BOUNCE_SIZE: u32 = BOUNCE_SECTORS * 2340;
/// `iop_device_ops_t` entries (ps2sdk `ioman.h`; iomanX keeps the order).
pub const DEV_INIT: u32 = 0;
pub const DEV_OPEN: u32 = 3;
pub const DEV_CLOSE: u32 = 4;
pub const DEV_READ: u32 = 5;
pub const DEV_WRITE: u32 = 6;
pub const DEV_LSEEK: u32 = 7;
pub const DEV_IOCTL: u32 = 8;
pub const DEV_REMOVE: u32 = 9;
pub const DEV_MKDIR: u32 = 10;
pub const DEV_RMDIR: u32 = 11;
pub const DEV_DOPEN: u32 = 12;
pub const DEV_DCLOSE: u32 = 13;
pub const DEV_DREAD: u32 = 14;
pub const DEV_GETSTAT: u32 = 15;
pub const DEV_CHSTAT: u32 = 16;

/// Splits "name<unit>:rest" into the device name, unit and the rest.
pub fn split_device(path: &str) -> (String, u32, &str) {
    let Some(colon) = path.find(':') else {
        return (String::new(), 0, path);
    };
    let head = &path[..colon];
    let digits = head.len() - head.trim_end_matches(|c: char| c.is_ascii_digit()).len();
    let name = head[..head.len() - digits].trim_start().to_string();
    let unit = head[head.len() - digits..].parse().unwrap_or(0);
    (name, unit, &path[colon + 1..])
}

/// Largest stream ring cdvdfsv accepts (sectors): bounds a bad init.
pub const STREAM_MAX_SECTORS: u32 = 1024;
/// IOP DMA CHCR sync mode 1 (blocks of BCR's size, the drive's pace).
pub const CHCR_BLOCK_MODE: u32 = 1 << 9;

/// sceCdRead completion code passed to the cdvdman callback
/// (SCECdFuncRead).
pub const CD_FUNC_READ: u32 = 1;
/// SCECdFuncSeek in the public ps2sdk libcdvd-common.h callback enum.
const CD_FUNC_SEEK: u32 = 4;
/// sceCdDiskReady answers (libcdvd-common.h: SCECdComplete / SCECdNotReady).
pub const CD_COMPLETE: u32 = 2;
pub const CD_NOT_READY: u32 = 6;
/// sceCdStatus while idle (paused, spinning) / reading.
pub const CD_STAT_PAUSE: u32 = 0x0A;
pub const CD_STAT_READ: u32 = 0x06;
/// Assumption: the console clock cdvdman reports starts at 2001-01-01
/// 00:00:00 and runs with emulated IOP time (as the RPC-level IOP).
pub const CLOCK_ORIGIN: u64 = 366 * 86400;

/// SPU2 register offsets (per core: + 0x400 * core).
const SPU_CORE: u32 = 0x400;
const R_PMON: u32 = 0x180;
const R_MMIX: u32 = 0x198;
const R_ATTR: u32 = 0x19A;
const R_IRQA: u32 = 0x19C;
const R_KOFF: u32 = 0x1A4;
const R_TSA: u32 = 0x1A8;
const R_ADMAS: u32 = 0x1B0;
const R_VADDR: u32 = 0x1C0;
const R_ESA: u32 = 0x2E0;
const R_EEA: u32 = 0x33C;
const R_ENDX: u32 = 0x340;
const R_MVOL: u32 = 0x760;
const R_IRQINFO: u32 = 0x7C2;
/// Initial voice and PCM routes. Core 1 also carries core 0 dry
/// through its external input (AVOL).
pub const SD_INIT_MMIX: u16 = 0x0FF0;
/// Auto-DMA blocks: 256 left + 256 right samples.
const ADMA_BYTES: u32 = 1024;

fn bcd(v: u32) -> u8 {
    ((v / 10) << 4 | (v % 10)) as u8
}

impl IopKernel {
    // ---- cdvdman -------------------------------------------------------------

    /// Writes a CDVD register through the IOP's bus (as cdvdman does).
    fn cd_reg_w(&mut self, off: u32, v: u8, ctx: &mut IopCtx) {
        self.iop.hw.now = self.now();
        IopView {
            hw: &mut self.iop.hw,
            ctx,
        }
        .write8(crate::iop_bus::CDVD_BASE + off, v);
    }

    fn cd_reg_r(&mut self, off: u32, ctx: &mut IopCtx) -> u8 {
        self.iop.hw.now = self.now();
        IopView {
            hw: &mut self.iop.hw,
            ctx,
        }
        .read8(crate::iop_bus::CDVD_BASE + off)
    }

    /// Starts `n` sectors of `bs` bytes from `lbn` into IOP memory at
    /// `buf`: DMA channel 3 set up for the sectors, then the drive's N
    /// command ReadCd (lbn, count, retries, speed, block size code).
    fn cd_hw_read(&mut self, lbn: u32, n: u32, buf: u32, bs: u32, ctx: &mut IopCtx) {
        let base = crate::iop_bus::IOP_DMA_BASE + 0x10 * crate::iop_bus::IOP_CH_CDVD as u32;
        {
            self.iop.hw.now = self.now();
            let mut v = IopView {
                hw: &mut self.iop.hw,
                ctx,
            };
            v.write32(base, buf & 0x1F_FFFF);
            v.write32(base + 4, n << 16 | bs / 4);
            v.write32(base + 8, crate::iop_bus::IOP_CHCR_START | CHCR_BLOCK_MODE);
        }
        let code = match bs {
            2328 => 1,
            2340 => 2,
            _ => 0,
        };
        let mut p = Vec::with_capacity(11);
        p.extend_from_slice(&lbn.to_le_bytes());
        p.extend_from_slice(&n.to_le_bytes());
        p.extend_from_slice(&[0, 0, code]);
        for b in p {
            self.cd_reg_w(crate::cdvd::R_NSTAT, b, ctx);
        }
        self.cd_reg_w(crate::cdvd::R_NCMD, crate::cdvd::N_READ_CD, ctx);
        self.k.cd.read = Some((lbn, n, buf, bs));
    }

    /// Queues a read; it starts at once when the drive is free.
    pub(crate) fn cd_queue(&mut self, job: CdJob, ctx: &mut IopCtx) {
        self.k.cd.jobs.push_back(job);
        if self.k.cd.read.is_none() {
            self.cd_next(ctx);
        }
    }

    /// Starts the next piece of the first queued read.
    fn cd_next(&mut self, ctx: &mut IopCtx) {
        let Some(j) = self.k.cd.jobs.front().cloned() else {
            return;
        };
        if ctx.cdvd.is_none() || ctx.disc.is_none() {
            // No drive / disc: the read ends with an error at once.
            self.k.cd.error = 0x01;
            self.cd_finish(ctx);
            return;
        }
        // A module seek shares the command queue with reads. The zero
        // block size denotes a positioning command without a DMA transfer.
        if j.module && j.bs == 0 {
            for b in j.lbn.to_le_bytes() {
                self.cd_reg_w(crate::cdvd::R_NSTAT, b, ctx);
            }
            self.cd_reg_w(crate::cdvd::R_NCMD, crate::cdvd::N_SEEK, ctx);
            self.k.cd.read = Some((j.lbn, 0, 0, 0));
            return;
        }
        let left = j.sectors - j.done;
        // Channel 3 moves words: a file read may name any address, and the
        // drive's data would land up to three bytes below it (Cars
        // Race-O-Rama reads a track's file in such pieces, lost three bytes
        // of a table and ran off the end of memory).
        let direct = !j.ee && j.skip == 0 && j.want == j.sectors * j.bs && j.dst & 3 == 0;
        let (n, buf) = if direct {
            (left, j.dst + j.done * j.bs)
        } else {
            (left.min(BOUNCE_SECTORS), self.k.cd.bounce)
        };
        self.cd_hw_read(j.lbn + j.done, n, buf, j.bs, ctx);
        if direct && j.sid == crate::iop_hle::SID_CD_NCMD && j.h.get(4) == Some(&0x0d)
            && let Some(cd) = ctx.cdvd.as_deref_mut()
        {
            cd.stream_to_iop(self.now());
        }
    }

    /// Called after every IOP run: a read whose sectors are all in memory
    /// (drive done, channel 3 idle) completes.
    pub(crate) fn cd_poll(&mut self, ctx: &mut IopCtx) {
        let Some((lbn, n, buf, bs)) = self.k.cd.read else {
            return;
        };
        if bs == 0 && ctx.cdvd.as_deref().is_some_and(|c| c.seeking()) {
            return;
        }
        let ch3 = self.iop.hw.dma.ch[crate::iop_bus::IOP_CH_CDVD].chcr;
        let drive_done = ctx.cdvd.as_deref().is_none_or(|c| !c.reading());
        if !drive_done || ch3 & crate::iop_bus::IOP_CHCR_START != 0 {
            return;
        }
        // cdvdman acknowledges the drive's interrupt reasons and reads the
        // error register.
        let err = self.cd_reg_r(crate::cdvd::R_ERROR, ctx) as u32;
        self.cd_reg_w(crate::cdvd::R_ISTAT, 0xFF, ctx);
        self.iop.hw.intc.stat &= !(1 << crate::iop_bus::IOP_INT_CDVD);
        self.k.cd.read = None;
        self.k.cd.error = err;
        self.k.cd.next_lba = lbn + n;
        self.k.cd.reads += n as u64;
        let Some(j) = self.k.cd.jobs.front_mut() else {
            return;
        };
        let progress = if j.sid == crate::iop_hle::SID_CD_NCMD && matches!(j.h.get(4), Some(1..=3)) {
            j.v0
        } else { 0 };
        let start = j.done * j.bs;
        j.done += n;
        let (skip, want, ee, dst) = (j.skip, j.want, j.ee, j.dst);
        let direct = buf != self.k.cd.bounce;
        if !direct {
            // Bytes [start, start + n * bs) of the stream; deliver the part
            // inside [skip, skip + want).
            let lo = start.max(skip);
            let hi = (start + n * bs).min(skip + want);
            if hi > lo {
                let data = self.rbytes(buf + (lo - start), (hi - lo) as usize);
                let at = dst + (lo - skip);
                if ee {
                    let mut blocks = vec![(at, data)];
                    if progress != 0 && progress & 15 == 0 {
                        // This is a separate quadword DMA, visible while the
                        // read is pending, before the completion interrupt.
                        blocks.push((progress, (hi as u128 - skip as u128).to_le_bytes().to_vec()));
                    }
                    self.emit_read(blocks, dst, dst + want);
                } else {
                    self.wbytes(at, &data);
                }
                if let Some(j) = self.k.cd.jobs.front_mut() {
                    j.sent += hi - lo;
                }
            }
        }
        let finished = self
            .k
            .cd
            .jobs
            .front()
            .is_some_and(|j| j.done >= j.sectors || err != 0);
        if finished {
            self.cd_finish(ctx);
        } else {
            self.cd_next(ctx);
        }
    }

    /// sceCdGetReadPos: the bytes a module's running sceCdRead has put into
    /// its buffer; 0 without one. Measured on Dead or Alive 2 Hardcore's
    /// sound driver, which takes the buffer chunk by chunk as the value
    /// passes each chunk's end, and repeats a finished read until
    /// `sceCdGetError() + sceCdGetReadPos()` is 0.
    fn cd_read_pos(&self) -> u32 {
        let c = &self.k.cd;
        match (c.read, c.jobs.front()) {
            (Some(_), Some(j)) if j.module && !j.ee && j.bs != 0 => {
                let at = self.iop.hw.dma.ch[crate::iop_bus::IOP_CH_CDVD].madr;
                at.wrapping_sub(j.dst).min(j.sectors * j.bs)
            }
            _ => 0,
        }
    }

    /// The first queued read ended: its answer, then the next read.
    fn cd_finish(&mut self, ctx: &mut IopCtx) {
        let Some(j) = self.k.cd.jobs.pop_front() else {
            return;
        };
        let mut calls = Vec::new();
        if j.module && j.last {
            self.k.cd.busy = false;
            for i in self.waiting(|w| *w == Wait::CdSync) {
                self.wake(i, 0);
            }
        }
        if (j.module && j.last) || j.sid != 0 {
            // Report one completion per command, even for chained reads.
            if let Some((func, gp)) = self.k.cd.callback {
                calls.push(HCall {
                    func,
                    a0: if j.module && j.bs == 0 { CD_FUNC_SEEK } else { CD_FUNC_READ },
                    gp,
                    kind: 2,
                    ..Default::default()
                });
            }
        }
        if j.stream {
            self.k.cd.st_fill = false;
            if j.v0 == self.k.cd.st_epoch && self.k.cd.error == 0 {
                self.k.cd.st_avail += j.sectors;
                self.k.cd.stream_lba = j.lbn + j.sectors;
            }
        }
        if j.thread != 0
            && let Some(i) = self.thread_ix(j.thread)
            && self.k.threads[i].wait == Wait::CdIo
        {
            self.wake(i, j.v0);
        }
        if j.sid != 0 {
            let mut extra = Vec::new();
            if j.rem != 0 {
                extra.push((j.rem, vec![0u8; 16]));
            }
            if j.sid == crate::iop_hle::SID_FILEIO && let &[value, sema, addr] = j.result.as_slice() {
                let c = crate::iop_hle::FileCompletion { sema, addr };
                c.append(value, &mut extra);
                self.service_reply(j.sid, &j.h, &[1], extra);
            } else {
                self.service_reply(j.sid, &j.h, &j.result, extra);
            }
        }
        self.enter_intr(calls);
        if self.k.cd.read.is_none() && !self.k.cd.jobs.is_empty() {
            self.cd_next(ctx);
        }
        self.st_kick(ctx);
    }

    /// Keeps cdvdfsv's stream ring filling while the stream runs and the
    /// drive has nothing else to do: the next sectors after the buffered
    /// ones, up to the ring's end or [`BOUNCE_SECTORS`].
    pub(crate) fn st_kick(&mut self, ctx: &mut IopCtx) {
        let c = &self.k.cd;
        if !c.stream_on
            || c.st_fill
            || c.st_max == 0
            || c.st_avail >= c.st_max
            || !c.jobs.is_empty()
        {
            return;
        }
        let wr = (c.st_rd + c.st_avail) % c.st_max;
        let n = (c.st_max - c.st_avail).min(c.st_max - wr).min(BOUNCE_SECTORS);
        let job = CdJob {
            lbn: c.stream_lba,
            sectors: n,
            bs: 2048,
            want: n * 2048,
            dst: c.st_buf + wr * 2048,
            stream: true,
            v0: c.st_epoch,
            ..Default::default()
        };
        self.k.cd.st_fill = true;
        self.cd_queue(job, ctx);
    }

    /// A blocking read for the current thread: it waits (`Wait::CdIo`)
    /// and resumes with `v0` when the data is in IOP memory.
    fn cd_read_blocking(&mut self, mut job: CdJob, v0: u32, ctx: &mut IopCtx) {
        match self.k.current.filter(|_| !self.in_intr()) {
            Some(t) => {
                job.thread = t;
                job.v0 = v0;
                self.ret(v0);
                self.cd_queue(job, ctx);
                if self.k.cd.jobs.iter().any(|j| j.thread == t) {
                    self.block(Wait::CdIo);
                }
            }
            None => {
                self.note("blocking disc read outside a thread refused".into());
                self.ret(0);
            }
        }
    }

    /// A module's read of whole sectors into IOP memory.
    fn module_read(lbn: u32, n: u32, buf: u32, bs: u32, last: bool) -> CdJob {
        CdJob {
            lbn,
            sectors: n,
            bs,
            want: n * bs,
            dst: buf,
            module: true,
            last,
            ..Default::default()
        }
    }

    /// The disc type the drive reports (register 0x0F).
    pub(crate) fn cd_disc_type(&mut self, ctx: &mut IopCtx) -> u8 {
        if ctx.cdvd.is_none() {
            return crate::cdvd::DISC_NONE;
        }
        if let Some(cd) = ctx.cdvd.as_deref_mut() {
            cd.set_dma_ready(
                self.iop.hw.dma.ch[crate::iop_bus::IOP_CH_CDVD].chcr
                    & crate::iop_bus::IOP_CHCR_START
                    != 0,
            );
            cd.advance(self.iop.cpu.cycles, ctx.disc.as_deref_mut());
        }
        self.cd_reg_r(crate::cdvd::R_TYPE, ctx)
    }

    /// A read of `n` bytes of an open disc file from its position.
    pub(crate) fn file_job(f: &File, n: u32, dst: u32, ee: bool) -> CdJob {
        let first = f.pos / 2048;
        let skip = f.pos % 2048;
        CdJob {
            lbn: f.lba + first,
            sectors: (skip + n).div_ceil(2048),
            bs: 2048,
            skip,
            want: n,
            ee,
            dst,
            ..Default::default()
        }
    }

    fn cd_search(&mut self, fp: u32, name: &str, ctx: &mut IopCtx) -> bool {
        let Some(disc) = ctx.disc.as_deref_mut() else {
            return false;
        };
        let Some(e) = disc.find(&crate::iop_hle::disc_path(name)) else {
            return false;
        };
        self.w32(fp, e.lba);
        self.w32(fp + 4, e.size as u32);
        let mut n = e.name.into_bytes();
        n.resize(16, 0);
        n[15] = 0;
        self.wbytes(fp + 8, &n);
        self.wbytes(fp + 24, &[0; 8]);
        true
    }

    pub(crate) fn call_cdvdman(&mut self, name: &str, ctx: &mut IopCtx) -> bool {
        let (a0, a1, a2, a3) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3));
        match name {
            "sceCdInit"
            | "sceCdMmode"
            | "sceCdSetTimeout"
            | "sceCdStInit"
            | "sceCdCtrlADout"
            | "sceCdAutoAdjustCtrl" => self.ret(1),
            "sceCdRead" | "sceCdRead0" => {
                let bs = match if a3 != 0 { self.r8(a3 + 2) } else { 0 } {
                    1 => 2328,
                    2 => 2340,
                    _ => 2048,
                };
                if self.k.cd.busy {
                    self.ret(0);
                } else {
                    self.k.cd.busy = true;
                    self.k.cd.error = 0;
                    self.ret(1);
                    self.cd_queue(Self::module_read(a0, a1.max(1), a2, bs, true), ctx);
                }
            }
            "sceCdReadChain" => {
                // Entries (lbn, sectors, IOP buffer) up to an all-ones one,
                // read one after the other.
                if self.k.cd.busy {
                    self.ret(0);
                    return true;
                }
                let mut p = a0;
                let mut list = Vec::new();
                loop {
                    let (lbn, n, buf) = (self.r32(p), self.r32(p + 4), self.r32(p + 8));
                    if lbn == u32::MAX || n == u32::MAX || buf == u32::MAX || list.len() >= 64 {
                        break;
                    }
                    list.push((lbn, n.max(1), buf));
                    p += 12;
                }
                if list.is_empty() {
                    self.ret(0);
                    return true;
                }
                self.k.cd.busy = true;
                self.k.cd.error = 0;
                self.ret(1);
                let last = list.len() - 1;
                for (i, (lbn, n, buf)) in list.into_iter().enumerate() {
                    self.cd_queue(Self::module_read(lbn, n, buf, 2048, i == last), ctx);
                }
            }
            "sceCdSync" => {
                if a0 & 1 != 0 {
                    self.ret(self.k.cd.busy as u32);
                } else if self.k.cd.busy {
                    if self.k.current.is_some() && !self.in_intr() {
                        self.ret(0);
                        self.block(Wait::CdSync);
                    } else {
                        self.ret(1);
                    }
                } else {
                    self.ret(0);
                }
            }
            "sceCdCheckCmd" => self.ret(!self.k.cd.busy as u32),
            "sceCdGetError" => self.ret(self.k.cd.error),
            "sceCdGetDiskType" => {
                let t = self.cd_disc_type(ctx);
                self.ret(t as u32);
            }
            "sceCdDiskReady" => self.ret(if self.k.cd.read.is_some() {
                CD_NOT_READY
            } else {
                CD_COMPLETE
            }),
            "sceCdStatus" => self.ret(if self.k.cd.read.is_some() {
                CD_STAT_READ
            } else {
                CD_STAT_PAUSE
            }),
            "sceCdSearchFile" | "sceCdLayerSearchFile" => {
                let n = self.rstr(a1, 256);
                let ok = self.cd_search(a0, &n, ctx);
                self.ret(ok as u32);
            }
            "sceCdSeek" => {
                if self.k.cd.busy {
                    self.ret(0);
                } else {
                    self.k.cd.busy = true;
                    self.k.cd.error = 0;
                    self.ret(1);
                    self.cd_queue(CdJob { module: true, last: true, lbn: a0, ..Default::default() }, ctx);
                }
            }
            "sceCdStandby" | "sceCdStop" | "sceCdPause" | "sceCdNop" | "sceCdBreak" => {
                if name == "sceCdBreak" && self.k.cd.busy {
                    // The module's own reads stop (the drive's BREAK); reads
                    // of the services carry on.
                    if self.k.cd.jobs.front().is_some_and(|j| j.module) && self.k.cd.read.is_some()
                    {
                        self.cd_reg_w(crate::cdvd::R_BREAK, 0, ctx);
                        self.k.cd.read = None;
                    }
                    self.k.cd.jobs.retain(|j| !j.module);
                    self.k.cd.busy = false;
                    for i in self.waiting(|w| *w == Wait::CdSync) {
                        self.wake(i, 0);
                    }
                    if self.k.cd.read.is_none() {
                        self.cd_next(ctx);
                    }
                }
                self.ret(1);
            }
            "sceCdTrayReq" => {
                if a1 != 0 {
                    self.w32(a1, 0);
                }
                self.ret(1);
            }
            "sceCdCallback" => {
                let old = self.k.cd.callback.map(|c| c.0).unwrap_or(0);
                let gp = self.iop.cpu.gpr[28];
                self.k.cd.callback = (a0 != 0).then_some((a0, gp));
                self.ret(old);
            }
            "sceCdPOffCallback" => self.ret(0),
            "sceCdReadClock" => {
                let secs = CLOCK_ORIGIN + self.now() / IOP_HZ;
                let (y, mo, d, h, mi, s) = crate::cdvd::civil(secs);
                let b = [0, bcd(s), bcd(mi), bcd(h), 0, bcd(d), bcd(mo), bcd(y % 100)];
                self.wbytes(a0, &b);
                self.ret(1);
            }
            "sceCdReadDvdDualInfo" => {
                let lb = ctx.disc.as_deref().and_then(|d| d.layer_break());
                self.w32(a0, lb.is_some() as u32);
                self.w32(a1, lb.unwrap_or(0));
                self.ret(1);
            }
            "sceCdGetReadPos" => {
                let v = self.cd_read_pos();
                self.ret(v);
            }
            "sceCdRI"
            | "sceCdRM"
            | "sceCdRV"
            | "sceCdReadModelID"
            | "sceCdReadGUID"
            | "sceCdReadDiskID"
            | "sceCdApplySCmd"
            | "sceCdApplyNCmd"
            | "sceCdGetToc"
            | "sceCdReadSUBQ"
            | "sceCdPowerOff"
            | "sceCdDoesUniqueKeyExist"
            | "sceCdApplySCmd2"
            | "sceCdRE" => {
                if a0 != 0
                    && matches!(
                        name,
                        "sceCdRI"
                            | "sceCdRM"
                            | "sceCdReadModelID"
                            | "sceCdReadGUID"
                            | "sceCdReadDiskID"
                    )
                {
                    self.w32(a0, 0);
                    self.w32(a0 + 4, 0);
                }
                self.ret(1);
            }
            "sceCdReadCDDA" => self.ret(0),
            "sceCdPosToInt" => {
                let b = |v: u8| (v >> 4) as u32 * 10 + (v & 15) as u32;
                let (m, s, f) = (b(self.r8(a0)), b(self.r8(a0 + 1)), b(self.r8(a0 + 2)));
                self.ret((m * 60 + s) * 75 + f - 150);
            }
            "sceCdIntToPos" => {
                let l = a0 + 150;
                let v = [bcd(l / 75 / 60), bcd(l / 75 % 60), bcd(l % 75), 0];
                self.wbytes(a1, &v);
                self.ret(a1);
            }
            "sceCdStStart" | "sceCdStSeek" | "sceCdStSeekF" => {
                self.k.cd.stream_lba = a0;
                self.k.cd.stream_on = true;
                self.ret(1);
            }
            "sceCdStRead" => {
                // (sectors, buffer, mode, err*): the calling thread waits
                // for the sectors.
                let lba = self.k.cd.stream_lba;
                self.k.cd.stream_lba = lba + a0;
                if a3 != 0 {
                    self.w32(a3, 0);
                }
                let job = CdJob {
                    lbn: lba,
                    sectors: a0,
                    bs: 2048,
                    want: a0 * 2048,
                    dst: a1,
                    ..Default::default()
                };
                if a0 == 0 {
                    self.ret(0);
                } else {
                    self.cd_read_blocking(job, a0, ctx);
                }
            }
            "sceCdStStop" => {
                self.k.cd.stream_on = false;
                self.ret(1);
            }
            "sceCdStStat" => self.ret(if self.k.cd.stream_on { 0x80 } else { 0 }),
            "sceCdStPause" | "sceCdStResume" => self.ret(1),
            "sceGetFsvRbuf" | "sceCdstm0Cb" | "sceCdstm1Cb" | "sceCdSC" | "sceCdRC" => self.ret(0),
            _ => return false,
        }
        true
    }

    // ---- libsd ------------------------------------------------------------------

    fn spu_w(&mut self, off: u32, v: u16) {
        self.iop.hw.spu2.0.write16(off, v);
    }
    fn spu_r(&mut self, off: u32) -> u16 {
        self.iop.hw.spu2.0.read16(off)
    }

    /// Register offset of a libsd voice / core parameter entry.
    fn sd_param_reg(entry: u32) -> Option<u32> {
        let core = entry & 1;
        let voice = (entry >> 1) & 0x1F;
        let p = (entry >> 8) & 0xFF;
        let base = core * SPU_CORE;
        Some(match p {
            0..=7 => base + voice * 0x10 + p * 2,
            8 => base + R_MMIX,
            9..=0x12 => R_MVOL + core * 0x28 + (p - 9) * 2,
            _ => return None,
        })
    }

    fn sd_switch_reg(entry: u32) -> Option<u32> {
        let core = entry & 1;
        let base = core * SPU_CORE;
        Some(
            base + match (entry >> 8) & 0xFF {
                0x13 => R_PMON,
                0x14 => R_PMON + 4,
                0x15 => R_KOFF - 4,
                0x16 => R_KOFF,
                0x17 => R_ENDX,
                0x18 => R_PMON + 8,
                0x19 => R_PMON + 0xC,
                0x1A => R_PMON + 0x10,
                0x1B => R_PMON + 0x14,
                _ => return None,
            },
        )
    }

    /// Byte address register pair (high halfword first) of an address entry.
    fn sd_addr_reg(entry: u32) -> Option<u32> {
        let core = entry & 1;
        let voice = (entry >> 1) & 0x1F;
        let base = core * SPU_CORE;
        Some(match (entry >> 8) & 0xFF {
            0x1C => base + R_ESA,
            0x1D => base + R_EEA,
            0x1E => base + R_TSA,
            0x1F => base + R_IRQA,
            0x20 => base + R_VADDR + voice * 0xC,
            0x21 => base + R_VADDR + voice * 0xC + 4,
            0x22 => base + R_VADDR + voice * 0xC + 8,
            _ => return None,
        })
    }

    fn sd_set_param(&mut self, e: u32, v: u32) {
        if let Some(r) = Self::sd_param_reg(e) {
            self.spu_w(r, v as u16);
        }
    }
    fn sd_get_param(&mut self, e: u32) -> u32 {
        Self::sd_param_reg(e)
            .map(|r| self.spu_r(r) as u32)
            .unwrap_or(0)
    }
    fn sd_set_switch(&mut self, e: u32, v: u32) {
        if let Some(r) = Self::sd_switch_reg(e) {
            self.spu_w(r, v as u16);
            self.spu_w(r + 2, (v >> 16) as u16 & 0xFF);
        }
    }
    fn sd_get_switch(&mut self, e: u32) -> u32 {
        Self::sd_switch_reg(e)
            .map(|r| self.spu_r(r) as u32 | (self.spu_r(r + 2) as u32 & 0xFF) << 16)
            .unwrap_or(0)
    }
    fn sd_set_addr(&mut self, e: u32, v: u32) {
        if let Some(r) = Self::sd_addr_reg(e) {
            let w = v >> 1;
            self.spu_w(r, (w >> 16) as u16 & 0xF);
            self.spu_w(r + 2, w as u16);
        }
    }
    fn sd_get_addr(&mut self, e: u32) -> u32 {
        Self::sd_addr_reg(e)
            .map(|r| ((self.spu_r(r) as u32 & 0xF) << 16 | self.spu_r(r + 2) as u32) << 1)
            .unwrap_or(0)
    }

    fn sd_core_attr(&mut self, e: u32, v: Option<u32>) -> u32 {
        let core = e & 1;
        let reg = core * SPU_CORE + R_ATTR;
        let (shift, mask) = match e & !1 {
            2 => (7, 1),
            4 => (6, 1),
            6 => (14, 1),
            8 => (8, 0x3F),
            _ => return 0,
        };
        let cur = self.spu_r(reg) as u32;
        match v {
            Some(v) => {
                let n = (cur & !(mask << shift)) | ((v & mask) << shift);
                self.spu_w(reg, n as u16);
                0
            }
            None => (cur >> shift) & mask,
        }
    }

    /// IOP memory <-> sound memory at `spu` (byte address) through the
    /// core's transfer port.
    fn sd_trans(&mut self, core: u32, read: bool, iop: u32, spu: u32, size: u32) {
        let base = (core & 1) * SPU_CORE;
        let w = spu >> 1;
        self.spu_w(base + R_TSA, (w >> 16) as u16 & 0xF);
        self.spu_w(base + R_TSA + 2, w as u16);
        let n = (size / 2) as usize;
        let s = &mut self.iop.hw.spu2.0;
        if read {
            let mut half = vec![0u16; n];
            s.dma_read(core as usize & 1, &mut half);
            let b: Vec<u8> = half.iter().flat_map(|h| h.to_le_bytes()).collect();
            self.wbytes(iop, &b);
        } else {
            let b = self.rbytes(iop, n * 2);
            let half: Vec<u16> = b
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            self.iop.hw.spu2.0.dma_write(core as usize & 1, &half);
        }
        self.iop.cpu.cycles += size as u64 / 8;
    }

    /// Transfer-done handlers of channel `ch` (interrupt context).
    fn sd_trans_done(&mut self, ch: u32) -> Vec<HCall> {
        let mut v = Vec::new();
        let ch = (ch & 1) as usize;
        if let Some((f, a, gp)) = self.k.sd.trans[ch] {
            v.push(HCall {
                func: f,
                a0: ch as u32,
                a1: a,
                gp,
                ..Default::default()
            });
        }
        if let Some((f, gp)) = self.k.sd.trans_cb[ch] {
            v.push(HCall {
                func: f,
                a0: 0,
                gp,
                ..Default::default()
            });
        }
        v
    }

    pub(crate) fn call_libsd(&mut self, name: &str) -> bool {
        let (a0, a1, a2, a3) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3));
        let gp = self.iop.cpu.gpr[28];
        match name {
            "sceSdInit" => {
                for core in 0..2u32 {
                    let b = core * SPU_CORE;
                    self.spu_w(b + R_ATTR, 0xC000); // Core on, voice output enabled.
                    self.spu_w(b + R_KOFF, 0xFFFF);
                    self.spu_w(b + R_KOFF + 2, 0xFF);
                    self.spu_w(b + R_MMIX, SD_INIT_MMIX | if core == 1 { 0xc } else { 0 });
                    if core == 1 {
                        self.spu_w(R_MVOL + 0x28 + 8, 0x7fff);
                        self.spu_w(R_MVOL + 0x28 + 10, 0x7fff);
                    }
                    self.spu_w(b + R_ADMAS, 0);
                    self.spu_w(R_MVOL + core * 0x28 + 0xC, 0x7FFF);
                    self.spu_w(R_MVOL + core * 0x28 + 0xE, 0x7FFF);
                }
                self.k.sd.block = [None, None];
                self.iop.hw.intc.mask |= 1 << crate::iop_bus::IOP_INT_SPU2;
                self.ret(0);
            }
            "sceSdQuit" => self.ret(0),
            "sceSdSetParam" => {
                self.sd_set_param(a0, a1);
                self.ret(0);
            }
            "sceSdGetParam" => {
                let v = self.sd_get_param(a0);
                self.ret(v);
            }
            "sceSdSetSwitch" => {
                self.sd_set_switch(a0, a1);
                self.ret(0);
            }
            "sceSdGetSwitch" => {
                let v = self.sd_get_switch(a0);
                self.ret(v);
            }
            "sceSdSetAddr" => {
                self.sd_set_addr(a0, a1);
                self.ret(0);
            }
            "sceSdGetAddr" => {
                let v = self.sd_get_addr(a0);
                self.ret(v);
            }
            "sceSdSetCoreAttr" => {
                self.sd_core_attr(a0, Some(a1));
                self.ret(0);
            }
            "sceSdGetCoreAttr" => {
                let v = self.sd_core_attr(a0, None);
                self.ret(v);
            }
            "sceSdNote2Pitch" => {
                // pitch = 0x1000 * 2^((note - center) / 12 + (fine - cfine) / 1536)
                let semis = (a2 as u16 as f64 - a0 as u16 as f64)
                    + (a3 as u16 as i16 as f64 - a1 as u16 as f64) / 128.0;
                let p = (4096.0 * (semis / 12.0).exp2()).round().clamp(0.0, 65535.0);
                self.ret(p as u32);
            }
            "sceSdPitch2Note" => {
                let p = (a2 as u16).max(1) as f64;
                let semis = 12.0 * (p / 4096.0).log2();
                let note = (a0 as u16 as f64 + semis).floor();
                let fine = ((a0 as u16 as f64 + semis - note) * 128.0).round();
                self.ret(((note as u32) << 8) | (fine as u32 & 0xFF));
            }
            "sceSdProcBatch" | "sceSdProcBatchEx" => {
                let n = a2;
                for i in 0..n.min(512) {
                    let e = a0 + 8 * i;
                    let (func, entry, value) =
                        (self.r16(e) as u32, self.r16(e + 2) as u32, self.r32(e + 4));
                    let r = match func {
                        1 => {
                            self.sd_set_param(entry, value);
                            0
                        }
                        2 => {
                            self.sd_set_switch(entry, value);
                            0
                        }
                        3 => {
                            self.sd_set_addr(entry, value);
                            0
                        }
                        4 => self.sd_core_attr(entry, Some(value)),
                        5 => {
                            self.w32(value, entry);
                            0
                        }
                        0x11 => self.sd_get_param(entry),
                        0x12 => self.sd_get_switch(entry),
                        0x13 => self.sd_get_addr(entry),
                        0x14 => self.sd_core_attr(entry, None),
                        _ => 0,
                    };
                    if a1 != 0 {
                        self.w32(a1 + 4 * i, r);
                    }
                }
                self.ret(n);
            }
            "sceSdVoiceTrans" => {
                // (channel, mode, iop address, spu address, size)
                let size = self.arg(4);
                let mode = a1 & 3;
                if mode == 2 {
                    self.ret(0);
                    return true;
                }
                self.sd_trans(a0, mode == 1, a2, a3, size);
                self.ret(size);
                let calls = self.sd_trans_done(a0);
                self.enter_intr(calls);
            }
            "sceSdVoiceTransStatus" => self.ret(1),
            "sceSdBlockTrans" => {
                // (channel, mode, iop address, size[, start address])
                let core = (a0 & 1) as usize;
                let mode = a1;
                let reg = core as u32 * SPU_CORE + R_ADMAS;
                if mode & 3 == 2 {
                    self.k.sd.block[core] = None;
                    self.spu_w(reg, 0);
                    self.ret(0);
                } else if mode & 3 == 1 {
                    self.ret(KE_ERROR as u32);
                } else {
                    let start = if mode & 3 == 3 {
                        self.arg(4).wrapping_sub(a2)
                    } else {
                        0
                    };
                    self.k.sd.block[core] = Some((a2, a3.max(ADMA_BYTES), start, mode));
                    self.spu_w(reg, 1 << core);
                    self.ret(0);
                }
            }
            "sceSdBlockTransStatus" => {
                let core = (a0 & 1) as usize;
                let r = match self.k.sd.block[core] {
                    Some((buf, size, pos, _)) => {
                        ((pos >= size / 2) as u32) << 24 | (buf + pos) & 0xFF_FFFF
                    }
                    None => 0,
                };
                self.ret(r);
            }
            "sceSdSetTransIntrHandler" => {
                let ch = (a0 & 1) as usize;
                let old = self.k.sd.trans[ch].map(|h| h.0).unwrap_or(0);
                self.k.sd.trans[ch] = (a1 != 0).then_some((a1, a2, gp));
                self.ret(old);
            }
            "sceSdSetTransCallback" => {
                let ch = (a0 & 1) as usize;
                let old = self.k.sd.trans_cb[ch].map(|h| h.0).unwrap_or(0);
                self.k.sd.trans_cb[ch] = (a1 != 0).then_some((a1, gp));
                self.ret(old);
            }
            "sceSdSetSpu2IntrHandler" => {
                let old = self.k.sd.spu2.map(|h| h.0).unwrap_or(0);
                self.k.sd.spu2 = (a0 != 0).then_some((a0, a1, gp));
                self.iop.hw.intc.mask |= 1 << crate::iop_bus::IOP_INT_SPU2;
                self.ret(old);
            }
            "sceSdSetIRQCallback" => {
                let old = self.k.sd.irq_cb.map(|h| h.0).unwrap_or(0);
                self.k.sd.irq_cb = (a0 != 0).then_some((a0, gp));
                self.iop.hw.intc.mask |= 1 << crate::iop_bus::IOP_INT_SPU2;
                self.ret(old);
            }
            "sceSdSetEffectAttr" => {
                // (core, attr*): mode and depths; the effect area itself is
                // the game's (ESA set by its own calls).
                let core = (a0 & 1) as usize;
                let mode = self.r32(a1 + 4);
                self.k.sd.effect[core] = mode;
                let (dl, dr) = (self.r16(a1 + 8), self.r16(a1 + 10));
                self.spu_w(R_MVOL + a0 * 0x28 + 4, dl);
                self.spu_w(R_MVOL + a0 * 0x28 + 6, dr);
                self.ret(0);
            }
            "sceSdGetEffectAttr" => {
                let core = (a0 & 1) as usize;
                self.w32(a1, a0);
                self.w32(a1 + 4, self.k.sd.effect[core]);
                self.ret(0);
            }
            "sceSdClearEffectWorkArea"
            | "sceSdCleanEffectWorkArea"
            | "sceSdSetEffectMode"
            | "sceSdSetEffectModeParams"
            | "sceSdStopTrans" => self.ret(0),
            _ => return false,
        }
        true
    }

    /// The SPU2 interrupt line: the libsd handlers (core bits from IRQINFO).
    pub(crate) fn sd_irq(&mut self, calls: &mut Vec<HCall>) {
        let bits = (self.spu_r(R_IRQINFO) as u32 >> 2) & 3;
        if let Some((f, a, gp)) = self.k.sd.spu2 {
            calls.push(HCall {
                func: f,
                a0: bits,
                a1: a,
                gp,
                ..Default::default()
            });
        }
        if let Some((f, gp)) = self.k.sd.irq_cb {
            calls.push(HCall {
                func: f,
                a0: 0,
                gp,
                ..Default::default()
            });
        }
    }

    /// Feeds the auto-DMA (sceSdBlockTrans) streams the SPU2 asks for; the
    /// transfer handlers run at each half of the buffer.
    pub(crate) fn sd_feed(&mut self) {
        let mut calls = Vec::new();
        for core in 0..2usize {
            for _ in 0..8 {
                let Some((buf, size, pos, mode)) = self.k.sd.block[core] else {
                    break;
                };
                if !self.iop.hw.spu2.0.adma_wants_data(core) {
                    break;
                }
                let b = self.rbytes(buf + pos, ADMA_BYTES as usize);
                let half: Vec<u16> = b
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                self.iop.hw.spu2.0.dma_write(core, &half);
                let np = pos + ADMA_BYTES;
                let crossed = (pos < size / 2 && np >= size / 2) || np >= size;
                let np = if np >= size {
                    if mode & 0x10 != 0 { 0 } else { size }
                } else {
                    np
                };
                if np >= size {
                    self.k.sd.block[core] = None;
                    self.spu_w(core as u32 * SPU_CORE + R_ADMAS, 0);
                } else {
                    self.k.sd.block[core] = Some((buf, size, np, mode));
                }
                if crossed {
                    calls.extend(self.sd_trans_done(core as u32));
                }
            }
        }
        self.enter_intr(calls);
    }

    // ---- ioman / iomanX --------------------------------------------------------

    /// The `iop_file_t` of an ioman file slot (`MAX_FILES` = the one for
    /// calls on a path).
    fn kfile(slot: u32) -> u32 {
        KFILE_BASE + 0x20 * slot.min(MAX_FILES)
    }

    /// A device a module added, by name.
    fn module_dev(&self, name: &str) -> Option<u32> {
        self.k
            .devs
            .iter()
            .rev()
            .find(|d| d.0.eq_ignore_ascii_case(name))
            .map(|d| d.1)
    }

    /// Calls the driver function `op` (index in `iop_device_ops_t`) of the
    /// device at `dev` in the calling thread; ioman's result follows when
    /// it returns ([`Self::dev_returned`]). False when there is no thread
    /// to run it in.
    fn dev_call(&mut self, dev: u32, op: u32, fd: u32, args: &[u32]) -> bool {
        let Some(c) = self.cur_ix().filter(|_| !self.in_intr()) else {
            return false;
        };
        let ops = self.r32(dev + 16);
        let func = if ops == 0 { 0 } else { self.r32(ops + 4 * op) };
        if func == 0 {
            self.reti(-48);
            return true;
        }
        let saved = self.take_ctx();
        self.k.threads[c].frames.push(Frame {
            kind: FRAME_IOMAN,
            a: op,
            b: fd,
            saved: saved.clone(),
        });
        let mut x = saved;
        for (i, &v) in args.iter().take(4).enumerate() {
            x.gpr[4 + i] = v;
        }
        x.gpr[31] = TRAP_FRAME_RET;
        x.pc = func;
        x.next_pc = func.wrapping_add(4);
        x.in_delay = false;
        self.put_ctx(&x);
        true
    }

    /// A driver function returned to ioman.
    pub(crate) fn dev_returned(&mut self, f: Frame, v0: u32) {
        let slot = f.b.wrapping_sub(3) as usize;
        let r = match f.a {
            DEV_INIT => 0,
            DEV_OPEN | DEV_DOPEN => {
                if (v0 as i32) < 0 {
                    if let Some(s) = self.k.files.get_mut(slot) {
                        *s = None;
                    }
                    v0
                } else {
                    f.b
                }
            }
            DEV_CLOSE | DEV_DCLOSE => {
                if let Some(s) = self.k.files.get_mut(slot) {
                    *s = None;
                }
                v0
            }
            _ => v0,
        };
        let mut x = f.saved;
        x.gpr[2] = r;
        self.put_ctx(&x);
    }

    pub(crate) fn call_ioman(&mut self, name: &str, fno: u32, ctx: &mut IopCtx) -> bool {
        let (a0, a1, a2) = (self.arg(0), self.arg(1), self.arg(2));
        let short = name
            .trim_start_matches("iomanX_")
            .trim_start_matches("ioman_")
            .trim_start_matches("io_");
        // Calls on an open file of a module's device go to its driver.
        let fd_op = match fno {
            5 => Some(DEV_CLOSE),
            6 => Some(DEV_READ),
            7 => Some(DEV_WRITE),
            8 => Some(DEV_LSEEK),
            9 => Some(DEV_IOCTL),
            14 => Some(DEV_DCLOSE),
            15 => Some(DEV_DREAD),
            _ => None,
        };
        if let Some(op) = fd_op
            && let Some(Some(f)) = self.k.files.get(a0.wrapping_sub(3) as usize).cloned()
            && f.dev != 0
        {
            let kf = Self::kfile(a0.wrapping_sub(3));
            if !self.dev_call(f.dev, op, a0, &[kf, a1, a2]) {
                self.reti(-9);
            }
            return true;
        }
        // Calls on a path of a module's device.
        let path_op = match fno {
            4 => Some(DEV_OPEN),
            10 => Some(DEV_REMOVE),
            11 => Some(DEV_MKDIR),
            12 => Some(DEV_RMDIR),
            13 => Some(DEV_DOPEN),
            16 => Some(DEV_GETSTAT),
            17 => Some(DEV_CHSTAT),
            _ => None,
        };
        if let Some(op) = path_op {
            let path = self.rstr(a0, 256);
            let (dname, unit, rest) = split_device(&path);
            if let Some(dev) = self.module_dev(&dname) {
                let rest_at = a0 + (path.len() - rest.len()) as u32;
                let (fd, kf) = if op == DEV_OPEN || op == DEV_DOPEN {
                    if self.k.files.iter().filter(|f| f.is_some()).count() >= MAX_FILES as usize {
                        self.reti(-24);
                        return true;
                    }
                    let fd = self.file_slot(File {
                        dev,
                        ..Default::default()
                    });
                    (fd, Self::kfile(fd - 3))
                } else {
                    (0, Self::kfile(MAX_FILES))
                };
                let mode = if op == DEV_OPEN { a1 } else { 0 };
                for (o, v) in [(0u32, mode), (4, unit), (8, dev), (12, 0), (16, 0)] {
                    self.w32(kf + o, v);
                }
                let args = match op {
                    DEV_OPEN => vec![kf, rest_at, a1],
                    DEV_GETSTAT | DEV_CHSTAT => vec![kf, rest_at, a1, a2],
                    _ => vec![kf, rest_at],
                };
                if !self.dev_call(dev, op, fd, &args) {
                    if fd != 0 {
                        self.k.files[(fd - 3) as usize] = None;
                    }
                    self.reti(-19);
                }
                return true;
            }
        }
        match short {
            "open" => {
                let path = self.rstr(a0, 256);
                let lower = path.to_ascii_lowercase();
                let found = if lower.starts_with("cdrom") {
                    ctx.disc
                        .as_deref_mut()
                        .and_then(|d| d.find(&crate::iop_hle::disc_path(&path)))
                } else {
                    None
                };
                match found {
                    Some(e) if !e.is_dir => {
                        self.note(format!("open {path}: {} bytes at sector {}", e.size, e.lba));
                        let fd = self.file_slot(File {
                            lba: e.lba,
                            size: e.size as u32,
                            pos: 0,
                            dev: 0,
                        });
                        self.ret(fd);
                    }
                    _ => {
                        self.note(format!("open {path}: no such file"));
                        self.reti(if lower.starts_with("cdrom") { -2 } else { -19 });
                    }
                }
            }
            "close" => {
                let i = a0.wrapping_sub(3) as usize;
                match self.k.files.get_mut(i) {
                    Some(f @ Some(_)) => {
                        *f = None;
                        self.ret(0);
                    }
                    _ => self.reti(-9),
                }
            }
            "read" => {
                let i = a0.wrapping_sub(3) as usize;
                let Some(Some(f)) = self.k.files.get(i).cloned() else {
                    self.reti(-9);
                    return true;
                };
                let n = a2.min(f.size.saturating_sub(f.pos));
                if let Some(Some(f)) = self.k.files.get_mut(i) {
                    f.pos += n;
                }
                if n == 0 {
                    self.ret(0);
                    return true;
                }
                let job = Self::file_job(&f, n, a1, false);
                self.cd_read_blocking(job, n, ctx);
            }
            "lseek" => {
                let i = a0.wrapping_sub(3) as usize;
                match self.k.files.get_mut(i) {
                    Some(Some(f)) => {
                        let base = match a2 {
                            1 => f.pos as i64,
                            2 => f.size as i64,
                            _ => 0,
                        };
                        let p = (base + a1 as i32 as i64).clamp(0, f.size as i64) as u32;
                        f.pos = p;
                        self.ret(p);
                    }
                    _ => self.reti(-9),
                }
            }
            "write" => self.reti(-9),
            "AddDrv" => {
                // The device's name and driver; ioman calls its init.
                let n = self.rstr(self.r32(a0), 16);
                self.note(format!("device driver {n} added"));
                self.k.devs.retain(|d| !d.0.eq_ignore_ascii_case(&n));
                self.k.devs.push((n, a0));
                if !self.dev_call(a0, DEV_INIT, 0, &[a0]) {
                    self.ret(0);
                }
            }
            "DelDrv" => {
                let n = self.rstr(a0, 16);
                let before = self.k.devs.len();
                self.k.devs.retain(|d| !d.0.eq_ignore_ascii_case(&n));
                self.reti(if self.k.devs.len() < before { 0 } else { -19 });
            }
            "StdioInit" | "sync" | "chdir" => self.ret(0),
            _ => {
                self.reti(-19);
            }
        }
        true
    }
}
