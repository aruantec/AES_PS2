//! Built-in RPC services of the console's ROM modules that answer the EE
//! from the IOP kernel: cdvdfsv (the libcdvd RPC interface: init, S
//! commands, N commands, file search, disk ready) and fileio (open / read
//! / lseek / close / getstat over the ioman file table).
//!
//! Packet layouts and function numbers from the ps2sdk headers
//! (`libcdvd-rpc.h`, `libcdvd-common.h`, `fileio-common.h`). Disc data
//! comes through the built-in cdvdman, which drives the CDVD registers and
//! IOP DMA channel 3 (see `devs.rs`); reads for the EE go from the bounce
//! buffer to EE memory through SIF0, and the RPC answer follows the data.

use super::*;
use crate::iop_hle::{
    SID_CD_INIT, SID_CD_NCMD, SID_CD_READY, SID_CD_READY2, SID_CD_SCMD, SID_CD_SEARCH, SID_FILEIO,
};

/// Largest read one cdvdfsv N command asks for (sectors).
pub const FSV_MAX_SECTORS: u32 = 16384;

fn le(send: &[u8], i: usize) -> u32 {
    send.get(4 * i..4 * i + 4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .unwrap_or(0)
}

fn cstr_at(send: &[u8], o: usize, n: usize) -> String {
    let b = send.get(o..(o + n).min(send.len())).unwrap_or(&[]);
    let e = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..e]).into_owned()
}

/// Block size of a cdvdfsv read mode's data pattern (bits 23:16).
fn pattern_size(mode: u32) -> u32 {
    match (mode >> 16) & 0xFF {
        1 => 2328,
        2 => 2340,
        _ => 2048,
    }
}

impl IopKernel {
    /// The console clock as sceCdReadClock / cdvdfsv answer it (stat, s,
    /// m, h, pad, day, month, year; BCD).
    pub(crate) fn cd_clock(&self) -> [u8; 8] {
        let bcd = |v: u32| ((v / 10) << 4 | (v % 10)) as u8;
        let secs = devs::CLOCK_ORIGIN + self.now() / IOP_HZ;
        let (y, mo, d, h, mi, s) = crate::cdvd::civil(secs);
        [0, bcd(s), bcd(mi), bcd(h), 0, bcd(d), bcd(mo), bcd(y % 100)]
    }

    /// One call to a cdvdfsv / fileio server (h = packet words 4..14).
    pub(crate) fn fsv_call(&mut self, sid: u32, h: Vec<u32>, send: &[u8], ctx: &mut IopCtx) {
        let fno = h[4];
        let w = |i: usize| le(send, i);
        match sid {
            SID_CD_INIT => self.answer(sid, &h, &[1, 0x0223, 0x0223, 0], Vec::new()),
            SID_CD_READY | SID_CD_READY2 => {
                let t = self.cd_disc_type(ctx);
                let r = if t == crate::cdvd::DISC_NONE || self.k.cd.read.is_some() {
                    devs::CD_NOT_READY
                } else {
                    devs::CD_COMPLETE
                };
                self.answer(sid, &h, &[r], Vec::new());
            }
            SID_CD_SCMD => match fno {
                1 => {
                    let mut d = vec![1u8, 0, 0, 0];
                    d.extend_from_slice(&self.cd_clock());
                    let v: Vec<u32> = d
                        .chunks(4)
                        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                        .collect();
                    self.answer(sid, &h, &v, Vec::new());
                }
                3 => {
                    let t = self.cd_disc_type(ctx) as u32;
                    self.answer(sid, &h, &[t], Vec::new());
                }
                4 => self.answer(sid, &h, &[self.k.cd.error], Vec::new()),
                5 => self.answer(sid, &h, &[1, 0], Vec::new()),
                0x0C => {
                    let st = if self.k.cd.read.is_some() {
                        devs::CD_STAT_READ
                    } else {
                        devs::CD_STAT_PAUSE
                    };
                    self.answer(sid, &h, &[st], Vec::new());
                }
                _ => self.answer(sid, &h, &[1, 0, 0, 0], Vec::new()),
            },
            SID_CD_NCMD => self.fsv_ncmd(&h, send, ctx),
            SID_CD_SEARCH => {
                // sceCdlFILE + path (+ EE address of the sceCdlFILE) in
                // the two packet sizes libcdvd sends.
                let path_at = if send.len() >= 0x128 { 36 } else { 32 };
                let path = cstr_at(send, path_at, 256);
                let eedest = w((path_at + 256) / 4);
                let found = ctx
                    .disc
                    .as_deref_mut()
                    .and_then(|d| d.find(&crate::iop_hle::disc_path(&path)))
                    .filter(|f| !f.is_dir);
                match found {
                    Some(f) => {
                        let mut d = Vec::new();
                        d.extend_from_slice(&f.lba.to_le_bytes());
                        d.extend_from_slice(&(f.size as u32).to_le_bytes());
                        let mut name = [0u8; 16];
                        let n = f.name.as_bytes();
                        let k = n.len().min(15);
                        name[..k].copy_from_slice(&n[..k]);
                        d.extend_from_slice(&name);
                        d.extend_from_slice(&[0, 0, 0, 0, 1, 1, 0xD1, 0x07]);
                        let extra = if eedest != 0 {
                            vec![(eedest, d)]
                        } else {
                            Vec::new()
                        };
                        self.answer(sid, &h, &[1], extra);
                    }
                    None => {
                        self.note(format!("cdvdfsv search {path}: not found"));
                        self.answer(sid, &h, &[0], Vec::new());
                    }
                }
            }
            SID_FILEIO => self.fileio_call(&h, send, ctx),
            _ => self.answer(sid, &h, &[], Vec::new()),
        }
    }

    /// cdvdfsv N commands (0x80000595).
    fn fsv_ncmd(&mut self, h: &[u32], send: &[u8], ctx: &mut IopCtx) {
        let sid = SID_CD_NCMD;
        let fno = h[4];
        let w = |i: usize| le(send, i);
        match fno {
            1..=3 => {
                // lbn, sectors, EE buffer, read mode, remainder area.
                let (lbn, n, buf, mode, rem) = (w(0), w(1), w(2), w(3), w(4));
                let bs = pattern_size(mode);
                let n = n.clamp(1, FSV_MAX_SECTORS);
                let job = CdJob {
                    lbn,
                    sectors: n,
                    bs,
                    want: n * bs,
                    ee: true,
                    dst: buf,
                    sid,
                    h: h.to_vec(),
                    result: vec![1],
                    rem,
                    // Optional EE transfer counter in the six-word read RPC.
                    v0: w(5),
                    ..Default::default()
                };
                self.cd_queue(job, ctx);
            }
            0x0D => {
                // Read into IOP memory: lbn, sectors, IOP buffer.
                let (lbn, n, buf) = (w(0), w(1).clamp(1, FSV_MAX_SECTORS), w(2));
                let job = CdJob {
                    lbn,
                    sectors: n,
                    bs: 2048,
                    want: n * 2048,
                    dst: buf,
                    sid,
                    h: h.to_vec(),
                    result: vec![1],
                    ..Default::default()
                };
                self.cd_queue(job, ctx);
            }
            0x0F => {
                // Read chain: (lbn, sectors, buffer, 0 = EE / 1 = IOP) up to
                // an all-ones entry; the answer follows the last read.
                let mut list = Vec::new();
                for i in 0..65 {
                    let (lbn, n, buf, kind) = (w(4 * i), w(4 * i + 1), w(4 * i + 2), w(4 * i + 3));
                    if lbn == u32::MAX || n == u32::MAX || n == 0 {
                        break;
                    }
                    list.push((lbn, n.min(FSV_MAX_SECTORS), buf, kind == 0));
                }
                if list.is_empty() {
                    self.answer(sid, h, &[1], Vec::new());
                    return;
                }
                let last = list.len() - 1;
                for (i, (lbn, n, buf, ee)) in list.into_iter().enumerate() {
                    let mut job = CdJob {
                        lbn,
                        sectors: n,
                        bs: 2048,
                        want: n * 2048,
                        ee,
                        dst: buf,
                        ..Default::default()
                    };
                    if i == last {
                        job.sid = sid;
                        job.h = h.to_vec();
                        job.result = vec![1];
                    }
                    self.cd_queue(job, ctx);
                }
            }
            4 => {
                // GetToc: result, disc is a DVD; the TOC area (1 KiB) zeroed.
                let dest = w(0);
                let dvd = (self.cd_disc_type(ctx) == crate::cdvd::DISC_PS2_DVD) as u32;
                let extra = if dest != 0 {
                    vec![(dest, vec![0u8; 1024])]
                } else {
                    Vec::new()
                };
                self.answer(sid, h, &[1, dvd], extra);
            }
            5 => {
                self.k.cd.next_lba = w(0);
                self.answer(sid, h, &[1], Vec::new());
            }
            9 => self.fsv_stream(h, send, ctx),
            0x0E => self.answer(sid, h, &[2], Vec::new()),
            _ => {
                if !self.missing.contains_key(&("cdvdfsv".into(), fno)) {
                    self.note(format!("cdvdfsv N command {fno:#x} acknowledged"));
                }
                *self.missing.entry(("cdvdfsv".into(), fno)).or_insert(0) += 1;
                self.answer(sid, h, &[1], Vec::new());
            }
        }
    }

    /// cdvdfsv streaming (N command 9, libcdvd sceCdSt*). Packet words
    /// measured on Maximo: (lbn / ring size, sectors / banks, buffer,
    /// command, mode). Commands as libcdvd numbers them: 1 start, 2 read,
    /// 3 stop, 4 seek, 5 init (ring size in sectors, banks, IOP ring
    /// address), 6 stat, 7 pause, 8 resume, 9 seek. The ring fills from
    /// the disc through the drive while the stream runs ([`Self::st_kick`]);
    /// stat answers the sectors buffered, read moves up to the asked
    /// sectors to the EE and answers how many.
    fn fsv_stream(&mut self, h: &[u32], send: &[u8], ctx: &mut IopCtx) {
        let sid = SID_CD_NCMD;
        let w = |i: usize| le(send, i);
        let cd = &mut self.k.cd;
        let r = match w(3) {
            5 => {
                cd.st_max = w(0).min(devs::STREAM_MAX_SECTORS);
                cd.st_buf = w(2);
                cd.st_rd = 0;
                cd.st_avail = 0;
                cd.st_epoch = cd.st_epoch.wrapping_add(1);
                1
            }
            1 | 4 | 9 => {
                cd.stream_lba = w(0);
                cd.st_rd = 0;
                cd.st_avail = 0;
                cd.st_epoch = cd.st_epoch.wrapping_add(1);
                cd.st_fill = false;
                cd.stream_on = true;
                1
            }
            3 => {
                cd.stream_on = false;
                cd.st_avail = 0;
                cd.st_epoch = cd.st_epoch.wrapping_add(1);
                cd.st_fill = false;
                1
            }
            7 => {
                cd.stream_on = false;
                1
            }
            8 => {
                cd.stream_on = true;
                1
            }
            6 => cd.st_avail,
            2 => {
                let (n, ee) = (w(1), w(2));
                let k = n.min(cd.st_avail);
                let (rd, max, buf) = (cd.st_rd, cd.st_max.max(1), cd.st_buf);
                let first = k.min(max - rd);
                let mut blocks = vec![(ee, self.rbytes(buf + rd * 2048, (first * 2048) as usize))];
                if k > first {
                    blocks.push((
                        ee + first * 2048,
                        self.rbytes(buf, ((k - first) * 2048) as usize),
                    ));
                }
                let cd = &mut self.k.cd;
                cd.st_rd = (rd + k) % max;
                cd.st_avail -= k;
                self.emit_read(blocks, ee, ee + k * 2048);
                k
            }
            _ => 1,
        };
        self.answer(sid, h, &[r], Vec::new());
        self.st_kick(ctx);
    }

    /// An open slot of the ioman file table (fd = slot + 3).
    pub(crate) fn file_slot(&mut self, f: File) -> u32 {
        let i = match self.k.files.iter().position(|x| x.is_none()) {
            Some(i) => {
                self.k.files[i] = Some(f);
                i
            }
            None => {
                self.k.files.push(Some(f));
                self.k.files.len() - 1
            }
        };
        i as u32 + 3
    }

    /// fileio (0x80000001) over the ioman file table: cdrom0: files.
    fn fileio_call(&mut self, h: &[u32], send: &[u8], ctx: &mut IopCtx) {
        let sid = SID_FILEIO;
        let fno = h[4];
        let (completion, send) = crate::iop_hle::fileio_request(fno, send);
        let answer = |io: &mut Self, result, mut extra| {
            let ack = if let Some(c) = completion {
                c.append(result, &mut extra);
                1
            } else {
                result
            };
            io.answer(sid, h, &[ack], extra);
        };
        let w = |i: usize| le(send, i);
        let neg = |e: i32| e as u32;
        match fno {
            0xff => {
                let version = u32::from_le_bytes(self.module_version());
                answer(self, version, Vec::new());
            }
            0 => {
                let name = cstr_at(send, 4, 256);
                let lower = name.trim().to_ascii_lowercase();
                if lower.starts_with("host:") {
                    let Some(bytes) = self.host_files.get(&lower) else {
                        self.note(format!("fileio open {name}: not found"));
                        answer(self, neg(-2), Vec::new());
                        return;
                    };
                    let fd = self.file_slot(File {
                        size: bytes.len().min(u32::MAX as usize) as u32,
                        dev: 1,
                        ..Default::default()
                    });
                    self.host_fds.insert(fd, lower);
                    answer(self, fd, Vec::new());
                    return;
                }
                if !name.to_ascii_lowercase().starts_with("cdrom") {
                    self.note(format!("fileio open {name}: no device"));
                    answer(self, neg(-19), Vec::new());
                    return;
                }
                let f = ctx
                    .disc
                    .as_deref_mut()
                    .and_then(|d| d.find(&crate::iop_hle::disc_path(&name)))
                    .filter(|f| !f.is_dir);
                match f {
                    Some(f) => {
                        let fd = self.file_slot(File {
                            lba: f.lba,
                            size: f.size as u32,
                            pos: 0,
                            dev: 0,
                        });
                        answer(self, fd, Vec::new());
                    }
                    None => {
                        self.note(format!("fileio open {name}: not found"));
                        answer(self, neg(-2), Vec::new());
                    }
                }
            }
            1 => {
                let fd = w(0);
                let i = fd.wrapping_sub(3) as usize;
                let r = match self.k.files.get_mut(i) {
                    Some(f @ Some(_)) => {
                        *f = None;
                        self.host_fds.remove(&fd);
                        0
                    }
                    _ => neg(-9),
                };
                answer(self, r, Vec::new());
            }
            2 => {
                // fd, EE buffer, size, remainder area.
                let (fd, ptr, size, rd) = (w(0), w(1), w(2), w(3));
                let i = fd.wrapping_sub(3) as usize;
                let Some(Some(f)) = self.k.files.get(i).cloned() else {
                    answer(self, neg(-9), Vec::new());
                    return;
                };
                if f.dev == 1 {
                    let Some(path) = self.host_fds.get(&fd) else {
                        answer(self, neg(-9), Vec::new());
                        return;
                    };
                    let Some(bytes) = self.host_files.get(path) else {
                        answer(self, neg(-2), Vec::new());
                        return;
                    };
                    let n = size.min(f.size.saturating_sub(f.pos));
                    let start = f.pos as usize;
                    let end = start.saturating_add(n as usize).min(bytes.len());
                    let data = bytes[start..end].to_vec();
                    let n = data.len() as u32;
                    if let Some(Some(file)) = self.k.files.get_mut(i) { file.pos += n; }
                    let mut extra = vec![(ptr, data)];
                    if rd != 0 { extra.push((rd, vec![0; 16])); }
                    answer(self, n, extra);
                    return;
                }
                if f.dev != 0 {
                    answer(self, neg(-9), Vec::new());
                    return;
                }
                let n = size.min(f.size.saturating_sub(f.pos));
                if let Some(Some(f)) = self.k.files.get_mut(i) {
                    f.pos += n;
                }
                if n == 0 {
                    let extra = if rd != 0 {
                        vec![(rd, vec![0u8; 16])]
                    } else {
                        Vec::new()
                    };
                    answer(self, 0, extra);
                    return;
                }
                let mut job = Self::file_job(&f, n, ptr, true);
                job.sid = sid;
                job.h = h.to_vec();
                job.result = vec![n];
                if let Some(c) = completion {
                    job.result.extend([c.sema, c.addr]);
                }
                job.rem = rd;
                self.cd_queue(job, ctx);
            }
            3 => {
                // write(fd, EE buffer, size): the HLE console streams are
                // host-captured; other descriptors remain unsupported.
                let (fd, ptr, size) = (w(0), w(1), w(2));
                if fd != 1 && fd != 2 {
                    answer(self, neg(-9), Vec::new());
                    return;
                }
                let at = (ptr & 0x1fff_ffff) as usize;
                let Some(bytes) = ctx.ee_ram.get(at..at.saturating_add(size as usize)) else {
                    answer(self, neg(-14), Vec::new());
                    return;
                };
                self.stdout.extend_from_slice(bytes);
                answer(self, size, Vec::new());
            }
            4 => {
                let (fd, off, whence) = (w(0), w(1) as i32, w(2));
                let r = match self.k.files.get_mut(fd.wrapping_sub(3) as usize) {
                    Some(Some(f)) => {
                        let base = match whence {
                            1 => f.pos as i64,
                            2 => f.size as i64,
                            _ => 0,
                        };
                        f.pos = (base + off as i64).clamp(0, f.size as i64) as u32;
                        f.pos
                    }
                    _ => neg(-9),
                };
                answer(self, r, Vec::new());
            }
            12 => {
                // getstat: EE stat buffer, path.
                let (buf, name) = (w(0), cstr_at(send, 4, 256));
                let f = ctx
                    .disc
                    .as_deref_mut()
                    .and_then(|d| d.find(&crate::iop_hle::disc_path(&name)));
                match f {
                    Some(f) => {
                        let mut st = vec![0u8; 40];
                        let mode: u32 = if f.is_dir { 0x1000 } else { 0x2000 };
                        st[..4].copy_from_slice(&mode.to_le_bytes());
                        st[8..12].copy_from_slice(&(f.size as u32).to_le_bytes());
                        answer(self, 0, vec![(buf, st)]);
                    }
                    None => answer(self, neg(-2), Vec::new()),
                }
            }
            23 => {
                // devctl: device control (the iomanX call). No optional
                // unit (FFX probes "hdd0:") is installed here, so the
                // device is unknown, as on a console without one.
                let path = cstr_at(send, 0, 256);
                self.note(format!("fileio devctl {path} no device"));
                answer(self, neg(-1), Vec::new());
            }
            _ => {
                if !self.missing.contains_key(&("fileio".into(), fno)) {
                    self.note(format!("fileio function {fno} answered -1"));
                }
                *self.missing.entry(("fileio".into(), fno)).or_insert(0) += 1;
                answer(self, neg(-1), Vec::new());
            }
        }
    }
}
