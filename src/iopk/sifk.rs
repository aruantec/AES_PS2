//! SIF for the built-in kernel: sifman (DMA to the EE through the SIF0
//! FIFO), sifcmd (command packets, RPC server and client side), the
//! built-in services (loadfile, iopheap, fileio, cdvdfsv, padman /
//! xpadman, mcserv; see `fsv.rs`, `padmc.rs`), the EE kernel's
//! LoadExecPS2 command and the IOP reboot.
//!
//! Wire formats (ps2sdk `sifcmd-common.h`, `sifrpc-common.h`): a packet
//! starts with psize (7:0) / dsize (31:8), dest, cid, opt; RPC packets
//! continue with rec_id, pkt_addr, rpc_id and the per-command words.
//! EE -> IOP blocks arrive as the EE kernel sends them: a tag quadword
//! with the IOP address (bits 31 / 30 END / IRQ) and the word count in
//! words 2-3, then the data. IOP -> EE blocks are EE DMAtags (`cnt`, or
//! `end` + IRQ for packets that interrupt the EE) followed by the data.

use super::*;
use crate::dmac;
use crate::iop_hle::{
    SIF_CMD_CHANGE_SADDR, SIF_CMD_INIT_CMD, SIF_CMD_RESET_CMD, SIF_CMD_RPC_BIND, SIF_CMD_RPC_CALL,
    SIF_CMD_RPC_END, SIF_CMD_RPC_RDATA, SIF_CMD_SET_SREG, SIF_STAT_BOOTEND, SIF_STAT_CMDINIT,
    SIF_STAT_SIFINIT,
};
use crate::kernel::{K_PATCH, K_PATCH_MAX, KCMD_EXEC};

/// The built-in servers: loadfile, iopheap, fileio, cdvdfsv's
/// 0x80000592-0x8000059F, padman / xpadman and mcserv. Each has a
/// descriptor at `KSD_BASE + 0x40 * i`; the first [`BUILTIN_BUFS`] have their own receive buffer at
/// `KBUF_BASE + KBUF_SIZE * i`, the others (cdvdfsv numbers without a
/// service: answered with zeros) share the last one.
pub const BUILTIN_SIDS: [u32; 22] = [
    SID_LOADFILE,
    SID_IOPHEAP,
    crate::iop_hle::SID_FILEIO,
    crate::iop_hle::SID_CD_INIT,
    crate::iop_hle::SID_CD_SCMD,
    crate::iop_hle::SID_CD_NCMD,
    crate::iop_hle::SID_CD_SEARCH,
    crate::iop_hle::SID_CD_READY,
    0x8000_0594,
    0x8000_0596,
    0x8000_0598,
    0x8000_0599,
    0x8000_059B,
    crate::iop_hle::SID_CD_READY2,
    0x8000_059D,
    0x8000_059E,
    0x8000_059F,
    0x8000_0100,
    0x8000_0101,
    0x8000_010F,
    0x8000_011F,
    crate::iop_hle::SID_MC,
];
pub const BUILTIN_BUFS: u32 = 9;

pub const SID_IOPHEAP: u32 = 0x8000_0003;
pub const SID_LOADFILE: u32 = 0x8000_0006;
/// ps2sdk `SIF_DMA_INT_O`: interrupt the EE when this transfer ends.
pub const SIF_DMA_INT_O: u32 = 0x4;

/// loadfile `LF_F_GET_VERSION` (0xFF) answers this before any IOP reboot,
/// as the RPC-level IOP does (measured, see
/// `iop_hle::IopHle::module_version`).
pub const DEFAULT_MODULE_VERSION: [u8; 4] = crate::iop_hle::DEFAULT_MODULE_VERSION;

impl IopKernel {
    // ---- EE -> IOP -------------------------------------------------------------

    /// Takes the EE's SIF1 blocks out of the FIFO.
    pub(crate) fn sif_receive(&mut self, ctx: &mut IopCtx) {
        loop {
            if self.k.rx.is_none() {
                // The built-in receiver drains a burst in one slice. Leave a
                // second write to the same module's argument buffer in the
                // FIFO until the active function has consumed its input.
                // Keep the tag intact so a snapshot can resume the transfer.
                if let Some(&next) = ctx.sif.fifo1.get(2)
                    && self.k.servers.iter().any(|s| {
                        s.cur.is_some() && s.buf != 0 && (s.buf ^ next) & 0x1F_FFFF == 0
                    })
                {
                    return;
                }
                let Some(q) = ctx.sif.pop1_qword() else {
                    return;
                };
                let a = q[2] & 0x00FF_FFFF;
                let words = (q[3] + 3) & !3;
                self.k.rx = Some((a, a, words));
            }
            let (mut addr, start, mut left) = self.k.rx.unwrap();
            while left > 0 {
                let Some(w) = ctx.sif.fifo1.pop_front() else {
                    self.k.rx = Some((addr, start, left));
                    return;
                };
                self.w32(addr & 0x1F_FFFC, w);
                addr = addr.wrapping_add(4);
                left -= 1;
            }
            self.k.rx = None;
            if start & 0x1F_FFFF == CMD_BUF {
                self.command(ctx);
            }
        }
    }

    /// A command packet landed on the command buffer.
    fn command(&mut self, ctx: &mut IopCtx) {
        let h: Vec<u32> = (0..32).map(|i| self.r32(CMD_BUF + 4 * i)).collect();
        let cid = h[2];
        match cid {
            SIF_CMD_CHANGE_SADDR => self.k.ee_buf = h[4],
            SIF_CMD_SET_SREG => {
                let i = (h[4] & 31) as usize;
                self.k.sregs[i] = h[5];
            }
            SIF_CMD_INIT_CMD => {
                if h[3] == 0 {
                    self.k.ee_buf = h[4];
                } else {
                    let p = self.packet(SIF_CMD_SET_SREG, &[0, 1]);
                    self.emit_later(Vec::new(), Some(p));
                }
            }
            SIF_CMD_RESET_CMD => {
                let len = (h[4] as usize).min(80);
                let arg = String::from_utf8_lossy(&self.rbytes(CMD_BUF + 24, len))
                    .trim_end_matches('\0')
                    .to_string();
                self.reboot(&arg, ctx);
            }
            SIF_CMD_RPC_BIND => {
                let sid = h[8];
                if let Some(s) = self.k.servers.iter().find(|s| s.sid == sid).cloned() {
                    let p = self.packet(
                        SIF_CMD_RPC_END,
                        &[
                            h[4],
                            h[5],
                            h[6],
                            h[7],
                            SIF_CMD_RPC_BIND,
                            s.sd,
                            s.buf,
                            s.cbuf,
                        ],
                    );
                    self.emit_later(Vec::new(), Some(p));
                } else if let Some((sd, buf)) = Self::builtin_server(sid) {
                    let p = self.packet(
                        SIF_CMD_RPC_END,
                        &[h[4], h[5], h[6], h[7], SIF_CMD_RPC_BIND, sd, buf, buf],
                    );
                    self.emit_later(Vec::new(), Some(p));
                } else {
                    // Not registered (yet): the client sees server 0 and
                    // binds again later, as with a module still starting.
                    if !self.log.iter().any(|l| l.contains(&format!("{sid:08X}"))) {
                        self.note(format!("bind to {sid:08X}: no such server (yet)"));
                    }
                    let p = self.packet(
                        SIF_CMD_RPC_END,
                        &[h[4], h[5], h[6], h[7], SIF_CMD_RPC_BIND, 0, 0, 0],
                    );
                    self.emit_later(Vec::new(), Some(p));
                }
            }
            SIF_CMD_RPC_CALL => {
                let sd = h[13];
                if let Some(sid) = Self::builtin_sd(sd) {
                    self.builtin_call(sid, h[4..14].to_vec(), ctx);
                } else if let Some(si) = self.k.servers.iter().position(|s| s.sd == sd) {
                    // Preserve the module's binding, buffer and initialization,
                    // including clients already bound in older snapshots.
                    let s = &self.k.servers[si];
                    // Leave the per-port slot count (0x15) with the bound
                    // module too. It is independent of the card filesystem.
                    if s.sid == crate::iop_hle::SID_MC && !matches!(h[8], 0xfe | 0x70 | 0x15)
                        && self.iop.hw.sio2.cards.iter().any(Option::is_some)
                    {
                        let send = self.rbytes(s.buf, (h[9] as usize).min(KBUF_SIZE as usize));
                        self.mc_call(&h[4..14], &send, ctx);
                        return;
                    }
                    if self.trace {
                        eprintln!(
                            "iopk rpc {:08X} (module) fn {:#x} send {} recv {:08X}+{} @{}",
                            self.k.servers[si].sid,
                            h[8],
                            h[9],
                            h[10],
                            h[11],
                            self.now()
                        );
                    }
                    self.k.servers[si].pending.push_back(Req {
                        h: h[4..14].to_vec(),
                    });
                    let qd = self.k.servers[si].qd;
                    self.rpc_kick(qd);
                } else {
                    self.note(format!("RPC call to unknown server descriptor {sd:08X}"));
                    let p = self.packet(
                        SIF_CMD_RPC_END,
                        &[h[4], h[5], h[6], h[7], SIF_CMD_RPC_CALL, sd, 0, 0],
                    );
                    self.emit_later(Vec::new(), Some(p));
                }
            }
            SIF_CMD_RPC_RDATA => {
                let (src, dest, size) = (h[8], h[9], h[10]);
                let data = self.rbytes(src, (size as usize).min(IOP_RAM_SIZE));
                let p = self.packet(
                    SIF_CMD_RPC_END,
                    &[h[4], h[5], h[6], h[7], SIF_CMD_RPC_RDATA, 0, 0, 0],
                );
                self.emit_later(vec![(dest, data)], Some(p));
            }
            KCMD_EXEC => {
                // The EE kernel's LoadExecPS2: the executable into EE
                // memory, then the kernel mail (magic, status, entry).
                let path = String::from_utf8_lossy(&self.rbytes(CMD_BUF + 16, 96))
                    .split('\0')
                    .next()
                    .unwrap_or("")
                    .to_string();
                let (st, entry, blocks) = match self.load_elf_to_ee(&path, ctx) {
                    Ok((e, b)) => (0, e, b),
                    Err(e) => {
                        self.note(format!("exec {path}: error {e}"));
                        (-2i32 as u32, 0, Vec::new())
                    }
                };
                let m = Self::words(&[crate::kernel::MAIL_MAGIC, st, entry, 0]);
                self.emit_later(blocks, Some((crate::kernel::K_MAIL, m)));
            }
            SIF_CMD_RPC_END => self.client_end(&h),
            _ => {
                let slot = ((cid & 31) + if cid & 0x8000_0000 != 0 { 32 } else { 0 }) as usize;
                match self.k.cmd_handlers.get(slot).cloned().flatten() {
                    Some((func, harg, gp)) => {
                        let at = CMD_RING + 128 * (self.k.cmd_ring % CMD_RING_SLOTS);
                        self.k.cmd_ring = self.k.cmd_ring.wrapping_add(1);
                        let pkt = self.rbytes(CMD_BUF, 128);
                        self.wbytes(at, &pkt);
                        self.enter_intr(vec![HCall {
                            func,
                            a0: at,
                            a1: harg,
                            gp,
                            ..Default::default()
                        }]);
                    }
                    None => self.note(format!("SIF command {cid:08X} without a handler")),
                }
            }
        }
    }

    // ---- IOP -> EE -------------------------------------------------------------

    /// A packet for the EE's command buffer: header + body words.
    pub(crate) fn packet(&self, cid: u32, body: &[u32]) -> (u32, Vec<u8>) {
        let size = 16 + 4 * body.len() as u32;
        let mut v = Vec::with_capacity(size as usize);
        for w in [size, 0, cid, 0].iter().chain(body) {
            v.extend_from_slice(&w.to_le_bytes());
        }
        (self.k.ee_buf, v)
    }

    /// SIF0 words for data blocks (EE addresses) and an optional packet
    /// that ends the chain with an interrupt. Unaligned edges of a block go
    /// to the EE kernel's fix-up mailbox, as do `edges` (each within one
    /// quadword).
    pub(crate) fn encode(
        &self,
        blocks: Vec<(u32, Vec<u8>)>,
        edges: Vec<(u32, Vec<u8>)>,
        packet: Option<(u32, Vec<u8>)>,
        irq_last: bool,
    ) -> Vec<u32> {
        let mut out = Vec::new();
        let push = |out: &mut Vec<u32>, addr: u32, data: &[u8], id: u32, irq: bool| {
            let qwc = data.len().div_ceil(16) as u32;
            out.extend([qwc | id << 28 | (irq as u32) << 31, addr & !15, 0, 0]);
            let mut d = data.to_vec();
            d.resize(qwc as usize * 16, 0);
            out.extend(
                d.chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap())),
            );
        };
        let mut patches = edges;
        let n = blocks.len();
        for (k, (va, data)) in blocks.into_iter().enumerate() {
            if data.is_empty() {
                continue;
            }
            let a = crate::kernel::dma_addr(va);
            let len = data.len() as u32;
            let head = ((16 - (a & 15)) & 15).min(len);
            let body = (len - head) & !15;
            let tail = len - head - body;
            if head > 0 {
                patches.push((a, data[..head as usize].to_vec()));
            }
            if tail > 0 {
                patches.push((a + head + body, data[(head + body) as usize..].to_vec()));
            }
            if body > 0 {
                let last = k + 1 == n && packet.is_none() && irq_last && patches.is_empty();
                let id = if last { dmac::TAG_END } else { dmac::TAG_CNT };
                push(
                    &mut out,
                    a + head,
                    &data[head as usize..(head + body) as usize],
                    id,
                    last,
                );
            }
        }
        if !patches.is_empty() {
            patches.truncate(K_PATCH_MAX);
            let mut m = vec![0u8; 16 + 32 * patches.len()];
            m[..4].copy_from_slice(&(patches.len() as u32).to_le_bytes());
            for (i, (a, d)) in patches.iter().enumerate() {
                let e = 16 + 32 * i;
                m[e..e + 4].copy_from_slice(&a.to_le_bytes());
                m[e + 4..e + 8].copy_from_slice(&(d.len() as u32).to_le_bytes());
                m[e + 16..e + 16 + d.len()].copy_from_slice(d);
            }
            // One mailbox holds the fix-ups of one message: without an
            // interrupt after it, the next message's fix-ups replace these
            // before the EE has applied them (Devil May Cry 2 reads its
            // eight-byte DISC.ID to an unaligned address).
            let last = packet.is_none();
            push(
                &mut out,
                K_PATCH,
                &m,
                if last { dmac::TAG_END } else { dmac::TAG_CNT },
                last,
            );
        }
        if let Some((dest, p)) = packet {
            push(&mut out, dest, &p, dmac::TAG_END, true);
        }
        out
    }

    /// Queues a message for the EE now.
    pub(crate) fn emit_now(
        &mut self,
        blocks: Vec<(u32, Vec<u8>)>,
        packet: Option<(u32, Vec<u8>)>,
        irq_last: bool,
    ) -> u64 {
        let w = self.encode(blocks, Vec::new(), packet, irq_last);
        self.k.tx_total += w.len() as u64;
        self.k.tx.extend(w);
        self.k.tx_total
    }

    /// Sends the EE a part of what a read service delivers to the buffer
    /// `[from, to)`, now. A buffer that does not begin and end on a cache
    /// line shares its first and last one with other data, and the EE may
    /// store there while the read runs: DMA data under such a dirty line is
    /// lost. The console's services send the bytes of those lines apart and
    /// the EE's library copies them in; here the fix-up mailbox does
    /// (Shinobido's heap writes the size of the free block before the
    /// buffer, and the file came without its first 48 bytes).
    pub(crate) fn emit_read(&mut self, blocks: Vec<(u32, Vec<u8>)>, from: u32, to: u32) {
        const LINE: u32 = 64;
        let head = if from % LINE != 0 { from.next_multiple_of(LINE).min(to) } else { from };
        let tail = if to % LINE != 0 { (to & !(LINE - 1)).max(head) } else { to };
        let mut edges = Vec::new();
        let mut whole = Vec::new();
        for (at, data) in blocks {
            let end = at + data.len() as u32;
            // Another buffer, or the scratchpad (no cache in between).
            if at < from || end > to || crate::kernel::dma_addr(at) & 0x8000_0000 != 0 {
                whole.push((at, data));
                continue;
            }
            let part = |a: u32, b: u32| data[(a - at) as usize..(b - at) as usize].to_vec();
            let (lo, hi) = (head.clamp(at, end), tail.clamp(at, end));
            for (mut a, b) in [(at, lo), (hi, end)] {
                while a < b {
                    let next = ((a & !15) + 16).min(b);
                    edges.push((crate::kernel::dma_addr(a), part(a, next)));
                    a = next;
                }
            }
            if lo < hi { whole.push((lo, part(lo, hi))); }
        }
        let w = self.encode(whole, edges, None, false);
        self.k.tx_total += w.len() as u64;
        self.k.tx.extend(w);
    }

    /// Queues a built-in service's answer [`RPC_LATENCY`] from now.
    pub(crate) fn emit_later(
        &mut self,
        blocks: Vec<(u32, Vec<u8>)>,
        packet: Option<(u32, Vec<u8>)>,
    ) {
        let w = self.encode(blocks, Vec::new(), packet, false);
        let due = self.now() + RPC_LATENCY;
        self.add_event(due, EV_TX, 0, w);
    }

    /// Moves queued words into the SIF0 FIFO as room allows.
    pub(crate) fn sif_flush(&mut self, ctx: &mut IopCtx) {
        while !self.k.tx.is_empty() && ctx.sif.fifo0_room(1) {
            let n = (crate::sif::SIF_FIFO_WORDS - ctx.sif.fifo0.len()).min(self.k.tx.len());
            ctx.sif.fifo0.extend(self.k.tx.drain(..n));
            self.k.tx_sent += n as u64;
        }
    }

    // ---- reboot --------------------------------------------------------------------

    /// SIF_CMD_RESET_CMD: the IOP reboots ("rom0:UDNL <IOPRP image>").
    fn reboot(&mut self, arg: &str, ctx: &mut IopCtx) {
        self.note(format!("IOP reset: {arg:?}"));
        let mut img = Vec::new();
        if let Some(path) = arg.split_whitespace().find(|t| {
            let u = t.to_ascii_uppercase();
            u.contains("IOPRP") || u.ends_with(".IMG") || u.contains(".IMG;")
        }) && let Ok(b) = self.read_path(path, ctx)
        {
            img = crate::bios::rom_directory(&b)
                .unwrap_or_default()
                .into_iter()
                .filter(|e| !matches!(e.name.as_str(), "RESET" | "ROMDIR" | "EXTINFO"))
                .map(|e| (e.name, e.size))
                .collect();
        }
        let mut reboots = std::mem::take(&mut self.k.reboots);
        reboots.push(arg.to_string());
        self.k.reboots = reboots;
        self.k.ioprp = img;
        if !self.k.ioprp.is_empty() {
            let names: Vec<String> = self.k.ioprp.iter().map(|e| e.0.clone()).collect();
            self.note(format!(
                "IOPRP modules (built-in stand-ins): {}",
                names.join(" ")
            ));
        }
        self.boot();
        self.iop.hw.intc.stat = 0;
        ctx.sif.smflg &= !(SIF_STAT_SIFINIT | SIF_STAT_CMDINIT | SIF_STAT_BOOTEND);
        let due = self.now() + REBOOT_CYCLES;
        self.k.reboot_at = Some(due);
        self.add_event(due, EV_REBOOT, 0, Vec::new());
    }

    /// The version string loadfile answers (`LF_F_GET_VERSION`, 0xFF), as
    /// the RPC-level IOP: the digits of the IOPRP image name padded with
    /// '0' after a reboot with one, else "...." (answers measured on the
    /// games, see `iop_hle::IopHle::module_version`).
    pub fn module_version(&self) -> [u8; 4] {
        let mut v = DEFAULT_MODULE_VERSION;
        if let Some(r) = self.k.reboots.last() {
            let up = r.to_ascii_uppercase();
            if let Some(i) = up.rfind("IOPRP") {
                let d: Vec<u8> = up[i + 5..]
                    .bytes()
                    .take_while(|c| c.is_ascii_digit())
                    .take(4)
                    .collect();
                if !d.is_empty() {
                    v = *b"0000";
                    v[..d.len()].copy_from_slice(&d);
                }
            }
        }
        v
    }

    // ---- built-in services ------------------------------------------------------

    fn builtin_server(sid: u32) -> Option<(u32, u32)> {
        let i = BUILTIN_SIDS.iter().position(|&s| s == sid)? as u32;
        Some((
            KSD_BASE + 0x40 * i,
            KBUF_BASE + KBUF_SIZE * i.min(BUILTIN_BUFS - 1),
        ))
    }

    fn builtin_sd(sd: u32) -> Option<u32> {
        if sd < KSD_BASE || (sd - KSD_BASE) % 0x40 != 0 {
            return None;
        }
        BUILTIN_SIDS
            .get(((sd - KSD_BASE) / 0x40) as usize)
            .copied()
    }

    /// The answer of a built-in service call after [`RPC_LATENCY`]:
    /// `result` words to the receive buffer (padded to its size), `extra`
    /// blocks before it.
    pub(crate) fn answer(
        &mut self,
        sid: u32,
        h: &[u32],
        result: &[u32],
        extra: Vec<(u32, Vec<u8>)>,
    ) {
        self.builtin_answer(sid, h, Self::words(result), extra);
    }

    /// The answer of a built-in service call whose data has just been sent
    /// (it follows that data at once).
    pub(crate) fn service_reply(
        &mut self,
        sid: u32,
        h: &[u32],
        result: &[u32],
        extra: Vec<(u32, Vec<u8>)>,
    ) {
        let (sd, buf) = Self::builtin_server(sid).unwrap_or((0, 0));
        let (recv, rsize) = (h[6], h[7]);
        let mut blocks = extra;
        if rsize > 0 && recv != 0 {
            let mut data = Self::words(result);
            data.resize(rsize as usize, 0);
            blocks.push((recv, data));
        }
        let p = self.packet(
            SIF_CMD_RPC_END,
            &[h[0], h[1], h[2], h[3], SIF_CMD_RPC_CALL, sd, buf, buf],
        );
        self.emit_now(blocks, Some(p), false);
    }

    /// The RPC_END answer of a built-in call with `data` for its receive
    /// buffer (h = packet words 4..14).
    fn builtin_answer(
        &mut self,
        sid: u32,
        h: &[u32],
        mut data: Vec<u8>,
        extra: Vec<(u32, Vec<u8>)>,
    ) {
        let (sd, buf) = self.k.servers.iter()
            .find(|s| sid == crate::iop_hle::SID_MC && s.sid == sid && s.sd == h[9])
            .map(|s| (s.sd, s.buf))
            .or_else(|| Self::builtin_server(sid)).unwrap_or((0, 0));
        let (recv, rsize) = (h[6], h[7]);
        let mut blocks = extra;
        if rsize > 0 && recv != 0 {
            data.resize(rsize as usize, 0);
            blocks.push((recv, data));
        }
        let p = self.packet(
            SIF_CMD_RPC_END,
            &[h[0], h[1], h[2], h[3], SIF_CMD_RPC_CALL, sd, buf, buf],
        );
        self.emit_later(blocks, Some(p));
    }

    fn words(w: &[u32]) -> Vec<u8> {
        w.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// loadfile's answer to a module load (result = module id or error,
    /// modres = the start routine's result).
    pub(crate) fn loadfile_reply(
        &mut self,
        h: &[u32],
        result: i32,
        modres: u32,
        _ctx: &mut IopCtx,
    ) {
        self.builtin_answer(
            SID_LOADFILE,
            h,
            Self::words(&[result as u32, modres]),
            Vec::new(),
        );
    }

    fn builtin_call(&mut self, sid: u32, h: Vec<u32>, ctx: &mut IopCtx) {
        let fno = h[4];
        let (_, buf) = Self::builtin_server(sid).unwrap();
        let ssize = (h[5] as usize).min(KBUF_SIZE as usize);
        let send = self.rbytes(buf, ssize);
        if self.trace {
            let w: Vec<String> = send
                .chunks(4)
                .take(8)
                .map(|c| {
                    let v = u32::from_le_bytes(std::array::from_fn(|k| {
                        c.get(k).copied().unwrap_or(0)
                    }));
                    format!("{v:08X}")
                })
                .collect();
            eprintln!(
                "iopk rpc {sid:08X} fn {fno:#x} send {ssize} [{}] recv {:08X}+{} @{}",
                w.join(" "),
                h[6],
                h[7],
                self.now()
            );
        }
        if (0x8000_0100..=0x8000_011F).contains(&sid) {
            self.pad_call(sid, &h, &send, ctx);
            return;
        }
        if sid == crate::iop_hle::SID_MC {
            self.mc_call(&h, &send, ctx);
            return;
        }
        if sid != SID_LOADFILE && sid != SID_IOPHEAP {
            self.fsv_call(sid, h, &send, ctx);
            return;
        }
        let w = |i: usize| {
            send.get(4 * i..4 * i + 4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .unwrap_or(0)
        };
        let cstr = |o: usize, n: usize| -> String {
            let b = send.get(o..(o + n).min(send.len())).unwrap_or(&[]);
            let e = b.iter().position(|&c| c == 0).unwrap_or(b.len());
            String::from_utf8_lossy(&b[..e]).into_owned()
        };
        if sid == SID_IOPHEAP {
            let r = match fno {
                1 => self.alloc(0, w(0), 0),
                2 => self.free(w(0)) as u32,
                3 => {
                    let path = cstr(4, 252);
                    match self.read_path(&path, ctx) {
                        Ok(b) => {
                            self.wbytes(w(0), &b);
                            0
                        }
                        Err(e) => e as u32,
                    }
                }
                // The calls of sysmem itself. The size comes before the mode.
                4 => self.alloc(w(1), w(0), w(2)),
                // Assumption: the others follow in the order of sysmem.
                5 => self.free(w(0)) as u32,
                6 => crate::iop_bus::IOP_RAM_SIZE as u32,
                7 => self.free_max(),
                8 => self.free_total(),
                9 => self.block_top(w(0)),
                10 => self.block_size(w(0)),
                _ => {
                    self.note(format!("iopheap: unknown function {fno:#x}"));
                    0
                }
            };
            self.builtin_answer(sid, &h, Self::words(&[r]), Vec::new());
            return;
        }
        // loadfile
        match fno {
            0 | 4 => {
                let path = cstr(8, 252);
                let alen = (w(0) as usize).min(252);
                let args = send.get(260..260 + alen).unwrap_or(&[]).to_vec();
                match self.load_module_path(&path, ctx) {
                    Ok(id) => self.ee_start(id, &args, h, fno, ctx),
                    Err(e) => self.loadfile_reply(&h, e, 0, ctx),
                }
            }
            6 => {
                let ptr = w(0);
                let alen = (w(1) as usize).min(252);
                let args = send.get(260..260 + alen).unwrap_or(&[]).to_vec();
                let o = (ptr & 0x1F_FFFF) as usize;
                let bytes = self.iop.hw.ram[o..].to_vec();
                match self.load_module_bytes(&bytes, &format!("(buffer {ptr:08X})"), None) {
                    Ok(id) => self.ee_start(id, &args, h, fno, ctx),
                    Err(e) => self.loadfile_reply(&h, e, 0, ctx),
                }
            }
            1 | 5 => {
                let path = cstr(8, 252);
                match self.load_elf_to_ee(&path, ctx) {
                    Ok((entry, blocks)) => {
                        self.note(format!("ELF {path} for the EE (entry {entry:08X})"));
                        self.builtin_answer(sid, &h, Self::words(&[entry, 0]), blocks);
                    }
                    Err(e) => self.builtin_answer(sid, &h, Self::words(&[e as u32, 0]), Vec::new()),
                }
            }
            2 => {
                let (a, ty, v) = (w(0), w(1), w(2));
                match ty {
                    0 => self.w8(a, v as u8),
                    1 => self.w16(a, v as u16),
                    _ => self.w32(a, v),
                }
                self.builtin_answer(sid, &h, Self::words(&[0]), Vec::new());
            }
            3 => {
                let (a, ty) = (w(0), w(1));
                let v = match ty {
                    0 => self.r8(a) as u32,
                    1 => self.r16(a) as u32,
                    _ => self.r32(a),
                };
                self.builtin_answer(sid, &h, Self::words(&[0, ty, v]), Vec::new());
            }
            9 => {
                let name = cstr(8, 252);
                let r = self
                    .k
                    .modules
                    .iter()
                    .rev()
                    .find(|m| {
                        m.name == name || loader::file_stem(&m.path) == name.to_ascii_uppercase()
                    })
                    .map(|m| m.id as i32)
                    .unwrap_or(KE_UNKNOWN_MODULE);
                self.builtin_answer(sid, &h, Self::words(&[r as u32]), Vec::new());
            }
            0xFF => {
                let v = self.module_version().to_vec();
                self.builtin_answer(sid, &h, v, Vec::new());
            }
            _ => self.builtin_answer(sid, &h, Self::words(&[0, 0]), Vec::new()),
        }
    }

    /// An EE-requested module was loaded: start it (or answer at once for
    /// built-in stand-ins).
    fn ee_start(&mut self, id: u32, args: &[u8], h: Vec<u32>, fno: u32, ctx: &mut IopCtx) {
        let builtin = self
            .module_ix(id)
            .map(|i| self.k.modules[i].builtin)
            .unwrap_or(true);
        if builtin {
            self.loadfile_reply(&h, id as i32, 0, ctx);
            return;
        }
        if let Err(e) = self.start_module_for_ee(id, args, h.clone(), fno) {
            self.loadfile_reply(&h, e, 0, ctx);
        }
    }

    /// An executable read from the disc as EE memory blocks.
    fn load_elf_to_ee(
        &mut self,
        path: &str,
        ctx: &mut IopCtx,
    ) -> Result<(u32, Vec<(u32, Vec<u8>)>), i32> {
        let bytes = self.read_path(path, ctx)?;
        let elf = crate::elf::parse(&bytes).map_err(|_| KE_ILLEGAL_OBJECT)?;
        let mut blocks = Vec::new();
        for s in &elf.segments {
            let mut d = s.data.clone();
            d.resize(s.memsz as usize, 0);
            blocks.push((s.vaddr, d));
        }
        Ok((elf.entry, blocks))
    }

    // ---- RPC servers in module code -------------------------------------------

    /// Wakes the server thread of queue `qd` when it waits in its loop and
    /// a call is pending.
    fn rpc_kick(&mut self, qd: u32) {
        // A thread waiting in sceSifRpcLoop gets the call at once; else the
        // queue's thread (sceSifSetRpcQueue) is woken up as by WakeupThread:
        // servers that loop on sceSifGetNextRequest + SleepThread (Final
        // Fantasy X's sound driver) take the call themselves.
        let Some(ti) = self.waiting(|w| *w == Wait::Rpc(qd)).first().copied() else {
            let tid = self.k.queues.iter().find(|q| q.qd == qd).map(|q| q.thread);
            if let Some(ti) = tid.and_then(|t| self.thread_ix(t)) {
                if self.k.threads[ti].wait == Wait::Sleep {
                    self.wake(ti, 0);
                } else {
                    self.k.threads[ti].wakeups += 1;
                }
            }
            return;
        };
        let Some(si) = self
            .k
            .servers
            .iter()
            .position(|s| s.qd == qd && !s.pending.is_empty())
        else {
            return;
        };
        let saved = self.k.threads[ti].ctx.clone();
        let x = self.rpc_setup(si, saved.clone(), FRAME_RPC_LOOP, ti);
        self.k.threads[ti].ctx = x;
        self.wake(ti, 0);
    }

    /// Takes the next request of server `si` and builds the context that
    /// calls its function (the frame keeps `saved`).
    fn rpc_setup(&mut self, si: usize, saved: Ctx, kind: u32, ti: usize) -> Ctx {
        let req = self.k.servers[si].pending.pop_front().unwrap_or_default();
        let s = self.k.servers[si].clone();
        let h = &req.h;
        // SifRpcServerData_t fields the function may look at.
        let sd = s.sd;
        for (off, v) in [
            (12u32, h[5]),
            (28, h[3]),
            (32, h[1]),
            (36, h[4]),
            (40, h[6]),
            (44, h[7]),
            (48, h[8]),
            (52, h[0]),
        ] {
            self.w32(sd + off, v);
        }
        self.k.servers[si].cur = Some(req.clone());
        self.k.threads[ti].frames.push(Frame {
            kind,
            a: sd,
            b: 0,
            saved: saved.clone(),
        });
        let mut x = saved;
        x.gpr[4] = h[4];
        x.gpr[5] = s.buf;
        x.gpr[6] = h[5];
        x.gpr[28] = s.gp;
        x.gpr[31] = TRAP_FRAME_RET;
        x.pc = s.func;
        x.next_pc = s.func.wrapping_add(4);
        x.in_delay = false;
        x
    }

    /// A server function returned `v0` (its reply buffer).
    pub(crate) fn rpc_func_returned(&mut self, c: usize, f: Frame, v0: u32, _ctx: &mut IopCtx) {
        let Some(si) = self.k.servers.iter().position(|s| s.sd == f.a) else {
            self.put_ctx(&f.saved);
            return;
        };
        let req = self.k.servers[si].cur.take().unwrap_or_default();
        let s = self.k.servers[si].clone();
        let h = &req.h;
        if h.len() >= 10 {
            let (recv, rsize) = (h[6], h[7]);
            let mut blocks = Vec::new();
            if rsize > 0 && recv != 0 && v0 != 0 {
                blocks.push((recv, self.rbytes(v0, rsize as usize)));
            }
            // No end callback requested. The client can already be using
            // another packet, so complete this request in its own EE slot.
            // Transfer the result first, then release the packet and clear
            // its RPC id together in the quadword after the command header.
            if h[8] == 0 && h[0] & 1 != 0 && h[1] & 15 == 0
                && let Some(addr) = crate::kernel::phys(h[1])
                && addr != 0 && addr <= crate::kernel::MEM_SIZE - 32
            {
                blocks.push((addr + 16, Self::words(&[h[0] & !1, h[1], 0, h[3]])));
                self.emit_now(blocks, None, false);
            } else {
                let p = self.packet(
                    SIF_CMD_RPC_END,
                    &[h[0], h[1], h[2], h[3], SIF_CMD_RPC_CALL, s.sd, s.buf, s.cbuf],
                );
                self.emit_now(blocks, Some(p), false);
            }
        }
        if f.kind == FRAME_RPC_LOOP {
            let qd = s.qd;
            if let Some(nsi) = self
                .k
                .servers
                .iter()
                .position(|x| x.qd == qd && !x.pending.is_empty())
            {
                let x = self.rpc_setup(nsi, f.saved, FRAME_RPC_LOOP, c);
                self.put_ctx(&x);
            } else {
                self.put_ctx(&f.saved);
                self.block(Wait::Rpc(qd));
            }
        } else {
            let mut x = f.saved;
            x.gpr[2] = 0;
            self.put_ctx(&x);
        }
    }

    // ---- the IOP as an RPC client -------------------------------------------------

    /// A client call starts: the header's rpc id and mode, the client
    /// marked busy (sceSifCheckStatRpc).
    fn client_start(&mut self, cd: u32, mode: u32) -> u32 {
        self.k.rpc_ids = self.k.rpc_ids.wrapping_add(1);
        let id = self.k.rpc_ids;
        self.w32(cd + 4, id);
        self.w32(cd + 12, mode);
        let gp = self.iop.cpu.gpr[28];
        self.k.clients.retain(|c| c.0 != cd);
        self.k.clients.push((cd, gp));
        id
    }

    /// Without SIF_RPC_M_NOWAIT (mode bit 0) the calling thread waits for
    /// the EE's answer. Result 0 (SIF_RPCE_OK).
    fn client_wait(&mut self, cd: u32, mode: u32) {
        self.ret(0);
        if mode & 1 == 0 && self.k.current.is_some() && !self.in_intr() {
            self.block(Wait::RpcClient(cd));
        }
    }

    /// RPC_END from the EE for an IOP client: a bind fills in the
    /// server's descriptor and buffers; the call's end function runs, the
    /// waiting thread resumes.
    fn client_end(&mut self, h: &[u32]) {
        let (cd, cid) = (h[7], h[8]);
        let Some(i) = self.k.clients.iter().position(|c| c.0 == cd) else {
            self.note(format!("RPC end for unknown IOP client {cd:08X}"));
            return;
        };
        let (_, gp) = self.k.clients.remove(i);
        if cid == SIF_CMD_RPC_BIND {
            self.w32(cd + 36, h[9]);
            self.w32(cd + 20, h[10]);
            self.w32(cd + 24, h[11]);
        }
        for t in self.waiting(|w| *w == Wait::RpcClient(cd)) {
            self.wake(t, 0);
        }
        if cid == SIF_CMD_RPC_CALL {
            let f = self.r32(cd + 28);
            if f != 0 {
                let a0 = self.r32(cd + 32);
                self.enter_intr(vec![HCall {
                    func: f,
                    a0,
                    gp,
                    ..Default::default()
                }]);
            }
        }
    }

    // ---- sifman / sifcmd exports -------------------------------------------------

    /// sceSifSetDma: transfers IOP -> EE (data read now).
    fn sif_set_dma(&mut self, list: u32, n: u32) -> u32 {
        let mut blocks = Vec::new();
        let mut irq = false;
        for i in 0..n.min(64) {
            let p = list + 16 * i;
            let (src, dst, size, attr) = (
                self.r32(p),
                self.r32(p + 4),
                self.r32(p + 8),
                self.r32(p + 12),
            );
            blocks.push((dst, self.rbytes(src, size as usize)));
            irq |= attr & SIF_DMA_INT_O != 0;
        }
        let end = self.emit_now(blocks, None, irq);
        let id = self.new_id();
        self.k.dma_ids.push((id, end));
        if self.k.dma_ids.len() > 64 {
            self.k.dma_ids.remove(0);
        }
        id
    }

    pub(crate) fn call_sifman(&mut self, name: &str, ctx: &mut IopCtx) -> bool {
        let (a0, a1, a2, a3) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3));
        use crate::sif::{SIF_MSFLG, SIF_SMFLG};
        match name {
            "sceSifSetDma" => {
                let id = self.sif_set_dma(a0, a1);
                self.ret(id);
            }
            "sceSifSetDmaIntr" => {
                let id = self.sif_set_dma(a0, a1);
                self.ret(id);
                if a2 != 0 {
                    let gp = self.iop.cpu.gpr[28];
                    self.enter_intr(vec![HCall {
                        func: a2,
                        a0: a3,
                        gp,
                        ..Default::default()
                    }]);
                }
            }
            "sceSifSetOneDma" => {
                let end = self.emit_now(
                    vec![(a1, self.rbytes(a0, a2 as usize))],
                    None,
                    a3 & SIF_DMA_INT_O != 0,
                );
                let id = self.new_id();
                self.k.dma_ids.push((id, end));
                self.ret(id);
            }
            "sceSifDmaStat" => {
                let r = match self.k.dma_ids.iter().find(|d| d.0 == a0) {
                    Some(&(_, end)) if self.k.tx_sent < end => 1,
                    _ => -1,
                };
                self.reti(r);
            }
            "sceSifIsSending" | "sceSifDma0Sending" => self.ret(!self.k.tx.is_empty() as u32),
            "sceSifGetMSFlag" => self.ret(ctx.sif.msflg),
            "sceSifSetMSFlag" => {
                ctx.sif.iop_write(SIF_MSFLG, a0);
                self.ret(ctx.sif.msflg);
            }
            "sceSifGetSMFlag" => self.ret(ctx.sif.smflg),
            "sceSifSetSMFlag" => {
                ctx.sif.iop_write(SIF_SMFLG, a0);
                self.ret(ctx.sif.smflg);
            }
            "sceSifGetMainAddr" => self.ret(ctx.sif.mscom),
            "sceSifGetSubAddr" => self.ret(ctx.sif.smcom),
            "sceSifSetSubAddr" => {
                let old = ctx.sif.smcom;
                ctx.sif.smcom = a0;
                self.ret(old);
            }
            "sceSifCheckInit" => self.ret(1),
            "sceSifDma2Init"
            | "sceSifInit"
            | "sceSifSetDChain"
            | "sceSifSendSync"
            | "sceSifIntrMain"
            | "sceSifSetDmaIntrHandler"
            | "sceSifResetDmaIntrHandler"
            | "sceSifDma0Sync" => self.ret(0),
            _ => return false,
        }
        true
    }

    pub(crate) fn call_sifcmd(&mut self, name: &str, ctx: &mut IopCtx) -> bool {
        let _ = ctx;
        let (a0, a1, a2, a3) = (self.arg(0), self.arg(1), self.arg(2), self.arg(3));
        match name {
            "sceSifInitCmd"
            | "sceSifExitCmd"
            | "sceSifInitRpc"
            | "sceSifSetCmdBuffer"
            | "sceSifSetSysCmdBuffer"
            | "sceSifSetSif1CB"
            | "sceSifClearSif1CB" => self.ret(0),
            "sceSifGetSreg" => self.ret(self.k.sregs[(a0 & 31) as usize]),
            "sceSifSetSreg" => {
                self.k.sregs[(a0 & 31) as usize] = a1;
                self.ret(0);
            }
            "sceSifAddCmdHandler" => {
                let slot = ((a0 & 31) + if a0 & 0x8000_0000 != 0 { 32 } else { 0 }) as usize;
                let gp = self.iop.cpu.gpr[28];
                if self.k.cmd_handlers.len() < 64 {
                    self.k.cmd_handlers.resize(64, None);
                }
                self.k.cmd_handlers[slot] = Some((a1, a2, gp));
                self.ret(0);
            }
            "sceSifRemoveCmdHandler" => {
                let slot = ((a0 & 31) + if a0 & 0x8000_0000 != 0 { 32 } else { 0 }) as usize;
                if let Some(s) = self.k.cmd_handlers.get_mut(slot) {
                    *s = None;
                }
                self.ret(0);
            }
            "sceSifSendCmd" | "isceSifSendCmd" | "sceSifSendCmdIntr" | "isceSifSendCmdIntr" => {
                let (src_x, dst_x, size_x) = (a3, self.arg(4), self.arg(5));
                let psize = a2.clamp(16, 112);
                let mut p = self.rbytes(a1, psize as usize);
                let w0 = psize | size_x << 8;
                p[0..4].copy_from_slice(&w0.to_le_bytes());
                p[4..8].copy_from_slice(&dst_x.to_le_bytes());
                p[8..12].copy_from_slice(&a0.to_le_bytes());
                // The caller's packet header gets the same fields.
                self.w32(a1, w0);
                self.w32(a1 + 4, dst_x);
                self.w32(a1 + 8, a0);
                let mut blocks = Vec::new();
                if size_x > 0 && dst_x != 0 {
                    blocks.push((dst_x, self.rbytes(src_x, size_x as usize)));
                }
                let dest = self.k.ee_buf;
                let end = self.emit_now(blocks, Some((dest, p)), false);
                let id = self.new_id();
                self.k.dma_ids.push((id, end));
                self.ret(id);
                if name.ends_with("Intr") {
                    let (cb, cba) = (self.arg(6), self.arg(7));
                    if cb != 0 {
                        let gp = self.iop.cpu.gpr[28];
                        self.enter_intr(vec![HCall {
                            func: cb,
                            a0: cba,
                            gp,
                            ..Default::default()
                        }]);
                    }
                }
            }
            "sceSifRegisterRpc" => {
                let (func, buf, cfunc, cbuf, qd) = (a2, a3, self.arg(4), self.arg(5), self.arg(6));
                let gp = self.iop.cpu.gpr[28];
                self.k.servers.retain(|s| s.sd != a0);
                self.k.servers.push(Server {
                    sd: a0,
                    sid: a1,
                    func,
                    buf,
                    cfunc,
                    cbuf,
                    qd,
                    gp,
                    pending: VecDeque::new(),
                    cur: None,
                });
                for (off, v) in [
                    (0u32, a1),
                    (4, func),
                    (8, buf),
                    (16, cfunc),
                    (20, cbuf),
                    (64, qd),
                ] {
                    self.w32(a0 + off, v);
                }
                self.note(format!(
                    "RPC server {a1:08X} registered (sd {a0:08X}, queue {qd:08X})"
                ));
                self.ret(0);
            }
            "sceSifSetRpcQueue" => {
                self.k.queues.retain(|q| q.qd != a0);
                self.k.queues.push(Queue { qd: a0, thread: a1 });
                self.w32(a0, a1);
                self.ret(0);
            }
            "sceSifRemoveRpc" => {
                self.k.servers.retain(|s| s.sd != a0);
                self.ret(a0);
            }
            "sceSifRemoveRpcQueue" => {
                self.k.queues.retain(|q| q.qd != a0);
                self.ret(a0);
            }
            "sceSifRpcLoop" => {
                let Some(c) = self.cur_ix().filter(|_| !self.in_intr()) else {
                    self.ret(0);
                    return true;
                };
                if let Some(si) = self
                    .k
                    .servers
                    .iter()
                    .position(|s| s.qd == a0 && !s.pending.is_empty())
                {
                    let saved = self.take_ctx();
                    let x = self.rpc_setup(si, saved, FRAME_RPC_LOOP, c);
                    self.put_ctx(&x);
                } else {
                    self.block(Wait::Rpc(a0));
                }
            }
            "sceSifGetNextRequest" => {
                match self
                    .k
                    .servers
                    .iter()
                    .position(|s| s.qd == a0 && !s.pending.is_empty())
                {
                    Some(si) => {
                        let req = self.k.servers[si].pending.pop_front();
                        self.k.servers[si].cur = req;
                        let sd = self.k.servers[si].sd;
                        self.ret(sd);
                    }
                    None => self.ret(0),
                }
            }
            "sceSifExecRequest" => {
                let Some(si) = self
                    .k
                    .servers
                    .iter()
                    .position(|s| s.sd == a0 && s.cur.is_some())
                else {
                    self.ret(0);
                    return true;
                };
                let Some(c) = self.cur_ix() else {
                    self.ret(0);
                    return true;
                };
                let req = self.k.servers[si].cur.take().unwrap();
                self.k.servers[si].pending.push_front(req);
                let saved = self.take_ctx();
                let x = self.rpc_setup(si, saved, FRAME_RPC_EXEC, c);
                self.put_ctx(&x);
            }
            "sceSifCheckStatRpc" => {
                let busy = self.k.clients.iter().any(|c| c.0 == a0);
                self.ret(busy as u32);
            }
            "sceSifBindRpc" => {
                // (client, server id, mode): the EE answers with the
                // server's descriptor and buffers.
                let id = self.client_start(a0, a2);
                self.w32(a0 + 36, 0);
                let p = self.packet(SIF_CMD_RPC_BIND, &[0, 0, id, a0, a1]);
                self.emit_now(Vec::new(), Some(p), false);
                self.client_wait(a0, a2);
            }
            "sceSifCallRpc" => {
                // (client, function, mode, send, ssize, receive, rsize, end
                // function, end parameter): the send data goes to the
                // server's buffer first.
                let (send, ssize, recv, rsize) = (a3, self.arg(4), self.arg(5), self.arg(6));
                let (endf, endp) = (self.arg(7), self.arg(8));
                self.w32(a0 + 28, endf);
                self.w32(a0 + 32, endp);
                let id = self.client_start(a0, a2);
                let buff = self.r32(a0 + 20);
                let mut blocks = Vec::new();
                if ssize > 0 && buff != 0 {
                    blocks.push((buff, self.rbytes(send, ssize as usize)));
                }
                let server = self.r32(a0 + 36);
                // The wire flag requests RPC_END, independently of the
                // local NOWAIT option. Our clients track completion through
                // client_end, even for an empty result or a polled call.
                let request_end = 1;
                let (dest, mut p) = self.packet(
                    SIF_CMD_RPC_CALL,
                    &[0, 0, id, a0, a1, ssize, recv, rsize, request_end, server],
                );
                // The header names the data sent with the packet.
                let w0 = (p.len() as u32) | ssize << 8;
                p[..4].copy_from_slice(&w0.to_le_bytes());
                p[4..8].copy_from_slice(&buff.to_le_bytes());
                let p = (dest, p);
                self.emit_now(blocks, Some(p), false);
                self.client_wait(a0, a2);
            }
            "sceSifGetOtherData" => {
                // (receive data, EE source, IOP destination, size, mode).
                let id = self.client_start(a0, self.arg(4));
                self.w32(a0 + 16, a1);
                self.w32(a0 + 20, a2);
                self.w32(a0 + 24, a3);
                let p = self.packet(SIF_CMD_RPC_RDATA, &[0, 0, id, a0, a1, a2, a3]);
                self.emit_now(Vec::new(), Some(p), false);
                let mode = self.arg(4);
                self.client_wait(a0, mode);
            }
            _ => return false,
        }
        true
    }
}
