//! The IOP side without an IOP program: an RPC-level service layer
//! ([`IopHle`], an [`IopSide`]) that speaks the SIF command / RPC protocol
//! of the public ps2sdk headers (`sifcmd-common.h`, `sifrpc-common.h`,
//! `sifdma.h`) over the emulated SIF registers and the SIF0 / SIF1 FIFOs,
//! and answers the services games use: loadfile, cdvdfsv (libcdvd),
//! fileio, iopheap, padman / xpadman (libpad), mcserv (libmc), and a
//! documented default for everything else.
//!
//! # Wire level
//!
//! EE -> IOP: the EE kernel's SIF1 DMA delivers blocks as the real IOP's
//! DMA channel 10 would take them: a tag quadword (words 2-3: IOP address
//! with the END / IRQ flags, word count) then the data, into the 2 MiB
//! IOP RAM kept here. A block landing on the command buffer
//! ([`CMD_BUF`], published in SMCOM at boot) is a SIF command packet
//! (`SifCmdHeader_t`: psize 7:0, dsize 31:8, dest, cid, opt) and is
//! handled at once; other blocks are data (RPC send buffers, heap
//! uploads).
//!
//! IOP -> EE: every message is a chain of SIF0 blocks pushed into the
//! FIFO as the EE's channel 5 takes them in destination-chain mode: a tag
//! quadword (EE DMAtag in words 0-1) then the data. Data blocks use `cnt`
//! tags; a command packet to the EE's receive buffer (the address the EE
//! sent in SIF_CMD_INIT_CMD) ends the chain with an `end` tag with IRQ,
//! which raises the EE's DMAC channel 5 interrupt where the game's sifcmd
//! library reads it. Bytes that do not fill whole quadwords (unaligned
//! edges of a destination) go to the kernel's fix-up mailbox
//! (`kernel::K_PATCH`), applied by the HLE kernel before the game's
//! handler runs. Replies leave after a deterministic delay
//! ([`RPC_LATENCY`], CD timing below).
//!
//! # Protocol handled
//!
//! - INIT_CMD (opt 0: the EE's receive buffer; opt 1: answered with
//!   SET_SREG 0 = 1, the RPC-init flag), CHANGE_SADDR, RESET_CMD (IOP
//!   reboot with an IOPRP image path: the module list is cleared, SMFLG
//!   drops SIFINIT / CMDINIT / BOOTEND and sets them again after
//!   [`REBOOT_CYCLES`]), RPC_BIND (every server id binds; unknown ones
//!   are logged), RPC_CALL (service below, then the receive data and
//!   RPC_END), RPC_RDATA.
//! - Services by server id: see [`IopHle::service`].
//!
//! # Place
//!
//! The default IOP side runs the disc's own IRX modules on the IOP CPU
//! over the built-in IOP kernel ([`crate::iopk`]); this RPC layer is the
//! `PS2_IOP=hle` alternative and serves the rom0: stand-ins (cdvdfsv,
//! fileio, padman, mcserv) inside it.

use std::collections::{BTreeMap, VecDeque};

use aruan_snap::{Reader, Writer};

use crate::dmac;
use crate::iop_bus::{IopCtx, IopSide};
use crate::kernel::{K_MAIL, K_PATCH, K_PATCH_MAX, KCMD_EXEC, MAIL_MAGIC};

#[cfg(test)]
mod tests;

pub const IOP_RAM: usize = 2 << 20;
/// The IOP's SIF command receive buffer (published in SMCOM).
pub const CMD_BUF: u32 = 0x0001_F000;
/// RPC server descriptors (fake `SifRpcServerData_t` addresses) and
/// their receive buffers.
pub const SD_BASE: u32 = 0x0001_0000;
pub const SRV_BUF_BASE: u32 = 0x0002_0000;
pub const SRV_BUF_SIZE: u32 = 0x4000;
pub const MAX_SERVERS: usize = 56;
/// Start of the area handed out by iopheap allocations.
pub const HEAP_BASE: u32 = 0x0010_0000;
pub const HEAP_END: u32 = 0x001F_0000;

/// IOP clock (EE / 8).
pub const IOP_HZ: u64 = 36_864_000;
/// Assumption: an RPC is answered 2000 IOP cycles (54 us) after its
/// packet arrived.
pub const RPC_LATENCY: u64 = 2000;
/// Assumption: an IOP reboot takes 10 ms.
pub const REBOOT_CYCLES: u64 = IOP_HZ / 100;
/// Assumption (CD / DVD timing): a read not continuing the previous one
/// seeks for 2 ms; a 2048-byte sector then takes 1 / 75 / 4x of a second
/// on DVD (DVD 4x, ~5.5 MB/s) or 1 / 24x of a CD sector on CD (CD 24x,
/// ~3.6 MB/s).
pub const SEEK_CYCLES: u64 = IOP_HZ / 500;
pub const DVD_SECTOR_CYCLES: u64 = IOP_HZ * 2048 / 5_540_000;
pub const CD_SECTOR_CYCLES: u64 = IOP_HZ / (75 * 24);
/// Assumption: the console clock at power-on (2001-01-01 00:00:00, the
/// RTC then ticks with emulated time).
pub const POWER_ON_YEAR: u32 = 2001;

// SIF command ids (sifcmd-common.h).
pub const SIF_CMD_CHANGE_SADDR: u32 = 0x8000_0000;
pub const SIF_CMD_SET_SREG: u32 = 0x8000_0001;
pub const SIF_CMD_INIT_CMD: u32 = 0x8000_0002;
pub const SIF_CMD_RESET_CMD: u32 = 0x8000_0003;
pub const SIF_CMD_RPC_END: u32 = 0x8000_0008;
pub const SIF_CMD_RPC_BIND: u32 = 0x8000_0009;
pub const SIF_CMD_RPC_CALL: u32 = 0x8000_000A;
pub const SIF_CMD_RPC_RDATA: u32 = 0x8000_000C;
// SMFLG bits (sifdma.h).
pub const SIF_STAT_SIFINIT: u32 = 0x1_0000;
pub const SIF_STAT_CMDINIT: u32 = 0x2_0000;
pub const SIF_STAT_BOOTEND: u32 = 0x4_0000;

// Server ids.
pub const SID_FILEIO: u32 = 0x8000_0001;
pub const SID_IOPHEAP: u32 = 0x8000_0003;
pub const SID_LOADFILE: u32 = 0x8000_0006;
pub const SID_CD_INIT: u32 = 0x8000_0592;
pub const SID_CD_SCMD: u32 = 0x8000_0593;
pub const SID_CD_NCMD: u32 = 0x8000_0595;
pub const SID_CD_SEARCH: u32 = 0x8000_0597;
pub const SID_CD_READY: u32 = 0x8000_059A;
// A second binding used by clients that poll the drive after selecting
// a media mode. Both requests return a one-word drive status.
pub const SID_CD_READY2: u32 = 0x8000_059C;
pub const SID_PAD: [u32; 4] = [0x8000_0100, 0x8000_0101, 0x8000_010F, 0x8000_011F];
pub const SID_MC: u32 = 0x8000_0400;

/// Assumption (no memory card): every mcserv call answers -10 in its
/// first word (libmc's result word; a negative result below -2 reads as
/// "no card"), so games take the "no memory card" path.
pub const MC_NO_CARD: i32 = -10;
/// Module version answered before any IOP reboot (see
/// [`IopHle::module_version`]; measured, not documented).
pub const DEFAULT_MODULE_VERSION: [u8; 4] = *b"....";

const LOG_LINES: usize = 64;
pub const IOP_HLE_STATE_VERSION: u32 = 1;

/// A message for the EE: data blocks, then (optionally) a packet that
/// ends the chain with an interrupt.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Out {
    pub blocks: Vec<(u32, Vec<u8>)>,
    pub packet: Option<(u32, Vec<u8>)>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Server {
    pub sid: u32,
    pub sd: u32,
    pub buf: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PadPort {
    pub open: bool,
    pub area: u32,
    pub xpad: bool,
    pub frame: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OpenFile {
    pub lba: u32,
    pub size: u32,
    pub pos: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Rx {
    addr: u32,
    start: u32,
    words: u32,
}

/// What a service call answers.
struct Reply {
    data: Vec<u8>,
    extra: Vec<(u32, Vec<u8>)>,
    /// Absolute IOP cycle at which the reply leaves (None = latency).
    due: Option<u64>,
}

impl Reply {
    fn words(w: &[u32]) -> Reply {
        Reply {
            data: w.iter().flat_map(|v| v.to_le_bytes()).collect(),
            extra: Vec::new(),
            due: None,
        }
    }
}

#[derive(Clone)]
pub struct IopHle {
    pub cycles: u64,
    pub ram: Vec<u8>,
    rx: Option<Rx>,
    pub tx: VecDeque<u32>,
    pub pending: Vec<(u64, u64, Out)>,
    seq: u64,
    pub ee_buf: u32,
    pub reboot_at: Option<u64>,
    pub servers: Vec<Server>,
    pub heap_next: u32,
    pub modules: Vec<String>,
    pub reboots: Vec<String>,
    pub pads: [PadPort; 2],
    pad_due: bool,
    pub cd_busy_until: u64,
    pub cd_next_lba: u32,
    pub cd_sectors: u64,
    pub files: Vec<Option<OpenFile>>,
    pub log: VecDeque<String>,
    pub unknown: BTreeMap<(u32, u32), u32>,
    pub calls: u64,
    /// Debug only (`PS2_RPCTRACE` set): print every RPC to stderr. Not
    /// machine state.
    pub trace: bool,
}

impl Default for IopHle {
    fn default() -> Self {
        Self::new()
    }
}

fn rd32(b: &[u8], o: usize) -> u32 {
    b.get(o..o + 4)
        .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
        .unwrap_or(0)
}

fn cstr(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).into_owned()
}

/// Extended FILEIO requests carry a semaphore and a result buffer.
/// Keep the original payload for the short, synchronous protocol.
#[derive(Clone, Copy)]
pub(crate) struct FileCompletion {
    pub sema: u32,
    pub addr: u32,
}

impl FileCompletion {
    pub fn append(self, value: u32, blocks: &mut Vec<(u32, Vec<u8>)>) {
        let mut mail = vec![0; 16];
        mail[..4].copy_from_slice(&MAIL_MAGIC.to_le_bytes());
        mail[4..8].copy_from_slice(&self.sema.to_le_bytes());
        blocks.push((self.addr, value.to_le_bytes().to_vec()));
        blocks.push((crate::kernel::K_FILEIO, mail));
    }
}

pub(crate) fn fileio_request(fno: u32, data: &[u8]) -> (Option<FileCompletion>, &[u8]) {
    let sema = rd32(data, 0);
    let addr = rd32(data, 4);
    if sema == 0 || sema as usize >= crate::kernel::MAX_SEMAS || !(4..=0x01ff_fffc).contains(&addr)
        || addr & 3 != 0 || rd32(data, 8) != 4 {
        return (None, data);
    }
    let skip = match fno {
        // The word after flags is padding, sometimes a stale address.
        // Match the inline device path, including unavailable devices
        // whose callers still need the asynchronous error completion.
        0 if data.get(20..).is_some_and(|path| path.split(|&v| v == 0)
            .next().is_some_and(|name| name.contains(&b':'))) => 16,
        // Library versions differ in unused words after the arguments
        // (measured: Devil May Cry 2 sends 28 bytes to seek).
        1 if data.len() >= 16 => 12,
        // The extra word at the end of extended reads can contain
        // unrelated data. Only the short protocol has a fix-up pointer.
        2 if data.len() >= 24 => return (Some(FileCompletion { sema, addr }), &data[12..24]),
        4 if data.len() >= 24 => 12,
        // A short write with its inline bytes is shorter than this.
        3 if data.len() >= 44 => 12,
        0..=4 | 0xff => return (None, data),
        // Every other call has its own arguments after the header, whether
        // we know the call or not: its caller waits for the completion, and
        // without one for good (measured: getstat, 12, in Shinobido; devctl,
        // 23, in FFX). The short protocol passes a path or a descriptor
        // there, which never looks like semaphore, address and length.
        _ if data.len() >= 12 => 12,
        _ => return (None, data),
    };
    (Some(FileCompletion { sema, addr }), &data[skip..])
}

fn bcd(v: u32) -> u8 {
    ((v / 10) << 4 | (v % 10)) as u8
}

/// The EE physical address a DMA can write for an EE pointer (scratchpad
/// pointers keep the SPR bit).
fn ee_target(va: u32) -> u32 {
    crate::kernel::dma_addr(va)
}

/// A disc path from a game ("cdrom0:\\DATA\\X.BIN;1") as the ISO 9660
/// lookup takes it.
pub fn disc_path(p: &str) -> String {
    let p = p.trim();
    let p = match p.find(':') {
        Some(i) => &p[i + 1..],
        None => p,
    };
    p.replace('/', "\\")
}

impl IopHle {
    /// The IOP after its boot: SIF and SIF commands initialised, boot
    /// finished, the command buffer address in SMCOM (set on the first
    /// `run`).
    pub fn new() -> IopHle {
        IopHle {
            cycles: 0,
            ram: vec![0u8; IOP_RAM],
            rx: None,
            tx: VecDeque::new(),
            pending: Vec::new(),
            seq: 0,
            ee_buf: 0,
            reboot_at: Some(0),
            servers: Vec::new(),
            heap_next: HEAP_BASE,
            modules: Vec::new(),
            reboots: Vec::new(),
            pads: Default::default(),
            pad_due: false,
            cd_busy_until: 0,
            cd_next_lba: 0,
            cd_sectors: 0,
            files: Vec::new(),
            log: VecDeque::new(),
            unknown: BTreeMap::new(),
            calls: 0,
            trace: std::env::var_os("PS2_RPCTRACE").is_some(),
        }
    }

    fn note(&mut self, s: String) {
        if self.log.len() >= LOG_LINES {
            self.log.pop_front();
        }
        self.log.push_back(s);
    }

    fn w32(&self, a: u32) -> u32 {
        rd32(&self.ram, (a as usize) & (IOP_RAM - 1))
    }

    fn bytes(&self, a: u32, n: usize) -> Vec<u8> {
        (0..n)
            .map(|i| self.ram[(a as usize + i) & (IOP_RAM - 1)])
            .collect()
    }

    fn queue(&mut self, due: u64, out: Out) {
        self.seq += 1;
        self.pending.push((due, self.seq, out));
    }

    // ---- SIF0 encoding -------------------------------------------------------

    fn push_block(&mut self, addr: u32, data: &[u8], id: u32, irq: bool) {
        let qwc = data.len().div_ceil(16) as u32;
        self.tx.extend([
            qwc | id << 28 | (irq as u32) << 31,
            addr & 0xFFFF_FFF0,
            0,
            0,
        ]);
        for i in 0..qwc as usize * 4 {
            self.tx.push_back(rd32(data, i * 4));
        }
        // rd32 returns 0 past the end: a short last word is padded below.
        let rem = data.len() % 4;
        if rem != 0 {
            let full = data.len() / 4;
            let mut w = [0u8; 4];
            w[..rem].copy_from_slice(&data[full * 4..]);
            let at = self.tx.len() - qwc as usize * 4 + full;
            self.tx[at] = u32::from_le_bytes(w);
        }
    }

    /// Turns a message into SIF0 blocks.
    fn emit(&mut self, out: Out) {
        let mut patches: Vec<(u32, Vec<u8>)> = Vec::new();
        for (va, data) in &out.blocks {
            if data.is_empty() {
                continue;
            }
            let a = ee_target(*va);
            let len = data.len() as u32;
            let head = ((16 - (a & 15)) & 15).min(len);
            let body = (len - head) & !15;
            let tail = len - head - body;
            if head > 0 {
                patches.push((a, data[..head as usize].to_vec()));
            }
            if body > 0 {
                let d = data[head as usize..(head + body) as usize].to_vec();
                self.push_block(a + head, &d, dmac::TAG_CNT, false);
            }
            if tail > 0 {
                patches.push((a + head + body, data[(head + body) as usize..].to_vec()));
            }
        }
        if !patches.is_empty() {
            if patches.len() > K_PATCH_MAX {
                self.note(format!("{} fix-ups dropped", patches.len() - K_PATCH_MAX));
                patches.truncate(K_PATCH_MAX);
            }
            let mut m = vec![0u8; 16 + 32 * patches.len()];
            m[..4].copy_from_slice(&(patches.len() as u32).to_le_bytes());
            for (i, (a, d)) in patches.iter().enumerate() {
                let e = 16 + 32 * i;
                m[e..e + 4].copy_from_slice(&a.to_le_bytes());
                m[e + 4..e + 8].copy_from_slice(&(d.len() as u32).to_le_bytes());
                m[e + 16..e + 16 + d.len()].copy_from_slice(d);
            }
            self.push_block(K_PATCH, &m, dmac::TAG_CNT, false);
        }
        if let Some((dest, p)) = out.packet {
            self.push_block(dest, &p, dmac::TAG_END, true);
        }
    }

    /// A SIF command packet for the EE's receive buffer.
    fn packet(&self, cid: u32, opt: u32, body: &[u32]) -> (u32, Vec<u8>) {
        let size = 16 + 4 * body.len() as u32;
        let mut v = Vec::with_capacity(size as usize);
        for w in [size, 0, cid, opt].iter().chain(body) {
            v.extend_from_slice(&w.to_le_bytes());
        }
        (self.ee_buf, v)
    }

    // ---- SIF1 receive -----------------------------------------------------

    fn receive(&mut self, ctx: &mut IopCtx) {
        loop {
            if self.rx.is_none() {
                let Some(q) = ctx.sif.pop1_qword() else {
                    return;
                };
                let a = q[2] & 0x00FF_FFFF;
                self.rx = Some(Rx {
                    addr: a,
                    start: a,
                    words: (q[3] + 3) & !3,
                });
            }
            let rx = self.rx.as_mut().unwrap();
            while rx.words > 0 {
                let Some(w) = ctx.sif.fifo1.pop_front() else {
                    return;
                };
                let o = (rx.addr as usize) & (IOP_RAM - 1) & !3;
                self.ram[o..o + 4].copy_from_slice(&w.to_le_bytes());
                rx.addr = rx.addr.wrapping_add(4);
                rx.words -= 1;
            }
            let start = rx.start;
            self.rx = None;
            if start & (IOP_RAM as u32 - 1) == CMD_BUF {
                self.command(ctx);
            }
        }
    }

    fn command(&mut self, ctx: &mut IopCtx) {
        let h: Vec<u32> = (0..32).map(|i| self.w32(CMD_BUF + 4 * i)).collect();
        let cid = h[2];
        let opt = h[3];
        let now = self.cycles;
        match cid {
            SIF_CMD_CHANGE_SADDR => self.ee_buf = h[4],
            SIF_CMD_SET_SREG => {}
            SIF_CMD_INIT_CMD => {
                if opt == 0 {
                    self.ee_buf = h[4];
                } else {
                    let p = self.packet(SIF_CMD_SET_SREG, 0, &[0, 1]);
                    self.queue(
                        now + RPC_LATENCY,
                        Out {
                            blocks: Vec::new(),
                            packet: Some(p),
                        },
                    );
                }
            }
            SIF_CMD_RESET_CMD => {
                let len = (h[4] as usize).min(80);
                let arg = cstr(&self.bytes(CMD_BUF + 24, len));
                self.note(format!("IOP reset: {arg:?}"));
                self.reboots.push(arg);
                self.modules.clear();
                self.pads = Default::default();
                ctx.sif.smflg &= !(SIF_STAT_SIFINIT | SIF_STAT_CMDINIT | SIF_STAT_BOOTEND);
                self.reboot_at = Some(now + REBOOT_CYCLES);
            }
            SIF_CMD_RPC_BIND => {
                let sid = h[8];
                let s = self.server(sid);
                if self.trace {
                    eprintln!(
                        "bind {sid:08X} -> sd {:08X} buf {:08X} (client {:08X})",
                        s.sd, s.buf, h[7]
                    );
                }
                if !self.known(sid) {
                    self.note(format!("bind to unknown server {sid:#010X} (answered)"));
                }
                let p = self.packet(
                    SIF_CMD_RPC_END,
                    0,
                    &[h[4], h[5], h[6], h[7], SIF_CMD_RPC_BIND, s.sd, s.buf, s.buf],
                );
                self.queue(
                    now + RPC_LATENCY,
                    Out {
                        blocks: Vec::new(),
                        packet: Some(p),
                    },
                );
            }
            SIF_CMD_RPC_CALL => {
                self.calls += 1;
                let (fno, ssize, recv, rsize, sd) = (h[8], h[9], h[10], h[11], h[13]);
                let s = self
                    .servers
                    .iter()
                    .find(|s| s.sd == sd)
                    .cloned()
                    .unwrap_or_default();
                let send = self.bytes(s.buf, (ssize as usize).min(SRV_BUF_SIZE as usize));
                let mut r = self.service(s.sid, fno, &send, rsize, ctx);
                if self.trace {
                    let words: Vec<u32> = (0..8).map(|i| rd32(&send, 4 * i)).collect();
                    eprintln!(
                        "rpc {:08X} (sd {sd:08X}) fn {fno:#x} send {ssize} {words:08X?} {:?} recv {rsize} -> {:02X?}",
                        s.sid,
                        cstr(&send[..send.len().min(64)])
                            .chars()
                            .filter(|c| !c.is_control())
                            .collect::<String>(),
                        &r.data[..r.data.len().min(16)]
                    );
                }
                let due = r.due.unwrap_or(now + RPC_LATENCY);
                let mut blocks = std::mem::take(&mut r.extra);
                if rsize > 0 && recv != 0 {
                    r.data.resize(rsize as usize, 0);
                    blocks.push((recv, r.data));
                }
                let p = self.packet(
                    SIF_CMD_RPC_END,
                    0,
                    &[h[4], h[5], h[6], h[7], SIF_CMD_RPC_CALL, s.sd, s.buf, s.buf],
                );
                self.queue(
                    due,
                    Out {
                        blocks,
                        packet: Some(p),
                    },
                );
            }
            SIF_CMD_RPC_RDATA => {
                let (recvbuf, src, dest, size) = (h[7], h[8], h[9], h[10]);
                let data = self.bytes(src, (size as usize).min(IOP_RAM));
                let p = self.packet(
                    SIF_CMD_RPC_END,
                    0,
                    &[h[4], h[5], h[6], recvbuf, SIF_CMD_RPC_RDATA, 0, 0, 0],
                );
                self.queue(
                    now + RPC_LATENCY,
                    Out {
                        blocks: vec![(dest, data)],
                        packet: Some(p),
                    },
                );
            }
            KCMD_EXEC => {
                let path = cstr(&self.bytes(CMD_BUF + 16, 96));
                let (st, entry, blocks) = match self.load_elf(&path, ctx) {
                    Ok((e, b)) => (0, e, b),
                    Err(e) => {
                        self.note(format!("exec {path}: {e}"));
                        (-2i32 as u32, 0, Vec::new())
                    }
                };
                let mut m = Vec::new();
                for w in [MAIL_MAGIC, st, entry, 0] {
                    m.extend_from_slice(&w.to_le_bytes());
                }
                self.queue(
                    now + RPC_LATENCY,
                    Out {
                        blocks,
                        packet: Some((K_MAIL, m)),
                    },
                );
            }
            _ => {
                *self.unknown.entry((cid, 0)).or_insert(0) += 1;
                self.note(format!("unknown SIF command {cid:#010X}"));
            }
        }
    }

    /// The four bytes loadfile answers to `LF_F_GET_VERSION` (0xFF, ps2sdk
    /// `loadfile-common.h`; the header gives no reply layout). After an
    /// IOP reboot with an IOPRP image: the digits of its name padded with
    /// '0' ("IOPRP221" -> "2210"); before any reboot
    /// [`DEFAULT_MODULE_VERSION`] ("....").
    ///
    /// Measured (answers tried at run time, 240 fields each): four NUL
    /// bytes make Jak and Daxter exit (Exit(0)) and stop God of War II and
    /// Cars before their first picture; "0000" before any reboot stops
    /// Silent Hill 2 (it never reboots the IOP); "...." throughout, or the
    /// image digits after a reboot, let Jak and Daxter, God of War II,
    /// Cars and Silent Hill 2 run as far as they get otherwise. The rule
    /// above is one the four accept; nothing in the header backs it.
    pub fn module_version(&self) -> [u8; 4] {
        let mut v = DEFAULT_MODULE_VERSION;
        if let Some(r) = self.reboots.last() {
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

    fn known(&self, sid: u32) -> bool {
        matches!(
            sid,
            SID_FILEIO
                | SID_IOPHEAP
                | SID_LOADFILE
                | SID_CD_INIT
                | SID_CD_SCMD
                | SID_CD_NCMD
                | SID_CD_SEARCH
                | SID_CD_READY
                | SID_CD_READY2
                | SID_MC
        ) || SID_PAD.contains(&sid)
    }

    fn server(&mut self, sid: u32) -> Server {
        if let Some(s) = self.servers.iter().find(|s| s.sid == sid) {
            return s.clone();
        }
        let i = self.servers.len() % MAX_SERVERS;
        let s = Server {
            sid,
            sd: SD_BASE + 0x40 * i as u32,
            buf: SRV_BUF_BASE + SRV_BUF_SIZE * i as u32,
        };
        self.servers.push(s.clone());
        s
    }

    /// Reads an executable from the disc and turns its segments into EE
    /// memory blocks (bss as zeros); returns the entry point.
    fn load_elf(
        &mut self,
        path: &str,
        ctx: &mut IopCtx,
    ) -> Result<(u32, Vec<(u32, Vec<u8>)>), String> {
        let disc = ctx.disc.as_deref_mut().ok_or("no disc")?;
        let bytes = disc.read_file(&disc_path(path))?;
        let elf = crate::elf::parse(&bytes)?;
        let mut blocks = Vec::new();
        for s in &elf.segments {
            let mut d = s.data.clone();
            d.resize(s.memsz as usize, 0);
            blocks.push((s.vaddr, d));
        }
        self.note(format!("loaded {path} (entry {:08X})", elf.entry));
        Ok((elf.entry, blocks))
    }

    // ---- services ------------------------------------------------------------

    /// One RPC call to server `sid`, function `fno`, with the send buffer.
    ///
    /// - loadfile (0x80000006): module loads (0, 6) are recorded and
    ///   succeed (result = a module id, module result 0 = resident);
    ///   ELF loads (1) put the file into EE memory and return
    ///   entry / gp; search by name (9) finds recorded modules.
    /// - iopheap (0x80000003): 1 allocates (bump allocator, 64-byte
    ///   aligned), 2 frees (no-op), others succeed.
    /// - cdvdfsv: init (0x80000592), disk ready (0x8000059A, 2 = ready),
    ///   S commands (0x80000593: clock from the fixed power-on time,
    ///   disc type, status, tray), N commands (0x80000595: read / CDDA /
    ///   DVD read into EE memory with the seek / transfer timing above,
    ///   reads into IOP memory, read chains, seek / standby / stop /
    ///   pause, disk ready), file search (0x80000597: writes the
    ///   `sceCdlFILE` to the EE).
    /// - fileio (0x80000001): open / read / lseek / close / getstat on
    ///   `cdrom0:` files; other devices answer -19 (no device).
    /// - padman / xpadman: open (the pad area then gets the pad state
    ///   every vertical blank), mode set, port / slot / mode queries.
    /// - mcserv (0x80000400): [`MC_NO_CARD`].
    /// - anything else: the reply buffer filled with zeros (logged).
    fn service(&mut self, sid: u32, fno: u32, send: &[u8], rsize: u32, ctx: &mut IopCtx) -> Reply {
        let w = |i: usize| rd32(send, 4 * i);
        match sid {
            SID_LOADFILE => match fno {
                0 | 4 | 6 => {
                    let name = if fno == 6 {
                        format!("(buffer {:08X})", w(2))
                    } else {
                        cstr(&send[8.min(send.len())..])
                    };
                    self.note(format!("load module {name}"));
                    self.modules.push(name);
                    let mut d = send.to_vec();
                    d.resize(8, 0);
                    d[..4].copy_from_slice(&(self.modules.len() as u32 + 1).to_le_bytes());
                    d[4..8].copy_from_slice(&0u32.to_le_bytes());
                    Reply {
                        data: d,
                        extra: Vec::new(),
                        due: None,
                    }
                }
                1 | 5 => {
                    let path = cstr(&send[8.min(send.len())..]);
                    match self.load_elf(&path, ctx) {
                        Ok((entry, blocks)) => Reply {
                            data: [entry, 0].iter().flat_map(|v| v.to_le_bytes()).collect(),
                            extra: blocks,
                            due: None,
                        },
                        Err(e) => {
                            self.note(format!("ELF load {path}: {e}"));
                            Reply::words(&[-2i32 as u32])
                        }
                    }
                }
                0xFF => Reply {
                    data: self.module_version().to_vec(),
                    extra: Vec::new(),
                    due: None,
                },
                9 => {
                    let name = cstr(&send[8.min(send.len())..]);
                    let found = self.modules.iter().position(|m| m.contains(&name));
                    Reply::words(&[found.map(|i| i as u32 + 2).unwrap_or(-1i32 as u32)])
                }
                _ => Reply::words(&[0, 0]),
            },
            SID_IOPHEAP => match fno {
                1 | 4 => {
                    let size = (w(0) + 63) & !63;
                    let a = self.heap_next;
                    if a + size > HEAP_END {
                        self.note(format!("iopheap: {size} bytes do not fit"));
                        Reply::words(&[0])
                    } else {
                        self.heap_next += size;
                        Reply::words(&[a])
                    }
                }
                _ => Reply::words(&[0]),
            },
            SID_CD_INIT => Reply::words(&[1, 0x0223, 0x0223, 0]),
            SID_CD_READY | SID_CD_READY2 => {
                let ready = ctx.disc.is_some() && self.cycles >= self.cd_busy_until;
                Reply::words(&[if ready { 2 } else { 6 }])
            }
            SID_CD_SCMD => self.cd_scmd(fno, ctx),
            SID_CD_NCMD => self.cd_ncmd(fno, send, ctx),
            SID_CD_SEARCH => {
                let path_at = if send.len() >= 0x128 { 36 } else { 32 };
                let path = cstr(&send[path_at.min(send.len())..(path_at + 256).min(send.len())]);
                let eedest = w((path_at + 256) / 4);
                let disc = ctx.disc.as_deref_mut();
                let found = disc.and_then(|d| d.find(&disc_path(&path)));
                match found {
                    Some(f) if !f.is_dir => {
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
                        Reply {
                            data: 1u32.to_le_bytes().to_vec(),
                            extra,
                            due: None,
                        }
                    }
                    _ => {
                        self.note(format!("search file {path}: not found"));
                        Reply::words(&[0])
                    }
                }
            }
            SID_FILEIO => {
                let (completion, payload) = fileio_request(fno, send);
                let mut reply = self.fileio(fno, payload, ctx);
                if let Some(c) = completion {
                    c.append(rd32(&reply.data, 0), &mut reply.extra);
                    reply.data = 1u32.to_le_bytes().to_vec();
                }
                reply
            }
            // Init (function 0xFE): result 0 ("0 = successful", ps2sdk
            // `libmc.h` mcInit), the rest of the reply zeros (see
            // AGENTS.md: no layout is documented).
            SID_MC if fno == 0xFE => Reply::words(&[0, 0, 0]),
            SID_MC => Reply::words(&[MC_NO_CARD as u32]),
            _ if SID_PAD.contains(&sid) => self.pad_rpc(send, rsize, ctx),
            _ => {
                let n = self.unknown.entry((sid, fno)).or_insert(0);
                *n += 1;
                if *n == 1 {
                    self.note(format!("RPC to {sid:#010X} fn {fno} answered with zeros"));
                }
                Reply::words(&[])
            }
        }
    }

    /// The console clock (`sceCdCLOCK`: stat, s, m, h, pad, day, month,
    /// year; BCD).
    pub fn clock(&self) -> [u8; 8] {
        let mut secs = self.cycles / IOP_HZ;
        let (s, m, h) = (secs % 60, secs / 60 % 60, secs / 3600 % 24);
        secs /= 86_400;
        let mut days = secs as u32;
        let mut year = POWER_ON_YEAR;
        loop {
            let len = if year % 4 == 0 { 366 } else { 365 };
            if days < len {
                break;
            }
            days -= len;
            year += 1;
        }
        let ml = [
            31,
            if year % 4 == 0 { 29 } else { 28 },
            31,
            30,
            31,
            30,
            31,
            31,
            30,
            31,
            30,
            31,
        ];
        let mut month = 0;
        while days >= ml[month] {
            days -= ml[month];
            month += 1;
        }
        [
            0,
            bcd(s as u32),
            bcd(m as u32),
            bcd(h as u32),
            0,
            bcd(days + 1),
            bcd(month as u32 + 1),
            bcd(year % 100),
        ]
    }

    fn cd_scmd(&mut self, fno: u32, ctx: &mut IopCtx) -> Reply {
        match fno {
            1 => {
                let mut d = 1u32.to_le_bytes().to_vec();
                d.extend_from_slice(&self.clock());
                Reply {
                    data: d,
                    extra: Vec::new(),
                    due: None,
                }
            }
            3 => {
                let t = match ctx.disc.as_deref() {
                    Some(d) if d.is_dvd() => 0x14,
                    Some(_) => 0x12,
                    None => 0,
                };
                Reply::words(&[t])
            }
            4 => Reply::words(&[0]),
            5 => Reply::words(&[1, 0]),
            0x0C => Reply::words(&[if self.cycles < self.cd_busy_until {
                0x06
            } else {
                0x0A
            }]),
            _ => Reply::words(&[1, 0, 0, 0]),
        }
    }

    /// Sector reads for N commands; returns the data and when it is done.
    fn cd_read(&mut self, lbn: u32, n: u32, pattern: u8, ctx: &mut IopCtx) -> (Vec<u8>, u64) {
        let size = match pattern {
            1 => 2328,
            2 => 2340,
            _ => 2048,
        };
        let n = n.min(16384);
        let mut out = vec![0u8; size * n as usize];
        let dvd = ctx.disc.as_deref().is_some_and(|d| d.is_dvd());
        if let Some(d) = ctx.disc.as_deref_mut() {
            let r = if size == 2048 {
                d.read_sectors(lbn, n, &mut out)
            } else {
                (0..n).try_for_each(|i| d.read_raw(lbn + i, size, &mut out[i as usize * size..]))
            };
            if let Err(e) = r {
                self.note(format!("cd read {lbn}+{n}: {e}"));
            }
        }
        let start = self.cycles.max(self.cd_busy_until);
        let seek = if lbn == self.cd_next_lba {
            0
        } else {
            SEEK_CYCLES
        };
        let per = if dvd {
            DVD_SECTOR_CYCLES
        } else {
            CD_SECTOR_CYCLES
        };
        let done = start + seek + per * n as u64;
        self.cd_busy_until = done;
        self.cd_next_lba = lbn + n;
        self.cd_sectors += n as u64;
        (out, done)
    }

    fn cd_ncmd(&mut self, fno: u32, send: &[u8], ctx: &mut IopCtx) -> Reply {
        let w = |i: usize| rd32(send, 4 * i);
        match fno {
            1..=3 => {
                // lbn, sectors, EE buffer, read mode, remainder area, ...
                let (lbn, n, buf, mode, rem) = (w(0), w(1), w(2), w(3), w(4));
                let pattern = (mode >> 16) as u8;
                let (data, done) = self.cd_read(lbn, n, pattern, ctx);
                let mut extra = vec![(buf, data)];
                if rem != 0 {
                    // No unaligned remainder: everything was written.
                    extra.push((rem, vec![0u8; 16]));
                }
                Reply {
                    data: 1u32.to_le_bytes().to_vec(),
                    extra,
                    due: Some(done),
                }
            }
            0x0D => {
                let (lbn, n, buf) = (w(0), w(1), w(2));
                let (data, done) = self.cd_read(lbn, n, 0, ctx);
                for (i, b) in data.iter().enumerate() {
                    self.ram[(buf as usize + i) & (IOP_RAM - 1)] = *b;
                }
                Reply {
                    data: 1u32.to_le_bytes().to_vec(),
                    extra: Vec::new(),
                    due: Some(done),
                }
            }
            0x0F => {
                let mut extra = Vec::new();
                let mut done = self.cycles;
                for i in 0..65 {
                    let (lbn, n, buf, kind) = (w(4 * i), w(4 * i + 1), w(4 * i + 2), w(4 * i + 3));
                    if lbn == u32::MAX || n == u32::MAX || n == 0 {
                        break;
                    }
                    let (data, d) = self.cd_read(lbn, n, 0, ctx);
                    done = d;
                    if kind == 0 {
                        extra.push((buf, data));
                    } else {
                        for (k, b) in data.iter().enumerate() {
                            self.ram[(buf as usize + k) & (IOP_RAM - 1)] = *b;
                        }
                    }
                }
                Reply {
                    data: 1u32.to_le_bytes().to_vec(),
                    extra,
                    due: Some(done),
                }
            }
            4 => {
                let dest = w(0);
                Reply {
                    data: [1u32, ctx.disc.as_deref().is_some_and(|d| d.is_dvd()) as u32]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect(),
                    extra: if dest != 0 {
                        vec![(dest, vec![0u8; 1024])]
                    } else {
                        Vec::new()
                    },
                    due: None,
                }
            }
            5 => {
                let lbn = w(0);
                let due = self.cycles.max(self.cd_busy_until) + SEEK_CYCLES;
                self.cd_busy_until = due;
                self.cd_next_lba = lbn;
                Reply {
                    data: 1u32.to_le_bytes().to_vec(),
                    extra: Vec::new(),
                    due: Some(due),
                }
            }
            0x0E => Reply::words(&[2]),
            _ => {
                let n = self.unknown.entry((SID_CD_NCMD, fno)).or_insert(0);
                *n += 1;
                if *n == 1 {
                    self.note(format!("cd N command {fno:#x} acknowledged"));
                }
                Reply::words(&[1])
            }
        }
    }

    fn fileio(&mut self, fno: u32, send: &[u8], ctx: &mut IopCtx) -> Reply {
        let w = |i: usize| rd32(send, 4 * i);
        let neg = |e: i32| Reply::words(&[e as u32]);
        match fno {
            0xff => Reply::words(&[u32::from_le_bytes(self.module_version())]),
            0 => {
                let name = cstr(&send[4.min(send.len())..]);
                if !name.to_ascii_lowercase().starts_with("cdrom") {
                    self.note(format!("fileio open {name}: no device"));
                    return neg(-19);
                }
                let f = ctx
                    .disc
                    .as_deref_mut()
                    .and_then(|d| d.find(&disc_path(&name)));
                match f {
                    Some(f) if !f.is_dir => {
                        let slot =
                            self.files
                                .iter()
                                .position(|f| f.is_none())
                                .unwrap_or_else(|| {
                                    self.files.push(None);
                                    self.files.len() - 1
                                });
                        self.files[slot] = Some(OpenFile {
                            lba: f.lba,
                            size: f.size as u32,
                            pos: 0,
                        });
                        Reply::words(&[slot as u32 + 3])
                    }
                    _ => {
                        self.note(format!("fileio open {name}: not found"));
                        neg(-2)
                    }
                }
            }
            1 => {
                let fd = w(0) as usize;
                match self.files.get_mut(fd.wrapping_sub(3)) {
                    Some(f @ Some(_)) => {
                        *f = None;
                        Reply::words(&[0])
                    }
                    _ => neg(-9),
                }
            }
            2 => {
                let (fd, ptr, size, rd) = (w(0) as usize, w(1), w(2), w(3));
                let Some(Some(f)) = self.files.get(fd.wrapping_sub(3)).cloned() else {
                    return neg(-9);
                };
                let n = size.min(f.size.saturating_sub(f.pos));
                let first = f.pos / 2048;
                let last = (f.pos + n).div_ceil(2048);
                let (data, done) = self.cd_read(f.lba + first, last - first, 0, ctx);
                let off = (f.pos % 2048) as usize;
                let chunk = data[off..off + n as usize].to_vec();
                if let Some(Some(f)) = self.files.get_mut(fd - 3) {
                    f.pos += n;
                }
                let mut extra = vec![(ptr, chunk)];
                if rd != 0 {
                    extra.push((rd, vec![0u8; 16]));
                }
                Reply {
                    data: n.to_le_bytes().to_vec(),
                    extra,
                    due: Some(done),
                }
            }
            4 => {
                let (fd, off, whence) = (w(0) as usize, w(1) as i32, w(2));
                match self.files.get_mut(fd.wrapping_sub(3)) {
                    Some(Some(f)) => {
                        let base = match whence {
                            1 => f.pos as i64,
                            2 => f.size as i64,
                            _ => 0,
                        };
                        f.pos = (base + off as i64).clamp(0, f.size as i64) as u32;
                        Reply::words(&[f.pos])
                    }
                    _ => neg(-9),
                }
            }
            12 => {
                let (buf, name) = (w(0), cstr(&send[4.min(send.len())..]));
                let f = ctx
                    .disc
                    .as_deref_mut()
                    .and_then(|d| d.find(&disc_path(&name)));
                match f {
                    Some(f) => {
                        let mut st = vec![0u8; 40];
                        let mode: u32 = if f.is_dir { 0x1000 } else { 0x2000 };
                        st[..4].copy_from_slice(&mode.to_le_bytes());
                        st[8..12].copy_from_slice(&(f.size as u32).to_le_bytes());
                        Reply {
                            data: 0u32.to_le_bytes().to_vec(),
                            extra: vec![(buf, st)],
                            due: None,
                        }
                    }
                    None => neg(-2),
                }
            }
            _ => {
                let n = self.unknown.entry((SID_FILEIO, fno)).or_insert(0);
                *n += 1;
                if *n == 1 {
                    self.note(format!("fileio function {fno} answered -1"));
                }
                neg(-1)
            }
        }
    }

    /// padman / xpadman calls (libpad layouts): word 0 = command; the
    /// reply is the request with the result in word 3.
    fn pad_rpc(&mut self, send: &[u8], rsize: u32, ctx: &mut IopCtx) -> Reply {
        let w = |i: usize| rd32(send, 4 * i);
        let cmd = w(0);
        let mut d = send.to_vec();
        d.resize((rsize as usize).max(32), 0);
        let mut set = |i: usize, v: u32| d[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        let xpad = cmd < 0x100;
        let c = cmd & 0xFF;
        // Old padman numbers its commands 0x80000100.. (open = 0x00),
        // xpadman 0x01.. (open = 0x01).
        let op = if xpad { c } else { c + 1 };
        let port = (w(1) as usize) & 1;
        let result = match op {
            1 => {
                let area = w(4);
                self.pads[port] = PadPort {
                    open: true,
                    area,
                    xpad,
                    frame: 0,
                };
                self.note(format!("pad port {port} open, area {area:08X}"));
                set(5, 0x0001_8000 + 0x100 * port as u32);
                1
            }
            6 => {
                // SET_MMODE: port, slot, mode (1 = analog), lock (3 = lock).
                let p = &mut ctx.pads[port];
                p.transfer(&[0x01, 0x43, 0x00, 0x01, 0, 0, 0, 0, 0]);
                p.transfer(&[0x01, 0x44, 0x00, w(3) as u8, w(4) as u8, 0, 0, 0, 0]);
                p.transfer(&[0x01, 0x43, 0x00, 0x00, 0, 0, 0, 0, 0]);
                1
            }
            // GET_BTNMASK: every button pressure-sensitive (DualShock 2).
            9 => 0x3FFFF,
            0x0A => {
                // SET_BTNINFO: the pressure mask goes to the pad (0x4F).
                let m = w(3);
                let p = &mut ctx.pads[port];
                p.transfer(&[0x01, 0x43, 0x00, 0x01, 0, 0, 0, 0, 0]);
                p.transfer(&[
                    0x01,
                    0x4F,
                    0x00,
                    m as u8,
                    (m >> 8) as u8,
                    (m >> 16) as u8,
                    0,
                    0,
                    0,
                ]);
                p.transfer(&[0x01, 0x43, 0x00, 0x00, 0, 0, 0, 0, 0]);
                1
            }
            0x0C => 2,
            0x0D => 1,
            0x0E => {
                self.pads[port].open = false;
                1
            }
            0x10 | 0x0F => 1,
            5 if !xpad => {
                // INFO_MODE (old padman): infoMode, index.
                let analog = ctx.pads[port].is_analog();
                match (w(3), w(4) as i32) {
                    (1, _) => {
                        if analog {
                            7
                        } else {
                            4
                        }
                    }
                    (2, _) => 0,
                    (3, _) => analog as u32,
                    (4, -1) => 2,
                    (4, 0) => 4,
                    (4, 1) => 7,
                    _ => 0,
                }
            }
            3 if !xpad => {
                if w(4) as i32 == -1 {
                    2
                } else {
                    0
                }
            }
            _ => 1,
        };
        set(3, result);
        Reply {
            data: d,
            extra: Vec::new(),
            due: None,
        }
    }

    /// The pad areas, written every vertical blank (double buffered by
    /// frame counter; field layout and state values from the ps2sdk
    /// libpad documentation).
    fn pad_update(&mut self, ctx: &mut IopCtx) {
        for port in 0..2 {
            let p = self.pads[port].clone();
            if !p.open || p.area == 0 {
                continue;
            }
            let pad = &mut ctx.pads[port];
            let mut cmd = vec![0u8; 21];
            cmd[0] = 0x01;
            cmd[1] = 0x42;
            let r = pad.transfer(&cmd);
            let id = r[1];
            let plen = (2 * (id & 0xF) as usize).min(18);
            let mut data = [0xFFu8; 32];
            data[0] = 0;
            data[1] = id;
            data[2..2 + plen].copy_from_slice(&r[3..3 + plen]);
            let len = 2 + plen as u32;
            let frame = p.frame + 1;
            self.pads[port].frame = frame;
            let analog = pad.is_analog();
            let locked = pad.is_locked();
            let (size, blk) = if p.xpad {
                let mut b = vec![0u8; 128];
                b[..32].copy_from_slice(&data);
                // actData: per actuator (function, sub-function, length,
                // current): small motor 1 / 0 / 0 / 1, large 1 / 1 / 1 / 0x14
                // (the pad's 0x46 answers).
                b[48..56].copy_from_slice(&[0, 1, 0, 0, 1, 1, 1, 0x14]);
                // modeTable: the pad's types (4 digital, 7 analog).
                b[80..82].copy_from_slice(&4u16.to_le_bytes());
                b[82..84].copy_from_slice(&7u16.to_le_bytes());
                b[88..92].copy_from_slice(&frame.to_le_bytes());
                b[96..100].copy_from_slice(&len.to_le_bytes());
                b[101] = id; // modeCurId
                b[102] = 3; // model
                b[103] = 1; // buttonDataReady
                b[104] = 2; // nrOfModes
                b[105] = analog as u8; // modeCurOffs
                b[106] = 2; // nrOfActuators
                b[107] = 1; // numActComb
                b[109] = analog as u8;
                b[110] = if locked { 3 } else { 0 };
                b[112] = 6; // state: STABLE
                b[113] = 0; // reqState: COMPLETE
                // Bytes 100 (modeConfig) / 114-115 (currentTask, runTask)
                // stay 0: no documented value. Measured: King Kong, God
                // of War II and Cars run the same with 0 there as with
                // other values (400 fields, RPC-level IOP).
                (128, b)
            } else {
                let mut b = vec![0u8; 64];
                b[..4].copy_from_slice(&frame.to_le_bytes());
                b[4] = 6;
                b[5] = 0;
                b[6] = 1;
                b[8..40].copy_from_slice(&data);
                b[40..44].copy_from_slice(&len.to_le_bytes());
                b[46] = 3;
                (64, b)
            };
            let at = p.area + size * (frame & 1);
            self.emit(Out {
                blocks: vec![(at, blk)],
                packet: None,
            });
        }
    }

    pub fn report_text(&self) -> String {
        let mut s = format!(
            "IOP HLE: cycles {}, {} RPC calls, EE buffer {:08X}, SMCOM {:08X}, tx {} words, {} replies pending\n",
            self.cycles,
            self.calls,
            self.ee_buf,
            CMD_BUF,
            self.tx.len(),
            self.pending.len()
        );
        s += &format!("  modules: {:?}\n", self.modules);
        s += &format!("  IOP resets: {:?}\n", self.reboots);
        s += &format!(
            "  servers: {:?}\n",
            self.servers
                .iter()
                .map(|s| format!("{:08X}", s.sid))
                .collect::<Vec<_>>()
        );
        s += &format!("  cd sectors read: {}\n", self.cd_sectors);
        if !self.unknown.is_empty() {
            s += &format!(
                "  unanswered / defaulted: {:?}\n",
                self.unknown
                    .iter()
                    .map(|((a, b), n)| format!("{a:08X}:{b} x{n}"))
                    .collect::<Vec<_>>()
            );
        }
        for l in &self.log {
            s += &format!("  {l}\n");
        }
        s
    }

    fn out_save(o: &Out, w: &mut Writer) {
        w.u32(o.blocks.len() as u32);
        for (a, d) in &o.blocks {
            w.u32(*a);
            w.bytes(d);
        }
        match &o.packet {
            Some((a, d)) => {
                w.bool(true);
                w.u32(*a);
                w.bytes(d);
            }
            None => w.bool(false),
        }
    }

    fn out_load(r: &mut Reader) -> Result<Out, String> {
        let n = r.u32()?;
        if n > 1 << 16 {
            return Err("iop hle: bad state".into());
        }
        let mut o = Out::default();
        for _ in 0..n {
            let a = r.u32()?;
            o.blocks.push((a, r.bytes()?));
        }
        if r.bool()? {
            let a = r.u32()?;
            o.packet = Some((a, r.bytes()?));
        }
        Ok(o)
    }
}

impl IopSide for IopHle {
    fn fifo_signalling(&self) -> bool { true }

    fn run(&mut self, until: u64, ctx: &mut IopCtx) {
        if until > self.cycles {
            self.cycles = until;
        }
        ctx.sif.sbus_to_iop = false;
        if let Some(t) = self.reboot_at
            && self.cycles >= t
        {
            self.reboot_at = None;
            ctx.sif.smcom = CMD_BUF;
            ctx.sif.smflg |= SIF_STAT_SIFINIT | SIF_STAT_CMDINIT | SIF_STAT_BOOTEND;
        }
        self.receive(ctx);
        if std::mem::take(&mut self.pad_due) {
            self.pad_update(ctx);
        }
        if !self.pending.is_empty() {
            let now = self.cycles;
            let mut due: Vec<(u64, u64, Out)> = Vec::new();
            let mut i = 0;
            while i < self.pending.len() {
                if self.pending[i].0 <= now {
                    due.push(self.pending.swap_remove(i));
                } else {
                    i += 1;
                }
            }
            due.sort_by_key(|d| (d.0, d.1));
            for (_, _, o) in due {
                self.emit(o);
            }
        }
        while !self.tx.is_empty() && ctx.sif.fifo0_room(1) {
            let n = (crate::sif::SIF_FIFO_WORDS - ctx.sif.fifo0.len()).min(self.tx.len());
            ctx.sif.fifo0.extend(self.tx.drain(..n));
        }
    }

    fn cycles(&self) -> u64 {
        self.cycles
    }

    fn vblank(&mut self, start: bool) {
        if start {
            self.pad_due = true;
        }
    }

    fn save(&self, w: &mut Writer) {
        w.u32(IOP_HLE_STATE_VERSION);
        w.u64(self.cycles);
        w.bytes(&self.ram);
        match &self.rx {
            Some(rx) => {
                w.bool(true);
                w.u32s(&[rx.addr, rx.start, rx.words]);
            }
            None => w.bool(false),
        }
        w.u32s(&self.tx.iter().copied().collect::<Vec<_>>());
        w.u32(self.pending.len() as u32);
        for (d, s, o) in &self.pending {
            w.u64(*d);
            w.u64(*s);
            Self::out_save(o, w);
        }
        w.u64(self.seq);
        w.u32(self.ee_buf);
        match self.reboot_at {
            Some(t) => {
                w.bool(true);
                w.u64(t);
            }
            None => w.bool(false),
        }
        w.u32(self.servers.len() as u32);
        for s in &self.servers {
            w.u32s(&[s.sid, s.sd, s.buf]);
        }
        w.u32(self.heap_next);
        for list in [&self.modules, &self.reboots] {
            w.u32(list.len() as u32);
            for m in list {
                w.bytes(m.as_bytes());
            }
        }
        for p in &self.pads {
            w.bool(p.open);
            w.u32(p.area);
            w.bool(p.xpad);
            w.u32(p.frame);
        }
        w.bool(self.pad_due);
        w.u64(self.cd_busy_until);
        w.u32(self.cd_next_lba);
        w.u64(self.cd_sectors);
        w.u32(self.files.len() as u32);
        for f in &self.files {
            match f {
                Some(f) => {
                    w.bool(true);
                    w.u32s(&[f.lba, f.size, f.pos]);
                }
                None => w.bool(false),
            }
        }
        w.u32(self.log.len() as u32);
        for l in &self.log {
            w.bytes(l.as_bytes());
        }
        w.u32(self.unknown.len() as u32);
        for (&(a, b), &n) in &self.unknown {
            w.u32s(&[a, b, n]);
        }
        w.u64(self.calls);
    }

    fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        if r.u32()? != IOP_HLE_STATE_VERSION {
            return Err("IOP HLE state version not supported".into());
        }
        let bad = || "iop hle: bad state".to_string();
        let text = |r: &mut Reader| -> Result<String, String> {
            Ok(String::from_utf8_lossy(&r.bytes()?).into_owned())
        };
        let mut h = IopHle::new();
        h.cycles = r.u64()?;
        r.bytes_into(&mut h.ram)?;
        h.rx = if r.bool()? {
            let f = r.u32s()?;
            if f.len() != 3 {
                return Err(bad());
            }
            Some(Rx {
                addr: f[0],
                start: f[1],
                words: f[2],
            })
        } else {
            None
        };
        h.tx = r.u32s()?.into();
        let n = r.u32()?;
        if n > 1 << 16 {
            return Err(bad());
        }
        for _ in 0..n {
            let d = r.u64()?;
            let s = r.u64()?;
            h.pending.push((d, s, Self::out_load(r)?));
        }
        h.seq = r.u64()?;
        h.ee_buf = r.u32()?;
        h.reboot_at = if r.bool()? { Some(r.u64()?) } else { None };
        let n = r.u32()?;
        if n > 1024 {
            return Err(bad());
        }
        for _ in 0..n {
            let f = r.u32s()?;
            if f.len() != 3 {
                return Err(bad());
            }
            h.servers.push(Server {
                sid: f[0],
                sd: f[1],
                buf: f[2],
            });
        }
        h.heap_next = r.u32()?;
        for which in 0..2 {
            let n = r.u32()?;
            if n > 1 << 16 {
                return Err(bad());
            }
            let mut v = Vec::new();
            for _ in 0..n {
                v.push(text(r)?);
            }
            if which == 0 {
                h.modules = v;
            } else {
                h.reboots = v;
            }
        }
        for p in h.pads.iter_mut() {
            p.open = r.bool()?;
            p.area = r.u32()?;
            p.xpad = r.bool()?;
            p.frame = r.u32()?;
        }
        h.pad_due = r.bool()?;
        h.cd_busy_until = r.u64()?;
        h.cd_next_lba = r.u32()?;
        h.cd_sectors = r.u64()?;
        let n = r.u32()?;
        if n > 1 << 16 {
            return Err(bad());
        }
        for _ in 0..n {
            h.files.push(if r.bool()? {
                let f = r.u32s()?;
                if f.len() != 3 {
                    return Err(bad());
                }
                Some(OpenFile {
                    lba: f[0],
                    size: f[1],
                    pos: f[2],
                })
            } else {
                None
            });
        }
        let n = r.u32()?;
        if n as usize > LOG_LINES {
            return Err(bad());
        }
        for _ in 0..n {
            h.log.push_back(text(r)?);
        }
        let n = r.u32()?;
        if n > 1 << 16 {
            return Err(bad());
        }
        for _ in 0..n {
            let f = r.u32s()?;
            if f.len() != 3 {
                return Err(bad());
            }
            h.unknown.insert((f[0], f[1]), f[2]);
        }
        h.calls = r.u64()?;
        h.trace = self.trace;
        *self = h;
        Ok(())
    }

    fn clone_box(&self) -> Box<dyn IopSide> {
        Box::new(self.clone())
    }

    fn report(&self) -> String {
        self.report_text()
    }
}
