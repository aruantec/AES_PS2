//! IOP HLE tests. The EE side is a tiny program that issues
//! `sceSifSetDma` with lists the test writes into memory, so packets
//! travel the real way: EE kernel -> DMAC channel 6 -> SIF1 FIFO -> IOP
//! HLE, and back through SIF0 -> DMAC channel 5 -> EE memory.

use super::*;
use crate::Ps2;
use crate::disc::Disc;
use crate::kernel::tests::{A0, A1, Asm, BASE, T0, elf, rd, temp_iso, wr};

const TRIG: u32 = 0x0025_0000;
const LIST: u32 = 0x0025_0100;
const PKT: u32 = 0x0025_1000;
const DATA: u32 = 0x0025_2000;
const EE_RX: u32 = 0x0026_0000;
const RECV: u32 = 0x0026_1000;
const READ_TO: u32 = 0x0028_0004;
const PAD_AREA: u32 = 0x0029_0000;

/// The EE side: waits for a count at TRIG, then sceSifSetDma(LIST, n).
fn client_elf() -> Vec<u8> {
    let mut m = Asm::new();
    let lp = m.here();
    m.li(T0, TRIG);
    m.lw(A1, T0, 0);
    m.br(4, A1, 0, lp);
    m.li(A0, LIST);
    m.sys(0x77);
    m.li(T0, TRIG);
    m.sw(0, T0, 0);
    m.br(4, 0, 0, lp);
    elf(&[(BASE, &m)], 0)
}

struct Rig {
    p: Ps2,
}

/// The client program on the RPC-level IOP (the boot default is the
/// built-in IOP kernel).
fn hle_machine() -> Ps2 {
    let mut p = Ps2::load_elf(&client_elf()).unwrap();
    crate::iopk::install_mode(&mut p, crate::iopk::IopMode::Hle);
    p
}

impl Rig {
    fn new(disc: Option<&std::path::Path>) -> Rig {
        let mut p = hle_machine();
        if let Some(d) = disc {
            p.insert_disc(Disc::open(d).unwrap());
        }
        p.run_frame();
        let mut r = Rig { p };
        // INIT_CMD: our receive buffer.
        r.send(&[16 + 4, 0, SIF_CMD_INIT_CMD, 0, EE_RX], None);
        r
    }

    fn put(&mut self, at: u32, bytes: &[u8]) {
        self.p.bus.ram[at as usize..at as usize + bytes.len()].copy_from_slice(bytes);
    }

    /// Sends a command packet (header + body words), with an optional
    /// data block (IOP destination, bytes) ahead of it, then runs two
    /// fields.
    fn send(&mut self, words: &[u32], data: Option<(u32, &[u8])>) {
        let mut n = 0;
        if let Some((dst, d)) = data {
            self.put(DATA, d);
            for (i, v) in [DATA, dst, d.len() as u32, 0].iter().enumerate() {
                wr(&mut self.p, LIST + 4 * i as u32, *v);
            }
            n += 1;
        }
        let b: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.put(PKT, &b);
        for (i, v) in [PKT, CMD_BUF, b.len() as u32, 4].iter().enumerate() {
            wr(&mut self.p, LIST + 16 * n + 4 * i as u32, *v);
        }
        wr(&mut self.p, TRIG, n + 1);
        self.p.run_frame();
        self.p.run_frame();
    }

    fn rx(&self, i: u32) -> u32 {
        rd(&self.p, EE_RX + 4 * i)
    }

    /// Binds `sid`: returns (server descriptor, server buffer).
    fn bind(&mut self, sid: u32) -> (u32, u32) {
        self.send(
            &[36, 0, SIF_CMD_RPC_BIND, 0, 7, 0x1234, 9, 0x00BE_EF00, sid],
            None,
        );
        assert_eq!(self.rx(2), SIF_CMD_RPC_END);
        assert_eq!(self.rx(7), 0x00BE_EF00, "client");
        assert_eq!(self.rx(8), SIF_CMD_RPC_BIND);
        assert_ne!(self.rx(9), 0, "server");
        (self.rx(9), self.rx(10))
    }

    /// Calls function `fno` of a bound server; reply goes to RECV.
    fn call(&mut self, (sd, buf): (u32, u32), fno: u32, send: &[u8], rsize: u32, run: bool) {
        let words = [
            56 | (send.len() as u32) << 8,
            buf,
            SIF_CMD_RPC_CALL,
            0,
            7,
            0x1234,
            9,
            0x00BE_EF00,
            fno,
            send.len() as u32,
            RECV,
            rsize,
            0,
            sd,
        ];
        if run {
            self.send(&words, Some((buf, send)));
        } else {
            let b: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            self.put(DATA, send);
            self.put(PKT, &b);
            let list = [
                DATA,
                buf,
                send.len() as u32,
                0,
                PKT,
                CMD_BUF,
                b.len() as u32,
                4,
            ];
            for (i, v) in list.iter().enumerate() {
                wr(&mut self.p, LIST + 4 * i as u32, *v);
            }
            wr(&mut self.p, TRIG, 2);
        }
    }
}

fn pattern(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i * 7 + i / 251) as u8).collect()
}

#[test]
fn rpc_bind_and_call_go_through_the_sif() {
    let mut r = Rig::new(None);
    let s = r.bind(SID_CD_INIT);
    r.call(s, 0, &0u32.to_le_bytes(), 16, true);
    assert_eq!(r.rx(2), SIF_CMD_RPC_END);
    assert_eq!(r.rx(8), SIF_CMD_RPC_CALL);
    assert_eq!(rd(&r.p, RECV), 1, "sceCdInit succeeded");
    // An unknown server binds too and answers zeros.
    let u = r.bind(0x1234_5678);
    r.put(RECV, &[0xAA; 16]);
    r.call(u, 3, &[1, 2, 3, 4], 16, true);
    assert_eq!(&r.p.bus.ram[RECV as usize..RECV as usize + 16], &[0; 16]);
    assert!(r.p.debug_report().contains("12345678:3 x1"));
}

#[test]
fn second_disc_ready_endpoint_returns_status() {
    let iso = temp_iso("ready2", &[("DATA.BIN", pattern(2048))]);
    for (disc, result) in [(None, 6), (Some(iso.path.as_path()), 2)] {
        let mut r = Rig::new(disc);
        let s = r.bind(0x8000_059c);
        r.call(s, 0, &0u32.to_le_bytes(), 4, true);
        assert_eq!(rd(&r.p, RECV), result);
    }
}

#[test]
fn rpc_init_option_1_answers_the_rpc_init_register() {
    let mut r = Rig::new(None);
    r.send(&[16, 0, SIF_CMD_INIT_CMD, 1], None);
    assert_eq!(r.rx(2), SIF_CMD_SET_SREG);
    assert_eq!((r.rx(4), r.rx(5)), (0, 1));
}

#[test]
fn cd_read_lands_in_ee_memory_after_the_drive_time() {
    let data = pattern(3 * 2048);
    let iso = temp_iso("cdread", &[("DATA.BIN", data.clone())]);
    let lba = iso.lbas[0].1;
    let mut r = Rig::new(Some(&iso.path));
    let s = r.bind(SID_CD_NCMD);
    r.put(READ_TO - 4, &[0xEE; 4]);
    r.put(READ_TO + 4096, &[0xEE; 4]);
    // sceCdRead(lba + 1, 2 sectors, unaligned buffer, 2048-byte mode).
    let mut send = Vec::new();
    for w in [lba + 1, 2, READ_TO, 0, 0, 0, 0] {
        send.extend_from_slice(&w.to_le_bytes());
    }
    r.call(s, 1, &send, 4, false);
    r.p.run_cycles(400_000);
    assert_ne!(
        r.p.bus.ram[READ_TO as usize..READ_TO as usize + 64],
        data[2048..2048 + 64],
        "the drive still seeks"
    );
    for _ in 0..3 {
        r.p.run_frame();
    }
    let got = &r.p.bus.ram[READ_TO as usize..READ_TO as usize + 4096];
    assert!(got == &data[2048..2048 + 4096], "sector data");
    assert_eq!(
        &r.p.bus.ram[READ_TO as usize - 4..READ_TO as usize],
        &[0xEE; 4]
    );
    assert_eq!(
        &r.p.bus.ram[READ_TO as usize + 4096..READ_TO as usize + 4100],
        &[0xEE; 4]
    );
    assert_eq!(rd(&r.p, RECV), 1);
    assert_eq!(r.rx(8), SIF_CMD_RPC_CALL);
}

#[test]
fn file_search_writes_the_file_entry() {
    let iso = temp_iso(
        "search",
        &[("A.BIN", vec![1; 3000]), ("B.BIN", vec![2; 10])],
    );
    let lba = iso.lbas[1].1;
    let mut r = Rig::new(Some(&iso.path));
    let s = r.bind(SID_CD_SEARCH);
    let dest = 0x0027_0000u32;
    let mut send = vec![0u8; 0x124];
    send[32..32 + 9].copy_from_slice(b"\\B.BIN;1\0");
    send[0x120..0x124].copy_from_slice(&dest.to_le_bytes());
    r.call(s, 0, &send, 4, true);
    assert_eq!(rd(&r.p, RECV), 1);
    assert_eq!(rd(&r.p, dest), lba);
    assert_eq!(rd(&r.p, dest + 4), 10);
    assert_eq!(
        &r.p.bus.ram[dest as usize + 8..dest as usize + 13],
        b"B.BIN"
    );
}

#[test]
fn iop_reset_drops_and_raises_the_boot_flags() {
    let mut r = Rig::new(None);
    let mut words = vec![16 + 8 + 80, 0, SIF_CMD_RESET_CMD, 0, 30, 0];
    let path = b"rom0:UDNL cdrom0:\\IOPRP243.IMG;1\0\0\0";
    for c in path.chunks(4) {
        let mut w = [0u8; 4];
        w[..c.len()].copy_from_slice(c);
        words.push(u32::from_le_bytes(w));
    }
    let b: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    r.put(PKT, &b);
    for (i, v) in [PKT, CMD_BUF, b.len() as u32, 4].iter().enumerate() {
        wr(&mut r.p, LIST + 4 * i as u32, *v);
    }
    wr(&mut r.p, TRIG, 1);
    r.p.run_cycles(100_000);
    assert_eq!(r.p.bus.sif.smflg & SIF_STAT_BOOTEND, 0, "rebooting");
    r.p.run_cycles(REBOOT_CYCLES * 8 + 100_000);
    let all = SIF_STAT_SIFINIT | SIF_STAT_CMDINIT | SIF_STAT_BOOTEND;
    assert_eq!(r.p.bus.sif.smflg & all, all);
    assert!(r.p.debug_report().contains("IOPRP243"));
}

#[test]
fn loadfile_records_modules_and_answers_its_version() {
    let mut r = Rig::new(None);
    let s = r.bind(SID_LOADFILE);
    // LF_F_GET_VERSION before any IOP reboot: the measured answer.
    r.call(s, 0xFF, &[], 4, true);
    assert_eq!(&r.p.bus.ram[RECV as usize..RECV as usize + 4], b"....");
    let mut a = vec![0u8; 512];
    let name = b"cdrom0:\\MODULES\\X.IRX";
    a[8..8 + name.len()].copy_from_slice(name);
    r.call(s, 0, &a, 8, true);
    assert!(rd(&r.p, RECV) as i32 > 0, "module id");
    assert_eq!(rd(&r.p, RECV + 4), 0, "resident");
    assert!(r.p.debug_report().contains("X.IRX"));
}

#[test]
fn module_version_is_dots_then_the_ioprp_digits() {
    let mut h = IopHle::new();
    assert_eq!(&h.module_version(), b"....");
    h.reboots
        .push("rom0:UDNL cdrom0:\\DRIVERS\\IOPRP221.IMG;1".into());
    assert_eq!(&h.module_version(), b"2210");
    h.reboots.push("rom0:UDNL cdrom0:\\ioprp300.img;1".into());
    assert_eq!(&h.module_version(), b"3000");
}

#[test]
fn pads_appear_in_the_libpad_area_every_vblank() {
    let mut r = Rig::new(None);
    let s = r.bind(0x8000_0100);
    let mut open = vec![0u8; 128];
    for (i, w) in [1u32, 0, 0, 1, PAD_AREA].iter().enumerate() {
        open[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    r.call(s, 1, &open, 128, true);
    assert_eq!(rd(&r.p, RECV + 12), 1, "open result");
    r.p.set_pad(0, crate::pad::BTN_CROSS, 0x80, 0x80, 0x80, 0x80);
    r.p.run_frame();
    r.p.run_frame();
    let b = |o: u32| r.p.bus.ram[(PAD_AREA + o) as usize];
    let newest = if rd(&r.p, PAD_AREA + 88) < rd(&r.p, PAD_AREA + 128 + 88) {
        128
    } else {
        0
    };
    assert_eq!(b(newest + 112), 6, "state STABLE");
    assert_eq!(b(newest + 113), 0, "reqState COMPLETE");
    assert_eq!(b(newest + 114), 0, "no documented currentTask value");
    assert_eq!(b(newest + 1), 0x41, "digital mode");
    let btn = u16::from_le_bytes([b(newest + 2), b(newest + 3)]);
    assert_eq!(
        !btn & crate::pad::BTN_CROSS,
        crate::pad::BTN_CROSS,
        "cross held (active low)"
    );
    // SET_MMODE analog + lock.
    let mut mm = vec![0u8; 128];
    for (i, w) in [6u32, 0, 0, 1, 3].iter().enumerate() {
        mm[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    r.call(s, 1, &mm, 128, true);
    r.p.run_frame();
    let newest = if rd(&r.p, PAD_AREA + 88) < rd(&r.p, PAD_AREA + 128 + 88) {
        128
    } else {
        0
    };
    assert_eq!(
        r.p.bus.ram[(PAD_AREA + newest + 1) as usize],
        0x73,
        "analog mode"
    );
}

#[test]
fn clock_starts_at_the_fixed_power_on_time_and_follows_emulated_time() {
    let mut h = IopHle::new();
    assert_eq!(h.clock(), [0, 0, 0, 0, 0, 1, 1, 1]);
    h.cycles = IOP_HZ * (86_400 * 31 + 3600 + 61);
    assert_eq!(h.clock(), [0, 1, 1, 1, 0, 1, 2, 1]);
}

#[test]
fn unaligned_edges_go_to_the_fixup_mailbox() {
    let mut h = IopHle::new();
    h.emit(Out {
        blocks: vec![(0x0010_0003, (0..40).collect())],
        packet: Some((0x0020_0000, vec![0; 16])),
    });
    let w: Vec<u32> = h.tx.iter().copied().collect();
    // 40 bytes from 0x100003: 13 head bytes (fix-up), one quadword body
    // at 0x100010 (cnt), 11 tail bytes at 0x100020 (fix-up); then the
    // mailbox block (16 + 2 x 32 bytes); then the packet (end + IRQ).
    assert_eq!(w[0], 1 | dmac::TAG_CNT << 28);
    assert_eq!(w[1], 0x0010_0010);
    assert_eq!(
        &w[4..8],
        &[0x100F_0E0D, 0x1413_1211, 0x1817_1615, 0x1C1B_1A19]
    );
    let mb = 8;
    assert_eq!(w[mb], 5 | dmac::TAG_CNT << 28);
    assert_eq!(w[mb + 1], K_PATCH);
    assert_eq!(w[mb + 4], 2, "two fix-ups");
    assert_eq!((w[mb + 8], w[mb + 9]), (0x0010_0003, 13));
    assert_eq!((w[mb + 16], w[mb + 17]), (0x0010_0020, 11));
    let last = w.len() - 8;
    assert_eq!(w[last], 1 | dmac::TAG_END << 28 | 1 << 31);
    assert_eq!(w[last + 1], 0x0020_0000);
}

#[test]
fn iop_hle_state_round_trips_and_refuses_garbage() {
    let mut r = Rig::new(None);
    let _ = r.bind(SID_CD_INIT);
    let s = r.p.save_state();
    let mut q = hle_machine();
    q.load_state(&s).unwrap();
    assert!(q.save_state() == s);
    let mut h = IopHle::new();
    let mut w = Writer::new();
    h.save(&mut w);
    assert!(h.load(&mut Reader::new(&w.buf[..100])).is_err());
}

#[test]
fn fileio_request_preserves_legacy_pointers_and_separates_extended_payloads() {
    let path = b"cdrom0:\\DATA.BIN\0";
    let mut open = Reply::words(&[10, 0x1ff_0010, 4, 1, 0x1ff_0400]).data;
    open.extend_from_slice(path);
    let (c, data) = fileio_request(0, &open);
    assert_eq!(c.unwrap().sema, 10);
    assert_eq!(&data[4..], path);
    let mut boot = Reply::words(&[5, 0x1ff_0020, 4, 1, 0x4060_0000]).data;
    boot.extend_from_slice(b"rom0:ROMVER\0");
    assert_eq!(fileio_request(0, &boot).0.unwrap().sema, 5);
    let read = Reply::words(&[10, 0x1ff_0010, 4, 3, 0x400000, 65536, 0xdead_beef]).data;
    let (c, data) = fileio_request(2, &read);
    assert_eq!(c.unwrap().addr, 0x1ff_0010);
    assert_eq!(data, &read[12..24]);
    let short = Reply::words(&[3, 0x400000, 4, 0x300000]).data;
    let (c, data) = fileio_request(2, &short);
    assert!(c.is_none());
    assert_eq!(data, short);
    // iomanX-style numbers (devctl = 23): the same completion header,
    // the call's own arguments after it.
    let mut dev = Reply::words(&[17, 0x7ff_da0, 4, u32::from_le_bytes(*b"hdd0")]).data;
    dev.extend_from_slice(b":\0");
    let (c, data) = fileio_request(23, &dev);
    let c = c.unwrap();
    assert_eq!((c.sema, c.addr), (17, 0x7ff_da0));
    assert_eq!(data, &b"hdd0:\0"[..]);
    // getstat (Shinobido) and every other call the same way: a caller whose
    // call we do not know still waits for the completion.
    for fno in [5u32, 6, 9, 12, 17, 24, 26] {
        let (c, data) = fileio_request(fno, &dev);
        assert_eq!(c.map(|c| c.sema), Some(17), "fno {fno}");
        assert_eq!(data, &dev[12..]);
    }
    // Their short forms keep the payload: a path, a descriptor and a
    // buffer, a write with its inline bytes.
    let mut stat = Reply::words(&[0x1ff_0400]).data;
    stat.extend_from_slice(path);
    let write = Reply::words(&[1, 0x30_0000, 4, 0, 0, 0, 0, 0]).data;
    for (fno, data) in [(6, &path[..]), (12, &stat), (11, &Reply::words(&[3, 0x30_0000]).data), (3, &write)] {
        let (c, rest) = fileio_request(fno, data);
        assert!(c.is_none(), "fno {fno}");
        assert_eq!(rest, data);
    }
    for n in 0..=20 {
        assert!(fileio_request(0, &open[..n]).0.is_none());
    }
}

#[test]
fn library_init_calls_get_their_neutral_answers() {
    let mut r = Rig::new(None);
    // mcserv init: result 0 (libmc.h: "0 = successful"), the rest zeros.
    let mc = r.bind(SID_MC);
    r.put(RECV, &[0xAA; 12]);
    r.call(mc, 0xFE, &[0; 48], 12, true);
    assert_eq!([rd(&r.p, RECV), rd(&r.p, RECV + 4), rd(&r.p, RECV + 8)], [0, 0, 0]);
    // Other mcserv calls: no memory card.
    r.call(mc, 1, &[0; 48], 4, true);
    assert_eq!(rd(&r.p, RECV) as i32, MC_NO_CARD);
    // Before an IOP reboot FILEIO returns the same version as LOADFILE.
    let fio = r.bind(SID_FILEIO);
    r.put(RECV, &[0xAA; 8]);
    r.call(fio, 0xFF, &0x0010_0000u32.to_le_bytes(), 4, true);
    assert_eq!(rd(&r.p, RECV), u32::from_le_bytes(*b"...."));
    // xpadman GET_BTNMASK: every button pressure-sensitive.
    let pad = r.bind(0x8000_0100);
    let mut q = vec![0u8; 128];
    q[..4].copy_from_slice(&9u32.to_le_bytes());
    r.call(pad, 1, &q, 128, true);
    assert_eq!(rd(&r.p, RECV + 12), 0x3FFFF);
}
