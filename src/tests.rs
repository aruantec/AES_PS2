//! Machine-level tests: INTC, DMAC, timers, VIF, GIF arbitration, SIF,
//! the COP2 wiring, video timing, savestates and determinism.

use aruanps2_ee::EeBus;
use aruanps2_iop::IopBus;
use aruanps2_vu::Vu;

use crate::bus::*;
use crate::dmac::*;
use crate::gs::{self, FOGCOL, Gs, SIGNAL};
use crate::intc::*;
use crate::iop_bus::*;
use crate::machine::gif::*;
use crate::machine::*;
use crate::pad::Pad;
use crate::sif::*;
use crate::timer::*;
use crate::vif::*;

// ---- helpers -------------------------------------------------------------

const NOPU: u32 = 0x0000_02FF;
const NOPL: u32 = 0x8000_033C;
const E_BIT: u32 = 1 << 30;

fn spr() -> Vec<u8> {
    vec![0u8; 16 * 1024]
}

fn put_qw(ram: &mut [u8], a: u32, q: [u32; 4]) {
    for (i, w) in q.iter().enumerate() {
        let o = a as usize + i * 4;
        ram[o..o + 4].copy_from_slice(&w.to_le_bytes());
    }
}

fn get_qw(b: &[u8], a: u32) -> [u32; 4] {
    std::array::from_fn(|i| {
        let o = a as usize + i * 4;
        u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
    })
}

/// A DMAtag quadword (upper half `hi`).
fn tag(id: u32, qwc: u32, addr: u32, irq: bool, hi: [u32; 2]) -> [u32; 4] {
    [qwc | id << 28 | (irq as u32) << 31, addr, hi[0], hi[1]]
}

fn data(n: u32) -> [u32; 4] {
    [n, n + 1, n + 2, n + 3]
}

fn dma_bus() -> Bus {
    let mut b = Bus::new();
    b.dmac.write(D_CTRL, CTRL_DMAE);
    b
}

fn start(b: &mut Bus, c: usize, chcr: u32) {
    b.dmac.write(CH_BASE[c] + CHCR, chcr | CHCR_STR);
}

fn run_dma(b: &mut Bus, s: &mut [u8]) -> u64 {
    b.dma_run(s, 10_000)
}

#[test]
fn ee_iteration_deadline_boundaries() {
    let mut p=Ps2::new();
    let now=p.ee.cycles;
    for distance in [32,52,53,54] {
        assert_eq!(p.test_ee_deadline(now,now+distance),now+distance);
        let fits=p.test_ee_deadline(now,now+distance).saturating_sub(now)>=53;
        assert_eq!(fits,distance>=53,"distance={distance}");
    }

    // A running VIF1 producer makes the real scheduler cap its EE interval
    // at one FIFO, which is 16 QW * 2 EE cycles per bus clock = 32 cycles.
    p.bus.dmac.write(D_CTRL,CTRL_DMAE);
    p.bus.dmac.write(CH_BASE[CH_VIF1]+MADR,0x2000);
    p.bus.dmac.write(CH_BASE[CH_VIF1]+QWC,64);
    start(&mut p.bus,CH_VIF1,CHCR_DIR);
    assert_eq!(p.test_ee_deadline(now,now+1024),now+32);
    assert!(p.test_ee_deadline(now,now+1024).saturating_sub(now)<53);
}

fn gif_tag(nloop: u32, eop: bool, flg: u32, nreg: u32, regs: u64) -> [u32; 4] {
    let lo = nloop as u64 | (eop as u64) << 15 | (flg as u64) << 58 | (nreg as u64 & 15) << 60;
    [
        lo as u32,
        (lo >> 32) as u32,
        regs as u32,
        (regs >> 32) as u32,
    ]
}

fn ad(reg: u8, v: u64) -> [u32; 4] {
    [v as u32, (v >> 32) as u32, reg as u32, 0]
}

/// One-register A+D packet.
fn ad_packet(reg: u8, v: u64) -> Vec<[u32; 4]> {
    vec![gif_tag(1, true, 0, 1, 0xE), ad(reg, v)]
}

fn fogcol_writes(g: &Gs) -> Vec<u64> {
    g.recent
        .iter()
        .filter(|(r, _)| *r == FOGCOL)
        .map(|&(_, d)| d)
        .collect()
}

fn vu1_with_end_program() -> Vu {
    let mut vu = Vu::new(1);
    for (i, (u, l)) in [(NOPU | E_BIT, NOPL), (NOPU, NOPL)].iter().enumerate() {
        vu.micro[i * 8..i * 8 + 4].copy_from_slice(&l.to_le_bytes());
        vu.micro[i * 8 + 4..i * 8 + 8].copy_from_slice(&u.to_le_bytes());
    }
    vu
}

struct VifRig {
    vif: Vif,
    vu: Vu,
    p2: Qw,
    p12_busy: bool,
    gif_busy: bool,
    p3_image: bool,
}

impl VifRig {
    fn new(unit: u8) -> Self {
        VifRig {
            vif: Vif::new(unit),
            vu: if unit == 0 { Vu::new(0) } else { Vu::new(1) },
            p2: Default::default(),
            p12_busy: false,
            gif_busy: false,
            p3_image: false,
        }
    }

    fn feed(&mut self, words: &[u32]) -> bool {
        self.vif.fifo.push_slice(words);
        self.run()
    }

    fn run(&mut self) -> bool {
        let unit = self.vif.unit;
        let mut env = VifEnv {
            vu: &mut self.vu,
            path2: if unit == 1 { Some(&mut self.p2) } else { None },
            path2_cap: PATH2_QUEUE_QW,
            p12_busy: self.p12_busy,
            gif_busy: self.gif_busy,
            p3_image: self.p3_image,
            micro_written: None,
        };
        self.vif.run(&mut env)
    }

    fn qw(&self, a: u32) -> [u32; 4] {
        get_qw(&self.vu.data, a * 16)
    }
}

fn vcode(cmd: u32, num: u32, imm: u32) -> u32 {
    cmd << 24 | num << 16 | imm
}

// ---- EE assembler ----------------------------------------------------------

struct Asm {
    code: Vec<u32>,
}

const T0: u32 = 8;
const T1: u32 = 9;
const S0: u32 = 16;
const S1: u32 = 17;
const S2: u32 = 18;
const T8: u32 = 24;
const T9: u32 = 25;

impl Asm {
    fn new() -> Self {
        Asm { code: Vec::new() }
    }
    fn i(&mut self, op: u32, rs: u32, rt: u32, imm: i32) {
        self.code
            .push(op << 26 | rs << 21 | rt << 16 | (imm as u32 & 0xFFFF));
    }
    fn li(&mut self, rt: u32, v: u32) {
        self.i(0x0F, 0, rt, (v >> 16) as i32);
        self.i(0x0D, rt, rt, (v & 0xFFFF) as i32);
    }
    fn sw(&mut self, rt: u32, base: u32, off: i32) {
        self.i(0x2B, base, rt, off);
    }
    fn lw(&mut self, rt: u32, base: u32, off: i32) {
        self.i(0x23, base, rt, off);
    }
    fn addiu(&mut self, rt: u32, rs: u32, imm: i32) {
        self.i(0x09, rs, rt, imm);
    }
    fn andi(&mut self, rt: u32, rs: u32, imm: i32) {
        self.i(0x0C, rs, rt, imm);
    }
    fn here(&self) -> usize {
        self.code.len()
    }
    /// Branch to instruction index `to` (BEQ op 4 / BNE op 5) + delay
    /// slot NOP.
    fn br(&mut self, op: u32, rs: u32, rt: u32, to: usize) {
        let off = to as i32 - (self.here() as i32 + 1);
        self.i(op, rs, rt, off);
        self.code.push(0);
    }
    fn load(&self, ram: &mut [u8], at: u32) {
        for (k, w) in self.code.iter().enumerate() {
            let o = at as usize + 4 * k;
            ram[o..o + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
}

const PROG: u32 = 0x0010_0000;
const PACKET: u32 = 0x0020_0000;
const SPRITE_RGBA: u32 = 0x0020_4080;

/// GIF packet: frame / scissor / test setup and a 32 x 32 sprite at
/// (100, 50). Returns (quadwords, address of the RGBAQ data word).
fn sprite_packet() -> (Vec<[u32; 4]>, u32) {
    let xyz = |x: u64, y: u64| (x * 16) | (y * 16) << 16;
    let regs: Vec<(u8, u64)> = vec![
        (gs::FRAME_1, 10 << 16),
        (gs::SCISSOR_1, 639 << 16 | 447 << 48),
        (gs::TEST_1, (1 << 16) | (1 << 17)),
        (gs::ZBUF_1, 0x100 | 1 << 32),
        (gs::XYOFFSET_1, 0),
        (gs::PRIM, gs::PRIM_SPRITE as u64),
        (
            gs::RGBAQ,
            0x8000_0000 | (0x80 << 16 | 0x40 << 8 | 0x20) as u64,
        ),
        (gs::XYZ2, xyz(100, 50)),
        (gs::XYZ2, xyz(132, 82)),
    ];
    let mut q = vec![gif_tag(regs.len() as u32, true, 0, 1, 0xE)];
    let mut color_at = 0;
    for (i, &(r, v)) in regs.iter().enumerate() {
        if r == gs::RGBAQ {
            color_at = PACKET + 16 * (i as u32 + 1);
        }
        q.push(ad(r, v));
    }
    (q, color_at)
}

/// Loads the sprite packet and an EE program that sets up the display,
/// then on every VBON redraws the sprite through GIF DMA (PATH3);
/// `count_colour` makes the red channel count up every frame.
fn sprite_machine(count_colour: bool) -> Ps2 {
    let mut p = Ps2::new();
    let (pk, color_at) = sprite_packet();
    for (i, q) in pk.iter().enumerate() {
        put_qw(&mut p.bus.ram, PACKET + 16 * i as u32, *q);
    }
    let mut a = Asm::new();
    a.li(T9, 0xB000_A000); // GIF DMA channel
    a.li(T8, 0xB000_F000); // INTC
    a.li(S1, 0x8000_0000 | color_at);
    a.li(S2, PACKET);
    a.li(S0, 0x8080_4020);
    a.li(T1, 0xB200_0000); // GS privileged registers
    a.li(T0, 0xFF25);
    a.sw(T0, T1, 0x00); // PMODE: EN1, CRTMD 1, MMOD, ALP 0xFF
    a.li(T0, 10 << 9);
    a.sw(T0, T1, 0x70); // DISPFB1: FBW 10
    a.li(T0, 3 << 23);
    a.sw(T0, T1, 0x80); // DISPLAY1 low: MAGH 3
    a.li(T0, 2559 | 447 << 12);
    a.sw(T0, T1, 0x84); // DISPLAY1 high: DW 2559, DH 447
    a.li(T0, 0xB000_E000);
    a.addiu(T1, 0, 1);
    a.sw(T1, T0, 0); // D_CTRL.DMAE
    let lp = a.here();
    a.lw(T0, T8, 0);
    a.andi(T0, T0, 1 << INT_VBON);
    a.br(4, T0, 0, lp); // wait for VBON
    a.sw(T0, T8, 0); // acknowledge
    if count_colour {
        a.addiu(S0, S0, 1);
    }
    a.sw(S0, S1, 0);
    a.sw(S2, T9, 0x10); // MADR
    a.addiu(T1, 0, pk.len() as i32);
    a.sw(T1, T9, 0x20); // QWC
    a.addiu(T1, 0, 0x101);
    a.sw(T1, T9, 0x00); // CHCR: from memory, normal, STR
    a.br(4, 0, 0, lp);
    a.load(&mut p.bus.ram, PROG);
    p.ee.jump(0x8000_0000 | PROG);
    p
}

// ---- INTC ----------------------------------------------------------------

#[test]
fn intc_stat_writes_clear_and_mask_writes_toggle() {
    let mut i = Intc::new();
    i.raise(INT_VBON);
    i.raise(INT_TIM0);
    assert_eq!(i.read(I_STAT), 1 << 2 | 1 << 9);
    assert!(!i.int0());
    i.write(I_MASK, 1 << 9);
    assert!(i.int0());
    i.write(I_MASK, 1 << 9 | 1 << 2);
    assert_eq!(i.read(I_MASK), 1 << 2);
    i.write(I_STAT, 1 << 2);
    assert_eq!(i.read(I_STAT), 1 << 9);
    assert!(!i.int0());
    i.write(I_STAT, 0);
    assert_eq!(i.read(I_STAT), 1 << 9);
    i.write(I_MASK, 0xFFFF_FFFF);
    assert_eq!(i.read(I_MASK), LINES_MASK & !(1 << 2));
}

#[test]
fn ee_sees_int0_and_int1() {
    let mut b = Bus::new();
    assert_eq!(b.interrupts(), (false, false));
    b.intc.raise(INT_GS);
    b.intc.write(I_MASK, 1);
    assert_eq!(b.interrupts(), (true, false));
    b.dmac.stat = 1 << CH_GIF;
    assert!(!b.dmac.int1());
    b.dmac.write(D_STAT, 1 << (16 + CH_GIF));
    assert_eq!(b.interrupts(), (true, true));
}

// ---- DMAC registers --------------------------------------------------------

#[test]
fn d_stat_clears_status_and_toggles_masks() {
    let mut d = Dmac::new();
    d.stat = 0b11 | STAT_SIS | STAT_MEIS;
    d.write(D_STAT, 1 | 1 << 16 | STAT_SIS);
    assert_eq!(d.stat & STAT_CIS, 0b10);
    assert_eq!(d.stat & STAT_SIS, 0);
    assert_ne!(d.stat & STAT_MEIS, 0);
    assert_ne!(d.stat & (1 << 16), 0);
    d.write(D_STAT, 1 << 16 | STAT_MEIM);
    assert_eq!(d.stat & (1 << 16), 0);
    assert!(d.int1(), "MEIS with MEIM");
    d.write(D_STAT, STAT_MEIS);
    assert!(!d.int1());
    d.stat |= STAT_BEIS;
    assert!(d.int1(), "BEIS has no mask");
}

#[test]
fn cpcond0_needs_every_selected_channel_done() {
    let mut d = Dmac::new();
    assert!(d.cpcond0(), "no channel selected");
    d.write(D_PCR, 0b101);
    d.stat = 0b001;
    assert!(!d.cpcond0());
    d.stat = 0b101;
    assert!(d.cpcond0());
    let mut b = Bus::new();
    b.dmac = d;
    assert!(b.cpcond0());
}

#[test]
fn channel_registers_read_back_masked() {
    let mut d = Dmac::new();
    let base = CH_BASE[CH_SPR_TO];
    d.write(base + MADR, 0x8000_1234);
    d.write(base + QWC, 0x1_2345);
    d.write(base + TADR, 0x0000_5678);
    d.write(base + SADR, 0xFFFF);
    d.write(base + ASR0, 0x123F);
    assert_eq!(d.read(base + MADR), 0x0000_1230);
    assert_eq!(d.read(base + QWC), 0x2345);
    assert_eq!(d.read(base + TADR), 0x5670);
    assert_eq!(d.read(base + SADR), 0x3FF0);
    assert_eq!(d.read(base + ASR0), 0x1230);
    assert_eq!(channel_of(0x1000_C400), Some(CH_SIF1));
    assert_eq!(channel_of(0x1000_E000), None);
    assert_eq!(d.read(D_ENABLER), 0x1201);
    d.write(D_ENABLEW, ENABLE_CPND);
    assert_eq!(d.read(D_ENABLER), ENABLE_CPND);
}

#[test]
fn video_setup_reports_completion_after_command() {
    let mut b = dma_bus();
    b.write16(0x1A00_0006, 3);
    assert_eq!(b.read16(0x1A00_0006) & 4, 4);
}

/// DMA with the IPU's conversion time passing between `step`-slot calls.
fn run_ipu_dma(b: &mut Bus, s: &mut [u8], step: u64) -> u64 {
    let mut moved = 0;
    loop {
        let n = b.dma_run(s, step);
        moved += n;
        if n == 0 {
            if !b.ipu.converting() {
                return moved;
            }
            b.ipu_tick(crate::ipu::CSC_MB_BUSCLK);
            let n = b.dma_run(s, step);
            if n == 0 {
                return moved;
            }
            moved += n;
        }
    }
}

/// Final Fantasy X restarts CSC into the strip its PATH3 upload has just
/// begun to read; conversion must not outrun the upload.
#[test]
fn ipu_csc_takes_time_per_macroblock() {
    let mut b = dma_bus();
    let mut s = spr();
    b.write32(IPU_CMD, 0x7000_0002);
    for (c, a, n) in [(CH_IPU_TO, 0x1000, 48), (CH_IPU_FROM, 0x2000, 128)] {
        b.dmac.write(CH_BASE[c] + MADR, a);
        b.dmac.write(CH_BASE[c] + QWC, n);
        start(&mut b, c, 0);
    }
    run_dma(&mut b, &mut s);
    b.ipu_tick(crate::ipu::CSC_MB_BUSCLK - 1);
    run_dma(&mut b, &mut s);
    assert_eq!(b.dmac.ch[CH_IPU_FROM].madr, 0x2000);
    b.ipu_tick(1);
    run_dma(&mut b, &mut s);
    assert_eq!(b.dmac.ch[CH_IPU_FROM].madr, 0x2400);
    assert_ne!(b.read32(IPU_CMD + 16) >> 31, 0);
    b.ipu_tick(crate::ipu::CSC_MB_BUSCLK);
    run_dma(&mut b, &mut s);
    assert!(!b.dmac.ch[CH_IPU_FROM].running());
    assert_eq!(b.read32(IPU_CMD + 16) >> 31, 0);
}

#[test]
fn ipu_csc_runs_both_dma_channels_and_raises_irq() {
    let mut b = dma_bus();
    let mut s = spr();
    b.ram[0x1000..0x1100].fill(235);
    b.ram[0x1100..0x1180].fill(128);
    b.write32(IPU_CMD, 0x7000_0001);
    assert_ne!(b.read32(IPU_CMD + 16) >> 31, 0);
    for (c, a, n) in [(CH_IPU_TO, 0x1000, 24), (CH_IPU_FROM, 0x2000, 64)] {
        b.dmac.write(CH_BASE[c] + MADR, a);
        b.dmac.write(CH_BASE[c] + QWC, n);
        start(&mut b, c, 0);
    }
    assert_eq!(run_ipu_dma(&mut b, &mut s, 10_000), 88);
    assert!(b.ram[0x2000..0x2400].chunks_exact(4).all(|p| p == [255, 255, 255, 128]));
    assert_ne!(b.intc.stat & (1 << INT_IPU), 0);
    assert_eq!(b.read32(IPU_CMD + 16) >> 31, 0);
}

/// The IPU's output moves to RAM in bulk while the decoder has nothing to
/// do with it (more than 8 quadwords waiting). Moving one quadword per DMA
/// call must leave the same memory, channel registers, interrupts and
/// decoder state, also when the channel stops with output left over.
#[test]
fn ipu_output_in_bulk_matches_single_quadwords() {
    let run = |single: bool| {
        let mut b = dma_bus();
        let mut s = spr();
        for (i, x) in b.ram[0x1000..0x1300].iter_mut().enumerate() {
            *x = (i * 7 % 251) as u8;
        }
        // CSC of two macroblocks: 2 x 24 quadwords in, 2 x 64 out.
        b.write32(IPU_CMD, 0x7000_0002);
        for (c, a, n) in [(CH_IPU_TO, 0x1000, 48), (CH_IPU_FROM, 0x2000, 100)] {
            b.dmac.write(CH_BASE[c] + MADR, a);
            b.dmac.write(CH_BASE[c] + QWC, n);
            start(&mut b, c, 0);
        }
        let moved = run_ipu_dma(&mut b, &mut s, if single { 1 } else { 10_000 });
        let ch = &b.dmac.ch[CH_IPU_FROM];
        let regs = (ch.chcr, ch.madr, ch.qwc, b.dmac.stat, b.intc.stat);
        let ctrl = b.read32(IPU_CMD + 16);
        (moved, regs, ctrl, b.ram[0x2000..0x2800].to_vec())
    };
    let bulk = run(false);
    assert_eq!(bulk.0, 148);
    assert_eq!(bulk.2 >> 4 & 15, 8, "28 quadwords stay in the IPU, its FIFO shows 8");
    // The bitstream does not wait for the slots, so only the bulk run counts
    // every quadword.
    let single = run(true);
    assert_eq!((bulk.1, bulk.2, bulk.3), (single.1, single.2, single.3));
}

#[test]
fn ipu_intra_macroblock_survives_mid_decode_snapshot() {
    let mut p = Ps2::new();
    p.bus.write32(IPU_CMD, 0x2c01_0000);
    let state = p.save_state();
    p.bus.write32(IPU_CMD + 16, 1 << 30);
    p.load_state(&state).unwrap();
    // Four Y blocks (DC size zero + EOB) then two chroma blocks.
    let bits = 0b10010_10010_10010_10010_0010_0010u32;
    p.bus.write128(IPU_IN_FIFO, (bits << 4).swap_bytes() as u128);
    for _ in 0..48 {
        assert_eq!(p.bus.read128(IPU_OUT_FIFO), 0x0080_0080_0080_0080_0080_0080_0080_0080);
    }
    assert_eq!(p.bus.read32(IPU_CMD + 16) & 0x8000_ff00, 0xbf00);
}

fn ipu_fifo_bits(bits: u64, n: u32) -> u128 {
    ipu_fifo_bits_at(bits, n, 0)
}

fn ipu_fifo_bits_at(bits: u64, n: u32, start: u32) -> u128 {
    let mut q = 0u128;
    for i in 0..n {
        let bit = ((bits >> (n - 1 - i)) & 1) as u128;
        let pos = start + i;
        q |= bit << (8 * (pos / 8) + (7 - pos % 8));
    }
    q
}

#[test]
fn ipu_bdec_raw16_packs_the_first_sample_in_the_low_halfword() {
    let mut p = Ps2::new();
    // Intra BDEC, Q=8, DC reset. Y0 is DC 128 plus a +1 AC so the first
    // row is not uniform; the other blocks are DC 128 + EOB.
    p.bus.write32(IPU_CMD, 0x2c08_0000);
    // Y0: luma DC size 0 (100), AC run 0 / +1 (110), EOB (10).
    // Y1-Y3: 10010. Cb/Cr: 0010.
    let bits = 0b10011010_10010_10010_10010_0010_0010u64;
    p.bus.write128(IPU_IN_FIFO, ipu_fifo_bits(bits, 31));
    let q0 = p.bus.read128(IPU_OUT_FIFO);
    assert_eq!(q0 as u16, 131, "sample 0 sits in the low halfword");
    assert_eq!((q0 >> 112) as u16, 125, "sample 7 sits in the high halfword");
    let q1 = p.bus.read128(IPU_OUT_FIFO);
    assert_eq!(q1 as u16, 0x0080, "right-hand 8x8 stays at DC 128");
    assert_eq!((q1 >> 112) as u16, 0x0080);
}

#[test]
fn ipu_csc_rgb32_keeps_a_dark_pixel_beside_white() {
    let mut b = dma_bus();
    let mut s = spr();
    b.ram[0x1000..0x1100].fill(235);
    b.ram[0x1000] = 16;
    b.ram[0x1100..0x1180].fill(128);
    b.write32(IPU_CMD, 0x7000_0001);
    for (c, a, n) in [(CH_IPU_TO, 0x1000, 24), (CH_IPU_FROM, 0x2000, 64)] {
        b.dmac.write(CH_BASE[c] + MADR, a);
        b.dmac.write(CH_BASE[c] + QWC, n);
        start(&mut b, c, 0);
    }
    assert_eq!(run_ipu_dma(&mut b, &mut s, 10_000), 88);
    assert_eq!(&b.ram[0x2000..0x2004], &[0, 0, 0, 128]);
    assert_eq!(&b.ram[0x2004..0x2008], &[255, 255, 255, 128]);
}

#[test]
fn ipu_fdec_crosses_a_quadword_and_waits_for_data() {
    let mut b = dma_bus();
    b.write32(IPU_CMD, 120);
    b.write128(IPU_IN_FIFO, 0x12 << 120);
    b.write32(IPU_CMD, 0x4000_0000);
    assert_eq!(b.read32(IPU_CMD + 4), 1 << 31);
    b.write128(IPU_IN_FIFO, 0x78_56_34);
    assert_eq!(b.read32(IPU_CMD), 0x1234_5678);
    assert_eq!(b.read32(IPU_CMD + 32) & 127, 120);
}

/// A stalled intra macroblock must publish how far the decoder got.
/// Dragon Quest VIII's movie player refills toIPU only when IPU_BP shows
/// fewer than 32 bits left; leaving BP at the committed cursor deadlocks
/// FDEC with a partial FIFO.
#[test]
fn ipu_stalled_macroblock_advances_the_live_bit_pointer() {
    let mut p = Ps2::new();
    // Intra FDEC, Q=1. The 28-bit block is four luma DC0+EOB codes and
    // two chroma DC0 codes. BCLR 110 leaves 18 bits in the first quadword.
    let bits = 0b10010_10010_10010_10010_0010_0010u64;
    p.bus.write32(IPU_CMD, 110);
    p.bus.write128(IPU_IN_FIFO, ipu_fifo_bits_at(bits >> 10, 18, 110));
    p.bus.write32(IPU_CMD, 0x2c01_0000);
    assert_ne!(p.bus.read32(IPU_CMD + 16) >> 31, 0, "FDEC still busy");
    // The 18 bits finish Y0-Y2 and Y3's DC. Live BP wraps to the next
    // quadword; the committed cursor would still show bit 110.
    let bp = p.bus.read32(IPU_CMD + 32);
    let left = (((bp >> 8) & 0xff) + ((bp >> 16) & 3)) * 128 - (bp & 127);
    assert!(left < 18, "live remaining bits dropped below the stall size");
    // Remaining 10 bits of the block, then padding for the FDEC peek.
    p.bus.write128(IPU_IN_FIFO, ipu_fifo_bits(bits & 0x3ff, 10));
    for _ in 0..48 {
        assert_eq!(p.bus.read128(IPU_OUT_FIFO), 0x0080_0080_0080_0080_0080_0080_0080_0080);
    }
    assert_eq!(p.bus.read32(IPU_CMD + 16) >> 31, 0);
}

/// A command can end with fewer than 32 bits left in the IPU (the
/// bitstream DMA stopped). IPU_TOP is then BUSY but still shows the bits
/// it has, left-aligned. Contra's movie player tests TOP for a start code
/// after each macroblock without waiting for BUSY: all-zero data there
/// read as the end of the slice, the player dropped the rest of it, and
/// the picture kept a broken band (mostly the top macroblock row).
#[test]
fn ipu_top_shows_the_bits_left_when_the_input_runs_dry() {
    let mut b = dma_bus();
    b.write32(IPU_CMD, 0);
    let mut stream = [0u8; 16];
    stream[12..].copy_from_slice(&[0xC0, 0x12, 0x34, 0x56]);
    b.write128(IPU_IN_FIFO, u128::from_le_bytes(stream));
    b.write32(IPU_CMD, 0x4000_003F);
    // VDEC macroblock_address_increment 33 bits on: code '1' at bit 96.
    b.write32(IPU_CMD, 0x3000_0021);
    assert_eq!(b.read32(IPU_CMD + 16) >> 31, 0);
    assert_eq!(b.read32(IPU_CMD), 0x0001_0001);
    assert_eq!(b.read32(IPU_CMD + 0x30), 0x8024_68AC, "bits 97..127");
    assert_eq!(b.read32(IPU_CMD + 0x34), 1 << 31);
    b.write128(IPU_IN_FIFO, 0x80);
    assert_eq!(b.read32(IPU_CMD + 0x30), 0x8024_68AD);
    assert_eq!(b.read32(IPU_CMD + 0x34), 0);
}

/// A movie player starts the bitstream and takes the first start code from
/// IPU_CMD without waiting: whatever else is on the bus, the bits are there.
#[test]
fn ipu_has_its_first_bits_before_a_running_upload_goes_on() {
    let mut b = dma_bus();
    let mut s = spr();
    b.ram[0x4000..0x4004].copy_from_slice(&[0, 0, 1, 0xb3]);
    for (c, a) in [(CH_GIF, 0x8000), (CH_IPU_TO, 0x4000)] {
        b.write32(IPU_CMD, 0);
        b.dmac.write(CH_BASE[c] + MADR, a);
        b.dmac.write(CH_BASE[c] + QWC, 64);
        start(&mut b, c, 0);
    }
    b.dma_run(&mut s, 1);
    assert_eq!(b.read32(IPU_CMD), 0x1b3);
}

/// The DMAC reads memory while the EE's stores stay in its cache: a chain
/// built over the running one does not reach it.
#[test]
fn a_started_chain_is_the_one_in_memory_at_the_start() {
    let mark = |v: u32| [vcode(CMD_MARK, 0, v), 0, 0, 0];
    let mut s = spr();
    let mut b = dma_bus();
    let list = |b: &mut Bus, v: u32| {
        put_qw(&mut b.ram, 0x1000, [TAG_NEXT << 28 | 1, 0x1100, 0, 0]);
        put_qw(&mut b.ram, 0x1010, mark(v));
        put_qw(&mut b.ram, 0x1100, [TAG_END << 28 | 1, 0, 0, 0]);
        put_qw(&mut b.ram, 0x1110, mark(v + 1));
    };
    list(&mut b, 1);
    b.write32(CH_BASE[CH_VIF0] + TADR, 0x1000);
    b.write32(CH_BASE[CH_VIF0] + CHCR, MOD_CHAIN << 2 | CHCR_DIR | CHCR_STR);
    b.ram[0x1000..0x1200].fill(0xff);
    run_dma(&mut b, &mut s);
    assert!(!b.dmac.ch[CH_VIF0].running());
    crate::machine::vif_run(&mut b, 0);
    assert_eq!(b.vif0.mark, 2);
    // A new start takes what is there then, and nothing is left over.
    list(&mut b, 5);
    b.write32(CH_BASE[CH_VIF0] + TADR, 0x1000);
    b.write32(CH_BASE[CH_VIF0] + CHCR, MOD_CHAIN << 2 | CHCR_DIR | CHCR_STR);
    run_dma(&mut b, &mut s);
    crate::machine::vif_run(&mut b, 0);
    assert_eq!(b.vif0.mark, 6);
    // The scratchpad is not cached: there the last store counts.
    put_qw(&mut s, 0x40, mark(8));
    b.write32(CH_BASE[CH_VIF0] + MADR, 0x8000_0040);
    b.write32(CH_BASE[CH_VIF0] + QWC, 1);
    b.write32(CH_BASE[CH_VIF0] + CHCR, CHCR_DIR | CHCR_STR);
    put_qw(&mut s, 0x40, mark(9));
    run_dma(&mut b, &mut s);
    crate::machine::vif_run(&mut b, 0);
    assert_eq!(b.vif0.mark, 9);
}

// ---- DMAC transfers --------------------------------------------------------

#[test]
fn normal_mode_moves_qwc_quadwords_and_sets_cis() {
    let mut b = dma_bus();
    let mut s = spr();
    for i in 0..3 {
        put_qw(&mut b.ram, 0x1000 + 16 * i, data(10 * i));
    }
    b.dmac.write(CH_BASE[CH_SPR_TO] + MADR, 0x1000);
    b.dmac.write(CH_BASE[CH_SPR_TO] + QWC, 3);
    b.dmac.write(CH_BASE[CH_SPR_TO] + SADR, 0x100);
    start(&mut b, CH_SPR_TO, 0);
    assert_eq!(run_dma(&mut b, &mut s), 3);
    for i in 0..3 {
        assert_eq!(get_qw(&s, 0x100 + 16 * i), data(10 * i));
    }
    let ch = &b.dmac.ch[CH_SPR_TO];
    assert_eq!((ch.qwc, ch.madr, ch.sadr), (0, 0x1030, 0x130));
    assert!(!ch.running());
    assert_eq!(b.dmac.stat & STAT_CIS, 1 << CH_SPR_TO);
}

#[test]
fn adaptive_spr_copy_survives_ee_buffer_reuse_at_different_phases() {
    for jit in [false, true] {
        for phase in [0, 1, 2, 3, 5, 8, 15, 23] {
            let mut p = Ps2::new();
            p.set_recompilers(jit);
            crate::kernel::setup_tlb(&mut p.ee);
            p.ee.jump(0x8000_0000 | PROG);
            p.ee.gpr[8] = 0x7000_0000;
            p.bus.write32(PROG + 64 * 4, 0xAD00_0000); // sw zero, 0(t0)
            put_qw(&mut p.ee.scratchpad[..], 0, data(91));
            p.bus.dmac.write(D_CTRL, CTRL_DMAE);
            p.bus.dmac.write(CH_BASE[CH_SPR_FROM] + MADR, 0x2000);
            p.bus.dmac.write(CH_BASE[CH_SPR_FROM] + QWC, 1);
            start(&mut p.bus, CH_SPR_FROM, 0);
            if phase > 0 { p.run_cycles(phase); }
            p.run_cycles(256);
            assert_eq!(get_qw(&p.ee.scratchpad[..], 0)[0], 0);
            assert_eq!(get_qw(&p.bus.ram, 0x2000), data(91), "jit={jit} phase={phase}");
        }
    }
}

#[test]
fn scratchpad_gif_reads_before_the_ee_reuses_the_packet() {
    for jit in [false, true] {
        let mut p = Ps2::new();
        p.set_recompilers(jit);
        crate::kernel::setup_tlb(&mut p.ee);
        for (i, q) in ad_packet(FOGCOL, 0x123).into_iter().enumerate() {
            put_qw(&mut p.ee.scratchpad[..], 16 * i as u32, q);
        }
        // Start on a one-cycle slice. No bus clock yet. After 64 NOPs
        // overwrite the payload in the same scratchpad buffer.
        p.ee.jump(0x8000_0000 | PROG);
        p.ee.gpr[8] = 0x7000_0000;
        p.bus.write32(PROG + 64 * 4, 0xAD00_0010); // sw zero, 16(t0)
        p.bus.dmac.write(D_CTRL, CTRL_DMAE);
        p.bus.dmac.write(CH_BASE[CH_GIF] + MADR, 0x8000_0000);
        p.bus.dmac.write(CH_BASE[CH_GIF] + QWC, 2);
        start(&mut p.bus, CH_GIF, CHCR_DIR);
        p.run_cycles(1);
        assert!(p.bus.dmac.ch[CH_GIF].running());
        p.run_cycles(256);
        assert_eq!(get_qw(&p.ee.scratchpad[..], 16)[0], 0);
        assert_eq!(p.bus.gs.regs[FOGCOL as usize], 0x123, "jit={jit}");
    }
}

#[test]
fn changing_tte_on_a_live_gif_does_not_queue_the_tail() {
    let mut b = dma_bus();
    let mut s = spr();
    for i in 0..3 {
        put_qw(&mut b.ram, 0x1000 + i * 16, data(i));
    }
    let base = CH_BASE[CH_GIF];
    b.dmac.write(base + MADR, 0x1000);
    b.dmac.write(base + QWC, 3);
    start(&mut b, CH_GIF, 0);
    assert_eq!(b.dma_run(&mut s, 1), 1);
    start(&mut b, CH_GIF, CHCR_TTE);
    run_dma(&mut b, &mut s);
    assert_eq!(b.gif.p3.as_slice(), &[data(0), data(1), data(2)]);
    assert!(!b.dmac.ch[CH_GIF].running());
}

#[test]
fn legacy_gif_state_recovery_requires_both_a_bad_tag_and_a_blocked_upload() {
    let mut b = dma_bus();
    b.gif.p3.push_back([0x2271, 0x194, 0, 0]);
    b.gif.service(&mut b.gs);
    b.recover_gif_tail();
    assert_eq!(b.gif.owner, 3);
    start(&mut b, CH_VIF1, CHCR_DIR | CHCR_TTE | MOD_CHAIN << 2);
    b.vif1.code = 0x50000040;
    b.gif.p2.push_slice(&[[0; 4]; PATH2_QUEUE_QW]);
    b.gif.tag[1] = 0;
    b.recover_gif_tail();
    assert_eq!(b.gif.owner, 3, "valid split packet");
    b.gif.tag[1] = 0x194;
    b.recover_gif_tail();
    assert_eq!(b.gif.owner, 0);
    assert!(b.gif.p2.is_empty());
    assert!(!b.dmac.ch[CH_VIF1].running());
}

#[test]
fn writing_live_chcr_back_does_not_repeat_a_gif_chain() {
    let mut b = dma_bus();
    let mut s = spr();
    put_qw(&mut b.ram, 0x1000, tag(TAG_CNT, 2, 0, false, [0; 2]));
    put_qw(&mut b.ram, 0x1010, data(1));
    put_qw(&mut b.ram, 0x1020, data(2));
    put_qw(&mut b.ram, 0x1030, tag(TAG_END, 0, 0, false, [0; 2]));
    let base = CH_BASE[CH_GIF];
    b.dmac.write(base + TADR, 0x1000);
    start(&mut b, CH_GIF, MOD_CHAIN << 2 | CHCR_DIR);
    assert_eq!(b.dma_run(&mut s, 2), 2);
    // The guest reads and writes back STR and the current CNT tag mid-packet.
    let live = b.dmac.read(base + CHCR);
    assert_eq!(live, 0x1000_0105);
    b.dmac.write(base + CHCR, live);
    run_dma(&mut b, &mut s);
    assert_eq!(b.gif.p3.iter().copied().collect::<Vec<_>>(), vec![data(1), data(2)]);
    assert!(!b.dmac.ch[CH_GIF].running());
}

#[test]
fn busy_tospr_kick_finishes_the_live_copy_then_starts_the_next() {
    let mut b = dma_bus();
    let mut s = spr();
    for i in 0..4 {
        put_qw(&mut b.ram, 0x1000 + 16 * i, data(10 * i));
        put_qw(&mut b.ram, 0x2000 + 16 * i, data(100 + 10 * i));
    }
    b.dmac.write(CH_BASE[CH_SPR_TO] + MADR, 0x1000);
    b.dmac.write(CH_BASE[CH_SPR_TO] + QWC, 4);
    b.dmac.write(CH_BASE[CH_SPR_TO] + SADR, 0x100);
    start(&mut b, CH_SPR_TO, 0);
    assert_eq!(b.dma_run(&mut s, 1), 1);
    assert!(b.dmac.ch[CH_SPR_TO].running());
    b.dmac.write(CH_BASE[CH_SPR_TO] + MADR, 0x2000);
    b.dmac.write(CH_BASE[CH_SPR_TO] + QWC, 2);
    b.dmac.write(CH_BASE[CH_SPR_TO] + SADR, 0x200);
    start(&mut b, CH_SPR_TO, 0);
    assert_eq!(b.dmac.ch[CH_SPR_TO].madr, 0x1010, "live MADR stays on the first copy");
    // The queued program survives a savestate.
    let mut w = aruan_snap::Writer::new();
    b.dmac.save(&mut w);
    b.dmac = Default::default();
    b.dmac.load(&mut aruan_snap::Reader::new(&w.buf)).unwrap();
    assert_eq!(run_dma(&mut b, &mut s), 5);
    for i in 0..4 {
        assert_eq!(get_qw(&s, 0x100 + 16 * i), data(10 * i));
    }
    assert_eq!(get_qw(&s, 0x200), data(100));
    assert_eq!(get_qw(&s, 0x210), data(110));
    assert!(!b.dmac.ch[CH_SPR_TO].running());
}

#[test]
fn transfers_wait_for_dmae_and_cpnd_and_pce() {
    let mut b = Bus::new();
    let mut s = spr();
    b.dmac.write(CH_BASE[CH_SPR_TO] + QWC, 1);
    start(&mut b, CH_SPR_TO, 0);
    assert_eq!(run_dma(&mut b, &mut s), 0, "DMAE off");
    b.dmac.write(D_CTRL, CTRL_DMAE);
    b.dmac.write(D_ENABLEW, ENABLE_CPND);
    assert_eq!(run_dma(&mut b, &mut s), 0, "CPND holds");
    b.dmac.write(D_ENABLEW, 0);
    b.dmac.write(D_PCR, PCR_PCE);
    assert_eq!(run_dma(&mut b, &mut s), 0, "PCE without CDE");
    b.dmac.write(D_PCR, PCR_PCE | 1 << (16 + CH_SPR_TO));
    assert_eq!(run_dma(&mut b, &mut s), 1);
}

#[test]
fn source_chain_follows_every_tag_id() {
    let mut b = dma_bus();
    let mut s = spr();
    let r = &mut b.ram;
    put_qw(r, 0x1000, tag(TAG_CNT, 1, 0, false, [0, 0]));
    put_qw(r, 0x1010, data(1));
    put_qw(r, 0x1020, tag(TAG_NEXT, 1, 0x2000, false, [0, 0]));
    put_qw(r, 0x1030, data(2));
    put_qw(r, 0x2000, tag(TAG_REF, 1, 0x3000, false, [0, 0]));
    put_qw(r, 0x3000, data(3));
    put_qw(r, 0x2010, tag(TAG_CALL, 1, 0x4000, false, [0, 0]));
    put_qw(r, 0x2020, data(4));
    put_qw(r, 0x4000, tag(TAG_RET, 1, 0, false, [0, 0]));
    put_qw(r, 0x4010, data(5));
    put_qw(r, 0x2030, tag(TAG_REFS, 1, 0x3010, false, [0, 0]));
    put_qw(r, 0x3010, data(6));
    put_qw(r, 0x2040, tag(TAG_END, 1, 0, false, [0, 0]));
    put_qw(r, 0x2050, data(7));
    b.dmac.write(CH_BASE[CH_SPR_TO] + TADR, 0x1000);
    start(&mut b, CH_SPR_TO, MOD_CHAIN << 2);
    run_dma(&mut b, &mut s);
    for i in 0..7 {
        assert_eq!(get_qw(&s, 16 * i), data(i + 1), "block {i}");
    }
    let ch = &b.dmac.ch[CH_SPR_TO];
    assert!(!ch.running());
    assert_eq!((ch.chcr >> 28) & 7, TAG_END, "CHCR.TAG holds the last tag");
    assert_eq!(ch.chcr & CHCR_ASP, 0, "call / ret balanced");
    assert_eq!(ch.asr[0], 0x2030, "call pushed the address after its data");
    assert_eq!(ch.sadr, 7 * 16);
    assert_ne!(b.dmac.stat & (1 << CH_SPR_TO), 0);
}

#[test]
fn dma_addresses_in_the_vu_window_reach_vu_memory() {
    // Measured: Contra: Shattered Soldier's TRAIN mission builds a list in
    // VU0 data memory and copies it to the scratchpad with toSPR from MADR
    // 0x1100_4000. The copy came from main RAM at 0x0100_4000 instead, the
    // game took a pointer out of it and stopped on a TLB miss after the
    // loading screen.
    let mut b = dma_bus();
    let mut s = spr();
    for i in 0..3 {
        put_qw(&mut b.vu0.data, 16 * i, data(10 * i));
        put_qw(&mut b.ram, 0x0100_4000 + 16 * i, [0xDEAD_BEEF; 4]);
    }
    b.dmac.write(CH_BASE[CH_SPR_TO] + MADR, 0x1100_4000);
    b.dmac.write(CH_BASE[CH_SPR_TO] + QWC, 3);
    b.dmac.write(CH_BASE[CH_SPR_TO] + SADR, 0x100);
    start(&mut b, CH_SPR_TO, 0);
    assert_eq!(run_dma(&mut b, &mut s), 3);
    for i in 0..3 {
        assert_eq!(get_qw(&s, 0x100 + 16 * i), data(10 * i), "VU0 data quadword {i}");
    }
    // fromSPR into VU1 data and micro memory; a micro store is seen by the
    // decoded program caches.
    put_qw(&mut s, 0x200, data(70));
    put_qw(&mut s, 0x210, data(80));
    b.dmac.write(CH_BASE[CH_SPR_FROM] + MADR, 0x1100_C010);
    b.dmac.write(CH_BASE[CH_SPR_FROM] + QWC, 1);
    b.dmac.write(CH_BASE[CH_SPR_FROM] + SADR, 0x200);
    start(&mut b, CH_SPR_FROM, 0);
    run_dma(&mut b, &mut s);
    assert_eq!(get_qw(&b.vu1.data, 0x10), data(70));
    assert_eq!(get_qw(&b.ram, 0x0100_C010), [0; 4], "main RAM untouched");
    let before = b.micro_gen[1];
    b.dmac.write(CH_BASE[CH_SPR_FROM] + MADR, 0x1100_8020);
    b.dmac.write(CH_BASE[CH_SPR_FROM] + QWC, 1);
    b.dmac.write(CH_BASE[CH_SPR_FROM] + SADR, 0x210);
    start(&mut b, CH_SPR_FROM, 0);
    run_dma(&mut b, &mut s);
    assert_eq!(get_qw(&b.vu1.micro, 0x20), data(80));
    assert!(b.micro_gen[1] > before);
    // The VIF1 burst path reads VU memory too.
    for i in 0..4 {
        put_qw(&mut b.vu1.data, 0x100 + 16 * i, data(100 + 10 * i));
    }
    b.dmac.write(CH_BASE[CH_VIF1] + MADR, 0x1100_C100);
    b.dmac.write(CH_BASE[CH_VIF1] + QWC, 4);
    start(&mut b, CH_VIF1, CHCR_DIR);
    assert_eq!(b.dma_run(&mut s, 32), 4);
    for i in 0..4 {
        for j in 0..4 {
            assert_eq!(b.vif1.fifo.pop_front(), Some(100 + 10 * i + j), "VIF1 quadword {i}");
        }
    }
}

#[test]
fn to_spr_chain_with_tte_stores_each_tag_before_its_data() {
    // Measured: Jak and Daxter starts toSPR in chain mode with TTE; with
    // the tags stored its scratchpad loop stays inside the 16 KiB and the
    // game runs on; without them the loop read past the scratchpad (TLB
    // refill at 0x7000_4000).
    let mut b = dma_bus();
    let mut s = spr();
    let t0 = tag(TAG_CNT, 2, 0, false, [0x11, 0x22]);
    let t1 = tag(TAG_END, 1, 0, false, [0x33, 0x44]);
    put_qw(&mut b.ram, 0x1000, t0);
    put_qw(&mut b.ram, 0x1010, data(1));
    put_qw(&mut b.ram, 0x1020, data(5));
    put_qw(&mut b.ram, 0x1030, t1);
    put_qw(&mut b.ram, 0x1040, data(9));
    b.dmac.write(CH_BASE[CH_SPR_TO] + TADR, 0x1000);
    b.dmac.write(CH_BASE[CH_SPR_TO] + SADR, 0x200);
    start(&mut b, CH_SPR_TO, MOD_CHAIN << 2 | CHCR_TTE);
    run_dma(&mut b, &mut s);
    assert_eq!(get_qw(&s, 0x200), t0, "the whole tag quadword");
    assert_eq!(get_qw(&s, 0x210), data(1));
    assert_eq!(get_qw(&s, 0x220), data(5));
    assert_eq!(get_qw(&s, 0x230), t1);
    assert_eq!(get_qw(&s, 0x240), data(9));
    assert_eq!(b.dmac.ch[CH_SPR_TO].sadr, 0x250);
    assert!(!b.dmac.ch[CH_SPR_TO].running());
}

#[test]
fn refe_and_ret_with_empty_stack_end_the_chain() {
    let mut b = dma_bus();
    let mut s = spr();
    put_qw(&mut b.ram, 0x1000, tag(TAG_REFE, 1, 0x3000, false, [0, 0]));
    put_qw(&mut b.ram, 0x1010, tag(TAG_CNT, 1, 0, false, [0, 0]));
    put_qw(&mut b.ram, 0x3000, data(9));
    b.dmac.write(CH_BASE[CH_SPR_TO] + TADR, 0x1000);
    start(&mut b, CH_SPR_TO, MOD_CHAIN << 2);
    assert_eq!(run_dma(&mut b, &mut s), 2, "tag + one quadword");
    assert_eq!(get_qw(&s, 0), data(9));
    assert_eq!(b.dmac.ch[CH_SPR_TO].tadr, 0x1010);
    assert!(!b.dmac.ch[CH_SPR_TO].running());

    let mut b = dma_bus();
    put_qw(&mut b.ram, 0x1000, tag(TAG_RET, 1, 0, false, [0, 0]));
    put_qw(&mut b.ram, 0x1010, data(4));
    put_qw(&mut b.ram, 0x1020, tag(TAG_CNT, 1, 0, false, [0, 0]));
    b.dmac.write(CH_BASE[CH_SPR_TO] + TADR, 0x1000);
    start(&mut b, CH_SPR_TO, MOD_CHAIN << 2);
    assert_eq!(run_dma(&mut b, &mut s), 2);
    assert!(!b.dmac.ch[CH_SPR_TO].running());
}

#[test]
fn irq_bit_ends_the_chain_only_with_tie() {
    for tie in [false, true] {
        let mut b = dma_bus();
        let mut s = spr();
        put_qw(&mut b.ram, 0x1000, tag(TAG_CNT, 1, 0, true, [0, 0]));
        put_qw(&mut b.ram, 0x1010, data(1));
        put_qw(&mut b.ram, 0x1020, tag(TAG_END, 1, 0, false, [0, 0]));
        put_qw(&mut b.ram, 0x1030, data(2));
        b.dmac.write(CH_BASE[CH_SPR_TO] + TADR, 0x1000);
        start(
            &mut b,
            CH_SPR_TO,
            MOD_CHAIN << 2 | if tie { CHCR_TIE } else { 0 },
        );
        run_dma(&mut b, &mut s);
        let ch = &b.dmac.ch[CH_SPR_TO];
        assert!(!ch.running());
        if tie {
            assert_eq!(ch.sadr, 16, "stopped after the IRQ tag's data");
            assert_eq!(ch.tadr, 0x1020, "cnt: TADR follows the data");
            assert_eq!(ch.chcr >> 31, 1);
        } else {
            assert_eq!(ch.sadr, 32);
        }
    }
}

#[test]
fn restart_after_an_irq_stop_continues_the_chain() {
    let mut b = dma_bus();
    let mut s = spr();
    put_qw(&mut b.ram, 0x1000, tag(TAG_CNT, 1, 0, true, [0, 0]));
    put_qw(&mut b.ram, 0x1010, data(1));
    put_qw(&mut b.ram, 0x1020, tag(TAG_END, 1, 0, false, [0, 0]));
    put_qw(&mut b.ram, 0x1030, data(2));
    b.dmac.write(CH_BASE[CH_SPR_TO] + TADR, 0x1000);
    start(&mut b, CH_SPR_TO, MOD_CHAIN << 2 | CHCR_TIE);
    run_dma(&mut b, &mut s);
    let chcr = b.dmac.ch[CH_SPR_TO].chcr & !CHCR_TIE & 0xFFFF;
    b.dmac.write(CH_BASE[CH_SPR_TO] + CHCR, chcr | CHCR_STR);
    run_dma(&mut b, &mut s);
    assert_eq!(get_qw(&s, 16), data(2));
    assert!(!b.dmac.ch[CH_SPR_TO].running());
}

#[test]
fn tte_sends_the_tag_half_to_the_vif() {
    let mut b = dma_bus();
    let mut s = spr();
    let mark = vcode(CMD_MARK, 0, 0x1234);
    put_qw(&mut b.ram, 0x1000, tag(TAG_END, 1, 0, false, [0, mark]));
    put_qw(&mut b.ram, 0x1010, [0; 4]);
    b.dmac.write(CH_BASE[CH_VIF0] + TADR, 0x1000);
    start(&mut b, CH_VIF0, MOD_CHAIN << 2 | CHCR_TTE | CHCR_DIR);
    run_dma(&mut b, &mut s);
    let f: Vec<u32> = b.vif0.fifo.iter().copied().collect();
    assert_eq!(f, vec![0, mark, 0, 0, 0, 0]);
    // Without TTE only the data goes.
    let mut b = dma_bus();
    put_qw(&mut b.ram, 0x1000, tag(TAG_END, 1, 0, false, [0, mark]));
    b.dmac.write(CH_BASE[CH_VIF0] + TADR, 0x1000);
    start(&mut b, CH_VIF0, MOD_CHAIN << 2);
    run_dma(&mut b, &mut s);
    assert_eq!(b.vif0.fifo.len(), 4);
}

#[test]
fn destination_chain_takes_tags_from_the_stream() {
    let mut b = dma_bus();
    let mut s = spr();
    put_qw(&mut s, 0, tag(TAG_CNT, 2, 0x5000, false, [0, 0]));
    put_qw(&mut s, 0x10, data(1));
    put_qw(&mut s, 0x20, data(2));
    put_qw(&mut s, 0x30, tag(TAG_END, 1, 0x6000, false, [0, 0]));
    put_qw(&mut s, 0x40, data(3));
    start(&mut b, CH_SPR_FROM, MOD_CHAIN << 2);
    run_dma(&mut b, &mut s);
    assert_eq!(get_qw(&b.ram, 0x5000), data(1));
    assert_eq!(get_qw(&b.ram, 0x5010), data(2));
    assert_eq!(get_qw(&b.ram, 0x6000), data(3));
    assert!(!b.dmac.ch[CH_SPR_FROM].running());
    assert_eq!(b.dmac.ch[CH_SPR_FROM].sadr, 0x50);
}

#[test]
fn interleave_skips_sqwc_after_every_tqwc() {
    let mut b = dma_bus();
    let mut s = spr();
    for i in 0..8 {
        put_qw(&mut b.ram, 0x7000 + 16 * i, data(100 * i));
    }
    b.dmac.write(D_SQWC, 1 | 2 << 16);
    b.dmac.write(CH_BASE[CH_SPR_TO] + MADR, 0x7000);
    b.dmac.write(CH_BASE[CH_SPR_TO] + QWC, 4);
    start(&mut b, CH_SPR_TO, MOD_INTERLEAVE << 2);
    run_dma(&mut b, &mut s);
    let got: Vec<[u32; 4]> = (0..4).map(|i| get_qw(&s, 16 * i)).collect();
    assert_eq!(got, vec![data(0), data(100), data(300), data(400)]);
}

#[test]
fn stall_control_holds_the_drain_behind_the_source() {
    let mut b = dma_bus();
    let mut s = spr();
    // STS = fromSPR, STD = GIF.
    b.dmac.write(D_CTRL, CTRL_DMAE | 2 << 4 | 2 << 6);
    b.dmac.write(D_STADR, 0x9000);
    put_qw(&mut b.ram, 0x8000, tag(TAG_REFS, 4, 0x9000, false, [0, 0]));
    put_qw(&mut b.ram, 0x8010, tag(TAG_END, 0, 0, false, [0, 0]));
    b.dmac.write(CH_BASE[CH_GIF] + TADR, 0x8000);
    start(&mut b, CH_GIF, MOD_CHAIN << 2 | CHCR_DIR);
    run_dma(&mut b, &mut s);
    assert_eq!(b.gif.p3.len(), 0);
    assert_ne!(b.dmac.stat & STAT_SIS, 0, "stall reported");
    put_qw(&mut s, 0, data(1));
    put_qw(&mut s, 16, data(2));
    b.dmac.write(CH_BASE[CH_SPR_FROM] + MADR, 0x9000);
    b.dmac.write(CH_BASE[CH_SPR_FROM] + QWC, 2);
    start(&mut b, CH_SPR_FROM, 0);
    run_dma(&mut b, &mut s);
    assert_eq!(b.dmac.stadr, 0x9020);
    assert_eq!(b.gif.p3.len(), 2, "drain moved up to D_STADR");
    assert!(b.dmac.ch[CH_GIF].running());
}

#[test]
fn mfifo_ring_fills_from_spr_and_drains_through_gif() {
    let mut b = dma_bus();
    let mut s = spr();
    b.dmac.write(D_CTRL, CTRL_DMAE | 3 << 2);
    b.dmac.write(D_RBOR, 0x10000);
    b.dmac.write(D_RBSR, 0xFF0);
    b.dmac.write(CH_BASE[CH_GIF] + TADR, 0x10000);
    b.dmac.write(CH_BASE[CH_SPR_FROM] + MADR, 0x10000);
    start(&mut b, CH_GIF, MOD_CHAIN << 2 | CHCR_DIR);
    assert_eq!(run_dma(&mut b, &mut s), 0);
    assert_ne!(b.dmac.stat & STAT_MEIS, 0, "empty ring");
    put_qw(&mut s, 0, tag(TAG_CNT, 1, 0, false, [0, 0]));
    put_qw(&mut s, 16, data(7));
    put_qw(&mut s, 32, tag(TAG_END, 0, 0, false, [0, 0]));
    b.dmac.write(CH_BASE[CH_SPR_FROM] + QWC, 3);
    start(&mut b, CH_SPR_FROM, 0);
    run_dma(&mut b, &mut s);
    assert_eq!(b.gif.p3.iter().copied().collect::<Vec<_>>(), vec![data(7)]);
    assert!(!b.dmac.ch[CH_GIF].running());
}

#[test]
fn mfifo_gif_waits_for_a_wrapped_payload_but_not_for_external_data() {
    let mut b = dma_bus();
    let mut s = spr();
    b.dmac.write(D_CTRL, CTRL_DMAE | 3 << 2);
    b.dmac.write(D_RBOR, 0x10000);
    b.dmac.write(D_RBSR, 0x70);
    // The header and first quadword are ready. The second is at the
    // producer pointer after wrap, and still holds last lap's data.
    put_qw(&mut b.ram, 0x10060, tag(TAG_CNT, 2, 0, false, [0; 2]));
    put_qw(&mut b.ram, 0x10070, data(1));
    put_qw(&mut b.ram, 0x10000, data(99));
    b.dmac.write(CH_BASE[CH_GIF] + TADR, 0x10060);
    b.dmac.write(CH_BASE[CH_SPR_FROM] + MADR, 0x10000);
    start(&mut b, CH_GIF, MOD_CHAIN << 2 | CHCR_DIR);
    run_dma(&mut b, &mut s);
    assert_eq!(b.dmac.ch[CH_GIF].qwc, 1);
    assert_eq!(b.dmac.ch[CH_GIF].madr, 0x10000);
    assert_ne!(b.dmac.stat & STAT_MEIS, 0);
    assert_eq!(b.gif.p3.len(), 1);
    // The external address aliases the fill pointer under the ring
    // mask. A reference tag must still take that data from main RAM.
    put_qw(&mut b.ram, 0x10000, data(2));
    put_qw(&mut b.ram, 0x10010, tag(TAG_REFE, 1, 0x20020, false, [0; 2]));
    put_qw(&mut b.ram, 0x20020, data(3));
    b.dmac.write(CH_BASE[CH_SPR_FROM] + MADR, 0x10020);
    run_dma(&mut b, &mut s);
    assert!(!b.dmac.ch[CH_GIF].running());
    assert_eq!(b.gif.p3.iter().copied().collect::<Vec<_>>(), vec![data(1), data(2), data(3)]);
}

#[test]
fn mfifo_source_wraps_in_the_ring() {
    let mut b = dma_bus();
    let mut s = spr();
    b.dmac.write(D_CTRL, CTRL_DMAE | 2 << 2);
    b.dmac.write(D_RBOR, 0x10000);
    b.dmac.write(D_RBSR, 0x30);
    put_qw(&mut s, 0, data(1));
    put_qw(&mut s, 16, data(2));
    b.dmac.write(CH_BASE[CH_SPR_FROM] + MADR, 0x10030);
    b.dmac.write(CH_BASE[CH_SPR_FROM] + QWC, 2);
    start(&mut b, CH_SPR_FROM, 0);
    run_dma(&mut b, &mut s);
    assert_eq!(get_qw(&b.ram, 0x10030), data(1));
    assert_eq!(get_qw(&b.ram, 0x10000), data(2));
    assert_eq!(b.dmac.ch[CH_SPR_FROM].madr, 0x10010);
}

#[test]
fn channels_share_the_bus_in_slices() {
    let mut b = dma_bus();
    let mut s = spr();
    for c in [CH_SIF1, CH_GIF] {
        b.dmac.write(CH_BASE[c] + MADR, 0x40000);
        b.dmac.write(CH_BASE[c] + QWC, 32);
        start(&mut b, c, CHCR_DIR);
    }
    assert_eq!(b.dma_run(&mut s, 20), 20);
    assert_eq!(b.dmac.ch[CH_GIF].qwc, 32 - 12);
    assert_eq!(b.dmac.ch[CH_SIF1].qwc, 32 - 8);
}

#[test]
fn gs_readback_through_vif1_to_memory() {
    let mut b = dma_bus();
    let mut s = spr();
    for i in 0..8 {
        gs::write_pixel(&mut b.gs.mem, gs::PSMCT32, 0, 1, i % 4, i / 4, 0x1000 + i);
    }
    b.gs.write_reg(gs::BITBLTBUF, 1 << 16);
    b.gs.write_reg(gs::TRXPOS, 0);
    b.gs.write_reg(gs::TRXREG, 4 | 2 << 32);
    b.gs.write_reg(gs::TRXDIR, 1);
    b.dmac.write(CH_BASE[CH_VIF1] + MADR, 0x2000);
    b.dmac.write(CH_BASE[CH_VIF1] + QWC, 2);
    start(&mut b, CH_VIF1, 0);
    run_dma(&mut b, &mut s);
    assert_eq!(get_qw(&b.ram, 0x2000), [0x1000, 0x1001, 0x1002, 0x1003]);
    assert_eq!(get_qw(&b.ram, 0x2010), [0x1004, 0x1005, 0x1006, 0x1007]);
}

// ---- timers ----------------------------------------------------------------

fn timer_mode(t: &mut Timers, n: u32, v: u32) {
    t.write(T_BASE + n * T_STRIDE + T_MODE, v);
}

#[test]
fn timer_horizon_observes_fraction_wrap_and_gate() {
    let mut t = Timers::new();
    assert_eq!(t.interrupt_distance(), u64::MAX);
    t.write(T_BASE + T_COMP, 3);
    t.write(T_BASE + T_MODE, CUE | CMPE | 1);
    assert_eq!(t.advance(31),0);
    assert_eq!(t.interrupt_distance(),65);
    assert_eq!(t.advance(64),0);
    assert_eq!(t.interrupt_distance(),1);
    assert_eq!(t.advance(1),1);
    t.write(T_BASE + T_COUNT,0xffff);
    assert_eq!(t.interrupt_distance(),32);
    t.write(T_BASE + T_MODE,CUE | OVFE | GATE);
    t.hblank_start();
    assert_eq!(t.interrupt_distance(),u64::MAX);
}

#[cfg(target_arch="x86_64")]
#[test]
fn native_clock_stops_before_observing_timer_and_shared_ram() {
    // The branch exits between service points, immediately followed
    // by a timer or IOP RAM read. Exercise both partial and full windows.
    for address in [0xb0000000,0xbc200000] {
        let run = |enabled| {
            let mut p = Ps2::new();
            p.set_recompilers(enabled);
            p.bus.timers.write(T_BASE + T_COMP, 371);
            p.bus.timers.write(T_BASE + T_MODE, CUE | CMPE);
            p.ee.jump(0x80004000);
            p.ee.gpr[1] = 672;
            p.ee.gpr[4] = address;
            for (n,w) in [0x2421ffff,0x1420fffe,0,0x8c820000,0x24430001,0x1000ffff,0]
                .into_iter().enumerate() {
                p.bus.write32(0x4000+n as u32*4,w);
            }
            p.run_cycles(4137);
            assert_ne!(p.bus.intc.stat & (1 << INT_TIM0),0);
            p.save_state()
        };
        let a = run(false);
        let b = run(true);
        assert!(a == b, "first different byte {:?}", a.iter().zip(&b).position(|(a,b)|a!=b));
    }
}

#[cfg(target_arch="x86_64")]
#[test]
fn control_edges_observe_timer_deadlines_and_rewrites() {
    let run = |enabled| {
        let mut p = Ps2::new();
        p.set_recompilers(enabled);
        p.bus.timers.write(T_BASE + T_COMP, 613);
        p.bus.timers.write(T_BASE + T_MODE, CUE | CMPE);
        p.ee.jump(0x80004000);
        for (n, w) in [0x24210001, 0x40817000, 0x0000000f, 0x1000fffc, 0]
            .into_iter().enumerate() {
            p.bus.write32(0x4000+n as u32*4, w);
        }
        p.run_cycles(1728);
        p.bus.write32(0x4004, 0x24420003);
        p.run_cycles(1027);
        assert!(p.ee.gpr[2] > 0);
        assert_ne!(p.bus.intc.stat & (1 << INT_TIM0), 0);
        p.save_state()
    };
    let a = run(false);
    let b = run(true);
    assert!(a == b, "first different byte {:?}", a.iter().zip(&b).position(|(a,b)|a!=b));
}

#[test]
fn timers_count_busclk_and_prescalers() {
    let mut t = Timers::new();
    timer_mode(&mut t, 0, CUE);
    timer_mode(&mut t, 1, CUE | 1);
    timer_mode(&mut t, 2, CUE | 2);
    timer_mode(&mut t, 3, 0);
    t.advance(2 * 512 + 1);
    assert_eq!(t.read(T_BASE), 512);
    assert_eq!(t.read(T_BASE + T_STRIDE), 32);
    assert_eq!(t.read(T_BASE + 2 * T_STRIDE), 2);
    assert_eq!(t.read(T_BASE + 3 * T_STRIDE), 0, "CUE off");
    t.advance(1);
    assert_eq!(t.read(T_BASE), 513, "prescaler keeps the remainder");
}

#[test]
fn timer_compare_overflow_flags_and_zret() {
    let mut t = Timers::new();
    t.write(T_BASE + T_COMP, 10);
    timer_mode(&mut t, 0, CUE | CMPE | ZRET);
    assert_eq!(t.advance(2 * 9), 0);
    assert_eq!(t.advance(2), 1, "compare interrupt on T0");
    assert_eq!(t.read(T_BASE), 0, "ZRET");
    assert_ne!(t.read(T_BASE + T_MODE) & EQUF, 0);
    timer_mode(&mut t, 0, CUE | CMPE | ZRET | EQUF);
    assert_eq!(t.read(T_BASE + T_MODE) & EQUF, 0, "write 1 clears");
    t.write(T_BASE + T_STRIDE + T_COUNT, 0xFFFE);
    timer_mode(&mut t, 1, CUE | OVFE);
    assert_eq!(t.advance(2 * 2), 2, "overflow interrupt on T1");
    assert_eq!(t.read(T_BASE + T_STRIDE), 0);
    assert_ne!(t.read(T_BASE + T_STRIDE + T_MODE) & OVFF, 0);
    // Without enables the flags still set, no interrupt.
    t.write(T_BASE + 2 * T_STRIDE + T_COMP, 1);
    timer_mode(&mut t, 2, CUE);
    assert_eq!(t.advance(2), 0);
    assert_ne!(t.read(T_BASE + 2 * T_STRIDE + T_MODE) & EQUF, 0);
}

#[test]
fn timer_hblank_clock_and_gates() {
    let mut t = Timers::new();
    timer_mode(&mut t, 0, CUE | 3);
    // T1 counts BUSCLK only while H-BLANK is low.
    timer_mode(&mut t, 1, CUE | GATE);
    // T2 resets on the rising edge of V-BLANK.
    timer_mode(&mut t, 2, CUE | GATE | GATS | 1 << 4);
    t.hblank_start();
    t.advance(20);
    t.hblank_end();
    t.advance(20);
    t.hblank_start();
    assert_eq!(t.read(T_BASE), 2, "two H-BLANKs");
    assert_eq!(t.read(T_BASE + T_STRIDE), 10, "gated during H-BLANK");
    assert_eq!(t.read(T_BASE + 2 * T_STRIDE), 20);
    t.set_vblank(true);
    assert_eq!(t.read(T_BASE + 2 * T_STRIDE), 0, "reset on the rising edge");
    t.advance(4);
    t.set_vblank(false);
    assert_eq!(
        t.read(T_BASE + 2 * T_STRIDE),
        2,
        "falling edge keeps counting"
    );
}

#[test]
fn hold_latches_t0_t1_on_sbus() {
    let mut t = Timers::new();
    timer_mode(&mut t, 0, CUE);
    timer_mode(&mut t, 1, CUE | 1);
    t.advance(2 * 160);
    t.latch_hold();
    t.advance(100);
    assert_eq!(t.read(T_BASE + T_HOLD), 160);
    assert_eq!(t.read(T_BASE + T_STRIDE + T_HOLD), 10);
    assert_eq!(t.read(T_BASE + 2 * T_STRIDE + T_HOLD), 0, "T2 has no HOLD");
}

// ---- VIF -------------------------------------------------------------------

/// (UNPACK cmd, NUM, USN, input words, expected vectors).
type UnpackCase = (u32, u32, bool, Vec<u32>, Vec<[u32; 4]>);

fn unpack_cases() -> Vec<UnpackCase> {
    let m = |v: i32| v as u32;
    vec![
        (
            0x60,
            2,
            false,
            vec![0x1122_3344, 0x5566_7788],
            vec![[0x1122_3344; 4], [0x5566_7788; 4]],
        ),
        (
            0x61,
            2,
            false,
            vec![0x8001_7FFF],
            vec![[0x7FFF; 4], [m(-0x7FFF); 4]],
        ),
        (
            0x61,
            2,
            true,
            vec![0x8001_7FFF],
            vec![[0x7FFF; 4], [0x8001; 4]],
        ),
        (
            0x62,
            4,
            false,
            vec![0x807F_01FF],
            vec![[m(-1); 4], [1; 4], [0x7F; 4], [m(-128); 4]],
        ),
        (
            0x62,
            4,
            true,
            vec![0x807F_01FF],
            vec![[0xFF; 4], [1; 4], [0x7F; 4], [0x80; 4]],
        ),
        (
            0x64,
            2,
            false,
            vec![1, 2, 3, 4],
            vec![[1, 2, 1, 2], [3, 4, 3, 4]],
        ),
        (0x65, 1, false, vec![0xFFFE_0002], vec![[2, m(-2), 2, m(-2)]]),
        (0x65, 1, true, vec![0xFFFE_0002], vec![[2, 0xFFFE, 2, 0xFFFE]]),
        (
            0x66,
            1,
            false,
            vec![0x0000_807F],
            vec![[0x7F, m(-128), 0x7F, m(-128)]],
        ),
        (0x68, 1, false, vec![1, 2, 3], vec![[1, 2, 3, 0]]),
        (
            0x69,
            2,
            false,
            vec![0x0002_0001, 0x0004_0003, 0x0006_0005],
            vec![[1, 2, 3, 0], [4, 5, 6, 0]],
        ),
        (
            0x6A,
            2,
            false,
            vec![0x0403_0201, 0x0000_0605],
            vec![[1, 2, 3, 0], [4, 5, 6, 0]],
        ),
        (0x6C, 1, false, vec![1, 2, 3, 4], vec![[1, 2, 3, 4]]),
        (
            0x6D,
            1,
            false,
            vec![0x0002_0001, 0x8000_0003],
            vec![[1, 2, 3, m(-0x8000)]],
        ),
        (
            0x6D,
            1,
            true,
            vec![0x0002_0001, 0x8000_0003],
            vec![[1, 2, 3, 0x8000]],
        ),
        (0x6E, 1, false, vec![0xFF03_0201], vec![[1, 2, 3, m(-1)]]),
        (
            0x6F,
            2,
            false,
            vec![0x0000_FE01],
            vec![[8, 0x80, 0xF8, 0x80], [0, 0, 0, 0]],
        ),
    ]
}

#[test]
fn unpack_formats_follow_the_manuals_tables() {
    for (cmd, num, usn, input, want) in unpack_cases() {
        let mut r = VifRig::new(0);
        r.vu.data.fill(0xEE);
        let mut words = vec![vcode(CMD_STCYCL, 0, 0x0404)];
        words.push(vcode(cmd, num, 3 | (usn as u32) << 14));
        words.extend(&input);
        words.push(vcode(CMD_MARK, 0, 1));
        r.feed(&words);
        assert!(r.vif.idle(), "cmd {cmd:02X} consumed exactly its data");
        assert_eq!(r.vif.mark, 1, "cmd {cmd:02X}");
        for (k, w) in want.iter().enumerate() {
            assert_eq!(r.qw(3 + k as u32), *w, "cmd {cmd:02X} usn {usn} vector {k}");
        }
        assert_eq!(r.qw(3 + want.len() as u32), [0xEEEE_EEEE; 4]);
    }
}

#[test]
fn unpack_data_sizes_round_to_words() {
    assert_eq!(vector_bits(0, 0), 32);
    assert_eq!(vector_bits(3, 2), 32);
    assert_eq!(vector_bits(2, 1), 48);
    assert_eq!(vector_bits(3, 3), 16);
    assert_eq!(data_vectors(10, 4, 2), 10);
    assert_eq!(data_vectors(10, 1, 3), 4);
    assert_eq!(data_vectors(5, 2, 4), 3);
    assert_eq!(cycle_regs(0), (256, 256));
    assert_eq!(cycle_regs(4), (4, 256));
    assert_eq!(cycle_regs(0x0101), (1, 1));
}

#[test]
fn invalid_vifcodes_stall_with_er1() {
    for cmd in [0x63, 0x67, 0x6B, 0x09] {
        let mut r = VifRig::new(0);
        r.feed(&[vcode(cmd, 1, 0), vcode(CMD_MARK, 0, 5)]);
        assert_ne!(r.vif.read(R_STAT) & STAT_ER1, 0, "cmd {cmd:02X}");
        assert!(r.vif.irq);
        assert_eq!(r.vif.mark, 0, "stalled");
        r.vif.write(R_FBRST, FBRST_STC);
        r.run();
        assert_eq!(r.vif.mark, 5);
    }
    let mut r = VifRig::new(0);
    r.vif.write(R_ERR, ERR_ME1);
    r.feed(&[vcode(0x09, 0, 0), vcode(CMD_MARK, 0, 6)]);
    assert_eq!(r.vif.mark, 6, "masked error does not stall");
}

#[test]
fn bulk_unpack_matches_single_word_delivery_across_wrap_and_skip() {
    for format in [0x60,0x64,0x68,0x6c,0x6d,0x6e] {
        for cycle in [0x0101,0x0103,0x0307] {
            for sign in [0,0x4000] {
                let cmd = vcode(format,37,sign | 1019);
                let mut slow=VifRig::new(1);
                let mut fast=VifRig::new(1);
                let words = vector_bits((format>>2)&3,format&3)*37/32;
                let data:Vec<_> = (0..words).map(|w|w.wrapping_mul(0xace59877)).collect();
                for rig in [&mut slow,&mut fast] {
                    rig.feed(&[vcode(CMD_STCYCL,0,cycle),cmd]);
                }
                for chunk in data.chunks(19) {
                    fast.feed(chunk);
                    for w in chunk {slow.feed(&[*w]);}
                    assert_eq!(fast.vif,slow.vif);
                    assert_eq!(fast.vu.data,slow.vu.data);
                }
                assert!(fast.vif.idle());
            }
        }
    }
}

/// Reads `n` bits from a little-endian word stream at bit `at`.
fn stream_bits(words: &[u32], at: u32, n: u32) -> u128 {
    (0..n).fold(0u128, |v, i| {
        let b = at + i;
        v | (((words[(b / 32) as usize] >> (b % 32)) & 1) as u128) << i
    })
}

#[test]
fn packed_unpacks_match_the_bit_stream_in_any_delivery() {
    // Every format, read straight from the FIFO, against a reference that
    // decodes the bit stream on its own: odd and single-word deliveries,
    // skipping writes, and the wrap of VU1 memory (base 1019).
    for vn in 0..4u32 {
        for vl in 0..4u32 {
            if vl == 3 && vn != 3 { continue; }
            for cycle in [0x0101u32, 0x0103, 0x0307] {
                for usn in [false, true] {
                    for chunk in [1usize, 3, 4, 5, 7, 64] {
                        let n = 37u32;
                        let bits = vector_bits(vn, vl);
                        let data: Vec<u32> = (0..(bits * n).div_ceil(32))
                            .map(|w| (w + 1).wrapping_mul(0x9e37_79b9) ^ 0x5a5a_0f0f)
                            .collect();
                        let mut r = VifRig::new(1);
                        r.feed(&[vcode(CMD_STCYCL, 0, cycle),
                            vcode(0x60 | vn << 2 | vl, n, 1019 | (usn as u32) << 14)]);
                        for part in data.chunks(chunk) { r.feed(part); }
                        r.feed(&[vcode(CMD_MARK, 0, 1)]);
                        assert_eq!(r.vif.mark, 1, "vn{vn} vl{vl} consumed exactly its data");
                        let (cl, wl) = cycle_regs(cycle);
                        for k in 0..n {
                            let want = expand(stream_bits(&data, k * bits, bits), vn, vl, usn);
                            let addr = (1019 + k / wl * cl + k % wl) & 1023;
                            assert_eq!(r.qw(addr), want,
                                "vn{vn} vl{vl} cycle {cycle:04X} usn {usn} chunk {chunk} vector {k}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn partial_direct_and_unpack_sleep_only_until_new_data() {
    let mut r = VifRig::new(1);
    r.feed(&[vcode(CMD_DIRECT, 0, 1), 1, 2]);
    assert!(r.vif.no_work());
    r.vif.fifo.extend([3, 4]);
    assert!(!r.vif.no_work());
    r.feed(&[vcode(CMD_STCYCL, 0, 0x0101), vcode(0x6C, 1, 0), 5, 6]);
    assert_eq!(r.p2.iter().copied().collect::<Vec<_>>(), [[1, 2, 3, 4]]);
    assert!(r.vif.no_work());
    r.feed(&[7, 8]);
    assert_eq!(r.vif.read(R_NUM), 0);
}

#[test]
fn direct_moves_whole_quadwords_in_any_delivery() {
    let words: Vec<u32> = (0..36).collect();
    let want: Vec<[u32; 4]> = words.chunks(4).map(|q| q.try_into().unwrap()).collect();
    for chunk in [1usize, 3, 5, 8, 64] {
        let mut r = VifRig::new(1);
        r.feed(&[vcode(CMD_DIRECT, 0, 9)]);
        for part in words.chunks(chunk) {
            r.feed(part);
            assert_eq!(r.vif.read(R_NUM) as usize, 9 - r.p2.len(), "chunk {chunk}");
        }
        r.feed(&[vcode(CMD_MARK, 0, 3)]);
        assert_eq!(r.p2.iter().copied().collect::<Vec<_>>(), want, "chunk {chunk}");
        assert_eq!(r.vif.mark, 3);
    }
}

#[test]
fn unpack_skipping_and_filling_writes() {
    let mut r = VifRig::new(0);
    r.feed(&[vcode(CMD_STCYCL, 0, 4 | 2 << 8), vcode(0x6C, 4, 0)]);
    r.feed(&(0..16).collect::<Vec<u32>>());
    assert_eq!(r.qw(0), [0, 1, 2, 3]);
    assert_eq!(r.qw(1), [4, 5, 6, 7]);
    assert_eq!(r.qw(2), [0; 4], "skipped");
    assert_eq!(r.qw(4), [8, 9, 10, 11]);
    assert_eq!(r.qw(5), [12, 13, 14, 15]);

    let mut r = VifRig::new(0);
    r.feed(&[
        vcode(CMD_STROW, 0, 0),
        7,
        8,
        9,
        10,
        vcode(CMD_STCYCL, 0, 1 | 3 << 8),
        vcode(0x6C, 3, 0),
        1,
        2,
        3,
        4,
        vcode(CMD_MARK, 0, 2),
    ]);
    assert_eq!(r.vif.mark, 2, "one input vector for three written");
    assert_eq!(r.qw(0), [1, 2, 3, 4]);
    assert_eq!(r.qw(1), [7, 8, 9, 10], "filled from R (assumption)");
    assert_eq!(r.qw(2), [7, 8, 9, 10]);
}

/// WL = 0 counts 256 vectors; both 0, as after a reset, write every one.
#[test]
fn unpack_with_a_write_cycle_of_zero() {
    for cycle in [None, Some(0), Some(4)] {
        let mut r = VifRig::new(1);
        r.feed(&(0..16).map(|_| vcode(CMD_NOP, 0, 0)).collect::<Vec<_>>());
        r.feed(&[vcode(CMD_STROW, 0, 0), 7, 8, 9, 10]);
        if let Some(c) = cycle { r.feed(&[vcode(CMD_STCYCL, 0, c)]); }
        r.feed(&[vcode(0x6C, 6, 0)]);
        r.feed(&(0..if cycle == Some(4) { 16 } else { 24 }).collect::<Vec<u32>>());
        r.feed(&[vcode(CMD_MARK, 0, 2)]);
        assert_eq!(r.vif.mark, 2, "{cycle:?}: the command is through");
        for i in 0..6 {
            let want = if cycle == Some(4) && i >= 4 { [7, 8, 9, 10] } else { std::array::from_fn(|k| 4 * i + k as u32) };
            assert_eq!(r.qw(i), want, "{cycle:?} row {i}");
        }
    }
}

#[test]
fn unpack_mask_rows_and_columns() {
    let mut r = VifRig::new(0);
    r.vu.data.fill(0xAA);
    // Row 0: x data, y R, z C, w protected; row 1: all C.
    let mask = 0b11_10_01_00 | 0b10_10_10_10 << 8;
    r.feed(&[
        vcode(CMD_STMASK, 0, 0),
        mask,
        vcode(CMD_STROW, 0, 0),
        10,
        20,
        30,
        40,
        vcode(CMD_STCOL, 0, 0),
        100,
        200,
        300,
        400,
        vcode(CMD_STCYCL, 0, 0x0404),
        vcode(0x7C, 2, 0),
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
    ]);
    assert_eq!(r.qw(0), [1, 20, 100, 0xAAAA_AAAA]);
    assert_eq!(r.qw(1), [200; 4], "row 1 = C1");
    assert_eq!(r.vif.mask, mask);
    assert!(r.vif.idle());
}

#[test]
fn unpack_offset_and_difference_modes() {
    let mut r = VifRig::new(0);
    r.feed(&[
        vcode(CMD_STCYCL, 0, 0x0101),
        vcode(CMD_STROW, 0, 0),
        10,
        20,
        30,
        40,
        vcode(CMD_STMOD, 0, 1),
        vcode(0x6C, 2, 0),
        1,
        1,
        1,
        1,
        2,
        2,
        2,
        2,
    ]);
    assert_eq!(r.qw(0), [11, 21, 31, 41]);
    assert_eq!(r.qw(1), [12, 22, 32, 42]);
    assert_eq!(r.vif.r, [10, 20, 30, 40], "offset mode keeps R");
    r.feed(&[
        vcode(CMD_STMOD, 0, 2),
        vcode(0x6C, 2, 4),
        1,
        1,
        1,
        1,
        2,
        2,
        2,
        2,
    ]);
    assert_eq!(r.qw(4), [11, 21, 31, 41]);
    assert_eq!(r.qw(5), [13, 23, 33, 43]);
    assert_eq!(r.vif.r, [13, 23, 33, 43], "difference mode accumulates");
}

#[test]
fn vif1_double_buffer_and_flg() {
    let mut r = VifRig::new(1);
    r.vu = vu1_with_end_program();
    r.feed(&[
        vcode(CMD_STCYCL, 0, 0x0101),
        vcode(CMD_BASE, 0, 0x10),
        vcode(CMD_OFFSET, 0, 0x20),
        vcode(CMD_ITOP, 0, 0x55),
        vcode(0x6C, 1, 0x8001),
        1,
        2,
        3,
        4,
    ]);
    assert_eq!(r.vif.tops, 0x10);
    assert_eq!(r.qw(0x11), [1, 2, 3, 4]);
    r.feed(&[vcode(CMD_MSCAL, 0, 0)]);
    assert!(r.vu.running());
    assert_eq!((r.vif.top, r.vu.top, r.vu.itop), (0x10, 0x10, 0x55));
    assert_ne!(r.vif.read(R_STAT) & STAT_DBF, 0);
    assert_eq!(r.vif.read(R_TOPS), 0x30);
    r.feed(&[vcode(0x6C, 1, 0x8001), 5, 6, 7, 8]);
    assert_eq!(r.qw(0x31), [5, 6, 7, 8]);
    // MSCAL waits for the running program.
    r.feed(&[vcode(CMD_MSCAL, 0, 0), vcode(CMD_MARK, 0, 9)]);
    assert_ne!(r.vif.read(R_STAT) & STAT_VEW, 0);
    assert_eq!(r.vif.mark, 0);
    r.vu.run(100, &mut aruanps2_vu::NullHost);
    assert!(!r.vu.running());
    r.run();
    assert_eq!(r.vif.mark, 9);
    assert_eq!(r.vu.top, 0x30);
    assert_eq!(r.vif.read(R_TOPS), 0x10, "DBF back to 0");
    // VIF0 has no TOPS: FLG is ignored there.
    let mut v0 = VifRig::new(0);
    v0.feed(&[vcode(CMD_STCYCL, 0, 0x0101), vcode(CMD_BASE, 0, 0x10), vcode(0x6C, 1, 0x8001), 1, 2, 3, 4]);
    assert_eq!(v0.qw(1), [1, 2, 3, 4]);
}

#[test]
fn incomplete_vif_payload_sleeps_until_data_arrives() {
    let mut r = VifRig::new(1);
    r.vu.start(0);
    r.feed(&[vcode(CMD_MPG, 1, 0)]);
    assert!(!r.vif.no_work(), "a wait can finish without new FIFO data");
    r.vu.force_break();
    r.run();
    assert!(!r.vif.idle(), "the command is still visible to STAT");
    assert!(r.vif.no_work());
    r.vif.push_tag([0, 0, 0x11223344, 0x55667788]);
    assert!(!r.vif.no_work());
    r.run();
    assert!(r.vif.idle());
    assert_eq!(r.vu.micro[..8], 0x5566778811223344u64.to_le_bytes());
}

#[test]
fn mpg_bursts_match_single_words_across_micro_wrap_and_command_end() {
    for unit in 0..=1 {
        let mut fast = VifRig::new(unit);
        let mut slow = VifRig::new(unit);
        let last = fast.vu.micro.len() as u32 / 8 - 1;
        let mut stream = vec![vcode(CMD_MPG, 17, last)];
        stream.extend((0..34).map(|i| 0x1234_5678 ^ i * 0x10201));
        stream.push(vcode(CMD_STCYCL, 0, 0x0402));
        for part in stream.chunks(8) {
            fast.feed(part);
            for &w in part { slow.feed(&[w]); }
            assert_eq!(fast.vif, slow.vif);
            assert_eq!(fast.vu.micro, slow.vu.micro);
        }
        assert!(fast.vif.idle());
        assert_eq!(fast.vif.cycle, 0x0402);
        assert_eq!(&fast.vu.micro[..4], &stream[3].to_le_bytes());
    }
}

#[test]
fn mpg_loads_micro_memory_and_waits_for_the_vu() {
    let mut r = VifRig::new(1);
    r.vu.start(0);
    r.feed(&[vcode(CMD_MPG, 2, 4), 0x11, 0x22, 0x33, 0x44]);
    assert_eq!(r.vif.fifo.len(), 4, "MPG waits while the VU runs");
    r.vu.force_break();
    r.run();
    assert!(r.vif.idle());
    let w = |o: usize| u32::from_le_bytes(r.vu.micro[o..o + 4].try_into().unwrap());
    assert_eq!([w(32), w(36), w(40), w(44)], [0x11, 0x22, 0x33, 0x44]);
    let mut vif = Vif::new(0);
    let mut vu = Vu::new(0);
    vif.fifo.extend([vcode(CMD_MPG, 1, 0), 1, 2]);
    let mut env = VifEnv {
        vu: &mut vu,
        path2: None,
        path2_cap: 0,
        p12_busy: false,
        gif_busy: false,
        p3_image: false,
        micro_written: None,
    };
    vif.run(&mut env);
    assert_eq!(env.micro_written, Some((0, 8)), "cache invalidation range");
}

#[test]
fn mscnt_continues_and_flushe_waits() {
    let mut r = VifRig::new(0);
    r.vu.tpc = 7;
    r.feed(&[vcode(CMD_MSCNT, 0, 0)]);
    assert!(r.vu.running());
    assert_eq!(r.vu.tpc, 7);
    r.feed(&[vcode(CMD_FLUSHE, 0, 0), vcode(CMD_MARK, 0, 3)]);
    assert_eq!(r.vif.mark, 0);
    r.vu.force_break();
    r.run();
    assert_eq!(r.vif.mark, 3);
}

#[test]
fn flush_and_flusha_wait_for_the_gif() {
    let mut r = VifRig::new(1);
    r.p12_busy = true;
    r.feed(&[vcode(CMD_FLUSH, 0, 0), vcode(CMD_MARK, 0, 1)]);
    assert_eq!(r.vif.mark, 0);
    assert_ne!(r.vif.read(R_STAT) & STAT_VGW, 0);
    r.p12_busy = false;
    r.run();
    assert_eq!(r.vif.mark, 1);
    r.gif_busy = true;
    r.feed(&[vcode(CMD_FLUSHA, 0, 0), vcode(CMD_MARK, 0, 2)]);
    assert_eq!(r.vif.mark, 1);
    r.gif_busy = false;
    r.run();
    assert_eq!(r.vif.mark, 2);
    r.p12_busy = true;
    r.vu = vu1_with_end_program();
    r.feed(&[vcode(CMD_MSCALF, 0, 0)]);
    assert!(!r.vu.running(), "MSCALF waits for PATH1 / PATH2");
    r.p12_busy = false;
    r.run();
    assert!(r.vu.running());
}

#[test]
fn direct_feeds_path2_and_directhl_waits_for_path3_image() {
    let mut r = VifRig::new(1);
    let mut words = vec![vcode(CMD_DIRECT, 0, 2)];
    words.extend([1, 2, 3, 4, 5, 6, 7, 8]);
    r.feed(&words);
    assert_eq!(
        r.p2.iter().copied().collect::<Vec<_>>(),
        vec![[1, 2, 3, 4], [5, 6, 7, 8]]
    );
    r.p3_image = true;
    r.feed(&[vcode(CMD_DIRECTHL, 0, 1), 9, 9, 9, 9]);
    assert_eq!(r.p2.len(), 2, "DIRECTHL held behind PATH3 IMAGE data");
    r.p3_image = false;
    r.run();
    assert_eq!(r.p2.len(), 3);
    // A full PATH2 queue holds DIRECT back.
    let mut r = VifRig::new(1);
    let n = PATH2_QUEUE_QW as u32 + 2;
    let mut words = vec![vcode(CMD_DIRECT, 0, n)];
    words.extend(std::iter::repeat_n(0, 4 * n as usize));
    r.feed(&words);
    assert_eq!(r.p2.len(), PATH2_QUEUE_QW);
    r.p2.clear();
    r.run();
    assert_eq!(r.p2.len(), 2);
    assert!(r.vif.idle());
    // VIF0 has no PATH2.
    let mut r = VifRig::new(0);
    r.feed(&[vcode(CMD_DIRECT, 0, 1)]);
    assert_ne!(r.vif.read(R_STAT) & STAT_ER1, 0);
}

#[test]
fn ibit_interrupts_and_stalls_until_stc() {
    let mut r = VifRig::new(0);
    r.feed(&[1 << 31 | vcode(CMD_NOP, 0, 0), vcode(CMD_MARK, 0, 4)]);
    assert!(r.vif.irq);
    let st = r.vif.read(R_STAT);
    assert_ne!(st & STAT_INT, 0);
    assert_ne!(st & STAT_VIS, 0);
    assert_eq!(r.vif.mark, 0);
    r.vif.write(R_FBRST, FBRST_STC);
    r.run();
    assert_eq!(r.vif.mark, 4, "what waited in the FIFO goes on");
    // MII masks the interrupt and the stall.
    let mut r = VifRig::new(0);
    r.vif.write(R_ERR, ERR_MII);
    r.feed(&[1 << 31 | vcode(CMD_NOP, 0, 0), vcode(CMD_MARK, 0, 4)]);
    assert!(!r.vif.irq);
    assert_eq!(r.vif.mark, 4);
}

/// Games put an interrupt in the middle of a list for VIF1 and go on with it:
/// what already waits in the FIFO, and what comes during the stop, counts.
#[test]
fn vif1_keeps_what_waits_behind_an_interrupt() {
    let mut r = VifRig::new(1);
    r.feed(&[1 << 31 | vcode(CMD_NOP, 0, 0), vcode(CMD_MARK, 0, 4), vcode(CMD_BASE, 0, 7)]);
    assert!(r.vif.irq && r.vif.stalled());
    r.feed(&[vcode(CMD_ITOP, 0, 9)]);
    assert_eq!((r.vif.mark, r.vif.base, r.vif.itops), (0, 0, 0));
    r.vif.write(R_FBRST, FBRST_STC);
    r.run();
    assert_eq!((r.vif.mark, r.vif.base, r.vif.itops), (4, 7, 9));
}

#[test]
fn mark_stop_forcebreak_and_reset() {
    let mut r = VifRig::new(1);
    r.feed(&[vcode(CMD_MARK, 0, 0xABCD)]);
    assert_ne!(r.vif.read(R_STAT) & STAT_MRK, 0);
    r.vif.write(R_MARK, 0x55);
    assert_eq!(r.vif.read(R_STAT) & STAT_MRK, 0);
    assert_eq!(r.vif.read(R_MARK), 0x55);
    r.vif.write(R_FBRST, FBRST_STP);
    r.feed(&[vcode(CMD_MARK, 0, 1)]);
    assert_ne!(r.vif.read(R_STAT) & STAT_VSS, 0);
    assert_eq!(r.vif.mark, 0x55);
    r.vif.write(R_FBRST, FBRST_STC);
    r.run();
    assert_eq!(r.vif.mark, 1);
    r.vif.write(R_FBRST, FBRST_FBK);
    r.feed(&[vcode(CMD_MARK, 0, 2)]);
    assert_ne!(r.vif.read(R_STAT) & STAT_VFS, 0);
    assert_eq!(r.vif.read(R_STAT) >> 24 & 0x1F, 1, "FQC");
    r.vif.write(R_FBRST, FBRST_RST);
    assert_eq!(r.vif.read(R_STAT), 0);
    assert!(r.vif.idle());
    r.feed(&[vcode(CMD_MSKPATH3, 0, 0x8000)]);
    assert!(r.vif.mskpath3);
}

#[test]
fn vif_state_survives_a_savestate_mid_unpack() {
    let mut r = VifRig::new(1);
    r.feed(&[vcode(CMD_STCYCL, 0, 0x0404), vcode(0x6D, 3, 0), 0x0002_0001]);
    let mut w = aruan_snap::Writer::new();
    r.vif.save(&mut w);
    let mut v2 = Vif::new(1);
    v2.load(&mut aruan_snap::Reader::new(&w.buf)).unwrap();
    assert_eq!(v2, r.vif);
    let mut bad = Vif::new(0);
    assert!(bad.load(&mut aruan_snap::Reader::new(&w.buf)).is_err());
}

// ---- GIF arbitration -------------------------------------------------------

#[test]
fn gif_priority_path1_then_path2_then_path3() {
    let mut g = GifUnit::new();
    let mut gs = Gs::new();
    g.p3.extend(ad_packet(FOGCOL, 3));
    g.p2.extend(ad_packet(FOGCOL, 2));
    g.p1.extend(ad_packet(FOGCOL, 1));
    assert!(g.service(&mut gs));
    assert_eq!(fogcol_writes(&gs), vec![1, 2, 3]);
    assert_eq!(g.owner, 0);
    assert!(!g.busy());
}

#[test]
fn gif_path_owns_the_bus_until_eop() {
    let mut g = GifUnit::new();
    let mut gs = Gs::new();
    g.p3.extend([
        gif_tag(1, false, 0, 1, 0xE),
        ad(FOGCOL, 3),
        gif_tag(1, true, 0, 1, 0xE),
    ]);
    g.service(&mut gs);
    assert_eq!(g.owner, 3);
    g.p1.extend(ad_packet(FOGCOL, 1));
    g.service(&mut gs);
    assert_eq!(fogcol_writes(&gs), vec![3], "PATH1 waits for PATH3's EOP");
    assert_eq!(g.read(GIF_STAT) >> 10 & 3, 3, "APATH");
    assert_ne!(g.read(GIF_STAT) & 1 << 8, 0, "P1Q");
    g.p3.push_back(ad(FOGCOL, 4));
    g.service(&mut gs);
    assert_eq!(fogcol_writes(&gs), vec![3, 4, 1]);
}

#[test]
fn gif_intermittent_mode_lets_paths_in_every_8_image_qwords() {
    for imt in [false, true] {
        let mut g = GifUnit::new();
        let mut gs = Gs::new();
        g.write(GIF_MODE, if imt { MODE_IMT } else { 0 });
        g.p3.push_back(gif_tag(20, true, 2, 1, 0));
        g.p3.extend(std::iter::repeat_n([0u32; 4], 4));
        g.service(&mut gs);
        assert_eq!(g.owner, 3);
        g.p2.extend(ad_packet(FOGCOL, 2));
        g.p3.extend(std::iter::repeat_n([0u32; 4], 4));
        g.service(&mut gs);
        if imt {
            assert_eq!(fogcol_writes(&gs), vec![2]);
            assert_ne!(g.read(GIF_STAT) & 1 << 5, 0, "IP3");
            assert_eq!(g.read(GIF_P3CNT), 12);
        } else {
            assert!(fogcol_writes(&gs).is_empty());
            assert_eq!(g.owner, 3);
        }
        assert!(g.p3_image());
    }
}

#[test]
fn gif_path3_mask_blocks_new_packets_only() {
    let mut g = GifUnit::new();
    let mut gs = Gs::new();
    g.write(GIF_MODE, MODE_M3R);
    g.p3.extend(ad_packet(FOGCOL, 3));
    g.p1.extend(ad_packet(FOGCOL, 1));
    g.service(&mut gs);
    assert_eq!(fogcol_writes(&gs), vec![1]);
    assert_eq!(g.p3.len(), 2);
    g.write(GIF_MODE, 0);
    g.vif_mask = true;
    g.service(&mut gs);
    assert_eq!(g.read(GIF_STAT) & 2, 2, "M3P");
    assert_eq!(fogcol_writes(&gs), vec![1]);
    g.vif_mask = false;
    g.p3.clear();
    g.p3.extend([
        gif_tag(1, false, 0, 1, 0xE),
        ad(FOGCOL, 5),
        gif_tag(1, true, 0, 1, 0xE),
    ]);
    g.service(&mut gs);
    g.vif_mask = true;
    g.p3.push_back(ad(FOGCOL, 6));
    g.service(&mut gs);
    assert_eq!(
        fogcol_writes(&gs),
        vec![1, 5, 6],
        "a started packet finishes"
    );
}

#[test]
fn flusha_does_not_wait_for_masked_path3_data() {
    // Regression (Cold Fear hung at its first scene): it queues textures on
    // PATH3 under the mask, and the VIF1 list opening it starts with FLUSHA.
    let mut g = GifUnit::new();
    let mut gs = Gs::new();
    g.vif_mask = true;
    g.p3.extend([gif_tag(2, true, 0, 1, 0xE), ad(FOGCOL, 3)]);
    g.service(&mut gs);
    assert!(!g.busy(), "a masked queue requests nothing");
    g.vif_mask = false;
    assert!(g.busy(), "an open one does");
    g.service(&mut gs);
    g.vif_mask = true;
    assert!(g.p3.is_empty() && g.busy(), "and so does a started packet");
}

/// VIF1 goes on at the very cycle at which the VU1 program it waits for
/// ends, not at the next multiple of some service interval: one more pair in
/// a program starts the next one exactly one cycle later.
#[test]
fn vif1_goes_on_at_the_end_of_the_vu1_program_it_waits_for() {
    for (threaded, hle) in [(false, false), (true, false), (false, true), (true, true)] {
        let last_pair = |pairs: usize| {
            let mut p = Ps2::new();
            if hle { p.set_hle(Box::new(crate::hle::NoHle)); }
            p.set_vu1_thread(threaded);
            for (i, pair) in p.bus.vu1.micro.chunks_exact_mut(8).take(pairs + 1).enumerate() {
                let upper = if i + 1 == pairs { NOPU | E_BIT } else { NOPU };
                pair[..4].copy_from_slice(&NOPL.to_le_bytes());
                pair[4..].copy_from_slice(&upper.to_le_bytes());
            }
            // Two programs, and more behind them than the FIFO holds.
            let mut q = vec![[vcode(CMD_MSCAL, 0, 0), vcode(CMD_FLUSHE, 0, 0), vcode(CMD_MSCAL, 0, 0), vcode(CMD_FLUSHE, 0, 0)]];
            q.extend([[0; 4]; 64]);
            q.push([vcode(CMD_MARK, 0, 0x1234), 0, 0, 0]);
            for (i, &w) in q.iter().enumerate() { put_qw(&mut p.bus.ram, 0x2_0000 + 16 * i as u32, w); }
            p.bus.write32(PROG, 0x1000_FFFF); // b .
            p.bus.write32(PROG + 4, 0);
            p.ee.jump(0x8000_0000 | PROG);
            p.bus.dmac.write(D_CTRL, CTRL_DMAE);
            p.bus.dmac.write(CH_BASE[CH_VIF1] + MADR, 0x2_0000);
            p.bus.dmac.write(CH_BASE[CH_VIF1] + QWC, q.len() as u32);
            start(&mut p.bus, CH_VIF1, CHCR_DIR);
            p.run_cycles(8192);
            assert_eq!(p.bus.vif1.mark, 0x1234);
            assert!(!p.bus.vu1.running() && p.bus.vu1_end.is_none());
            p.save_state();
            p.bus.vu1.pair_start
        };
        let first = last_pair(300);
        for more in 1..=40 {
            assert_eq!(last_pair(300 + more as usize), first + 2 * more, "threaded {threaded}, built-in kernel {hle}, {more} more");
        }
    }
}

/// A packet VU1 kicks while it holds VIF1 reaches the GS at the clock of its
/// XGKICK, however far VU1 ran on by itself: a polling EE sees its FINISH
/// neither early nor at some later service point, nor the packet queued.
#[test]
fn a_packet_kicked_while_vu1_holds_vif1_comes_at_its_own_time() {
    for threaded in [false, true] {
        let seen = |pairs: usize| {
            let mut p = Ps2::new();
            p.set_vu1_thread(threaded);
            for (i, pair) in p.bus.vu1.micro.chunks_exact_mut(8).take(1001).enumerate() {
                let lower = if i == pairs { 0x8000_06FC } else { NOPL }; // XGKICK vi00
                let upper = if i == 999 { NOPU | E_BIT } else { NOPU };
                pair[..4].copy_from_slice(&lower.to_le_bytes());
                pair[4..].copy_from_slice(&upper.to_le_bytes());
            }
            for (i, q) in ad_packet(0x61, 0).iter().enumerate() {
                put_qw(&mut p.bus.vu1.data, 16 * i as u32, *q);
            }
            let mut q = vec![[vcode(CMD_MSCAL, 0, 0), vcode(CMD_FLUSHE, 0, 0), 0, 0]];
            q.extend([[0; 4]; 64]);
            for (i, &w) in q.iter().enumerate() { put_qw(&mut p.bus.ram, 0x2_0000 + 16 * i as u32, w); }
            let code = [
                0x8D0A_0000u32, // lw t2, 0(t0): GIF_STAT
                0x018A_6025,    // or t4, t4, t2
                0x8D2B_0000,    // lw t3, 0(t1): CSR
                0x316B_0002,    // andi t3, t3, 2: FINISH
                0x1160_FFFB,    // beqz t3, the first lw
                0,
                0x400D_4800,    // mfc0 t5, Count
                0x1000_FFFF,    // b .
                0,
            ];
            for (i, w) in code.iter().enumerate() { p.bus.write32(PROG + 4 * i as u32, *w); }
            p.ee.jump(0x8000_0000 | PROG);
            p.ee.gpr[8] = 0xB000_3020;
            p.ee.gpr[9] = 0xB200_1000;
            p.bus.dmac.write(D_CTRL, CTRL_DMAE);
            p.bus.dmac.write(CH_BASE[CH_VIF1] + MADR, 0x2_0000);
            p.bus.dmac.write(CH_BASE[CH_VIF1] + QWC, q.len() as u32);
            start(&mut p.bus, CH_VIF1, CHCR_DIR);
            p.run_cycles(8192);
            assert!(!p.bus.vu1.running());
            assert_eq!(p.ee.gpr[12] as u32 & 1 << 8, 0, "threaded {threaded}: P1Q seen before the kick");
            assert_ne!(p.ee.gpr[13] as u32, 0, "FINISH seen");
            p.ee.gpr[13] as i64
        };
        let first = seen(300);
        for more in 1..=80 {
            let late = seen(300 + more) - first - more as i64;
            // The polling loop takes six cycles.
            assert!(late.abs() <= 6, "threaded {threaded}, {more} more pairs: {late} cycles off");
        }
    }
}

/// A force break stops VU1 where the machine is: a packet it would have
/// kicked later never comes, even if VU1 had run on that far already.
#[test]
fn a_force_break_drops_the_packets_vu1_had_not_kicked_yet() {
    let drawn = |(threaded, jit): (bool, bool), pairs: usize| {
        let mut p = Ps2::new();
        p.set_recompilers(jit);
        p.set_vu1_thread(threaded);
        for (i, pair) in p.bus.vu1.micro.chunks_exact_mut(8).take(1001).enumerate() {
            let lower = if i == pairs { 0x8000_06FC } else { NOPL }; // XGKICK vi00
            let upper = if i == 999 { NOPU | E_BIT } else { NOPU };
            pair[..4].copy_from_slice(&lower.to_le_bytes());
            pair[4..].copy_from_slice(&upper.to_le_bytes());
        }
        for (i, q) in ad_packet(FOGCOL, 0x123).iter().enumerate() {
            put_qw(&mut p.bus.vu1.data, 16 * i as u32, *q);
        }
        let mut q = vec![[vcode(CMD_MSCAL, 0, 0), vcode(CMD_FLUSHE, 0, 0), 0, 0]];
        q.extend([[0; 4]; 64]);
        for (i, &w) in q.iter().enumerate() { put_qw(&mut p.bus.ram, 0x2_0000 + 16 * i as u32, w); }
        let code = [
            0x2529_FFFFu32, // addiu t1, t1, -1
            0x1520_FFFE,    // bnez t1, back
            0,
            0x48C8_E000,    // ctc2 t0, FBRST
            0x1000_FFFF,    // b .
            0,
        ];
        for (i, w) in code.iter().enumerate() { p.bus.write32(PROG + 4 * i as u32, *w); }
        p.ee.jump(0x8000_0000 | PROG);
        p.ee.r.cop0[aruanps2_ee::reg::STATUS] |= 1 << 30; // CU2
        p.ee.gpr[8] = (FB_FB << 8) as _;
        p.ee.gpr[9] = 200;
        p.bus.dmac.write(D_CTRL, CTRL_DMAE);
        p.bus.dmac.write(CH_BASE[CH_VIF1] + MADR, 0x2_0000);
        p.bus.dmac.write(CH_BASE[CH_VIF1] + QWC, q.len() as u32);
        start(&mut p.bus, CH_VIF1, CHCR_DIR);
        p.run_cycles(4096);
        assert_eq!(p.bus.vpu_stop[1], VPU_STOP_F, "the break came in the middle: threaded={threaded} jit={jit} kick_pair={pairs}");
        assert!(!p.bus.vu1.running());
        p.bus.gs.regs[FOGCOL as usize] == 0x123
    };
    let last = [(false, false), (true, false), (false, true), (true, true)].map(|how| {
        let drawn: Vec<bool> = (100..990).step_by(5).map(|n| drawn(how, n)).collect();
        let n = drawn.iter().take_while(|&&d| d).count();
        assert!(n > 0 && n < drawn.len() && drawn[n..].iter().all(|&d| !d), "(threaded, recompiled) {how:?}: {drawn:?}");
        n
    });
    assert!((90..=98).contains(&last[0]) && last.iter().all(|&n| n == last[0]), "{last:?}");
}

/// A plain packet does not stop the machine, but an EE that looks at the
/// GIF's registers finds it at the clock of its XGKICK all the same.
#[test]
fn the_ee_finds_a_plain_packet_in_the_gif_registers_on_time() {
    for (threaded, jit) in [(false, false), (true, false), (false, true), (true, true)] {
        let seen = |pairs: usize| {
            let mut p = Ps2::new();
            p.set_recompilers(jit);
            p.set_vu1_thread(threaded);
            for (i, pair) in p.bus.vu1.micro.chunks_exact_mut(8).take(1001).enumerate() {
                let lower = if i == pairs { 0x8000_06FC } else { NOPL }; // XGKICK vi00
                let upper = if i == 999 { NOPU | E_BIT } else { NOPU };
                pair[..4].copy_from_slice(&lower.to_le_bytes());
                pair[4..].copy_from_slice(&upper.to_le_bytes());
            }
            for (i, q) in ad_packet(FOGCOL, 0x123).iter().enumerate() {
                put_qw(&mut p.bus.vu1.data, 16 * i as u32, *q);
            }
            let mut q = vec![[vcode(CMD_MSCAL, 0, 0), vcode(CMD_FLUSHE, 0, 0), 0, 0]];
            q.extend([[0; 4]; 64]);
            for (i, &w) in q.iter().enumerate() { put_qw(&mut p.bus.ram, 0x2_0000 + 16 * i as u32, w); }
            let code = [
                0x8D2B_0000u32, // lw t3, 0(t1): GIF_TAG0
                0,
                0,
                0x1160_FFFC,    // beqz t3, the lw
                0,
                0x400D_4800,    // mfc0 t5, Count
                0x1000_FFFF,    // b .
                0,
            ];
            for (i, w) in code.iter().enumerate() { p.bus.write32(PROG + 4 * i as u32, *w); }
            p.ee.jump(0x8000_0000 | PROG);
            p.ee.gpr[9] = 0xB000_3040;
            p.bus.dmac.write(D_CTRL, CTRL_DMAE);
            p.bus.dmac.write(CH_BASE[CH_VIF1] + MADR, 0x2_0000);
            p.bus.dmac.write(CH_BASE[CH_VIF1] + QWC, q.len() as u32);
            start(&mut p.bus, CH_VIF1, CHCR_DIR);
            p.run_cycles(8192);
            assert_eq!(p.bus.gs.regs[FOGCOL as usize], 0x123);
            assert_ne!(p.ee.gpr[13] as u32, 0, "the tag seen");
            p.ee.gpr[13] as i64
        };
        let first = seen(300);
        for more in 1..=80 {
            let late = seen(300 + more) - first - more as i64;
            // The polling loop takes five cycles.
            assert!(late.abs() <= 5, "threaded {threaded}, recompiled {jit}, {more} more pairs: {late} cycles off");
        }
    }
}

#[test]
fn texture_data_handed_over_early_takes_its_time_and_survives_a_state() {
    const N: u32 = 1000;
    let mut p = Ps2::new();
    let mut q = vec![[0, 0, 0, vcode(CMD_DIRECT, 0, N + 6)]];
    q.extend(gs_packet(
        &[
            (gs::BITBLTBUF, 10 << 48), // to page 0, width 10, CT32
            (gs::TRXPOS, 0),
            (gs::TRXREG, 40 | 100 << 32),
            (gs::TRXDIR, 0),
        ],
        &(0..N).map(|i| data(i * 4)).collect::<Vec<_>>(),
    ));
    q.push([vcode(CMD_MARK, 0, 0x1234), 0, 0, 0]);
    for (i, &w) in q.iter().enumerate() { put_qw(&mut p.bus.ram, 0x2_0000 + 16 * i as u32, w); }
    p.bus.write32(PROG, 0x1000_FFFF); // b .
    p.bus.write32(PROG + 4, 0);
    p.ee.jump(0x8000_0000 | PROG);
    p.bus.dmac.write(D_CTRL, CTRL_DMAE);
    p.bus.dmac.write(CH_BASE[CH_VIF1] + MADR, 0x2_0000);
    p.bus.dmac.write(CH_BASE[CH_VIF1] + QWC, q.len() as u32);
    start(&mut p.bus, CH_VIF1, CHCR_DIR);
    let from = p.ee.cycles;
    p.run_cycles(400);
    assert!(p.bus.dmac.fed != 0, "most of it is over already");
    let state = p.save_state();
    let mut again = Ps2::new();
    again.load_state(&state).unwrap();
    let mut ends = Vec::new();
    for p in [&mut p, &mut again] {
        while p.bus.vif1.mark == 0 {
            p.run_cycles(16);
            assert!(p.ee.cycles - from < 8 * N as u64);
        }
        ends.push(p.ee.cycles - from);
        p.run_cycles(64);
        assert!(!p.bus.dmac.ch[CH_VIF1].running() && p.bus.dmac.fed == 0);
        let got = p.bus.gs.decode_area(0, 10, gs::PSMCT32, 40, 100);
        // Red and blue change places on the way to the screen.
        assert!(got.iter().zip(0u32..).all(|(&v, i)| v == i.to_be() >> 8), "{:08X?}", &got[..4]);
        assert_eq!(got.len(), 4 * N as usize);
    }
    // One quadword a bus clock (two EE cycles), as if moved piecewise.
    let least = 2 * q.len() as u64;
    assert!((least..least + 200).contains(&ends[0]), "{} of {least}", ends[0]);
    assert_eq!(ends[0], ends[1]);
}

#[test]
fn the_dma_has_nothing_to_do_while_vu1_holds_every_channel() {
    let mut b = dma_bus();
    b.vu1 = vu1_with_end_program();
    b.vu1.start(0);
    b.vif1.push([vcode(CMD_FLUSHE, 0, 0), 0, 0, 0]);
    crate::machine::vif_run(&mut b, 1);
    let mut s = spr();
    for c in [CH_VIF1, CH_GIF] {
        b.dmac.write(CH_BASE[c] + MADR, 0x2000);
        b.dmac.write(CH_BASE[c] + QWC, 100);
    }
    start(&mut b, CH_VIF1, CHCR_DIR);
    run_dma(&mut b, &mut s);
    assert!(b.dma_held_by_vu1());
    // PATH3 data goes on unless the mask holds it behind a full FIFO.
    start(&mut b, CH_GIF, CHCR_DIR);
    assert!(!b.dma_held_by_vu1());
    b.gif.vif_mask = true;
    assert!(!b.dma_held_by_vu1(), "its FIFO still has room");
    run_dma(&mut b, &mut s);
    assert!(b.dma_held_by_vu1());
    b.gif.vif_mask = false;
    assert!(!b.dma_held_by_vu1());
    b.gif.vif_mask = true;
    b.dmac.write(CH_BASE[CH_SPR_FROM] + QWC, 4);
    start(&mut b, CH_SPR_FROM, 0);
    assert!(!b.dma_held_by_vu1(), "a scratchpad copy needs the bus");
}

#[test]
fn gif_pause_reset_and_signal_stall() {
    let mut g = GifUnit::new();
    let mut gs = Gs::new();
    g.write(GIF_CTRL, CTRL_PSE);
    g.p3.extend(ad_packet(FOGCOL, 3));
    assert!(!g.service(&mut gs));
    assert_eq!(g.read(GIF_STAT) & 1 << 3, 1 << 3);
    g.write(GIF_CTRL, CTRL_RST);
    assert!(g.p3.is_empty());
    g.p3.extend([
        gif_tag(3, true, 0, 1, 0xE),
        ad(SIGNAL, 1),
        ad(SIGNAL, 2),
        ad(FOGCOL, 7),
    ]);
    g.service(&mut gs);
    assert!(gs.stalled());
    assert!(fogcol_writes(&gs).is_empty(), "held SIGNAL stops the GIF");
    gs.priv_write(gs::P_CSR, gs::CSR_SIGNAL);
    g.service(&mut gs);
    assert_eq!(fogcol_writes(&gs), vec![7]);
}

#[test]
fn gif_tag_registers_and_counters() {
    let mut g = GifUnit::new();
    let mut gs = Gs::new();
    let t = gif_tag(3, true, 0, 2, 0xEE);
    g.p3.extend([t, ad(FOGCOL, 1)]);
    g.service(&mut gs);
    assert_eq!(
        [
            g.read(GIF_TAG0),
            g.read(GIF_TAG1),
            g.read(GIF_TAG2),
            g.read(GIF_TAG3)
        ],
        t
    );
    assert_eq!(g.read(GIF_CNT) & 0x7FFF, 3, "5 registers left = 3 loops");
    assert_eq!(g.read(GIF_CNT) >> 16 & 0xF, 1);
    assert_eq!(g.read(GIF_STAT) >> 10 & 3, 3);
}

#[test]
fn xgkick_copies_the_packet_to_eop_with_wrap() {
    let mut g = GifUnit::new();
    let mut vu = Vu::new(1);
    let nq = (vu.data.len() / 16) as u32;
    let put = |vu: &mut Vu, q: u32, v: [u32; 4]| put_qw(&mut vu.data, (q % nq) * 16, v);
    put(&mut vu, nq - 1, gif_tag(1, false, 0, 1, 0xE));
    put(&mut vu, 0, ad(FOGCOL, 9));
    put(&mut vu, 1, gif_tag(1, true, 1, 2, 0xFA));
    put(&mut vu, 2, [5, 6, 7, 8]);
    put(&mut vu, 3, [0xDEAD; 4]);
    g.xgkick(&vu.data, (nq - 1) as u16);
    assert_eq!(g.p1.len(), 4, "tag, A+D, tag, one REGLIST quadword");
    let mut gs = Gs::new();
    g.service(&mut gs);
    assert_eq!(fogcol_writes(&gs), vec![9]);
    assert_eq!(
        gs.regs[gs::FOG as usize],
        5 | 6 << 32,
        "REGLIST: FOG then NOP"
    );
}

// ---- SIF -------------------------------------------------------------------

#[test]
fn sif_registers_set_and_clear_from_each_side() {
    let mut s = Sif::new();
    s.ee_write(SIF_MSCOM, 0x1234);
    s.ee_write(SIF_SMCOM, 0x9999);
    assert_eq!(s.iop_read(SIF_MSCOM), 0x1234);
    assert_eq!(s.ee_read(SIF_SMCOM), 0);
    s.iop_write(SIF_SMCOM, 0x5678);
    assert_eq!(s.ee_read(SIF_SMCOM), 0x5678);
    s.ee_write(SIF_MSFLG, 0b0101);
    s.ee_write(SIF_MSFLG, 0b0010);
    assert_eq!(s.iop_read(SIF_MSFLG), 0b0111);
    s.iop_write(SIF_MSFLG, 0b0001);
    assert_eq!(s.ee_read(SIF_MSFLG), 0b0110);
    s.iop_write(SIF_SMFLG, 0b1100);
    s.ee_write(SIF_SMFLG, 0b0100);
    assert_eq!(s.ee_read(SIF_SMFLG), 0b1000);
    s.ee_write(SIF_BD6, 7);
    assert_eq!(s.iop_read(SIF_BD6), 7);
    let mut b = Bus::new();
    b.write32(0x1000_F220, 3);
    assert_eq!(b.read32(0x1000_F220), 3);
    assert_eq!(b.sif.msflg, 3);
}

fn iop_ctx<'a>(sif: &'a mut Sif, pads: &'a mut [Pad; 2]) -> IopCtx<'a> {
    IopCtx {
        ee_ram: &[],
        sif,
        rom: &[],
        rom1: &[],
        rom2: &[],
        cdvd: None,
        disc: None,
        pads,
    }
}

#[test]
fn sif1_carries_ee_data_into_iop_memory() {
    let mut b = dma_bus();
    let mut s = spr();
    // The IOP tag rides in words 0-1 of the block's first quadword, sent
    // as data (TTE off), as the boot ROM's kernel sends it.
    put_qw(&mut b.ram, 0x1000, tag(TAG_END, 3, 0, false, [0, 0]));
    put_qw(&mut b.ram, 0x1010, [0x8000 | SIF_TAG_END, 8, 0, 0]);
    put_qw(&mut b.ram, 0x1020, data(1));
    put_qw(&mut b.ram, 0x1030, data(5));
    b.dmac.write(CH_BASE[CH_SIF1] + TADR, 0x1000);
    start(&mut b, CH_SIF1, MOD_CHAIN << 2 | CHCR_DIR);
    run_dma(&mut b, &mut s);
    assert_eq!(b.sif.fifo1.len(), 12);
    assert!(!b.dmac.ch[CH_SIF1].running());
    let mut iop = RealIop::new();
    let mut pads = [Pad::new(), Pad::new()];
    let mut ctx = iop_ctx(&mut b.sif, &mut pads);
    {
        let mut v = IopView {
            hw: &mut iop.hw,
            ctx: &mut ctx,
        };
        v.write32(IOP_DICR2, 1 << (16 + 3));
        v.write32(IOP_DICR, 1 << 23);
        v.write32(0x1F80_1530 + 8, IOP_CHCR_START);
    }
    iop.hw.dma_run(&mut ctx);
    assert_eq!(get_qw(&iop.hw.ram, 0x8000), data(1));
    assert_eq!(get_qw(&iop.hw.ram, 0x8010), data(5));
    assert_eq!(iop.hw.dma.ch[IOP_CH_SIF1].chcr & IOP_CHCR_START, 0);
    assert_ne!(iop.hw.dma.dicr2 & 1 << (24 + 3), 0);
    assert_ne!(iop.hw.intc.stat & 1 << IOP_INT_DMA, 0);
}

#[test]
fn sif0_carries_iop_data_into_ee_memory() {
    let mut b = dma_bus();
    let mut s = spr();
    let mut iop = RealIop::new();
    let ee_tag = tag(TAG_END, 1, 0x5000, false, [0, 0]);
    put_qw(
        &mut iop.hw.ram,
        0x100,
        [0x9000 | SIF_TAG_END, 4, ee_tag[0], ee_tag[1]],
    );
    put_qw(&mut iop.hw.ram, 0x9000, data(42));
    let mut pads = [Pad::new(), Pad::new()];
    {
        let mut ctx = iop_ctx(&mut b.sif, &mut pads);
        let mut v = IopView {
            hw: &mut iop.hw,
            ctx: &mut ctx,
        };
        v.write32(0x1F80_1520 + 0xC, 0x100);
        v.write32(0x1F80_1520 + 8, IOP_CHCR_START | IOP_CHCR_TAG_FIRST | 1);
        iop.hw.dma_run(&mut ctx);
    }
    assert_eq!(b.sif.fifo0.len(), 8);
    start(&mut b, CH_SIF0, MOD_CHAIN << 2);
    run_dma(&mut b, &mut s);
    assert_eq!(get_qw(&b.ram, 0x5000), data(42));
    assert!(!b.dmac.ch[CH_SIF0].running());
    assert_ne!(b.dmac.stat & 1 << CH_SIF0, 0);
}

#[cfg(target_arch="x86_64")]
#[test]
fn idle_window_is_bounded_by_timer_and_pending_io() {
    let mut iop=RealIop::new();
    iop.set_recompiler(true);
    iop.cpu.pc=0x1000;
    iop.cpu.next_pc=0x1004;
    iop.hw.ram[0x1000..0x1004].copy_from_slice(&0x1000ffffu32.to_le_bytes());
    iop.hw.timers[0].target=45;
    iop.hw.timers[0].mode=TM_IRQ_TARGET;
    assert_eq!(iop.idle_cycles(),45);
    iop.hw.timers_advance(32);
    assert_eq!(iop.idle_cycles(),13);
    iop.hw.intc.ctrl=1;
    iop.hw.intc.mask=1<<IOP_INT_RTC0;
    iop.hw.timers_advance(16);
    assert_eq!(iop.idle_cycles(),0);
    iop.hw.intc.stat=0;
    iop.hw.ram[0x1004]=1;
    assert_eq!(iop.idle_cycles(),0);
}

#[cfg(target_arch="x86_64")]
#[test]
fn scheduled_idle_clock_flushes_before_timer_or_code_change() {
    let mut iop=RealIop::new();
    let mut sif=Sif::new();
    let mut pads=[Pad::new(),Pad::new()];
    let mut cd=crate::cdvd::Cdvd::default();
    cd.advance(0,None);
    let mut ctx=iop_ctx(&mut sif,&mut pads);
    ctx.cdvd=Some(&mut cd);
    iop.set_recompiler(true);
    iop.cpu.pc=0x1000;
    iop.cpu.next_pc=0x1004;
    iop.hw.ram[0x1000..0x1004].copy_from_slice(&0x1000ffffu32.to_le_bytes());
    iop.hw.timers[0].target=45;
    iop.hw.timers[0].mode=TM_IRQ_TARGET;
    for end in [15,32] {
        iop.scheduled(end,&mut ctx);
        assert_eq!(iop.cpu.cycles,end);
        assert_eq!(iop.idle_cycles(),45-end);
    }
    iop.scheduled(48,&mut ctx);
    assert_eq!(iop.hw.timers[0].count,48);
    assert_ne!(iop.hw.intc.stat & (1<<IOP_INT_RTC0),0);
    iop.scheduled(64,&mut ctx);
    iop.hw.ram[0x1000..0x1004].fill(0);
    iop.scheduled(68,&mut ctx);
    assert_eq!(iop.hw.timers[0].count,68);
    assert_eq!(iop.cpu.pc,0x1010);
}

#[test]
fn iop_intc_timers_and_ram_mirrors() {
    let mut iop = RealIop::new();
    let mut sif = Sif::new();
    let mut pads = [Pad::new(), Pad::new()];
    let mut ctx = iop_ctx(&mut sif, &mut pads);
    let mut v = IopView {
        hw: &mut iop.hw,
        ctx: &mut ctx,
    };
    v.write32(0x10, 0xAABB_CCDD);
    assert_eq!(v.read32(0x20_0010), 0xAABB_CCDD, "2 MiB mirror");
    v.write32(IOP_I_MASK, 1 << IOP_INT_RTC0);
    v.write32(IOP_I_CTRL, 1);
    v.write32(0x1F80_1108, 100);
    v.write32(0x1F80_1104, TM_IRQ_TARGET | TM_ZRET);
    assert!(!v.irq_pending());
    iop.hw.timers_advance(100);
    let mut v = IopView {
        hw: &mut iop.hw,
        ctx: &mut ctx,
    };
    assert!(v.irq_pending());
    assert_eq!(v.read32(0x1F80_1100), 0, "reset on target");
    assert_ne!(v.read32(0x1F80_1104) & TM_TARGET, 0);
    assert_eq!(v.read32(0x1F80_1104) & TM_TARGET, 0, "read clears");
    v.write32(IOP_I_STAT, !(1 << IOP_INT_RTC0));
    assert!(!v.irq_pending(), "write 0 acknowledges");
    v.write32(IOP_I_CTRL, 1);
    assert_eq!(v.read32(IOP_I_CTRL), 1);
    assert_eq!(v.read32(IOP_I_CTRL), 0, "I_CTRL read clears");
    v.write8(0x1F80_0001, 0x5A);
    assert_eq!(v.read32(0x1F80_0000), 0x5A00, "scratchpad byte store");
    let mut side: Box<dyn IopSide> = Box::new(RealIop::new());
    side.vblank(true);
    let mut w = aruan_snap::Writer::new();
    side.save(&mut w);
    let mut c = side.clone_box();
    c.load(&mut aruan_snap::Reader::new(&w.buf)).unwrap();
    assert!(c.report().contains("IOP INTC stat 00000001"));
}

// ---- COP2 wiring -----------------------------------------------------------

#[test]
fn cop2_system_registers_and_transfers() {
    let mut b = Bus::new();
    b.vu1 = vu1_with_end_program();
    b.qmtc2(5, 0x4444_3333_2222_1111);
    assert_eq!(b.qmfc2(5), 0x4444_3333_2222_1111);
    b.qmtc2(0, 1);
    assert_eq!(b.qmfc2(0) >> 96, 0x3F80_0000, "VF00 is constant");
    b.ctc2(3, 77);
    assert_eq!(b.cfc2(3), 77);
    b.ctc2(COP2_FBRST, FB_DE << 8 | FB_TE);
    assert!(b.vu1.de && b.vu0.te);
    assert_eq!(b.cfc2(COP2_FBRST), FB_DE << 8 | FB_TE);
    b.ctc2(COP2_CMSAR1, 0);
    assert!(b.vu1.running());
    assert_eq!(b.cfc2(COP2_VPU_STAT) & 1 << 8, 1 << 8, "VBS1");
    assert!(b.kick);
    b.ctc2(COP2_FBRST, FB_FB << 8);
    assert!(!b.vu1.running());
    assert_eq!(b.cfc2(COP2_VPU_STAT) >> 8 & 0xF, 8, "VFS1");
    b.vu0.start(0);
    assert!(b.cop2_busy());
    assert!(b.bc2());
    b.ctc2(COP2_FBRST, FB_RS);
    assert!(!b.vu0.running());
    b.ctc2(COP2_FBRST, FB_DE << 8 | FB_TE);
    b.ctc2(COP2_FBRST, u32::MAX);
    assert_eq!(b.cfc2(COP2_FBRST), 0);
}

#[test]
fn vu1_xgkick_draws_through_path1() {
    let mut p = Ps2::new();
    let xgkick_vi1 = 0x40 << 25 | 1 << 11 | (0x6C >> 2) << 6 | 0x3C;
    let prog = [(NOPU, xgkick_vi1), (NOPU | E_BIT, NOPL), (NOPU, NOPL)];
    for (i, (u, l)) in prog.iter().enumerate() {
        p.bus.vu1.micro[i * 8..i * 8 + 4].copy_from_slice(&l.to_le_bytes());
        p.bus.vu1.micro[i * 8 + 4..i * 8 + 8].copy_from_slice(&u.to_le_bytes());
    }
    for (i, q) in ad_packet(FOGCOL, 0x123).iter().enumerate() {
        put_qw(&mut p.bus.vu1.data, 16 * i as u32, *q);
    }
    p.ee.jump(0x8000_0000 | PROG);
    p.bus.ctc2(COP2_CMSAR1, 0);
    p.run_cycles(2000);
    assert!(!p.bus.vu1.running());
    assert_eq!(p.bus.gs.regs[FOGCOL as usize], 0x123);
}

#[test]
fn path1_captures_the_store_after_xgkick() {
    for jit in [false, true] {
        let mut p = Ps2::new();
        p.set_recompilers(jit);
        let vu = &mut p.bus.vu1;
        let sq = 1 << 25 | 15 << 21 | 2 << 11 | 1; // SQ vf02, 1(vi00)
        let prog = [(NOPU, 0x8000_06FCu32), (NOPU | E_BIT, sq), (NOPU, NOPL)];
        for (pair, (upper, lower)) in vu.micro.chunks_exact_mut(8).zip(prog) {
            pair[..4].copy_from_slice(&lower.to_le_bytes());
            pair[4..].copy_from_slice(&upper.to_le_bytes());
        }
        let packet = ad_packet(FOGCOL, 0x123);
        put_qw(&mut vu.data, 0, packet[0]);
        vu.vf[2] = packet[1];
        p.ee.jump(0x8000_0000 | PROG);
        p.bus.ctc2(COP2_CMSAR1, 0);
        p.run_cycles(2000);
        assert_eq!(p.bus.gs.regs[FOGCOL as usize], 0x123, "jit={jit}");
    }
}

#[test]
fn vu_debug_break_raises_its_intc_line() {
    let mut p = Ps2::new();
    let d_bit = 1 << 28;
    let prog = [(NOPU | d_bit, NOPL), (NOPU | E_BIT, NOPL), (NOPU, NOPL)];
    for (i, (u, l)) in prog.iter().enumerate() {
        p.bus.vu1.micro[i * 8..i * 8 + 4].copy_from_slice(&l.to_le_bytes());
        p.bus.vu1.micro[i * 8 + 4..i * 8 + 8].copy_from_slice(&u.to_le_bytes());
    }
    p.ee.jump(0x8000_0000 | PROG);
    p.bus.ctc2(COP2_FBRST, FB_DE << 8);
    p.bus.ctc2(COP2_CMSAR1, 0);
    p.run_cycles(1000);
    assert_ne!(p.bus.intc.stat & 1 << INT_VU1, 0);
    assert_eq!(p.bus.cfc2(COP2_VPU_STAT) >> 8 & 0xF, 2, "VDS1");
}

#[test]
fn vif1_samples_short_packets_before_the_ee_reuses_the_buffer() {
    let mut p = Ps2::new();
    put_qw(&mut p.bus.ram, 0x2000, [vcode(CMD_MARK, 0, 0x1234), 0, 0, 0]);
    p.bus.dmac.write(D_CTRL, CTRL_DMAE);
    p.bus.dmac.write(CH_BASE[CH_VIF1] + MADR, 0x2000);
    p.bus.dmac.write(CH_BASE[CH_VIF1] + QWC, 1);
    start(&mut p.bus, CH_VIF1, CHCR_DIR);
    p.ee.jump(0x8000_0000 | PROG);
    p.ee.gpr[1] = 0x80002000;
    p.bus.write32(PROG + 64 * 4, 0xac200000); // sw zero,0(r1)
    p.run_cycles(128);
    assert_eq!(p.bus.read32(0x2000), 0);
    assert_eq!(p.bus.vif1.mark, 0x1234);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn sleeping_sif0_preserves_state_during_vector_iop_overlap() {
    fn run(threaded: bool) -> Vec<u8> {
        let mut p = Ps2::new();
        p.set_recompilers(true);
        p.vu_iop_overlap = threaded;
        p.vu_overlap = false;
        for (i, pair) in p.bus.vu1.micro.chunks_exact_mut(8).take(260).enumerate() {
            let upper = if i == 256 { NOPU | E_BIT } else { NOPU };
            pair[..4].copy_from_slice(&NOPL.to_le_bytes());
            pair[4..].copy_from_slice(&upper.to_le_bytes());
        }
        p.bus.vu1.start(0);
        p.bus.dmac.write(D_CTRL, CTRL_DMAE);
        start(&mut p.bus, CH_SIF0, MOD_CHAIN << 2);
        p.ee.jump(0x8000_0000 | PROG);
        p.run_cycles(1024);
        assert!(p.bus.dmac.ch[CH_SIF0].running());
        assert!(!p.bus.vu1.running());
        p.save_state()
    }
    assert!(run(true) == run(false));
}

#[cfg(target_arch = "x86_64")]
#[test]
fn noninterlocked_transfers_follow_older_vu0_stores() {
    for compiled in [false, true] {
        let mut p = Ps2::new();
        p.set_recompilers(compiled);
        let vu = &mut p.bus.vu0;
        vu.vi[1] = 8;
        vu.vf[1] = [42; 4];
        // SQI.xyzw vf1,(vi1++) twice, both before the EE transfers.
        let sqi = 0x81E1_0B7Du32;
        for (i, pair) in vu.micro.chunks_exact_mut(8).take(16).enumerate() {
            let lower = if i < 2 { sqi } else { NOPL };
            let upper = if i == 14 { NOPU | E_BIT } else { NOPU };
            pair[..4].copy_from_slice(&lower.to_le_bytes());
            pair[4..].copy_from_slice(&upper.to_le_bytes());
        }
        vu.start(0);
        p.bus.write32(PROG + 16, 0x48A2_0800); // QMTC2 r2,vf1
        p.bus.write32(PROG + 20, 0x48C3_0800); // CTC2 r3,vi1
        p.ee.cop0[aruanps2_ee::reg::STATUS] = crate::kernel::STATUS_GAME;
        p.ee.jump(0x8000_0000 | PROG);
        p.ee.gpr[2] = 99;
        p.ee.gpr[3] = 16;
        p.run_cycles(10);
        let vu = &p.bus.vu0;
        assert!(vu.running(), "the transfers must not wait for E");
        assert_eq!(vu.vi[1], 16);
        assert_eq!(vu.vf[1][0], 99);
        for q in [8, 9] {
            assert_eq!(vu.data[q * 16..q * 16 + 4], 42u32.to_le_bytes());
        }
    }
}

/// VCALLMS starts the program at the EE's own cycle, wherever in a service
/// interval that is, and the interval goes on: Jak and Daxter starts 22,000
/// programs in a field, each of which used to call on every device.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_vu0_program_begins_with_its_vcallms() {
    let run = |compiled: bool, lead: u32| {
        let mut p = Ps2::new();
        p.set_recompilers(compiled);
        for (i, pair) in p.bus.vu0.micro.chunks_exact_mut(8).take(62).enumerate() {
            // IADDIU vi1,vi1,1: the program counts its own cycles.
            pair[..4].copy_from_slice(&if i < 60 { 0x1001_0801u32 } else { NOPL }.to_le_bytes());
            pair[4..].copy_from_slice(&if i == 60 { NOPU | E_BIT } else { NOPU }.to_le_bytes());
        }
        let addiu = 0x2529_0001; // $9 += 1
        let mut code = vec![addiu; lead as usize];
        code.push(0x4A00_0038); // VCALLMS 0
        code.extend([addiu; 9]);
        code.push(0x4842_0800); // CFC2 $2,vi1
        code.extend([addiu; 200]);
        for (i, w) in code.iter().enumerate() { p.bus.write32(PROG + 4 * i as u32, *w); }
        p.ee.cop0[aruanps2_ee::reg::STATUS] = crate::kernel::STATUS_GAME;
        p.ee.jump(0x8000_0000 | PROG);
        // Up to and with the VCALLMS: the next interval clears the mark.
        p.run_cycles(lead as u64 + 1);
        assert!(p.bus.vu0.running());
        assert!(!p.bus.kick, "the program's start ended the interval");
        p.run_cycles(104);
        assert!(!p.bus.vu0.running());
        p.ee.gpr[2] as u32
    };
    let want = run(false, 0);
    assert!((7..=10).contains(&want), "counted {want}");
    for lead in [0, 1, 40, 400] {
        for compiled in [false, true] {
            assert_eq!(run(compiled, lead), want, "after {lead} instructions, compiled: {compiled}");
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn interlocked_read_resumes_at_vu0_end_inside_the_service_interval() {
    for compiled in [false, true] {
        let mut p = Ps2::new();
        p.set_recompilers(compiled);
        for (i, pair) in p.bus.vu0.micro.chunks_exact_mut(8).take(7).enumerate() {
            pair[..4].copy_from_slice(&NOPL.to_le_bytes());
            let upper = if i == 5 { NOPU | E_BIT } else { NOPU };
            pair[4..].copy_from_slice(&upper.to_le_bytes());
        }
        p.bus.vu0.start(0);
        p.bus.write32(PROG, 0x4842_E801); // CFC2.I VPU_STAT
        p.bus.write32(PROG + 4, 0x2404_0001);
        p.ee.cop0[aruanps2_ee::reg::STATUS] = crate::kernel::STATUS_GAME;
        p.ee.jump(0x8000_0000 | PROG);
        p.run_cycles(9);
        assert_eq!(p.ee.gpr[4], 1);
        assert_eq!(p.ee.gpr[2] & 1, 0);
        assert_eq!(p.ee.pc, 0x8000_0000 | (PROG + 8));
    }
}

/// VU1 runs beside the EE on the worker thread while the EE polls VPU-STAT
/// (`cfc2 $2, 29`, the way games wait for a microprogram): the poll still
/// ends when VU1 completes and the stop is retired, and the emulated state
/// depends on emulated inputs only (two machines run the same bytes).
#[test]
fn vu1_runs_beside_the_ee_while_the_ee_polls() {
    fn run(threaded: bool) -> (Vec<u8>, bool, u32, u32, u64) {
        let mut p = Ps2::new();
        #[cfg(target_arch = "x86_64")]
        {
            p.vu_overlap = threaded;
            p.vu_iop_overlap = false;
        }
        // Portable execution still checks polling and deterministic state.
        #[cfg(not(target_arch = "x86_64"))]
        let _ = threaded;
        const PAIRS: usize = 1500;
        assert!((PAIRS + 1) * 8 <= p.bus.vu1.micro.len());
        for (i, pair) in p.bus.vu1.micro.chunks_exact_mut(8).take(PAIRS).enumerate() {
            let upper = if i + 1 == PAIRS { NOPU | E_BIT } else { NOPU };
            pair[..4].copy_from_slice(&NOPL.to_le_bytes());
            pair[4..].copy_from_slice(&upper.to_le_bytes());
        }
        p.bus.vu1.start(0);
        // PROG: cfc2 $2, VPU_STAT ; andi $2, $2, 0x100 ; bne $2, $0, -3 ; nop
        //       addiu $4, $0, 1 (after the poll: VU1 is finished)
        p.bus.write32(PROG, 0x4842_E800);
        p.bus.write32(PROG + 4, 0x3042_0100);
        p.bus.write32(PROG + 8, 0x1440_FFFD);
        p.bus.write32(PROG + 12, 0x0000_0000);
        p.bus.write32(PROG + 16, 0x2404_0001);
        // COP2 usable from the EE.
        p.ee.cop0[aruanps2_ee::reg::STATUS] = crate::kernel::STATUS_GAME;
        p.ee.jump(0x8000_0000 | PROG);
        p.run_cycles(4000);
        let done = p.ee.gpr[4] == 1 && !p.bus.vu1.running();
        (p.save_state(), done, p.ee.pc, p.ee.gpr[2] as u32, p.bus.vu1.cycle)
    }
    let (a, ok_a, pc_a, stat_a, cyc_a) = run(true);
    let (b, ok_b, ..) = run(false);
    assert!(
        ok_a && ok_b,
        "the VPU-STAT poll did not finish after VU1 ended: pc {pc_a:#x} stat {stat_a:#x} vu1 {cyc_a}"
    );
    assert!(a == b, "VU1 beside the EE changed the emulated state between runs");
}

#[test]
fn vif1_burst_matches_single_slots_across_wrap_and_partial_fifo() {
    for base in [0x8000_3fc0, crate::bus::RAM_MASK - 63] {
        let mut b = dma_bus();
        let mut spr = vec![0; 16384];
        for i in 0..20 {
            b.dma_write(&mut spr, base + i * 16, [i, i + 1, i + 2, i + 3]);
        }
        b.vif1.push_tag([0, 0, 123, 456]);
        b.dmac.write(CH_BASE[CH_VIF1] + MADR, base);
        b.dmac.write(CH_BASE[CH_VIF1] + QWC, 20);
        start(&mut b, CH_VIF1, CHCR_DIR);
        assert_eq!(b.dma_run(&mut spr, 7), 7);
        assert_eq!(b.dma_run(&mut spr, 32), 8);
        assert_eq!(b.dmac.ch[CH_VIF1].qwc, 5);
        assert_eq!(b.dmac.ch[CH_VIF1].madr, base + 15 * 16);
        assert_eq!(b.vif1.fifo.pop_front(), Some(123));
        assert_eq!(b.vif1.fifo.pop_front(), Some(456));
        for i in 0..15 {
            for j in 0..4 { assert_eq!(b.vif1.fifo.pop_front(), Some(i + j)); }
        }
        assert_eq!(b.dma_run(&mut spr, 32), 5);
        assert!(!b.dmac.ch[CH_VIF1].running());
    }
}

#[test]
fn vif1_blocked_payload_wakes_when_vector_finishes() {
    let mut p = Ps2::new();
    for (i, pair) in p.bus.vu1.micro.chunks_exact_mut(8).take(260).enumerate() {
        let upper = if i == 256 { NOPU | E_BIT } else { NOPU };
        pair[..4].copy_from_slice(&NOPL.to_le_bytes());
        pair[4..].copy_from_slice(&upper.to_le_bytes());
    }
    p.bus.vu1.start(0);
    p.bus.vif1.push([vcode(CMD_FLUSHE, 0, 0), 0, 0, 0]);
    while p.bus.vif1.can_accept() { p.bus.vif1.push([0;4]); }
    put_qw(&mut p.bus.ram, 0x2000, [vcode(CMD_MARK, 0, 0x1234), 0, 0, 0]);
    p.bus.dmac.write(D_CTRL, CTRL_DMAE);
    p.bus.dmac.write(CH_BASE[CH_VIF1] + MADR, 0x2000);
    p.bus.dmac.write(CH_BASE[CH_VIF1] + QWC, 1);
    start(&mut p.bus, CH_VIF1, CHCR_DIR);
    p.ee.jump(0x8000_0000 | PROG);
    p.run_cycles(160);
    assert!(p.bus.vif1_payload_blocked());
    assert_eq!(p.bus.vif1.mark, 0);
    p.run_cycles(200);
    assert_eq!(p.bus.vif1.mark, 0x1234);
}

#[test]
fn vif1_dma_loads_and_runs_a_vu1_program() {
    let mut p = Ps2::new();
    let words = [
        vcode(CMD_STCYCL, 0, 0x0101),
        vcode(CMD_MPG, 2, 0),
        NOPL,
        NOPU | E_BIT,
        NOPL,
        NOPU,
        vcode(0x6C, 1, 5),
        1,
        2,
        3,
        4,
        vcode(CMD_MSCAL, 0, 0),
        vcode(CMD_FLUSHE, 0, 0),
        vcode(CMD_MARK, 0, 0xBEEF),
        0,
        0,
    ];
    put_qw(&mut p.bus.ram, 0x1000, tag(TAG_END, 4, 0, false, [0, 0]));
    for k in 0..4 {
        let q = [
            words[4 * k],
            words[4 * k + 1],
            words[4 * k + 2],
            words[4 * k + 3],
        ];
        put_qw(&mut p.bus.ram, 0x1010 + 16 * k as u32, q);
    }
    p.bus.dmac.write(D_CTRL, CTRL_DMAE);
    p.bus.dmac.write(CH_BASE[CH_VIF1] + TADR, 0x1000);
    start(&mut p.bus, CH_VIF1, MOD_CHAIN << 2 | CHCR_DIR);
    p.ee.jump(0x8000_0000 | PROG);
    p.run_cycles(5000);
    assert_eq!(p.bus.vif1.mark, 0xBEEF);
    assert_eq!(get_qw(&p.bus.vu1.data, 5 * 16), [1, 2, 3, 4]);
    assert!(!p.bus.vu1.running());
    assert!(p.bus.vif1.idle());
    assert_ne!(p.bus.dmac.stat & 1 << CH_VIF1, 0);
    assert!(p.bus.micro_gen[1] > 0);
}

// ---- memory map -------------------------------------------------------------

#[test]
fn memory_map_routes_every_window() {
    let mut b = Bus::new();
    b.write32(0x0000_1000, 0x1122_3344);
    assert_eq!(b.read32(0x0200_1000), 0x1122_3344, "32 MiB mirror");
    assert_eq!(b.read8(0x0000_1001), 0x33);
    b.write128(0x0000_2000, 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_0100);
    assert_eq!(b.read64(0x0000_2008), 0x0F0E_0D0C_0B0A_0908);
    b.set_rom(vec![0xAB, 0xCD]);
    assert_eq!(b.read16(0x1FC0_0000), 0xCDAB);
    b.write32(0x1FC0_0000, 0);
    assert_eq!(b.read16(0x1FC0_0000), 0xCDAB, "ROM is read only");
    b.write32(VU1_DATA + 0x10, 0x55);
    assert_eq!(b.vu1.data[0x10], 0x55);
    let g = b.micro_gen[1];
    b.write64(VU1_MICRO + 8, 7);
    assert_eq!(b.micro_gen[1], g + 1);
    assert_eq!(b.read64(VU1_MICRO + 8), 7);
    b.write64(GS_BASE + gs::P_BGCOLOR, 0x00FF_00FF);
    assert_eq!(b.gs.bgcolor, 0x00FF_00FF);
    b.write32(GS_BASE + gs::P_BGCOLOR + 4, 0x1);
    assert_eq!(b.read64(GS_BASE + gs::P_BGCOLOR), 0x1_00FF_00FF);
    b.write32(0x1000_F430, 0x1234);
    assert_eq!(
        b.read32(0x1000_F430),
        0x1234,
        "unmodelled registers keep writes"
    );
    b.write32(T_BASE + T_MODE, CUE);
    assert_eq!(b.read32(T_BASE + T_MODE), CUE);
    b.write128(VIF0_FIFO, 0x1234);
    assert_eq!(b.vif0.fifo.len(), 4);
    b.write128(GIF_FIFO, 1);
    assert_eq!(b.gif.p3.len(), 1);
    b.write32(0x1000_2010, 0xFFFF_FFFF);
    assert_eq!(b.read32(0x1000_2010) >> 31, 0, "IPU reset clears busy");
    b.intc.raise(INT_GS);
    b.write8(0x1000_F000, 1);
    assert_eq!(b.intc.stat, 0, "byte store to I_STAT");
}

// ---- the machine -----------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[test]
fn ee_chains_computed_address_into_the_next_load() {
    // A computed pointer cannot be preflighted until the add has issued.
    // Once warm, both sides of that boundary must run in one native window.
    let mut b = Bus::new();
    let mut cpu = aruanps2_ee::Ee::new();
    // Native code does not link up while Status.ERL is set, as after a reset.
    cpu.r.cop0[aruanps2_ee::reg::STATUS] &= !aruanps2_ee::status::ERL;
    cpu.refresh();
    let mut cache = crate::jit::Cache::new();
    cache.set_enabled(true);
    let pc = 0x8000_4000;
    b.write32(0x4000, 0x0022_1821); // addu r3,r1,r2
    b.write32(0x4004, 0x8c64_0000); // lw r4,0(r3)
    b.write32(0x4008, 0x2485_0001); // addiu r5,r4,1
    b.write32(0x400c, 0x0000_000c); // syscall
    b.write32(0x5000, 11);
    b.write32(0x5004, 41);
    cpu.r.gpr[1] = 0x8000_5000;
    for n in 0..256 {
        cpu.jump(pc);
        cpu.r.gpr[2] = (n & 1) * 4;
        let end = cpu.cycles + 3;
        while cpu.cycles < end {
            if !cache.run_slice(&mut cpu, &mut b, end) {
                assert!(n < 255, "hot address calculation fell back to the interpreter");
                cpu.step(&mut b);
            }
        }
        assert_eq!(cpu.pc, pc + 12);
        assert_eq!(cpu.cycles, end);
        assert_eq!(cpu.gpr32(5), if n & 1 == 0 { 12 } else { 42 });
    }
}

#[test]
fn video_timing_follows_the_standard() {
    let mut p = Ps2::new();
    p.ee.jump(0x8000_0000 | PROG);
    p.run_frame();
    let c0 = p.ee.cycles;
    assert_eq!(p.frame_count(), 1);
    assert_ne!(p.bus.intc.stat & 1 << INT_VBON, 0);
    assert_ne!(p.bus.intc.stat & 1 << INT_VBOF, 0);
    let line = LINE_NTSC.0 as f64 / LINE_NTSC.1 as f64;
    assert!((c0 as f64 - 240.0 * line).abs() < 16.0, "{c0}");
    p.run_frame();
    let d = (p.ee.cycles - c0) as f64;
    assert!((d - 262.0 * line).abs() < 16.0, "{d}");
    assert!((p.refresh_rate() - 60.05).abs() < 0.01);
    assert_eq!(p.take_audio().len() as u64, p.ee.cycles / EE_PER_SAMPLE * 2);
    assert!(p.take_audio().is_empty());
    p.bus.gs.smode2 = 1;
    p.run_frame();
    p.run_frame();
    assert!((p.refresh_rate() - 59.94).abs() < 0.01);
    p.bus.gs.smode1 = 3 << 13;
    p.run_frame();
    p.run_frame();
    assert!((p.refresh_rate() - 50.0).abs() < 0.01);
    let prof = p.take_profile();
    assert_eq!(prof.frames, 6);
    assert!(prof.line().starts_with("ms/frame"));
}

#[test]
fn csr_field_toggles_each_field() {
    let mut p = Ps2::new();
    p.ee.jump(0x8000_0000 | PROG);
    let mut fields = vec![];
    for _ in 0..4 {
        p.run_frame();
        fields.push(p.bus.gs.priv_read(gs::P_CSR) & gs::CSR_FIELD != 0);
    }
    assert_eq!(fields, vec![false, true, false, true]);
}

#[test]
fn ee_program_draws_a_sprite_through_path3() {
    let mut p = sprite_machine(false);
    p.run_frame();
    p.run_frame();
    p.run_frame();
    let (fb, w, h) = p.framebuffer();
    assert_eq!((w, h), (640, 448));
    let px = |x: usize, y: usize| fb[y * w + x];
    assert_eq!(px(100, 50), SPRITE_RGBA);
    assert_eq!(px(131, 81), SPRITE_RGBA);
    assert_eq!(px(115, 60), SPRITE_RGBA);
    assert_eq!(px(132, 60), 0, "right edge excluded");
    assert_eq!(px(99, 50), 0);
    assert_eq!(px(115, 82), 0);
    let lit = fb.iter().filter(|&&c| c != 0).count();
    assert_eq!(lit, 32 * 32);
    let (pv, pw, ph) = p.native_preview();
    assert_eq!((pw, ph, pv.len()), (640, 448, 640 * 448));
}

#[test]
fn machines_created_apart_run_identically() {
    let mut a = sprite_machine(true);
    let mut b = sprite_machine(true);
    for _ in 0..3 {
        a.run_frame();
    }
    for _ in 0..3 {
        b.run_frame();
        let _ = b.take_audio();
        let _ = b.take_profile();
    }
    assert!(a.framebuffer() == b.framebuffer());
    assert!(a.save_state() == b.save_state());
}

#[test]
fn savestate_round_trip_continues_frame_for_frame() {
    let mut a = sprite_machine(true);
    a.run_frame();
    a.run_frame();
    let st = a.save_state();
    assert_eq!(&st[..8], b"APS2ST01");
    let mut b = Ps2::new();
    b.load_state(&st).unwrap();
    assert!(b.save_state() == st);
    let gz = Ps2::gzip_state(&st).unwrap();
    assert_eq!(&gz[..2], &[0x1f, 0x8b]);
    let mut c = Ps2::new();
    c.load_state(&gz).unwrap();
    assert!(c.save_state() == st);
    assert!(!Ps2::savestate_uses_iop_kernel(&st).unwrap());
    assert!(!Ps2::savestate_uses_iop_kernel(&gz).unwrap());
    let mut kernel = b"APS2ST01".to_vec();
    kernel.extend_from_slice(&6u32.to_le_bytes());
    kernel.extend_from_slice(b"IOPK");
    kernel.extend_from_slice(&5u32.to_le_bytes());
    kernel.extend_from_slice(b"IOP1");
    assert!(Ps2::savestate_uses_iop_kernel(&kernel).unwrap());
    assert!(Ps2::savestate_uses_iop_kernel(&Ps2::gzip_state(&kernel).unwrap()).unwrap());
    assert!(a.framebuffer() == b.framebuffer(), "the picture on screen");
    let mut colours = vec![];
    for _ in 0..3 {
        a.run_frame();
        b.run_frame();
        assert!(a.framebuffer() == b.framebuffer());
        let (fb, w, _) = a.framebuffer();
        colours.push(fb[60 * w + 110]);
    }
    assert_ne!(colours[0], 0);
    assert_ne!(colours[0], colours[1], "the program keeps drawing");
    assert!(a.save_state() == b.save_state());
}

#[test]
fn state_preserves_a_pending_sif_reply_and_reads_legacy_states() {
    let mut p = Ps2::new();
    let baseline = p.save_state();
    assert_eq!(&baseline[8..12], &8u32.to_le_bytes());
    let line = 0x9000;
    let b = &mut p.bus;
    b.dcache.cache_op(0x18, line, &mut b.ram);
    b.ram.write_span(line as usize, 16).fill(0x11);
    assert!(b.dcache.sif0(line, &[0x22; 16], &b.ram));
    let state = p.save_state();
    assert_eq!(&state[8..12], &8u32.to_le_bytes());
    let mut restored = Ps2::new();
    assert!(restored.load_state(&state[..state.len() - 1]).is_err());
    restored.load_state(&state).unwrap();
    let b = &mut restored.bus;
    assert_eq!(b.ram[line as usize], 0x11);
    b.dcache.cache_op(0x1a, line, &mut b.ram);
    assert_eq!(b.ram[line as usize], 0x22);
    // Version 7 ends before the clock of a real machine, version 6 before
    // the BIOS quantum flag as well.
    for (version, less) in [(7u32, 8), (6, 9)] {
        let mut legacy = baseline[..baseline.len() - less].to_vec();
        legacy[8..12].copy_from_slice(&version.to_le_bytes());
        restored.load_state(&legacy).unwrap();
        assert_eq!(restored.bus.dcache.len(), 0);
        assert!(baseline == restored.save_state(), "{version}");
    }
}

#[test]
fn bad_states_are_refused_and_change_nothing() {
    let mut a = sprite_machine(true);
    a.run_frame();
    let good = a.save_state();
    a.run_frame();
    let before = a.save_state();
    let mut wrong_magic = good.clone();
    wrong_magic[0] = b'X';
    let mut old = good.clone();
    old[8] = 0;
    let mut trailing = good.clone();
    trailing.push(0);
    let mut bad_video = good.clone();
    // Corrupt the field-length counter: find it through a fresh save of
    // the same layout is fragile, so flip a byte in the GS state magic.
    let gs_magic = 0x3253_4741u32.to_le_bytes();
    let at = bad_video
        .windows(4)
        .position(|w| w == gs_magic)
        .expect("GS state inside");
    bad_video[at] ^= 0xFF;
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("magic", wrong_magic),
        ("version", old),
        ("truncated", good[..good.len() / 2].to_vec()),
        ("tiny", good[..10].to_vec()),
        ("trailing", trailing),
        ("corrupt", bad_video),
        ("empty", vec![]),
    ];
    for (name, s) in cases {
        assert!(a.load_state(&s).is_err(), "{name}");
        assert!(a.save_state() == before, "{name}: machine unchanged");
    }
    a.load_state(&good).unwrap();
}

#[test]
fn hle_hook_sees_every_instruction_and_is_saved() {
    #[derive(Clone)]
    struct Count(u64);
    impl crate::hle::EeHle for Count {
        fn ee_step(&mut self, cpu: &mut aruanps2_ee::EeRegs, _: &mut Bus, _: &mut [u8]) -> bool {
            self.0 += 1;
            if cpu.pc == 0x8000_0000 | PROG {
                cpu.gpr[S0 as usize] = 99;
                cpu.jump(cpu.pc + 4);
                return true;
            }
            false
        }
        fn save(&self, w: &mut aruan_snap::Writer) {
            w.u64(self.0);
        }
        fn load(&mut self, r: &mut aruan_snap::Reader) -> Result<(), String> {
            self.0 = r.u64()?;
            Ok(())
        }
        fn clone_box(&self) -> Box<dyn crate::hle::EeHle> {
            Box::new(self.clone())
        }
    }
    let mut p = Ps2::new();
    p.set_hle(Box::new(Count(0)));
    p.ee.jump(0x8000_0000 | PROG);
    p.run_cycles(100);
    assert_eq!(p.ee.gpr[S0 as usize], 99);
    let st = p.save_state();
    let mut q = Ps2::new();
    assert!(q.load_state(&st).is_err(), "needs the HLE layer");
    q.set_hle(Box::new(Count(0)));
    q.load_state(&st).unwrap();
    assert!(q.save_state() == st);
    let mut plain = Ps2::new();
    plain.set_hle(Box::new(crate::hle::NoHle));
    plain.run_cycles(10);
    assert!(plain.bus.hle.is_some());
}

#[test]
fn front_end_api_defaults() {
    let mut p = Ps2::new();
    assert_eq!(p.framebuffer().1, BLANK_PICTURE.0);
    p.set_scale(9);
    assert_eq!(p.scale(), 8);
    assert_eq!(p.active_scale(), 1);
    p.set_scale(0);
    assert_eq!(p.scale(), 1);
    p.set_renderer_gpu(true);
    assert!(!p.gpu_active(), "no GPU renderer installed");
    assert!(p.bus.gs.prim_log.is_none());
    p.set_lazy_present(true);
    p.refresh_picture();
    p.set_pad(0, crate::pad::BTN_CROSS, 0x80, 0x80, 0x10, 0xF0);
    p.set_pad(5, 0, 0, 0, 0, 0);
    let mut other = Pad::new();
    other.set_state(
        !crate::pad::BTN_CROSS,
        0x80,
        0x80,
        0x10,
        0xF0,
        crate::pad::PRESSURE_ORDER.map(|b| if b == crate::pad::BTN_CROSS { 0xFF } else { 0 }),
    );
    assert_eq!(p.pads[0], other);
    p.set_bios(vec![1, 2, 3]);
    assert_eq!(p.bus.rom.len(), ROM_SIZE);
    let r = p.debug_report();
    for want in [
        "EE pc BFC00000",
        "IOP pc",
        "DMAC CTRL",
        "VIF1 STAT",
        "GIF STAT",
        "INTC",
    ] {
        assert!(r.contains(want), "{want}");
    }
}

#[test]
fn renderer_queues_work_early_and_keeps_transfer_order() {
    use std::sync::{Arc, Mutex};
    struct Probe(Arc<Mutex<Vec<usize>>>);
    impl Renderer for Probe {
        fn name(&self) -> &str { "probe" }
        fn is_gpu(&self) -> bool { true }
        fn queue_batch(&mut self, events: &mut Vec<gs::GsEvent>) -> bool {
            let mut seen = self.0.lock().unwrap();
            let start: usize = seen.iter().sum();
            for (i, &e) in events.iter().enumerate() {
                assert_eq!(e, gs::GsEvent::Image((start+i) as u64));
            }
            seen.push(events.len());
            events.clear();
            true
        }
    }
    for scale in [1, 2, 3, 4] {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut p = sprite_machine(false);
        p.install_renderer(Box::new(Probe(seen.clone())));
        p.set_renderer_gpu(true);
        p.set_scale(scale);
        for n in 0..2 {
            let from = n*8192;
            p.bus.gs.events.as_mut().unwrap().extend((from..from+8192).map(gs::GsEvent::Image));
            p.run_cycles(1);
        }
        let sizes = seen.lock().unwrap();
        assert_eq!(&sizes[..], &[8192,8192], "{scale}x");
    }
}

#[test]
fn gpu_renderer_seam_receives_the_gs_work() {
    use std::sync::{Arc, Mutex};
    struct Probe(Arc<Mutex<usize>>);
    impl Renderer for Probe {
        fn name(&self) -> &str {
            "probe"
        }
        fn is_gpu(&self) -> bool {
            true
        }
        fn submit(&mut self, events: &[gs::GsEvent]) {
            let n = events
                .iter()
                .filter(|e| matches!(e, gs::GsEvent::Prim(_)))
                .count();
            *self.0.lock().unwrap() += n;
        }
        fn present(&mut self, _: &Gs, _: &PresentOpts) -> bool {
            true
        }
        fn finish(&mut self) -> Option<RenderedPicture> {
            Some(RenderedPicture {
                #[cfg(feature="host-gpu")]
                texture:None,
                pixels: Arc::new(vec![0x0010_2030; 8]),
                w: 4,
                h: 2,
                k: 2,
                tag: 0,
            })
        }
    }
    let n = Arc::new(Mutex::new(0));
    let mut p = sprite_machine(false);
    p.install_renderer(Box::new(Probe(n.clone())));
    p.set_renderer_gpu(true);
    p.set_scale(2);
    assert!(p.gpu_active(), "an installed renderer attaches at once");
    assert!(p.bus.gs.local_draw, "it does not own local memory");
    p.run_frame();
    p.run_frame();
    assert!(*n.lock().unwrap() >= 1);
    assert_eq!((p.framebuffer().1, p.framebuffer().2), (4, 2));
    assert_eq!(p.framebuffer_shared().unwrap().1, 4);
    assert_eq!(p.native_preview(), (vec![0x0010_2030; 2], 2, 1));
    // Software again: the native picture.
    p.install_renderer(Box::new(SoftwareRenderer));
    assert!(!p.gpu_active());
    assert!(p.bus.gs.events.is_none());
    p.run_frame();
    assert_eq!(p.framebuffer().1, 640);
    assert!(p.framebuffer_shared().is_none());
}

#[test]
fn a_failing_gpu_renderer_falls_back_to_software() {
    struct Broken(bool);
    impl Renderer for Broken {
        fn name(&self) -> &str {
            "broken"
        }
        fn is_gpu(&self) -> bool {
            true
        }
        fn submit(&mut self, _: &[gs::GsEvent]) {
            self.0 = true;
        }
        fn error(&self) -> Option<String> {
            self.0.then(|| "device lost".to_string())
        }
    }
    let mut sw = sprite_machine(true);
    let mut p = sprite_machine(true);
    p.install_renderer(Box::new(Broken(false)));
    p.set_renderer_gpu(true);
    assert!(p.gpu_active());
    for _ in 0..3 {
        sw.run_frame();
        p.run_frame();
    }
    assert!(!p.gpu_active());
    assert_eq!(p.gpu_note(), "device lost");
    assert!(p.bus.gs.local_draw && p.bus.gs.events.is_none());
    assert!(p.framebuffer() == sw.framebuffer(), "software draws on");
    assert!(p.save_state() == sw.save_state());
    assert!(p.debug_report().contains("GPU note: device lost"));
}

#[test]
fn box_down_averages_k_by_k_blocks() {
    let px = vec![
        0x000000, 0x020406, 0x101010, 0x101010, //
        0x040404, 0x060606, 0x101010, 0x101011, //
    ];
    let (o, w, h) = box_down(&px, 4, 2, 2);
    assert_eq!((w, h), (2, 1));
    // (0 + 2 + 4 + 6) / 4 = 3, (0 + 4 + 4 + 6) / 4 = 3.5 -> 4 (rounded).
    assert_eq!(o, vec![0x030404, 0x101010]);
    assert_eq!(box_down(&px, 4, 2, 1).0, px);
}

// ---- GPU renderer in the machine ---------------------------------------------

/// Turns the GPU renderer on; false (with a note) when this host has no
/// usable adapter.
fn gpu_on(p: &mut Ps2) -> bool {
    p.set_renderer_gpu(true);
    p.run_cycles(0);
    if p.gpu_active() {
        return true;
    }
    let n = p.gpu_note().to_string();
    if ["adapter", "64-bit", "forced", "host-gpu"]
        .iter()
        .any(|w| n.contains(w))
    {
        eprintln!("machine GPU tests skipped: {n}");
        return false;
    }
    panic!("GPU renderer: {n}");
}

/// The same machine on the software renderer, the GPU at 1x and at 2x.
fn three_renderers(count_colour: bool) -> Option<[Ps2; 3]> {
    let mut sw = sprite_machine(count_colour);
    sw.run_cycles(0);
    let mut g1 = sprite_machine(count_colour);
    let mut g2 = sprite_machine(count_colour);
    g2.set_scale(2);
    if !gpu_on(&mut g1) || !gpu_on(&mut g2) {
        return None;
    }
    assert!(!g1.bus.gs.local_draw, "the GPU owns local memory");
    Some([sw, g1, g2])
}

fn assert_2x_of(hi: (&[u32], usize, usize), lo: (&[u32], usize, usize)) {
    assert_eq!((hi.1, hi.2), (lo.1 * 2, lo.2 * 2));
    for y in 0..hi.2 {
        for x in 0..hi.1 {
            assert_eq!(hi.0[y * hi.1 + x], lo.0[(y / 2) * lo.1 + x / 2], "({x}, {y})");
        }
    }
}

#[test]
fn gpu_renderer_matches_software_and_its_states_round_trip() {
    let Some([mut sw, mut g1, mut g2]) = three_renderers(true) else {
        return;
    };
    for _ in 0..2 {
        sw.run_frame();
        g1.run_frame();
        g2.run_frame();
        assert!(g1.framebuffer() == sw.framebuffer(), "1x = software");
        assert_2x_of(g2.framebuffer(), sw.framebuffer());
        assert!(g2.native_preview() == g1.native_preview());
    }
    assert_eq!(g2.active_scale(), 2);
    assert_eq!(sw.active_scale(), 1);
    // Native memory is the software result at every scale, so the states
    // are the same bytes.
    let st = sw.save_state();
    assert!(g1.save_state() == st);
    assert!(g2.save_state() == st);
    // Load at 1x and 2x (and software): the picture shows at once.
    let mut l0 = Ps2::new();
    l0.load_state(&st).unwrap();
    let mut l1 = Ps2::new();
    let mut l2 = Ps2::new();
    l2.set_scale(2);
    assert!(gpu_on(&mut l1) && gpu_on(&mut l2));
    l1.load_state(&st).unwrap();
    l2.load_state(&st).unwrap();
    assert!(l1.framebuffer() == sw.framebuffer());
    assert_2x_of(l2.framebuffer(), sw.framebuffer());
    let mut colours = vec![];
    for _ in 0..3 {
        for m in [&mut sw, &mut g1, &mut g2, &mut l0, &mut l1, &mut l2] {
            m.run_frame();
        }
        let want = sw.framebuffer();
        for m in [&g1, &l0, &l1] {
            assert!(m.framebuffer() == want);
        }
        assert_2x_of(g2.framebuffer(), want);
        assert_2x_of(l2.framebuffer(), want);
        colours.push(want.0[60 * want.1 + 110]);
    }
    assert_ne!(colours[0], colours[1], "the program keeps drawing");
    let st = sw.save_state();
    for m in [&mut g1, &mut g2, &mut l0, &mut l1, &mut l2] {
        assert!(m.save_state() == st);
    }
    // A state from the 2x machine loads into a 1x one and back.
    let s2 = g2.save_state();
    l1.load_state(&s2).unwrap();
    l2.load_state(&g1.save_state()).unwrap();
    l1.run_frame();
    l2.run_frame();
    sw.run_frame();
    assert!(l1.framebuffer() == sw.framebuffer());
    assert_2x_of(l2.framebuffer(), sw.framebuffer());
    // Refused states change nothing on the GPU path either.
    let before = l2.save_state();
    let mut bad = before.clone();
    bad[0] = b'X';
    assert!(l2.load_state(&bad).is_err());
    assert!(l2.load_state(&before[..before.len() / 2]).is_err());
    assert!(l2.gpu_active());
    assert!(l2.save_state() == before);
}

#[test]
fn gpu_scale_changes_live_between_frames() {
    let Some([mut sw, mut g, _]) = three_renderers(true) else {
        return;
    };
    for k in [1usize, 3, 4, 2, 1] {
        g.set_scale(k as u32);
        sw.run_frame();
        g.run_frame();
        let (_, w, h) = g.framebuffer();
        assert_eq!((w, h), (640 * k, 448 * k), "{k}x");
        assert!(g.native_preview() == sw.native_preview(), "{k}x preview");
        assert!(g.save_state() == sw.save_state(), "{k}x state");
    }
}

#[test]
fn queued_display_drains_before_scale_change_and_state_readback() {
    let Some([mut sw, _, mut g]) = three_renderers(true) else { return };
    g.set_lazy_present(true);
    for scale in [4, 1, 3] {
        for _ in 0..3 {
            sw.run_frame();
            g.run_frame();
        }
        g.set_scale(scale);
        assert!(g.save_state() == sw.save_state(), "readback after resize");
        g.set_lazy_present(false);
        sw.run_frame();
        g.run_frame();
        let (_, w, h) = g.framebuffer();
        assert_eq!((w, h), (640 * scale as usize, 448 * scale as usize));
        assert!(g.native_preview() == sw.native_preview());
        g.set_lazy_present(true);
    }
}

#[test]
fn lazy_presentation_shows_finished_pictures_without_waiting() {
    let Some([mut sw, _, mut g]) = three_renderers(false) else {
        return;
    };
    g.set_lazy_present(true);
    for tag in 1..=3 {
        sw.run_frame();
        g.set_present_opts(PresentOpts { tag, ..g.present_opts() });
        g.run_frame();
    }
    // The pictures finish on the GPU's time; collect without waiting.
    let t = std::time::Instant::now();
    let mut tags = vec![0];
    loop {
        g.refresh_picture();
        let tag = g.picture_tag().unwrap_or(0);
        if tag != *tags.last().unwrap() { tags.push(tag); }
        if tag == 3 || t.elapsed().as_secs() > 10 {
            break;
        }
        std::thread::yield_now();
    }
    assert!(tags.is_sorted() && tags.last() == Some(&3), "each picture brings the number of its field: {tags:?}");
    assert_2x_of(g.framebuffer(), sw.framebuffer());
    let (arc, w, h) = g.framebuffer_shared().unwrap();
    assert_eq!((w, h), (1280, 896));
    assert!(arc[..w * h] == *g.framebuffer().0);
    assert!(g.save_state() == sw.save_state(), "emulation is the same");
    let prof = g.take_profile();
    assert_eq!(prof.frames, 3);
}

/// A front end that asks in order gets the picture of every field, also when
/// it looks rarely, unless it stays away for longer than the queue holds.
#[test]
fn pictures_are_handed_over_in_order() {
    for pipe in [false, true] {
        let Some([_, _, mut g]) = three_renderers(false) else { return };
        g.set_recompilers(true);
        g.set_lazy_present(true);
        g.set_vu1_pipe(pipe);
        g.run_frame();
        assert!(!pipe || g.bus.piped());
        std::thread::sleep(std::time::Duration::from_millis(300));
        while g.next_picture() {}
        for tag in 1..=3 {
            g.set_present_opts(PresentOpts { tag, ..g.present_opts() });
            g.run_frame();
        }
        let start = std::time::Instant::now();
        let mut tags = Vec::new();
        while tags.last() != Some(&3) && start.elapsed().as_secs() < 10 {
            // Both of the last pictures are done by now.
            std::thread::sleep(std::time::Duration::from_millis(100));
            while g.next_picture() { tags.push(g.picture_tag().unwrap()); }
        }
        assert!(tags == [1, 2, 3], "pipe {pipe}: {tags:?}");
        assert!(!g.next_picture());
    }
}

/// GIF packet (A+D): `regs` then `image` quadwords in IMAGE mode.
fn gs_packet(regs: &[(u8, u64)], image: &[[u32; 4]]) -> Vec<[u32; 4]> {
    let mut q = vec![gif_tag(regs.len() as u32, image.is_empty(), 0, 1, 0xE)];
    q.extend(regs.iter().map(|&(r, v)| ad(r, v)));
    if !image.is_empty() {
        q.push(gif_tag(image.len() as u32, true, 2, 0, 0));
        q.extend_from_slice(image);
    }
    q
}

#[test]
fn local_to_host_transfer_reads_what_the_gpu_drew() {
    // Draw a sprite, then read two of its pixels back through a local ->
    // host transfer: the GPU's memory must be synced before the read.
    let run = |gpu: bool| -> Option<Vec<u64>> {
        let mut p = Ps2::new();
        p.set_scale(2);
        if gpu && !gpu_on(&mut p) {
            return None;
        }
        let (pk, _) = sprite_packet();
        p.bus.gif.p3.extend(pk);
        p.bus.gif.p3.extend(gs_packet(
            &[
                (gs::BITBLTBUF, 10 << 16), // source: page 0, width 10, CT32
                (gs::TRXPOS, 110 | 60 << 16),
                (gs::TRXREG, 3 | 1 << 32),
                (gs::TRXDIR, 1),
            ],
            &[],
        ));
        p.run_cycles(2000);
        assert!(p.bus.gs.transfer_active());
        let words: Vec<u64> = (0..2).map(|_| p.bus.gs.read_transfer().unwrap()).collect();
        Some(words)
    };
    let sw = run(false).unwrap();
    // R 0x20 G 0x40 B 0x80 A 0x80 as CT32 words, three pixels (x 110 to
    // 112, inside the sprite), the last word padded with zero bits.
    assert_eq!(sw[0], 0x8080_4020_8080_4020);
    assert_eq!(sw[1] as u32, 0x8080_4020);
    if let Some(g) = run(true) {
        assert_eq!(g, sw);
    }
}

#[test]
fn png_encoder_output_decodes() {
    let check = |w: usize, h: usize| {
        let px: Vec<u32> = (0..w * h)
            .map(|i| (i as u32).wrapping_mul(0x9E37_79B9) >> 8)
            .collect();
        let data = crate::dump::encode_png(&px, w, h);
        let dec = png::Decoder::new(std::io::Cursor::new(&data));
        let mut r = dec.read_info().unwrap();
        let mut buf = vec![0; r.output_buffer_size()];
        let info = r.next_frame(&mut buf).unwrap();
        assert_eq!((info.width as usize, info.height as usize), (w, h));
        assert_eq!(info.color_type, png::ColorType::Rgb);
        for (i, &c) in px.iter().enumerate() {
            assert_eq!(
                [buf[3 * i], buf[3 * i + 1], buf[3 * i + 2]],
                [(c >> 16) as u8, (c >> 8) as u8, c as u8]
            );
        }
        assert!(crate::dump::encode_png(&px, w, h) == data, "deterministic");
    };
    check(1, 1);
    check(7, 3);
    // Several stored blocks (more than 65535 bytes of rows).
    check(640, 448);
    let empty = crate::dump::encode_png(&[], 0, 0);
    let r = png::Decoder::new(std::io::Cursor::new(&empty)).read_info().unwrap();
    assert_eq!((r.info().width, r.info().height), (1, 1));
}

/// A 16 x 16 T8 texture with a CT32 palette, drawn as a textured sprite
/// at (200, 200) straight through the GS registers.
fn draw_textured(gs: &mut Gs) {
    let pal: Vec<u32> = (0..256u32).map(|i| 0x8000_0000 | i * 0x0001_0203).collect();
    let tex: Vec<u8> = (0..256u32).map(|i| ((i % 16) * 7 + (i / 16) * 3) as u8).collect();
    let upload = |gs: &mut Gs, dbp: u64, dbw: u64, psm: u64, bytes: &[u8]| {
        gs.write_reg(gs::BITBLTBUF, dbp << 32 | dbw << 48 | psm << 56);
        gs.write_reg(gs::TRXPOS, 0);
        gs.write_reg(gs::TRXREG, 16 | 16 << 32);
        gs.write_reg(gs::TRXDIR, 0);
        for c in bytes.chunks(8) {
            gs.write_reg(gs::HWREG, u64::from_le_bytes(c.try_into().unwrap()));
        }
    };
    let pal_bytes: Vec<u8> = pal.iter().flat_map(|c| c.to_le_bytes()).collect();
    upload(gs, 0x2000, 1, gs::PSMCT32 as u64, &pal_bytes);
    upload(gs, 0x1000, 2, gs::PSMT8 as u64, &tex);
    let tex0 = 0x1000u64
        | 2 << 14
        | (gs::PSMT8 as u64) << 20
        | 4 << 26
        | 4 << 30
        | 1 << 35
        | 0x2000 << 37
        | 1 << 61;
    gs.write_reg(gs::FRAME_1, 10 << 16);
    gs.write_reg(gs::SCISSOR_1, 639 << 16 | 447 << 48);
    gs.write_reg(gs::XYOFFSET_1, 0);
    gs.write_reg(gs::TEX0_1, tex0);
    gs.write_reg(gs::PRIM, gs::PRIM_SPRITE as u64 | 1 << 4 | 1 << 8);
    let xyz = |x: u64, y: u64| (x * 16) | (y * 16) << 16;
    gs.write_reg(gs::UV, 0);
    gs.write_reg(gs::XYZ2, xyz(200, 200));
    gs.write_reg(gs::UV, 256 | 256 << 16);
    gs.write_reg(gs::XYZ2, xyz(216, 216));
}

fn read_dir_files(d: &std::path::Path) -> Vec<(String, Vec<u8>)> {
    let mut v: Vec<(String, Vec<u8>)> = std::fs::read_dir(d)
        .unwrap()
        .map(|e| {
            let e = e.unwrap();
            (
                e.file_name().to_string_lossy().into_owned(),
                std::fs::read(e.path()).unwrap(),
            )
        })
        .collect();
    v.sort();
    v
}

fn decode_png(data: &[u8]) -> (Vec<u32>, usize, usize) {
    let mut r = png::Decoder::new(std::io::Cursor::new(data))
        .read_info()
        .unwrap();
    let mut buf = vec![0; r.output_buffer_size()];
    let info = r.next_frame(&mut buf).unwrap();
    let px = buf
        .chunks_exact(3)
        .take((info.width * info.height) as usize)
        .map(|c| (c[0] as u32) << 16 | (c[1] as u32) << 8 | c[2] as u32)
        .collect();
    (px, info.width as usize, info.height as usize)
}

/// A temp folder removed again when the test ends (pass or fail).
struct TempDir(std::path::PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn temp_dir(tag: &str) -> TempDir {
    let d = std::env::temp_dir().join(format!("aruanps2-test-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    TempDir(d)
}

#[test]
fn write_dump_writes_state_picture_views_and_reports() {
    let tmp = temp_dir("dump");
    let dir = &tmp.0;
    let make = || {
        let mut p = sprite_machine(false);
        p.run_frame();
        draw_textured(&mut p.bus.gs);
        p.run_frame();
        p
    };
    let mut p = make();
    let out = p.write_dump(dir).unwrap();
    assert_eq!(out, dir.join("ps2_2"));
    let files = read_dir_files(&out);
    let names: Vec<&str> = files.iter().map(|f| f.0.as_str()).collect();
    for want in [
        "core.state",
        "frame.png",
        "pcrtc.png",
        "display1.png",
        "frame1.png",
        "zbuf1.png",
        "clut.png",
        "gs_packets.txt",
        "report.txt",
        "vu0_micro.bin",
        "vu0_data.bin",
        "vu1_micro.bin",
        "vu1_data.bin",
        "tex_00_1000_T8_16x16.png",
    ] {
        assert!(names.contains(&want), "{want} in {names:?}");
    }
    let file = |n: &str| &files.iter().find(|f| f.0 == n).unwrap().1;
    // The state loads and is the machine.
    let mut q = Ps2::new();
    q.load_state(file("core.state")).unwrap();
    assert!(q.save_state() == p.save_state());
    // frame.png is the picture on screen.
    let (fb, w, h) = decode_png(file("frame.png"));
    assert!((&fb[..], w, h) == p.framebuffer());
    assert_eq!(fb[60 * w + 110], SPRITE_RGBA);
    // The texture view goes through the texture's own palette.
    let (t, tw, th) = decode_png(file("tex_00_1000_T8_16x16.png"));
    assert_eq!((tw, th), (16, 16));
    let idx = (3 * 7 + 2 * 3) as u32;
    // Palette entries are CT32 (R in the low byte); PNGs are RGB.
    let want = gs::abgr_to_argb(idx * 0x0001_0203) & 0xFF_FFFF;
    assert_eq!(t[2 * 16 + 3], want);
    // The frame buffer view shows the textured sprite.
    let (f, fw, _) = decode_png(file("frame1.png"));
    assert_eq!(fw, 640);
    assert_eq!(f[(200 + 2) * fw + 200 + 3], want);
    let packets = String::from_utf8(file("gs_packets.txt").clone()).unwrap();
    for want in ["TEX0_1", "XYZ2", "sprite iip 0 tme 1", "TRXDIR", "T8"] {
        assert!(packets.contains(want), "{want}");
    }
    let report = String::from_utf8(file("report.txt").clone()).unwrap();
    for want in [
        "EE pc",
        "IOP pc",
        "DMAC CTRL",
        "VIF1 STAT",
        "GIF STAT",
        "VU0 ",
        "VU1 ",
        "vf31",
        "FRAME_1",
        "tex_00_1000_T8_16x16.png: TEX0",
    ] {
        assert!(report.contains(want), "{want}");
    }
    assert_eq!(file("vu1_micro.bin").len(), p.bus.vu1.micro.len());
    // Deterministic: the same machine dumps the same bytes; a title names
    // the folder.
    let mut p2 = make();
    p2.set_title("My Game: Disc 1");
    let out2 = p2.write_dump(dir).unwrap();
    assert_eq!(out2, dir.join("My_Game__Disc_1_2"));
    assert!(read_dir_files(&out2) == files);
}

#[test]
fn write_dump_with_the_gpu_renderer_matches_software() {
    let Some([mut sw, _, mut g]) = three_renderers(false) else {
        return;
    };
    let tmp = temp_dir("dump-gpu");
    let dir = &tmp.0;
    for p in [&mut sw, &mut g] {
        p.run_frame();
        draw_textured(&mut p.bus.gs);
        p.run_frame();
    }
    let a = read_dir_files(&sw.write_dump(&dir.join("sw")).unwrap());
    let b = read_dir_files(&g.write_dump(&dir.join("gpu")).unwrap());
    assert_eq!(a.len(), b.len());
    for ((na, da), (nb, db)) in a.iter().zip(&b) {
        assert_eq!(na, nb);
        match na.as_str() {
            // The 2x picture and the renderer lines differ.
            "frame.png" => {
                let (hi, w, h) = decode_png(db);
                let lo = decode_png(da);
                assert_2x_of((&hi, w, h), (&lo.0, lo.1, lo.2));
            }
            "report.txt" => {}
            _ => assert!(da == db, "{na}"),
        }
    }
}



#[test]
fn the_ee_sees_iop_ram_while_it_runs() {
    // Code at the reset vector: lui t0, 0xBC00; lw t1, 0x10(t0);
    // sw t1, 0x100(zero); b .; nop. Both CPUs start there; only the EE's
    // load reaches IOP RAM (lent to the EE's map for each slice).
    let code = [
        0x3C08_BC00u32,
        0x8D09_0010,
        0xAC09_0100,
        0x1000_FFFF,
        0,
    ];
    let mut rom = vec![0u8; ROM_SIZE];
    for (i, w) in code.iter().enumerate() {
        rom[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    let mut p = Ps2::new();
    p.set_bios(rom);
    p.iop.as_real().unwrap().hw.ram[0x10..0x14].copy_from_slice(&0xCAFE_F00Du32.to_le_bytes());
    p.run_cycles(2000);
    assert_eq!(&p.bus.ram[0x100..0x104], &0xCAFE_F00Du32.to_le_bytes());
    // Outside a slice the RAM is back with the IOP (savestates see it).
    assert!(p.bus.iop_ram.is_empty());
    assert_eq!(p.iop.as_real().unwrap().hw.ram.len(), IOP_RAM_SIZE);
}

/// The real BIOS stalls before its logo with the 1024-cycle service
/// interval (measured with SCPH-39001: the EE and the IOP both wait in
/// their idle loops forever), so a machine running it keeps the 128-cycle
/// interval it booted with before. The built-in kernel keeps 1024. The
/// boot itself is checked by `tests/bios.rs` (`shows_the_boot_logo`, needs
/// a BIOS copy in PS2_BIOS).
#[test]
fn a_real_bios_machine_keeps_the_short_service_interval() {
    let mut p = Ps2::new();
    assert_eq!(p.quantum(), QUANTUM);
    p.bios_stem = Some("bios".into());
    assert_eq!(p.quantum(), BIOS_QUANTUM);
    assert!(BIOS_QUANTUM < QUANTUM);
}

/// VU1 microprogram words for the VU1 thread tests: (upper, lower) pairs.
#[cfg(target_arch = "x86_64")]
fn load_vu1(p: &mut Ps2, prog: &[(u32, u32)]) {
    for (i, (u, l)) in prog.iter().enumerate() {
        p.bus.vu1.micro[i * 8..i * 8 + 4].copy_from_slice(&l.to_le_bytes());
        p.bus.vu1.micro[i * 8 + 4..i * 8 + 8].copy_from_slice(&u.to_le_bytes());
    }
}

/// Puts VIF1 words in RAM at 0x3000 and sends them with a normal DMA.
#[cfg(target_arch = "x86_64")]
fn send_vif1(p: &mut Ps2, mut words: Vec<u32>) {
    while words.len() % 4 != 0 { words.push(0); }
    for (i, q) in words.chunks_exact(4).enumerate() {
        put_qw(&mut p.bus.ram, 0x3000 + 16 * i as u32, [q[0], q[1], q[2], q[3]]);
    }
    p.bus.dmac.write(D_CTRL, CTRL_DMAE);
    p.bus.dmac.write(CH_BASE[CH_VIF1] + MADR, 0x3000);
    p.bus.dmac.write(CH_BASE[CH_VIF1] + QWC, words.len() as u32 / 4);
    start(&mut p.bus, CH_VIF1, CHCR_DIR);
    p.ee.jump(0x8000_0000 | PROG);
}

/// VU1 on its own thread against VU1 on the emulation thread: a
/// double-buffered VIF1 stream unpacks each next packet while the previous
/// program still runs (a countdown longer than a service interval; padding
/// makes the unpack arrive at a later service point, so it reaches the
/// thread stamped, and the program never reads it), and every program
/// doubles its data and kicks it to the GS. Both machines end byte for byte
/// the same, and the thread stays on.
#[cfg(target_arch = "x86_64")]
#[test]
fn vu1_thread_matches_the_emulation_thread_on_a_double_buffered_stream() {
    fn run(thread: bool) -> (Vec<u8>, u64) {
        let mut p = Ps2::new();
        p.set_recompilers(true);
        p.set_vu1_thread(thread);
        // XTOP vi01; LQ vf01, 1(vi01); IADDIU vi03, vi00, 400;
        // ISUBIU vi03, vi03, 1; IBNE vi03, vi00, -2; NOP;
        // ADD vf02 = vf01 + vf01; SQ.xy vf02, 1(vi01); XGKICK vi01 (end).
        let mut prog = vec![
            (NOPU, 0x8000_06BC | 1 << 16),
            (NOPU, 15 << 21 | 1 << 16 | 1 << 11 | 1),
            (NOPU, 0x08 << 25 | 3 << 16 | 400),
            (NOPU, 0x09 << 25 | 3 << 16 | 3 << 11 | 1),
            (NOPU, 0x29 << 25 | 3 << 11 | 0x7FE),
            (NOPU, NOPL),
        ];
        prog.push((15 << 21 | 1 << 16 | 1 << 11 | 2 << 6 | 0x28, NOPL));
        prog.extend(std::iter::repeat_n((NOPU, NOPL), 4));
        prog.push((NOPU, 1 << 25 | 12 << 21 | 1 << 16 | 2 << 11 | 1));
        prog.push((NOPU | E_BIT, 0x8000_06FC | 1 << 11));
        prog.push((NOPU, NOPL));
        load_vu1(&mut p, &prog);
        let mut words = vec![vcode(CMD_STCYCL, 0, 0x0101), vcode(CMD_BASE, 0, 0), vcode(CMD_OFFSET, 0, 0x200)];
        for i in 0..6u32 {
            words.push(vcode(0x6C, 2, 1 << 15));
            words.extend(gif_tag(1, true, 0, 1, 0xE));
            words.extend([0x3F80_0000 + (i << 16), 0x4000_0000 + i, 0x3D, 0]);
            words.push(vcode(CMD_MSCAL, 0, 0));
            words.extend(std::iter::repeat_n(vcode(CMD_NOP, 0, 0), 2400));
        }
        send_vif1(&mut p, words);
        p.run_cycles(120_000);
        assert!(!p.bus.vu1.running());
        if thread {
            let a = p.bus.vu1_ahead.as_ref().unwrap();
            assert!(a.programs >= 6 && a.races == 0, "{} programs", a.programs);
        }
        let fog = p.bus.gs.regs[FOGCOL as usize];
        (p.save_state(), fog)
    }
    let (off, fog) = run(false);
    assert_ne!(fog, 0);
    assert!(off == run(true).0);
}

/// Short programs queued one behind another: each starts where the one before
/// it ended, not at the next service point, with VU1's thread and without.
#[cfg(target_arch = "x86_64")]
#[test]
fn queued_vu1_programs_follow_each_other_within_a_service_interval() {
    fn run(thread: bool) -> Vec<u8> {
        let mut p = Ps2::new();
        p.set_recompilers(true);
        p.set_vu1_thread(thread);
        // Counts the programs in vi04, after a loop of some 200 cycles.
        load_vu1(&mut p, &[
            (NOPU, 0x08 << 25 | 3 << 16 | 50),
            (NOPU, 0x09 << 25 | 3 << 16 | 3 << 11 | 1),
            (NOPU, 0x29 << 25 | 3 << 11 | 0x7FE),
            (NOPU, NOPL),
            (NOPU, 0x08 << 25 | 4 << 16 | 4 << 11 | 1),
            (NOPU | E_BIT, NOPL),
            (NOPU, NOPL),
        ]);
        send_vif1(&mut p, vec![vcode(CMD_MSCAL, 0, 0); 40]);
        p.run_cycles(40 * QUANTUM / 4);
        assert_eq!(p.bus.vu1.vi[4], 40, "thread {thread}");
        p.save_state()
    }
    assert!(run(false) == run(true));
}

/// VU1 programs that read VU memory while the VIF is still unpacking into it
/// race the VIF on the thread. The thread then runs the program again with
/// the data in its place, so the machine ends byte for byte as with a program
/// that never runs ahead, whether the program still runs when the data arrives or was
/// through long before, and with its packets sent once: a poll for the last
/// of several unpacks, and a program that kicks what it finds at three
/// points on its way. VU1 rests afterwards, and no other program is lost.
#[cfg(target_arch = "x86_64")]
#[test]
fn vu1_thread_repeats_a_program_that_raced_the_vif() {
    let xgkick = |is: u32| 0x8000_06FC | is << 11;
    let wait = |n: u32| vec![
        (NOPU, 0x08 << 25 | 3 << 16 | n),
        (NOPU, 0x09 << 25 | 3 << 16 | 3 << 11 | 1),
        (NOPU, 0x29 << 25 | 3 << 11 | 0x7FE),
        (NOPU, NOPL),
    ];
    // ILW.x vi02, 0x42(vi00); IBEQ vi02, vi00, -2; NOP; then the packet.
    let poll = vec![
        (NOPU, 4 << 25 | 8 << 21 | 2 << 16 | 0x42),
        (NOPU, 0x28 << 25 | 2 << 16 | 0x7FE),
        (NOPU, NOPL),
        (NOPU, 0x08 << 25 | 1 << 16 | 0x40),
        (NOPU | E_BIT, xgkick(1)),
        (NOPU, NOPL),
    ];
    // Counts what it read at 0x41 into 0x43, three times, with a kick each.
    let sample = |n: u32| {
        let mut p = vec![(NOPU, 0x08 << 25 | 1 << 16 | 0x40)];
        for _ in 0..3 {
            p.extend(wait(n));
            p.extend([
                (NOPU, 4 << 25 | 8 << 21 | 2 << 16 | 0x41),
                (NOPU, 0x8000_0030 | 4 << 6 | 2 << 16 | 4 << 11), // IADD vi04 += vi02
                (NOPU, 5 << 25 | 8 << 21 | 4 << 16 | 0x43),       // ISW.x
                (NOPU, xgkick(1)),
            ]);
        }
        p.extend([(NOPU | E_BIT, NOPL), (NOPU, NOPL)]);
        p
    };
    // Stores that stall for their operand, to the word it reads back: the
    // store's clock can lie past the service point its pair started before.
    let store = |n: u32| vec![
        (NOPU, 0x08 << 25 | 1 << 16 | 0x40),
        (NOPU, 0x08 << 25 | 3 << 16 | n),
        (NOPU, 4 << 25 | 8 << 21 | 2 << 16 | 0x41),
        (NOPU, 0x8000_0030 | 4 << 6 | 2 << 16 | 4 << 11),
        (NOPU, 0x09 << 25 | 3 << 16 | 3 << 11 | 1),
        (15 << 21 | 1 << 16 | 1 << 11 | 2 << 6 | 0x28, NOPL),
        (NOPU, 1 << 25 | 8 << 21 | 2 << 11 | 0x41), // SQ.x vf02, 0x41(vi00)
        (NOPU, 0x29 << 25 | 3 << 11 | 0x7FA),
        (NOPU, NOPL),
        (NOPU, 5 << 25 | 8 << 21 | 4 << 16 | 0x43),
        (NOPU | E_BIT, xgkick(1)),
        (NOPU, NOPL),
    ];
    let run = |hold: bool, prog: &[(u32, u32)], gap: usize, turns: u64| {
        let mut p = Ps2::new();
        p.set_recompilers(true);
        p.set_vu1_thread(true);
        p.bus.vu1_ahead.as_mut().unwrap().hold = hold;
        load_vu1(&mut p, prog);
        // A packet at 0x40 that sets FOGCOL to the quadword at 0x41 and
        // adds a vertex (0x42) to a triangle list: a second copy would show.
        p.bus.gs.write_reg(gs::PRIM, 3);
        p.bus.vu1.data[0x428] = 5;
        p.bus.vu1.data[0x400..0x410].copy_from_slice(
            &gif_tag(2, true, 0, 1, 0xE).iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
        p.bus.vu1.data[0x418] = 0x3D;
        p.bus.vu1.vf[1] = [0x3F80_0000; 4];
        let mut words = vec![vcode(CMD_STCYCL, 0, 0x0101)];
        for turn in 0..3u32 {
            words.push(vcode(CMD_MSCAL, 0, 0));
            for part in 0..3u32 {
                words.extend(std::iter::repeat_n(0, gap));
                words.push(vcode(0x6C, 1, 0x41));
                words.extend([5 + 16 * turn + part, 9, 0x3D, 0]);
            }
            words.push(vcode(0x6C, 1, 0x42));
            words.extend([1, 0, 5, 0]);
            words.push(vcode(CMD_FLUSHE, 0, 0));
            words.push(vcode(0x6C, 1, 0x42));
            words.extend([0, 0, 5, 0]);
        }
        send_vif1(&mut p, words);
        let mut writes = Vec::new();
        for _ in 0..turns {
            p.run_cycles(300_000 / turns);
            writes.push((p.bus.gs.regs[FOGCOL as usize], p.save_state()));
        }
        assert!(!p.bus.vu1.running());
        let races = p.bus.vu1_ahead.as_ref().map_or(0, |a| a.races);
        (writes, races)
    };
    let mut raced = 0;
    for gap in [0usize, 40, 300, 1500, 4000] {
        for (name, prog) in [("poll", poll.clone()), ("samples 3", sample(3)), ("samples 200", sample(200)), ("samples 1100", sample(1100)),
            ("stores 150", store(150)), ("stores 900", store(900))] {
            for turns in [1u64, 7] {
                let (plain, none) = run(true, &prog, gap, turns);
                assert_eq!(none, 0);
                let (threaded, races) = run(false, &prog, gap, turns);
                assert!(plain == threaded, "{name} gap {gap} turns {turns}: {:x?} / {:x?}, {races} races",
                    plain.iter().map(|w| w.0).collect::<Vec<_>>(), threaded.iter().map(|w| w.0).collect::<Vec<_>>());
                raced += races;
            }
        }
    }
    assert!(raced >= 10, "{raced} races");
}

/// A race costs VU1 its thread only for a while: the first one for about a
/// field, each further one soon after for twice as long, up to a bound, and
/// one long after for a field again.
#[cfg(target_arch = "x86_64")]
#[test]
fn vu1_returns_to_its_thread_some_time_after_a_race() {
    let mut p = Ps2::new();
    p.set_recompilers(true);
    p.set_vu1_thread(true);
    load_vu1(&mut p, &[
        (NOPU, 4 << 25 | 8 << 21 | 2 << 16 | 0x40),
        (NOPU, 0x28 << 25 | 2 << 16 | 0x7FE),
        (NOPU, NOPL),
        (NOPU | E_BIT, NOPL),
        (NOPU, NOPL),
    ]);
    let turn = |p: &mut Ps2, cycles: u64| {
        p.bus.vu1.data[0x400..0x410].fill(0);
        let mut words = vec![vcode(CMD_STCYCL, 0, 0x0101), vcode(CMD_MSCAL, 0, 0)];
        words.extend(std::iter::repeat_n(0, 64));
        send_vif1(p, words);
        p.run_cycles(8192);
        // The thread gets as far ahead as it may.
        std::thread::sleep(std::time::Duration::from_millis(5));
        send_vif1(p, vec![vcode(0x6C, 1, 0x40), 7, 0, 0, 0, 0, 0, 0]);
        p.run_cycles(cycles - 8192);
        assert!(!p.bus.vu1.running());
        assert_eq!(p.bus.vu1.vi[2], 7);
        let a = p.bus.vu1_ahead.as_ref().unwrap();
        assert!(!a.out);
        (a.races, a.programs)
    };
    assert_eq!(turn(&mut p, 100_000), (1, 1));
    assert_eq!(turn(&mut p, 5_200_000), (1, 1), "resting");
    assert_eq!(turn(&mut p, 5_200_000), (2, 2));
    assert_eq!(turn(&mut p, 5_200_000), (2, 2), "resting twice as long");
    assert_eq!(turn(&mut p, 120_000_000), (3, 3));
    assert_eq!(turn(&mut p, 100_000), (4, 4));
    let a = p.bus.vu1_ahead.as_ref().unwrap();
    let now = p.ee.cycles;
    assert!(a.resting(now + 4_000_000, 0) && !a.resting(now + 5_200_000, 0) && !a.resting(now, 1));
}

/// The machine that takes over at a boot boundary keeps VU1's thread.
#[cfg(target_arch = "x86_64")]
#[test]
fn replacing_the_machine_keeps_the_vu1_thread() {
    let mut p = Ps2::new();
    p.set_vu1_thread(true);
    p.replace_machine(Ps2::new());
    assert!(p.bus.vu1_ahead.is_some());
    let mut q = Ps2::new();
    q.replace_machine(Ps2::new());
    assert!(q.bus.vu1_ahead.is_none());
}

/// A masked unpack (STMASK write protection on Z and W) while a program runs
/// on VU1's thread: only the words the VIF wrote reach the thread. The
/// protected words hold the A+D register address the program's packet uses
/// (Neo Contra's loading screen froze when whole quadwords were forwarded
/// with the stand-in memory's stale words in them).
#[cfg(target_arch = "x86_64")]
#[test]
fn vu1_thread_forwards_only_the_words_a_masked_unpack_writes() {
    fn run(thread: bool) -> (Vec<u8>, u64) {
        let mut p = Ps2::new();
        p.set_recompilers(true);
        p.set_vu1_thread(thread);
        let prog = [
            (NOPU, 0x8000_06BC | 1 << 16),
            (NOPU, 15 << 21 | 1 << 16 | 1 << 11 | 1),
            (NOPU, 0x08 << 25 | 3 << 16 | 400),
            (NOPU, 0x09 << 25 | 3 << 16 | 3 << 11 | 1),
            (NOPU, 0x29 << 25 | 3 << 11 | 0x7FE),
            (NOPU, NOPL),
            (15 << 21 | 1 << 16 | 1 << 11 | 2 << 6 | 0x28, NOPL),
            (NOPU, NOPL), (NOPU, NOPL), (NOPU, NOPL), (NOPU, NOPL),
            (NOPU, 1 << 25 | 12 << 21 | 1 << 16 | 2 << 11 | 1),
            (NOPU | E_BIT, 0x8000_06FC | 1 << 11),
            (NOPU, NOPL),
        ];
        load_vu1(&mut p, &prog);
        // Both buffers: the A+D address (FOGCOL) in Z / W of quadword 1.
        for base in [0usize, 0x200] {
            let at = (base + 1) * 16 + 8;
            p.bus.vu1.data[at..at + 4].copy_from_slice(&(FOGCOL as u32).to_le_bytes());
        }
        let mut words = vec![vcode(CMD_STCYCL, 0, 0x0101), vcode(CMD_BASE, 0, 0), vcode(CMD_OFFSET, 0, 0x200),
            vcode(CMD_STMASK, 0, 0), 0xF0F0_F0F0];
        for i in 0..6u32 {
            words.push(vcode(0x6C, 1, 1 << 15));
            words.extend(gif_tag(1, true, 0, 1, 0xE));
            words.push(vcode(0x7C, 1, 1 | 1 << 15));
            words.extend([0x3F80_0000 + (i << 16), 0x4000_0000 + i, 0xDEAD, 0xBEEF]);
            words.push(vcode(CMD_MSCAL, 0, 0));
            words.extend(std::iter::repeat_n(vcode(CMD_NOP, 0, 0), 2400));
        }
        send_vif1(&mut p, words);
        p.run_cycles(120_000);
        assert!(!p.bus.vu1.running());
        if thread {
            let a = p.bus.vu1_ahead.as_ref().unwrap();
            assert!(a.programs >= 6 && a.races == 0, "{} programs", a.programs);
        }
        let fog = p.bus.gs.regs[FOGCOL as usize];
        (p.save_state(), fog)
    }
    let (off, fog) = run(false);
    assert_ne!(fog, 0);
    assert!(off == run(true).0);
}

/// The IOP may follow up to a service interval behind, but not while the SIF
/// has something for it, and it has caught up when a run ends.
#[test]
fn the_iop_lags_only_while_nothing_waits_for_it() {
    let mut p = Ps2::new();
    p.run_cycles(100_000);
    let now = p.iop.cycles() * crate::machine::IOP_DIV;
    assert!(p.ee.cycles.abs_diff(now) < 1024, "{} {now}", p.ee.cycles);
    assert!(!p.iop_due(now + 8));
    p.bus.sif.sbus_to_iop = true;
    assert!(p.iop_due(now + 8));
    p.bus.sif.sbus_to_iop = false;
    p.bus.sif.fifo1.push_back(0);
    assert!(p.iop_due(now + 8));
    p.bus.sif.fifo1.clear();
    assert!(!p.iop_due(now + 8));
    assert!(p.iop_due(now + 100_000));
}

/// Draws nothing, but keeps what it is told, now and then after a while.
#[cfg(target_arch = "x86_64")]
struct Patient {
    seen: std::sync::Arc<std::sync::Mutex<Vec<gs::GsEvent>>>,
    naps: Option<u32>,
}

#[cfg(target_arch = "x86_64")]
impl Renderer for Patient {
    fn name(&self) -> &str { "patient" }
    fn is_gpu(&self) -> bool { true }
    fn owns_memory(&self) -> bool { true }
    fn queues(&self) -> bool { true }
    fn submit(&mut self, events: &[gs::GsEvent]) { self.seen.lock().unwrap().extend_from_slice(events); }
    fn queue_batch(&mut self, events: &mut Vec<gs::GsEvent>) -> bool {
        if let Some(n) = &mut self.naps {
            *n = n.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            if *n >> 30 == 0 { std::thread::sleep(std::time::Duration::from_micros((*n >> 16 & 2047) as u64)); }
        }
        self.submit(events);
        events.clear();
        true
    }
    fn queue_field(&mut self, gs: &mut Gs, _: &PresentOpts) -> bool {
        gs.events.as_mut().is_some_and(|e| self.queue_batch(e))
    }
}

/// A list for VIF1 with all it may hold: packets for both halves of the double
/// buffer and programs that kick them, new programs, PATH2 packets, masked
/// data, marks and interrupts. `racy`: also data for the half a program has.
#[cfg(target_arch = "x86_64")]
fn vif1_list(seed: u32, racy: bool) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9) | 1;
    let mut r = move |n: u32| {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s % n
    };
    let mut w = vec![vcode(CMD_STCYCL, 0, 0x0101), vcode(CMD_BASE, 0, 16), vcode(CMD_OFFSET, 0, 512)];
    // A point in a colour of its own.
    let mut n = 0u32;
    let mut point = |w: &mut Vec<u32>, loops: u32| {
        n += 1;
        let n = n;
        w.extend(gif_tag(loops, true, 0, 1, 0xE));
        w.extend([0, 0, gs::PRIM as u32, 0]);
        w.extend([n, 0x3F80_0000, gs::RGBAQ as u32, 0]);
        w.extend([(n & 0xFFFF) << 16 | n & 0xFFFF, n, gs::XYZ2 as u32, 0]);
        n
    };
    for _ in 0..150 {
        match r(20) {
            0 => w.push(1 << 31 | vcode(CMD_NOP, 0, 0)),
            1 => w.push(r(2) << 31 | vcode(CMD_MARK, 0, r(0xFFFF))),
            2 => w.push([vcode(CMD_FLUSHE, 0, 0), vcode(CMD_FLUSH, 0, 0), vcode(CMD_FLUSHA, 0, 0)][r(3) as usize]),
            3 => {
                // How long the first program counts.
                while w.len() % 2 != 1 { w.push(0); }
                w.push(vcode(CMD_MPG, 1, 1));
                w.extend([0x08 << 25 | 3 << 16 | (1 + r(300)), NOPU]);
            }
            4 | 5 => {
                w.push(vcode(CMD_FLUSH, 0, 0));
                while w.len() % 4 != 3 { w.push(0); }
                w.push(vcode(CMD_DIRECT, 0, 4));
                point(&mut w, 3);
            }
            6 => w.extend(std::iter::repeat_n(0, r(600) as usize)),
            7 => {
                w.push(vcode(CMD_STROW, 0, 0));
                w.extend([r(99), r(99), r(99), r(99)]);
                w.extend([vcode(CMD_STMASK, 0, 0), r(0xFFFF) << 8, vcode(CMD_STMOD, 0, r(3)), vcode(0x7C, 2, 1000)]);
                w.extend((0..8).map(|_| r(999)));
                w.push(vcode(CMD_STMOD, 0, 0));
            }
            8 => w.push(vcode(CMD_ITOP, 0, r(1024))),
            9 if racy => {
                w.push(vcode(0x6C, 1, [18, 530][r(2) as usize]));
                w.extend([r(0xFF_FFFF), 0x3F80_0000, gs::RGBAQ as u32, 0]);
            }
            k => {
                w.push(vcode(0x6C, 4, 1 << 15));
                point(&mut w, 3);
                w.push(vcode(if k < 13 { CMD_MSCALF } else { CMD_MSCAL }, 0, 0));
                if k < 16 {
                    // The second program follows the first one.
                    w.push(vcode(0x6C, 6, 1 << 15));
                    let n = point(&mut w, 5);
                    w.extend([0; 4]);
                    w.extend([n, 0, gs::XYZ2 as u32, 0]);
                    w.push(vcode(CMD_MSCNT, 0, 0));
                }
            }
        }
    }
    w.push(vcode(CMD_FLUSH, 0, 0));
    w
}

/// Runs a list with VU1 at the machine or beside it; the EE only ends the
/// stops at interrupts.
#[cfg(target_arch = "x86_64")]
fn run_vif1_list(words: &[u32], piped: bool, naps: Option<u32>) -> (Vec<gs::GsEvent>, Ps2) {
    run_lists(words, &[], piped, naps)
}

/// The same with data for PATH3, which starts with its mask closed.
#[cfg(target_arch = "x86_64")]
fn run_lists(words: &[u32], path3: &[[u32; 4]], piped: bool, naps: Option<u32>) -> (Vec<gs::GsEvent>, Ps2) {
    let seen = std::sync::Arc::<std::sync::Mutex<Vec<gs::GsEvent>>>::default();
    let mut p = Ps2::new();
    p.set_recompilers(true);
    p.bus.ram[0x10_0000..0x10_0004].copy_from_slice(&0x1000_FFFFu32.to_le_bytes());
    p.ee.pc = 0x8010_0000;
    // Counts, and kicks the packet at TOP. The second one repeats its colour
    // for one more point.
    load_vu1(&mut p, &[
        (NOPU, 0x8000_06BC | 1 << 16),
        (NOPU, 0x08 << 25 | 3 << 16 | 40),
        (NOPU, 0x09 << 25 | 3 << 16 | 3 << 11 | 1),
        (NOPU, NOPL),
        (NOPU, 0x29 << 25 | 3 << 11 | 0x7FD),
        (NOPU, NOPL),
        (NOPU | E_BIT, 0x8000_06FC | 1 << 11),
        (NOPU, NOPL),
        (NOPU, 0x8000_06BC | 1 << 16),
        (NOPU, 15 << 21 | 1 << 16 | 1 << 11 | 2),
        (NOPU, NOPL),
        (NOPU, 1 << 25 | 15 << 21 | 1 << 16 | 1 << 11 | 4),
        (NOPU | E_BIT, 0x8000_06FC | 1 << 11),
        (NOPU, NOPL),
    ]);
    p.set_renderer_gpu(true);
    p.install_renderer(Box::new(Patient { seen: seen.clone(), naps }));
    p.set_lazy_present(true);
    p.set_vu1_pipe(piped);
    for _ in 0..3 { p.run_frame(); }
    assert_eq!(p.bus.piped(), piped);
    // In pieces of a chain, some of them elsewhere.
    let mut at = 0x20_0000;
    let mut quads: Vec<[u32; 4]> = words.chunks(4).map(|q| std::array::from_fn(|i| q.get(i).copied().unwrap_or(0))).collect();
    let mut far = 0x40_0000;
    p.bus.dmac.write(D_CTRL, CTRL_DMAE);
    p.bus.dmac.write(CH_BASE[CH_VIF1] + TADR, at);
    while !quads.is_empty() {
        let n = quads.len().min(1 + (quads.len() * 7) % 90);
        let rest = quads.split_off(n);
        let last = rest.is_empty();
        let (id, to) = if last { (TAG_END, at + 16) } else if n % 3 == 0 { (TAG_REF, far) } else { (TAG_CNT, at + 16) };
        put_qw(&mut p.bus.ram, at, tag(id, n as u32, to, false, [0; 2]));
        for (i, q) in quads.iter().enumerate() { put_qw(&mut p.bus.ram, to + 16 * i as u32, *q); }
        if to == far { far += 16 * n as u32; at += 16; } else { at += 16 * (n as u32 + 1); }
        quads = rest;
    }
    if !path3.is_empty() {
        p.bus.write128(0x1000_5000, vcode(CMD_MSKPATH3, 0, 0x8000) as u128);
        p.run_cycles(1000);
        assert!(p.bus.gif.vif_mask);
        for (i, q) in path3.iter().enumerate() { put_qw(&mut p.bus.ram, 0x60_0000 + 16 * i as u32, *q); }
        p.bus.dmac.write(CH_BASE[CH_GIF] + MADR, 0x60_0000);
        p.bus.dmac.write(CH_BASE[CH_GIF] + QWC, path3.len() as u32);
        start(&mut p.bus, CH_GIF, CHCR_DIR);
        p.run_cycles(1000);
    }
    start(&mut p.bus, CH_VIF1, MOD_CHAIN << 2 | CHCR_DIR);
    let mut turns = 0;
    while p.bus.dmac.ch[CH_VIF1].running() || !p.bus.vif1.idle() {
        p.run_cycles(3000);
        if p.bus.vif1.stalled() { p.bus.write32(0x1000_3C10, FBRST_STC); }
        turns += 1;
        assert!(turns < 20_000, "VIF1 does not go on");
    }
    for _ in 0..4 { p.run_frame(); }
    assert_eq!(p.bus.piped(), piped);
    p.set_vu1_pipe(false);
    p.run_frame();
    let events = gs::run::expand(&seen.lock().unwrap());
    (events, p)
}

/// VU1 beside the machine draws the same in the same order as VU1 at the
/// machine, and leaves its memory and VIF1 the same.
#[cfg(target_arch = "x86_64")]
#[test]
fn vu1_beside_the_machine_does_the_same_work() {
    for seed in 0..40 {
        let words = vif1_list(seed, false);
        let ((plain, a), (piped, b)) = (run_vif1_list(&words, false, None), run_vif1_list(&words, true, Some(seed)));
        assert!(plain.len() > 40, "seed {seed}: {}", plain.len());
        let text = |e: &[gs::GsEvent]| e.iter().map(|e| format!("{e:?}")).collect::<Vec<_>>();
        let (x, y) = (text(&plain), text(&piped));
        if let Some(i) = (0..x.len().max(y.len())).find(|&i| x.get(i) != y.get(i)) {
            panic!("seed {seed}: event {i} of {} / {}: {:?} / {:?}", x.len(), y.len(), x.get(i), y.get(i));
        }
        assert!(a.bus.vu1.data[..] == b.bus.vu1.data[..] && a.bus.vu1.micro[..] == b.bus.vu1.micro[..], "seed {seed}: memory");
        let state = |p: &Ps2| { let v = &p.bus.vif1; (v.r, v.c, v.mask, v.mode, v.mark, v.num, v.itops, v.base, v.ofst, v.tops, v.top) };
        assert_eq!(state(&a), state(&b), "seed {seed}");
    }
}

/// A list opens PATH3's mask for some twenty bus cycles at a time: each time
/// one texture gets through, however long the program ran before it and
/// however large the texture is. Its packet begins with idle writes that last
/// longer than the opening (Shinobido).
#[cfg(target_arch = "x86_64")]
#[test]
fn an_opening_of_path3s_mask_lets_one_packet_through() {
    let (mut words, mut path3) = (Vec::new(), Vec::new());
    for k in 0..60u32 {
        // The program before it counts for up to 2700 cycles.
        while words.len() % 2 != 1 { words.push(0); }
        words.push(vcode(CMD_MPG, 1, 1));
        words.extend([0x08 << 25 | 3 << 16 | (1 + k * 397 % 900), NOPU]);
        words.push(vcode(0x6C, 4, 1 << 15));
        words.extend(gif_tag(3, true, 0, 1, 0xE));
        words.extend([0, 0, gs::PRIM as u32, 0]);
        words.extend([k, 0x3F80_0000, gs::RGBAQ as u32, 0]);
        words.extend([k << 16 | k, k, gs::XYZ2 as u32, 0]);
        words.extend([vcode(CMD_MSCALF, 0, 0), vcode(CMD_FLUSH, 0, 0), vcode(CMD_FLUSHA, 0, 0)]);
        words.push(vcode(CMD_MSKPATH3, 0, 0));
        words.extend(vec![0; 84]);
        words.extend([vcode(CMD_MSKPATH3, 0, 0x8000), vcode(CMD_FLUSHA, 0, 0)]);

        let rows = [2, 8, 32, 64][k as usize % 4];
        path3.push(gif_tag(64, false, 0, 1, 0xE));
        path3.extend([[0, 0, 0x7F, 0]; 64]);
        path3.push(gif_tag(3, false, 0, 1, 0xE));
        path3.push([0, 0x1_0000 | 0x1000 + k * 64, gs::BITBLTBUF as u32, 0]);
        path3.push([32, rows, gs::TRXREG as u32, 0]);
        path3.push([0, 0, gs::TRXDIR as u32, 0]);
        path3.push(gif_tag(8 * rows, true, 2, 0, 0));
        path3.extend(vec![[k; 4]; 8 * rows as usize]);
    }
    words.push(vcode(CMD_FLUSH, 0, 0));
    // The numbers of the points and, from 100 on, of the textures.
    let order = |piped| {
        let (events, _) = run_lists(&words, &path3, piped, None);
        events.iter().filter_map(|e| match e {
            gs::GsEvent::Prim(p) => Some(p.v[0].z),
            gs::GsEvent::Transfer { bitbltbuf, .. } => Some(100 + ((bitbltbuf >> 32) as u32 & 0x3FFF) / 64 - 64),
            _ => None,
        }).collect::<Vec<_>>()
    };
    let right: Vec<u32> = (0..60).flat_map(|k| [k, 100 + k]).collect();
    assert_eq!(order(false), right, "VU1 at the machine");
    assert_eq!(order(true), right, "VU1 beside the machine");
}

/// A frontend lowers the resolution when the GPU is waited for: not when it is
/// VU1.
#[cfg(target_arch = "x86_64")]
#[test]
fn waiting_for_vu1_is_not_waiting_for_the_gpu() {
    let (_, mut p) = run_vif1_list(&vif1_list(3, false), true, Some(5));
    let profile = p.take_profile();
    assert!(profile.vu1 > 0 && profile.gpu_wait == 0, "{} {}", profile.vu1, profile.gpu_wait);
}

/// How fast the threads are makes no difference, not even for programs that
/// race VIF1's data.
#[cfg(target_arch = "x86_64")]
#[test]
fn vu1_beside_the_machine_ends_the_same_at_any_speed() {
    for seed in 0..25 {
        let words = vif1_list(seed + 1000, true);
        let (events, mut first) = run_vif1_list(&words, true, None);
        let first = first.save_state();
        for naps in [1, 77] {
            let (again, mut p) = run_vif1_list(&words, true, Some(naps * 0x1234_5677));
            assert!(events == again, "seed {seed}: events");
            assert!(first == p.save_state(), "seed {seed}: state");
        }
    }
}
