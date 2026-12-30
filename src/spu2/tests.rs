//! SPU2 tests: every block checked against hand-computed values from the
//! documented formulas and tables.

use super::mem::SoundMem;
use super::reverb::{Reverb, ReverbRegs, slot};
use super::tables::GAUSS;
use super::unit::*;
use super::voice::{
    BLOCK_SAMPLES, Envelope, FLAG_END, FLAG_REPEAT, FLAG_START, Phase, Rate, Voice, decode_block,
};
use super::{CYCLES_PER_SAMPLE, Spu2};
use aruan_snap::{Reader, Writer};

// ---- helpers ---------------------------------------------------------------

/// One ADPCM block: header (shift, filter, flags) and 28 nibbles.
fn block(shift: u16, filter: u16, flags: u8, nibbles: &[u8; 28]) -> [u16; 8] {
    let mut w = [0u16; 8];
    w[0] = shift | filter << 4 | (flags as u16) << 8;
    for (i, &n) in nibbles.iter().enumerate() {
        w[1 + i / 4] |= ((n & 0xF) as u16) << ((i % 4) * 4);
    }
    w
}

fn reg(core: usize, off: u32) -> u32 {
    core as u32 * 0x400 + off
}

fn set_addr(s: &mut Spu2, core: usize, off: u32, a: u32) {
    s.write16(reg(core, off), (a >> 16) as u16);
    s.write16(reg(core, off + 2), a as u16);
}

fn voice_reg(core: usize, v: usize, r: u32) -> u32 {
    reg(core, v as u32 * 0x10 + r)
}

fn voice_addr(v: usize, r: u32) -> u32 {
    VADDR + v as u32 * VADDR_STRIDE + r
}

/// Writes words into sound memory through TSA and the DMA port.
fn poke(s: &mut Spu2, core: usize, a: u32, data: &[u16]) {
    set_addr(s, core, TSA, a);
    s.dma_write(core, data);
}

fn ticks(s: &mut Spu2, n: u64) {
    s.advance(n * CYCLES_PER_SAMPLE);
}

fn key_on(s: &mut Spu2, core: usize, v: usize) {
    if v < 16 {
        s.write16(reg(core, KON), 1 << v);
    } else {
        s.write16(reg(core, KON + 2), 1 << (v - 16));
    }
}

fn nax(s: &mut Spu2, core: usize, v: usize) -> u32 {
    let hi = s.read16(reg(core, voice_addr(v, 8))) as u32;
    let lo = s.read16(reg(core, voice_addr(v, 0xA))) as u32;
    hi << 16 | lo
}

fn endx(s: &mut Spu2, core: usize) -> u32 {
    s.read16(reg(core, ENDX)) as u32 | (s.read16(reg(core, ENDX + 2)) as u32) << 16
}

fn lin_attack(shift: u32, step: u32) -> u16 {
    ((shift << 10) | (step << 8)) as u16
}

// ---- tables ----------------------------------------------------------------

#[test]
fn gauss_weights_sum_as_documented() {
    // Each set of four weights sums to 0x7F7F..0x7F81 (documented).
    for i in 0..256 {
        let s = GAUSS[0xFF - i] + GAUSS[0x1FF - i] + GAUSS[0x100 + i] + GAUSS[i];
        assert!((0x7F7F..=0x7F81).contains(&s), "i={i:#x} sum={s:#x}");
    }
    assert_eq!(GAUSS[0], -1);
    assert_eq!(GAUSS[0x1FF], 0x59B3);
}

// ---- ADPCM -----------------------------------------------------------------

#[test]
fn adpcm_filter0_shift12_gives_the_nibbles() {
    let mut nib = [0u8; 28];
    for (i, n) in nib.iter_mut().enumerate() {
        *n = i as u8 & 0xF;
    }
    let b = block(12, 0, 0x5A, &nib);
    let mut hist = [0; 2];
    let mut out = [0i16; 28];
    let flags = decode_block(&b, &mut hist, &mut out);
    assert_eq!(flags, 0x5A);
    for i in 0..28 {
        let n = (i & 0xF) as i16;
        let want = if n >= 8 { n - 16 } else { n };
        assert_eq!(out[i], want, "sample {i}");
    }
    assert_eq!(hist, [out[27] as i32, out[26] as i32]);
}

#[test]
fn adpcm_filter1_converges_by_hand() {
    // new = 1 + (60 * old + 32) >> 6: 1 2 3 4 5 6 7 8 9 9 9 ...
    let b = block(12, 1, 0, &[1; 28]);
    let mut hist = [0; 2];
    let mut out = [0i16; 28];
    decode_block(&b, &mut hist, &mut out);
    assert_eq!(&out[..10], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 9]);
    assert!(out[10..].iter().all(|&s| s == 9));
}

#[test]
fn adpcm_filters_2_3_4_from_history() {
    // One sample of 0 after history (old = 1000, older = 500).
    for (f, want) in [
        (2u16, (1000 * 115 - 500 * 52 + 32) >> 6),
        (3, (1000 * 98 - 500 * 55 + 32) >> 6),
        (4, (1000 * 122 - 500 * 60 + 32) >> 6),
    ] {
        let mut hist = [1000, 500];
        let mut out = [0i16; 28];
        decode_block(&block(12, f, 0, &[0; 28]), &mut hist, &mut out);
        assert_eq!(out[0] as i32, want, "filter {f}");
    }
}

#[test]
fn adpcm_shift_sign_clamp_and_reserved_shift() {
    let mut out = [0i16; 28];
    // shift 0: nibble 7 -> 7 << 12; nibble -1 -> -4096.
    let mut nib = [0u8; 28];
    nib[0] = 7;
    nib[1] = 0xF;
    decode_block(&block(0, 0, 0, &nib), &mut [0; 2], &mut out);
    assert_eq!(out[0], 28672);
    assert_eq!(out[1], -4096);
    // Filter 2 on a big step saturates: 28672 + (28672 * 115 + 32) >> 6.
    decode_block(&block(0, 2, 0, &[7; 28]), &mut [0; 2], &mut out);
    assert_eq!(out[0], 28672);
    assert_eq!(out[1], 32767);
    // Reserved shift 13 decodes as 9: 1 << 12 >> 9 = 8.
    decode_block(&block(13, 0, 0, &[1; 28]), &mut [0; 2], &mut out);
    assert_eq!(out[0], 8);
}

// ---- loop flags / ENDX ---------------------------------------------------------

#[test]
fn loop_flags_set_lsa_endx_and_jump_back() {
    let mut s = Spu2::new();
    let a = 0x5000;
    let mut data = Vec::new();
    data.extend(block(12, 0, FLAG_START, &[1; 28]));
    data.extend(block(12, 0, 0, &[2; 28]));
    data.extend(block(12, 0, FLAG_END | FLAG_REPEAT, &[3; 28]));
    poke(&mut s, 0, a, &data);
    set_addr(&mut s, 0, voice_addr(5, 0), a);
    s.write16(voice_reg(0, 5, 4), 0x1000); // one sample per tick
    key_on(&mut s, 0, 5);
    ticks(&mut s, 1);
    // Start flag of the first block copies its address to LSAX.
    let lsa = (s.read16(reg(0, voice_addr(5, 4))) as u32) << 16
        | s.read16(reg(0, voice_addr(5, 6))) as u32;
    assert_eq!(lsa, a);
    assert_eq!(nax(&mut s, 0, 5), a);
    ticks(&mut s, 28);
    assert_eq!(nax(&mut s, 0, 5), a + 8);
    assert_eq!(endx(&mut s, 0), 0);
    ticks(&mut s, 28);
    assert_eq!(nax(&mut s, 0, 5), a + 16);
    ticks(&mut s, 28);
    // End + repeat: ENDX set, back at the loop start, still playing.
    assert_eq!(endx(&mut s, 0), 1 << 5);
    assert_eq!(nax(&mut s, 0, 5), a);
    // Key on clears the voice's ENDX bit.
    key_on(&mut s, 0, 5);
    ticks(&mut s, 1);
    assert_eq!(endx(&mut s, 0), 0);
}

#[test]
fn end_without_repeat_releases_with_zero_envelope() {
    let mut s = Spu2::new();
    let a = 0x6000;
    poke(&mut s, 1, a, &block(12, 0, FLAG_END, &[4; 28]));
    poke(
        &mut s,
        1,
        0x7000,
        &block(12, 0, FLAG_START | FLAG_END | FLAG_REPEAT, &[0; 28]),
    );
    set_addr(&mut s, 1, voice_addr(20, 0), a);
    s.write16(voice_reg(1, 20, 4), 0x4000); // 4 samples per tick
    s.write16(voice_reg(1, 20, 6), lin_attack(0, 0)); // fastest attack
    key_on(&mut s, 1, 20);
    ticks(&mut s, 3);
    assert!(s.read16(voice_reg(1, 20, 0xA)) > 0);
    // The block has no start flag: a software write to LSAX (after the key
    // on) redirects the one-shot to a silent loop.
    set_addr(&mut s, 1, voice_addr(20, 4), 0x7000);
    ticks(&mut s, 4); // 28 samples played
    assert_eq!(endx(&mut s, 1), 1 << 20);
    assert_eq!(s.read16(voice_reg(1, 20, 0xA)), 0);
    assert_eq!(nax(&mut s, 1, 20), 0x7000);
    // The release ends at once (level 0).
    assert_eq!(s.cores[1].voices[20].phase, Phase::Release);
    ticks(&mut s, 1);
    assert_eq!(s.cores[1].voices[20].phase, Phase::Off);
}

#[test]
fn nax_write_redirects_the_next_block() {
    let mut s = Spu2::new();
    poke(&mut s, 0, 0x100, &block(12, 0, 0, &[1; 28]));
    poke(&mut s, 0, 0x900, &block(12, 0, 0, &[5; 28]));
    set_addr(&mut s, 0, voice_addr(0, 0), 0x100);
    s.write16(voice_reg(0, 0, 4), 0x4000);
    key_on(&mut s, 0, 0);
    ticks(&mut s, 2);
    set_addr(&mut s, 0, voice_addr(0, 8), 0x900);
    ticks(&mut s, 5);
    assert_eq!(nax(&mut s, 0, 0), 0x900);
}

// ---- ADSR / sweeps ---------------------------------------------------------

fn rate(shift: u32, step: u32, exp: bool, dec: bool) -> Rate {
    Rate {
        shift,
        step,
        exp,
        dec,
        neg: false,
        fixed: false,
    }
}

#[test]
fn linear_increase_steps_by_shift() {
    // Shift 0, step 0: +7 << 11 every tick.
    let mut e = Envelope::default();
    let r = rate(0, 0, false, false);
    e.tick(r);
    assert_eq!(e.level, 14336);
    e.tick(r);
    assert_eq!(e.level, 28672);
    e.tick(r);
    assert_eq!(e.level, 0x7FFF);
    // Shift 11, step 3: +4 every tick.
    let mut e = Envelope::default();
    for _ in 0..10 {
        e.tick(rate(11, 3, false, false));
    }
    assert_eq!(e.level, 40);
    // Shift 13, step 0: +7 every 4th tick.
    let mut e = Envelope::default();
    let mut seen = Vec::new();
    for _ in 0..12 {
        e.tick(rate(13, 0, false, false));
        seen.push(e.level);
    }
    assert_eq!(seen, [0, 0, 0, 7, 7, 7, 7, 14, 14, 14, 14, 21]);
}

#[test]
fn exponential_increase_slows_above_0x6000() {
    // Shift 0 (< 10): step / 4 above 0x6000.
    let mut e = Envelope {
        level: 0x6001,
        counter: 0,
    };
    e.tick(rate(0, 0, true, false));
    assert_eq!(e.level, 0x6001 + (14336 >> 2));
    // Shift 12 (>= 11): one step every 2 * 4 ticks.
    let mut e = Envelope {
        level: 0x6001,
        counter: 0,
    };
    for _ in 0..7 {
        e.tick(rate(12, 0, true, false));
    }
    assert_eq!(e.level, 0x6001);
    e.tick(rate(12, 0, true, false));
    assert_eq!(e.level, 0x6001 + 7);
    // Shift 10: step / 2 and the counter at half rate.
    let mut e = Envelope {
        level: 0x7000,
        counter: 0,
    };
    e.tick(rate(10, 0, true, false));
    assert_eq!(e.level, 0x7000);
    e.tick(rate(10, 0, true, false));
    assert_eq!(e.level, 0x7000 + ((7 << 1) >> 1));
}

#[test]
fn exponential_decrease_scales_by_level() {
    let mut e = Envelope {
        level: 0x7FFF,
        counter: 0,
    };
    let r = Rate {
        fixed: true,
        ..rate(0, 0, true, true)
    };
    e.tick(r);
    // -8 << 11 = -16384; -16384 * 32767 >> 15 = -16384.
    assert_eq!(e.level, 0x7FFF - 16384);
    e.tick(r);
    assert_eq!(e.level, 16383 + ((-16384 * 16383) >> 15));
    for _ in 0..40 {
        e.tick(r);
    }
    assert_eq!(e.level, 0);
}

#[test]
fn all_ones_rate_never_steps() {
    let mut e = Envelope {
        level: 0x1234,
        counter: 0,
    };
    for _ in 0..100_000 {
        e.tick(rate(0x1F, 3, false, false));
    }
    assert_eq!(e.level, 0x1234);
    let mut e = Envelope {
        level: 0x1234,
        counter: 0,
    };
    let rel = Rate {
        fixed: true,
        ..rate(0x1F, 0, false, true)
    };
    for _ in 0..100_000 {
        e.tick(rel);
    }
    assert_eq!(e.level, 0x1234);
}

#[test]
fn adsr_runs_attack_decay_sustain_release() {
    let mut v = Voice::default();
    // Attack linear shift 0 step 0, decay shift 0, sustain level 7
    // (0x4000), sustain linear decrease shift 31 step 3 (frozen), release
    // linear shift 0.
    v.adsr1 = lin_attack(0, 0) | 7;
    v.adsr2 = 0x4000 | (0x1F << 8) | (3 << 6);
    v.phase = Phase::Attack;
    let mut levels = Vec::new();
    for _ in 0..6 {
        v.envelope_tick();
        levels.push((v.phase, v.env.level));
    }
    assert_eq!(levels[0], (Phase::Attack, 14336));
    assert_eq!(levels[1], (Phase::Attack, 28672));
    assert_eq!(levels[2], (Phase::Decay, 0x7FFF));
    // Decay: exponential, -16384 * level >> 15.
    assert_eq!(levels[3], (Phase::Sustain, 0x7FFF - 16384));
    // Sustain held (frozen rate).
    assert_eq!(levels[5], (Phase::Sustain, 0x7FFF - 16384));
    v.key_off();
    let mut n = 0;
    while v.phase != Phase::Off {
        v.envelope_tick();
        n += 1;
        assert!(n < 10);
    }
    // Linear release -8 << 11 = -16384 per tick: 16383 -> 0 in one tick.
    assert_eq!(n, 1);
    assert_eq!(v.env.level, 0);
}

#[test]
fn envx_through_registers_after_key_on() {
    let mut s = Spu2::new();
    poke(
        &mut s,
        0,
        0x200,
        &block(12, 0, FLAG_START | FLAG_END | FLAG_REPEAT, &[0; 28]),
    );
    set_addr(&mut s, 0, voice_addr(3, 0), 0x200);
    // Linear attack shift 11 step 0: +7 per tick.
    s.write16(voice_reg(0, 3, 6), lin_attack(11, 0));
    s.write16(voice_reg(0, 3, 8), 0x1F << 8 | 3 << 6);
    key_on(&mut s, 0, 3);
    // Key on is applied at the next tick, where the envelope also steps.
    assert_eq!(s.read16(voice_reg(0, 3, 0xA)), 0);
    ticks(&mut s, 10);
    assert_eq!(s.read16(voice_reg(0, 3, 0xA)), 70);
    // Key off: linear release shift 11 = -8 per tick.
    s.write16(voice_reg(0, 3, 8), 0x1F << 8 | 3 << 6 | 11);
    s.write16(reg(0, KOFF), 1 << 3);
    ticks(&mut s, 5);
    assert_eq!(s.read16(voice_reg(0, 3, 0xA)), 70 - 5 * 8);
}

#[test]
fn volume_sweep_and_fixed_volume() {
    let mut s = Spu2::new();
    // Fixed: bits 14-0 are volume / 2.
    s.write16(voice_reg(0, 1, 0), 0x2000);
    s.write16(voice_reg(0, 1, 2), 0x7000); // -0x1000 * 2
    ticks(&mut s, 1);
    assert_eq!(s.read16(voice_reg(0, 1, 0xC)), 0x4000);
    assert_eq!(s.read16(voice_reg(0, 1, 0xE)) as i16, -0x2000);
    // Sweep linear increase, shift 0, step 0: +14336 per tick, to 0x7FFF.
    s.write16(voice_reg(0, 1, 0), 0x8000);
    ticks(&mut s, 1);
    assert_eq!(s.read16(voice_reg(0, 1, 0xC)), 0x4000 + 14336);
    ticks(&mut s, 1);
    assert_eq!(s.read16(voice_reg(0, 1, 0xC)), 0x7FFF);
    // Linear decrease shift 0 step 0: -16384 per tick, floors at 0.
    s.write16(voice_reg(0, 1, 0), 0x8000 | 0x2000);
    ticks(&mut s, 1);
    assert_eq!(s.read16(voice_reg(0, 1, 0xC)), 0x7FFF - 16384);
    ticks(&mut s, 2);
    assert_eq!(s.read16(voice_reg(0, 1, 0xC)), 0);
    // Master volume: same rules (MVOLX in the volume block).
    s.write16(0x760, 0x3FFF);
    ticks(&mut s, 1);
    assert_eq!(s.read16(0x760 + 0x10), 0x7FFE);
}

// ---- pitch / interpolation / noise / PMON ----------------------------------

#[test]
fn pitch_steps_and_clips_at_0x4000() {
    let mut mem = SoundMem::new();
    let mut v = Voice::default();
    v.pitch = 0x1000;
    v.key_on(0x40, &mut mem);
    for _ in 0..27 {
        v.advance(None, &mut mem);
    }
    assert_eq!(v.addr, 0x40);
    assert_eq!(v.counter, 27 << 12);
    v.advance(None, &mut mem);
    assert_eq!(v.addr, 0x48);
    // 0x5000 runs at 0x4000.
    let mut v = Voice::default();
    v.pitch = 0x5000;
    v.key_on(0, &mut mem);
    v.advance(None, &mut mem);
    assert_eq!(v.counter, 0x4000);
    // 0x0C00: three quarters of a sample per tick.
    let mut v = Voice::default();
    v.pitch = 0x0C00;
    v.key_on(0, &mut mem);
    v.advance(None, &mut mem);
    assert_eq!(v.counter, 0xC00);
}

#[test]
fn pitch_modulation_by_previous_voice() {
    let mut mem = SoundMem::new();
    let mut v = Voice::default();
    v.pitch = 0x1000;
    v.key_on(0, &mut mem);
    // Factor = out + 0x8000: 0x7FFF -> (0x1000 * 0xFFFF) >> 15 = 0x1FFF.
    v.advance(Some(0x7FFF), &mut mem);
    assert_eq!(v.counter, 0x1FFF);
    // -0x8000 -> factor 0 -> no step.
    v.advance(Some(-0x8000), &mut mem);
    assert_eq!(v.counter, 0x1FFF);
    // 0 -> factor 0x8000 -> pitch unchanged.
    v.advance(Some(0), &mut mem);
    assert_eq!(v.counter, 0x2FFF);
}

#[test]
fn interpolation_uses_the_documented_weights() {
    let mut v = Voice::default();
    // Impulse on the "older" sample at fraction 0: gauss[0x1FF] * x >> 15.
    v.buf[1] = 0x4000;
    v.counter = 0;
    assert_eq!(v.interpolate(), (0x59B3 * 0x4000) >> 15);
    // Fraction 0x80 on a constant: the four weights' sum, term by term.
    v.buf = [1000; 31];
    v.counter = 0x80 << 4;
    let i = 0x80;
    let want = (GAUSS[0xFF - i] * 1000 >> 15)
        + (GAUSS[0x1FF - i] * 1000 >> 15)
        + (GAUSS[0x100 + i] * 1000 >> 15)
        + (GAUSS[i] * 1000 >> 15);
    assert_eq!(v.interpolate(), want);
    assert!((993..=1000).contains(&want));
}

#[test]
fn noise_sequence_by_hand() {
    let mut s = Spu2::new();
    // Shift 15, step 3 (7): fires every tick. Level 0 -> 1 3 7 .. 2047 4094.
    s.write16(reg(0, ATTR), 0xF << 10 | 3 << 8);
    poke(
        &mut s,
        0,
        0x300,
        &block(12, 0, FLAG_START | FLAG_END | FLAG_REPEAT, &[0; 28]),
    );
    set_addr(&mut s, 0, voice_addr(0, 0), 0x300);
    s.write16(reg(0, NON), 1);
    let mut want = Vec::new();
    let mut l: u16 = 0;
    for _ in 0..12 {
        let p = ((l >> 15) ^ (l >> 12) ^ (l >> 11) ^ (l >> 10) ^ 1) & 1;
        l = l << 1 | p;
        want.push(l);
    }
    assert_eq!(
        &want[..12],
        &[1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047, 4094]
    );
    // Voice 0 at full envelope and volume plays the noise level.
    s.write16(voice_reg(0, 0, 0), 0x3FFF);
    s.write16(voice_reg(0, 0, 0xA), 0x7FFF);
    let mut got = Vec::new();
    for _ in 0..12 {
        ticks(&mut s, 1);
        got.push(s.cores[0].voices[0].out);
    }
    let exp: Vec<i32> = want
        .iter()
        .map(|&l| (l as i16 as i32 * 0x7FFF) >> 15)
        .collect();
    assert_eq!(got, exp);
}

// ---- IRQ ------------------------------------------------------------------

#[test]
fn irqa_hit_by_voice_read_and_acknowledged_by_attr() {
    let mut s = Spu2::new();
    let a = 0x8000;
    poke(&mut s, 0, a, &block(12, 0, 0, &[0; 28]));
    poke(
        &mut s,
        0,
        a + 8,
        &block(12, 0, FLAG_END | FLAG_REPEAT, &[0; 28]),
    );
    set_addr(&mut s, 1, IRQA, a + 8 + 3); // inside the second block
    s.write16(reg(1, ATTR), ATTR_IRQ);
    set_addr(&mut s, 0, voice_addr(2, 0), a);
    s.write16(voice_reg(0, 2, 4), 0x4000);
    key_on(&mut s, 0, 2);
    ticks(&mut s, 1);
    assert!(!s.irq());
    ticks(&mut s, 7); // second block fetched
    assert!(s.irq());
    assert_eq!(s.read16(0x7C2), 1 << 3);
    assert_eq!(s.read16(reg(1, STATX)) & 0x40, 0x40);
    // Acknowledge: clear the core's ATTR IRQ enable.
    s.write16(reg(1, ATTR), 0);
    assert!(!s.irq());
    assert_eq!(s.read16(0x7C2), 0);
    // Disabled: the voice keeps looping over the address, no IRQ.
    ticks(&mut s, 50);
    assert!(!s.irq());
}

#[test]
fn irqa_hit_by_dma_write_read_and_data_port() {
    let mut s = Spu2::new();
    set_addr(&mut s, 0, IRQA, 0x1234);
    s.write16(reg(0, ATTR), ATTR_IRQ);
    poke(&mut s, 0, 0x1000, &[0; 0x200]);
    assert!(!s.irq());
    poke(&mut s, 0, 0x1200, &[0; 0x40]);
    assert!(s.irq());
    assert_eq!(s.read16(0x7C2), 1 << 2);
    s.write16(reg(0, ATTR), 0);
    s.write16(reg(0, ATTR), ATTR_IRQ);
    set_addr(&mut s, 0, TSA, 0x1230);
    let mut out = [0u16; 4];
    s.dma_read(0, &mut out);
    assert!(!s.irq());
    s.dma_read(0, &mut out);
    assert!(s.irq());
    s.write16(reg(0, ATTR), 0);
    s.write16(reg(0, ATTR), ATTR_IRQ);
    set_addr(&mut s, 0, TSA, 0x1234);
    s.write16(reg(0, STD), 7);
    assert!(s.irq());
}

// ---- transfers ------------------------------------------------------------

#[test]
fn dma_write_read_round_trip_and_data_port() {
    let mut s = Spu2::new();
    let data: Vec<u16> = (0..0x1000u32).map(|i| (i * 7919) as u16).collect();
    // Core 1's port, wrapping at the end of memory.
    poke(&mut s, 1, 0xFF800, &data);
    assert_eq!(s.ram()[0xFF800], data[0]);
    assert_eq!(s.ram()[0x7FF], data[0xFFF]);
    set_addr(&mut s, 0, TSA, 0xFF800);
    let mut back = vec![0u16; data.len()];
    s.dma_read(0, &mut back);
    assert_eq!(back, data);
    // The TSA register keeps the written value.
    assert_eq!(s.read16(reg(0, TSA + 2)), 0xF800);
    // Data port: writes, then reads, step the transfer address.
    set_addr(&mut s, 0, TSA, 0x40);
    for v in [0xAAAA, 0xBBBB, 0xCCCC] {
        s.write16(reg(0, STD), v);
    }
    assert_eq!(&s.ram()[0x40..0x43], &[0xAAAA, 0xBBBB, 0xCCCC]);
    set_addr(&mut s, 0, TSA, 0x41);
    assert_eq!(s.read16(reg(0, STD)), 0xBBBB);
    assert_eq!(s.read16(reg(0, STD)), 0xCCCC);
}

#[test]
fn stream_and_external_dry_routes_are_independent() {
    // Core 0 receives PCM from DMA, core 1 only mixes core 0.
    let mut s = Spu2::new();
    for b in [0x760, 0x788] {
        s.write16(b, 0x3fff);
        s.write16(b + 2, 0x3fff);
    }
    for b in [0x76c, 0x790] {
        s.write16(b, 0x7fff);
        s.write16(b + 2, 0x7fff);
    }
    s.write16(0x198, 0x00c0);
    s.write16(0x598, 0x000c);
    s.write16(0x1b0, 1);
    let mut pcm = [1000; 512];
    pcm[256..].fill(2000);
    s.dma_write(0, &pcm);
    ticks(&mut s, 260);
    let a = s.take_audio();
    assert!((990..=1000).contains(&a[518]));
    assert!((1990..=2000).contains(&a[519]));
    s.write16(0x598, 0x00c0);
    ticks(&mut s, 3);
    assert!(s.take_audio().iter().all(|&x| x == 0));
}

#[test]
fn adma_cycles_the_input_halves_and_plays_them() {
    let mut s = Spu2::new();
    s.write16(reg(0, ADMAS), 1);
    assert!(s.adma_wants_data(0));
    let blk = |l: u16, r: u16| {
        let mut b = vec![l; 0x100];
        b.extend(std::iter::repeat_n(r, 0x100));
        b
    };
    // First block: half 0 is playing, so it lands in half 1.
    s.dma_write(0, &blk(1000, 0xF000));
    assert_eq!(s.ram()[0x2100], 1000);
    assert_eq!(s.ram()[0x2300], 0xF000);
    assert_eq!(s.ram()[0x2000], 0);
    assert!(!s.adma_wants_data(0));
    // A second block waits for half 0 to be played.
    s.dma_write(0, &blk(2000, 0xE000));
    assert_eq!(s.ram()[0x2000], 0);
    // Half-buffer IRQ: IRQA at the start of half 1 is hit when it is read.
    set_addr(&mut s, 0, IRQA, 0x2100);
    s.write16(reg(0, ATTR), ATTR_IRQ);
    // Route the stream: core 0 SIN dry -> core 0 out -> core 1 MIN dry.
    s.write16(reg(0, MMIX), MMIX_SINL | MMIX_SINR);
    s.write16(reg(1, MMIX), MMIX_MINL | MMIX_MINR);
    for c in 0..2u32 {
        let b = 0x760 + c * 0x28;
        s.write16(b, 0x3FFF); // MVOLL
        s.write16(b + 2, 0x3FFF);
        s.write16(b + 2 * AVOLL as u32, 0x7FFF);
        s.write16(b + 2 * AVOLL as u32 + 2, 0x7FFF);
        s.write16(b + 2 * BVOLL as u32, 0x7FFF);
        s.write16(b + 2 * BVOLL as u32 + 2, 0x7FFF);
    }
    ticks(&mut s, 0xFF);
    assert!(!s.irq());
    assert_eq!(s.ram()[0x2000], 0);
    ticks(&mut s, 1);
    // Half 0 played: the queued block fills it.
    assert_eq!(s.ram()[0x2000], 2000);
    assert_eq!(s.ram()[0x2200], 0xE000);
    assert!(s.adma_wants_data(0) == false);
    s.take_audio();
    ticks(&mut s, 2);
    assert!(s.irq());
    let a = s.take_audio();
    // 1000 through BVOL, MVOL (0x7FFE), AVOL, MVOL: a little under 1000.
    let l = a[2] as i32;
    let r = a[3] as i32;
    assert!((990..=1000).contains(&l), "{l}");
    assert!((-4096..=-4050).contains(&r), "{r}");
    // Half 1 played: free again, nothing queued -> wants data.
    ticks(&mut s, 0x100);
    assert!(s.adma_wants_data(0));
}

// ---- mixer / reverb ---------------------------------------------------------

/// A voice playing a constant 0x4000 through the selected paths.
fn tone(s: &mut Spu2, core: usize, v: usize) {
    s.write16(reg(core, ATTR), ATTR_UNMUTE);
    let nib = [4u8; 28]; // 4 << 12 >> 0... shift 0 -> 16384
    poke(
        s,
        core,
        0x10000,
        &block(0, 0, FLAG_START | FLAG_END | FLAG_REPEAT, &nib),
    );
    set_addr(s, core, voice_addr(v, 0), 0x10000);
    s.write16(voice_reg(core, v, 0), 0x3FFF);
    s.write16(voice_reg(core, v, 2), 0x3FFF);
    s.write16(voice_reg(core, v, 4), 0x1000);
    s.write16(voice_reg(core, v, 6), lin_attack(0, 0) | 0xF);
    s.write16(voice_reg(core, v, 8), 0x1F << 8 | 3 << 6);
    key_on(s, core, v);
}

#[test]
fn mixer_routes_voices_and_core0_into_core1() {
    let mut s = Spu2::new();
    tone(&mut s, 0, 0);
    s.write16(reg(0, VMIXL), 1); // left only
    s.write16(reg(0, MMIX), MMIX_MSNDL | MMIX_MSNDR);
    s.write16(reg(1, MMIX), MMIX_MINL | MMIX_MINR);
    for c in 0..2u32 {
        let b = 0x760 + c * 0x28;
        s.write16(b, 0x3FFF);
        s.write16(b + 2, 0x3FFF);
        s.write16(b + 2 * AVOLL as u32, 0x7FFF);
        s.write16(b + 2 * AVOLL as u32 + 2, 0x7FFF);
    }
    ticks(&mut s, 50);
    let a = s.take_audio();
    let (l, r) = (a[98] as i32, a[99] as i32);
    assert!(l > 15000 && l <= 16384, "{l}");
    assert_eq!(r, 0);
    // Core 1 without MIN: silence.
    s.write16(reg(1, MMIX), 0);
    ticks(&mut s, 2);
    assert!(s.take_audio().iter().all(|&x| x == 0));
    // Mute on core 0 silences its voices.
    s.write16(reg(1, MMIX), MMIX_MINL | MMIX_MINR);
    s.write16(reg(0, ATTR), 0);
    ticks(&mut s, 2);
    assert!(s.take_audio().iter().all(|&x| x == 0));
}

/// Two loud voices on each core. The exact output is cut to 16 bits, the open
/// one is not, and both are the same while nothing is cut.
#[test]
fn the_open_output_keeps_what_the_exact_one_cuts() {
    let play = |voices: usize| {
        let mut s = Spu2::new();
        for c in 0..2 {
            for v in 0..voices { tone(&mut s, c, v); }
            let b = 0x760 + c as u32 * 0x28;
            for r in [0, 2] { s.write16(b + r, 0x3FFF); }
            for r in [0, 2] { s.write16(b + 2 * AVOLL as u32 + r, 0x7FFF); }
            for r in [VMIXL, VMIXR] { s.write16(reg(c, r), 3); }
            s.write16(reg(c, MMIX), MMIX_MSNDL | MMIX_MSNDR | MMIX_MINL | MMIX_MINR);
        }
        s
    };
    let run = |voices: usize| {
        let (mut a, mut b) = (play(voices), play(voices));
        ticks(&mut a, 60);
        ticks(&mut b, 60);
        (a.take_audio(), b.take_open_audio())
    };
    let (exact, open) = run(2);
    assert_eq!(exact.len(), open.len());
    assert!(exact[100] >= 32765 && (60000..=65536).contains(&open[100]), "{} {}", exact[100], open[100]);
    let (exact, open) = run(1);
    assert!(open[100] > 29000 && open.iter().zip(&exact).all(|(o, e)| *o == *e as i32));
}

/// The public "Hall" reverb preset (PS1 units of 8 bytes, here x4 words).
fn hall_regs(esa: u32) -> ReverbRegs {
    use slot::*;
    let mut addr = [0u32; 22];
    for (s, v) in [
        (APF1_DISP, 0x01A5),
        (APF2_DISP, 0x0139),
        (SAME_L_DST, 0x15BA),
        (SAME_R_DST, 0x11BB),
        (COMB1_L, 0x14C2),
        (COMB1_R, 0x10BD),
        (COMB2_L, 0x11BC),
        (COMB2_R, 0x0DC1),
        (SAME_L_SRC, 0x11C0),
        (SAME_R_SRC, 0x0DC3),
        (DIFF_L_DST, 0x0DC0),
        (DIFF_R_DST, 0x09C1),
        (COMB3_L, 0x0BC4),
        (COMB3_R, 0x07C1),
        (COMB4_L, 0x0A00),
        (COMB4_R, 0x06CD),
        (DIFF_L_SRC, 0x09C2),
        (DIFF_R_SRC, 0x05C1),
        (APF1_L, 0x05C0),
        (APF1_R, 0x041A),
        (APF2_L, 0x0274),
        (APF2_R, 0x013A),
    ] {
        addr[s] = v * 4;
    }
    let vol = [
        0x6000u16, 0x5000, 0x4C00, 0xB800, 0xBC00, 0xC000, 0x6000, 0x5C00, 0x8000, 0x8000,
    ];
    ReverbRegs {
        esa,
        // Size 0xADE0 bytes.
        eea: esa + 0xADE0 / 2 - 1,
        addr,
        // vIIR, vCOMB1..4, vWALL, vAPF1, vAPF2, vLIN, vRIN.
        vol: vol.map(|v| v as i16 as i32),
    }
}

const REVERB_SECS: usize = 8;

fn run_reverb(write: bool) -> (Vec<[i32; 2]>, SoundMem) {
    let mut mem = SoundMem::new();
    let mut rv = Reverb::new();
    let regs = hall_regs(0x40000);
    rv.pos = regs.esa;
    let mut out = Vec::new();
    for t in 0..48_000 * REVERB_SECS {
        let x = if t < 4 { 0x7000 } else { 0 };
        out.push(rv.tick([x, -x], &regs, write, &mut mem));
    }
    (out, mem)
}

#[test]
fn reverb_impulse_is_delayed_bounded_decaying_and_deterministic() {
    let (out, mem) = run_reverb(true);
    // Nothing comes out before the shortest path through the buffer.
    assert!(out[..8].iter().all(|o| o[0].abs() < 64), "{:?}", &out[..8]);
    let energy = |r: &[[i32; 2]]| r.iter().map(|o| (o[0] as i64).pow(2)).sum::<i64>();
    let early = energy(&out[..48_000]);
    let late = energy(&out[out.len() - 48_000..]);
    assert!(early > 0, "the impulse reaches the output");
    assert!(late * 100 < early, "decays: early {early}, late {late}");
    assert!(
        out.iter()
            .all(|o| o[0].abs() <= 0x7FFF && o[1].abs() <= 0x7FFF)
    );
    // Writes stay inside the work area.
    assert!(mem.ram[..0x40000].iter().all(|&w| w == 0));
    assert!(mem.ram[0x40000 + 0xADE0 / 2..].iter().all(|&w| w == 0));
    // Deterministic.
    let (again, _) = run_reverb(true);
    assert_eq!(out, again);
    // Effects disabled: the buffer is never written.
    let (silent, mem) = run_reverb(false);
    assert!(mem.ram.iter().all(|&w| w == 0));
    assert!(silent.iter().all(|o| *o == [0, 0]));
}

#[test]
fn reverb_through_registers_adds_wet_signal() {
    let mut dry_only = Spu2::new();
    let mut with_fx = Spu2::new();
    for (s, fx) in [(&mut dry_only, false), (&mut with_fx, true)] {
        tone(s, 1, 4);
        s.write16(reg(1, VMIXL), 1 << 4);
        s.write16(reg(1, VMIXR), 1 << 4);
        s.write16(reg(1, VMIXEL), 1 << 4);
        s.write16(reg(1, VMIXER), 1 << 4);
        s.write16(reg(1, MMIX), 0xF00);
        s.write16(reg(1, ATTR), ATTR_UNMUTE | if fx { ATTR_FX } else { 0 });
        let regs = hall_regs(0x80000);
        set_addr(s, 1, ESA, regs.esa);
        s.write16(reg(1, EEA), (regs.eea >> 16) as u16);
        for (i, a) in regs.addr.iter().enumerate() {
            set_addr(s, 1, REV_ADDR + 4 * i as u32, *a);
        }
        let b = 0x760 + 0x28;
        for (i, v) in regs.vol.iter().enumerate() {
            s.write16(b + 2 * (REV_VOL + i) as u32, *v as u16);
        }
        s.write16(b, 0x3FFF);
        s.write16(b + 2, 0x3FFF);
        s.write16(b + 2 * EVOLL as u32, 0x4000);
        s.write16(b + 2 * EVOLL as u32 + 2, 0x4000);
        ticks(s, 4800);
    }
    let a = dry_only.take_audio();
    let b = with_fx.take_audio();
    assert_ne!(a, b);
    // The work area (0x80000 .. 0x8FFFF with EEA's low half fixed) was
    // written only with effects on.
    assert!(dry_only.ram()[0x80000..0x90000].iter().all(|&w| w == 0));
    assert!(with_fx.ram()[0x80000..0x90000].iter().any(|&w| w != 0));
}

// ---- whole unit -------------------------------------------------------------

fn busy_scene(s: &mut Spu2) {
    tone(s, 0, 0);
    tone(s, 1, 7);
    s.write16(reg(0, ATTR), ATTR_FX | 0x2A << 8);
    s.write16(reg(0, NON), 1 << 1);
    poke(
        s,
        0,
        0x300,
        &block(12, 0, FLAG_START | FLAG_END | FLAG_REPEAT, &[0; 28]),
    );
    set_addr(s, 0, voice_addr(1, 0), 0x300);
    s.write16(voice_reg(0, 1, 0), 0x2000);
    s.write16(voice_reg(0, 1, 2), 0x2000);
    s.write16(voice_reg(0, 1, 6), lin_attack(8, 1));
    key_on(s, 0, 1);
    s.write16(reg(0, PMON), 1 << 1);
    for c in 0..2 {
        s.write16(reg(c, VMIXL), 0xFF);
        s.write16(reg(c, VMIXR), 0xFF);
        s.write16(reg(c, VMIXEL), 0xFF);
        s.write16(reg(c, VMIXER), 0xFF);
        s.write16(reg(c, MMIX), 0xFF0);
        let b = 0x760 + c as u32 * 0x28;
        s.write16(b, 0x8000 | 20 << 2); // MVOL sweep up
        s.write16(b + 2, 0x3000);
        s.write16(b + 2 * AVOLL as u32, 0x7FFF);
        s.write16(b + 2 * AVOLL as u32 + 2, 0x7FFF);
        s.write16(b + 2 * EVOLL as u32, 0x3000);
        s.write16(b + 2 * EVOLL as u32 + 2, 0x3000);
        set_addr(s, c, ESA, 0xE0000 + c as u32 * 0x10000);
        s.write16(reg(c, EEA), 0xE + c as u16);
        for (i, a) in hall_regs(0).addr.iter().enumerate() {
            set_addr(s, c, REV_ADDR + 4 * i as u32, *a);
        }
        for (i, v) in hall_regs(0).vol.iter().enumerate() {
            s.write16(b + 2 * (REV_VOL + i) as u32, *v as u16);
        }
    }
}

#[test]
fn two_instances_run_identically() {
    let mut a = Spu2::new();
    let mut b = Spu2::new();
    busy_scene(&mut a);
    busy_scene(&mut b);
    // Different advance chunking, same samples.
    a.advance(768 * 9000 + 500);
    for _ in 0..9000 {
        b.advance(768);
    }
    b.advance(500);
    let (x, y) = (a.take_audio(), b.take_audio());
    assert_eq!(x.len(), 18000);
    assert_eq!(x, y);
    assert!(x.iter().any(|&v| v != 0));
}

#[test]
fn savestate_round_trip_mid_note() {
    let mut a = Spu2::new();
    busy_scene(&mut a);
    a.advance(768 * 3000 + 123);
    a.take_audio();
    let mut w = Writer::new();
    a.save(&mut w);
    let bytes = w.buf;
    let mut b = Spu2::new();
    b.load(&mut Reader::new(&bytes)).unwrap();
    for s in [&mut a, &mut b] {
        s.advance(768 * 5000);
        key_on(s, 1, 9);
        s.advance(768 * 100);
    }
    assert_eq!(a.take_audio(), b.take_audio());
    // A second save of the restored unit is byte-identical.
    let mut w1 = Writer::new();
    a.save(&mut w1);
    let mut w2 = Writer::new();
    b.save(&mut w2);
    assert_eq!(w1.buf, w2.buf);
}

#[test]
fn savestate_refuses_bad_data() {
    let mut s = Spu2::new();
    busy_scene(&mut s);
    s.advance(768 * 10);
    let mut w = Writer::new();
    s.save(&mut w);
    let good = w.buf;
    let before = {
        let mut w = Writer::new();
        s.save(&mut w);
        w.buf
    };
    // Truncated.
    assert!(s.load(&mut Reader::new(&good[..good.len() / 2])).is_err());
    // Wrong magic.
    let mut bad = good.clone();
    bad[4] ^= 0xFF;
    assert!(s.load(&mut Reader::new(&bad)).is_err());
    // Garbage.
    assert!(s.load(&mut Reader::new(&[1, 2, 3])).is_err());
    // Nothing changed.
    let mut w = Writer::new();
    s.save(&mut w);
    assert_eq!(w.buf, before);
}

#[test]
fn key_on_takes_effect_at_the_next_tick() {
    let mut s = Spu2::new();
    poke(&mut s, 0, 0x500, &block(12, 0, 0, &[1; 28]));
    set_addr(&mut s, 0, voice_addr(9, 0), 0x500);
    s.write16(voice_reg(0, 9, 6), lin_attack(0, 0));
    key_on(&mut s, 0, 9);
    assert_eq!(nax(&mut s, 0, 9), 0);
    // Partial cycles produce nothing.
    s.advance(CYCLES_PER_SAMPLE - 1);
    assert_eq!(nax(&mut s, 0, 9), 0);
    s.advance(1);
    assert_eq!(nax(&mut s, 0, 9), 0x500);
    assert_eq!(s.read16(voice_reg(0, 9, 0xA)), 14336);
    assert_eq!(s.samples(), 1);
    assert_eq!(s.take_audio().len(), 2);
    // Key on and off in the same tick: the key on wins.
    s.write16(reg(0, KON), 1 << 9);
    s.write16(reg(0, KOFF), 1 << 9);
    ticks(&mut s, 1);
    assert_eq!(s.read16(voice_reg(0, 9, 0xA)), 14336);
    let _ = BLOCK_SAMPLES;
}
