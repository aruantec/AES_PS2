//! `ps2bios`: boot a real BIOS dump headless and print the hardware
//! traffic it causes.
//!
//! Environment:
//! - `PS2_BIOS=<file.bin>` (required): the BIOS dump (a copy; only read).
//!   Optional `.nvm` / `.mec` / ROM1 / ROM2 / EROM files beside it are
//!   used when present.
//! - `PS2_GAME=<disc image>`: a disc in the drive (default: none, the
//!   BIOS boots to its menu).
//! - `FIELD_TIMES=1`: log nanoseconds per field including picture refresh.
//! - `PROF=1`: print timing by unit. `TOTAL_ONLY=1` skips per-slice counters.
//! - `PREPARE_GPU=1`: time GPU initialization separately, like AES.
//! - `GPU=1`, `SCALE=1..8`, `LAZY=1`: enable GPU drawing, scaling and
//!   asynchronous presentation. `FROM=n` starts periodic snapshots at n.
//! - `DISPLAY_TRACE=1`: print display and field offsets on every field.
//! - `FRAMES=<n>`: fields to run (default 300).
//! - `OUT=<prefix>`: `<prefix>_<frame>.png` every `EVERY` fields (default
//!   60) and `<prefix>_last.png`.
//! - `TRACE=1`: print the unmodelled register table and the event lines
//!   (SIF / CDVD / SIO2 commands, EE console output) at the end.
//! - `PADS=<field>:<buttons hex>,...`: pad 1 buttons (`pad::BTN_*` bits)
//!   held from that field on (`0` releases).
//! - `SAVES=<dir>`: saves folder for the NVRAM copy / clock offset (read
//!   at boot, written at the end); default none (nothing is written).
//! - `CLOCK=<seconds since 2000-01-01>`: power-on RTC (default 0).
//! - `NO_NVM=1` / `NO_MEC=1`: ignore the `.nvm` / `.mec` beside the dump.
//! - `EXC=<n>`: print the first n EE exception entries.

use std::io::BufWriter;
use std::path::{Path, PathBuf};

use aruanps2::Ps2;
use aruanps2::bios::{BiosFiles, Traffic};
use aruanps2::bus::Bus;
use aruanps2::hle::EeHle;
use aruanps2_ee::EeRegs;

/// `EXC=n`: prints the first n EE exceptions (vector entries) with
/// Cause / EPC / BadVAddr. Observes registers only; handles nothing.
#[derive(Clone)]
struct ExcWatch {
    left: u32,
}

const VECTORS: [u32; 10] = [
    0x8000_0000,
    0x8000_0080,
    0x8000_0100,
    0x8000_0180,
    0x8000_0200,
    0xBFC0_0200,
    0xBFC0_0280,
    0xBFC0_0300,
    0xBFC0_0380,
    0xBFC0_0400,
];

impl EeHle for ExcWatch {
    fn ee_step(&mut self, cpu: &mut EeRegs, _bus: &mut Bus, _scratchpad: &mut [u8]) -> bool {
        if self.left > 0 && VECTORS.contains(&cpu.pc) {
            self.left -= 1;
            let c = &cpu.cop0;
            println!(
                "EE exception -> {:08X}: Cause {:08X} (code {}) EPC {:08X} ErrorEPC {:08X} BadVAddr {:08X} Status {:08X} cycles {}",
                cpu.pc,
                c[13],
                (c[13] >> 2) & 31,
                c[14],
                c[30],
                c[8],
                c[12],
                cpu.cycles
            );
        }
        false
    }
    fn clone_box(&self) -> Box<dyn EeHle> {
        Box::new(self.clone())
    }
}

fn write_png(path: &Path, px: &[u32], w: usize, h: usize) {
    let f = std::fs::File::create(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut e = png::Encoder::new(BufWriter::new(f), w as u32, h as u32);
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    let data: Vec<u8> = px[..w * h]
        .iter()
        .flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8])
        .collect();
    e.write_header()
        .and_then(|mut w| w.write_image_data(&data))
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

fn env_u64(name: &str, default: u64) -> u64 {
    match std::env::var(name) {
        Ok(v) => v
            .parse()
            .unwrap_or_else(|_| panic!("{name}={v}: not a number")),
        Err(_) => default,
    }
}

fn firmware() -> Ps2 {
    let Some(bios) = std::env::var_os("PS2_BIOS").map(PathBuf::from) else {
        eprintln!("set PS2_BIOS=<bios .bin>");
        std::process::exit(2);
    };
    let mut files = BiosFiles::load(&bios).unwrap_or_else(|e| panic!("{e}"));
    println!(
        "BIOS {} ({}, version {}, {:?}, {}), .nvm {}, .mec {:02X?}, ROM1 {}, ROM2 {}, EROM {}",
        files.info.romver,
        files.info.model_hint,
        files.info.version,
        files.info.region,
        files.info.date,
        if files.nvm.is_some() { "yes" } else { "no" },
        files.mec,
        files.rom1.is_some(),
        files.rom2.is_some(),
        files.erom.is_some()
    );
    if std::env::var_os("NO_NVM").is_some() {
        files.nvm = None;
    }
    if std::env::var_os("NO_MEC").is_some() {
        files.mec = None;
    }
    files.saves = std::env::var_os("SAVES").map(PathBuf::from);
    files.rtc_seconds = env_u64("CLOCK", 0);
    let game = std::env::var_os("PS2_GAME").map(PathBuf::from);
    Ps2::load_with_bios(game.as_deref(), files).unwrap_or_else(|e| panic!("{e}"))
}

// DIRECT=1 runs the same measurement path with built-in startup.
fn main() {
    for pass in 0..env_u64("JIT_RUNS",1) {
        println!("JIT pass {}",pass+1);
        run_pass(pass);
    }
}
fn run_pass(pass:u64) {
    let mut p = if std::env::var_os("DIRECT").is_some() {
        let path = PathBuf::from(std::env::var_os("PS2_GAME").expect("set PS2_GAME"));
        Ps2::load(&path).unwrap_or_else(|e| panic!("{e}"))
    } else {
        firmware()
    };
    if let Ok(locale) = std::env::var("LOCALE") {
        let initialized = aruanps2::bios::Preferences::from_locale(&locale,60).initialize(&mut p.bus.cdvd);
        println!("Initialized preferences: {initialized}");
    }
    if std::env::var_os("GPU").is_some() {
        if std::env::var_os("PREPARE_GPU").is_some() {
            let start=std::time::Instant::now();
            let device=Ps2::warm_up_gpu().join().unwrap().unwrap();
            println!("GPU preparation {:?} {device}", start.elapsed());
        }
        p.set_scale(env_u64("SCALE", 1).clamp(1, 8) as u32);
        p.set_renderer_gpu(true);
        p.set_lazy_present(std::env::var_os("LAZY").is_some());
    }
    let trace = std::env::var_os("TRACE").is_some();
    if trace {
        p.bus.trace = Some(Box::default());
        if let Some(r) = p.iop.as_real() {
            r.hw.trace = Some(Box::default());
        }
    }
    let exc = env_u64("EXC", 0) as u32;
    if exc > 0 {
        p.set_hle(Box::new(ExcWatch { left: exc }));
    }
    let frames = env_u64("FRAMES", 300);
    let every = env_u64("EVERY", 60);
    let out = std::env::var("OUT").ok().map(|p|if pass==0 {p} else {format!("{p}_pass{}",pass+1)});
    let pads: Vec<(u64, u16)> = std::env::var("PADS")
        .ok()
        .map(|v| {
            v.split(',')
                .filter_map(|e| {
                    let (f, b) = e.split_once(':')?;
                    Some((f.parse().ok()?, u16::from_str_radix(b, 16).ok()?))
                })
                .collect()
        })
        .unwrap_or_default();
    let display_trace = std::env::var_os("DISPLAY_TRACE").is_some();
    let field_times = std::env::var_os("FIELD_TIMES").is_some();
    let profile = std::env::var_os("PROF").is_some();
    p.set_detailed_profile(profile && std::env::var_os("TOTAL_ONLY").is_none());
    let mut peak = 0;
    let mut audible = 0;
    if let Some(path) = std::env::var_os("RESUME") {
        p.load_state(&std::fs::read(path).unwrap()).unwrap();
    }
    // Reproduce the frontend's Auto transition so repeated launches
    // exercise both code caches, including the game machine's teardown.
    let auto = std::env::var_os("AUTO_HANDOFF").is_some();
    let checkpoint = env_u64("CHECKPOINT", 0);
    let drive = std::env::var_os("DRIVE_LOG").is_some();
    if drive && let Some(r) = p.iop.as_real() {
        r.hw.trace = Some(Box::default());
    }
    let start = std::time::Instant::now();
    for f in 1..=frames {
        if let Some(&(_, b)) = pads.iter().rev().find(|(at, _)| *at <= f) {
            p.set_pad(0, b, 0x80, 0x80, 0x80, 0x80);
        }
        let tick = field_times.then(std::time::Instant::now);
        p.run_frame();
        p.refresh_picture();
        if let Some(t) = tick {
            println!("field_ns {f} {}", t.elapsed().as_nanos());
        }
        if drive && let Some(r) = p.iop.as_real()
            && let Some(t) = r.hw.trace.as_mut() {
            for event in t.lines.drain(..) {
                if event.starts_with("CDVD N") { println!("drive {f} {event}"); }
            }
        }
        if checkpoint != 0 && f % checkpoint == 0 {
            if let Some(o) = &out {
                std::fs::write(format!("{o}_{f}.state"), p.save_state()).unwrap();
            }
        }
        if f == 5 && std::env::var_os("GPU").is_some() {
            assert!(p.gpu_active(), "{}", p.gpu_note());
        }
        if display_trace {
            let g = &p.bus.gs;
            println!("xy {:x} {:x}",g.regs[0x18],g.regs[0x19]);
            println!("field {f} csr {:x} display {:x} {:x} fb {:x} {:x}",g.csr,g.display1,g.display2,g.dispfb1,g.dispfb2);
        }
        if profile && f % 60 == 0 {
            let g = &p.bus.gs;
            println!("display {:x} {:x} smode2 {:x} fb {:x} {:x}", g.display1,g.display2,g.smode2,g.dispfb1,g.dispfb2);
        }
        let samples = p.take_audio();
        if let Ok(path) = std::env::var("AUDIO_PCM") {
            let path=if pass==0 {path} else {format!("{path}.pass{}",pass+1)};
            use std::io::Write;
            let mut out = std::fs::OpenOptions::new().create(true).append(true).open(path).unwrap();
            let bytes: Vec<_> = samples.iter().flat_map(|x| x.to_le_bytes()).collect();
            out.write_all(&bytes).unwrap();
        }
        let level = samples.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
        peak = peak.max(level);
        audible += u64::from(level > 32);
        if f % 60 == 0 || f == frames {
            if profile { println!("{}", p.take_profile().line()); }
            println!("field {f}, audio peak {peak}, audible fields {audible}, elapsed {:?}", start.elapsed());
        }
        if let Some(r) = p.iop.as_real() {
            if let Some(t) = r.hw.trace.as_mut() {
                t.line(format!("=== field {f}"));
            }
        }
        if auto && p.needs_disc_loader() {
            let path=PathBuf::from(std::env::var_os("PS2_GAME").expect("set PS2_GAME"));
            let next=Ps2::load(&path).unwrap_or_else(|e|panic!("{e}"));
            p.replace_machine(next);
            println!("Auto handoff at field {f}");
        }
        if let Some(o) = &out {
            if every > 0 && f % every == 0 && f >= env_u64("FROM", 0) {
                let (px, w, h) = p.framebuffer();
                write_png(Path::new(&format!("{o}_{f}.png")), px, w, h);
            }
        }
    }
    if let Some(o) = &out {
        let (px, w, h) = p.framebuffer();
        write_png(Path::new(&format!("{o}_last.png")), px, w, h);
    }
    if let Some(d) = std::env::var_os("SAVES") {
        let local = aruanps2::bios::LocalTime {
            year: 2000,
            month: 1,
            day: 1,
            hour: 0,
            minute: 0,
            second: 0,
        };
        p.save_bios_settings(Path::new(&d), local)
            .unwrap_or_else(|e| eprintln!("saves: {e}"));
    }
    let ee: Traffic = p.bus.trace.take().map(|b| *b).unwrap_or_default();
    let iop: Traffic = p
        .iop
        .as_real()
        .and_then(|r| r.hw.trace.take())
        .map(|b| *b)
        .unwrap_or_default();
    if trace {
        print!("{}", ee.summary());
        print!("{}", iop.summary());
        for l in ee.lines.iter().chain(iop.lines.iter()) {
            println!("{l}");
        }
    }
    if std::env::var_os("TLB").is_some() {
        for (i, e) in p.ee.tlb.iter().enumerate() {
            if e.hi != 0 || e.lo0 != 0 || e.lo1 != 0 || e.mask != 0 {
                println!(
                    "TLB{i:02} mask {:08X} hi {:08X} lo0 {:08X} lo1 {:08X} g {}",
                    e.mask, e.hi, e.lo0, e.lo1, e.g
                );
            }
        }
    }
    let g = &p.bus.gs;
    println!(
        "GS PMODE {:X} SMODE2 {:X} DISPFB1 {:X} DISPLAY1 {:X} DISPFB2 {:X} DISPLAY2 {:X}",
        g.pmode, g.smode2, g.dispfb1, g.display1, g.dispfb2, g.display2
    );
    println!("{}", p.debug_report());
}
