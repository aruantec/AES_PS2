//! The EE's physical address map (EE User's Manual, memory map):
//!
//! | range                     | what                                     |
//! |---------------------------|------------------------------------------|
//! | 0x0000_0000-0x0FFF_FFFF   | 32 MiB main memory (RDRAM), mirrored      |
//! | 0x1000_0000-0x1000_1FFF   | timers T0-T3                             |
//! | 0x1000_2000-0x1000_2FFF   | IPU registers                           |
//! | 0x1000_3000-0x1000_37FF   | GIF registers                            |
//! | 0x1000_3800 / 0x1000_3C00 | VIF0 / VIF1 registers                    |
//! | 0x1000_4000 / 5000 / 6000 / 7000 | VIF0 / VIF1 / GIF / IPU FIFOs     |
//! | 0x1000_8000-0x1000_E0FF   | DMAC channels and control                |
//! | 0x1000_F000 / F010        | INTC I_STAT / I_MASK                     |
//! | 0x1000_F200-0x1000_F2FF   | SIF registers                            |
//! | 0x1000_F520 / F590        | D_ENABLER / D_ENABLEW                    |
//! | 0x1100_0000-0x1100_FFFF   | VU0 / VU1 micro and data memory          |
//! | 0x1200_0000-0x1200_1FFF   | GS privileged registers                  |
//! | 0x1C00_0000-0x1C7F_FFFF   | IOP RAM (2 MiB, mirrored)                |
//! | 0x1FC0_0000-0x1FFF_FFFF   | 4 MiB boot ROM                           |
//!
//! Main memory is served straight from a slice (the fast path); every
//! other access dispatches on the address. Registers this crate does not
//! model read back what was written (a 64 KiB storage behind the
//! 0x1000_xxxx window), so start-up code probing them sees its writes.

use aruan_snap::{Reader, Writer};
use aruanps2_ee::{EeBus, EeRegs};
use aruanps2_vu::{Vu, VuHost, VuStop};

use crate::bios::{Side, Traffic};
use crate::cdvd::Cdvd;
use crate::dmac::{self, Dmac};
use crate::gs::Gs;
use crate::hle::EeHle;
use crate::intc::{self, Intc};
use crate::machine::gif::{self, GifUnit};
use crate::sif::{self, Sif};
use crate::timer::Timers;
use crate::vif::{self, Vif};

pub const RAM_SIZE: usize = 32 << 20;
pub const RAM_MASK: u32 = RAM_SIZE as u32 - 1;
/// Assumption: the main-memory decode covers 0x0000_0000-0x0FFF_FFFF
/// with the address bits above 32 MiB ignored (mirrors).
pub const RAM_WINDOW_END: u32 = 0x1000_0000;
/// Assumption: the EE's physical decode uses address bits 28:0 only;
/// higher physical addresses (reachable through TLB PFNs) alias the
/// 512 MiB map. The boot ROM's memory probe maps virtual 0x1000_0000..
/// to physical 0x4000_0000.. and expects IOP RAM at 0x5C00_0000
/// (observed).
pub const PHYS_DECODE: u32 = 0x2000_0000;
pub const ROM_BASE: u32 = 0x1FC0_0000;
pub const ROM_SIZE: usize = 4 << 20;
pub const HW_BASE: u32 = 0x1000_0000;
pub const VU_BASE: u32 = 0x1100_0000;
pub const GS_BASE: u32 = 0x1200_0000;
/// IOP RAM in the EE's map (EE User's Manual memory map: the IOP's
/// memory at 0x1C00_0000). Assumption: the 2 MiB repeat up to
/// 0x1C7F_FFFF like the IOP's own decode.
/// RDRAM controller serial interface (EE side): command register with
/// a busy bit 31, and the data register.
pub const MCH_RICM: u32 = 0x1000_F430;
pub const MCH_DRD: u32 = 0x1000_F440;
pub const MCH_CTRL: u32 = 0x1000_F410;
/// Assumption: serial commands complete at once (bit 31 never reads 1).
pub const MCH_BUSY: u32 = 1 << 31;
/// Direct RDRAM serial operations (SOP field, bits 9:6): serial read /
/// serial write (Rambus Direct RDRAM data sheets).
pub const SOP_SRD: u32 = 0;
pub const SOP_SWR: u32 = 1;
/// The RDRAM device-ID register.
pub const RDRAM_DEVID: u32 = 0x21;
/// Device address meaning "every device" (bit 5 of the SDEV field).
pub const SDEV_BROADCAST: u32 = 0x20;
/// Assumption: device ID a device answers to before it was given one.
pub const DEVID_UNSET: u32 = 0x1F;
/// 32 MiB = two 128 Mbit RDRAM devices on the serial chain.
pub const RDRAM_DEVICES: usize = 2;

/// The RDRAM controller's serial interface: enough of the Direct RDRAM
/// serial protocol for the boot ROM's device enumeration (device IDs on
/// the chain). Other serial registers are accepted and ignored: memory
/// timing has no effect here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mch {
    pub ricm: u32,
    pub drd: u32,
    /// Each device's ID ([`DEVID_UNSET`] after reset).
    pub devid: [u32; RDRAM_DEVICES],
}

impl Default for Mch {
    fn default() -> Self {
        Mch {
            ricm: 0,
            drd: 0,
            devid: [DEVID_UNSET; RDRAM_DEVICES],
        }
    }
}

impl Mch {
    /// A command written to MCH_RICM: SA (serial register) in bits 27:16,
    /// SOP in 9:6, SDEV in 5:0.
    pub fn command(&mut self, v: u32) {
        self.ricm = v & !MCH_BUSY;
        let sa = (v >> 16) & 0xFFF;
        let sop = (v >> 6) & 0xF;
        let sdev = v & 0x3F;
        if sa != RDRAM_DEVID {
            return;
        }
        let hits = |id: u32| sdev & SDEV_BROADCAST != 0 || id == sdev & 0x1F;
        match sop {
            SOP_SRD => {
                // The first device answering to that ID drives the data.
                self.drd = self
                    .devid
                    .iter()
                    .find(|&&id| hits(id))
                    .map_or(0, |&id| id);
            }
            SOP_SWR => {
                // Assumption: a directed DEVID write renames only the
                // first matching device (the chain's daisy-chain order),
                // a broadcast one renames every device.
                let new = self.drd & 0x1F;
                if sdev & SDEV_BROADCAST != 0 {
                    self.devid = [new; RDRAM_DEVICES];
                } else if let Some(d) = self.devid.iter_mut().find(|id| **id == sdev & 0x1F) {
                    *d = new;
                }
            }
            _ => {}
        }
    }

    pub fn save(&self, w: &mut Writer) {
        w.u32(self.ricm);
        w.u32(self.drd);
        for &d in &self.devid {
            w.u32(d);
        }
    }

    pub fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        self.ricm = r.u32()?;
        self.drd = r.u32()?;
        for d in self.devid.iter_mut() {
            *d = r.u32()?;
        }
        Ok(())
    }
}
pub const IOP_RAM_EE: u32 = 0x1C00_0000;
pub const IOP_RAM_EE_END: u32 = 0x1C80_0000;

pub const VU0_MICRO: u32 = 0x1100_0000;
pub const VU0_DATA: u32 = 0x1100_4000;
pub const VU1_MICRO: u32 = 0x1100_8000;
pub const VU1_DATA: u32 = 0x1100_C000;

pub const IPU_CMD: u32 = 0x1000_2000;
pub const IPU_IN_FIFO: u32 = 0x1000_7010;
pub const IPU_OUT_FIFO: u32 = 0x1000_7000;

// COP2 control registers owned by the system.
pub const COP2_FBRST: u32 = 28;
pub const COP2_VPU_STAT: u32 = 29;
pub const COP2_CMSAR1: u32 = 31;

// FBRST bits (VU0 in 3:0, VU1 in 11:8).
pub const FB_FB: u32 = 1 << 0;
pub const FB_RS: u32 = 1 << 1;
pub const FB_DE: u32 = 1 << 2;
pub const FB_TE: u32 = 1 << 3;

// Per-unit stop reasons kept for VPU-STAT.
pub const VPU_STOP_D: u8 = 1;
pub const VPU_STOP_T: u8 = 2;
pub const VPU_STOP_F: u8 = 4;

/// Assumption: the COP2 condition BC2F / BC2T test is "VU0 is running a
/// micro program".
pub fn bc2_condition(vu0: &Vu) -> bool {
    vu0.running()
}

/// COP2 reads that show VU1 or its GIF kick queue: a VU1 job on the worker
/// thread owns both, so a native block reading them with the job out ends
/// its window and the interpreter answers.
pub fn cfc2_observes_vu1(reg: u32) -> bool {
    matches!(reg, COP2_FBRST | COP2_VPU_STAT)
}

/// Physical EE memory and its software write protection. A nonzero
/// stamp protects the current contents of one 4 KiB page. A store
/// disarms it before touching RAM, including through a bus mirror.
/// Stamps are host cache metadata, never part of a save state.
pub struct EeRam {
    #[cfg(feature = "debug")]
    pub(crate) debug: Option<Box<crate::debug::Hooks>>,
    data: Box<[u8]>,
    #[cfg(target_arch="x86_64")]
    stamps: Box<[std::sync::atomic::AtomicU64]>,
    /// Pages protected since [`EeRam::newly_protected`] was last asked, a bit
    /// each, whether there are any, and who asked.
    #[cfg(target_arch="x86_64")]
    fresh: ([std::sync::atomic::AtomicU64; RAM_SIZE / 4096 / 64], std::sync::atomic::AtomicBool, std::sync::atomic::AtomicU64),
}
impl EeRam {
    #[cfg(feature = "debug")]
    pub(crate) fn debug_parts(&mut self) -> (&[u8], &mut crate::debug::Hooks) {
        (&self.data, self.debug.as_deref_mut().expect("active session"))
    }
    fn new() -> Self {
        Self {
            #[cfg(feature = "debug")]
            debug: None,
            data: vec![0; RAM_SIZE].into_boxed_slice(),
            #[cfg(target_arch="x86_64")]
            stamps: (0..RAM_SIZE/4096).map(|_| 0.into()).collect(),
            #[cfg(target_arch="x86_64")]
            fresh: (std::array::from_fn(|_| 0.into()), false.into(), 0.into()),
        }
    }

    #[cfg(target_arch="x86_64")]
    #[inline]
    pub(crate) fn protect(&self, pa:u32) -> u64 {
        use std::sync::atomic::{AtomicU64,Ordering::Relaxed};
        // Unique across RAM replacements and warmed caches. Only the
        // machine's execution thread may change its protection table.
        static NEXT:AtomicU64=AtomicU64::new(1);
        let slot=&self.stamps[((pa & RAM_MASK)>>12) as usize];
        let stamp=slot.load(Relaxed);
        if stamp!=0 {return stamp;}
        let fresh=NEXT.fetch_add(1,Relaxed);
        if fresh==u64::MAX {std::process::abort();}
        slot.store(fresh,Relaxed);
        let page=((pa & RAM_MASK)>>12) as usize;
        let word=&self.fresh.0[page/64];
        word.store(word.load(Relaxed) | 1 << (page%64),Relaxed);
        self.fresh.1.store(true,Relaxed);
        fresh
    }

    /// Calls `f` for every page protected since `who` last asked. False:
    /// somebody else asked in between, any page may be new.
    #[cfg(target_arch="x86_64")]
    #[inline]
    pub(crate) fn newly_protected(&self, who:u64, mut f:impl FnMut(usize)) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let same=self.fresh.2.load(Relaxed)==who;
        if !same {self.fresh.2.store(who,Relaxed);}
        if !self.fresh.1.load(Relaxed) {return same;}
        self.fresh.1.store(false,Relaxed);
        for (n,word) in self.fresh.0.iter().enumerate() {
            let mut left=word.load(Relaxed);
            if left==0 {continue;}
            word.store(0,Relaxed);
            while left!=0 {
                f(n*64+left.trailing_zeros() as usize);
                left&=left-1;
            }
        }
        same
    }

    /// No page is protected any more: whoever relies on one looks again.
    #[cfg(target_arch="x86_64")]
    pub(crate) fn invalidate_all(&self) {
        for s in &self.stamps { s.store(0,std::sync::atomic::Ordering::Relaxed); }
    }
    #[cfg(target_arch="x86_64")]
    pub(crate) fn stamps(&self)->*const std::sync::atomic::AtomicU64 {
        self.stamps.as_ptr()
    }
    #[cfg(target_arch="x86_64")]
    pub(crate) fn jit_ptr(&mut self)->*mut u8 { self.data.as_mut_ptr() }

    #[inline]
    pub(crate) fn invalidate(&self, _off:usize) {
        #[cfg(target_arch="x86_64")]
        #[cfg(feature="observe")]
        if self.stamps[_off>>12].load(std::sync::atomic::Ordering::Relaxed) != 0 { observe!(Invalidate { page: (_off >> 12) as u32 }); }
        #[cfg(target_arch="x86_64")]
        self.stamps[_off>>12].store(0,std::sync::atomic::Ordering::Relaxed);
    }
    #[inline]
    pub(crate) fn write_span(&mut self, off:usize, len:usize)->&mut [u8] {
        self.invalidate(off);
        if (off&4095)+len>4096 {
            for page in ((off>>12)+1)..=((off+len-1)>>12) { self.invalidate(page<<12); }
        }
        &mut self.data[off..off+len]
    }
}
impl std::ops::Deref for EeRam {
    type Target=[u8];
    fn deref(&self)->&[u8] { &self.data }
}
impl std::ops::DerefMut for EeRam {
    fn deref_mut(&mut self)->&mut [u8] {
        // Unrestricted access (ELF upload, state restoration, host APIs).
        #[cfg(target_arch="x86_64")]
        self.invalidate_all();
        &mut self.data
    }
}

/// The EE side of the machine: everything except the EE core and the
/// IOP side.
pub struct Bus {
    pub ram: EeRam,
    /// Boot ROM image, always [`ROM_SIZE`] bytes (zero until installed).
    pub rom: Vec<u8>,
    /// Optional ROM1 (EROM placed inside it) / ROM2 images at 0x1E00_0000
    /// / 0x1E40_0000 (EE and IOP); empty when absent. Not machine state.
    pub rom1: Vec<u8>,
    pub rom2: Vec<u8>,
    /// Storage behind unmodelled registers of the 0x1000_xxxx window.
    pub hw: Box<[u8]>,
    pub intc: Intc,
    pub dmac: Dmac,
    pub timers: Timers,
    pub vif0: Vif,
    pub vif1: Vif,
    pub gif: GifUnit,
    pub gs: Gs,
    pub vu0: Vu,
    pub vu1: Vu,
    /// VU1 on its own thread (`vujit::Ahead`); `vu1` is then a stand-in
    /// while a program runs there.
    #[cfg(target_arch = "x86_64")]
    pub(crate) vu1_ahead: Option<Box<crate::vujit::Ahead>>,
    /// VIF1's data, VU1 and the GIF's packets on a thread of their own
    /// ([`crate::pipe`]); `vu1` is then a stand-in that never runs.
    #[cfg(target_arch = "x86_64")]
    pub(crate) pipe: Option<Box<crate::pipe::Pipe>>,
    /// VU1 ran on to its program's end while it held VIF1: the clock of that
    /// end and the pair it left. Until then the unit reads as running.
    pub(crate) vu1_end: Option<(u64, u32)>,
    /// The clock of the instruction the EE is stepping through.
    pub(crate) ee_now: u64,
    /// The EE clock against that of a real machine.
    pub(crate) pace: crate::timer::Pace,
    /// The clock of the first instruction of a block of compiled EE code that
    /// meets VU0.
    #[cfg(target_arch = "x86_64")]
    pub(crate) block_clock: u64,
    /// VU0's compiled programs.
    #[cfg(target_arch = "x86_64")]
    pub(crate) vu0_jit: crate::vujit::Cache,
    /// Stop reasons per VU (`VPU_STOP_*`), shown in VPU-STAT.
    pub vpu_stop: [u8; 2],
    pub cmsar1: u32,
    pub sif: Sif,
    /// Data-cache lines at their last clean point, for SIF0 writes
    /// ([`crate::dcache`]). Serialized at the end of the machine state.
    pub dcache: crate::dcache::Coherence,
    /// IPU registers CMD / CTRL / BP / TOP.
    pub ipu: crate::ipu::Ipu,
    /// EE cycle count as of the instruction being executed.
    pub now: u64,
    /// Something that needs servicing happened (DMA start, FIFO write,
    /// VU start): the machine ends the EE slice early.
    pub kick: bool,
    /// Bumped when VU micro memory is written (MPG, stores): a decoded
    /// program cache keyed by these counters must drop its entries.
    pub micro_gen: [u64; 2],
    pub hle: Option<Box<dyn EeHle>>,
    /// Temporary result of the current EE hook. Consumed within the same step.
    pub(crate) hle_service: u32,
    /// Register traffic recorder (`ps2bios` example); not machine state.
    pub trace: Option<Box<Traffic>>,
    /// IOP RAM as the EE sees it at 0x1C00_0000: lent by the real IOP
    /// for the duration of each EE slice (`Ps2::run_to`), empty
    /// otherwise (reads 0, writes dropped).
    pub iop_ram: Box<[u8]>,
    pub mch: Mch,
    /// The CDVD drive: an IOP device (lent to the IOP side through
    /// `IopCtx`) whose registers the EE reads too, at the same physical
    /// addresses (observed: the boot ROM's menu polls the disc type at
    /// 0x1F40_200F from the EE).
    pub cdvd: Cdvd,
}

/// Takes VU1 back from whichever thread it is on.
#[cfg(target_arch = "x86_64")]
pub(crate) struct Recall<'a> {
    pub now: u64,
    pub ahead: Option<&'a mut crate::vujit::Ahead>,
    pub pipe: Option<&'a mut crate::pipe::Pipe>,
    pub home: crate::pipe::Home<'a>,
}

#[cfg(target_arch = "x86_64")]
impl Recall<'_> {
    pub fn run(&mut self, vu1: &mut Vu) {
        let h = &mut self.home;
        if let Some(p) = &mut self.pipe {
            p.release(self.now, vu1, crate::pipe::Home {
                vif1: h.vif1, gif: h.gif, gs: h.gs, dmac: h.dmac, generation: h.generation });
        }
        if let Some(a) = &mut self.ahead { a.force_join(vu1, h.vif1); }
    }
}

/// A [`Recall`] with the parts of the bus `$b` besides the VUs.
#[cfg(target_arch = "x86_64")]
macro_rules! recall {
    ($b:expr, $generation:expr) => {
        $crate::bus::Recall {
            now: $b.now.max($b.ee_now),
            ahead: $b.vu1_ahead.as_deref_mut(),
            pipe: $b.pipe.as_deref_mut(),
            home: $crate::pipe::Home {
                vif1: &mut $b.vif1, gif: &mut $b.gif, gs: &mut $b.gs, dmac: &mut $b.dmac, generation: $generation },
        }
    };
}

/// VU0's view of the rest of the machine (macro mode and micro mode):
/// its data quadwords 0x400-0x43F are VU1's registers.
pub struct Vu0Host<'a> {
    pub vu1: &'a mut Vu,
    /// Takes VU1 back from its own thread before VU0 touches it.
    pub join: Option<&'a mut dyn FnMut(&mut Vu)>,
}

impl VuHost for Vu0Host<'_> {
    fn xgkick(&mut self, _: &[u8], _: u16) {}
    fn vu1_read(&mut self, qaddr: u16) -> [u32; 4] {
        if let Some(join) = &mut self.join { join(self.vu1); }
        self.vu1.reg_read(qaddr)
    }
    fn vu1_write(&mut self, qaddr: u16, v: [u32; 4]) {
        if let Some(join) = &mut self.join { join(self.vu1); }
        self.vu1.reg_write(qaddr, v)
    }
}

/// VU1's view: XGKICK queues a PATH1 packet.
pub struct Vu1Host<'a> {
    pub gif: &'a mut GifUnit,
}

impl VuHost for Vu1Host<'_> {
    fn xgkick(&mut self, data: &[u8], qaddr: u16) {
        self.gif.xgkick(data, qaddr);
    }
    fn xgkick_at(&mut self, data: &[u8], qaddr: u16, start: u64) -> u32 {
        if let Some(marks) = &mut self.gif.p1_marks {
            marks.push((start, self.gif.p1.len(), false));
        }
        self.gif.xgkick(data, qaddr)
    }
    fn vu1_read(&mut self, _: u16) -> [u32; 4] {
        [0; 4]
    }
    fn vu1_write(&mut self, _: u16, _: [u32; 4]) {}
}

impl Default for Bus {
    fn default() -> Self {
        Self::new()
    }
}

impl Bus {
    pub fn new() -> Self {
        Bus {
            ram: EeRam::new(),
            dcache: Default::default(),
            rom: vec![0u8; ROM_SIZE],
            rom1: Vec::new(),
            rom2: Vec::new(),
            hw: vec![0u8; 0x1_0000].into_boxed_slice(),
            intc: Intc::new(),
            dmac: Dmac::new(),
            timers: Timers::new(),
            vif0: Vif::new(0),
            vif1: Vif::new(1),
            gif: GifUnit::new(),
            gs: Gs::new(),
            vu0: Vu::new(0),
            vu1: Vu::new(1),
            #[cfg(target_arch = "x86_64")]
            vu1_ahead: None,
            #[cfg(target_arch = "x86_64")]
            pipe: None,
            vu1_end: None,
            ee_now: 0,
            pace: Default::default(),
            #[cfg(target_arch = "x86_64")]
            block_clock: 0,
            #[cfg(target_arch = "x86_64")]
            vu0_jit: crate::vujit::Cache::new(),
            vpu_stop: [0; 2],
            cmsar1: 0,
            sif: Sif::new(),
            ipu: crate::ipu::Ipu::new(),
            now: 0,
            hle_service: 0,
            kick: false,
            micro_gen: [0; 2],
            hle: None,
            trace: None,
            iop_ram: Box::new([]),
            mch: Mch::default(),
            cdvd: Cdvd::default(),
        }
    }

    /// Installs a boot ROM image (padded / cut to 4 MiB).
    pub fn set_rom(&mut self, mut rom: Vec<u8>) {
        rom.resize(ROM_SIZE, 0);
        self.rom = rom;
    }

    // ---- register window 0x1000_xxxx --------------------------------

    fn hw_raw32(&self, addr: u32) -> u32 {
        let o = (addr & 0xFFFC) as usize;
        u32::from_le_bytes(self.hw[o..o + 4].try_into().unwrap())
    }

    fn hw_raw_write32(&mut self, addr: u32, v: u32) {
        let o = (addr & 0xFFFC) as usize;
        self.hw[o..o + 4].copy_from_slice(&v.to_le_bytes());
    }

    /// VU1 and what belongs to it are on the pipe's thread.
    #[inline]
    pub(crate) fn piped(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        return self.pipe.as_ref().is_some_and(|p| p.on);
        #[cfg(not(target_arch = "x86_64"))]
        false
    }

    /// See the pipe's own.
    #[cfg(not(target_arch = "x86_64"))]
    pub(crate) fn unpipe(&mut self) {}

    /// The EE's clock as far as the bus knows it.
    #[inline]
    pub(crate) fn clock(&self) -> u64 { self.now.max(self.ee_now) }

    /// A register of VIF1 while its stream is followed ahead of the EE.
    #[cfg(target_arch = "x86_64")]
    fn vif1_ahead(&mut self, off: u32) -> u32 {
        // What only the data sets is where the data is.
        if matches!(off & 0x3F0, vif::R_MASK | vif::R_R0..=0x170) { self.unpipe(); }
        let v = self.vif1.read(off);
        let decoding = off & 0x3F0 == vif::R_STAT && v & vif::STAT_VPS == 0
            && self.pipe.as_ref().is_some_and(|p| p.on && p.decoding(self.clock()));
        if decoding { v | vif::STAT_VPS } else { v }
    }

    /// VU1 kicked packets the machine has not queued yet. The GIF's
    /// registers then depend on the very cycle of an access.
    #[inline]
    pub(crate) fn kicks_pending(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        if self.vu1_ahead.as_ref().is_some_and(|a| a.kicked()) { return true; }
        self.gif.next_kick().is_some()
    }

    /// The EE looks at the GIF between two service points: the packets VU1
    /// kicked by now go through first. None of them is one that has to stop
    /// the machine, see `Ps2::service_point`.
    #[inline]
    fn deliver_kicks(&mut self) {
        if !self.kicks_pending() || !self.dma_held_by_vu1() { return; }
        #[cfg(target_arch = "x86_64")]
        if let Some(a) = &mut self.vu1_ahead { a.deliver_until(self.ee_now, &mut self.gif); }
        self.gif.release(self.ee_now);
        if !self.gif.p1.is_empty() { self.gif.service(&mut self.gs); }
    }

    /// 32-bit register read in 0x1000_0000-0x1000_FFFF.
    pub fn hw_read32(&mut self, addr: u32) -> u32 {
        let a = addr & !3;
        match a {
            0x1000_0000..=0x1000_1FFF => self.timers.read(a),
            0x1000_2000..=0x1000_203F => {
                let r = self.ipu.read((a >> 4) & 3);
                if a & 4 != 0 {
                    (r >> 32) as u32
                } else {
                    r as u32
                }
            }
            0x1000_3000..=0x1000_37FF => {
                self.deliver_kicks();
                self.gif.read(a)
            }
            0x1000_3800..=0x1000_3BFF => self.vif0.read(a - vif::VIF0_REGS),
            #[cfg(target_arch = "x86_64")]
            0x1000_3C00..=0x1000_3FFF if self.piped() => self.vif1_ahead(a - vif::VIF1_REGS),
            0x1000_3C00..=0x1000_3FFF => self.vif1.read(a - vif::VIF1_REGS),
            0x1000_4000..=0x1000_7FFF => 0,
            0x1000_8000..=0x1000_E0FF => self.dmac.read(a),
            intc::I_STAT | intc::I_MASK => self.intc.read(a),
            0x1000_F200..=0x1000_F2FF => self.sif.ee_read(a - sif::EE_SIF_BASE),
            dmac::D_ENABLER | dmac::D_ENABLEW => self.dmac.read(a),
            MCH_RICM => self.mch.ricm,
            // Assumption: the RDRAM controller's other command register
            // also completes at once (bit 31 = busy, polled by the boot
            // ROM).
            MCH_CTRL => self.hw_raw32(a) & !MCH_BUSY,
            MCH_DRD => self.mch.drd,
            _ => {
                let v = self.hw_raw32(a);
                if let Some(t) = self.trace.as_mut() {
                    t.reg(Side::Ee, a, false, v);
                }
                v
            }
        }
    }

    /// 32-bit register write in 0x1000_0000-0x1000_FFFF.
    pub fn hw_write32(&mut self, addr: u32, v: u32) {
        let a = addr & !3;
        if let Some(t) = self.trace.as_mut() {
            if matches!(a, 0x1000_F200..=0x1000_F2FF | 0x1000_C000 | 0x1000_C400 | 0x1000_C800) {
                t.line(format!("EE  W {a:08X} {v:08X} @{}", self.now));
            }
        }
        match a {
            0x1000_0000..=0x1000_1FFF => {
                self.timers.write(a, v);
                // Recompute the CPU deadline after programming a timer.
                self.kick = true;
            }
            0x1000_2000..=0x1000_203F => {
                if a & 4 == 0 && self.ipu.write((a >> 4) & 3, v) {
                    self.intc.raise(intc::INT_IPU);
                }
                self.kick = true;
            }
            0x1000_3000..=0x1000_37FF => {
                self.deliver_kicks();
                if a & !0xF == gif::GIF_CTRL && v & gif::CTRL_RST != 0 { self.unpipe(); }
                self.gif.write(a, v);
                self.kick = true;
            }
            0x1000_3800..=0x1000_3BFF => {
                self.vif0.write(a - vif::VIF0_REGS, v);
                self.kick = true;
            }
            0x1000_3C00..=0x1000_3FFF => {
                match (a - vif::VIF1_REGS) & 0x3F0 {
                    vif::R_FBRST if v & vif::FBRST_RST == 0 => {}
                    vif::R_STAT | vif::R_ERR | vif::R_MARK => {}
                    _ => self.unpipe(),
                }
                self.vif1.write(a - vif::VIF1_REGS, v);
                self.kick = true;
            }
            0x1000_4000..=0x1000_7FFF => {}
            0x1000_8000..=0x1000_E0FF | dmac::D_ENABLER | dmac::D_ENABLEW => {
                let before = self.dmac.started();
                if self.dmac.write(a, v) {
                    self.kick = true;
                    let new = self.dmac.started() & !before;
                    if new != 0 { self.keep_sources(new); }
                }
            }
            intc::I_STAT | intc::I_MASK => self.intc.write(a, v),
            MCH_RICM | MCH_DRD => {
                if let Some(t) = self.trace.as_mut() {
                    t.line(format!("EE MCH W {a:08X} {v:08X}"));
                }
                if a == MCH_RICM {
                    self.mch.command(v);
                } else {
                    self.mch.drd = v;
                }
            }
            0x1000_F200..=0x1000_F2FF => {
                self.sif.ee_write(a - sif::EE_SIF_BASE, v);
                self.kick = true;
            }
            _ => {
                if let Some(t) = self.trace.as_mut() {
                    t.reg(Side::Ee, a, true, v);
                }
                self.hw_raw_write32(a, v)
            }
        }
    }

    /// 128-bit write: the FIFO windows take whole quadwords.
    /// Assumption: narrower stores to a FIFO window are ignored, and the
    /// FIFOs accept a store even when full (the EE is not held).
    fn hw_write128(&mut self, addr: u32, v: u128) {
        let q: [u32; 4] = std::array::from_fn(|i| (v >> (32 * i)) as u32);
        match addr & !0xF {
            vif::VIF0_FIFO => self.vif0.push(q),
            vif::VIF1_FIFO => {
                self.vif1.push(q);
                #[cfg(target_arch = "x86_64")]
                {
                    let now = self.clock();
                    if let Some(p) = &mut self.pipe { p.pushed(now); }
                }
            }
            gif::GIF_FIFO => self.gif.p3.push_back(q),
            IPU_IN_FIFO => self.ipu_push(v),
            a => {
                for (i, w) in q.iter().enumerate() {
                    self.hw_write32(a + 4 * i as u32, *w);
                }
                return;
            }
        }
        self.kick = true;
    }

    pub(crate) fn ipu_push(&mut self, q: u128) {
        if self.ipu.feed(q) {
            self.intc.raise(intc::INT_IPU);
        }
    }

    /// Lets BUSCLK time pass for the IPU's colour conversion.
    pub(crate) fn ipu_tick(&mut self, busclk: u64) {
        if self.ipu.tick(busclk) {
            self.intc.raise(intc::INT_IPU);
        }
    }

    pub(crate) fn ipu_pop(&mut self) -> Option<u128> {
        let (q, irq) = self.ipu.pop();
        if irq {
            self.intc.raise(intc::INT_IPU);
        }
        q
    }

    fn hw_read128(&mut self, addr: u32) -> u128 {
        match addr & !0xF {
            vif::VIF1_FIFO => {
                // Reversed VIF1 FIFO: GS local -> host data.
                let lo = self.gs.read_transfer().unwrap_or(0);
                let hi = self.gs.read_transfer().unwrap_or(0);
                lo as u128 | (hi as u128) << 64
            }
            IPU_OUT_FIFO => self.ipu_pop().unwrap_or_default(),
            vif::VIF0_FIFO | gif::GIF_FIFO => 0,
            a => (0..4).fold(0u128, |acc, i| {
                acc | (self.hw_read32(a + 4 * i) as u128) << (32 * i)
            }),
        }
    }

    // ---- VU memory windows 0x1100_xxxx ------------------------------

    fn vu_mem(&mut self, addr: u32) -> Option<(&mut [u8], usize, Option<usize>)> {
        #[cfg(target_arch = "x86_64")]
        if addr & 0xFFFF_8000 == VU1_MICRO {
            self.unpipe();
            if let Some(a) = &mut self.vu1_ahead { a.force_join(&mut self.vu1, &mut self.vif1); }
        }
        let o = (addr & 0x3FFF) as usize;
        Some(match addr & 0xFFFF_C000 {
            VU0_MICRO => (&mut self.vu0.micro[..], o & 0xFFF, Some(0)),
            VU0_DATA => (&mut self.vu0.data[..], o & 0xFFF, None),
            VU1_MICRO => (&mut self.vu1.micro[..], o, Some(1)),
            VU1_DATA => (&mut self.vu1.data[..], o, None),
            _ => return None,
        })
    }

    pub(crate) fn vu_read<const N: usize>(&mut self, addr: u32) -> [u8; N] {
        let mut b = [0u8; N];
        if let Some((m, o, _)) = self.vu_mem(addr) {
            b.copy_from_slice(&m[o..o + N]);
        }
        b
    }

    pub(crate) fn vu_write(&mut self, addr: u32, v: &[u8]) {
        let mut unit = None;
        if let Some((m, o, code)) = self.vu_mem(addr) {
            m[o..o + v.len()].copy_from_slice(v);
            unit = code;
        }
        if let Some(u) = unit {
            self.micro_gen[u] += 1;
        }
    }

    // ---- generic dispatch -------------------------------------------

    fn read_slow<const N: usize>(&mut self, addr: u32) -> [u8; N] {
        if addr >= PHYS_DECODE {
            let a = addr & (PHYS_DECODE - 1);
            if a < RAM_WINDOW_END {
                return self.ram_read(a);
            }
            return self.read_slow::<N>(a);
        }
        match addr {
            // Video setup polls bit 2 after programming the external interface.
            // Report completion immediately until bus timing is modeled.
            0x1A00_0006 => {
                let mut status = [0; N];
                status[0] = 4;
                status
            }
            HW_BASE..=0x1000_FFFF => {
                if N == 16 {
                    let v = self.hw_read128(addr);
                    return v.to_le_bytes()[..N].try_into().unwrap();
                }
                let mut out = [0u8; N];
                if N == 8 {
                    let lo = self.hw_read32(addr);
                    let hi = self.hw_read32(addr + 4);
                    out.copy_from_slice(&(lo as u64 | (hi as u64) << 32).to_le_bytes()[..N]);
                } else {
                    let w = self.hw_read32(addr).to_le_bytes();
                    let o = (addr & 3) as usize;
                    out.copy_from_slice(&w[o..o + N]);
                }
                out
            }
            VU_BASE..=0x1100_FFFF => self.vu_read::<N>(addr),
            GS_BASE..=0x1200_1FFF => {
                let off = addr - GS_BASE;
                let v = self.gs.priv_read(off & !7);
                let b = v.to_le_bytes();
                let mut out = [0u8; N];
                let o = (off & 7) as usize;
                let n = N.min(8 - o);
                out[..n].copy_from_slice(&b[o..o + n]);
                out
            }
            ROM_BASE..=0x1FFF_FFFF => {
                let o = (addr - ROM_BASE) as usize;
                self.rom[o..o + N].try_into().unwrap()
            }
            IOP_RAM_EE..IOP_RAM_EE_END if !self.iop_ram.is_empty() => {
                let o = (addr as usize) & (self.iop_ram.len() - 1);
                self.iop_ram[o..o + N].try_into().unwrap()
            }
            crate::iop_bus::CDVD_BASE..=crate::iop_bus::CDVD_END => {
                let mut out = [0u8; N];
                out[0] = self.cdvd.read8(addr - crate::iop_bus::CDVD_BASE, self.pace.base(self.now) / 8);
                out
            }
            crate::bios::ROM1_BASE..=0x1E7F_FFFF
                if !self.rom1.is_empty() || !self.rom2.is_empty() =>
            {
                let (rom, base) = if addr >= crate::bios::ROM2_BASE {
                    (&self.rom2, crate::bios::ROM2_BASE)
                } else {
                    (&self.rom1, crate::bios::ROM1_BASE)
                };
                let o = (addr - base) as usize;
                rom.get(o..o + N).map_or([0u8; N], |b| b.try_into().unwrap())
            }
            _ => {
                if let Some(t) = self.trace.as_mut() {
                    t.reg(Side::Ee, addr, false, 0);
                }
                [0u8; N]
            }
        }
    }

    fn write_slow(&mut self, addr: u32, v: &[u8]) {
        if addr >= PHYS_DECODE {
            let a = addr & (PHYS_DECODE - 1);
            if a < RAM_WINDOW_END {
                return self.ram_write(a, v);
            }
            return self.write_slow(a, v);
        }
        match addr {
            HW_BASE..=0x1000_FFFF => match v.len() {
                16 => self.hw_write128(addr, u128::from_le_bytes(v.try_into().unwrap())),
                8 => {
                    let x = u64::from_le_bytes(v.try_into().unwrap());
                    self.hw_write32(addr, x as u32);
                    self.hw_write32(addr + 4, (x >> 32) as u32);
                }
                4 => self.hw_write32(addr, u32::from_le_bytes(v.try_into().unwrap())),
                n => {
                    // Assumption: a byte / halfword store to a register
                    // writes the value shifted into its lanes, other
                    // lanes zero (no read-modify-write of W1C bits); the
                    // plain storage area merges the bytes.
                    let o = (addr & 3) as usize;
                    let a = addr & !3;
                    let mut w = [0u8; 4];
                    w[o..o + n].copy_from_slice(v);
                    if self.is_modelled(a) {
                        self.hw_write32(a, u32::from_le_bytes(w));
                    } else {
                        let off = (addr & 0xFFFF) as usize;
                        self.hw[off..off + n].copy_from_slice(v);
                    }
                }
            },
            VU_BASE..=0x1100_FFFF => self.vu_write(addr, v),
            ROM_BASE..=0x1FFF_FFFF => {}
            IOP_RAM_EE..IOP_RAM_EE_END if !self.iop_ram.is_empty() => {
                let o = (addr as usize) & (self.iop_ram.len() - 1);
                self.iop_ram[o..o + v.len()].copy_from_slice(v);
            }
            // Assumption: EE writes reach the drive's registers without
            // disc access (only reads were observed from the EE).
            crate::iop_bus::CDVD_BASE..=crate::iop_bus::CDVD_END => {
                self.cdvd.write8(addr - crate::iop_bus::CDVD_BASE, v[0], self.pace.base(self.now) / 8, None);
            }
            GS_BASE..=0x1200_1FFF => {
                let off = addr - GS_BASE;
                let mut b = [0u8; 8];
                let o = (off & 7) as usize;
                let n = v.len().min(8 - o);
                b[o..o + n].copy_from_slice(&v[..n]);
                let x = u64::from_le_bytes(b);
                if off & !0xF == crate::gs::regs::P_CSR && x & crate::gs::CSR_RESET != 0 { self.unpipe(); }
                match (v.len(), o) {
                    (n, 0) if n >= 8 => self.gs.priv_write(off, x),
                    (_, 4) => self.gs.priv_write(off & !7 | 4, x >> 32),
                    _ => self.gs.priv_write(off & !7, x),
                }
                self.kick = true;
            }
            _ => {
                if let Some(t) = self.trace.as_mut() {
                    let mut w = [0u8; 4];
                    let n = v.len().min(4);
                    w[..n].copy_from_slice(&v[..n]);
                    t.reg(Side::Ee, addr, true, u32::from_le_bytes(w));
                }
            }
        }
    }

    fn is_modelled(&self, a: u32) -> bool {
        matches!(a,
            0x1000_0000..=0x1000_203F
            | 0x1000_3000..=0x1000_3FFF
            | 0x1000_8000..=0x1000_E0FF
            | intc::I_STAT
            | intc::I_MASK
            | 0x1000_F200..=0x1000_F2FF
            | dmac::D_ENABLER
            | dmac::D_ENABLEW)
    }

    /// A SIF0 quadword for EE address `a`: `true` when it went to the
    /// memory view of a line the EE holds dirty ([`crate::dcache`]) and
    /// RAM must stay as it is.
    #[inline]
    pub(crate) fn sif0_held(&mut self, a: u32, q: [u32; 4]) -> bool {
        if self.dcache.len() == 0 || a & 0x8000_0000 != 0 || a >= RAM_WINDOW_END {
            return false;
        }
        let mut b = [0u8; 16];
        for (k, w) in q.iter().enumerate() {
            b[4 * k..4 * k + 4].copy_from_slice(&w.to_le_bytes());
        }
        self.dcache.now = self.clock();
        self.dcache.sif0(a & RAM_MASK & !0xF, &b, &self.ram)
    }

    #[inline(always)]
    fn ram_read<const N: usize>(&self, addr: u32) -> [u8; N] {
        let o = (addr & RAM_MASK) as usize;
        self.ram[o..o + N].try_into().unwrap()
    }

    #[inline(always)]
    pub(crate) fn ram_write(&mut self, addr: u32, v: &[u8]) {
        let o = (addr & RAM_MASK) as usize;
        #[cfg(feature = "debug")]
        self.ram.note_write(o, v, crate::debug::Source::Ee);
        self.ram.write_span(o,v.len()).copy_from_slice(v);
    }

    // ---- COP2 system registers ----------------------------------------

    pub fn fbrst(&self) -> u32 {
        (self.vu0.de as u32) << 2
            | (self.vu0.te as u32) << 3
            | (self.vu1.de as u32) << 10
            | (self.vu1.te as u32) << 11
    }

    pub fn vpu_stat(&self) -> u32 {
        let unit = |vu: &Vu, s: u8| -> u32 {
            vu.running() as u32
                | ((s & VPU_STOP_D != 0) as u32) << 1
                | ((s & VPU_STOP_T != 0) as u32) << 2
                | ((s & VPU_STOP_F != 0) as u32) << 3
        };
        #[cfg(target_arch = "x86_64")]
        let ahead = self.pipe.as_ref().is_some_and(|p| p.on && p.busy(self.clock()));
        #[cfg(not(target_arch = "x86_64"))]
        let ahead = false;
        // VGW1 (bit 12): assumption, PATH1 data from XGKICK still queued.
        unit(&self.vu0, self.vpu_stop[0])
            | unit(&self.vu1, self.vpu_stop[1]) << 8
            | (ahead as u32) << 8
            | (!self.gif.p1.is_empty() as u32) << 12
    }

    pub fn write_fbrst(&mut self, v: u32) {
        let b = v >> 8;
        if b & (FB_FB | FB_RS) != 0 || (b & FB_DE != 0, b & FB_TE != 0) != (self.vu1.de, self.vu1.te) { self.unpipe(); }
        // What VU1 kicked before it is stopped goes out.
        if v >> 8 & (FB_FB | FB_RS) != 0 { self.deliver_kicks(); }
        #[cfg(target_arch = "x86_64")]
        if let Some(a) = &mut self.vu1_ahead {
            a.force_join(&mut self.vu1, &mut self.vif1);
        }
        for (u, sh) in [(0usize, 0u32), (1, 8)] {
            let b = v >> sh;
            if u == 1 && b & (FB_FB | FB_RS) != 0 {
                self.vu1_end = None;
                self.gif.forget_early();
                #[cfg(target_arch = "x86_64")]
                if let Some(a) = &mut self.vu1_ahead { a.forget(); }
            }
            let vu = if u == 0 { &mut self.vu0 } else { &mut self.vu1 };
            if b & FB_FB != 0 {
                vu.force_break();
                self.vpu_stop[u] = VPU_STOP_F;
            }
            if b & FB_RS != 0 {
                vu.reset();
                self.vpu_stop[u] = 0;
                vu.de = false;
                vu.te = false;
                continue;
            }
            vu.de = b & FB_DE != 0;
            vu.te = b & FB_TE != 0;
        }
    }

    /// Runs VU0's program for up to `budget` cycles.
    pub(crate) fn issue_vu0(&mut self, budget: u64) -> VuStop {
        #[cfg(target_arch = "x86_64")]
        let away = self.piped() || self.vu1_ahead.as_ref().is_some_and(|a| a.out);
        #[cfg(target_arch = "x86_64")]
        let [vu0_generation, vu1_generation] = &mut self.micro_gen;
        #[cfg(target_arch = "x86_64")]
        let mut join = away.then(|| {
            let mut recall = recall!(self, vu1_generation);
            move |vu1: &mut Vu| recall.run(vu1)
        });
        #[cfg(target_arch = "x86_64")]
        let join = join.as_mut().map(|j| j as &mut dyn FnMut(&mut Vu));
        #[cfg(not(target_arch = "x86_64"))]
        let join = None;
        let mut host = Vu0Host { vu1: &mut self.vu1, join };
        #[cfg(feature = "debug")]
        if let Some(h) = &mut self.ram.debug { return h.run(&mut self.vu0, budget, &mut host); }
        #[cfg(target_arch = "x86_64")]
        let stop = self.vu0_jit.run_zero(&mut self.vu0, &mut host, budget, *vu0_generation);
        #[cfg(not(target_arch = "x86_64"))]
        let stop = self.vu0.run(budget, &mut host);
        stop
    }

    /// The end of a program at a D or T bit shows in VPU-STAT and interrupts.
    pub(crate) fn note_stop(&mut self, unit: usize, stop: VuStop) {
        self.vpu_stop[unit] = match stop {
            VuStop::DBit => VPU_STOP_D,
            VuStop::TBit => VPU_STOP_T,
            _ => return,
        };
        self.intc.raise([intc::INT_VU0, intc::INT_VU1][unit]);
    }

    /// The EE, at clock `to`, comes to an access to VU0: the program runs up
    /// to there first. True when it is over.
    pub(crate) fn follow_vu0(&mut self, to: u64) -> bool {
        if self.vu0.running() && self.vu0.cycle < to {
            self.ee_now = self.ee_now.max(to);
            self.run_vu0(to);
            if !self.vu0.running() && self.vu0.cycle < to { self.vu0.idle(to - self.vu0.cycle); }
        }
        !self.vu0.running()
    }

    /// The EE, at clock `now`, waits for the end of VU0's program, but not
    /// past `limit`: the cycles that takes. None if it ended before `now`,
    /// even in a stall that lasts longer.
    pub(crate) fn await_vu0(&mut self, now: u64, limit: u64) -> u64 {
        if self.follow_vu0(now) { return 0; }
        if self.vu0.cycle < limit {
            self.ee_now = self.ee_now.max(now);
            self.run_vu0(limit);
            if !self.vu0.running() && self.vu0.cycle < now { self.vu0.idle(now - self.vu0.cycle); }
        }
        self.vu0.cycle.min(limit).saturating_sub(now)
    }

    fn run_vu0(&mut self, to: u64) {
        let stop = self.issue_vu0(to - self.vu0.cycle);
        self.note_stop(0, stop);
        // The interrupt has to be seen before the next instruction.
        self.kick |= matches!(stop, VuStop::DBit | VuStop::TBit);
    }

    /// Brings VU0's clock up to the EE's (macro mode keeps pace with the
    /// EE between COP2 instructions).
    fn sync_vu0(&mut self) {
        if !self.vu0.running() && self.vu0.cycle < self.now {
            let d = self.now - self.vu0.cycle;
            self.vu0.idle(d);
        }
    }

    pub fn save(&self, w: &mut Writer) {
        w.bytes(&self.ram);
        w.bytes(&self.hw);
        self.intc.save(w);
        self.dmac.save(w);
        self.timers.save(w);
        self.vif0.save(w);
        self.vif1.save(w);
        self.gif.save(w);
        self.gs.save(w);
        self.vu0.save(w);
        self.vu1.save(w);
        w.u8(self.vpu_stop[0]);
        w.u8(self.vpu_stop[1]);
        w.u32(self.cmsar1);
        self.sif.save(w);
        self.ipu.save(w);
        w.u64(self.now);
        w.u64(self.micro_gen[0]);
        w.u64(self.micro_gen[1]);
        self.mch.save(w);
        self.cdvd.save(w);
    }

    /// Repair a legacy snapshot taken after an unstaged GIF restart
    /// duplicated vertex data. The game has already abandoned its VIF1
    /// transfer. Its residual texture pixels cannot be run as VIFcodes.
    /// Only applied at load, never while arbitrating live split packets.
    pub(crate) fn recover_gif_tail(&mut self) {
        use crate::dmac::{CH_BASE, CH_GIF, CH_VIF1, CHCR_STR, CHCR_TTE};
        use crate::machine::gif::PATH2_QUEUE_QW;
        let ch = &self.dmac.ch[CH_VIF1];
        if self.dmac.ch[CH_GIF].running() || !self.gif.orphaned_vertex()
            || !ch.running() || ch.qwc != 0 || ch.chcr & CHCR_TTE == 0
        {
            return;
        }
        let direct = self.gif.p2.len() == PATH2_QUEUE_QW && self.vif1.code >> 24 == 0x50;
        let pixel = self.gif.p2.is_empty() && self.vif1.stat & vif::STAT_VIS != 0
            && self.vif1.code >> 24 == 0x80;
        if direct || pixel {
            self.dmac.write(CH_BASE[CH_VIF1], ch.chcr & !CHCR_STR);
            self.gif.reset();
            self.vif1.reset();
        }
    }

    /// Restores everything [`Bus::save`] wrote into `self` (a fresh bus:
    /// the caller swaps it in only when the whole state loaded).
    pub fn load(&mut self, r: &mut Reader) -> Result<(), String> {
        r.bytes_into(&mut self.ram)?;
        r.bytes_into(&mut self.hw)?;
        self.intc.load(r)?;
        self.dmac.load(r)?;
        self.timers.load(r)?;
        self.vif0.load(r)?;
        self.vif1.load(r)?;
        self.gif.load(r)?;
        self.gs.load(r)?;
        self.vu0.load(r)?;
        self.vu1.load(r)?;
        self.vpu_stop = [r.u8()?, r.u8()?];
        self.cmsar1 = r.u32()?;
        self.sif.load(r)?;
        self.ipu.load(r)?;
        self.now = r.u64()?;
        self.micro_gen = [r.u64()?, r.u64()?];
        self.mch.load(r)?;
        self.cdvd.load(r)?;
        self.recover_gif_tail();
        Ok(())
    }
}

impl EeBus for Bus {
    #[cfg(feature = "debug")]
    fn fetch32(&mut self, addr:u32) -> u32 {
        if addr < RAM_WINDOW_END { u32::from_le_bytes(self.ram_read(addr)) }
        else { u32::from_le_bytes(self.read_slow(addr)) }
    }
    fn cache_op(&mut self, op: u32, addr: u32) {
        // Index ops carry a virtual address (set / way bits only).
        if matches!(op, 0x14 | 0x16) || addr < RAM_WINDOW_END {
            self.dcache.now = self.clock();
            self.dcache.cache_op(op, addr, &mut self.ram);
        }
    }
    #[inline(always)]
    fn apart(&self) -> &[u32] { self.dcache.apart() }
    fn load_under(&mut self, addr: u32, out: &mut [u8]) -> bool {
        addr < RAM_WINDOW_END && self.dcache.load(addr & RAM_MASK, out)
    }
    fn store_under(&mut self, addr: u32, v: &[u8]) -> bool {
        addr < RAM_WINDOW_END && self.dcache.store(addr & RAM_MASK, v)
    }
    #[inline(always)]
    fn read8(&mut self, addr: u32) -> u8 {
        if addr < RAM_WINDOW_END {
            #[cfg(feature = "debug")]
            self.ram.note_read((addr & RAM_MASK) as usize, 1);
            return self.ram[(addr & RAM_MASK) as usize];
        }
        self.read_slow::<1>(addr)[0]
    }
    #[inline(always)]
    fn read16(&mut self, addr: u32) -> u16 {
        if addr < RAM_WINDOW_END {
            #[cfg(feature = "debug")]
            self.ram.note_read((addr & RAM_MASK) as usize, 2);
            return u16::from_le_bytes(self.ram_read(addr));
        }
        u16::from_le_bytes(self.read_slow(addr))
    }
    #[inline(always)]
    fn read32(&mut self, addr: u32) -> u32 {
        if addr < RAM_WINDOW_END {
            #[cfg(feature = "debug")]
            self.ram.note_read((addr & RAM_MASK) as usize, 4);
            return u32::from_le_bytes(self.ram_read(addr));
        }
        u32::from_le_bytes(self.read_slow(addr))
    }
    #[inline(always)]
    fn read64(&mut self, addr: u32) -> u64 {
        if addr < RAM_WINDOW_END {
            #[cfg(feature = "debug")]
            self.ram.note_read((addr & RAM_MASK) as usize, 8);
            return u64::from_le_bytes(self.ram_read(addr));
        }
        u64::from_le_bytes(self.read_slow(addr))
    }
    #[inline(always)]
    fn read128(&mut self, addr: u32) -> u128 {
        if addr < RAM_WINDOW_END {
            #[cfg(feature = "debug")]
            self.ram.note_read((addr & RAM_MASK) as usize, 16);
            return u128::from_le_bytes(self.ram_read(addr));
        }
        u128::from_le_bytes(self.read_slow(addr))
    }
    #[inline(always)]
    fn write8(&mut self, addr: u32, v: u8) {
        if addr < RAM_WINDOW_END {
            self.ram_write(addr, &[v]);
            return;
        }
        self.write_slow(addr, &[v]);
    }
    #[inline(always)]
    fn write16(&mut self, addr: u32, v: u16) {
        if addr < RAM_WINDOW_END {
            return self.ram_write(addr, &v.to_le_bytes());
        }
        self.write_slow(addr, &v.to_le_bytes());
    }
    #[inline(always)]
    fn write32(&mut self, addr: u32, v: u32) {
        if addr < RAM_WINDOW_END {
            return self.ram_write(addr, &v.to_le_bytes());
        }
        self.write_slow(addr, &v.to_le_bytes());
    }
    #[inline(always)]
    fn write64(&mut self, addr: u32, v: u64) {
        if addr < RAM_WINDOW_END {
            return self.ram_write(addr, &v.to_le_bytes());
        }
        self.write_slow(addr, &v.to_le_bytes());
    }
    #[inline(always)]
    fn write128(&mut self, addr: u32, v: u128) {
        if addr < RAM_WINDOW_END {
            return self.ram_write(addr, &v.to_le_bytes());
        }
        self.write_slow(addr, &v.to_le_bytes());
    }

    fn interrupts(&mut self) -> (bool, bool) {
        (self.intc.int0(), self.dmac.int1())
    }

    fn cpcond0(&mut self) -> bool {
        self.dmac.cpcond0()
    }

    fn cop2_op(&mut self, op: u32) -> u32 {
        self.sync_vu0();
        let was = self.vu0.running();
        #[cfg(target_arch = "x86_64")]
        let mut join = (self.piped() || self.vu1_ahead.as_ref().is_some_and(|a| a.out)).then(|| {
            let mut recall = recall!(self, &mut self.micro_gen[1]);
            move |vu1: &mut Vu| recall.run(vu1)
        });
        #[cfg(target_arch = "x86_64")]
        let join = join.as_mut().map(|j| j as &mut dyn FnMut(&mut Vu));
        #[cfg(not(target_arch = "x86_64"))]
        let join = None;
        let c = self
            .vu0
            .macro_op_with(op, &mut Vu0Host { vu1: &mut self.vu1, join });
        if !was && self.vu0.running() {
            // The program runs beside the EE from here on. The next
            // transfer, or the end of the slice, brings it up to date.
            self.vpu_stop[0] = 0;
        }
        c
    }

    fn cop2_busy(&mut self) -> bool {
        self.vu0.running()
    }

    fn qmfc2(&mut self, reg: u32) -> u128 {
        let v = self.vu0.vf[(reg & 31) as usize];
        v.iter()
            .enumerate()
            .fold(0u128, |a, (i, &x)| a | (x as u128) << (32 * i))
    }

    fn qmtc2(&mut self, reg: u32, v: u128) {
        let r = (reg & 31) as usize;
        if r != 0 {
            self.vu0.vf[r] = std::array::from_fn(|i| (v >> (32 * i)) as u32);
        }
    }

    fn cfc2(&mut self, reg: u32) -> u32 {
        match reg {
            COP2_FBRST => self.fbrst(),
            COP2_VPU_STAT => self.vpu_stat(),
            COP2_CMSAR1 => self.cmsar1,
            _ => {
                self.vu0.absorb();
                self.vu0.cfc2(reg)
            }
        }
    }

    fn ctc2(&mut self, reg: u32, v: u32) {
        match reg {
            COP2_FBRST => self.write_fbrst(v),
            COP2_VPU_STAT => {}
            COP2_CMSAR1 => {
                self.cmsar1 = v & 0xFFFF;
                self.unpipe();
                // The worker may be ahead, on a program VIF1 is to start.
                #[cfg(target_arch = "x86_64")]
                if !self.vu1.running() && let Some(a) = &mut self.vu1_ahead {
                    a.force_join(&mut self.vu1, &mut self.vif1);
                }
                // Assumption: CMSAR1 is in instruction pairs like CMSAR0,
                // and a write while VU1 runs is ignored.
                if !self.vu1.running() {
                    if self.vu1.cycle < self.now {
                        let d = self.now - self.vu1.cycle;
                        self.vu1.idle(d);
                    }
                    self.vu1.start(self.cmsar1);
                    self.vpu_stop[1] = 0;
                    self.kick = true;
                }
            }
            _ => self.vu0.ctc2(reg, v),
        }
    }

    fn bc2(&mut self) -> bool {
        bc2_condition(&self.vu0)
    }

    #[inline]
    fn take_hle_cycles(&mut self) -> u32 {
        std::mem::take(&mut self.hle_service)
    }

    #[inline]
    fn hle(&mut self, cpu: &mut EeRegs, scratchpad: &mut [u8]) -> bool {
        self.now = cpu.cycles;
        let Some(mut h) = self.hle.take() else {
            return false;
        };
        timed!(crate::observe::Activity::Hle);
        let r = h.ee_step(cpu, self, scratchpad);
        if self.hle.is_none() {
            self.hle = Some(h);
        }
        r
    }
}

/// Reads a little-endian quadword of RAM (test / debug helper).
pub fn ram_qword(ram: &[u8], addr: u32) -> [u32; 4] {
    let o = (addr & RAM_MASK & !0xF) as usize;
    std::array::from_fn(|i| u32::from_le_bytes(ram[o + 4 * i..o + 4 * i + 4].try_into().unwrap()))
}

#[cfg(test)]
mod bios_hw_tests {
    use super::*;

    #[test]
    fn rdram_serial_commands_complete_and_enumerate_devices() {
        let mut b = Bus::new();
        let cmd = |sa: u32, sop: u32, sdev: u32| MCH_BUSY | sa << 16 | sop << 6 | sdev;
        b.write32(MCH_RICM, MCH_BUSY | 0x3A0);
        assert_eq!(b.read32(MCH_RICM) & MCH_BUSY, 0, "never reads busy");
        // Broadcast: every device answers to the "unset" ID.
        b.write32(MCH_DRD, DEVID_UNSET);
        b.write32(MCH_RICM, cmd(RDRAM_DEVID, SOP_SWR, SDEV_BROADCAST));
        for id in 0..RDRAM_DEVICES as u32 {
            b.write32(MCH_RICM, cmd(RDRAM_DEVID, SOP_SRD, DEVID_UNSET));
            assert_eq!(b.read32(MCH_DRD), DEVID_UNSET, "device {id} still unnamed");
            b.write32(MCH_DRD, 0x8C0 | id);
            b.write32(MCH_RICM, cmd(RDRAM_DEVID, SOP_SWR, DEVID_UNSET));
        }
        b.write32(MCH_RICM, cmd(RDRAM_DEVID, SOP_SRD, DEVID_UNSET));
        assert_eq!(b.read32(MCH_DRD), 0, "no third device");
        assert_eq!(b.mch.devid, [0, 1]);
        b.write32(MCH_CTRL, MCH_BUSY | 4);
        assert_eq!(b.read32(MCH_CTRL), 4);
    }

    #[test]
    fn physical_addresses_alias_above_512_mib() {
        // The boot ROM's memory probe maps virtual 0x1000_0000.. to
        // physical 0x4000_0000.. and expects IOP RAM at 0x5C00_0000.
        let mut b = Bus::new();
        b.iop_ram = vec![0u8; 2 << 20].into_boxed_slice();
        b.write32(0x5C00_0010, 0xFFFF_FFFF);
        assert_eq!(b.read32(0x1C00_0010), 0xFFFF_FFFF);
        assert_eq!(b.iop_ram[0x10], 0xFF);
        b.write32(0x4000_1000, 0x1234_5678);
        assert_eq!(b.read32(0x1000), 0x1234_5678);
        assert_eq!(b.read32(0x6000_1000), 0x1234_5678);
    }

    #[test]
    fn iop_ram_window_without_a_lender_reads_zero() {
        let mut b = Bus::new();
        b.write32(0x1C00_0000, 5);
        assert_eq!(b.read32(0x1C00_0000), 0);
    }

    #[test]
    fn the_ee_reads_the_drive_registers() {
        let mut b = Bus::new();
        b.cdvd.disc_type = crate::cdvd::DISC_PS2_DVD;
        assert_eq!(b.read8(0x1F40_200F), crate::cdvd::DISC_PS2_DVD);
        assert_eq!(b.read32(0x1F40_200F) & 0xFF, crate::cdvd::DISC_PS2_DVD as u32);
    }

    #[test]
    fn extra_roms_are_mapped_for_the_ee() {
        let mut b = Bus::new();
        assert_eq!(b.read32(crate::bios::ROM1_BASE), 0);
        b.rom1 = vec![0xAB; 8];
        b.rom2 = vec![0xCD; 8];
        assert_eq!(b.read32(crate::bios::ROM1_BASE + 4), 0xABAB_ABAB);
        assert_eq!(b.read32(crate::bios::ROM2_BASE), 0xCDCD_CDCD);
    }
}
