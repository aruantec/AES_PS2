//! COP0: system control registers, exceptions, interrupts, the timer,
//! the performance counters and the debug registers.

use crate::{Ee, Exc, Op, tlb::TLB_ENTRIES};

/// COP0 register numbers.
pub mod reg {
    pub const INDEX: usize = 0;
    pub const RANDOM: usize = 1;
    pub const ENTRYLO0: usize = 2;
    pub const ENTRYLO1: usize = 3;
    pub const CONTEXT: usize = 4;
    pub const PAGEMASK: usize = 5;
    pub const WIRED: usize = 6;
    pub const BADVADDR: usize = 8;
    pub const COUNT: usize = 9;
    pub const ENTRYHI: usize = 10;
    pub const COMPARE: usize = 11;
    pub const STATUS: usize = 12;
    pub const CAUSE: usize = 13;
    pub const EPC: usize = 14;
    pub const PRID: usize = 15;
    pub const CONFIG: usize = 16;
    pub const BADPADDR: usize = 23;
    pub const DEBUG: usize = 24;
    pub const PERF: usize = 25;
    pub const TAGLO: usize = 28;
    pub const TAGHI: usize = 29;
    pub const ERROREPC: usize = 30;
}

/// Status register bits.
pub mod status {
    pub const IE: u32 = 1 << 0;
    pub const EXL: u32 = 1 << 1;
    pub const ERL: u32 = 1 << 2;
    pub const KSU: u32 = 3 << 3;
    pub const KSU_SUPERVISOR: u32 = 1 << 3;
    pub const KSU_USER: u32 = 2 << 3;
    /// IM2 (INT0), IM3 (INT1), IM7 (timer).
    pub const IM2: u32 = 1 << 10;
    pub const IM3: u32 = 1 << 11;
    pub const BEM: u32 = 1 << 12;
    pub const IM7: u32 = 1 << 15;
    pub const EIE: u32 = 1 << 16;
    pub const EDI: u32 = 1 << 17;
    pub const CH: u32 = 1 << 18;
    pub const BEV: u32 = 1 << 22;
    pub const DEV: u32 = 1 << 23;
    pub const CU0: u32 = 1 << 28;
    pub const CU1: u32 = 1 << 29;
    pub const CU2: u32 = 1 << 30;
    pub const CU3: u32 = 1 << 31;
    /// Bits MTC0 can change.
    pub const WRITABLE: u32 = IE
        | EXL
        | ERL
        | KSU
        | IM2
        | IM3
        | BEM
        | IM7
        | EIE
        | EDI
        | CH
        | BEV
        | DEV
        | CU0
        | CU1
        | CU2
        | CU3;
}

/// Cause register bits.
pub mod cause {
    pub const EXCCODE: u32 = 0x1F << 2;
    pub const IP2: u32 = 1 << 10;
    pub const IP3: u32 = 1 << 11;
    pub const IP7: u32 = 1 << 15;
    pub const EXC2: u32 = 7 << 16;
    pub const CE: u32 = 3 << 28;
    pub const BD2: u32 = 1 << 30;
    pub const BD: u32 = 1 << 31;

    pub const INT: u32 = 0;
    pub const MOD: u32 = 1;
    pub const TLBL: u32 = 2;
    pub const TLBS: u32 = 3;
    pub const ADEL: u32 = 4;
    pub const ADES: u32 = 5;
    pub const SYS: u32 = 8;
    pub const BP: u32 = 9;
    pub const RI: u32 = 10;
    pub const CPU: u32 = 11;
    pub const OV: u32 = 12;
    pub const TR: u32 = 13;
    /// EXC2 code of the performance counter exception.
    pub const EXC2_COUNTER: u32 = 2;
}

/// Performance counter control register (PCCR) bits.
pub mod pccr {
    pub const EXL0: u32 = 1 << 1;
    pub const K0: u32 = 1 << 2;
    pub const S0: u32 = 1 << 3;
    pub const U0: u32 = 1 << 4;
    pub const EVENT0_SHIFT: u32 = 5;
    pub const EXL1: u32 = 1 << 11;
    pub const K1: u32 = 1 << 12;
    pub const S1: u32 = 1 << 13;
    pub const U1: u32 = 1 << 14;
    pub const EVENT1_SHIFT: u32 = 15;
    pub const CTE: u32 = 1 << 31;
    // Bit 10 is reserved and reads as zero on the EE; keep guest writes
    // from making it visible in PCCR readback.
    pub const WRITABLE: u32 = 0x800F_FBFE;
}

/// Assumption: PRId reads Implementation 0x2E (the EE Core), revision
/// 0x20. The manual documents the implementation number; the revision
/// differs between chip versions.
pub const PRID_VALUE: u32 = 0x2E20;
/// Assumption: Config after reset: IC = 2 (16 KiB I-cache), DC = 1 (8 KiB
/// D-cache), K0 = 0, everything else 0.
pub const CONFIG_RESET: u32 = (2 << 9) | (1 << 6);
/// Assumption: writable Config bits: K0 (2:0), BPE (12), NBE (16), DCE
/// (17), ICE (18), DIE (13); IC / DC / EC read only.
pub const CONFIG_WRITABLE: u32 = 0x0007_3007;

/// Exception vector bases and offsets.
pub const VEC_BASE: u32 = 0x8000_0000;
pub const VEC_BASE_BEV: u32 = 0xBFC0_0200;
pub const VEC_REFILL: u32 = 0x000;
pub const VEC_COUNTER: u32 = 0x080;
pub const VEC_DEBUG: u32 = 0x100;
pub const VEC_COMMON: u32 = 0x180;
pub const VEC_INTERRUPT: u32 = 0x200;

impl Ee {
    /// Event selected in the current privilege mode. Zero is inactive.
    #[inline]
    pub(crate) fn perf_event(&self, n:usize) -> u32 {
        let ctl = self.r.perf[0];
        let st = self.r.cop0[reg::STATUS];
        let mode = if st & (status::EXL | status::ERL) != 0 { 0 }
            else { 1 + ((st >> 3) & 3).min(2) };
        let (enable,shift) = if n == 0 { (pccr::EXL0,pccr::EVENT0_SHIFT) }
            else { (pccr::EXL1,pccr::EVENT1_SHIFT) };
        if ctl & (enable << mode) != 0 { (ctl >> shift) & 31 } else { 0 }
    }

    /// Cycle counters advance in tick even on native retirement. Limit
    /// the chain to the first rising sign bit, just like Count/Compare.
    pub(crate) fn perf_budget(&self,mut limit:u64) -> u64 {
        for n in 0..2 {
            match self.perf_event(n) {
                1 => {
                    let distance = 0x8000_0000u32.wrapping_sub(self.perf[n+1]);
                    if distance != 0 { limit = limit.min(distance as u64); }
                }
                // These events need individual instruction metadata.
                2 | 3 if n == 0 => return 0,
                12..=15 => return 0,
                _ => {}
            }
        }
        limit
    }

    /// In kernel mode (EXL, ERL or KSU = 0).
    #[inline]
    pub fn kernel_mode(&self) -> bool {
        let st = self.r.cop0[reg::STATUS];
        st & (status::EXL | status::ERL) != 0 || st & status::KSU == 0
    }

    /// An enabled interrupt is pending: IE & EIE & !EXL & !ERL and
    /// (Cause.IP & Status.IM) != 0 over IP2 / IP3 / IP7.
    #[inline]
    pub fn irq_pending(&self) -> bool {
        let st = self.r.cop0[reg::STATUS];
        let enabled = st & (status::IE | status::EIE) == (status::IE | status::EIE)
            && st & (status::EXL | status::ERL) == 0;
        enabled && self.r.cop0[reg::CAUSE] & st & (cause::IP2 | cause::IP3 | cause::IP7) != 0
    }

    /// Takes an exception for the instruction at `cur` (`delay`: it is a
    /// delay slot, so EPC points at the branch and BD is set).
    pub(crate) fn raise(&mut self, e: Exc, cur: u32, delay: bool) {
        let epc = if delay { cur.wrapping_sub(4) } else { cur };
        let c = &mut self.r.cop0;
        if e == Exc::Counter {
            // Level 2: ErrorEPC, BD2, EXC2, ERL; DEV picks the base.
            c[reg::ERROREPC] = epc;
            let mut ca = c[reg::CAUSE] & !(cause::EXC2 | cause::BD2);
            ca |= cause::EXC2_COUNTER << 16;
            if delay {
                ca |= cause::BD2;
            }
            c[reg::CAUSE] = ca;
            c[reg::STATUS] |= status::ERL;
            let base = if c[reg::STATUS] & status::DEV != 0 {
                VEC_BASE_BEV
            } else {
                VEC_BASE
            };
            self.r.jump(base + VEC_COUNTER);
            self.sync_map();
            return;
        }
        let (code, bad, refill) = match e {
            Exc::Int => (cause::INT, None, false),
            Exc::Mod(va) => (cause::MOD, Some(va), false),
            Exc::TlbL { va, refill } => (cause::TLBL, Some(va), refill),
            Exc::TlbS { va, refill } => (cause::TLBS, Some(va), refill),
            Exc::AdEL(va) => (cause::ADEL, Some(va), false),
            Exc::AdES(va) => (cause::ADES, Some(va), false),
            Exc::Sys => (cause::SYS, None, false),
            Exc::Bp => (cause::BP, None, false),
            Exc::Ri => (cause::RI, None, false),
            Exc::CpU(_) => (cause::CPU, None, false),
            Exc::Ov => (cause::OV, None, false),
            Exc::Tr => (cause::TR, None, false),
            Exc::Counter | Exc::Stall => unreachable!(),
        };
        let exl = c[reg::STATUS] & status::EXL != 0;
        let mut ca = c[reg::CAUSE] & !(cause::EXCCODE | cause::CE);
        ca |= code << 2;
        if let Exc::CpU(n) = e {
            ca |= (n & 3) << 28;
        }
        if !exl {
            c[reg::EPC] = epc;
            if delay {
                ca |= cause::BD;
            } else {
                ca &= !cause::BD;
            }
        }
        c[reg::CAUSE] = ca;
        if let Some(va) = bad {
            c[reg::BADVADDR] = va;
            if matches!(e, Exc::Mod(_) | Exc::TlbL { .. } | Exc::TlbS { .. }) {
                c[reg::CONTEXT] = (c[reg::CONTEXT] & 0xFF80_0000) | ((va >> 13) << 4);
                c[reg::ENTRYHI] = (c[reg::ENTRYHI] & 0xFF) | (va & 0xFFFF_E000);
            }
        }
        let offset = match e {
            Exc::Int => VEC_INTERRUPT,
            _ if refill && !exl => VEC_REFILL,
            _ => VEC_COMMON,
        };
        let base = if c[reg::STATUS] & status::BEV != 0 {
            VEC_BASE_BEV
        } else {
            VEC_BASE
        };
        c[reg::STATUS] |= status::EXL;
        self.r.jump(base + offset);
        self.sync_map();
    }

    /// COP0 usable: kernel mode or Status.CU0.
    #[inline]
    pub(crate) fn cop0_usable(&self) -> bool {
        self.kernel_mode() || self.r.cop0[reg::STATUS] & status::CU0 != 0
    }

    /// MFC0 (and MFBPC.. / MFPS / MFPC through registers 24 / 25).
    pub(crate) fn mfc0(&self, rd: usize, raw: u32) -> u32 {
        match rd {
            reg::DEBUG => self.r.dbg[(raw & 7) as usize],
            reg::PERF => {
                if raw & 1 == 0 {
                    self.r.perf[0]
                } else {
                    self.r.perf[1 + ((raw >> 1) & 1) as usize]
                }
            }
            // Assumption: unimplemented register numbers read 0.
            7 | 17..=22 | 26 | 27 | 31 => 0,
            _ => self.r.cop0[rd],
        }
    }

    /// MTC0 with each register's writable bits.
    pub(crate) fn mtc0(&mut self, rd: usize, raw: u32, v: u32) {
        let c = &mut self.r.cop0;
        match rd {
            reg::INDEX => c[rd] = (c[rd] & 0x8000_0000) | (v & 0x3F),
            reg::RANDOM | reg::PRID | reg::BADVADDR | reg::CAUSE => {}
            reg::ENTRYLO0 => c[rd] = v & crate::tlb::ENTRYLO0_BITS,
            reg::ENTRYLO1 => c[rd] = v & crate::tlb::ENTRYLO1_BITS,
            reg::CONTEXT => c[rd] = (c[rd] & 0x007F_FFF0) | (v & 0xFF80_0000),
            reg::PAGEMASK => c[rd] = v & crate::tlb::PAGEMASK_BITS,
            reg::WIRED => {
                c[rd] = v & 0x3F;
                c[reg::RANDOM] = (TLB_ENTRIES - 1) as u32;
            }
            reg::ENTRYHI => c[rd] = v & crate::tlb::ENTRYHI_BITS,
            reg::COMPARE => {
                c[rd] = v;
                c[reg::CAUSE] &= !cause::IP7;
            }
            reg::STATUS => c[rd] = v & status::WRITABLE,
            reg::CONFIG => c[rd] = (c[rd] & !CONFIG_WRITABLE) | (v & CONFIG_WRITABLE),
            reg::DEBUG => self.r.dbg[(raw & 7) as usize] = v,
            reg::PERF => {
                let sel = raw & 7;
                if sel == 0 {
                    self.r.perf[0] = v & pccr::WRITABLE;
                } else if sel & 1 != 0 {
                    self.r.perf[1 + ((sel >> 1) & 1) as usize] = v;
                }
                // Even nonzero performance selectors alias PCCR for reads,
                // but hardware ignores writes through those selectors.
            }
            7 | 17..=22 | 26 | 27 | 31 => {}
            _ => c[rd] = v,
        }
        self.sync_map();
    }

    /// ERET: from ErrorEPC clearing ERL when ERL is set, else from EPC
    /// clearing EXL. No delay slot.
    pub(crate) fn eret(&mut self) {
        let c = &mut self.r.cop0;
        let target = if c[reg::STATUS] & status::ERL != 0 {
            c[reg::STATUS] &= !status::ERL;
            c[reg::ERROREPC]
        } else {
            c[reg::STATUS] &= !status::EXL;
            c[reg::EPC]
        };
        self.r.jump(target);
        self.sync_map();
    }

    /// EI / DI: change Status.EIE in kernel mode or with Status.EDI set.
    /// Assumption: otherwise the instruction does nothing (no exception).
    pub(crate) fn set_eie(&mut self, on: bool) {
        if self.kernel_mode() || self.r.cop0[reg::STATUS] & status::EDI != 0 {
            if on {
                self.r.cop0[reg::STATUS] |= status::EIE;
            } else {
                self.r.cop0[reg::STATUS] &= !status::EIE;
            }
        }
    }

    /// Performance counters. Events modelled (counter 0 / counter 1):
    /// 1 = processor cycle (both), 2 = single instruction issued (c0: every
    /// instruction, no dual issue modelled), 3 = branch issued (c0),
    /// 12 = instruction completed, 13 = non-delay-slot instruction
    /// completed, 14 = COP2 (c0) / COP1 (c1) instruction completed, 15 =
    /// load (c0) / store (c1) completed. Assumption: every other event
    /// (cache / TLB / bus / dual issue / misprediction) never counts, since
    /// those units are not modelled. Counting is gated by the mode bits
    /// (EXL when EXL or ERL, else K / S / U by KSU). Assumption: a counter
    /// whose bit 31 goes from 0 to 1 raises the level-2 counter exception
    /// (taken before the next instruction while ERL = 0).
    pub(crate) fn perf_count(&mut self, cycles: u32, done: Option<(Op, bool)>) {
        for n in 0..2usize {
            let ev = self.perf_event(n);
            let add = match (ev, done) {
                (1, _) => cycles,
                (_, None) => 0,
                (2, Some(_)) if n == 0 => 1,
                (3, Some((op, _))) if n == 0 => op.ends_block() as u32,
                (12, Some(_)) => 1,
                (13, Some((_, delay))) => !delay as u32,
                (14, Some((op, _))) => {
                    if n == 0 {
                        is_cop2(op) as u32
                    } else {
                        is_cop1(op) as u32
                    }
                }
                (15, Some((op, _))) => {
                    if n == 0 {
                        is_load(op) as u32
                    } else {
                        is_store(op) as u32
                    }
                }
                _ => 0,
            };
            if add != 0 {
                let old = self.r.perf[1 + n];
                let new = old.wrapping_add(add);
                self.r.perf[1 + n] = new;
                if old & 0x8000_0000 == 0 && new & 0x8000_0000 != 0 {
                    self.perf_irq = true;
                }
            }
        }
    }
}

fn is_cop1(op: Op) -> bool {
    use Op::*;
    matches!(
        op,
        Mfc1 | Cfc1
            | Mtc1
            | Ctc1
            | Bc1f
            | Bc1t
            | Bc1fl
            | Bc1tl
            | AddS
            | SubS
            | MulS
            | DivS
            | SqrtS
            | AbsS
            | MovS
            | NegS
            | RsqrtS
            | AddaS
            | SubaS
            | MulaS
            | MaddS
            | MsubS
            | MaddaS
            | MsubaS
            | CvtWS
            | MaxS
            | MinS
            | CF
            | CEq
            | CLt
            | CLe
            | CvtSW
            | Lwc1
            | Swc1
    )
}

fn is_cop2(op: Op) -> bool {
    use Op::*;
    matches!(
        op,
        Qmfc2 | Cfc2 | Qmtc2 | Ctc2 | Bc2f | Bc2t | Bc2fl | Bc2tl | Cop2 | Lqc2 | Sqc2
    )
}

fn is_load(op: Op) -> bool {
    use Op::*;
    matches!(
        op,
        Lb | Lbu | Lh | Lhu | Lw | Lwu | Lwl | Lwr | Ld | Ldl | Ldr | Lq | Lwc1 | Lqc2
    )
}

fn is_store(op: Op) -> bool {
    use Op::*;
    matches!(
        op,
        Sb | Sh | Sw | Swl | Swr | Sd | Sdl | Sdr | Sq | Swc1 | Sqc2
    )
}
