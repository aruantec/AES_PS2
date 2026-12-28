//! Instruction execution: integer, branches, loads / stores, COP0 / COP1 /
//! COP2 dispatch, the multiply / divide pipelines. The MMI parallel ops
//! are in `mmi.rs`, FPU arithmetic in `fpu.rs`.

use crate::{Ee, EeBus, Exc, Inst, Loc, Op, R, SCRATCHPAD_SIZE, reg, status};

/// Assumption (latencies, to be checked against the EE Core manual's
/// table): MULT / MULTU / MADD / MADDU and the pipeline-1 and parallel
/// multiplies make their HI / LO results available 4 cycles after issue;
/// DIV / DIVU and the parallel divides after 37. A pipeline busy with an
/// earlier result stalls the next operation on it and every read of its
/// HI / LO (MFHI, MFLO, PMFHL, ...) until the result is there. The 3-operand
/// destination rd is written at once (its interlock is not modelled).
pub const MULT_LATENCY: u64 = 4;
pub const DIV_LATENCY: u64 = 37;

/// Assumption: LWR that does not load the whole word (address not
/// word-aligned) leaves GPR bits 63:32 unchanged; an aligned LWR loads
/// bit 31 and sign-extends.
pub const LWR_PARTIAL_SIGN_EXTENDS: bool = false;

/// Assumption: the EE does not implement LL / SC / LLD / SCD (they are not
/// in the EE Core instruction set); they decode as reserved instructions.
pub const HAS_LL_SC: bool = false;

/// Pipeline masks for [`Ee::pipe_wait`].
pub(crate) const PB: u8 = 3;

/// DIV results for the cases the manual leaves undefined. Assumption:
/// divide by zero gives LO = -1 (rs >= 0) or +1 (rs < 0) and HI = rs;
/// 0x8000_0000 / -1 gives LO = 0x8000_0000, HI = 0.
#[inline]
pub(crate) fn div_s32(n: i32, d: i32) -> (u32, u32) {
    if d == 0 {
        (if n < 0 { 1 } else { u32::MAX }, n as u32)
    } else if n == i32::MIN && d == -1 {
        (n as u32, 0)
    } else {
        ((n / d) as u32, (n % d) as u32)
    }
}

/// DIVU; assumption: divide by zero gives LO = 0xFFFF_FFFF, HI = rs.
#[inline]
pub(crate) fn div_u32(n: u32, d: u32) -> (u32, u32) {
    if d == 0 {
        (u32::MAX, n)
    } else {
        (n / d, n % d)
    }
}

#[inline]
fn sx(v: u32) -> u64 {
    v as i32 as i64 as u64
}

impl Ee {
    /// Cycles until the pipelines in `mask` are free; clears them.
    pub(crate) fn pipe_wait(&mut self, mask: u8) -> u32 {
        let now = self.r.cycles;
        let mut w = 0;
        for p in 0..2 {
            if mask & (1 << p) != 0 && self.pipe_ready[p] > now {
                w = w.max(self.pipe_ready[p] - now);
            }
        }
        w as u32
    }

    /// Marks the pipelines in `mask` busy for `lat` cycles after an issue
    /// delayed by `wait`.
    pub(crate) fn pipe_busy(&mut self, mask: u8, wait: u32, lat: u64) {
        let t = self.r.cycles + wait as u64 + lat;
        for p in 0..2 {
            if mask & (1 << p) != 0 {
                self.pipe_ready[p] = t;
            }
        }
    }

    /// Writes LO / HI of pipeline `p` (sign-extended 32-bit halves).
    #[inline]
    pub(crate) fn hilo_set(&mut self, p: usize, lo: u32, hi: u32) {
        let sh = p * 64;
        let m = (u64::MAX as u128) << sh;
        self.r.lo = (self.r.lo & !m) | (sx(lo) as u128) << sh;
        self.r.hi = (self.r.hi & !m) | (sx(hi) as u128) << sh;
    }

    #[inline]
    fn hilo_acc(&self, p: usize) -> u64 {
        let sh = p * 64;
        let lo = (self.r.lo >> sh) as u32 as u64;
        let hi = (self.r.hi >> sh) as u32 as u64;
        hi << 32 | lo
    }

    fn branch(&mut self, cond: bool, target: u32, likely: bool, _cur: u32, _was_delay: bool) {
        if cond {
            self.r.next_pc = target;
            self.r.in_delay = true;
        } else if likely {
            // Branch likely not taken: the delay slot is nullified.
            let skip = self.r.next_pc;
            self.r.jump(skip);
        } else {
            self.r.in_delay = true;
        }
    }

    #[inline]
    fn read_loc<B: EeBus, const N: usize>(&mut self, bus: &mut B, va: u32, l: Loc) -> [u8; N] {
        match l {
            Loc::Bus(a) if let Some(v) = self.under(bus, va, a) => v,
            Loc::Bus(a) => match N {
                4 => crate::from(&bus.read32(a).to_le_bytes()),
                _ => crate::from(&bus.read64(a).to_le_bytes()),
            },
            Loc::Spr(o) => crate::from(&self.scratchpad[o..o + N]),
        }
    }

    #[inline]
    fn write_byte<B: EeBus>(&mut self, bus: &mut B, va: u32, l: Loc, k: u32, v: u8) {
        match l {
            Loc::Bus(a) if !bus.apart().is_empty() && self.past_cache(va) && bus.store_under(a + k, &[v]) => {}
            Loc::Bus(a) => bus.write8(a + k, v),
            Loc::Spr(o) => self.scratchpad[(o + k as usize) & (SCRATCHPAD_SIZE - 1)] = v,
        }
    }

    /// The location of the aligned unit (`n` bytes) containing `va`.
    fn unit_loc(&self, va: u32, n: u32, store: bool) -> R<Loc> {
        Ok(match self.xlate(va, store)? {
            Loc::Bus(a) => Loc::Bus(a & !(n - 1)),
            Loc::Spr(o) => Loc::Spr(o & !(n as usize - 1)),
        })
    }

    /// Partial store (SWL / SWR / SDL / SDR): bytes `from..=to` of the
    /// aligned unit get `v`'s bytes starting at byte 0. Written byte by
    /// byte (never a read-modify-write of the unit), whole units at once.
    fn store_part<B: EeBus>(
        &mut self,
        bus: &mut B,
        va: u32,
        n: u32,
        from: u32,
        to: u32,
        v: u64,
    ) -> R<()> {
        let l = self.unit_loc(va, n, true)?;
        if from == 0 && to == n - 1 {
            let aligned = va & !(n - 1);
            return if n == 4 {
                self.vstore::<B, 4>(bus, aligned, (v as u32).to_le_bytes())
            } else {
                self.vstore::<B, 8>(bus, aligned, v.to_le_bytes())
            };
        }
        for k in from..=to {
            self.write_byte(bus, va, l, k, (v >> (8 * (k - from))) as u8);
        }
        Ok(())
    }

    pub(crate) fn exec<B: EeBus>(&mut self, bus: &mut B, i: &Inst, cur: u32, was_delay: bool) -> R<u32> {
        let rs = i.rs as usize;
        let rt = i.rt as usize;
        let rd = i.rd as usize;
        let s64 = self.r.gpr64(rs);
        let t64 = self.r.gpr64(rt);
        let s32 = s64 as u32;
        let t32 = t64 as u32;
        let imm = i.imm;
        let zimm = imm & 0xFFFF;
        let btarget = cur.wrapping_add(4).wrapping_add(imm << 2);
        let va = s32.wrapping_add(imm);
        let r = &mut self.r;
        use Op::*;
        match i.op {
            // ---- shifts ----
            Sll => r.set_gpr32(rd, t32 << i.sa),
            Srl => r.set_gpr32(rd, t32 >> i.sa),
            Sra => r.set_gpr32(rd, ((t32 as i32) >> i.sa) as u32),
            Sllv => r.set_gpr32(rd, t32 << (s32 & 31)),
            Srlv => r.set_gpr32(rd, t32 >> (s32 & 31)),
            Srav => r.set_gpr32(rd, ((t32 as i32) >> (s32 & 31)) as u32),
            Dsll => r.set_gpr64(rd, t64 << i.sa),
            Dsrl => r.set_gpr64(rd, t64 >> i.sa),
            Dsra => r.set_gpr64(rd, ((t64 as i64) >> i.sa) as u64),
            Dsll32 => r.set_gpr64(rd, t64 << (i.sa + 32)),
            Dsrl32 => r.set_gpr64(rd, t64 >> (i.sa + 32)),
            Dsra32 => r.set_gpr64(rd, ((t64 as i64) >> (i.sa + 32)) as u64),
            Dsllv => r.set_gpr64(rd, t64 << (s32 & 63)),
            Dsrlv => r.set_gpr64(rd, t64 >> (s32 & 63)),
            Dsrav => r.set_gpr64(rd, ((t64 as i64) >> (s32 & 63)) as u64),

            // ---- ALU ----
            Add => match (s32 as i32).checked_add(t32 as i32) {
                Some(v) => r.set_gpr32(rd, v as u32),
                None => return Err(Exc::Ov),
            },
            Addu => r.set_gpr32(rd, s32.wrapping_add(t32)),
            Sub => match (s32 as i32).checked_sub(t32 as i32) {
                Some(v) => r.set_gpr32(rd, v as u32),
                None => return Err(Exc::Ov),
            },
            Subu => r.set_gpr32(rd, s32.wrapping_sub(t32)),
            Dadd => match (s64 as i64).checked_add(t64 as i64) {
                Some(v) => r.set_gpr64(rd, v as u64),
                None => return Err(Exc::Ov),
            },
            Daddu => r.set_gpr64(rd, s64.wrapping_add(t64)),
            Dsub => match (s64 as i64).checked_sub(t64 as i64) {
                Some(v) => r.set_gpr64(rd, v as u64),
                None => return Err(Exc::Ov),
            },
            Dsubu => r.set_gpr64(rd, s64.wrapping_sub(t64)),
            And => r.set_gpr64(rd, s64 & t64),
            Or => r.set_gpr64(rd, s64 | t64),
            Xor => r.set_gpr64(rd, s64 ^ t64),
            Nor => r.set_gpr64(rd, !(s64 | t64)),
            Slt => r.set_gpr64(rd, ((s64 as i64) < (t64 as i64)) as u64),
            Sltu => r.set_gpr64(rd, (s64 < t64) as u64),
            Addi => match (s32 as i32).checked_add(imm as i32) {
                Some(v) => r.set_gpr32(rt, v as u32),
                None => return Err(Exc::Ov),
            },
            Addiu => r.set_gpr32(rt, s32.wrapping_add(imm)),
            Daddi => match (s64 as i64).checked_add(imm as i32 as i64) {
                Some(v) => r.set_gpr64(rt, v as u64),
                None => return Err(Exc::Ov),
            },
            Daddiu => r.set_gpr64(rt, s64.wrapping_add(sx(imm))),
            Slti => r.set_gpr64(rt, ((s64 as i64) < imm as i32 as i64) as u64),
            Sltiu => r.set_gpr64(rt, (s64 < sx(imm)) as u64),
            Andi => r.set_gpr64(rt, s64 & zimm as u64),
            Ori => r.set_gpr64(rt, s64 | zimm as u64),
            Xori => r.set_gpr64(rt, s64 ^ zimm as u64),
            Lui => r.set_gpr32(rt, zimm << 16),
            Movz => {
                if t64 == 0 {
                    r.set_gpr64(rd, s64)
                }
            }
            Movn => {
                if t64 != 0 {
                    r.set_gpr64(rd, s64)
                }
            }

            // ---- HI / LO, SA ----
            Mfhi | Mflo | Mfhi1 | Mflo1 => {
                let p = matches!(i.op, Mfhi1 | Mflo1) as usize;
                let w = self.pipe_wait(1 << p);
                let src = if matches!(i.op, Mfhi | Mfhi1) {
                    self.r.hi
                } else {
                    self.r.lo
                };
                self.r.set_gpr64(rd, (src >> (64 * p)) as u64);
                return Ok(1 + w);
            }
            Mthi | Mtlo | Mthi1 | Mtlo1 => {
                let p = matches!(i.op, Mthi1 | Mtlo1) as usize;
                let w = self.pipe_wait(1 << p);
                let m = (u64::MAX as u128) << (64 * p);
                let v = (s64 as u128) << (64 * p);
                if matches!(i.op, Mthi | Mthi1) {
                    self.r.hi = (self.r.hi & !m) | v;
                } else {
                    self.r.lo = (self.r.lo & !m) | v;
                }
                if w != 0 {
                    self.pipe_ready[p] = 0;
                }
                return Ok(1 + w);
            }
            Mfsa => r.set_gpr64(rd, r.sa as u64),
            // SA is exposed in byte units; QFSRV converts it to bits at use.
            Mtsa => r.sa = s32 & 15,
            Mtsab => r.sa = (s32 ^ zimm) & 15,
            Mtsah => r.sa = ((s32 ^ zimm) & 7) * 2,

            // ---- multiply / divide ----
            Mult | Multu | Mult1 | Multu1 | Madd | Maddu | Madd1 | Maddu1 => {
                let p = matches!(i.op, Mult1 | Multu1 | Madd1 | Maddu1) as usize;
                let w = self.pipe_wait(1 << p);
                let signed = matches!(i.op, Mult | Mult1 | Madd | Madd1);
                let prod = if signed {
                    (s32 as i32 as i64).wrapping_mul(t32 as i32 as i64) as u64
                } else {
                    (s32 as u64) * (t32 as u64)
                };
                let acc = if matches!(i.op, Madd | Maddu | Madd1 | Maddu1) {
                    self.hilo_acc(p)
                } else {
                    0
                };
                let v = acc.wrapping_add(prod);
                self.hilo_set(p, v as u32, (v >> 32) as u32);
                self.r.set_gpr32(rd, v as u32);
                self.pipe_busy(1 << p, w, MULT_LATENCY);
                return Ok(1 + w);
            }
            Div | Divu | Div1 | Divu1 => {
                let p = matches!(i.op, Div1 | Divu1) as usize;
                let w = self.pipe_wait(1 << p);
                let (q, rem) = if matches!(i.op, Div | Div1) {
                    div_s32(s32 as i32, t32 as i32)
                } else {
                    div_u32(s32, t32)
                };
                self.hilo_set(p, q, rem);
                self.pipe_busy(1 << p, w, DIV_LATENCY);
                return Ok(1 + w);
            }

            // ---- traps ----
            Tge | Tgeu | Tlt | Tltu | Teq | Tne | Tgei | Tgeiu | Tlti | Tltiu | Teqi | Tnei => {
                let b = if matches!(i.op, Tge | Tgeu | Tlt | Tltu | Teq | Tne) {
                    t64
                } else {
                    sx(imm)
                };
                let trap = match i.op {
                    Tge | Tgei => s64 as i64 >= b as i64,
                    Tgeu | Tgeiu => s64 >= b,
                    Tlt | Tlti => (s64 as i64) < b as i64,
                    Tltu | Tltiu => s64 < b,
                    Teq | Teqi => s64 == b,
                    _ => s64 != b,
                };
                if trap {
                    return Err(Exc::Tr);
                }
            }
            Syscall => return Err(Exc::Sys),
            Break => return Err(Exc::Bp),
            Sync | Pref => {}
            Invalid => return Err(Exc::Ri),

            // ---- jumps / branches ----
            J => {
                r.next_pc = (cur.wrapping_add(4) & 0xF000_0000) | (imm << 2);
                r.in_delay = true;
            }
            Jal => {
                r.set_gpr32(31, cur.wrapping_add(8));
                r.next_pc = (cur.wrapping_add(4) & 0xF000_0000) | (imm << 2);
                r.in_delay = true;
            }
            Jr => {
                r.next_pc = s32;
                r.in_delay = true;
            }
            Jalr => {
                r.set_gpr32(rd, cur.wrapping_add(8));
                r.next_pc = s32;
                r.in_delay = true;
            }
            Beq => self.branch(s64 == t64, btarget, false, cur, was_delay),
            Bne => self.branch(s64 != t64, btarget, false, cur, was_delay),
            Blez => self.branch(s64 as i64 <= 0, btarget, false, cur, was_delay),
            Bgtz => self.branch(s64 as i64 > 0, btarget, false, cur, was_delay),
            Beql => self.branch(s64 == t64, btarget, true, cur, was_delay),
            Bnel => self.branch(s64 != t64, btarget, true, cur, was_delay),
            Blezl => self.branch(s64 as i64 <= 0, btarget, true, cur, was_delay),
            Bgtzl => self.branch(s64 as i64 > 0, btarget, true, cur, was_delay),
            Bltz => self.branch((s64 as i64) < 0, btarget, false, cur, was_delay),
            Bgez => self.branch(s64 as i64 >= 0, btarget, false, cur, was_delay),
            Bltzl => self.branch((s64 as i64) < 0, btarget, true, cur, was_delay),
            Bgezl => self.branch(s64 as i64 >= 0, btarget, true, cur, was_delay),
            Bltzal | Bgezal | Bltzall | Bgezall => {
                let c = if matches!(i.op, Bltzal | Bltzall) {
                    (s64 as i64) < 0
                } else {
                    s64 as i64 >= 0
                };
                r.set_gpr32(31, cur.wrapping_add(8));
                self.branch(c, btarget, matches!(i.op, Bltzall | Bgezall), cur, was_delay);
            }

            // ---- loads ----
            Lb => {
                let v = self.vload::<B, 1>(bus, va)?;
                self.r.set_gpr64(rt, v[0] as i8 as i64 as u64);
            }
            Lbu => {
                let v = self.vload::<B, 1>(bus, va)?;
                self.r.set_gpr64(rt, v[0] as u64);
            }
            Lh => {
                let v = self.vload::<B, 2>(bus, va)?;
                self.r.set_gpr64(rt, i16::from_le_bytes(v) as i64 as u64);
            }
            Lhu => {
                let v = self.vload::<B, 2>(bus, va)?;
                self.r.set_gpr64(rt, u16::from_le_bytes(v) as u64);
            }
            Lw => {
                let v = self.vload::<B, 4>(bus, va)?;
                self.r.set_gpr32(rt, u32::from_le_bytes(v));
            }
            Lwu => {
                let v = self.vload::<B, 4>(bus, va)?;
                self.r.set_gpr64(rt, u32::from_le_bytes(v) as u64);
            }
            Ld => {
                let v = self.vload::<B, 8>(bus, va)?;
                self.r.set_gpr64(rt, u64::from_le_bytes(v));
            }
            Lq => {
                let v = self.vload::<B, 16>(bus, va & !15)?;
                self.r.set_gpr128(rt, u128::from_le_bytes(v));
            }
            Lwl | Lwr => {
                let l = self.unit_loc(va, 4, false)?;
                let w = u32::from_le_bytes(self.read_loc::<B, 4>(bus, va, l));
                let b = va & 3;
                if i.op == Lwl {
                    let sh = (3 - b) * 8;
                    let v = (t32 & ((1u32 << sh) - 1)) | (w << sh);
                    self.r.set_gpr32(rt, v);
                } else {
                    let sh = b * 8;
                    let v = (t32 & !(u32::MAX >> sh)) | (w >> sh);
                    if b == 0 || LWR_PARTIAL_SIGN_EXTENDS {
                        self.r.set_gpr32(rt, v);
                    } else {
                        self.r.set_gpr64(rt, (t64 & !0xFFFF_FFFF) | v as u64);
                    }
                }
            }
            Ldl | Ldr => {
                let l = self.unit_loc(va, 8, false)?;
                let d = u64::from_le_bytes(self.read_loc::<B, 8>(bus, va, l));
                let b = (va & 7) as u64;
                let v = if i.op == Ldl {
                    let sh = (7 - b) * 8;
                    (t64 & ((1u64 << sh) - 1)) | (d << sh)
                } else {
                    let sh = b * 8;
                    (t64 & !(u64::MAX >> sh)) | (d >> sh)
                };
                self.r.set_gpr64(rt, v);
            }

            // ---- stores ----
            Sb => self.vstore::<B, 1>(bus, va, [t32 as u8])?,
            Sh => self.vstore::<B, 2>(bus, va, (t32 as u16).to_le_bytes())?,
            Sw => self.vstore::<B, 4>(bus, va, t32.to_le_bytes())?,
            Sd => self.vstore::<B, 8>(bus, va, t64.to_le_bytes())?,
            Sq => {
                let v = self.r.gpr[rt];
                self.vstore::<B, 16>(bus, va & !15, v.to_le_bytes())?
            }
            Swl => {
                let b = va & 3;
                self.store_part(bus, va, 4, 0, b, (t32 >> ((3 - b) * 8)) as u64)?
            }
            Swr => {
                let b = va & 3;
                self.store_part(bus, va, 4, b, 3, t32 as u64)?
            }
            Sdl => {
                let b = va & 7;
                self.store_part(bus, va, 8, 0, b, t64 >> ((7 - b) * 8))?
            }
            Sdr => {
                let b = va & 7;
                self.store_part(bus, va, 8, b, 7, t64)?
            }

            // ---- COP0 ----
            // EI / DI: governed by kernel mode / Status.EDI, never CpU
            // (assumption: Status.EDI is the documented gate for them).
            Ei => self.set_eie(true),
            Di => self.set_eie(false),
            Mfc0 | Mtc0 | Bc0f | Bc0t | Bc0fl | Bc0tl | Tlbr | Tlbwi | Tlbwr | Tlbp | Eret
            | Cache => {
                if !self.cop0_usable() {
                    return Err(Exc::CpU(0));
                }
                match i.op {
                    Mfc0 => {
                        let v = self.mfc0(rd, i.raw);
                        self.r.set_gpr32(rt, v);
                    }
                    Mtc0 => self.mtc0(rd, i.raw, t32),
                    Bc0f | Bc0t | Bc0fl | Bc0tl => {
                        let c = bus.cpcond0() == matches!(i.op, Bc0t | Bc0tl);
                        self.branch(c, btarget, matches!(i.op, Bc0fl | Bc0tl), cur, was_delay);
                    }
                    Tlbr => self.tlbr(),
                    Tlbwi => self.tlb_write((self.r.cop0[reg::INDEX] & 0x3F) as usize),
                    Tlbwr => self.tlb_write(self.r.cop0[reg::RANDOM] as usize),
                    Tlbp => self.tlbp(),
                    Eret => self.eret(),
                    _ => {
                        // CACHE. With caches not modelled (CACHES_MODELLED):
                        // the index loads (IXLTG 0x00, IXLDT 0x01, DXLTG
                        // 0x10, DXLDT 0x11) return an invalid, empty line in
                        // TagLo / TagHi = 0; every other operation
                        // (index / hit invalidate, write back, fill, lock,
                        // BHINBT / BXLBT / BXSBT / BFH / IFL) has nothing
                        // to act on and does nothing: memory is always
                        // current. Assumption: no TLB / address-error check
                        // is made for the hit operations. The data-cache
                        // write-back / invalidate ops still reach the bus
                        // (EeBus::cache_op), which may keep DMA coherent.
                        match i.rt {
                            0x14 | 0x16 => bus.cache_op(i.rt as u32, va),
                            0x18 | 0x1A | 0x1C => {
                                if let Some((pa, false)) = self.translate(va) {
                                    bus.cache_op(i.rt as u32, pa);
                                }
                            }
                            _ => {}
                        }
                        if matches!(i.rt, 0x00 | 0x01 | 0x10 | 0x11) {
                            self.r.cop0[reg::TAGLO] = 0;
                            self.r.cop0[reg::TAGHI] = 0;
                        }
                    }
                }
            }

            // ---- COP1 ----
            Mfc1 | Cfc1 | Mtc1 | Ctc1 | Bc1f | Bc1t | Bc1fl | Bc1tl | Lwc1 | Swc1 | AddS | SubS
            | MulS | DivS | SqrtS | AbsS | MovS | NegS | RsqrtS | AddaS | SubaS | MulaS | MaddS
            | MsubS | MaddaS | MsubaS | CvtWS | MaxS | MinS | CF | CEq | CLt | CLe | CvtSW => {
                if self.r.cop0[reg::STATUS] & status::CU1 == 0 {
                    return Err(Exc::CpU(1));
                }
                match i.op {
                    Mfc1 => {
                        let w = self.fpu_read_wait(i.rd);
                        let v = self.r.fpr[rd];
                        self.r.set_gpr32(rt, v);
                        return Ok(1 + w);
                    }
                    Mtc1 => self.r.fpr[rd] = t32,
                    Cfc1 => {
                        let v = self.cfc1(rd);
                        self.r.set_gpr32(rt, v);
                    }
                    Ctc1 => self.ctc1(rd, t32),
                    Bc1f | Bc1t | Bc1fl | Bc1tl => {
                        let c = (self.r.fcr31 & crate::fcr::C != 0) == matches!(i.op, Bc1t | Bc1tl);
                        if c && was_delay && !matches!(i.op, Bc1fl | Bc1tl) {
                            // EE BC1 chains in a branch delay slot follow the
                            // next sequential branch; integer branches keep
                            // their separate hardware-tested behavior.
                            self.r.pc = cur.wrapping_add(4);
                        }
                        self.branch(c, btarget, matches!(i.op, Bc1fl | Bc1tl), cur, was_delay);
                    }
                    Lwc1 => {
                        let v = self.vload::<B, 4>(bus, va)?;
                        self.r.fpr[rt] = u32::from_le_bytes(v);
                    }
                    Swc1 => {
                        let w = self.fpu_read_wait(i.rt);
                        let v = self.r.fpr[rt];
                        self.vstore::<B, 4>(bus, va, v.to_le_bytes())?;
                        return Ok(1 + w);
                    }
                    _ => return Ok(self.fpu_op(i)),
                }
            }

            // ---- COP2 ----
            Qmfc2 | Cfc2 | Qmtc2 | Ctc2 | Bc2f | Bc2t | Bc2fl | Bc2tl | Cop2 | Lqc2 | Sqc2 => {
                if self.r.cop0[reg::STATUS] & status::CU2 == 0 {
                    return Err(Exc::CpU(2));
                }
                let interlock = match i.op {
                    Qmfc2 | Cfc2 | Qmtc2 | Ctc2 => i.raw & 1 != 0,
                    Cop2 => true,
                    _ => false,
                };
                if interlock && bus.cop2_busy() {
                    return Err(Exc::Stall);
                }
                match i.op {
                    Qmfc2 => {
                        let v = bus.qmfc2(rd as u32);
                        self.r.set_gpr128(rt, v);
                    }
                    Cfc2 => {
                        let v = bus.cfc2(rd as u32);
                        self.r.set_gpr32(rt, v);
                    }
                    Qmtc2 => bus.qmtc2(rd as u32, self.r.gpr[rt]),
                    Ctc2 => bus.ctc2(rd as u32, t32),
                    Bc2f | Bc2t | Bc2fl | Bc2tl => {
                        let c = bus.bc2() == matches!(i.op, Bc2t | Bc2tl);
                        self.branch(c, btarget, matches!(i.op, Bc2fl | Bc2tl), cur, was_delay);
                    }
                    Lqc2 => {
                        let v = self.vload::<B, 16>(bus, va & !15)?;
                        bus.qmtc2(rt as u32, u128::from_le_bytes(v));
                    }
                    Sqc2 => {
                        let v = bus.qmfc2(rt as u32);
                        self.vstore::<B, 16>(bus, va & !15, v.to_le_bytes())?;
                    }
                    _ => return Ok(bus.cop2_op(i.raw).max(1)),
                }
            }

            // ---- MMI parallel operations ----
            _ => return Ok(self.mmi(i)),
        }
        Ok(1)
    }
}
