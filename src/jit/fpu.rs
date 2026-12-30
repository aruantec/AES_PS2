//! Consecutive EE floating-point operations share an FPR base, three
//! write-through registers and (on AVX2) one rounding-mode change. A
//! possible block exit always ends the run before its branch can execute.
use super::*;
use aruanps2_vu::MathBackend;
use dynasmrt::DynamicLabel;

type Asm = VecAssembler<X64Relocation>;
const ACC_REG: u8 = 32;

#[derive(Default)]
pub(super) struct Fpu {
    open: bool,
    mxcsr_saved: bool,
    // XMM3..5. XMM0..2 are available for inputs and the result.
    held: [Option<u8>; 3],
    escapes: Vec<Escape>,
}

struct Escape {
    entry: DynamicLabel,
    resume: DynamicLabel,
    raw: u32,
    // What the next instruction expects after the helper has run.
    reload: Option<[Option<u8>; 3]>,
}

fn converts(i: &Inst) -> bool { matches!(i.op, Op::CvtWS | Op::CvtSW) }

fn fast(i: &Inst, avx2: bool) -> bool {
    use Op::*;
    matches!(i.op, AddS | SubS | MulS | AddaS | SubaS | MulaS | MaddS | MsubS | MaddaS | MsubaS)
        || avx2 && converts(i)
}

fn output(i: &Inst) -> u8 {
    if matches!(i.raw & 63, 24..=26 | 30 | 31) { ACC_REG } else { i.sa }
}

fn uses_acc(i: &Inst) -> bool { matches!(i.raw & 63, 28..=31) }

fn next_use(ops: &[Inst], reg: u8, avx2: bool) -> usize {
    for (n, i) in ops.iter().take_while(|i| fast(i, avx2)).enumerate() {
        if i.rd == reg || (!converts(i) && i.rt == reg) || (reg == ACC_REG && uses_acc(i)) { return n; }
        if output(i) == reg { break; }
    }
    usize::MAX
}

// MAX and MIN order raw sign-magnitude encodings, including signed zeros.
// Signed integer order is reversed only if the signed maximum is negative.
fn extrema(a: &mut Asm, i: &Inst) {
    dynasm!(a; vmovd xmm0,DWORD [rcx+FPR+4*i.rd as i32]
        ; vmovd xmm1,DWORD [rcx+FPR+4*i.rt as i32]
        ; vpmaxsd xmm2,xmm0,xmm1; vpminsd xmm1,xmm0,xmm1);
    if i.op == Op::MaxS { dynasm!(a; vblendvps xmm0,xmm2,xmm1,xmm2); }
    else { dynasm!(a; vblendvps xmm0,xmm1,xmm2,xmm2); }
    dynasm!(a; vmovd DWORD [rcx+FPR+4*i.sa as i32],xmm0);
}

// C.cond.S folds exponent zero to zero, unlike MIN and MAX. Make two
// signed keys together without treating exponent 255 as a host NaN.
fn compare(a: &mut Asm, i: &Inst) {
    let bit = aruanps2_ee::fcr::C;
    if i.op == Op::CF {
        dynasm!(a; and DWORD [rcx+FCR],!bit as i32);
        return;
    }
    dynasm!(a; vmovd xmm0,DWORD [rcx+FPR+4*i.rd as i32]
        ; vpinsrd xmm0,xmm0,DWORD [rcx+FPR+4*i.rt as i32],1
        ; vpslld xmm1,xmm0,1; vpsrld xmm2,xmm1,24; vpsrld xmm1,xmm1,1
        ; vpsignd xmm1,xmm1,xmm2; vpsignd xmm1,xmm1,xmm0
        ; vmovd eax,xmm1; vpextrd r11d,xmm1,1; cmp eax,r11d);
    match i.op {
        Op::CEq => dynasm!(a; sete al),
        Op::CLt => dynasm!(a; setl al),
        Op::CLe => dynasm!(a; setle al),
        _ => unreachable!(),
    }
    dynasm!(a; movzx eax,al; shl eax,bit.trailing_zeros() as i8
        ; mov r11d,[rcx+FCR]; and r11d,!bit as i32; or eax,r11d; mov [rcx+FCR],eax);
}

// Five pushes align the Win64 call and leave the branch target, pointers
// and budget intact. The optional 16-byte MXCSR frame stays in place.
fn exact(a: &mut Asm, word: u32) {
    let addr = scalar as *const () as i64;
    dynasm!(a; push rcx; push rdx; push r8; push r9; push r10; sub rsp,32
        ; lea rdx,[rcx+ACC]; lea r8,[rcx+FCR]; lea rcx,[rcx+FPR]
        ; mov r9d,word as i32; mov rax,QWORD addr; call rax
        ; add rsp,32; pop r10; pop r9; pop r8; pop rdx; pop rcx);
}

impl Fpu {
    // Either signed zero or a normal with exponent 80..175. Doubling
    // discards the sign and leaves one contiguous unsigned interval.
    // The host can then truncate both steps without overflow or underflow.
    fn input(&self, a: &mut Asm, reg: u8, slot: u8, slow: DynamicLabel) {
        if let Some(j) = self.held.iter().position(|&v| v == Some(reg)) {
            let host = 3 + j as u8;
            dynasm!(a; vmovaps Rx(slot),Rx(host); vmovd eax,Rx(host));
        } else {
            if reg == ACC_REG {
                dynasm!(a; mov eax,[rcx+ACC]);
            } else {
                dynasm!(a; mov eax,[r11+4*reg as i32]);
            }
            dynasm!(a; vmovd Rx(slot),eax);
        }
        dynasm!(a; add eax,eax; jz >valid
            ; sub eax,80<<24; cmp eax,96<<24; jae =>slow; valid:);
    }

    fn calculate(&self, a: &mut Asm, i: &Inst, avx2: bool) -> Option<DynamicLabel> {
        if converts(i) {
            dynasm!(a; vmovd xmm0,DWORD [r11+4*i.rd as i32]);
            if i.op == Op::CvtSW {
                dynasm!(a; vcvtdq2ps xmm0,xmm0);
            } else {
                // VCVTTPS2DQ returns INT_MIN for either overflow. Flip
                // that to INT_MAX only for raw positive values >= 2^31.
                dynasm!(a; mov eax,0x4effffff; vmovd xmm1,eax; vpcmpgtd xmm1,xmm0,xmm1
                    ; vcvttps2dq xmm0,xmm0; vpxor xmm0,xmm0,xmm1);
            }
            return None;
        }
        let entry = a.new_dynamic_label();
        #[cfg(feature = "ee-products")]
        if matches!(i.raw & 63, 2 | 26 | 28..=31) {
            // Capture write-through inputs before any destination aliases them.
            // Preserve the live Win64 volatile registers and recreate the FPR base.
            let addr = crate::profile::products::record as *const () as i64;
            dynasm!(a; push rcx; push rdx; push r8; push r9; push r10; sub rsp,80
                ; vmovups [rsp+32],xmm3; vmovups [rsp+48],xmm4; vmovups [rsp+64],xmm5
                ; mov r8d,[rcx+ACC]; mov edx,[r11+4*i.rt as i32]; mov ecx,[r11+4*i.rd as i32]
                ; mov r9d,i.raw as i32; mov rax,QWORD addr; call rax
                ; vmovups xmm3,[rsp+32]; vmovups xmm4,[rsp+48]; vmovups xmm5,[rsp+64]
                ; add rsp,80; pop r10; pop r9; pop r8; pop rdx; pop rcx; lea r11,[rcx+FPR]);
        }
        self.input(a, i.rd, 0, entry);
        let wide = avx2 && !self.mxcsr_saved;
        if i.rd == i.rt {
            if !wide { dynasm!(a; vmovaps xmm1,xmm0); }
        } else {
            self.input(a, i.rt, 1, entry);
        }
        // input leaves FT doubled in eax with only the exponent adjusted.
        // Its fraction is all ones iff adding two clears the low 24 bits.
        // Only then can an exact-power FS lose the final product bit.
        // Squaring cannot satisfy both conditions.
        let op = i.raw & 63;
        if i.rd != i.rt && matches!(op, 2 | 26 | 28..=31) {
            dynasm!(a; add eax,2; test eax,0x00ffffff; jnz >ordinary_product
                ; vmovd eax,xmm0; test eax,0x007fffff; jnz >ordinary_product
                ; test eax,0x7f800000; jnz =>entry; ordinary_product:);
        }
        if uses_acc(i) { self.input(a, ACC_REG, 2, entry); }
        if avx2 {
            match op {
                0 | 24 => dynasm!(a; vaddss xmm0,xmm0,xmm1),
                1 | 25 => dynasm!(a; vsubss xmm0,xmm0,xmm1),
                2 | 26 if wide => {
                    // Two 24-bit significands multiply exactly in binary64. The input
                    // guards keep nonzero results normal in binary32. Clearing 53 - 24
                    // low bits makes the final conversion exact in every rounding mode.
                    dynasm!(a; vcvtss2sd xmm0,xmm0,xmm0);
                    if i.rd == i.rt {
                        dynasm!(a; vmulsd xmm0,xmm0,xmm0);
                    } else {
                        dynasm!(a; vcvtss2sd xmm1,xmm1,xmm1; vmulsd xmm0,xmm0,xmm1);
                    }
                    dynasm!(a; vpsrlq xmm0,xmm0,29; vpsllq xmm0,xmm0,29; vcvtsd2ss xmm0,xmm0,xmm0);
                }
                _ => dynasm!(a; vmulss xmm0,xmm0,xmm1),
            }
            if uses_acc(i) {
                if op & 1 == 0 { dynasm!(a; vaddss xmm0,xmm2,xmm0); }
                else { dynasm!(a; vsubss xmm0,xmm2,xmm0); }
            }
        } else {
            let opcode = match op { 0 | 24 => 0x58, 1 | 25 => 0x5c, _ => 0x59 };
            a.extend([0x62u8, 0xf1, 0x7e, 0x78, opcode, 0xc1]); // {rz-sae}
            if uses_acc(i) {
                a.extend([0x62u8, 0xf1, 0x6e, 0x78, if op & 1 == 0 { 0x58 } else { 0x5c }, 0xc0]);
            }
        }

        Some(entry)
    }

    pub(super) fn emit(&mut self, a: &mut Asm, ops: &[Inst], exit_after: bool) {
        let i = &ops[0];
        let backend = MathBackend::host();
        let avx2 = backend == MathBackend::Avx2;
        if backend == MathBackend::Scalar || !fast(i, avx2) {
            debug_assert!(!self.open);
            match i.op {
                Op::MaxS | Op::MinS if avx2 => extrema(a, i),
                Op::CF | Op::CEq | Op::CLt | Op::CLe if avx2 => compare(a, i),
                _ => exact(a, i.raw),
            }
            return;
        }

        if !self.open {
            dynasm!(a; lea r11,[rcx+FPR]);
        }
        let continues = !exit_after && ops.get(1).is_some_and(|next| fast(next, avx2));
        // Isolated products avoid an MXCSR round trip. Squares also need
        // just one widening conversion. Once a run has switched to RZ,
        // keep using the cheaper single-precision instructions.
        let isolated = !self.open && !continues;
        let wide_product = matches!(i.op, Op::MulS | Op::MulaS) && (isolated || i.rd == i.rt);
        if avx2 && !self.mxcsr_saved && !wide_product {
            dynasm!(a; sub rsp,16; vstmxcsr [rsp]; mov eax,[rsp]
                ; or eax,0x7f80; mov [rsp+4],eax; vldmxcsr [rsp+4]);
            self.mxcsr_saved = true;
        }
        let slow = self.calculate(a, i, avx2);
        let dst = output(i);
        if dst == ACC_REG { dynasm!(a; vmovd DWORD [rcx+ACC],xmm0); }
        else { dynasm!(a; vmovd DWORD [r11+4*dst as i32],xmm0); }

        self.open = continues;
        if self.open {
            for reg in &mut self.held {
                if *reg == Some(dst) { *reg = None; }
            }
            let future = |reg| next_use(&ops[1..], reg, avx2);
            if future(dst) != usize::MAX {
                let j = (0..3).max_by_key(|&j| self.held[j].map_or(usize::MAX, future)).unwrap();
                self.held[j] = Some(dst);
                dynasm!(a; vmovaps Rx(3+j as u8),xmm0);
            }
        } else {
            self.held.fill(None);
        }
        // Conversions leave O/U untouched. Of successive arithmetic
        // operations only the last one's O/U are visible. Its escape
        // updates the sticky bits itself and skips this clear.
        if !converts(i) && (!self.open || converts(&ops[1])) {
            let clear = !(aruanps2_ee::fcr::O | aruanps2_ee::fcr::U) as i32;
            dynasm!(a; and DWORD [rcx+FCR],clear);
        }
        if let Some(entry) = slow {
            let resume = a.new_dynamic_label();
            dynasm!(a; =>resume);
            self.escapes.push(Escape { entry, resume, raw: i.raw, reload: self.open.then_some(self.held) });
        }
        if !self.open && self.mxcsr_saved {
            dynasm!(a; vldmxcsr [rsp]; add rsp,16);
            self.mxcsr_saved = false;
        }
    }

    // Keep helper calls and their reloads off the straight-line fast path.
    pub(super) fn finish(self, a: &mut Asm) {
        debug_assert!(!self.open);
        for Escape { entry, resume, raw, reload } in self.escapes {
            dynasm!(a; =>entry);
            // The scalar model uses only integer arithmetic. It preserves
            // the MXCSR controls by the Win64 ABI, so even adjacent
            // exceptions share the run's single restore at the end.
            exact(a, raw);
            if let Some(regs) = reload {
                dynasm!(a; lea r11,[rcx+FPR]);
                for (j, reg) in regs.into_iter().enumerate() {
                    let host = 3 + j as u8;
                    match reg {
                        Some(ACC_REG) => dynasm!(a; vmovd Rx(host),DWORD [rcx+ACC]),
                        Some(r) => dynasm!(a; vmovd Rx(host),DWORD [r11+4*r as i32]),
                        None => {}
                    }
                }
            }
            dynasm!(a; jmp =>resume);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fp(op: u32, d: u32, s: u32, t: u32) -> u32 {
        0x4600_0000 | t << 16 | s << 11 | d << 6 | op
    }

    fn compare_block(cpu: &mut Ee, call: Code, words: &[u32]) {
        let (mut fpr, mut acc, mut flags) = (cpu.fpr, cpu.acc, cpu.fcr31);
        for &raw in words.iter().filter(|&&w| w >> 26 == 17) {
            unsafe { scalar(fpr.as_mut_ptr(), &mut acc, &mut flags, raw); }
        }
        crate::code::check_mxcsr(|| unsafe {
            call(cpu.gpr.as_mut_ptr(), 0, std::ptr::null(), 1, std::ptr::null_mut(), 0)
        });
        assert_eq!((cpu.fpr, cpu.acc, cpu.fcr31), (fpr, acc, flags));
    }

    #[test]
    fn comparisons_extrema_and_conversions_match_raw_ee_order_and_saturation() {
        let values = [
            0, 1, 0x007f_ffff, 0x0080_0000, 0x0100_0003, 0x3f80_0101, 0x4eff_ffff,
            0x4f00_0000, 0x7f80_0000, 0x7fff_ffff, 0x8000_0000, 0x807f_ffff,
            0x8080_0000, 0xc020_0123, 0xceff_ffff, 0xcf00_0000, 0xff80_0001, 0xffff_ffff,
        ];
        let mut cpu = Ee::new();
        for cond in [48, 50, 52, 54] {
            let words = [
                fp(40, 3, 1, 2), fp(41, 4, 1, 2), fp(cond, 0, 1, 2),
                fp(2, 5, 1, 2), fp(36, 6, 1, 0), 0x4680_0820 | 7 << 6,
                fp(2, 8, 5, 7), fp(36, 8, 8, 0),
            ];
            let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
            let mut arena = Arena::default();
            let block = compile_path(&mut arena, 0x8000_4000, [0x4000; 2], &bytes, Target::Prefix, None).unwrap();
            assert_eq!(block.words.len(), bytes.len());
            let code = arena.address(block.code.as_ref().unwrap()).unwrap();
            let call: Code = unsafe { std::mem::transmute(code) };
            for a in values {
                for b in values {
                    cpu.fpr[1] = a;
                    cpu.fpr[2] = b;
                    cpu.fcr31 = aruanps2_ee::fcr::C | aruanps2_ee::fcr::U;
                    compare_block(&mut cpu, call, &words);
                }
            }
        }
    }

    #[test]
    fn runs_keep_sticky_exceptions_and_restore_the_host_mode() {
        // Reuse the ACC and three different results across helper calls.
        // The final multiply is also the delay slot of a linked branch.
        let words = [
            fp(2, 3, 1, 2), fp(0, 4, 1, 1), fp(26, 0, 3, 2),
            fp(30, 0, 5, 6), fp(29, 3, 3, 4), fp(1, 4, 4, 3),
            fp(28, 7, 4, 1), 0x1109_0005, fp(2, 8, 9, 10),
            0x240b_0001, 0x240c_0002,
        ];
        let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let mut arena = Arena::default();
        let block = compile_path(&mut arena, 0x8000_4000, [0x4000; 2], &bytes, Target::Prefix, None).unwrap();
        assert!(block.linked);
        assert_eq!(block.words.len(), bytes.len());
        let code = arena.address(block.code.as_ref().unwrap()).unwrap();
        // SAFETY: this register-only block has no memory accesses or timed
        // inputs. The executable allocation stays alive throughout the test.
        let call: Code = unsafe { std::mem::transmute(code) };
        let inputs = [0x3f80_0123, 0xbf80_3456, 0x8000_0000, 0x0080_0000, 0x7fff_ffff];
        for &first in &inputs {
            for &middle in &inputs {
                for &last in &inputs {
                    for taken in [false, true] {
                        let mut cpu = Ee::new();
                        cpu.gpr[8] = taken as u128;
                        cpu.gpr[9] = 1;
                        cpu.fpr[1] = first;
                        cpu.fpr[2] = 0x3f80_0101;
                        cpu.fpr[5] = middle;
                        cpu.fpr[6] = middle;
                        cpu.fpr[9] = last;
                        cpu.fpr[10] = last;
                        cpu.fcr31 = aruanps2_ee::fcr::C | aruanps2_ee::fcr::O | aruanps2_ee::fcr::U;
                        compare_block(&mut cpu, call, &words);
                        assert_eq!((cpu.gpr[11], cpu.gpr[12]), if taken { (0, 0) } else { (1, 2) }, "first {first:08x} middle {middle:08x} last {last:08x} taken {taken}");
                    }
                }
            }
        }
    }

    #[test]
    fn product_guard_matches_scalar_at_fraction_boundaries() {
        let words = [
            fp(2, 3, 1, 2), fp(26, 0, 1, 2), fp(28, 4, 1, 2),
            fp(29, 5, 1, 2), fp(2, 6, 2, 2),
        ];
        let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let mut arena = Arena::default();
        let block = compile_path(&mut arena, 0x8000_4000, [0x4000; 2], &bytes, Target::Prefix, None).unwrap();
        assert_eq!(block.words.len(), bytes.len());
        let code = arena.address(block.code.as_ref().unwrap()).unwrap();
        // SAFETY: register-only code, with the arena alive throughout.
        let call: Code = unsafe { std::mem::transmute(code) };
        let mut cpu = Ee::new();
        for fs in [0, 0x8000_0000, 0x3f80_0000, 0xc000_0000, 0x3f80_0001] {
            for ft in [0, 0x3fff_fffe, 0x3fff_ffff, 0xbfff_ffff, 0x4000_0000] {
                cpu.fpr[1] = fs;
                cpu.fpr[2] = ft;
                compare_block(&mut cpu, call, &words);
            }
        }
    }

    #[test]
    fn multiply_runs_match_scalar_with_host_rounding_up() {
        for words in [
            &[fp(2, 1, 1, 2)][..],
            &[fp(26, 0, 1, 2)],
            &[fp(2, 3, 1, 1), fp(2, 1, 1, 2), fp(26, 0, 2, 2)],
        ] {
            let bytes: Vec<_> = words.iter().copied().flat_map(u32::to_le_bytes).collect();
            let mut arena = Arena::default();
            let block = compile_path(&mut arena, 0x8000_4000, [0x4000; 2], &bytes, Target::Prefix, None).unwrap();
            assert_eq!(block.words.len(), bytes.len());
            let code = arena.address(block.code.as_ref().unwrap()).unwrap();
            // SAFETY: register-only block, with the arena alive throughout.
            let call: Code = unsafe { std::mem::transmute(code) };
            let mut cpu = Ee::new();
            let cases = [
                0, 0x8000_0000, 1, 0x27ff_ffff, 0x2800_0000, 0x57ff_ffff, 0x5800_0000,
                0x3f80_0000, 0x3fff_ffff, 0x4161_a1d5, 0x4a18_0000, 0x31e5_109e,
                0x457d_e000, 0x4049_0fd8, 0xb49b_b977, 0xffff_ffff,
            ];
            for a in cases {
                for b in cases {
                    cpu.fpr[1] = a;
                    cpu.fpr[2] = b;
                    compare_block(&mut cpu, call, words);
                }
            }
        }
    }
}
