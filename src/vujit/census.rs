//! Opt-in AVX2 probes. Read live host operands, including uncommitted Swift values.
use super::{encode::Rm, *};
use aruanps2_vu::{
    Lower, Upper,
    decode::{Fmac, Src},
};
use std::mem::offset_of;

pub(super) fn flags(a: &mut Assembler, lo: Lower, swift: bool) {
    match lo {
        Lower::Fm { it, .. } if it != 0 => event(a, 5, swift),
        Lower::Fs { it, .. } if it != 0 => event(a, 6, swift),
        _ => {}
    }
}
pub(super) fn event(a: &mut Assembler, op: i32, swift: bool) {
    emit(a, op | (5 << 9), swift, 0, Rm::R(0));
}

pub(super) fn arithmetic(a: &mut Assembler, up: Upper, swift: bool, x: u8, y: Rm) {
    let (op, mask, src, acc, fs, ft) = match up {
        Upper::Arith {
            op,
            src,
            acc,
            dest,
            fs,
            ft,
            ..
        } => {
            let src = match src {
                Src::Ft => 0,
                Src::Bc(_) => 1,
                Src::I => 2,
                Src::Q => 3,
            };
            (op, dest.reverse_bits() >> 4, src, acc, fs, ft)
        }
        Upper::Opmula { fs, ft } => (Fmac::Mul, 7, 4, true, fs, ft),
        Upper::Opmsub { fs, ft, .. } => (Fmac::Msub, 7, 4, false, fs, ft),
        _ => unreachable!(),
    };
    let op = match op {
        Fmac::Add => 0,
        Fmac::Sub => 1,
        Fmac::Mul => 2,
        Fmac::Madd => 3,
        Fmac::Msub => 4,
        _ => return,
    };
    let meta = op
        | ((matches!(y, Rm::B { .. }) as i32) << 23)
        | (match up {
            Upper::Arith {
                src: Src::Bc(c), ..
            } => (c as i32) << 24,
            _ => 0,
        })
        | ((mask as i32) << 4)
        | (src << 9)
        | ((acc as i32) << 12)
        | ((fs as i32) << 13)
        | ((ft as i32) << 18);
    emit(a, meta, swift, x, y);
}

fn emit(a: &mut Assembler, meta: i32, swift: bool, x: u8, y: Rm) {
    if !native::avx2() {
        return;
    }
    let addr = crate::profile::fmac::record as *const () as i64;
    let meta = meta | ((swift as i32) << 8);
    // Preserve the caller's live volatile registers, including the native
    // guard in EAX. The frame has Win64 shadow space and two operand slots.
    const FRAME: i32 = 8 * 8 + 160;
    dynasm!(a; pushfq; push rax; push rcx; push rdx; push r8; push r9; push r10; push r11
        ; sub rsp,160);
    for i in 0..6u8 {
        dynasm!(a; vmovdqu [rsp+32+16*i as i32],Rx(i));
    }
    dynasm!(a; vmovdqu [rsp+128],Rx(x));
    match y {
        Rm::R(r) => dynasm!(a; vmovdqu [rsp+144],Rx(r)),
        Rm::B { base, disp } => {
            let disp = disp + if base == 4 { FRAME } else { 0 };
            dynasm!(a; vbroadcastss xmm0,[Rq(base)+disp]; vmovdqu [rsp+144],xmm0);
        }
        Rm::M { .. } => unreachable!(),
    }
    dynasm!(a; mov ecx,meta; movzx edx,BYTE [rbx+offset_of!(Vu,unit) as i32]
        ; mov r8d,eax; lea r9,[rsp+128]; mov rax,QWORD addr; call rax);
    for i in 0..6u8 {
        dynasm!(a; vmovdqu Rx(i),[rsp+32+16*i as i32]);
    }
    dynasm!(a; add rsp,160; pop r11; pop r10; pop r9; pop r8; pop rdx; pop rcx; pop rax; popfq);
}
