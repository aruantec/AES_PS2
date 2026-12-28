//! Dynamic operand census on the EE execution thread.
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt;

type Case = (&'static str, &'static str, &'static str);

#[derive(Clone, Debug, Default)]
pub struct Products(BTreeMap<Case, (u64, [u32; 3])>);

thread_local! {
    static COUNTS: RefCell<Products> = RefCell::new(Products::default());
}

pub(super) fn take() -> Products {
    COUNTS.take()
}

fn classify(fs: u32, ft: u32, acc: u32, uses_acc: bool) -> &'static str {
    const FRAC: u32 = 0x7fffff;
    let outside = |x: u32| x << 1 != 0 && !(80..=175).contains(&((x >> 23) & 255));
    if outside(fs) || outside(ft) {
        return "slow_operand";
    }
    let a = fs & FRAC;
    let b = ft & FRAC;
    if a == 0 && fs << 1 != 0 && b == FRAC {
        return "slow_guard";
    }
    if uses_acc && outside(acc) {
        return "slow_acc";
    }
    if fs << 1 == 0 || ft << 1 == 0 {
        return "zero";
    }
    match (a == 0, b == 0) {
        (true, true) => "both_pow2",
        (true, false) => "fs_pow2",
        (false, true) => "ft_pow2",
        _ => {
            // Normalization discards 23 bits, or 24 for a product >= 2.
            let p = u64::from(a | (1 << 23)) * u64::from(b | (1 << 23));
            if p.trailing_zeros() >= 23 + (p >> 47) as u32 {
                "exact"
            } else {
                "truncated"
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) extern "win64" fn record(fs: u32, ft: u32, acc: u32, word: u32) {
    if !super::COUNTING.load(super::Relaxed) {
        return;
    }
    let op = match word & 63 {
        2 => "mul",
        26 => "mula",
        28 => "madd",
        29 => "msub",
        30 => "madda",
        31 => "msuba",
        _ => return,
    };
    let sources = if (word >> 11 ^ word >> 16) & 31 == 0 {
        "square"
    } else if fs == ft {
        "equal"
    } else {
        "distinct"
    };
    let uses_acc = word & 63 >= 28;
    let key = (op, sources, classify(fs, ft, acc, uses_acc));
    COUNTS.with_borrow_mut(|counts| {
        counts
            .0
            .entry(key)
            .or_insert((0, [fs, ft, if uses_acc { acc } else { 0 }]))
            .0 += 1;
    });
}

impl fmt::Display for Products {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for ((op, sources, case), (count, [fs, ft, acc])) in &self.0 {
            writeln!(
                f,
                "ee_product op={op} sources={sources} case={case} count={count} fs={fs:08x} ft={ft:08x} acc={acc:08x}"
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn product_categories_follow_jit_guard_order() {
        let one = 0x3f80_0000;
        let half_more = 0x3fc0_0000;
        assert_eq!(classify(one, 0x3fff_ffff, 1, true), "slow_guard");
        assert_eq!(classify(0x3fff_ffff, one, 1, false), "ft_pow2");
        assert_eq!(classify(one, one, 1, true), "slow_acc");
        assert_eq!(classify(1, one, 0, false), "slow_operand");
        assert_eq!(classify(0x8000_0000, one, 0, false), "zero");
        assert_eq!(classify(half_more, half_more, 0, false), "exact");
        assert_eq!(classify(one + 1, one + 1, 0, false), "truncated");
    }
}
