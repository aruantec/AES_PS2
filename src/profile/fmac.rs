//! Dynamic AVX2 VU JIT work, including speculative attempts that later retry.
use std::{collections::BTreeMap, fmt, sync::Mutex};

#[derive(Default, Clone, Debug)]
struct Counts {
    ops: u64,
    active: u64,
    zero: u64,
    power: u64,
    exact: u64,
    truncated: u64,
    equal: u64,
    same_reg: u64,
    reuse: u64,
    acc_write: u64,
    operand_slow: u64,
    acc_slow: u64,
    exceptions: BTreeMap<u8, (u64, [u32; 2])>,
    memory: u64,
    same_ft: u64,
    same_lane: u64,
    channels: [u64; 4],
}

#[derive(Default, Clone, Debug)]
pub struct Census {
    rows: BTreeMap<(u8, bool, u8, u8), Counts>,
    previous: [u64; 2],
    last_bc: [Option<(u32, u32)>; 2],
}
static DATA: Mutex<Option<Census>> = Mutex::new(None);

pub(super) fn take() -> Census {
    DATA.lock().unwrap().take().unwrap_or_default()
}

#[cfg(target_arch = "x86_64")]
pub(crate) extern "win64" fn record(meta: u32, unit: u32, guard: u32, inputs: &[[u32; 4]; 2]) {
    if !super::COUNTING.load(super::Relaxed) {
        return;
    }
    let mut lock = DATA.lock().unwrap();
    lock.get_or_insert_default()
        .add(meta, unit as u8, guard, inputs);
}

impl Census {
    fn add(&mut self, meta: u32, unit: u8, guard: u32, inputs: &[[u32; 4]; 2]) {
        // Packed by vujit::census: op[0..4], mask[4..8], Swift[8], source[9..12],
        // ACC destination[12], FS[13..18], FT[18..23].
        // Bit 23 marks memory broadcasts, bits 24..26 select the FT lane.
        let op = (meta & 15) as u8;
        let lanes = (meta >> 4) & 15;
        let swift = meta & 256 != 0;
        let src = ((meta >> 9) & 7) as u8;
        let row = self.rows.entry((unit, swift, op, src)).or_default();
        row.ops += 1;
        if op >= 5 {
            return;
        }
        let fs = (meta >> 13) & 31;
        let ft = (meta >> 18) & 31;
        let last = &mut self.last_bc[unit as usize];
        if src == 1 {
            let lane = meta >> 24;
            row.memory += u64::from(meta & (1 << 23) != 0);
            row.channels[lane as usize] += 1;
            row.same_ft += u64::from(last.is_some_and(|(r, _)| r == ft));
            row.same_lane += u64::from(*last == Some((ft, lane)));
            *last = Some((ft, lane));
        } else {
            *last = None;
        }
        let regs = (1u64 << fs)
            | if src == 0 || src == 1 || src == 4 {
                1u64 << ft
            } else {
                0
            };
        row.same_reg += u64::from(regs.count_ones() == 1 && matches!(src, 0 | 1 | 4));
        let prev = &mut self.previous[unit as usize];
        row.reuse += u64::from(*prev & regs != 0);
        *prev = regs;
        row.acc_write += u64::from(meta & 4096 != 0);
        row.active += lanes.count_ones() as u64;
        let mut reasons = 0;
        let mut example = [0; 2];
        for i in 0..4 {
            if lanes & (1 << i) == 0 {
                continue;
            }
            let [x, y] = [inputs[0][i], inputs[1][i]];
            row.equal += u64::from(x == y);
            if !swift && guard & (lanes * 17) != 0 {
                let class = |v: u32| match (v >> 23) & 255 {
                    0 if v << 1 != 0 => 1,
                    1..=79 => 2,
                    176..=254 => 4,
                    255 => 8,
                    _ => 0,
                };
                let bits = class(x) | class(y);
                if bits != 0 && reasons == 0 {
                    example = [x, y];
                }
                reasons |= bits;
            }
            if op < 2 {
                continue;
            }
            let frac = 0x7fffff;
            if x & 0x7f800000 == 0 || y & 0x7f800000 == 0 {
                row.zero += 1;
            } else if x & frac == 0 || y & frac == 0 {
                row.power += 1;
            } else {
                let p = u64::from((x & frac) | 0x800000) * u64::from((y & frac) | 0x800000);
                if p.trailing_zeros() >= 23 + (p >> 47) as u32 {
                    row.exact += 1;
                } else {
                    row.truncated += 1;
                }
            }
        }
        if !swift && guard & (lanes * 17) != 0 {
            if reasons != 0 {
                row.exceptions.entry(reasons).or_insert((0, example)).0 += 1;
                row.operand_slow += 1;
            } else {
                row.acc_slow += 1;
            }
        }
    }
}

impl fmt::Display for Census {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (&(unit, swift, op, src), c) in &self.rows {
            let path = if swift { "swift" } else { "native" };
            let name = [
                "add",
                "sub",
                "mul",
                "madd",
                "msub",
                "mac_read",
                "status_read",
                "rollback",
            ][op as usize];
            let source = ["vector", "broadcast", "i", "q", "cross", "-"][src as usize];
            write!(
                f,
                "vu_fmac unit={unit} path={path} op={name} src={source} count={}",
                c.ops
            )?;
            if op < 5 {
                write!(
                    f,
                    " active={} masked={} equal={} same_reg={} reuse={} acc_write={} slow_input={} slow_acc={}",
                    c.active,
                    4 * c.ops - c.active,
                    c.equal,
                    c.same_reg,
                    c.reuse,
                    c.acc_write,
                    c.operand_slow,
                    c.acc_slow
                )?;
                if op >= 2 {
                    write!(
                        f,
                        " zero={} pow2={} exact={} truncated={}",
                        c.zero, c.power, c.exact, c.truncated
                    )?;
                }
            }
            writeln!(f)?;
            if src == 1 && swift {
                writeln!(
                    f,
                    "vu_broadcast unit={unit} op={name} count={} memory={} same_ft={} same_lane={} x={} y={} z={} w={}",
                    c.ops,
                    c.memory,
                    c.same_ft,
                    c.same_lane,
                    c.channels[0],
                    c.channels[1],
                    c.channels[2],
                    c.channels[3]
                )?;
            }
            for (bits, (count, [x, y])) in &c.exceptions {
                writeln!(
                    f,
                    "vu_reject unit={unit} op={name} src={source} classes={bits} count={count} fs={x:08x} rhs={y:08x}"
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn products_partition_active_lanes_and_ignore_masked_guard_bits() {
        let mut census = Census::default();
        let inputs = [[0, 0x3f800000, 0x3fc00000, 0x3f800001], [0x3fc00000; 4]];
        let mul = 2 | (1 << 13) | (2 << 18);
        census.add(mul | (15 << 4), 1, 0, &inputs);
        census.add(mul | (1 << 4), 1, 0xee, &inputs);
        let row = &census.rows[&(1, false, 2, 0)];
        assert_eq!(
            (row.active, row.zero, row.power, row.exact, row.truncated),
            (5, 2, 1, 1, 1)
        );
        assert_eq!(
            (row.reuse, row.same_reg, row.operand_slow, row.acc_slow),
            (1, 0, 0, 0)
        );
    }
}
