//! Which processor cores the busy threads use.
//!
//! The machine, VU1's pipe and the drawing side of the GS are threads that
//! each fill most of a core. Two hardware threads of a core share it: with
//! two of ours on the same one, both run at little more than half the speed.
//! Where the system puts threads that sleep and wake thousands of times a
//! second is chance, and it leaves them there: one start of a game in two was
//! 60 % slower than the next. So a busy thread asks for the first hardware
//! thread of each core only. Which core, and when to move, is still up to the
//! system.
//!
//! This is about the speed of the host. Emulated state never depends on it.

/// A hardware thread, as the system describes it.
#[derive(Clone, Copy, Debug)]
struct Unit {
    id: u32,
    group: u16,
    core: u8,
    /// Higher: a faster kind of core.
    class: u8,
    /// Reserved for another program.
    taken: bool,
}

/// The units for busy threads. Nothing: any of them will do, or too little
/// is known.
fn pick(units: &[Unit]) -> Vec<u32> {
    // Core numbers repeat in every group of 64 processors.
    if units.iter().any(|u| u.group != units[0].group) { return Vec::new(); }
    let firsts = |class: u8| {
        let mut out: Vec<Unit> = Vec::new();
        for u in units.iter().filter(|u| !u.taken && u.class >= class) {
            if out.iter().all(|o| o.core != u.core) { out.push(*u); }
        }
        out
    };
    // Fast cores, if there are enough of them for all busy threads and what
    // the program does beside them.
    let mut some = firsts(units.iter().map(|u| u.class).max().unwrap_or(0));
    if some.len() < 4 { some = firsts(0); }
    if some.len() < 4 || some.len() == units.len() { return Vec::new(); }
    some.iter().map(|u| u.id).collect()
}

/// To be called once on a thread that is busy most of the time. The core does
/// so on its own ones, a frontend on the one that runs the machine.
/// `ARUANPS2_ANY_CORE=1` switches it off.
pub fn busy_thread() {
    #[cfg(windows)]
    {
        static UNITS: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
        let units = UNITS.get_or_init(|| {
            if std::env::var_os("ARUANPS2_ANY_CORE").is_some() { return Vec::new(); }
            pick(&host::units())
        });
        host::prefer(units);
    }
}

#[cfg(windows)]
mod host {
    use super::Unit;
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetSystemCpuSetInformation(out: *mut c_void, bytes: u32, used: *mut u32, process: isize, flags: u32) -> i32;
        fn SetThreadSelectedCpuSets(thread: isize, ids: *const u32, count: u32) -> i32;
        fn GetCurrentThread() -> isize;
        fn GetCurrentProcess() -> isize;
    }

    /// All hardware threads (SYSTEM_CPU_SET_INFORMATION, records that tell
    /// their own size).
    pub(super) fn units() -> Vec<Unit> {
        let mut bytes = 0;
        // SAFETY: asks for the size only.
        unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
        let mut data = vec![0u64; (bytes as usize).div_ceil(8)];
        // SAFETY: the buffer has room for that many bytes.
        if bytes == 0 || unsafe { GetSystemCpuSetInformation(data.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) } == 0 {
            return Vec::new();
        }
        let data: Vec<u8> = data.iter().flat_map(|w| w.to_le_bytes()).take(bytes as usize).collect();
        read(&data)
    }

    pub(super) fn read(mut data: &[u8]) -> Vec<Unit> {
        let mut out = Vec::new();
        while data.len() >= 8 {
            let word = |at: usize| u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]);
            let size = word(0) as usize;
            if size < 8 || size > data.len() { break; }
            // Type 0 is the only one there is.
            if word(4) == 0 && size >= 20 {
                // Set aside (bit 1), and not for us (bit 2).
                let taken = data[19] & 6 == 2;
                out.push(Unit { id: word(8), group: u16::from_le_bytes([data[12], data[13]]), core: data[15], class: data[18], taken });
            }
            data = &data[size..];
        }
        out
    }

    pub(super) fn prefer(units: &[u32]) {
        if units.is_empty() { return; }
        // SAFETY: a list of that length, for the calling thread.
        unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), units.as_ptr(), units.len() as u32); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(id: u32, core: u8, class: u8) -> Unit { Unit { id, group: 0, core, class, taken: false } }

    #[test]
    fn busy_threads_get_a_core_of_their_own() {
        // Eight cores of two threads each.
        let eight: Vec<Unit> = (0..16).map(|i| unit(0x100 + i, (i & !1) as u8, 0)).collect();
        assert_eq!(pick(&eight), [0x100, 0x102, 0x104, 0x106, 0x108, 0x10a, 0x10c, 0x10e]);
        // One of them set aside for another program: its second one will do.
        let mut other = eight.clone();
        other[2].taken = true;
        assert_eq!(pick(&other)[1], 0x103);
        // One thread each: nothing to choose from.
        assert!(pick(&eight.iter().copied().step_by(2).collect::<Vec<_>>()).is_empty());
        // Too few, more than one group, nothing known.
        assert!(pick(&eight[..6]).is_empty());
        other[15].group = 1;
        assert!(pick(&other).is_empty() && pick(&[]).is_empty());
        // Six fast cores and eight slow ones; two fast ones are not enough.
        let mixed = |fast: u32| (0..2 * fast).map(|i| unit(i, (i & !1) as u8, 1)).chain((0..8).map(|i| unit(64 + i, 64 + i as u8, 0))).collect::<Vec<_>>();
        assert_eq!(pick(&mixed(6)), [0, 2, 4, 6, 8, 10]);
        assert_eq!(pick(&mixed(2)), [0, 2, 64, 65, 66, 67, 68, 69, 70, 71]);
    }

    #[cfg(windows)]
    #[test]
    fn the_system_describes_its_hardware_threads() {
        let mut one = vec![0u8; 32];
        one[0] = 32;
        (one[8], one[12], one[14], one[15], one[18], one[19]) = (7, 1, 3, 2, 1, 2);
        let mut two = one.clone();
        (two[8], two[19]) = (8, 6);
        // An unknown kind, longer; and one cut off.
        let mut data = one.clone();
        data.extend([40, 0, 0, 0, 9, 0, 0, 0].into_iter().chain([0; 32]));
        data.extend(&two);
        data.extend(&one[..12]);
        let got: Vec<_> = host::read(&data).iter().map(|u| (u.id, u.group, u.core, u.class, u.taken)).collect();
        assert_eq!(got, [(7, 1, 2, 1, true), (8, 1, 2, 1, false)]);
        // This computer: as many as the program may use, or more.
        let here = host::units();
        assert!(here.len() >= std::thread::available_parallelism().map_or(1, |n| n.get()), "{here:?}");
        // Work goes on wherever it is put.
        std::thread::spawn(|| { busy_thread(); assert_eq!((0..1000u64).sum::<u64>(), 499_500); }).join().unwrap();
    }
}
