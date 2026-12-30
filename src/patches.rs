//! Patches: small changes to a game that anyone can write, for cheats or
//! for more pictures per second. A patch file is plain text:
//!
//! ```text
//! # Everything after a # is a comment.
//! game = SLUS-20138
//!
//! [60 FPS]
//! about = Draws 60 pictures per second instead of 30.
//! enabled = yes
//! 1011FC: 24030001 -> 24030000
//!
//! [Infinite something]
//! 3A1234: 05
//! ```
//!
//! `address: value` writes the value at every V-BLANK while the patch is on.
//! `address: old -> new` replaces something, once, and puts the old value
//! back when the patch is switched off. All replacements of one patch belong
//! together: unless every one of them finds its old or its new value, the
//! whole patch leaves the game alone. So a patch for another version of a
//! game does no harm, and `old -> old` is a way to check a place.
//!
//! Numbers are hexadecimal, the way a memory viewer shows them: two, four or
//! eight digits write one, two or four bytes. A value with a decimal point
//! is a 32-bit float. Addresses are places in the 32 MB of main memory.
//!
//! `console = 4` lets the emulated console compute up to four times as fast (2
//! to 8), for games that slow down on a real one. It needs no address. The
//! picture rate, the sound and the clocks a game measures time with stay. A
//! front end can use less of it (`Ps2::limit_console_speed`).
//!
//! Whether a patch is on is not machine state: it takes effect at the next
//! V-BLANK, also after a savestate that was made with another choice.
use crate::bus::{EeRam, RAM_MASK};

/// Patches the core brings along, in the same format. Each one is documented
/// in AGENTS.md ("Owner-approved per-game exceptions").
const BUILT_IN: [(&str, &str); 2] = [
    ("Rayman 2 - Revolution (USA)", include_str!("patches/SLUS-20138.txt")),
    ("Shadow of the Colossus (USA)", include_str!("patches/SCUS-97472.txt")),
];

/// Offered for every game whose own patches leave the console's speed alone.
const EVERY_GAME: &str = "[Faster console]
about = For games that slow down on a real console: this one computes four times as fast. Not every game copes with it.
console = 4
";

/// Those patches as files, name (without an extension) and text, for front
/// ends that keep them in the user's folder. A file there counts instead of
/// the one in here, so a corrected patch also has to replace unchanged copies.
pub fn built_in() -> impl Iterator<Item = (&'static str, &'static str)> {
    BUILT_IN.into_iter()
}

/// The name of patches that front ends offer as an option of their own.
pub const SIXTY: &str = "60 FPS";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Value {
    bits: u32,
    /// 1, 2 or 4.
    bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Line {
    at: usize,
    old: Option<Value>,
    new: Value,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Patch {
    pub name: String,
    pub about: String,
    /// On unless the user decides otherwise.
    pub default: bool,
    pub enabled: bool,
    /// How many times faster than a real one the console computes, 1 to 8.
    pub console: u32,
    lines: Vec<Line>,
}

/// A patch file: the games it is for, and its patches.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PatchFile {
    /// Product numbers as [`product`] writes them.
    pub games: Vec<String>,
    pub patches: Vec<Patch>,
}

/// The product number of a boot executable or as people write it
/// ("cdrom0:\SLUS_201.38;1", "SLUS-20138", "slus 20138"): "SLUS-20138".
pub fn product(text: &str) -> Option<String> {
    let name = text.rsplit(['\\', '/', ':']).next()?.split(';').next()?;
    let plain: String = name.chars().filter(|c| !matches!(c, '_' | '-' | '.' | ' ')).collect();
    let (letters, digits) = plain.split_at_checked(4)?;
    (letters.bytes().all(|b| b.is_ascii_alphabetic()) && digits.len() == 5 && digits.bytes().all(|b| b.is_ascii_digit()))
        .then(|| format!("{}-{digits}", letters.to_ascii_uppercase()))
}

fn hex(text: &str) -> Option<u32> {
    let digits = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")).unwrap_or(text);
    (!digits.is_empty() && digits.len() <= 8 && digits.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| u32::from_str_radix(digits, 16).ok())?
}

fn value(text: &str) -> Result<Value, String> {
    if text.contains('.') {
        let v: f32 = text.parse().map_err(|_| format!("\"{text}\" is not a number"))?;
        return Ok(Value { bits: v.to_bits(), bytes: 4 });
    }
    let digits = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")).unwrap_or(text);
    match (hex(text), digits.len()) {
        (Some(bits), n @ (2 | 4 | 8)) => Ok(Value { bits, bytes: n / 2 }),
        (Some(_), _) => Err(format!("\"{text}\" needs two, four or eight digits")),
        (None, _) => Err(format!("\"{text}\" is not a hexadecimal value")),
    }
}

fn line(at: &str, what: &str) -> Result<Line, String> {
    let place = hex(at).ok_or_else(|| format!("\"{at}\" is not an address"))? as usize;
    let (old, new) = match what.split_once("->") {
        Some((old, new)) => (Some(value(old.trim())?), value(new.trim())?),
        None => (None, value(what)?),
    };
    if old.is_some_and(|o| o.bytes != new.bytes) {
        return Err("the old and the new value need the same length".into());
    }
    if place > RAM_MASK as usize {
        return Err(format!("{at} is outside the 32 MB of memory"));
    }
    if place % new.bytes != 0 {
        return Err(format!("{at} is not a multiple of {}", new.bytes));
    }
    Ok(Line { at: place, old, new })
}

impl PatchFile {
    /// Reads a patch file. `name` is the file's name without its extension:
    /// it says which game a file without a `game` line is for. An error names
    /// the line, for the person who wrote it.
    pub fn parse(name: &str, text: &str) -> Result<PatchFile, String> {
        let mut file = PatchFile::default();
        for (n, row) in text.trim_start_matches('\u{feff}').lines().enumerate() {
            let row = row.split('#').next().unwrap_or("").trim();
            if row.is_empty() {
                continue;
            }
            file.row(row).map_err(|e| format!("line {}: {e}", n + 1))?;
        }
        // Notes, or a file somebody only began.
        if file.patches.is_empty() {
            return Ok(file);
        }
        if file.games.is_empty() {
            file.games.push(product(name).ok_or("no line says which game it is for, like: game = SLUS-20138")?);
        }
        if let Some(p) = file.patches.iter().find(|p| p.lines.is_empty() && p.console == 1) {
            return Err(format!("[{}] changes nothing", p.name));
        }
        Ok(file)
    }

    fn row(&mut self, row: &str) -> Result<(), String> {
        if let Some(name) = row.strip_prefix('[') {
            let name = name.strip_suffix(']').ok_or("a name needs a closing ]")?.trim();
            if name.is_empty() || self.patches.iter().any(|p| p.name == name) {
                return Err("every patch needs a name of its own".into());
            }
            self.patches.push(Patch {
                name: name.into(), about: String::new(), default: false, enabled: false, console: 1, lines: Vec::new(),
            });
            return Ok(());
        }
        // "about" may contain a colon, an address line no equals sign.
        if let Some((key, text)) = row.split_once('=') {
            let (key, text) = (key.trim().to_ascii_lowercase(), text.trim());
            return match (key.as_str(), self.patches.last_mut()) {
                ("game", None) => {
                    for g in text.split(',') {
                        self.games.push(product(g.trim())
                            .ok_or_else(|| format!("\"{}\" is not a product number like SLUS-20138", g.trim()))?);
                    }
                    Ok(())
                }
                ("title", None) => Ok(()),
                ("about", Some(p)) => { p.about = text.into(); Ok(()) }
                ("enabled", Some(p)) => {
                    p.default = match text.to_ascii_lowercase().as_str() {
                        "yes" | "on" | "true" => true,
                        "no" | "off" | "false" => false,
                        _ => return Err("enabled is yes or no".into()),
                    };
                    p.enabled = p.default;
                    Ok(())
                }
                ("console", Some(p)) => {
                    p.console = text.parse().ok().filter(|n| (2..=8).contains(n)).ok_or("console is a number from 2 to 8")?;
                    Ok(())
                }
                ("game" | "title", _) => Err(format!("\"{key}\" belongs above the first [name]")),
                ("about" | "enabled" | "console", None) => Err(format!("\"{key}\" belongs below a [name]")),
                _ => Err(format!("\"{key}\" is unknown")),
            };
        }
        let (at, what) = row.split_once(':').ok_or("expected \"address: value\"")?;
        let patch = self.patches.last_mut().ok_or("a change belongs below a [name]")?;
        patch.lines.push(line(at.trim(), what.trim())?);
        Ok(())
    }

}

/// The patches for a game: those that come with the core, and those from
/// `files`. The later one of two with the same name counts, so a file can
/// replace a patch of the core. Every game can have a faster console.
pub fn for_game(game: &str, files: impl IntoIterator<Item = PatchFile>) -> Vec<Patch> {
    let built_in = built_in().filter_map(|(_, text)| PatchFile::parse("", text).ok());
    let mut all: Vec<Patch> = Vec::new();
    for f in built_in.chain(files).filter(|f| f.games.iter().any(|g| g == game)) {
        for p in f.patches {
            match all.iter_mut().find(|o| o.name == p.name) {
                Some(o) => *o = p,
                None => all.push(p),
            }
        }
    }
    if all.iter().all(|p| p.console == 1) {
        all.extend(PatchFile::parse(game, EVERY_GAME).into_iter().flat_map(|f| f.patches));
    }
    all
}

fn read(ram: &EeRam, at: usize, bytes: usize) -> u32 {
    let mut b = [0; 4];
    b[..bytes].copy_from_slice(&ram[at..at + bytes]);
    u32::from_le_bytes(b)
}

impl Patch {
    /// At every V-BLANK: the game may have loaded the place just now.
    pub(crate) fn apply(&self, ram: &mut EeRam) {
        let holds = |l: &Line, v: Value| read(ram, l.at, v.bytes) == v.bits;
        let known = self.lines.iter()
            .all(|l| l.old.is_none_or(|old| holds(l, old) || holds(l, l.new)));
        if !known {
            return;
        }
        for l in &self.lines {
            let v = match l.old {
                Some(old) if !self.enabled => old,
                None if !self.enabled => continue,
                _ => l.new,
            };
            // Translated code of a page that is written to is looked at
            // again, so write only what changes something.
            if read(ram, l.at, v.bytes) != v.bits {
                ram.write_span(l.at, v.bytes).copy_from_slice(&v.bits.to_le_bytes()[..v.bytes]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Ps2;

    #[test]
    fn product_numbers_are_recognised_however_they_are_written() {
        for text in [r"cdrom0:\SLUS_201.38;1", "SLUS-20138", "slus_20138", " SLUS 201.38"] {
            assert_eq!(product(text).as_deref(), Some("SLUS-20138"), "{text}");
        }
        for text in ["", "BOOT.ELF", "host:boot.elf", "SLUS-2013", "SLUS-2013X", "ÄÖÜ-20138"] {
            assert_eq!(product(text), None, "{text}");
        }
    }

    #[test]
    fn a_file_says_what_it_changes() {
        let f = PatchFile::parse("", "\u{feff}# mine\r\ngame = SLUS-20138, SLES_500.00\r\n\r\n[60 FPS] # fast\r\nabout = One: more\r\nenabled = Yes\r\n1011FC: 24030001 -> 0x24030000\r\n\r\n[Lives]\r\n0x3A1234: 05\r\n3a1236:1234\r\n3A1238: -1.5\r\n").unwrap();
        assert_eq!(f.games, ["SLUS-20138", "SLES-50000"]);
        let [a, b] = &f.patches[..] else { panic!() };
        assert_eq!((a.name.as_str(), a.about.as_str(), a.default, a.enabled), (SIXTY, "One: more", true, true));
        let word = |bits, bytes| Value { bits, bytes };
        assert_eq!(a.lines, [Line { at: 0x10_11FC, old: Some(word(0x2403_0001, 4)), new: word(0x2403_0000, 4) }]);
        assert!(!b.default && !b.enabled);
        assert_eq!(b.lines.iter().map(|l| (l.at, l.new)).collect::<Vec<_>>(), [(0x3A_1234, word(5, 1)),
            (0x3A_1236, word(0x1234, 2)), (0x3A_1238, word((-1.5f32).to_bits(), 4))]);
        // The file's name can say which game it is.
        assert_eq!(PatchFile::parse("SLUS-20138", "[a]\n0: 00").unwrap().games, ["SLUS-20138"]);
    }

    #[test]
    fn a_mistake_is_reported_with_its_line() {
        for (text, says) in [
            ("[a]\n10: 5", "line 2: \"5\" needs two"),
            ("[a]\n\n11: 0005", "line 3: 11 is not a multiple of 2"),
            ("[a]\n2000000: 05", "line 2: 2000000 is outside"),
            ("[a]\n10: 05 -> 0005", "line 2: the old and the new"),
            ("[a]\n10: 0G", "line 2: \"0G\" is not a hex"),
            ("[a]\n10 05", "line 2: expected"),
            ("10: 05", "line 1: a change belongs"),
            ("[a]\n10: 05\n[a]\n10: 05", "line 3: every patch"),
            ("[a\n10: 05", "line 1: a name needs"),
            ("game = Rayman", "line 1: \"Rayman\" is not a product"),
            ("[a]\ncolour = red", "line 2: \"colour\" is unknown"),
            ("[a]\nenabled = maybe", "line 2: enabled is yes or no"),
            ("[a]\nconsole = 9", "line 2: console is a number"),
            ("console = 4", "line 1: \"console\" belongs"),
            ("[a]", "[a] changes nothing"),
        ] {
            let e = PatchFile::parse("SLUS-20138", text).unwrap_err();
            assert!(e.starts_with(says), "{text:?}: {e}");
        }
        assert!(PatchFile::parse("Rayman", "[a]\n0: 00").unwrap_err().contains("which game"));
    }

    #[test]
    fn the_patches_of_the_core_are_valid() {
        for (_, text) in built_in() {
            let f = PatchFile::parse("", text).unwrap();
            for g in &f.games { assert!(!for_game(g, []).is_empty()); }
        }
        let built_in = for_game("SLUS-20138", []);
        assert_eq!(built_in[0].name, SIXTY);
        // Any game can have a faster console, but nobody gets it unasked.
        let speeds = |game: &str| for_game(game, []).iter().map(|p| (p.name.clone(), p.console, p.enabled)).collect::<Vec<_>>();
        assert_eq!(speeds("SLUS-20139"), [("Faster console".to_string(), 4, false)]);
        assert_eq!(speeds("SLUS-20138")[1..], speeds("SLUS-20139"));
        assert_eq!(speeds("SCUS-97472"), [(SIXTY.to_string(), 6, true)]);
        // A file adds patches, and replaces one of the core by its name.
        let mine = PatchFile::parse("SLUS-20138", "[60 FPS]\n10: 05\n[More]\n10: 05").unwrap();
        let all = for_game("SLUS-20138", [mine.clone()]);
        assert_eq!(all.len(), built_in.len() + 1);
        assert!(mine.patches.iter().all(|p| all.contains(p)));
        // Notes are no mistake.
        assert_eq!(PatchFile::parse("Read me", "# game = X\n").unwrap(), PatchFile::default());
        assert!(Ps2::new().product().is_none() && Ps2::new().patches().is_empty());
    }

    fn put(p: &mut Ps2, at: usize, w: u32) {
        p.bus.ram[at..at + 4].copy_from_slice(&w.to_le_bytes());
    }

    fn word(p: &Ps2, at: usize) -> u32 {
        read(&p.bus.ram, at, 4)
    }

    /// The choice reaches translated code while the game runs, both ways and
    /// after a savestate, and leaves other code at that address alone.
    #[test]
    fn a_game_follows_the_choice() {
        const AT: usize = 0x10_11FC;
        const WORDS: [u32; 2] = [0x2403_0001, 0x2403_0000];
        for jit in [false, true] {
            let mut p = Ps2::new();
            p.set_recompilers(jit);
            p.set_patches(for_game("SLUS-20138", []));
            // v0 is zero, so the branch is taken over the load, a0 becomes
            // the floor in v1, and all of it runs again.
            let code = [0x2402_0000, 0x1040_0003, WORDS[0], 0x8F83_8E28, 0, 0x0060_2021, 0x1000_FFF9, 0];
            for (n, w) in code.into_iter().enumerate() { put(&mut p, AT - 8 + n * 4, w); }
            p.ee.jump(0x8000_0000 | (AT as u32 - 8));
            // A field up to its V-BLANK, then a little of the next one.
            let floor = |p: &mut Ps2, on: bool| {
                assert!(p.enable_patch(SIXTY, on));
                p.run_frame();
                p.run_cycles(2000);
                p.ee.gpr32(4)
            };
            assert_eq!((floor(&mut p, false), word(&p, AT)), (1, WORDS[0]), "jit {jit}");
            assert_eq!((floor(&mut p, true), word(&p, AT)), (0, WORDS[1]), "jit {jit}");
            let state = p.save_state();
            assert_eq!((floor(&mut p, false), word(&p, AT)), (1, WORDS[0]), "jit {jit}");
            p.load_state(&state).unwrap();
            assert_eq!(word(&p, AT), WORDS[1]);
            assert_eq!((floor(&mut p, false), word(&p, AT)), (1, WORDS[0]), "jit {jit}");
            put(&mut p, AT + 4, 0);
            assert_eq!((floor(&mut p, true), word(&p, AT)), (1, WORDS[0]), "other code, jit {jit}");
        }
    }

    /// A faster console gets more done in a field. The picture rate, the
    /// sound, the IOP and the timers do not notice, nor does a savestate.
    #[test]
    fn a_faster_console_keeps_the_time_of_a_real_one() {
        use crate::timer::{CUE, T_BASE, T_COUNT, T_MODE};
        let machine = |speed: u32| {
            let mut p = Ps2::new();
            // Counts in s0.
            for (n, w) in [0x2610_0001u32, 0x1000_FFFE, 0].into_iter().enumerate() { put(&mut p, 0x10_0000 + 4 * n, w); }
            p.ee.jump(0x8010_0000);
            // The bus clock by 256, and H-BLANKs.
            for (t, clock) in [(0, 2), (1, 3)] { p.bus.timers.write(T_BASE + 0x800 * t + T_MODE, CUE | clock); }
            if speed != 1 {
                p.set_patches(PatchFile::parse("SLUS-20138", &format!("[a]\nenabled = yes\nconsole = {speed}")).unwrap().patches);
            }
            p
        };
        let field = |p: &mut Ps2| {
            let (cycles, count) = (p.ee.cycles, p.ee.gpr32(16));
            p.run_frame();
            (p.ee.cycles - cycles, p.ee.gpr32(16) - count)
        };
        let (mut a, mut b) = (machine(1), machine(4));
        for _ in 0..6 { field(&mut a); field(&mut b); }
        let (x, y) = (field(&mut a), field(&mut b));
        assert!(y.0.abs_diff(4 * x.0) < 64 && y.1.abs_diff(4 * x.1) < 64, "{x:?} {y:?}");
        for t in 0..2 {
            let ticks = |p: &mut Ps2| p.bus.timers.read(T_BASE + 0x800 * t + T_COUNT);
            assert!(ticks(&mut a).abs_diff(ticks(&mut b)) <= 1, "timer {t}");
        }
        let sound = |p: &mut Ps2| p.take_audio().len();
        assert!(sound(&mut a).abs_diff(sound(&mut b)) <= 2);
        // A state knows how far the slower parts are, whatever the speed of
        // the machine that takes it.
        let state = b.save_state();
        for speed in [4, 1] {
            let mut c = machine(speed);
            field(&mut c);
            c.load_state(&state).unwrap();
            assert!(c.save_state() == state, "{speed}");
            let now = field(&mut c);
            // Only the line under way keeps its length.
            let want = if speed == 4 { y } else { x };
            assert!(now.0.abs_diff(want.0) < 4 * 20_000, "{speed}: {now:?} {want:?}");
            if speed == 4 { field(&mut b); assert!(c.save_state() == b.save_state()); }
        }
        // As much as the front end allows, then off again.
        b.limit_console_speed(2);
        field(&mut b);
        assert!(field(&mut b).0.abs_diff(2 * x.0) < 64 && b.wanted_console_speed() == 4);
        b.enable_patch("a", false);
        field(&mut b);
        assert!(field(&mut b).0.abs_diff(x.0) < 64);
    }

    #[test]
    fn values_hold_and_replacements_belong_together() {
        let mut p = Ps2::new();
        put(&mut p, 0x10_0000, 0x1000_FFFF);
        p.ee.jump(0x8010_0000);
        put(&mut p, 0x2000, 0x1122_3344);
        put(&mut p, 0x2004, 7);
        p.set_patches(PatchFile::parse("SLUS-20138",
            "[Lives]\n2001: 63\n[Pair]\n2004: 00000007 -> 00000008\n2008: 0001 -> 0002\n").unwrap().patches);
        assert!(p.enable_patch("Lives", true) && p.enable_patch("Pair", true) && !p.enable_patch("Else", true));
        p.run_frame();
        // The second half of the pair is not there yet.
        assert_eq!((word(&p, 0x2000), word(&p, 0x2004)), (0x1122_6344, 7));
        put(&mut p, 0x2000, 0);
        put(&mut p, 0x2008, 0xABCD_0001);
        p.run_frame();
        assert_eq!([0x2000, 0x2004, 0x2008].map(|a| word(&p, a)), [0x6300, 8, 0xABCD_0002]);
        for name in ["Lives", "Pair"] { p.enable_patch(name, false); }
        put(&mut p, 0x2000, 0);
        p.run_frame();
        assert_eq!([0x2000, 0x2004, 0x2008].map(|a| word(&p, a)), [0, 7, 0xABCD_0001]);
        // A patch that is gone from the list takes its replacements along.
        p.enable_patch("Pair", true);
        p.run_frame();
        assert_eq!(word(&p, 0x2004), 8);
        p.set_patches(Vec::new());
        assert_eq!([0x2004, 0x2008].map(|a| word(&p, a)), [7, 0xABCD_0001]);
    }
}
