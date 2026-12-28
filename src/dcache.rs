//! EE data-cache coherence for SIF0 writes, at explicit clean points.
//!
//! Caches are not modelled (`aruanps2_ee::CACHES_MODELLED`): RAM is what
//! the EE sees. The EE data cache is write-back, though, and a program can
//! depend on that: it writes a line back (or invalidates it) with CACHE,
//! stores into the line again, and a SIF0 DMA then lands in memory under
//! the now dirty line. The DMA data stays invisible to the EE and is
//! overwritten when the line is written back; it becomes visible only if
//! the line is invalidated without a write-back, or to loads that go past
//! the cache (uncached and uncached accelerated pages): those read memory.
//!
//! [`Coherence`] remembers lines at their last clean point: a snapshot of
//! the line taken at a write-back / invalidate CACHE op (DXWBIN 0x14,
//! DXIN 0x16, DHWBIN 0x18, DHIN 0x1A, DHWOIN 0x1C). A SIF0 quadword aimed
//! at a remembered line whose RAM no longer matches the snapshot (the EE
//! stored into it since) goes to the line's memory view instead of RAM.
//! The next write-back of the line drops that view (the dirty line wins);
//! an invalidate copies it into RAM (memory wins). Until then loads and
//! stores past the cache use the view for the quadwords the DMA wrote
//! ([`Coherence::load`], [`Coherence::store`]); [`Coherence::apart`] names
//! the pages, so that nothing else has to ask. FlushCache(0) writes
//! the whole cache back, which is a clean point for every remembered line;
//! a line no CACHE op named again for [`FLUSHES`] of them is forgotten.
//! Lines never written back or invalidated behave exactly as before.
//!
//! Bounded: one slot per line address modulo [`SLOTS`]; a newer clean
//! point at a colliding line replaces the slot (a held view there is
//! dropped, as if the dirty line had been written back). Assumptions: a
//! dirty line is not evicted between its clean point and the SIF0 write
//! within [`AGE`] cycles and always is after them (the cache's contents are
//! not modelled), and an index op (0x14 / 0x16) acts on every
//! remembered line of its set (bits 6..11), both ways. Savestates keep
//! both views so a load between a reply and an invalidate is lossless.
//!
//! Measured case: Dead or Alive 2 Hardcore writes its sound-driver request
//! into the same 64-byte line that receives the previous call's reply
//! (store, DHWBIN, SIF1 send, next request's stores, reply over SIF0,
//! DHWBIN, send). Without this the reply replaces the next request's
//! first words and the driver loads its bank header from the wrong place.
//! The game flushes the cache every field, also between a send and the
//! next request's stores: forgetting the line there lost a request in the
//! same way (the match never finished loading).
//!
//! The other side of it, Cars Race-O-Rama: a file reply lands on the stack,
//! in a line that was last written back seconds ago, and the game waits for
//! it at the uncached address of the same variable. With nothing but the
//! EE's view to read it waited forever on the loading screen.

use crate::bus::EeRam;

/// Remembered lines (a power of two).
pub const SLOTS: usize = 1024;
const EMPTY: u32 = u32::MAX;
/// Whole-cache write-backs a line is remembered for after the last CACHE
/// op that named it. Assumption (eviction is not modelled): a program that
/// relies on a dirty line names it again within a few fields.
const FLUSHES: u8 = 8;
/// EE cycles a line is remembered for after its clean point, about ten
/// fields. Assumption: any program runs through 8 KiB of data many times in
/// that time, so the line has left the cache by itself. In the games
/// measured, replies that had to wait came within 150,000 cycles.
const AGE: u64 = 50_000_000;
/// Set in the count of a savestate that has the lines' ages.
const AGED: u32 = 1 << 31;
/// Sets of the 8 KiB two-way data cache (64-byte lines).
const SETS: usize = 64;

#[derive(Clone, Copy)]
struct Slot {
    /// RAM offset of the line, or [`EMPTY`].
    line: u32,
    /// Quadwords of `memory` with SIF0 data the EE does not see yet.
    held: u8,
    /// The line as of its last clean point (updated by SIF0 writes that
    /// land while it is clean).
    clean: [u8; 64],
    /// Memory under a dirty line: `clean` plus the held SIF0 quadwords.
    memory: [u8; 64],
    /// Whole-cache write-backs since a CACHE op named the line.
    flushes: u8,
    /// EE cycle of the last clean point.
    since: u64,
}

const FREE: Slot = Slot { line: EMPTY, held: 0, flushes: 0, since: 0, clean: [0; 64], memory: [0; 64] };

#[derive(Default)]
pub struct Coherence {
    /// Allocated at the first clean point, then kept.
    slots: Vec<Slot>,
    /// Indices of the slots in use (SIF0 writes skip the lookup while
    /// there are none; clearing visits only these).
    used: Vec<u16>,
    /// RAM pages with a held line, and a name for this list of them that no
    /// other list ever had. Both follow from `slots`.
    apart: Vec<u32>,
    turn: u64,
    /// EE cycle of what happens next; the bus sets it.
    pub(crate) now: u64,
}

fn index(line: u32) -> usize {
    (line as usize >> 6) & (SLOTS - 1)
}

fn line_of(ram: &EeRam, line: u32) -> [u8; 64] {
    let o = line as usize;
    ram[o..o + 64].try_into().unwrap()
}

impl Coherence {
    /// Lines remembered right now.
    pub fn len(&self) -> usize {
        self.used.len()
    }

    /// RAM pages (offset / 4096) where memory differs from what the EE sees
    /// through its cache.
    #[inline(always)]
    pub(crate) fn apart(&self) -> &[u32] { &self.apart }

    /// Changes with [`Coherence::apart`].
    #[inline(always)]
    pub(crate) fn turn(&self) -> u64 { self.turn }

    /// `held` changed somewhere.
    fn note(&mut self) {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let mut pages: Vec<u32> = self.used.iter().map(|&i| &self.slots[i as usize])
            .filter(|s| s.held != 0).map(|s| s.line >> 12).collect();
        pages.sort_unstable();
        pages.dedup();
        if pages != self.apart {
            self.apart = pages;
            self.turn = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// The held bytes of memory at `o`, all within a quadword.
    fn view(&mut self, o: u32, n: usize) -> Option<&mut [u8]> {
        let line = o & !63;
        let s = self.slots.get_mut(index(line))?;
        let at = (o & 63) as usize;
        (s.line == line && s.held >> (at >> 4) & 1 != 0).then(|| &mut s.memory[at..at + n])
    }

    /// A load past the cache: `false` when the EE's view is all there is.
    pub(crate) fn load(&mut self, o: u32, out: &mut [u8]) -> bool {
        let Some(m) = self.view(o, out.len()) else { return false };
        out.copy_from_slice(m);
        true
    }

    /// A store past the cache; `false`: it belongs in RAM.
    pub(crate) fn store(&mut self, o: u32, v: &[u8]) -> bool {
        let Some(m) = self.view(o, v.len()) else { return false };
        m.copy_from_slice(v);
        true
    }

    pub(crate) fn save(&self, w: &mut aruan_snap::Writer) {
        w.u32(self.used.len() as u32 | AGED);
        for s in self.slots.iter().filter(|s| s.line != EMPTY) {
            w.u32(s.line | s.flushes as u32); // the line's low six bits are free
            w.bytes(&s.clean);
            w.u8(s.held);
            if s.held != 0 { w.bytes(&s.memory); }
            w.u64(s.since);
        }
    }

    /// `now`: the state's EE cycle.
    pub(crate) fn restore_state(&mut self, r: &mut aruan_snap::Reader, now: u64) -> Result<(), String> {
        let count = r.u32()?;
        let (n, aged) = ((count & !AGED) as usize, count & AGED != 0);
        if n > SLOTS {
            return Err("savestate: invalid cache size".into());
        }
        let mut slots = vec![FREE; SLOTS];
        let mut used = Vec::with_capacity(n);
        for _ in 0..n {
            let word = r.u32()?;
            let (line, flushes) = (word & !63, (word & 63) as u8);
            let s = &mut slots[index(line)];
            if flushes >= FLUSHES || line > crate::bus::RAM_MASK || s.line != EMPTY {
                return Err("savestate: invalid cache line".into());
            }
            s.line = line;
            s.flushes = flushes;
            used.push(index(line) as u16);
            r.bytes_into(&mut s.clean)?;
            s.held = r.u8()?;
            if s.held > 15 || (!aged && s.held > 1) {
                return Err("savestate: invalid cache line".into());
            }
            if s.held != 0 { r.bytes_into(&mut s.memory)?; }
            if aged {
                s.since = r.u64()?;
            } else {
                // Older states: held or not, and no age.
                s.since = now;
                if s.held != 0 {
                    s.held = (0..4).filter(|q| s.memory[16 * q..][..16] != s.clean[16 * q..][..16])
                        .fold(0, |h, q| h | 1 << q);
                }
            }
        }
        self.slots = slots;
        self.used = used;
        self.note();
        Ok(())
    }

    /// A data-cache CACHE op. `addr`: the physical RAM offset for the hit
    /// ops, any address of the set for the index ops. Other ops are ignored.
    pub fn cache_op(&mut self, op: u32, addr: u32, ram: &mut EeRam) {
        let line = addr & crate::bus::RAM_MASK & !63;
        match op {
            0x18 | 0x1C => self.remember(line, ram),
            0x1A => {
                self.restore(index(line), line, ram);
                self.remember(line, ram);
            }
            0x14 | 0x16 if !self.used.is_empty() => {
                // Every remembered line of the set: slot indices that agree
                // in bits 0..5 with the set.
                let set = (addr as usize >> 6) & (SETS - 1);
                for i in (set..SLOTS).step_by(SETS) {
                    let l = self.slots[i].line;
                    if l == EMPTY {
                        continue;
                    }
                    if op == 0x16 {
                        self.restore(i, l, ram);
                    }
                    self.remember(l, ram);
                }
            }
            _ => {}
        }
    }

    /// Unaligned SIF0 edges arrive via the built-in kernel's mailbox.
    /// They belong to the same DMA as the quadwords on either side.
    /// Account for them in a clean snapshot without hiding EE stores.
    pub(crate) fn sif0_edge(&mut self, o: u32, v: u8, ram: &EeRam) {
        if self.used.is_empty() { return; }
        let line = o & !63;
        let s = &mut self.slots[index(line)];
        if s.line == line && s.held == 0 && line_of(ram, line) == s.clean {
            s.clean[(o & 63) as usize] = v;
        }
    }

    /// A SIF0 quadword for RAM offset `o` (16-byte aligned). `true`: the
    /// EE holds the line dirty, the data went to the line's memory view
    /// and RAM must not change.
    #[inline]
    pub fn sif0(&mut self, o: u32, q: &[u8; 16], ram: &EeRam) -> bool {
        if self.used.is_empty() {
            return false;
        }
        let line = o & !63;
        let s = &mut self.slots[index(line)];
        if s.line != line {
            return false;
        }
        let at = (o & 0x30) as usize;
        if self.now.saturating_sub(s.since) > AGE {
            if std::mem::take(&mut s.held) != 0 { self.note(); }
            return false;
        }
        let first = s.held == 0;
        if first {
            if line_of(ram, line) == s.clean {
                s.clean[at..at + 16].copy_from_slice(q);
                return false;
            }
            s.memory = s.clean;
        }
        s.held |= 1 << (at >> 4);
        s.memory[at..at + 16].copy_from_slice(q);
        if first { self.note(); }
        true
    }

    /// FlushCache(0): every dirty line is written back and is clean again.
    pub fn write_back_all(&mut self, ram: &EeRam) {
        let (slots, now) = (&mut self.slots, self.now);
        self.used.retain(|&i| {
            let s = &mut slots[i as usize];
            s.flushes += 1;
            if s.flushes == FLUSHES {
                *s = FREE;
                return false;
            }
            s.held = 0;
            s.since = now;
            s.clean = line_of(ram, s.line);
            true
        });
        if !self.apart.is_empty() { self.note(); }
    }

    /// The whole data cache invalidated without a write-back: held memory
    /// views become visible.
    pub fn invalidate_all(&mut self, ram: &mut EeRam) {
        for k in 0..self.used.len() {
            let i = self.used[k] as usize;
            let l = self.slots[i].line;
            self.restore(i, l, ram);
        }
        self.write_back_all(ram);
    }

    fn remember(&mut self, line: u32, ram: &EeRam) {
        if self.slots.is_empty() {
            self.slots = vec![FREE; SLOTS];
        }
        let i = index(line);
        let s = &mut self.slots[i];
        if s.line == EMPTY {
            self.used.push(i as u16);
        }
        let was = s.held;
        *s = Slot { line, flushes: 0, since: self.now, clean: line_of(ram, line), ..FREE };
        if was != 0 { self.note(); }
    }

    fn restore(&mut self, i: usize, line: u32, ram: &mut EeRam) {
        let Some(s) = self.slots.get_mut(i) else { return };
        if s.line == line && s.held != 0 {
            #[cfg(feature = "debug")]
            ram.note_write(line as usize, &s.memory, crate::debug::Source::Cache);
            ram.write_span(line as usize, 64).copy_from_slice(&s.memory);
            s.held = 0;
            self.note();
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::bus::Bus;
    use crate::dmac::{CHCR, CHCR_STR, CH_BASE, CH_SIF0, CTRL_DMAE, D_CTRL, MADR, QWC};
    use aruanps2_ee::{Ee, EeBus};

    const LINE: u32 = 0x0001_0040;
    const CODE: u32 = 0x8000_4000;

    fn i(op: u32, rs: u32, rt: u32, imm: u32) -> u32 {
        op << 26 | rs << 21 | rt << 16 | (imm & 0xFFFF)
    }

    /// Runs `words` from kseg0 on the interpreter; t0 (r8) = the line.
    fn run(e: &mut Ee, b: &mut Bus, words: &[u32]) {
        for (k, w) in words.iter().chain(&[0, 0]).enumerate() {
            b.write32((CODE & 0x1FFF_FFFF) + 4 * k as u32, *w);
        }
        e.jump(CODE);
        e.gpr[8] = (0xFFFF_FFFF_8000_0000u64 | LINE as u64) as u128;
        let end = CODE + 4 * words.len() as u32;
        while e.pc != end {
            e.step(b);
        }
    }

    fn store(v: u32) -> [u32; 2] {
        [i(0x0D, 0, 9, v), i(0x2B, 8, 9, 0)] // ori t1,zero,v; sw t1,0(t0)
    }

    fn cache(op: u32) -> u32 {
        i(0x2F, 8, op, 0)
    }

    /// One quadword over DMA channel 5 (SIF0) to the line.
    fn sif0(b: &mut Bus, q: [u32; 4]) {
        b.dmac.write(D_CTRL, CTRL_DMAE);
        b.sif.fifo0.extend(q);
        b.dmac.write(CH_BASE[CH_SIF0] + MADR, LINE);
        b.dmac.write(CH_BASE[CH_SIF0] + QWC, 1);
        b.dmac.write(CH_BASE[CH_SIF0] + CHCR, CHCR_STR);
        let mut spr = vec![0u8; 16384];
        for _ in 0..8 {
            b.dma_run(&mut spr, 4);
        }
        assert_eq!(b.dmac.ch[CH_SIF0].qwc, 0, "the SIF0 quadword moved");
    }

    #[test]
    fn sif0_mailbox_edge_does_not_hide_the_next_quadword_or_an_ee_store() {
        use crate::kernel::{K_PATCH, apply_patches};
        for dirty in [false, true] {
            let mut b = Bus::new();
            b.dcache.cache_op(0x1C, LINE, &mut b.ram);
            if dirty {
                b.write32(LINE, 0x1234);
            }
            b.write32(K_PATCH, 1);
            b.write32(K_PATCH + 16, LINE + 32);
            b.write32(K_PATCH + 20, 3);
            b.write32(K_PATCH + 32, 0x00ab_cdef);
            apply_patches(&mut b);
            assert_eq!(b.read32(LINE + 32), 0x00ab_cdef);
            assert_eq!(b.dcache.sif0(LINE + 48, &[7; 16], &b.ram), dirty);
        }
    }

    fn word(b: &mut Bus) -> u32 {
        b.read32(LINE)
    }

    /// Stores `a`, optionally a clean-point op, optionally stores `b`,
    /// then a SIF0 reply, then `after` (a CACHE op or none): the RAM word
    /// seen just after the DMA and at the end.
    fn case(clean: Option<u32>, second: bool, after: Option<u32>) -> (u32, u32) {
        let (mut b, mut e) = (Bus::new(), Ee::new());
        let mut p = store(0xAAAA).to_vec();
        if let Some(op) = clean {
            p.push(cache(op));
        }
        if second {
            p.extend(store(0xBBBB));
        }
        run(&mut e, &mut b, &p);
        sif0(&mut b, [0xCCCC, 1, 2, 3]);
        let seen = word(&mut b);
        if let Some(op) = after {
            run(&mut e, &mut b, &[cache(op)]);
        }
        (seen, word(&mut b))
    }

    /// The measured DOA2 order: store, DHWBIN, store again, SIF0 reply,
    /// DHWBIN: the second store survives (the dirty line is written back
    /// over the reply). An invalidate instead exposes the reply. A line
    /// the EE did not store into after its clean point, and a line never
    /// cleaned, take the DMA data at once (unchanged behaviour).
    #[test]
    fn a_dirty_line_keeps_ee_stores_over_a_sif0_write_until_written_back() {
        assert_eq!(case(Some(0x18), true, Some(0x18)), (0xBBBB, 0xBBBB));
        assert_eq!(case(Some(0x1C), true, Some(0x1C)), (0xBBBB, 0xBBBB));
        assert_eq!(case(Some(0x18), true, Some(0x1A)), (0xBBBB, 0xCCCC));
        assert_eq!(case(Some(0x18), true, Some(0x16)), (0xBBBB, 0xCCCC));
        assert_eq!(case(Some(0x18), true, Some(0x14)), (0xBBBB, 0xBBBB));
        assert_eq!(case(Some(0x18), false, None), (0xCCCC, 0xCCCC));
        assert_eq!(case(None, true, None), (0xCCCC, 0xCCCC));
        assert_eq!(case(None, true, Some(0x18)), (0xCCCC, 0xCCCC));
    }

    /// A held line survives a save / load: an invalidate after loading
    /// still exposes the held reply.
    #[test]
    fn held_lines_round_trip_through_a_state() {
        let (mut b, mut e) = (Bus::new(), Ee::new());
        let mut p = store(0xAAAA).to_vec();
        p.push(cache(0x18));
        p.extend(store(0xBBBB));
        run(&mut e, &mut b, &p);
        sif0(&mut b, [0xCCCC, 1, 2, 3]);
        let mut w = aruan_snap::Writer::new();
        b.dcache.save(&mut w);
        b.dcache = Default::default();
        b.dcache.restore_state(&mut aruan_snap::Reader::new(&w.buf), 0).unwrap();
        assert_eq!(b.dcache.len(), 1);
        assert_eq!(b.dcache.apart(), [LINE >> 12]);
        assert_eq!(word(&mut b), 0xBBBB);
        run(&mut e, &mut b, &[cache(0x1A)]);
        assert_eq!(word(&mut b), 0xCCCC, "the held reply came back with the state");
    }

    /// FlushCache(0) is a clean point of the remembered lines: a store after
    /// it makes the line dirty again (it survives the reply), without one
    /// the reply lands at once. Lines nobody names again are forgotten.
    #[test]
    fn write_back_all_cleans_the_remembered_lines() {
        for (stores_again, seen) in [(true, 0xDDDD), (false, 0xCCCC)] {
            let (mut b, mut e) = (Bus::new(), Ee::new());
            let mut p = store(0xAAAA).to_vec();
            p.push(cache(0x18));
            p.extend(store(0xBBBB));
            run(&mut e, &mut b, &p);
            b.dcache.write_back_all(&b.ram);
            if stores_again {
                run(&mut e, &mut b, &store(0xDDDD));
            }
            sif0(&mut b, [0xCCCC, 1, 2, 3]);
            assert_eq!(word(&mut b), seen);
        }
        let (mut b, mut e) = (Bus::new(), Ee::new());
        run(&mut e, &mut b, &[cache(0x18)]);
        for k in 0..super::FLUSHES {
            assert_eq!(b.dcache.len(), 1, "after {k} flushes");
            b.dcache.write_back_all(&b.ram);
        }
        assert_eq!(b.dcache.len(), 0);
    }

    /// A game waits at the uncached address of a variable whose line it holds
    /// dirty: it sees the reply, translated and interpreted, with the loop
    /// already running when the reply comes. The cached address keeps the
    /// EE's data, and what is stored past the cache is read back there.
    #[test]
    fn a_wait_past_the_cache_sees_the_reply_under_a_dirty_line() {
        for native in [false, true] {
            let (mut b, mut e) = (Bus::new(), Ee::new());
            let mut p = store(0xAAAA).to_vec();
            p.push(cache(0x18));
            p.extend(store(0));
            run(&mut e, &mut b, &p);
            let words = [
                i(0x23, 10, 9, 0),       // lw t1,0(t2)
                i(0x05, 9, 0, 3),        // bne t1,zero,+3
                0,
                i(0x04, 0, 0, 0xFFFC),   // b start
                0,
                i(0x23, 8, 11, 0),       // lw t3,0(t0)
                i(0x2B, 10, 8, 4),       // sw t0,4(t2)
                i(0x23, 10, 12, 4),      // lw t4,4(t2)
                i(0x23, 8, 13, 4),       // lw t5,4(t0)
                i(0x04, 0, 0, 0xFFFF),   // b .
                0,
            ];
            for (k, w) in words.iter().enumerate() { b.write32((CODE & 0x1FFF_FFFF) + 0x100 + 4 * k as u32, *w); }
            e.jump(CODE + 0x100);
            e.gpr[10] = (0xFFFF_FFFF_A000_0000u64 | LINE as u64) as u128;
            #[cfg(target_arch = "x86_64")]
            let mut jit = crate::jit::Cache::new();
            let mut go = |e: &mut Ee, b: &mut Bus| {
                let end = e.cycles + 4000;
                while e.cycles < end {
                    #[cfg(target_arch = "x86_64")]
                    if native && jit.run_slice(e, b, end) { continue; }
                    e.step(b);
                }
            };
            go(&mut e, &mut b);
            assert!(e.pc < CODE + 0x114, "it waits");
            sif0(&mut b, [0xCCCC, 1, 2, 3]);
            go(&mut e, &mut b);
            let r = |n: usize| e.gpr[n] as u32;
            assert_eq!((r(9), r(11)), (0xCCCC, 0), "native {native}");
            assert_eq!((r(12), r(13)), (r(8), 0), "native {native}");
        }
    }

    /// A line stays in the cache for a while, not for seconds.
    #[test]
    fn a_line_leaves_the_cache_by_itself() {
        for (age, seen) in [(super::AGE, 0xBBBB), (super::AGE + 1, 0xCCCC)] {
            let (mut b, mut e) = (Bus::new(), Ee::new());
            let mut p = store(0xAAAA).to_vec();
            p.push(cache(0x18));
            p.extend(store(0xBBBB));
            run(&mut e, &mut b, &p);
            b.now = b.dcache.slots[super::index(LINE)].since + age;
            sif0(&mut b, [0xCCCC, 1, 2, 3]);
            assert_eq!(word(&mut b), seen);
        }
    }
}
