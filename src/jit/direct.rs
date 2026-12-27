//! Host addresses of guest pages, for linked code.
//!
//! A linked block finds a memory operand with one lookup: the entry of the
//! guest page, added to the guest address, is the host address. An entry is
//! there only while a plain access needs no other check: the page is mapped
//! and allowed in this mode, it is RAM or scratchpad, and, for stores, no
//! translated code stands on it ([`EeRam::protect`]). Zero sends the access to
//! `chain::special`, which makes the checks and fills the entry. The tables
//! are derived from the mapping and dropped when it changes.
use crate::bus::{EeRam, RAM_SIZE};

/// Guest pages; the entries for stores follow those for loads.
pub(super) const PAGES: usize = 1 << 20;

/// What entries depend on besides the page: the translation table, the
/// segments the mode may use, where the memories are, and which lines the
/// data cache hides (`crate::dcache`).
#[derive(Clone, Copy, PartialEq, Default)]
pub(super) struct Key { pub map: u64, pub segments: u8, pub ram: usize, pub scratch: usize, pub apart: u64 }

pub(super) struct Set {
    table: Box<[usize]>,
    key: Key,
    /// Entries in use, some more than once.
    filled: Vec<u32>,
    /// Per RAM page the guest pages with an entry for stores, plus one.
    stores: Box<[[u32; 2]]>,
}

impl Set {
    fn new() -> Self {
        Self { table: vec![0; 2 * PAGES].into_boxed_slice(), key: Key::default(), filled: Vec::new(),
            stores: vec![[0; 2]; RAM_SIZE >> 12].into_boxed_slice() }
    }

    pub(super) fn table(&self) -> *const usize { self.table.as_ptr() }

    fn clear(&mut self) {
        if self.filled.is_empty() { return; }
        for i in self.filled.drain(..) { self.table[i as usize] = 0; }
        self.stores.fill([0; 2]);
    }

    fn put(&mut self, index: usize, va: u32, host: usize) {
        if self.filled.len() >= 1 << 16 { self.clear(); }
        self.table[index] = host.wrapping_sub((va & !4095) as usize);
        self.filled.push(index as u32);
    }

    /// `host` holds the guest page of `va`, which loads may use.
    pub(super) fn load(&mut self, va: u32, host: *mut u8) { self.put((va >> 12) as usize, va, host as usize); }

    /// The same for stores; `page` is the RAM page, if it is RAM.
    pub(super) fn store(&mut self, va: u32, host: *mut u8, page: Option<usize>) {
        let v = va >> 12;
        self.put(PAGES + v as usize, va, host as usize);
        if let Some(page) = page {
            let [a, b] = self.stores[page];
            if a == 0 || a == v + 1 { self.stores[page][0] = v + 1; }
            else {
                // Two aliases at a time are plenty.
                if b != 0 && b != v + 1 { self.table[PAGES + b as usize - 1] = 0; }
                self.stores[page][1] = v + 1;
            }
        }
    }

    /// Translated code stands on this RAM page: stores have to ask again.
    fn guard(&mut self, page: usize) {
        for v in std::mem::take(&mut self.stores[page]) {
            if v != 0 { self.table[PAGES + v as usize - 1] = 0; }
        }
    }
}

/// One set for kernel mode, one for the others.
pub(super) struct Direct {
    sets: [Option<Box<Set>>; 2],
    /// Who asks the RAM for news.
    id: u64,
    /// Last validated key for each mode. Avoid comparing the full key when
    /// consecutive chains reuse the same direct mapping.
    keys: [Option<Key>; 2],
}

impl Direct {
    pub(super) fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Self { sets: [None, None], id: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed), keys: [None, None] }
    }

    /// The tables for a chain about to run.
    pub(super) fn enter(&mut self, ram: &EeRam, key: Key) -> &mut Set {
        if !ram.newly_protected(self.id, |page| for set in self.sets.iter_mut().flatten() { set.guard(page); }) {
            for set in self.sets.iter_mut().flatten() { set.clear(); }
        }
        let index = (key.segments == 0xff) as usize;
        let set = self.sets[index].get_or_insert_with(|| Box::new(Set::new()));
        if self.keys[index] != Some(key) {
            set.clear();
            set.key = key;
            self.keys[index] = Some(key);
        }
        set
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_go_when_their_reason_goes() {
        let b = crate::bus::Bus::new();
        let mut d = Direct::new();
        let key = Key { map: 1, segments: 0xff, ram: 2, scratch: 3, apart: 0 };
        let host = |n: usize| (n * 4096) as *mut u8;
        let at = |s: &Set, va: u32, store: bool| s.table[(va >> 12) as usize + if store { PAGES } else { 0 }];
        let s = d.enter(&b.ram, key);
        // Three names for RAM page 5, and one of page 6.
        for va in [0x5000u32, 0x8000_5000, 0xa000_5000] { s.store(va, host(9), Some(5)); }
        s.load(0x5000, host(9));
        s.store(0x6000, host(10), Some(6));
        assert_eq!(at(s, 0x5000, true).wrapping_add(0x5123), 9 * 4096 + 0x123);
        // Only two names of a page are kept.
        assert_eq!(at(s, 0x8000_5000, true), 0);
        assert_ne!(at(s, 0xa000_5000, true), 0);
        // Code on the page takes the stores away, not the loads.
        b.ram.protect(0x5000);
        let s = d.enter(&b.ram, key);
        assert_eq!((at(s, 0x5000, true), at(s, 0xa000_5000, true)), (0, 0));
        assert!(at(s, 0x5000, false) != 0 && at(s, 0x6000, true) != 0);
        // The other mode has a set of its own; both hear of new code, and a
        // second reader of the news makes everything doubtful.
        let user = Key { segments: 0x0f, ..key };
        d.enter(&b.ram, user).store(0x6000, host(10), Some(6));
        b.ram.protect(0x6000);
        assert_eq!(at(d.enter(&b.ram, key), 0x6000, true), 0);
        assert_eq!(at(d.enter(&b.ram, user), 0x6000, true), 0);
        d.enter(&b.ram, key).store(0x7000, host(11), Some(7));
        Direct::new().enter(&b.ram, key);
        assert_eq!(at(d.enter(&b.ram, key), 0x7000, true), 0);
        // Another mapping.
        d.enter(&b.ram, key).load(0x7000, host(11));
        assert_ne!(at(d.enter(&b.ram, key), 0x7000, false), 0);
        assert_eq!(at(d.enter(&b.ram, Key { map: 2, ..key }), 0x7000, false), 0);
    }
}
