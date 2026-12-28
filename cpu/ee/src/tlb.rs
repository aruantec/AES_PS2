//! The joint TLB (48 entries, each mapping an even / odd page pair) and
//! the 4 KiB page table derived from it.
//!
//! Page table entry (one `u32` per 4 KiB virtual page):
//! bits 31:12 = physical page (or the scratchpad offset of the page),
//! [`P_R`] = mapped and valid, [`P_W`] = writable (D bit), [`P_S`] =
//! scratchpad, [`P_INV`] = an entry matched but its V bit is clear (TLB
//! invalid, not refill), [`P_U`] = loads and stores go past the data cache
//! (C field: uncached or uncached accelerated). An entry of 0 means "no TLB entry matched"
//! (refill). The table covers the whole 4 GiB; kseg0 / kseg1 are filled
//! once and never change, kuseg / kseg2 / kseg3 are rebuilt from the TLB
//! when it is written and when the current ASID (EntryHi) changes. ERL = 1
//! makes kuseg unmapped: that is half the table, so each value of ERL has a
//! table of its own (games set it for a few instructions at a time).

use crate::{Ee, reg, status};

pub const TLB_ENTRIES: usize = 48;

pub(crate) const P_R: u32 = 1;
pub(crate) const P_W: u32 = 2;
pub(crate) const P_S: u32 = 4;
pub(crate) const P_INV: u32 = 8;
/// Set in [`crate::Ee::native_mapping`] for pages the data cache does not see.
pub const P_U: u32 = 16;

/// Writable PageMask bits (MASK, 24:13).
pub const PAGEMASK_BITS: u32 = 0x01FF_E000;
/// Writable EntryHi bits (VPN2 31:13, ASID 7:0).
pub const ENTRYHI_BITS: u32 = 0xFFFF_E0FF;
/// Writable EntryLo0 bits (S 31, PFN 25:6, C 5:3, D 2, V 1, G 0).
pub const ENTRYLO0_BITS: u32 = 0x83FF_FFFF;
/// Writable EntryLo1 bits (no S bit).
pub const ENTRYLO1_BITS: u32 = 0x03FF_FFFF;

/// One TLB entry as written by TLBWI / TLBWR.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TlbEntry {
    /// PageMask (bits 24:13).
    pub mask: u32,
    /// EntryHi: VPN2 (31:13) and ASID (7:0).
    pub hi: u32,
    /// EntryLo0 / EntryLo1 without their G bits.
    pub lo0: u32,
    pub lo1: u32,
    /// Global: EntryLo0.G AND EntryLo1.G at write time.
    pub g: bool,
}

impl TlbEntry {
    /// Bytes per page of the pair.
    #[inline]
    pub fn page_size(&self) -> u32 {
        ((self.mask | 0x1FFF) >> 1) + 1
    }
    /// The entry translates `va` for `asid`.
    #[inline]
    pub fn matches(&self, va: u32, asid: u32) -> bool {
        let m = !(self.mask | 0x1FFF);
        (va & m) == (self.hi & m) && (self.g || (self.hi & 0xFF) == asid)
    }
    /// The entry maps the scratchpad (S bit of EntryLo0).
    #[inline]
    pub fn scratchpad(&self) -> bool {
        self.lo0 & 0x8000_0000 != 0
    }
}

/// The page table for one value of Status.ERL while the other is in use.
pub(crate) struct PageTable {
    pages: Box<[u32]>,
    mapped: Vec<u32>,
    asid: u32,
    dirty: bool,
    id: u64,
}

impl Ee {
    /// kseg0 / kseg1: direct, cached / uncached, always writable.
    pub(crate) fn init_fixed_pages(&mut self) {
        for p in 0x80000u32..0xC0000 {
            let past = if p >= 0xA0000 { P_U } else { 0 };
            self.pages[p as usize] = ((p & 0x1FFFF) << 12) | P_R | P_W | past;
        }
    }

    /// Re-derives the access mode and, when needed, the page table from
    /// Status, EntryHi.ASID and the TLB. Cheap when nothing changed.
    pub(crate) fn sync_map(&mut self) {
        let st = self.r.cop0[reg::STATUS];
        let kernel = st & (status::EXL | status::ERL) != 0 || st & status::KSU == 0;
        self.seg_ok = if kernel {
            0xFF
        } else if st & status::KSU == status::KSU_SUPERVISOR {
            // kuseg (0x0000_0000-0x7FFF_FFFF) + sseg (0xC000_0000-0xDFFF_FFFF)
            0x4F
        } else {
            // user mode (and the reserved KSU = 3, assumption: as user)
            0x0F
        };
        let asid = self.r.cop0[reg::ENTRYHI] & 0xFF;
        let erl = st & status::ERL != 0;
        if self.tlb_dirty && let Some(other) = &mut self.other_erl {
            other.dirty = true;
        }
        if erl != self.map_erl {
            self.map_erl = erl;
            let mut other = self.other_erl.take().unwrap_or_else(|| {
                let mut pages = vec![0u32; 1 << 20].into_boxed_slice();
                pages[0x80000..0xC0000].copy_from_slice(&self.pages[0x80000..0xC0000]);
                Box::new(PageTable { pages, mapped: Vec::new(), asid, dirty: true, id: 0 })
            });
            std::mem::swap(&mut self.pages, &mut other.pages);
            std::mem::swap(&mut self.mapped, &mut other.mapped);
            std::mem::swap(&mut self.map_asid, &mut other.asid);
            std::mem::swap(&mut self.tlb_dirty, &mut other.dirty);
            std::mem::swap(&mut self.map_id, &mut other.id);
            self.other_erl = Some(other);
        }
        if self.tlb_dirty || asid != self.map_asid {
            self.tlb_dirty = false;
            self.map_asid = asid;
            self.rebuild_pages();
        }
    }

    /// Names the contents of the page table: never the same number for two of
    /// them. `None` under Status.ERL, which software sets for a few
    /// instructions at a time.
    #[inline]
    pub fn native_map_id(&self) -> Option<u64> { (!self.map_erl).then_some(self.map_id) }

    fn rebuild_pages(&mut self) {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        self.map_id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        const SCRATCHPAD_SPAN: u32 = 16 << 10;
        for &p in &self.mapped {
            self.pages[p as usize] = 0;
        }
        self.mapped.clear();
        if self.map_erl {
            // Assumption (MIPS R4000 rule, which the EE Core manual
            // follows): with ERL = 1 kuseg is unmapped and uncached,
            // physical = virtual.
            for p in 0..0x80000u32 {
                self.pages[p as usize] = (p << 12) | P_R | P_W | P_U;
                self.mapped.push(p);
            }
        }
        // Lowest index wins when entries overlap (assumption: multiple
        // matches are undefined on hardware); fill from the top down.
        for i in (0..TLB_ENTRIES).rev() {
            let e = self.tlb[i];
            if !(e.g || (e.hi & 0xFF) == self.map_asid) {
                continue;
            }
            let size = e.page_size();
            let base = e.hi & !(e.mask | 0x1FFF);
            let spr = e.scratchpad();
            if spr {
                // An S entry maps the whole 16 KiB scratchpad from its
                // VPN2, whatever PageMask says: the boot ROM writes it
                // with PageMask 0 and uses all 16 KiB (observed).
                let valid = e.lo0 & 2 != 0;
                let dirty = e.lo0 & 4 != 0;
                for k in 0..(SCRATCHPAD_SPAN >> 12) {
                    let page = base.wrapping_add(k << 12) >> 12;
                    if (0x80000..0xC0000).contains(&page) || (self.map_erl && page < 0x80000) {
                        continue;
                    }
                    let ent = if valid {
                        (k << 12) | P_R | P_S | if dirty { P_W } else { 0 }
                    } else {
                        P_INV
                    };
                    if self.pages[page as usize] == 0 {
                        self.mapped.push(page);
                    }
                    self.pages[page as usize] = ent;
                }
                continue;
            }
            for half in 0..2u32 {
                let lo = if half == 0 { e.lo0 } else { e.lo1 };
                // Assumption: an S entry maps the scratchpad over its whole
                // pair, with the V / D bits of EntryLo0, offsets wrapping at
                // 16 KiB ("S is only valid in EntryLo0").
                let flags_from = if spr { e.lo0 } else { lo };
                let valid = flags_from & 2 != 0;
                let dirty = flags_from & 4 != 0;
                let va0 = base.wrapping_add(half * size);
                // Assumption: the PFN's bits below the page size are
                // ignored (the page is aligned to its size).
                let pa0 = ((lo >> 6) & 0xF_FFFF) << 12 & !(size - 1);
                for k in 0..size >> 12 {
                    let va = va0.wrapping_add(k << 12);
                    let page = va >> 12;
                    // kseg0 / kseg1 are never TLB mapped.
                    if (0x80000..0xC0000).contains(&page) {
                        continue;
                    }
                    if self.map_erl && page < 0x80000 {
                        continue;
                    }
                    let ent = if !valid {
                        P_INV
                    } else if spr {
                        (((half * size + (k << 12)) & 0x3FFF) & !0xFFF)
                            | P_R
                            | P_S
                            | if dirty { P_W } else { 0 }
                    } else {
                        (pa0.wrapping_add(k << 12) & !0xFFF)
                            | P_R
                            | if dirty { P_W } else { 0 }
                            | if matches!(lo >> 3 & 7, 2 | 7) { P_U } else { 0 }
                    };
                    if self.pages[page as usize] == 0 {
                        self.mapped.push(page);
                    }
                    self.pages[page as usize] = ent;
                }
            }
        }
    }

    // ---- TLB instructions ----

    /// TLBR: the entry at Index into PageMask / EntryHi / EntryLo0/1.
    pub(crate) fn tlbr(&mut self) {
        let i = (self.r.cop0[reg::INDEX] & 0x3F) as usize;
        if i >= TLB_ENTRIES {
            return; // assumption: an out-of-range index reads nothing
        }
        let e = self.tlb[i];
        let g = e.g as u32;
        let c = &mut self.r.cop0;
        c[reg::PAGEMASK] = e.mask;
        c[reg::ENTRYHI] = e.hi;
        c[reg::ENTRYLO0] = e.lo0 | g;
        c[reg::ENTRYLO1] = e.lo1 | g;
        self.sync_map();
    }

    pub(crate) fn tlb_write(&mut self, i: usize) {
        if i >= TLB_ENTRIES {
            return; // assumption: an out-of-range index writes nothing
        }
        let c = &self.r.cop0;
        let lo0 = c[reg::ENTRYLO0];
        let lo1 = c[reg::ENTRYLO1];
        self.tlb[i] = TlbEntry {
            mask: c[reg::PAGEMASK] & PAGEMASK_BITS,
            hi: c[reg::ENTRYHI] & ENTRYHI_BITS & !(c[reg::PAGEMASK] & PAGEMASK_BITS),
            lo0: lo0 & ENTRYLO0_BITS & !1,
            lo1: lo1 & ENTRYLO1_BITS & !1,
            g: lo0 & lo1 & 1 != 0,
        };
        self.tlb_dirty = true;
        self.sync_map();
    }

    /// TLBP: Index = matching entry, or P (bit 31) set when none.
    pub(crate) fn tlbp(&mut self) {
        let hi = self.r.cop0[reg::ENTRYHI];
        let asid = hi & 0xFF;
        let found = self.tlb.iter().position(|e| e.matches(hi, asid));
        let c = &mut self.r.cop0;
        match found {
            Some(i) => c[reg::INDEX] = i as u32,
            None => c[reg::INDEX] |= 0x8000_0000,
        }
    }
}
