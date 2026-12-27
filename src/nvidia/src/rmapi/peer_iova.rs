//! The IOMMU mappings of a peer GPU's BAR1 window for PCIe P2P (stock divergence SD-3520).
//!
//! A GPU whose PCIe requests an IOMMU translates cannot reach another GPU's BAR at its CPU physical address: the
//! peer's window has to be mapped into the accessing GPU's IOMMU domain first (Linux `dma_map_resource`), as stock's
//! `nv_dma_map_peer` does (open-gpu-kernel-modules `kernel-open/nvidia/nv-dma.c`). This table keeps one such mapping
//! per accessing GPU and peer window, made on first use and released when the accessing GPU ends (or the owner is
//! removed). It holds no lock of its own: the kernel keeps it under the RM API node lock.

/// The window of `owner`'s BAR that `local` accesses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerWindow {
    /// The GPU whose engines access the window, and whose IOMMU domain the mapping is made in.
    pub local: u32,
    /// The GPU whose BAR the window is.
    pub owner: u32,
    /// Opaque device handles of both GPUs for the mapper (the kernel's `struct nv_rs_pci` leases).
    pub local_dev: usize,
    pub owner_dev: usize,
    /// CPU physical address and size of the window.
    pub phys: u64,
    pub size: u64,
}

impl PeerWindow {
    /// Whether `other` names the same window for the same accessing GPU. Field by field, so no compare of the whole
    /// struct is lowered to a `memcmp` call in the kernel object.
    fn same(&self, other: &PeerWindow) -> bool {
        self.local == other.local
            && self.owner == other.owner
            && self.local_dev == other.local_dev
            && self.owner_dev == other.owner_dev
            && self.phys == other.phys
            && self.size == other.size
    }
}

/// One window as the table holds it: the bus address `local` uses for its first byte, or a failed mapping, which is
/// not tried again until `local` ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerIovaMap {
    pub window: PeerWindow,
    pub iova: Option<u64>,
}

/// Makes and removes the mappings; the kernel's goes through the Linux DMA API.
pub trait PeerWindowMapper {
    /// Maps `window` for its accessing GPU's DMA: the bus address of its first byte, or a negative errno.
    fn map(&mut self, window: &PeerWindow) -> Result<u64, i32>;
    /// Unmaps a mapping that `map` made.
    fn unmap(&mut self, window: &PeerWindow, iova: u64);
}

/// Windows the table holds at most; a window past them is refused (no P2P through it).
pub const PEER_IOVA_SLOTS: usize = 64;

pub struct PeerIovaTable {
    slots: [Option<PeerIovaMap>; PEER_IOVA_SLOTS],
}

impl Default for PeerIovaTable {
    fn default() -> Self {
        Self::new()
    }
}

impl PeerIovaTable {
    pub const fn new() -> Self {
        Self {
            slots: [None; PEER_IOVA_SLOTS],
        }
    }

    /// The bus address at which `window.local` reaches `len` bytes at `off` of `window`, `None` outside the window.
    ///
    /// Without a translating IOMMU in front of the accessing GPU (`translating` false) that is the CPU physical address,
    /// and nothing is mapped. Otherwise the window is mapped on first use and the address is in the mapping; `None` when
    /// the mapping failed (now or before) or the table is full.
    pub fn bus_addr<M: PeerWindowMapper>(
        &mut self,
        mapper: &mut M,
        window: &PeerWindow,
        translating: bool,
        off: u64,
        len: u64,
    ) -> Option<u64> {
        let end = off.checked_add(len)?;
        if window.size == 0 || end > window.size {
            return None;
        }
        if !translating {
            return window.phys.checked_add(off);
        }
        let base = match self.find(window) {
            Some(map) => map.iova?,
            None => {
                let slot = self.slots.iter().position(Option::is_none)?;
                let iova = mapper.map(window).ok();
                self.slots[slot] = Some(PeerIovaMap {
                    window: *window,
                    iova,
                });
                iova?
            }
        };
        base.checked_add(off)
    }

    /// The table's entry for `window`.
    pub fn find(&self, window: &PeerWindow) -> Option<PeerIovaMap> {
        self.slots
            .iter()
            .flatten()
            .find(|map| map.window.same(window))
            .copied()
    }

    /// Unmaps and forgets every window `local` accesses: it ends, and its engines no longer use them. The number of
    /// mappings unmapped.
    pub fn release_local<M: PeerWindowMapper>(&mut self, mapper: &mut M, local: u32) -> usize {
        self.release_where(mapper, |window| window.local == local)
    }

    /// Unmaps and forgets every window of `owner`'s BAR: it is removed, and its BAR may go to another device.
    pub fn release_owner<M: PeerWindowMapper>(&mut self, mapper: &mut M, owner: u32) -> usize {
        self.release_where(mapper, |window| window.owner == owner)
    }

    /// Unmaps and forgets every window (module unload).
    pub fn release_all<M: PeerWindowMapper>(&mut self, mapper: &mut M) -> usize {
        self.release_where(mapper, |_| true)
    }

    /// Entries in use, failed ones included.
    pub fn len(&self) -> usize {
        self.slots.iter().flatten().count()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn release_where<M: PeerWindowMapper>(
        &mut self,
        mapper: &mut M,
        matches: impl Fn(&PeerWindow) -> bool,
    ) -> usize {
        let mut unmapped = 0;
        for slot in self.slots.iter_mut() {
            let Some(map) = *slot else {
                continue;
            };
            if !matches(&map.window) {
                continue;
            }
            *slot = None;
            if let Some(iova) = map.iova {
                mapper.unmap(&map.window, iova);
                unmapped += 1;
            }
        }
        unmapped
    }
}

#[cfg(test)]
mod tests {
    extern crate alloc;
    use super::*;
    use alloc::vec::Vec;

    #[derive(Default)]
    struct Recorder {
        maps: Vec<PeerWindow>,
        unmaps: Vec<(PeerWindow, u64)>,
        fail: Option<i32>,
        next: u64,
    }

    impl PeerWindowMapper for Recorder {
        fn map(&mut self, window: &PeerWindow) -> Result<u64, i32> {
            self.maps.push(*window);
            if let Some(errno) = self.fail {
                return Err(errno);
            }
            self.next += 0x10_0000_0000;
            Ok(self.next)
        }
        fn unmap(&mut self, window: &PeerWindow, iova: u64) {
            self.unmaps.push((*window, iova));
        }
    }

    const PHYS: u64 = 0x60_0000_0000;
    const SIZE: u64 = 0x6_0000_0000;

    fn window(local: u32, owner: u32) -> PeerWindow {
        PeerWindow {
            local,
            owner,
            local_dev: 0x1000 + local as usize,
            owner_dev: 0x1000 + owner as usize,
            phys: PHYS,
            size: SIZE,
        }
    }

    #[test]
    fn without_a_translating_iommu_the_address_is_the_physical_one_and_nothing_is_mapped() {
        let (mut table, mut m) = (PeerIovaTable::new(), Recorder::default());
        let w = window(1, 2);
        assert_eq!(
            table.bus_addr(&mut m, &w, false, 0x20_0000, 0x1000),
            Some(PHYS + 0x20_0000)
        );
        assert_eq!(
            table.bus_addr(&mut m, &w, false, SIZE - 0x1000, 0x1000),
            Some(PHYS + SIZE - 0x1000)
        );
        assert_eq!(
            table.bus_addr(&mut m, &w, false, SIZE - 0x1000, 0x2000),
            None
        );
        assert!(m.maps.is_empty() && table.is_empty());
    }

    #[test]
    fn a_translated_window_is_mapped_once_and_addressed_through_the_mapping() {
        let (mut table, mut m) = (PeerIovaTable::new(), Recorder::default());
        let w = window(1, 2);
        assert_eq!(
            table.bus_addr(&mut m, &w, true, 0x1000, 0x1000),
            Some(0x10_0000_1000)
        );
        assert_eq!(
            table.bus_addr(&mut m, &w, true, 0x20_0000, 0x20_0000),
            Some(0x10_0020_0000)
        );
        assert_eq!(m.maps, [w]);
        // the other direction is a mapping of its own, in the other GPU's domain
        let back = window(2, 1);
        assert_eq!(
            table.bus_addr(&mut m, &back, true, 0, 0x1000),
            Some(0x20_0000_0000)
        );
        assert_eq!(m.maps, [w, back]);
        assert_eq!(table.len(), 2);
    }

    #[test]
    fn a_range_outside_the_window_maps_nothing() {
        let (mut table, mut m) = (PeerIovaTable::new(), Recorder::default());
        let w = window(1, 2);
        assert_eq!(table.bus_addr(&mut m, &w, true, SIZE, 0x1000), None);
        assert_eq!(table.bus_addr(&mut m, &w, true, u64::MAX, 2), None);
        let empty = PeerWindow { size: 0, ..w };
        assert_eq!(table.bus_addr(&mut m, &empty, true, 0, 0), None);
        assert!(m.maps.is_empty() && table.is_empty());
    }

    #[test]
    fn a_failed_mapping_is_not_tried_again_until_the_gpu_ends() {
        let (mut table, mut m) = (
            PeerIovaTable::new(),
            Recorder {
                fail: Some(-12),
                ..Recorder::default()
            },
        );
        let w = window(1, 2);
        assert_eq!(table.bus_addr(&mut m, &w, true, 0, 0x1000), None);
        assert_eq!(table.bus_addr(&mut m, &w, true, 0x1000, 0x1000), None);
        assert_eq!(m.maps.len(), 1);
        // nothing to unmap, but the entry goes
        assert_eq!(table.release_local(&mut m, 1), 0);
        assert!(m.unmaps.is_empty() && table.is_empty());
        m.fail = None;
        assert_eq!(
            table.bus_addr(&mut m, &w, true, 0, 0x1000),
            Some(0x10_0000_0000)
        );
        assert_eq!(m.maps.len(), 2);
    }

    #[test]
    fn a_window_that_changed_is_mapped_anew() {
        let (mut table, mut m) = (PeerIovaTable::new(), Recorder::default());
        let w = window(1, 2);
        let moved = PeerWindow {
            phys: PHYS + SIZE,
            ..w
        };
        let other_lease = PeerWindow {
            local_dev: 0x9999,
            ..w
        };
        assert_eq!(
            table.bus_addr(&mut m, &w, true, 0, 0x1000),
            Some(0x10_0000_0000)
        );
        assert_eq!(
            table.bus_addr(&mut m, &moved, true, 0, 0x1000),
            Some(0x20_0000_0000)
        );
        assert_eq!(
            table.bus_addr(&mut m, &other_lease, true, 0, 0x1000),
            Some(0x30_0000_0000)
        );
        assert_eq!(table.len(), 3);
    }

    #[test]
    fn the_end_of_the_accessing_gpu_unmaps_its_windows_only() {
        let (mut table, mut m) = (PeerIovaTable::new(), Recorder::default());
        let (ab, ba, cb) = (window(1, 2), window(2, 1), window(3, 2));
        for w in [ab, ba, cb] {
            assert!(table.bus_addr(&mut m, &w, true, 0, 0x1000).is_some());
        }
        assert_eq!(table.release_local(&mut m, 2), 1);
        assert_eq!(m.unmaps, [(ba, 0x20_0000_0000)]);
        assert_eq!(
            table.find(&ab).and_then(|map| map.iova),
            Some(0x10_0000_0000)
        );
        assert!(table.find(&ba).is_none());
        // removing an owner unmaps every window of its BAR, whoever accessed it
        assert_eq!(table.release_owner(&mut m, 2), 2);
        assert_eq!(m.unmaps[1..], [(ab, 0x10_0000_0000), (cb, 0x30_0000_0000)]);
        assert!(table.is_empty());
        assert_eq!(table.release_local(&mut m, 1), 0);
    }

    #[test]
    fn release_all_unmaps_everything_once() {
        let (mut table, mut m) = (PeerIovaTable::new(), Recorder::default());
        for (local, owner) in [(1, 2), (2, 1)] {
            assert!(table
                .bus_addr(&mut m, &window(local, owner), true, 0, 1)
                .is_some());
        }
        assert_eq!(table.release_all(&mut m), 2);
        assert_eq!(table.release_all(&mut m), 0);
        assert_eq!(m.unmaps.len(), 2);
    }

    #[test]
    fn a_full_table_refuses_a_new_window_without_mapping_it() {
        let (mut table, mut m) = (PeerIovaTable::new(), Recorder::default());
        for owner in 0..PEER_IOVA_SLOTS as u32 {
            assert!(table
                .bus_addr(&mut m, &window(100, owner), true, 0, 1)
                .is_some());
        }
        let maps = m.maps.len();
        assert_eq!(table.bus_addr(&mut m, &window(101, 1), true, 0, 1), None);
        assert_eq!(m.maps.len(), maps);
        // a window it holds still answers
        assert!(table
            .bus_addr(&mut m, &window(100, 3), true, 0, 1)
            .is_some());
    }
}
