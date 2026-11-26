"""
vmem.py - Paging and virtual-memory simulator (SLO3.5)

Contains
  * simulate_page_replacement() : FIFO / LRU / OPT (Belady's optimal) on a
                                  page-reference string -> page-fault count
  * to_page_refs()              : byte addresses -> page-number reference string
  * VirtualMemory               : page table + small TLB + demand paging with
                                  FIFO or LRU frame replacement and full
                                  virtual -> physical address translation
"""

from collections import OrderedDict
import bisect


# --------------------------------------------------------------------------
def to_page_refs(addresses, page_size):
    """Convert byte addresses to page numbers, dropping consecutive repeats
    (a repeat can never fault, so FIFO/LRU/OPT fault counts are unchanged)."""
    refs, last = [], None
    for a in addresses:
        p = a // page_size
        if p != last:
            refs.append(p)
            last = p
    return refs


def simulate_page_replacement(refs, frames, policy="FIFO", record=False):
    """
    refs   : list of virtual page numbers
    frames : number of physical frames
    policy : FIFO, LRU or OPT
    Returns number of page faults (and a step-by-step log if record=True).
    """
    policy = policy.upper()
    resident = OrderedDict()          # first item = next FIFO/LRU victim
    faults, log = 0, []

    if policy == "OPT":
        positions = {}
        for i, p in enumerate(refs):
            positions.setdefault(p, []).append(i)

    for i, p in enumerate(refs):
        if p in resident:
            fault = False
            if policy == "LRU":
                resident.move_to_end(p)
        else:
            fault = True
            faults += 1
            if len(resident) >= frames:
                if policy == "OPT":     # evict page used farthest in the future
                    victim, far = None, -1
                    for q in resident:
                        lst = positions[q]
                        k = bisect.bisect_right(lst, i)
                        nxt = lst[k] if k < len(lst) else float("inf")
                        if nxt > far:
                            victim, far = q, nxt
                    del resident[victim]
                else:                   # FIFO and LRU both evict the first item
                    resident.popitem(last=False)
            resident[p] = None
        if record:
            log.append((p, fault, list(resident)))
    return (faults, log) if record else faults


# --------------------------------------------------------------------------
class VirtualMemory:
    """Demand-paged virtual memory with a TLB."""

    def __init__(self, page_size=256, num_frames=8, policy="LRU", tlb_entries=4):
        policy = policy.upper()
        if policy not in ("FIFO", "LRU"):
            raise ValueError("VirtualMemory supports FIFO or LRU")
        self.page_size = page_size
        self.num_frames = num_frames
        self.policy = policy
        self.tlb_entries = tlb_entries

        self.page_table = {}                    # vpn -> frame (resident pages)
        self.order = OrderedDict()              # replacement order of resident vpns
        self.free_frames = list(range(num_frames))
        self.tlb = OrderedDict()                # vpn -> frame (LRU)

        self.accesses = self.tlb_hits = self.pt_hits = self.page_faults = 0

    def translate(self, vaddr):
        """Return (physical_address, event) where event is
        'TLB HIT', 'PAGE TABLE HIT' or 'PAGE FAULT'."""
        self.accesses += 1
        vpn, offset = divmod(vaddr, self.page_size)

        if vpn in self.tlb:
            self.tlb_hits += 1
            self.tlb.move_to_end(vpn)
            event, frame = "TLB HIT", self.tlb[vpn]
        elif vpn in self.page_table:
            self.pt_hits += 1
            frame = self.page_table[vpn]
            self._tlb_insert(vpn, frame)
            event = "PAGE TABLE HIT"
        else:
            self.page_faults += 1
            frame = self._handle_fault(vpn)
            self._tlb_insert(vpn, frame)
            event = "PAGE FAULT"

        if self.policy == "LRU":                # touch on every reference
            self.order.move_to_end(vpn)
        return frame * self.page_size + offset, event

    def _handle_fault(self, vpn):
        if self.free_frames:
            frame = self.free_frames.pop(0)
        else:
            victim, _ = self.order.popitem(last=False)
            frame = self.page_table.pop(victim)
            self.tlb.pop(victim, None)          # keep TLB consistent
        self.page_table[vpn] = frame
        self.order[vpn] = None
        return frame

    def _tlb_insert(self, vpn, frame):
        if len(self.tlb) >= self.tlb_entries:
            self.tlb.popitem(last=False)
        self.tlb[vpn] = frame

    def run(self, addresses):
        for a in addresses:
            self.translate(a)
        return self

    @property
    def fault_rate(self):
        return self.page_faults / self.accesses if self.accesses else 0.0

    @property
    def tlb_hit_rate(self):
        return self.tlb_hits / self.accesses if self.accesses else 0.0

    def stats(self):
        return {"accesses": self.accesses, "tlb_hits": self.tlb_hits,
                "page_table_hits": self.pt_hits, "page_faults": self.page_faults,
                "fault_rate": self.fault_rate, "tlb_hit_rate": self.tlb_hit_rate}


if __name__ == "__main__":
    s = [1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5]
    for f in (3, 4):
        print(f"FIFO with {f} frames:", simulate_page_replacement(s, f, "FIFO"), "faults")
