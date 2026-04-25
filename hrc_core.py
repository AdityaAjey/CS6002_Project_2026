"""
hrc_core.py
-----------

Blocking-pair definition follows McDermid & Manlove (2010) / Definition 1 in the
paper exactly, including all sub-cases of Type-3 (couple + same hospital).
"""

from __future__ import annotations
import random
import itertools
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Hospital:
    hid: int          # 0-indexed
    capacity: int
    # pref_list[rank] = resident_id  (0-indexed, best first)
    pref_list: list[int] = field(default_factory=list)

    def rank_of(self, rid: int) -> Optional[int]:
        """Return 0-based rank (lower = better) or None if not on list."""
        try:
            return self.pref_list.index(rid)
        except ValueError:
            return None


@dataclass
class SingleResident:
    rid: int
    # pref_list[rank] = hospital_id (best first)
    pref_list: list[int] = field(default_factory=list)


@dataclass
class Couple:
    cid: int          # couple index
    r1: int           # resident ids
    r2: int
    # joint preference list: list of (h1_id, h2_id) tuples, best first
    joint_pref: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class HRCInstance:
    singles: list[SingleResident]
    couples: list[Couple]
    hospitals: list[Hospital]

    # pre-built lookup: rid -> SingleResident or Couple membership
    def _build_lookups(self):
        self._single_by_rid: dict[int, SingleResident] = {s.rid: s for s in self.singles}
        self._couple_by_rid: dict[int, Couple] = {}
        for c in self.couples:
            self._couple_by_rid[c.r1] = c
            self._couple_by_rid[c.r2] = c

    def __post_init__(self):
        self._build_lookups()

    @property
    def all_rids(self):
        rids = [s.rid for s in self.singles]
        for c in self.couples:
            rids += [c.r1, c.r2]
        return rids


# ---------------------------------------------------------------------------
# Matching representation
# ---------------------------------------------------------------------------

class Matching:
    """
    assignment: rid -> hid  (or None if unassigned)
    """
    def __init__(self, inst: HRCInstance):
        self.inst = inst
        self.assignment: dict[int, Optional[int]] = {r: None for r in inst.all_rids}

    def assign(self, rid: int, hid: int):
        self.assignment[rid] = hid

    def unassign(self, rid: int):
        self.assignment[rid] = None

    def assignees(self, hid: int) -> list[int]:
        return [r for r, h in self.assignment.items() if h == hid]

    def size(self) -> int:
        return sum(1 for h in self.assignment.values() if h is not None)

    def copy(self) -> "Matching":
        m = Matching(self.inst)
        m.assignment = dict(self.assignment)
        return m


# ---------------------------------------------------------------------------
# Blocking-pair detection (Definition 1 verbatim)
# ---------------------------------------------------------------------------

def _hosp_would_prefer(h: Hospital, rid: int, matching: Matching) -> bool:
    """
    True if hospital h is undersubscribed OR prefers rid to at least one assignee.
    rid must be acceptable to h.
    """
    assignees = matching.assignees(h.hid)
    if len(assignees) < h.capacity:
        return True
    r_rank = h.rank_of(rid)
    if r_rank is None:
        return False
    return any(h.rank_of(a) is None or h.rank_of(a) > r_rank for a in assignees)


def _hosp_would_prefer_exc(h: Hospital, rid: int, exc: int, matching: Matching) -> bool:
    """
    Like _hosp_would_prefer but ignores `exc` from h's current assignees.
    Used for Type-2 blocking pairs.
    """
    assignees = [a for a in matching.assignees(h.hid) if a != exc]
    if len(assignees) < h.capacity:
        return True
    r_rank = h.rank_of(rid)
    if r_rank is None:
        return False
    return any(h.rank_of(a) is None or h.rank_of(a) > r_rank for a in assignees)


def compute_blocking_pairs(inst: HRCInstance, matching: Matching) -> list[tuple]:
    """
    Return list of blocking pair descriptors.
    Each descriptor is a tuple whose first element indicates the type.
    """
    bps = []
    hosp = {h.hid: h for h in inst.hospitals}

    # --- Type 1: single resident ri and hospital hj ---
    for s in inst.singles:
        assigned_hid = matching.assignment[s.rid]
        for pos, hid in enumerate(s.pref_list):
            h = hosp[hid]
            # ri must prefer hj to current assignment (or be unassigned)
            if assigned_hid is not None:
                try:
                    cur_pos = s.pref_list.index(assigned_hid)
                    if cur_pos <= pos:
                        continue  # already assigned to something at least as good
                except ValueError:
                    pass  # assigned to hospital not on pref list (shouldn't happen)
            if h.rank_of(s.rid) is None:
                continue  # h finds ri unacceptable
            if _hosp_would_prefer(h, s.rid, matching):
                bps.append(('T1', s.rid, hid))

    # --- Type 2 and 3: couples ---
    for c in inst.couples:
        asgn1 = matching.assignment[c.r1]
        asgn2 = matching.assignment[c.r2]
        couple_unassigned = (asgn1 is None and asgn2 is None)

        for pos, (hp_id, hq_id) in enumerate(c.joint_pref):
            hp = hosp[hp_id]
            hq = hosp[hq_id]

            # Does (c) prefer (hp, hq) to current assignment?
            if not couple_unassigned:
                try:
                    cur_pos = c.joint_pref.index((asgn1, asgn2))
                    if cur_pos <= pos:
                        continue
                except ValueError:
                    pass  # currently assigned to a pair not in joint pref — treat as unacceptable

            # Check if hp/hq find r1/r2 acceptable
            r1_acceptable_hp = hp.rank_of(c.r1) is not None
            r2_acceptable_hq = hq.rank_of(c.r2) is not None

            # Type 2a: hq_id == asgn2, and hp blocks with r1
            if hq_id == asgn2 and r1_acceptable_hp:
                if _hosp_would_prefer_exc(hp, c.r1, c.r2 if hp_id == hq_id else -1, matching):
                    bps.append(('T2a', c.cid, pos))
                    continue

            # Type 2b: hp_id == asgn1, and hq blocks with r2
            if hp_id == asgn1 and r2_acceptable_hq:
                if _hosp_would_prefer_exc(hq, c.r2, c.r1 if hp_id == hq_id else -1, matching):
                    bps.append(('T2b', c.cid, pos))
                    continue

            # Type 3: couple unassigned or prefers (hp, hq), both acceptable
            if not (r1_acceptable_hp and r2_acceptable_hq):
                continue

            if hp_id != hq_id:
                # Type 3a: different hospitals
                hp_ok = _hosp_would_prefer(hp, c.r1, matching)
                hq_ok = _hosp_would_prefer(hq, c.r2, matching)
                if hp_ok and hq_ok:
                    bps.append(('T3a', c.cid, pos))
            else:
                # Type 3b/c/d: same hospital h = hp = hq
                h = hp
                assignees = matching.assignees(h.hid)
                free = h.capacity - len(assignees)
                r1_rank = h.rank_of(c.r1)
                r2_rank = h.rank_of(c.r2)

                if free >= 2:
                    # Type 3b
                    bps.append(('T3b', c.cid, pos))
                elif free == 1:
                    # Type 3c: one free post and h prefers at least one of r1,r2 to some assignee
                    worst_rank = max((h.rank_of(a) for a in assignees if h.rank_of(a) is not None), default=None)
                    if worst_rank is not None and (r1_rank < worst_rank or r2_rank < worst_rank):
                        bps.append(('T3c', c.cid, pos))
                else:
                    # Type 3d: h full; prefers r1 to some rs, and prefers r2 to some rt != rs
                    better_than_r1 = [a for a in assignees if h.rank_of(a) is not None and h.rank_of(a) < r1_rank]
                    displaced_by_r1 = [a for a in assignees if a not in better_than_r1]
                    if displaced_by_r1:
                        rs = displaced_by_r1[0]
                        remaining = [a for a in assignees if a != rs]
                        better_than_r2_in_remaining = [a for a in remaining if h.rank_of(a) is not None and h.rank_of(a) < r2_rank]
                        displaced_by_r2 = [a for a in remaining if a not in better_than_r2_in_remaining]
                        if displaced_by_r2:
                            bps.append(('T3d', c.cid, pos))

    return bps


