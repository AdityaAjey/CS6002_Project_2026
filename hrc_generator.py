"""
hrc_generator.py
----------------
Generates random HRC instances.

Key feature: the paper uses a popularity-weighted hospital distribution where
the most popular hospital has 5-6x as many applicants as the least popular.
We replicate this with a configurable skew parameter.

New parameters added for extension experiments:
  - cap_distribution: 'uniform', 'skewed', 'power'   (Exp 5)
  - couple_locality:   0.0 (independent) to 1.0 (prefer same hospital)      (Exp 7)
"""

from __future__ import annotations
import random
import math
from hrc_core import Hospital, SingleResident, Couple, HRCInstance


def _popularity_weights(n_hospitals: int, skew: float = 5.5) -> list[float]:
    """
    Linear skew: most popular hospital has `skew` times as many applicants as
    the least popular, uniformly distributed between.
    """
    weights = [1 + (skew - 1) * i / max(n_hospitals - 1, 1) for i in range(n_hospitals)]
    total = sum(weights)
    return [w / total for w in weights]


def _distribute_capacity(n_hospitals: int, total_posts: int,
                          mode: str, rng: random.Random) -> list[int]:
    """
    Distribute total_posts across hospitals.
    mode in {'uniform', 'skewed', 'power'}
    """
    if mode == 'uniform':
        base = total_posts // n_hospitals
        caps = [base] * n_hospitals
        for i in range(total_posts % n_hospitals):
            caps[i] += 1
        return caps

    elif mode == 'skewed':
        # Linear skew matching the paper's description
        weights = _popularity_weights(n_hospitals)
        caps = [max(1, round(w * total_posts)) for w in weights]
        # Adjust to exactly total_posts
        diff = sum(caps) - total_posts
        for i in range(abs(diff)):
            idx = rng.randrange(n_hospitals)
            caps[idx] = max(1, caps[idx] + (1 if diff < 0 else -1))
        return caps

    elif mode == 'power':
        # Power-law: a few hospitals get most posts
        weights = [1.0 / (i + 1) for i in range(n_hospitals)]
        total_w = sum(weights)
        caps = [max(1, round(w / total_w * total_posts)) for w in weights]
        diff = sum(caps) - total_posts
        for i in range(abs(diff)):
            idx = rng.randrange(n_hospitals)
            caps[idx] = max(1, caps[idx] + (1 if diff < 0 else -1))
        return caps

    else:
        raise ValueError(f"Unknown cap_distribution: {mode}")


def generate_instance(
    n_residents: int,
    n_couples: int,
    n_hospitals: int,
    pref_min: int = 3,
    pref_max: int = 5,
    cap_distribution: str = 'skewed',
    pref_correlation: float = 0.0,
    couple_locality: float = 0.0,
    seed: int = None,
) -> HRCInstance:
    """
    Generate one random HRC instance.

    Parameters
    ----------
    n_residents      : total residents (singles = n_residents - 2*n_couples)
    n_couples        : number of couples
    n_hospitals      : number of hospitals
    pref_min/max     : uniform draw for individual preference list length
    cap_distribution : how posts are distributed across hospitals
    pref_correlation : 0 = fully random, 1 = all residents share one global ranking
    couple_locality  : 0 = couple members pick independently, 1 = couple prefers same hospital
    seed             : random seed
    """
    rng = random.Random(seed)
    n_singles = n_residents - 2 * n_couples
    assert n_singles >= 0, "Too many couples for given n_residents"

    total_posts = n_residents  # paper keeps posts == residents
    caps = _distribute_capacity(n_hospitals, total_posts, cap_distribution, rng)

    hospitals = [Hospital(hid=i, capacity=caps[i]) for i in range(n_hospitals)]
    pop_weights = _popularity_weights(n_hospitals)

    # Global "prestige" ranking used when pref_correlation > 0
    global_ranking = list(range(n_hospitals))
    rng.shuffle(global_ranking)

    def draw_hospital_list(length: int, exclude: set = None) -> list[int]:
        """Draw `length` distinct hospitals, biased by popularity + correlation."""
        pool = [h for h in range(n_hospitals) if exclude is None or h not in exclude]
        if len(pool) <= length:
            return pool

        # Blend global ranking with random weights
        mixed_weights = []
        for h in pool:
            rank_pos = global_ranking.index(h)
            global_w = 1.0 - rank_pos / n_hospitals  # 1=best, 0=worst
            random_w = pop_weights[h]
            w = pref_correlation * global_w + (1 - pref_correlation) * random_w
            mixed_weights.append(w)

        total = sum(mixed_weights)
        mixed_weights = [w / total for w in mixed_weights]

        chosen = []
        remaining = list(pool)
        remaining_w = list(mixed_weights)
        for _ in range(min(length, len(remaining))):
            idx = rng.choices(range(len(remaining)), weights=remaining_w, k=1)[0]
            chosen.append(remaining[idx])
            remaining.pop(idx)
            remaining_w.pop(idx)
        return chosen

    # --- Singles ---
    singles = []
    all_single_rids = list(range(n_singles))
    for rid in all_single_rids:
        length = rng.randint(pref_min, min(pref_max, n_hospitals))
        pref = draw_hospital_list(length)
        singles.append(SingleResident(rid=rid, pref_list=pref))

    # --- Couples ---
    couples = []
    couple_rids_start = n_singles
    for cid in range(n_couples):
        r1 = couple_rids_start + 2 * cid
        r2 = couple_rids_start + 2 * cid + 1
        length = rng.randint(pref_min, min(pref_max, n_hospitals))

        joint_pref = []
        for _ in range(length):
            if rng.random() < couple_locality:
                # Prefer same hospital for both members
                h = rng.choices(range(n_hospitals), weights=pop_weights, k=1)[0]
                joint_pref.append((h, h))
            else:
                h1 = draw_hospital_list(1)[0]
                h2 = draw_hospital_list(1)[0]
                joint_pref.append((h1, h2))

        # Remove duplicate pairs while preserving order
        seen = set()
        deduped = []
        for pair in joint_pref:
            if pair not in seen:
                seen.add(pair)
                deduped.append(pair)
        if not deduped:
            h1 = rng.randrange(n_hospitals)
            h2 = rng.randrange(n_hospitals)
            deduped = [(h1, h2)]

        couples.append(Couple(cid=cid, r1=r1, r2=r2, joint_pref=deduped))

    # --- Hospital preference lists (over all acceptable residents) ---
    all_rids = all_single_rids + [r for c in couples for r in [c.r1, c.r2]]

    for h in hospitals:
        # Hospitals find acceptable all residents who listed them
        acceptable = []
        for s in singles:
            if h.hid in s.pref_list:
                acceptable.append(s.rid)
        for c in couples:
            for hp, hq in c.joint_pref:
                if hp == h.hid and c.r1 not in acceptable:
                    acceptable.append(c.r1)
                if hq == h.hid and c.r2 not in acceptable:
                    acceptable.append(c.r2)

        rng.shuffle(acceptable)
        h.pref_list = acceptable

    return HRCInstance(singles=singles, couples=couples, hospitals=hospitals)
