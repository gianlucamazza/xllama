# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT

from collections import OrderedDict
import copy
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import moe_cache_policies as policies  # noqa: E402
import moe_trace  # noqa: E402

COMPLETE = ROOT / "docs/research/evidence/2026-11-16-moe-24b-console"
PARTIAL = ROOT / "docs/research/evidence/2026-11-16-moe-8b-console"
UNIT = {"a": 1, "b": 1, "c": 1, "d": 1}


def frames_of(*frames, sizes=UNIT):
    return [[(key, sizes[key]) for key in frame] for frame in frames]


def run(policy, frames, capacity, mode="slots", **options):
    result = policies.simulate(policy, frames, capacity, mode, **options)
    return result["hits"], result["evictions"]


def simulate(policy, frames, capacity, mode="slots", leases=0):
    # Integer keys of random traces fall into three partitions for role-lru.
    options = {"partition": lambda key: key % 3} if policy == "role-lru" else {}
    return policies.simulate(policy, frames, capacity, mode, leases, **options)


def random_frames(seed, universe=12, frames=30, per_frame=5):
    rng = random.Random(seed)
    sizes = {key: rng.choice((1, 2, 3)) for key in range(universe)}
    weights = [1.0 / (rank + 1) for rank in range(universe)]
    return [[(key, sizes[key]) for key in rng.choices(range(universe), weights, k=per_frame)]
            for _ in range(frames)]


def reference_lru(frames, slots):
    cache, hits = OrderedDict(), 0
    for frame in frames:
        for key, _ in frame:
            if key in cache:
                hits += 1
                cache.move_to_end(key)
            else:
                if len(cache) == slots:
                    cache.popitem(last=False)
                cache[key] = None
    return hits


class HandComputedTraces(unittest.TestCase):
    # a b a c b a on two slots, one frame per request.
    RECENCY = frames_of(*"abacba")
    # a a b c d a: a reused, then a scan of new keys.
    SCAN = frames_of(*"aabcda")

    def test_lru(self):
        self.assertEqual(run("lru", self.RECENCY, 2), (1, 3))
        self.assertEqual(run("lru", self.SCAN, 2), (1, 3))

    def test_belady(self):
        # At c: next uses a@5, b@4, so a goes; b then hits.
        self.assertEqual(run("belady", self.RECENCY, 2), (2, 2))
        self.assertEqual(run("belady", self.SCAN, 2), (2, 2))

    def test_lfu_decay(self):
        # Slow decay: a has count 2 when c arrives, so b (count 1) is the victim, then c.
        self.assertEqual(run("lfu-decay", self.RECENCY, 2, half_life=10**9), (2, 2))
        # Half-life of one request: when b returns at t=4, a's count (1.25 at t=2) has decayed
        # to 0.31 and c's (1 at t=3) to 0.5, so a goes and the final a misses.
        self.assertEqual(run("lfu-decay", self.RECENCY, 2, half_life=1), (1, 3))

    def test_arc(self):
        # c ghosts b into B1; the B1 hit on b raises p and ghosts a; the B2 hit on a lowers p.
        self.assertEqual(run("arc", self.RECENCY, 2), (1, 3))
        # a reaches T2 on its second use; the scan b, c, d only cycles through T1.
        self.assertEqual(run("arc", self.SCAN, 2), (2, 2))

    def test_w_tinylfu(self):
        # Window 1, main 1. a (count 2) is admitted to main; b, c and d (count 1) each lose
        # the admission contest against a and leave from the window; a then hits in main.
        self.assertEqual(run("w-tinylfu", self.SCAN, 2), (2, 2))

    def test_role_lru(self):
        # Partitions 0 (keys 1-3) and 1 (key 11), target 1.5 slots each on three slots.
        # At 3, partition 0 holds two slots, so its LRU key 1 goes and 11 stays.
        trace = [[(key, 1)] for key in (11, 1, 2, 3, 11)]
        self.assertEqual(run("role-lru", trace, 3, partition=lambda key: key // 10), (1, 1))
        self.assertEqual(run("lru", trace, 3), (0, 2))

    def test_byte_and_request_hit_rates_differ(self):
        trace = frames_of(*"abb", sizes={"a": 3, "b": 1})
        result = policies.simulate("lru", trace, 2)
        self.assertEqual((result["hits"], result["hit_bytes"], result["requested_bytes"]), (1, 1, 5))
        self.assertAlmostEqual(result["request_hit_rate"], 1 / 3)
        self.assertAlmostEqual(result["byte_hit_rate"], 1 / 5)
        self.assertAlmostEqual(result["missed_bytes_per_token"], 4 / 3)

    def test_byte_budget_evicts_by_length(self):
        trace = frames_of(*"abca", sizes={"a": 3, "b": 1, "c": 1})
        # Four bytes: c needs a's three bytes back; a then needs b's byte.
        self.assertEqual(run("lru", trace, 4, "bytes"), (0, 2))
        # Five bytes hold everything.
        self.assertEqual(run("lru", trace, 5, "bytes"), (1, 0))


class LeaseSemantics(unittest.TestCase):
    def test_one_slot_works_only_without_leases(self):
        trace = [[(1, 1), (2, 1)]]
        self.assertEqual(run("lru", trace, 1), (0, 1))
        for policy in policies.POLICIES:
            with self.subTest(policy=policy), self.assertRaises(policies.PinnedCapacityError):
                simulate(policy, trace, 1, leases=1)

    def test_frame_leases_end_at_the_frame(self):
        self.assertEqual(run("lru", frames_of("ab", "cd"), 2, leases="frame"), (0, 2))
        with self.assertRaises(policies.PinnedCapacityError):
            policies.simulate("lru", frames_of("abc"), 2, leases="frame")

    def test_lease_forbids_the_belady_victim(self):
        # At c, Belady wants b (never reused), but b's lease is still held.
        trace = frames_of("abc", "a")
        self.assertEqual(run("belady", trace, 2), (1, 1))
        self.assertEqual(run("belady", trace, 2, leases=1), (0, 2))
        result = policies.simulate("belady", trace, 2, leases=1)
        self.assertFalse(result["exact_optimum"])

    def test_lru_never_evicts_its_previous_request(self):
        # The previous request is always most recent, so one held lease leaves LRU unchanged.
        for seed in range(20):
            frames = random_frames(seed)
            for slots in (2, 3, 5):
                self.assertEqual(run("lru", frames, slots), run("lru", frames, slots, leases=1))


class BudgetEdges(unittest.TestCase):
    def test_invalid_budgets_rejected(self):
        trace = frames_of(*"ab", sizes={"a": 3, "b": 1})
        for capacity in (0, -1, 1.5):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                policies.simulate("lru", trace, capacity)
        with self.assertRaisesRegex(ValueError, "exceeds the cache budget"):
            policies.simulate("lru", trace, 2, "bytes")
        with self.assertRaises(ValueError):
            policies.simulate("lru", trace, 2, leases=-1)
        with self.assertRaises(ValueError):
            policies.simulate("nope", trace, 2)
        with self.assertRaisesRegex(ValueError, "changed"):
            policies.simulate("lru", [[("a", 1), ("a", 2)]], 2)

    def test_working_set_budget_has_only_compulsory_misses(self):
        frames = random_frames(7)
        distinct = {key: size for frame in frames for key, size in frame}
        requests = sum(len(frame) for frame in frames)
        for policy in policies.POLICIES:
            for mode, capacity in (("slots", len(distinct)), ("bytes", sum(distinct.values()))):
                with self.subTest(policy=policy, mode=mode):
                    result = simulate(policy, frames, capacity, mode, leases="frame")
                    self.assertEqual((result["misses"], result["evictions"]), (len(distinct), 0))
                    self.assertEqual(result["hits"], requests - len(distinct))


class Properties(unittest.TestCase):
    def test_lru_matches_a_plain_reference(self):
        for seed in range(30):
            frames = random_frames(seed)
            for slots in range(1, 13):
                self.assertEqual(policies.simulate("lru", frames, slots)["hits"],
                                 reference_lru(frames, slots))

    def test_belady_bounds_every_policy_on_slots(self):
        for seed in range(25):
            frames = random_frames(seed)
            for slots in range(1, 13):
                best = policies.simulate("belady", frames, slots)["hits"]
                for policy in policies.POLICIES:
                    with self.subTest(seed=seed, slots=slots, policy=policy):
                        self.assertLessEqual(simulate(policy, frames, slots)["hits"], best)

    def test_belady_on_bytes_is_only_a_heuristic(self):
        # Furthest-next-use ignores slice length; here in-cache LFU keeps more keys.
        frames = random_frames(3)
        belady = simulate("belady", frames, 5, "bytes")
        self.assertFalse(belady["exact_optimum"])
        self.assertGreater(simulate("lfu-decay", frames, 5, "bytes")["hits"], belady["hits"])

    def test_upper_bounds_hold_for_every_budget_mode_and_lease(self):
        for seed in range(12):
            frames = random_frames(seed)
            for mode, budgets in (("slots", range(1, 13)), ("bytes", range(3, 30, 2))):
                for capacity in budgets:
                    for leases in (0, 1, 2, "frame"):
                        bound = policies.upper_bounds(frames, capacity, mode, leases)
                        for policy in policies.POLICIES:
                            try:
                                result = simulate(policy, frames, capacity, mode, leases)
                            except policies.PinnedCapacityError:
                                continue
                            with self.subTest(seed=seed, mode=mode, capacity=capacity,
                                              leases=leases, policy=policy):
                                self.assertLessEqual(result["hits"], bound["request_hits"])
                                self.assertLessEqual(result["hit_bytes"], bound["hit_bytes"])

    def test_deterministic_and_independent_of_key_spelling(self):
        frames = random_frames(3, universe=40, frames=80, per_frame=7)
        spelled = [[((key // 8, key % 8), size) for key, size in frame] for frame in frames]
        for policy in policies.POLICIES:
            options = {"partition": lambda key: key // 8} if policy == "role-lru" else {}
            first = policies.simulate(policy, frames, 9, **options)
            again = policies.simulate(policy, copy.deepcopy(frames), 9, **options)
            tuples = policies.simulate(policy, spelled, 9)
            with self.subTest(policy=policy):
                self.assertEqual(first, again)
                self.assertEqual(first, tuples)


class TraceV2(unittest.TestCase):
    def setUp(self):
        self.trace = (COMPLETE / "b512.trace.bin").read_bytes()

    def test_v1_to_v2_keeps_route_counts_and_phases(self):
        document = moe_trace.v1_to_v2(self.trace, prompt_frames=48)
        self.assertEqual(document["schema"], "xllama-moe-route-trace-v2")
        self.assertEqual(document["model"]["sha256"][:8], "d3334405")
        frames = document["frames"]
        self.assertEqual(len(frames), 246)
        self.assertEqual([frame["phase"] for frame in frames].count("prefill"), 48)
        self.assertEqual(sum(len(frame["requests"]) for frame in frames), 112176)
        self.assertEqual(sum(frame["recorded"]["misses"] for frame in frames), 72846)
        self.assertEqual(sum(frame["recorded"]["hits"] for frame in frames), 39330)
        self.assertNotIn("prompt_ids", str(document.keys()))
        keys = moe_trace.route_keys(self.trace, 112176)
        flat = [key for frame in moe_trace.v2_frames(document) for key, _ in frame]
        self.assertEqual(flat, [(key >> 6, key & 63) for key in keys])
        lru = policies.simulate("lru", moe_trace.v2_frames(document), 512)
        self.assertEqual((lru["hits"], lru["evictions"]), (39330, 72334))

    def test_phase_is_unknown_without_a_prompt_length(self):
        document = moe_trace.v1_to_v2(self.trace)
        self.assertEqual({frame["phase"] for frame in document["frames"]}, {"unknown"})
        with self.assertRaises(ValueError):
            moe_trace.v1_to_v2(self.trace, prompt_frames=247)

    def test_v2_route_tamper_and_partial_v1_refused(self):
        document = moe_trace.v1_to_v2(self.trace, prompt_frames=48)
        document["frames"][3]["requests"][0][1] ^= 1
        with self.assertRaisesRegex(ValueError, "route digest"):
            moe_trace.v2_frames(document)
        with self.assertRaisesRegex(ValueError, "not complete"):
            moe_trace.v1_to_v2((PARTIAL / "a2.trace.bin").read_bytes())


if __name__ == "__main__":
    unittest.main()
