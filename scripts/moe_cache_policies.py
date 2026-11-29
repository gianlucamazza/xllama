# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Deterministic offline replacement policies for a routed-expert cache (MoE plan M3.2/M3.3).

Input is a sequence of frames (one native frame per fed token), each an ordered list of
(key, bytes) requests. Every policy is replayed by one driver that owns the resident set,
so a policy cannot report a hit for an absent key, exceed its budget, or evict a leased key.

Budget modes:
  "slots"  every slice costs one unit; capacity is a slot count. This is the runtime's model
           (include/xllama/moe_expert_cache.h: fixed slots, each as large as the largest slice).
  "bytes"  a slice costs its length; capacity is a byte budget. The runtime has no such mode.
           It is the "equal byte budgets" comparison of M3.2.

Every miss is admitted, because the runtime reads every miss into a cache slot. A policy may
only choose which resident, unleased key to evict.

Leases mirror the runtime's pinned slots: a leased slot is never a victim, and an acquisition
that finds every slot leased fails ("all expert slots are leased"), here PinnedCapacityError.
`leases` says which earlier requests of the same frame still hold a lease while a request is
served: 0 (the recorded fork provider, which released its one lease before each acquire), an
integer k (the k preceding requests of the frame), or "frame" (every earlier request of the
frame, as a native hook that keeps leases until graph drain would). The key being served is
always in flight and is never its own victim.

Policies (names as accepted by `simulate`):
  lru        Strict least recently used. Bit-exact with the runtime cache.
  lfu-decay  In-cache LFU. Each key's count decays by half every `half_life` requests (default
             1024); the victim has the lowest decayed count, ties to the older last access.
             Evicted keys keep no history.
  arc        Adaptive Replacement Cache (Megiddo and Modha, FAST 2003), with T1/T2/B1/B2 and the
             target p measured in cost units so that it also runs on a byte budget.
  w-tinylfu  Window TinyLFU (Einziger et al., 2017): window LRU of max(1 %, largest slice), the
             rest an SLRU main (80 % protected). Window overflow moves to probation; while the
             cache is over budget, a moved candidate evicts the main victim only when its
             count-min estimate is strictly larger, otherwise it is evicted itself. Sketch: depth 4, 4-bit counters,
             width the next power of two >= max(16, entries), all counters halved every
             10 x entries increments, rows hashed with splitmix64 from the fixed seed below.
             No doorkeeper and no admission jitter.
  role-lru   Layer-aware LRU: each partition (by default a role, i.e. one routed tensor of one
             layer) has a target share of the budget proportional to its static weight (1 per
             partition on slots, its slice length on bytes). The victim is the LRU key of the
             partition furthest above its target; ties go to the globally older key.
  belady     Furthest next use (Belady's MIN). On slots with leases=0 this is the exact optimum
             for forced admission and the upper bound of every policy. With leases or on bytes it
             is a heuristic: variable-size optimal replacement is NP-hard and is not computed.
             `upper_bounds` gives true bounds for those cases.
"""

from collections import OrderedDict
import heapq
import math

POLICIES = ("lru", "lfu-decay", "arc", "w-tinylfu", "role-lru", "belady")
SKETCH_SEED = 0x9E3779B97F4A7C15
NEVER = math.inf


class PinnedCapacityError(ValueError):
    """Every resident slice that could make room is leased, like the runtime's refusal."""


def _first_unpinned(entries, pinned):
    for key in entries:
        if key not in pinned:
            return key
    return None


class _Lru:
    def __init__(self, capacity, **_):
        self.capacity, self.entries, self.used = capacity, OrderedDict(), 0

    def access(self, key, cost, pinned, **_):
        if key in self.entries:
            self.entries.move_to_end(key)
            return True, []
        evicted = []
        while self.used + cost > self.capacity:
            victim = _first_unpinned(self.entries, pinned)
            if victim is None:
                raise PinnedCapacityError("all expert slots are leased")
            self.used -= self.entries.pop(victim)
            evicted.append(victim)
        self.entries[key] = cost
        self.used += cost
        return False, evicted


class _LfuDecay:
    def __init__(self, capacity, half_life=1024, **_):
        if not half_life > 0:
            raise ValueError("half_life must be positive")
        self.capacity, self.half_life, self.used = capacity, half_life, 0
        self.state = {}  # key -> (log2 forward-decayed count, last access, cost)
        self.heap = []

    def _score(self, key, time):
        # Forward decay: log2(count at time t) + t / half_life, so scores taken at different
        # times compare as if decayed to the same instant.
        if key in self.state:
            score, _, _ = self.state[key]
            decayed = 2.0 ** (score - time / self.half_life)
            return math.log2(decayed + 1.0) + time / self.half_life
        return time / self.half_life

    def access(self, key, cost, pinned, time, **_):
        hit = key in self.state
        evicted = []
        if not hit:
            while self.used + cost > self.capacity:
                held = []
                while self.heap:
                    entry = heapq.heappop(self.heap)
                    score, last, victim = entry
                    current = self.state.get(victim)
                    if current is None or current[:2] != (score, last):
                        continue
                    if victim in pinned:
                        held.append(entry)
                        continue
                    break
                else:
                    victim = None
                for entry in held:
                    heapq.heappush(self.heap, entry)
                if victim is None:
                    raise PinnedCapacityError("all expert slots are leased")
                self.used -= self.state.pop(victim)[2]
                evicted.append(victim)
            self.used += cost
        score = self._score(key, time)
        self.state[key] = (score, time, cost)
        heapq.heappush(self.heap, (score, time, key))
        return hit, evicted


class _Arc:
    def __init__(self, capacity, **_):
        self.capacity, self.p = capacity, 0.0
        self.t1, self.t2, self.b1, self.b2 = OrderedDict(), OrderedDict(), OrderedDict(), OrderedDict()
        self.size = {"t1": 0, "t2": 0, "b1": 0, "b2": 0}

    def _pop(self, name, key):
        cost = getattr(self, name).pop(key)
        self.size[name] -= cost
        return cost

    def _push(self, name, key, cost):
        getattr(self, name)[key] = cost
        self.size[name] += cost

    def _replace(self, in_b2, pinned, evicted):
        s = self.size
        from_t1 = s["t1"] > 0 and (s["t1"] > self.p or (in_b2 and s["t1"] == self.p))
        order = ("t1", "t2") if from_t1 else ("t2", "t1")
        for name in order:
            victim = _first_unpinned(getattr(self, name), pinned)
            if victim is not None:
                self._push("b1" if name == "t1" else "b2", victim, self._pop(name, victim))
                evicted.append(victim)
                return
        raise PinnedCapacityError("all expert slots are leased")

    def access(self, key, cost, pinned, **_):
        s, c = self.size, self.capacity
        if key in self.t1:
            self._push("t2", key, self._pop("t1", key))
            return True, []
        if key in self.t2:
            self.t2.move_to_end(key)
            return True, []
        evicted = []
        if key in self.b1:
            self.p = min(float(c), self.p + cost * max(1.0, s["b2"] / s["b1"]))
            self._pop("b1", key)
            while s["t1"] + s["t2"] + cost > c:
                self._replace(False, pinned, evicted)
        elif key in self.b2:
            self.p = max(0.0, self.p - cost * max(1.0, s["b1"] / s["b2"]))
            self._pop("b2", key)
            while s["t1"] + s["t2"] + cost > c:
                self._replace(True, pinned, evicted)
        else:
            if s["t1"] + s["b1"] + cost > c:
                while s["t1"] + s["b1"] + cost > c and self.b1:
                    self._pop("b1", next(iter(self.b1)))
                while s["t1"] + s["b1"] + cost > c:
                    victim = _first_unpinned(self.t1, pinned)
                    if victim is None:
                        break
                    self._pop("t1", victim)
                    evicted.append(victim)
            else:
                while sum(s.values()) + cost > 2 * c and self.b2:
                    self._pop("b2", next(iter(self.b2)))
            while s["t1"] + s["t2"] + cost > c:
                self._replace(False, pinned, evicted)
            self._push("t1", key, cost)
            return False, evicted
        self._push("t2", key, cost)
        return False, evicted


def _splitmix64(value):
    value = (value + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return value ^ (value >> 31)


class _CountMinSketch:
    DEPTH, LIMIT = 4, 15

    def __init__(self, entries):
        self.width = 1 << max(4, (max(16, entries) - 1).bit_length())
        self.rows = [[0] * self.width for _ in range(self.DEPTH)]
        self.seeds = [_splitmix64(SKETCH_SEED + row) for row in range(self.DEPTH)]
        self.period, self.additions = 10 * max(1, entries), 0
        self.cells = {}  # key -> counter per row; keys are numbered in first-seen order

    def _cells(self, key):
        cells = self.cells.get(key)
        if cells is None:
            ident, mask = len(self.cells), self.width - 1
            cells = [(row, _splitmix64(ident ^ seed) & mask) for row, seed in enumerate(self.seeds)]
            self.cells[key] = cells
        return cells

    def increment(self, key):
        for row, column in self._cells(key):
            if self.rows[row][column] < self.LIMIT:
                self.rows[row][column] += 1
        self.additions += 1
        if self.additions == self.period:
            self.rows = [[count >> 1 for count in row] for row in self.rows]
            self.additions //= 2

    def estimate(self, key):
        return min(self.rows[row][column] for row, column in self._cells(key))


class _WTinyLfu:
    def __init__(self, capacity, min_cost, max_cost, **_):
        self.capacity = capacity
        self.window_cap = min(capacity, max(max_cost, math.ceil(capacity / 100)))
        self.main_cap = capacity - self.window_cap
        self.protected_cap = self.main_cap * 8 // 10
        self.window, self.probation, self.protected = OrderedDict(), OrderedDict(), OrderedDict()
        self.used = {"window": 0, "probation": 0, "protected": 0}
        self.sketch = _CountMinSketch(capacity // min_cost)

    def _move(self, source, target, key):
        cost = getattr(self, source).pop(key)
        self.used[source] -= cost
        getattr(self, target)[key] = cost
        self.used[target] += cost

    def _drop(self, source, key, evicted):
        self.used[source] -= getattr(self, source).pop(key)
        evicted.append(key)

    def _main_victim(self, pinned, exclude):
        for source in ("probation", "protected"):
            for key in getattr(self, source):
                if key not in pinned and key not in exclude:
                    return source, key
        return None

    def access(self, key, cost, pinned, **_):
        self.sketch.increment(key)
        if key in self.window:
            self.window.move_to_end(key)
            return True, []
        if key in self.protected:
            self.protected.move_to_end(key)
            return True, []
        if key in self.probation:
            self._move("probation", "protected", key)
            while self.used["protected"] > self.protected_cap:
                self._move("protected", "probation", next(iter(self.protected)))
            return True, []
        evicted = []
        self.window[key] = cost
        self.used["window"] += cost
        # Window overflow moves to probation; eviction happens only when the cache is over
        # budget, each moved candidate contesting the main victim (Caffeine's order).
        candidates = []
        while self.used["window"] > self.window_cap:
            candidate = _first_unpinned(self.window, pinned)
            if candidate is None:
                break  # leased window entries hold the window over its share
            self._move("window", "probation", candidate)
            candidates.append(candidate)
        while sum(self.used.values()) > self.capacity:
            victim = self._main_victim(pinned, candidates)
            if candidates and (victim is None or self.sketch.estimate(candidates[0]) <=
                               self.sketch.estimate(victim[1])):
                self._drop("probation", candidates.pop(0), evicted)
            elif victim is not None:
                self._drop(*victim, evicted)
            else:
                raise PinnedCapacityError("all expert slots are leased")
        return False, evicted


class _RoleLru:
    def __init__(self, capacity, partition, weights, **_):
        self.capacity, self.partition, self.weights = capacity, partition, weights
        self.total_weight = sum(weights.values())
        self.parts = {}  # partition -> OrderedDict(key -> (cost, last access))
        self.used, self.version, self.total = {}, {}, 0
        # Lazy max-heap of (-excess, LRU access time, version, partition); stale versions skip.
        self.heap = []

    def _publish(self, part):
        self.version[part] = self.version.get(part, 0) + 1
        entries = self.parts[part]
        if entries:
            # Excess is used / capacity - weight / total_weight, scaled to an exact integer.
            excess = self.used[part] * self.total_weight - self.capacity * self.weights[part]
            head = entries[next(iter(entries))][1]
            heapq.heappush(self.heap, (-excess, head, self.version[part], part))

    def _victim(self, pinned):
        while self.heap:
            _, _, version, part = self.heap[0]
            if version != self.version[part]:
                heapq.heappop(self.heap)
                continue
            head = next(iter(self.parts[part]))
            if head not in pinned:
                return part, head
            break
        # A leased LRU key: rank every partition by its oldest unleased key instead.
        best = None
        for part, entries in self.parts.items():
            victim = _first_unpinned(entries, pinned)
            if victim is not None:
                excess = self.used[part] * self.total_weight - self.capacity * self.weights[part]
                rank = (excess, -entries[victim][1])
                if best is None or rank > best[0]:
                    best = (rank, part, victim)
        if best is None:
            raise PinnedCapacityError("all expert slots are leased")
        return best[1], best[2]

    def access(self, key, cost, pinned, time, **_):
        part = self.partition(key)
        if part not in self.weights:
            raise ValueError(f"partition {part!r} has no weight")
        entries = self.parts.setdefault(part, OrderedDict())
        self.used.setdefault(part, 0)
        if key in entries:
            entries[key] = (entries[key][0], time)
            entries.move_to_end(key)
            self._publish(part)
            return True, []
        evicted = []
        while self.total + cost > self.capacity:
            victim_part, victim = self._victim(pinned)
            victim_cost = self.parts[victim_part].pop(victim)[0]
            self.used[victim_part] -= victim_cost
            self.total -= victim_cost
            evicted.append(victim)
            self._publish(victim_part)
        entries[key] = (cost, time)
        self.used[part] += cost
        self.total += cost
        self._publish(part)
        return False, evicted


class _Belady:
    def __init__(self, capacity, **_):
        self.capacity, self.used = capacity, 0
        self.next_use, self.cost, self.heap, self.ranks = {}, {}, [], {}

    def access(self, key, cost, pinned, next_use, **_):
        hit = key in self.next_use
        evicted = []
        if not hit:
            while self.used + cost > self.capacity:
                held, victim = [], None
                while self.heap:
                    entry = heapq.heappop(self.heap)
                    negative, rank, candidate = entry
                    if self.next_use.get(candidate) != -negative:
                        continue
                    if candidate in pinned:
                        held.append(entry)
                        continue
                    victim = candidate
                    break
                for entry in held:
                    heapq.heappush(self.heap, entry)
                if victim is None:
                    raise PinnedCapacityError("all expert slots are leased")
                del self.next_use[victim]
                self.used -= self.cost.pop(victim)
                evicted.append(victim)
            self.cost[key] = cost
            self.used += cost
        self.next_use[key] = next_use
        # Furthest next use first; never-reused keys tie, broken by first-seen order.
        heapq.heappush(self.heap, (-next_use, self._rank(key), key))
        return hit, evicted

    def _rank(self, key):
        return self.ranks.setdefault(key, len(self.ranks))


_FACTORIES = {"lru": _Lru, "lfu-decay": _LfuDecay, "arc": _Arc, "w-tinylfu": _WTinyLfu,
              "role-lru": _RoleLru, "belady": _Belady}


def _flatten(frames):
    keys, costs_bytes, frame_of, sizes = [], [], [], {}
    for index, frame in enumerate(frames):
        if not frame:
            raise ValueError(f"frame {index} has no requests")
        for key, size in frame:
            if type(size) is not int or size <= 0:
                raise ValueError(f"slice length for {key!r} must be a positive integer")
            if sizes.setdefault(key, size) != size:
                raise ValueError(f"slice length for {key!r} changed")
            keys.append(key)
            costs_bytes.append(size)
            frame_of.append(index)
    return keys, costs_bytes, frame_of, sizes


def _next_uses(keys):
    upcoming, result = {}, [NEVER] * len(keys)
    for position in range(len(keys) - 1, -1, -1):
        result[position] = upcoming.get(keys[position], NEVER)
        upcoming[keys[position]] = position
    return result


def simulate(policy, frames, capacity, mode="slots", leases=0, partition=None, weights=None,
             per_frame=False, **options):
    """Replay `frames` through one policy from an empty cache and return its counters.

    `partition` (role-lru) maps a key to its partition, by default the role of a (role, expert)
    key as moe_trace.v2_frames returns it; `weights` maps each partition to its
    static weight and defaults to 1 per partition seen (slots) or the slice length (bytes).
    `per_frame=True` adds cumulative hits and misses at the end of every frame.
    """
    if policy not in _FACTORIES:
        raise ValueError(f"unknown policy {policy!r}; expected one of {', '.join(POLICIES)}")
    if mode not in ("slots", "bytes"):
        raise ValueError("budget mode must be 'slots' or 'bytes'")
    if type(capacity) is not int or capacity < 1:
        raise ValueError("cache budget must be a positive integer")
    if not (leases == "frame" or (type(leases) is int and leases >= 0)):
        raise ValueError("leases must be a non-negative integer or 'frame'")
    frames = [list(frame) for frame in frames]
    keys, sizes, frame_of, size_of = _flatten(frames)
    if not keys:
        raise ValueError("empty trace")
    costs = [1] * len(keys) if mode == "slots" else sizes
    if max(costs) > capacity:
        raise ValueError("expert slice exceeds the cache budget")
    if policy == "role-lru":
        partition = partition or (lambda key: key[0])
        if weights is None:
            weights = {}
            for key, size in size_of.items():
                weights.setdefault(partition(key), 1 if mode == "slots" else size)
    unit = {key: (1 if mode == "slots" else size) for key, size in size_of.items()}
    engine = _FACTORIES[policy](capacity, min_cost=min(unit.values()), max_cost=max(unit.values()),
                                partition=partition, weights=weights, **options)
    next_use = _next_uses(keys) if policy == "belady" else None

    resident, used = {}, 0
    hits = hit_bytes = evictions = 0
    cumulative = []
    pinned, window = {}, []
    for position, key in enumerate(keys):
        frame = frame_of[position]
        if position and frame != frame_of[position - 1]:
            cumulative.append((hits, position - hits))
            pinned.clear()
            window.clear()
        pinned[key] = pinned.get(key, 0) + 1  # in flight
        hit, evicted = engine.access(key, costs[position], pinned, time=position,
                                     next_use=next_use[position] if next_use else None)
        if hit != (key in resident):
            raise AssertionError(f"{policy}: hit claim disagrees with the resident set")
        for victim in evicted:
            if victim == key or victim in pinned or victim not in resident:
                raise AssertionError(f"{policy}: evicted a leased, in-flight or absent key")
            used -= resident.pop(victim)
        if hit:
            hits += 1
            hit_bytes += sizes[position]
        else:
            resident[key] = costs[position]
            used += costs[position]
        if used > capacity:
            raise AssertionError(f"{policy}: resident cost exceeds the budget")
        evictions += len(evicted)
        pinned[key] -= 1
        if not pinned[key]:
            del pinned[key]
        if leases:
            window.append(key)
            pinned[key] = pinned.get(key, 0) + 1
            if leases != "frame" and len(window) > leases:
                expired = window.pop(0)
                pinned[expired] -= 1
                if not pinned[expired]:
                    del pinned[expired]
    cumulative.append((hits, len(keys) - hits))

    requested_bytes = sum(sizes)
    tokens = len(frames)
    result = {
        "policy": policy, "mode": mode, "capacity": capacity, "leases": leases,
        "frames": tokens, "requests": len(keys), "requested_bytes": requested_bytes,
        "hits": hits, "hit_bytes": hit_bytes, "misses": len(keys) - hits,
        "miss_bytes": requested_bytes - hit_bytes, "evictions": evictions,
        "request_hit_rate": hits / len(keys), "byte_hit_rate": hit_bytes / requested_bytes,
        "requested_bytes_per_token": requested_bytes / tokens,
        "missed_bytes_per_token": (requested_bytes - hit_bytes) / tokens,
    }
    if policy == "lfu-decay":
        result["half_life"] = options.get("half_life", 1024)
    if policy == "belady":
        result["exact_optimum"] = mode == "slots" and leases == 0
    if per_frame:
        result["per_frame"] = cumulative
    return result


def upper_bounds(frames, capacity, mode="slots", leases=0):
    """Bounds that no admitted-on-miss policy can exceed at this budget.

    request_hits: Belady at this slot count (slots, leases=0); on bytes, Belady at the largest
    number of slices the byte budget can hold, floor(budget / smallest slice), with no leases,
    since every byte-feasible cache state is also slot-feasible there and leases only restrict.
    hit_bytes: requested bytes minus one compulsory miss per distinct key (an unbounded cache).
    """
    frames = [list(frame) for frame in frames]
    keys, sizes, _, size_of = _flatten(frames)
    slots = capacity if mode == "slots" else capacity // min(size_of.values())
    if slots < 1:
        raise ValueError("cache budget holds no slice")
    exact = simulate("belady", frames, min(slots, len(size_of)), "slots", 0)
    return {
        "request_hits": exact["hits"],
        "hit_bytes": sum(sizes) - sum(size_of.values()),
        "slots_for_request_bound": slots,
        "request_bound_exact_for_budget": mode == "slots" and leases == 0,
    }
