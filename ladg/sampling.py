"""Training-only batch sampler. Every image appears exactly once per epoch.
Maximizes disjoint annotation-eligible pairs across distinct conservative groups,
then distributes pairs among batches before filling remaining slots.
"""
from collections import defaultdict
import heapq
import random

ELIGIBLE = {"complete", "negative"}

def build_batches(rows, batch_size, seed, epoch=0):
    n = len(rows)
    if n == 0 or batch_size < 2:
        raise ValueError("Paired batches need at least one row and batch size >=2.")
    rng = random.Random(int(seed) + 1000003 * int(epoch))
    grouped = defaultdict(list)
    for i, r in enumerate(rows):
        if r["annotation_status"] in ELIGIBLE:
            grouped[r["group_id"]].append(i)
    groups = sorted(grouped)
    rng.shuffle(groups)
    heap = []
    for priority, g in enumerate(groups):
        rng.shuffle(grouped[g])
        heapq.heappush(heap, (-len(grouped[g]), priority, g))
    pairs = []
    while len(heap) >= 2:
        _, p1, g1 = heapq.heappop(heap)
        _, p2, g2 = heapq.heappop(heap)
        pairs.append((grouped[g1].pop(), grouped[g2].pop()))
        for p, g in ((p1, g1), (p2, g2)):
            if grouped[g]:
                heapq.heappush(heap, (-len(grouped[g]), p, g))
    rng.shuffle(pairs)

    capacities = [batch_size] * (n // batch_size)
    if n % batch_size:
        capacities.append(n % batch_size)
    batches = [[] for _ in capacities]
    order = list(range(len(batches)))
    rng.shuffle(order)
    # Spread the first pair over as many different batches as possible.
    slots = [i for round_index in range(batch_size // 2)
             for i in order if capacities[i] >= 2 * (round_index + 1)]
    used = set()
    for (a, b), i in zip(pairs, slots):
        batches[i].extend((a, b))
        used.update((a, b))
    rest = [i for i in range(n) if i not in used]
    rng.shuffle(rest)
    cursor = 0
    for i in order:
        missing = capacities[i] - len(batches[i])
        batches[i].extend(rest[cursor:cursor+missing])
        cursor += missing
        rng.shuffle(batches[i])
    rng.shuffle(batches)
    flattened = [i for b in batches for i in b]
    if sorted(flattened) != list(range(n)) or any(not b or len(b)>batch_size for b in batches):
        raise RuntimeError("Paired batch sampler failed exact once-per-epoch coverage.")
    return batches

class PairedBatchSampler:
    def __init__(self, rows, batch_size, seed):
        self.rows = rows
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return (len(self.rows) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        batches = build_batches(self.rows, self.batch_size, self.seed, self.epoch)
        self.epoch += 1
        return iter(batches)
