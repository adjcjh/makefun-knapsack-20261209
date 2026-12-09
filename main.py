#!/usr/bin/env python3
"""Exact 0/1 knapsack solver, Python 3.13 standard library only.

Reads one batch from /input/<id>.in, writes one answer per case to
/output/<id>.out. Every case is guaranteed to meet at least one of four
bounds, each with a fast exact method:

  (1) n * W <= 2,000,000          -> DP over capacities
  (2) n * total value <= 2,000,000 -> DP over values (min weight)
  (3) n <= 30                      -> meet in the middle
  (4) total weight <= W             -> take everything

The solver picks the cheapest applicable method per case. Zero-weight
items are always taken. No network, no third-party packages.
"""

import bisect
import os
import sys

INF = 1 << 62


def solve_case(items, W):
    """items: list of (weight, value). Returns the optimal total value."""
    base = 0
    usable = []
    for w, v in items:
        if v <= 0:
            continue  # a zero-value item never improves the answer
        if w <= 0:
            base += v  # a weightless item is always taken
        elif w <= W:
            usable.append((w, v))
    if not usable:
        return base
    if W <= 0:
        return base

    # No dominance filtering: in 0/1 knapsack a lighter, richer item does
    # NOT make a heavier item useless (both can be taken together), so every
    # usable item stays in the problem.
    n = len(usable)

    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return base + total_v

    cap_cost = n * W if W <= 2_000_000 else None
    val_cost = n * total_v if total_v <= 2_000_000 else None

    if cap_cost is not None and (val_cost is None or cap_cost <= val_cost) \
            and not (n <= 30 and (1 << (n // 2)) * n < cap_cost):
        return base + _dp_capacity(usable, W)
    if val_cost is not None and not (n <= 30 and (1 << (n // 2)) * n < val_cost):
        return base + _dp_value(usable, W, total_v)
    if n <= 30:
        return base + _meet_in_middle(usable, W)
    if cap_cost is not None:
        return base + _dp_capacity(usable, W)
    if val_cost is not None:
        return base + _dp_value(usable, W, total_v)
    # The brief guarantees one of the four bounds holds; fall back to the
    # capacity DP with a dict of reachable states if it ever does not.
    return base + _dp_sparse(usable, W)


def _dp_capacity(items, W):
    """0/1 DP over capacities. dp[c] = best value with weight at most c.

    The inner loop only runs up to reach + w (reach = total weight of the
    items seen so far), so entries above that stay stale-low. The optimum
    is therefore max(dp), not dp[W]: every entry is an achievable subset
    value, and the optimal subset's exact weight is always updated.
    """
    dp = [0] * (W + 1)
    reach = 0  # largest capacity reachable so far: bounds the inner loop
    for w, v in items:
        hi = reach + w
        if hi > W:
            hi = W
        d = dp
        for c in range(hi, w - 1, -1):
            nv = d[c - w] + v
            if nv > d[c]:
                d[c] = nv
        reach = hi
    return max(dp)


def _dp_value(items, W, total_v):
    """0/1 DP over values. dp[v] = least weight achieving value v."""
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    reach = 0
    for w, v in items:
        hi = reach + v
        d = dp
        for val in range(hi, v - 1, -1):
            nw = d[val - v] + w
            if nw < d[val]:
                d[val] = nw
        reach = hi
    ans = 0
    for val in range(total_v, -1, -1):
        if dp[val] <= W:
            ans = val
            break
    return ans


def _meet_in_middle(items, W):
    """Exact meet-in-the-middle for n <= 30."""
    n = len(items)
    half = n // 2
    left = _subsets(items[:half], W)
    right = _subsets(items[half:], W)
    # right: sort by weight, keep only Pareto-optimal (weight, value) pairs
    right.sort()
    rw = []
    rv = []
    best = -1
    for w, v in right:
        if v > best:
            rw.append(w)
            rv.append(v)
            best = v
    ans = 0
    for w, v in left:
        if w > W:
            continue
        i = bisect.bisect_right(rw, W - w) - 1
        if i >= 0 and v + rv[i] > ans:
            ans = v + rv[i]
    return ans


def _subsets(items, W):
    """All (weight, value) subset sums of items, pruned to weight <= W."""
    out = [(0, 0)]
    for w, v in items:
        out += [(sw + w, sv + v) for sw, sv in out if sw + w <= W]
    return out


def _dp_sparse(items, W):
    """Dict DP over reachable (weight -> best value) states; last resort."""
    states = {0: 0}
    for w, v in items:
        new = {}
        for sw, sv in states.items():
            nw = sw + w
            if nw <= W:
                nv = sv + v
                if nv > states.get(nw, -1) and nv > new.get(nw, -1):
                    new[nw] = nv
        for nw, nv in new.items():
            if nv > states.get(nw, -1):
                states[nw] = nv
        # prune dominated states: keep best value per weight prefix
        ordered = sorted(states.items())
        pruned = {}
        best = -1
        for sw, sv in ordered:
            if sv > best:
                pruned[sw] = sv
                best = sv
        states = pruned
    return max(states.values()) if states else 0


def main():
    os.umask(0o022)
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    if len(names) != 1:
        raise SystemExit(f"expected exactly one .in file in /input, found {names}")
    name = names[0]
    case_id = name[:-3]
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    if not nums:
        answers = []
    else:
        t = nums[0]
        pos = 1
        answers = []
        for _ in range(t):
            n = nums[pos]
            W = nums[pos + 1]
            pos += 2
            items = []
            for _ in range(n):
                items.append((nums[pos], nums[pos + 1]))
                pos += 2
            answers.append(str(solve_case(items, W)))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, case_id + ".out")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(answers))
        if answers:
            f.write("\n")
    os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
