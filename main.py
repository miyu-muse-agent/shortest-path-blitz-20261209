"""Shortest-path solver: Dijkstra once per distinct query source.

Reads the single case file from /input/<id>.in and writes answers to
/output/<id>.out. Exact Python ints throughout (answers can exceed 2**53).
Standard library only, no network.

Speed notes:
- One int parse of the whole file, index-based access (no per-token iterator).
- Self-loops are dropped (a non-negative self-loop can never improve a
  shortest path). Parallel edges are kept as-is: collapsing them to the
  minimum weight was measured slower on the large cases (A/B tested).
- Distances live in one pair of arrays reused across sources with a
  per-source stamp, so no O(N) allocation per source (matters when a test
  has hundreds of distinct sources).
- Dijkstra stops as soon as every target of the current source is settled.
"""

import os
from heapq import heappop, heappush


def main():
    in_dir = "/input"
    out_dir = "/output"
    in_name = None
    for name in os.listdir(in_dir):
        if name.endswith(".in"):
            in_name = name
            break
    if in_name is None:
        return
    case_id = in_name[:-3]

    with open(os.path.join(in_dir, in_name), "rb") as f:
        nums = list(map(int, f.read().split()))
    n = nums[0]
    m = nums[1]
    q = nums[2]

    # Drop self-loops (a non-negative self-loop can never improve a
    # shortest path); keep parallel edges as-is.
    adj = [[] for _ in range(n)]
    idx = 3
    for _ in range(m):
        u = nums[idx]
        v = nums[idx + 1]
        w = nums[idx + 2]
        idx += 3
        if u != v:
            adj[u].append((v, w))

    # Group queries by source, keeping original order via indices.
    by_src = {}
    for qi in range(q):
        s = nums[idx]
        t = nums[idx + 1]
        idx += 2
        lst = by_src.get(s)
        if lst is None:
            by_src[s] = [(t, qi)]
        else:
            lst.append((t, qi))

    ans = [-1] * q

    # Reused distance / stamp arrays: dist[v] is valid only when
    # seen[v] == mark for the current source's mark.
    dist = [0] * n
    seen = [0] * n
    mark = 0
    pop = heappop
    push = heappush

    for s, qlist in by_src.items():
        targets = {}
        for t, qi in qlist:
            if t == s:
                ans[qi] = 0
            else:
                lst = targets.get(t)
                if lst is None:
                    targets[t] = [qi]
                else:
                    lst.append(qi)
        if not targets:
            continue

        mark += 1
        dist[s] = 0
        seen[s] = mark
        heap = [(0, s)]
        remaining = len(targets)
        while heap and remaining:
            d, u = pop(heap)
            if seen[u] != mark or dist[u] != d:
                continue
            idxs = targets.get(u)
            if idxs is not None:
                for qi in idxs:
                    ans[qi] = d
                remaining -= 1
                if remaining == 0:
                    break
            du = d
            for v, w in adj[u]:
                nd = du + w
                if seen[v] != mark or nd < dist[v]:
                    seen[v] = mark
                    dist[v] = nd
                    push(heap, (nd, v))

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, case_id + ".out"), "w") as f:
        f.write("\n".join(str(a) for a in ans))
        f.write("\n")


if __name__ == "__main__":
    main()
