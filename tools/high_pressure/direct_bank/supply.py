import itertools, json

for sp in ("train", "holdout"):
    f = open("v2/" + sp + "/base.jsonl")
    next(f)
    pools = [[] for t in range(17)]
    for line in f:
        r = json.loads(line)
        pools[r["turn"]].append(
            (r["seed"] // 2, r["tier"], set(m["races"] & 1023 for m in r["board"]) - {0})
        )
    c = {}
    for races in itertools.combinations(range(10), 5):
        mask = sum(1 << j for j in races)
        prior = 1
        for t in range(1, 17):
            a = [(i, k) for i, k, b in pools[t] if all(m & mask for m in b)]
            n = len({i for i, k in a if k >= prior})
            c[t] = min(c.get(t, 10000), n)
            prior = max(k for i, k in a)
    assert min(c.values()) >= 8, (sp, c)
    print(sp, c)
