"""Per-temperature tightness of the angle bound: ratio cosF / bound at small and moderate beta.
Reuses angle_test.py.  Run: python -I -B angle_ratios.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import angle_test as T

rows = []
for trial in range(2):
    for maker in ("A", "B", "C"):
        n, S, r, terms, sl = {"A": lambda: T.model_A(3), "B": lambda: T.model_B(6),
                              "C": lambda: T.model_C(3)}[maker]()
        while True:
            tested = {x: bool(T.rng.random() < 0.6) for x in range(n)}
            if any(tested.values()) and not all(tested.values()):
                break
        u, v = (1, 1) if S == 3 else (2, 3)
        for beta in (0.05, 0.3, 0.7):
            rec = []
            res = T.angle_case(n, S, r, terms, sl, tested, beta, u, v, rec)
            if res is None:
                continue
            rows.append(dict(model=maker, beta=beta, cosF=rec[0]["cosF"],
                             bound=rec[0]["sharp_bound"], ratio=rec[0]["ratio_sharp"]))
            print(rows[-1], file=sys.stderr, flush=True)
print(json.dumps(dict(rows=rows, max_ratio=max(r["ratio"] for r in rows)), indent=1))
