"""Shared pieces: arrival times and the on-disk format used by bench.py, simulate.py and analyze.py.

One run = one file  <out>/<load>_<kind>_<seed>_<arrivals>.csv  with one row per request
(kind: run = one ordinary benchmark, ref = long reference, same = seed 1 replayed):
  idx, sched_s (intended arrival), sent_s, first_s, done_s, ttft_ms, tpot_ms, n_out, ok
plus one line of metadata in <out>/manifest.jsonl.
TTFT is measured from the INTENDED arrival time, so a late client cannot hide queueing.
"""
import csv, json, pathlib
import numpy as np

FIELDS = ["idx", "sched_s", "sent_s", "first_s", "done_s", "ttft_ms", "tpot_ms", "n_out", "ok"]


def arrivals(rate, n, seed, mode="poisson"):
    """Arrival times in seconds. `seed` may be a number or a list of numbers.
    poisson : plain Poisson process (independent exponential gaps).
    rescaled: same gaps, then stretched so the last arrival is exactly n/rate.
              This is what `vllm bench serve` 0.35.0 does with a fixed request rate.
    """
    t = np.cumsum(np.random.default_rng(seed).exponential(1.0 / rate, n))
    if mode == "rescaled":
        t *= (n / rate) / t[-1]
    return t


def arrival_seed(r):
    """Each load gets its own traffic, so one unlucky pattern cannot show up at every load."""
    return [r["seed"], int(round(r["load"] * 100))]


def run_name(load, kind, seed, mode, rep=0):
    return f"L{int(round(load * 100)):02d}_{kind}_s{seed:04d}{f'r{rep}' if rep else ''}_{mode}"


def name_of(r):
    return run_name(r["load"], r["kind"], r["seed"], r["mode"], r.get("rep", 0))


def save_run(out, name, rows, meta):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / (name + ".csv.part")          # a crash never leaves a half-written run behind
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(rows)
    tmp.replace(out / (name + ".csv"))
    with open(out / "manifest.jsonl", "a") as f:
        f.write(json.dumps({"name": name, **meta}) + "\n")


def make_plan(loads, seeds, n, ref_n, modes, repeats=0, order_seed=1):
    """Every run to do, in a shuffled order so slow drift (heat, clocks) is not confused with load."""
    plan = [dict(load=l, kind="run", seed=s, n=n, mode=m) for l in loads for s in range(1, seeds + 1) for m in modes]
    for l in loads:
        # the reference is split into 4 separate long runs, so its own spread can be measured
        plan += [dict(load=l, kind="ref", seed=9000 + k, n=ref_n[l] // 4, mode="poisson") for k in range(4) if ref_n[l] > 0]
    # control: seed 1 replayed exactly. Any spread here comes from the machine, not from the traffic
    plan += [dict(load=l, kind="same", seed=1, n=n, mode="poisson", rep=k) for l in loads for k in range(1, repeats + 1)]
    np.random.default_rng(order_seed).shuffle(plan)
    return plan
