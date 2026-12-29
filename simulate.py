"""A small queueing model of a continuous-batching LLM server. Writes the same files as bench.py.

Each step the server decodes one token for every active request and spends what is left of the token
budget on waiting prompts, first come first served. A step takes
    t0 + c * (active requests) + tp * (prompt tokens processed)   seconds.
The defaults are ASSUMED, not measured. After `bench.py capacity`, set --t0 to your single-request
TPOT, --tp to (single-request TTFT - t0) / 512, then adjust --c until the printed capacity matches yours.

  python simulate.py --out sim_results
"""
import argparse, json, pathlib
import numpy as np
from common import arrival_seed, arrivals, make_plan, name_of, save_run


def simulate(arr, P, O, budget, max_seqs, t0, c, tp):
    n = len(arr)
    first, finish = np.zeros(n), np.zeros(n)
    t, nxt, done, partial, left = 0.0, 0, 0, -1, 0
    active = []                                     # [request, tokens still to produce]
    while done < n:
        room, used, started = budget - len(active), 0, []
        while room > 0:
            if partial < 0:                         # admit the next waiting request, if any
                if nxt >= n or arr[nxt] > t or len(active) + len(started) >= max_seqs:
                    break
                partial, left, nxt = nxt, P, nxt + 1
            k = min(room, left)
            room, used, left = room - k, used + k, left - k
            if left == 0:
                started.append(partial)
                partial = -1
        if not active and not used:
            t = arr[nxt]                            # idle: jump to the next arrival
            continue
        t += t0 + c * len(active) + tp * used
        for x in active:
            x[1] -= 1
            if x[1] == 0:
                finish[x[0]] = t
                done += 1
        active = [x for x in active if x[1] > 0]
        for r in started:
            first[r] = t
            active.append([r, O - 1])
    return first, finish


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="sim_results")
    p.add_argument("--t0", type=float, default=6e-3)
    p.add_argument("--c", type=float, default=1e-4)
    p.add_argument("--tp", type=float, default=1 / 12000)
    p.add_argument("--in-len", type=int, default=512)
    p.add_argument("--out-len", type=int, default=128)
    p.add_argument("--budget", type=int, default=2048)
    p.add_argument("--max-seqs", type=int, default=128)
    p.add_argument("--loads", type=float, nargs="+", default=[0.5, 0.7, 0.8, 0.85])
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--ref-n", type=int, nargs="+", default=[16000, 30000, 30000, 40000])
    p.add_argument("--modes", nargs="+", default=["poisson"], choices=["poisson", "rescaled"])
    a = p.parse_args()
    args = (a.in_len, a.out_len, a.budget, a.max_seqs, a.t0, a.c, a.tp)
    cap = 3000 / simulate(np.zeros(3000), *args)[1].max()
    print(f"simulated capacity {cap:.2f} req/s")
    if len(a.ref_n) == 1:
        a.ref_n = a.ref_n * len(a.loads)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "capacity.json").write_text(json.dumps(dict(capacity_req_s=cap, simulated=True, t0=a.t0, c=a.c, tp=a.tp), indent=1))
    for r in make_plan(a.loads, a.seeds, a.n, dict(zip(a.loads, a.ref_n)), a.modes):
        name = name_of(r)
        if (out / (name + ".csv")).exists():
            continue
        rate = r["load"] * cap
        arr = arrivals(rate, r["n"], arrival_seed(r), r["mode"])
        first, fin = simulate(arr, *args)
        rows = [[i, round(x, 6), round(x, 6), round(f, 6), round(d, 6), round((f - x) * 1e3, 3),
                 round((d - f) / (a.out_len - 1) * 1e3, 4), a.out_len, 1] for i, (x, f, d) in enumerate(zip(arr, first, fin))]
        save_run(out, name, rows, dict(r, rate=rate, capacity=cap, source="simulation"))
    print("wrote", out)


if __name__ == "__main__":
    main()
