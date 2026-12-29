"""Turns the runs into one table and three figures.

  python analyze.py results                       your GPU runs
  python analyze.py results --sim sim_results     the same, with the simulation as open markers

How it works, per load level:
  true p95   = p95 TTFT of the long reference runs, first 250 requests of each dropped
  wrong pass = the true p95 is X% OVER the limit, yet a single run reports a p95 under the limit
  wrong fail = the true p95 is X% UNDER the limit, yet a single run reports a p95 over it
  coverage   = how often a run's textbook 95% interval (which assumes independent requests) holds the true p95
  _indep     = the same quantity for pretend runs whose requests are drawn at random from the reference, so the
               shared queue is gone. Any p95 is a bit noisy; only the gap between real and _indep is the finding
A failed request counts as infinitely slow: it is a violation, not a missing row.
"""
import argparse, json, pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binom

WARM = 250
COLORS = ["#4477AA", "#228833", "#CC6677", "#332288", "#AA7744", "#117733"]
MARKS = ["o", "s", "^", "D", "v", "P"]


def p95(x):
    return float(np.quantile(x, .95, method="higher"))          # 'higher' copes with infinite values


def textbook_interval(x):
    """Distribution-free 95% interval for the p95, valid only if requests are independent."""
    n, s = len(x), np.sort(x)
    lo, hi = int(binom.ppf(.025, n, .95)) - 1, int(binom.ppf(.975, n, .95))
    return s[max(lo, 0)], (s[hi] if hi < n else np.inf)


def wilson(k, n):
    z, q = 1.96, k / n
    mid, half = (q + z * z / (2 * n)) / (1 + z * z / n), z * np.sqrt(q * (1 - q) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mid - half, mid + half


def corr_time(x, limit):
    """Roughly how many neighbouring requests carry the same information (1 = independent)."""
    v = (x > limit).astype(float)
    if v.std() == 0:
        return np.nan
    v -= v.mean()
    f = np.fft.rfft(v, 2 * len(v))
    ac = np.fft.irfft(f * np.conj(f))[:len(v) // 5]
    ac /= ac[0]
    below = np.flatnonzero(ac < 0.02)
    return 1 + 2 * ac[1:below[0] if len(below) else len(ac)].sum()


def truth_with_range(ref, blocks=10):
    """p95 of the pooled reference with a 95% range. Cuts each reference run into blocks long enough to be nearly
    independent and measures how much the share of slow requests differs between them."""
    pool = np.concatenate(ref)
    truth = p95(pool)
    share = np.array([(b > truth).mean() for x in ref for b in np.array_split(x, blocks)])
    half = 2.02 * share.std(ddof=1) / np.sqrt(len(share))
    lo, hi = np.quantile(pool, [max(0, .95 - half), min(1, .95 + half)], method="higher")
    return truth, float(lo), float(hi), pool


def independent_runs(pool, n, draws=2000):
    """p95 of pretend runs of n requests with the queue's memory removed."""
    rng = np.random.default_rng(0)
    return np.array([p95(rng.choice(pool, n)) for _ in range(draws)])


def load_runs(folder):
    folder = pathlib.Path(folder)
    meta = {}
    for line in open(folder / "manifest.jsonl"):
        m = json.loads(line)
        meta[m["name"]] = m
    runs = []
    for name, m in meta.items():
        d = pd.read_csv(folder / (name + ".csv")).sort_values("idx")
        t = np.where(d.ok == 1, d.ttft_ms, np.inf)
        runs.append(dict(load=m["load"], kind=m["kind"], mode=m["mode"], seed=m["seed"], t=t, failed=int((d.ok != 1).sum()),
                         lag=float(((d.sent_s - d.sched_s) * 1e3).quantile(.99))))
    return runs


def summarise(runs):
    rows, keep = [], {}
    for load in sorted({r["load"] for r in runs}):
        ref = [r["t"][WARM:] for r in runs if r["load"] == load and r["kind"] == "ref"]
        if not ref:
            print(f"load {load:.0%}: no reference runs yet, skipped")
            continue
        truth, t_lo, t_hi, pool = truth_with_range(ref)
        tau = np.nanmean([corr_time(x, truth) for x in ref])
        same = [p95(r["t"]) for r in runs if r["load"] == load and r["mode"] == "poisson"
                and (r["kind"] == "same" or (r["kind"] == "run" and r["seed"] == 1))]
        cv_same = np.std(same, ddof=1) / np.mean(same) if len(same) > 2 else np.nan
        for mode in sorted({r["mode"] for r in runs if r["kind"] == "run"}):
            R = [r for r in runs if r["load"] == load and r["kind"] == "run" and r["mode"] == mode]
            if len(R) < 2:
                continue
            full = min(len(r["t"]) for r in R)
            for n in [k for k in (100, 300, 1000, 3000) if k < full] + [full]:
                X = [r["t"][:n] for r in R]
                q, K = np.array([p95(x) for x in X]), len(X)
                iv = [textbook_interval(x) for x in X]
                qi = independent_runs(pool, n)
                # ranges cover both the small number of runs and the uncertainty of the true p95
                wp = [int((q <= t / 1.10).sum()) for t in (truth, t_lo, t_hi)]
                hit = [sum(a <= t <= b for a, b in iv) for t in (truth, t_lo, t_hi)]
                wr, hr = [wilson(k, K) for k in wp], [wilson(k, K) for k in hit]
                cv, cvi = q.std(ddof=1) / q.mean(), qi.std() / qi.mean()
                rows.append(dict(load=load, arrivals=mode, n=n, runs=K, failed=sum(r["failed"] for r in R),
                                 true_p95_ms=truth, true_p95_lo=t_lo, true_p95_hi=t_hi, true_p95_err=(t_hi - t_lo) / 2 / truth,
                                 corr_time=tau, p95_cv=cv, p95_cv_indep=cvi, spread_ratio=cv / cvi,
                                 p95_cv_same_seed=cv_same if n == full else np.nan, p95_vs_true=q.mean() / truth,
                                 wrong_pass_10=wp[0] / K, wrong_pass_10_lo=min(w[0] for w in wr), wrong_pass_10_hi=max(w[1] for w in wr),
                                 wrong_pass_10_indep=np.mean(qi <= truth / 1.10),
                                 wrong_pass_20=np.mean(q <= truth / 1.20), wrong_fail_10=np.mean(q > truth / 0.90),
                                 coverage=hit[0] / K, coverage_lo=min(h[0] for h in hr), coverage_hi=max(h[1] for h in hr)))
                if n == full:
                    keep[(load, mode)] = q / truth
                    keep[(load, "indep")] = qi / truth
    return pd.DataFrame(rows), keep


def averaging(keep, over=1.10, draws=4000):
    """Wrong-pass rate if you average the p95 of K runs, by redrawing from the runs you have."""
    rng, rows = np.random.default_rng(0), []
    for (load, mode), q in keep.items():
        for K in (1, 3, 5):                         # more would reuse too many of the same runs
            if mode != "indep" and K <= len(q) // 3:
                m = np.array([rng.choice(q, K, replace=False).mean() for _ in range(draws)])
                rows.append(dict(load=load, arrivals=mode, runs_averaged=K, wrong_pass_10=np.mean(m <= 1 / over)))
    return pd.DataFrame(rows)


def finish(ax, fig, path):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def figures(t, keep, out, sim=None):
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 8, "legend.frameon": False})
    loads = sorted({k[0] for k in keep})
    q = {l: keep[(l, "poisson")] for l in loads if (l, "poisson") in keep}
    loads = list(q)
    n = int(t.n.max())
    K = min(len(v) for v in q.values())

    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    rng = np.random.default_rng(0)
    for i, l in enumerate(loads):
        lo, hi = np.quantile(keep[(l, "indep")], [.025, .975])
        ax.fill_between([i - .34, i + .34], lo, hi, color="#BBBBBB", alpha=.55, lw=0, zorder=0,
                        label="95% range if requests\nwere independent" if i == 0 else None)
        ax.plot(i + rng.uniform(-.13, .13, len(q[l])), q[l], MARKS[i], ms=4, color=COLORS[i], alpha=.65, mew=0)
        ax.plot([i - .24, i + .24], [np.median(q[l])] * 2, color="k", lw=2)
    ax.axhline(1, color="#6B6B6B", lw=1, ls="--", zorder=0)
    ax.text(len(loads) - .45, 1, "true\np95", va="center", fontsize=8, color="#6B6B6B")
    ax.set_xticks(range(len(loads)), [f"{l:.0%}" for l in loads])
    ax.set_xlim(-.5, len(loads) - .5)
    ax.margins(y=.08)
    ax.set_xlabel("Load (share of measured capacity)")
    ax.legend(loc="upper left")
    ax.set_ylabel("p95 TTFT of one run ÷ true p95")
    ax.set_title(f"What one benchmark run reports ({K} runs of {n} requests per load)", loc="left", fontsize=9)
    finish(ax, fig, out / "fig1_run_to_run.png")

    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    over = np.linspace(0, .5, 101)
    for i, l in enumerate(loads):
        y = np.array([np.mean(q[l] <= 1 / (1 + o)) for o in over]) * 100
        ax.plot(over * 100, y, color=COLORS[i], lw=1.6, marker=MARKS[i], markevery=20, ms=4.5, label=f"{l:.0%} load")
    ax.set_xlabel("How far the true p95 is over the limit (%)")
    ax.set_ylabel("Runs that wrongly pass (%)")
    ax.set_xlim(-1, 51)
    ax.set_ylim(-3, 103)
    ax.legend()
    ax.set_title("How often a violating server passes one run", loc="left", fontsize=9)
    finish(ax, fig, out / "fig2_wrong_pass.png")

    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    d = t[(t.arrivals == "poisson") & (t.n == n)]
    ax.errorbar(d.load * 100, d.coverage * 100, yerr=np.clip([(d.coverage - d.coverage_lo) * 100, (d.coverage_hi - d.coverage) * 100], 0, None),
                fmt="o", color=COLORS[0], ms=6, capsize=3, label="measured" if sim is not None else "this data")
    if sim is not None:
        s = sim[(sim.arrivals == "poisson") & (sim.n == sim.n.max())]
        ax.plot(s.load * 100 + .8, s.coverage * 100, "D", mfc="white", mec=COLORS[2], ms=6, label="simulated")
    ax.axhline(95, color="#6B6B6B", lw=1, ls="--", zorder=0)
    ax.text(d.load.max() * 100 + 5.5, 95, "promised\n95%", va="center", fontsize=8, color="#6B6B6B")
    ax.set_ylim(-3, 106)
    ax.set_xlim(d.load.min() * 100 - 5, d.load.max() * 100 + 5)
    ax.set_xlabel("Load (% of measured capacity)")
    ax.set_ylabel("Intervals that hold the true p95 (%)")
    ax.legend(loc="lower left")
    ax.set_title(f"Textbook 95% interval from one run of {n} requests", loc="left", fontsize=9)
    finish(ax, fig, out / "fig3_interval_coverage.png")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    p.add_argument("--sim")
    a = p.parse_args()
    out = pathlib.Path(a.folder) / "analysis"
    out.mkdir(exist_ok=True)
    runs = load_runs(a.folder)
    t, keep = summarise(runs)
    if t.empty:
        raise SystemExit("Not enough finished runs yet: each load needs its reference runs and at least 2 seeds.")
    t.to_csv(out / "summary.csv", index=False)
    av = averaging(keep)
    av.to_csv(out / "averaging.csv", index=False)
    sim = summarise(load_runs(a.sim))[0] if a.sim else None
    figures(t, keep, out, sim)
    show = ["load", "arrivals", "n", "true_p95_ms", "true_p95_err", "p95_cv", "p95_cv_indep", "spread_ratio", "p95_cv_same_seed",
            "p95_vs_true", "wrong_pass_10", "wrong_pass_10_indep", "coverage"]
    print(t[show].round(3).to_string(index=False))
    print("\nWrong passes (true p95 10% over) when K runs are averaged:")
    print(av.pivot_table(index=["load", "arrivals"], columns="runs_averaged", values="wrong_pass_10").round(3).to_string())
    print("\nChecks:")
    for l, se in t.groupby("load").true_p95_err.first().items():
        if se > .08:
            print(f"  load {l:.0%}: the 'true' p95 is itself uncertain by ±{se:.0%}; run a longer reference before trusting this row")
    for l in sorted({r["load"] for r in runs}):      # a queue that keeps growing means there is no steady p95 to find
        g = [np.median(x[-len(x) // 3:]) / np.median(x[:len(x) // 3]) for x in (r["t"][WARM:] for r in runs if r["load"] == l and r["kind"] == "ref") if len(x) > 300]
        if g and np.median(g) > 1.5:
            print(f"  load {l:.0%}: typical TTFT grew {np.median(g):.1f}x within the reference runs: overloaded, use a lower load")
    lag = max(r["lag"] for r in runs)
    print(f"  worst client lag (p99): {lag:.1f} ms" + ("  <-- too high, the client could not keep up" if lag > 5 else "  (fine)"))
    print(f"  failed requests: {sum(r['failed'] for r in runs)}\nSaved to {out}")


if __name__ == "__main__":
    main()
