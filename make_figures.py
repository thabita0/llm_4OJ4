"""Rebuilds Figures 1-4 and Tables 3 and 4 of the report.

  python make_figures.py                   the report's own data: writes figures/ and tables/ (about a minute)
  python make_figures.py --data my_data    your own runs: writes my_data/figures/ and my_data/tables/

The data folder must hold session1/ (normal runs, replays and reference runs). Two more are optional:
session2/ (needed for Table 4 and Figure 4) and a folder starting with "reference", whose runs replace
the reference runs of session1 at the same request rate.
"""
import argparse, json, pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, MultipleLocator, NullFormatter, NullLocator
from scipy.stats import spearmanr

from analyze import COLORS, MARKS, WARM, independent_runs, p95, textbook_interval, truth_with_range, wilson
from common import arrival_seed, arrivals
from simulate import simulate

HERE = pathlib.Path(__file__).resolve().parent
RATE, COLOR, MARK = {}, {}, {}                           # filled from the data: share of capacity -> requests per second
TUNED = (3, 5, 8, 12)                                    # traffic patterns used to tune the queueing model
FIRST_RUN = "L85_same_s0001r1_poisson"                   # the report's data only: left out of the replay check (Section 4.6)
GREY = "#6B6B6B"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})


def load(folder):
    """{run name: (metadata, one row per request)}"""
    folder = pathlib.Path(folder)
    meta = [json.loads(line) for line in open(folder / "manifest.jsonl")]
    return {m["name"]: (m, pd.read_csv(folder / (m["name"] + ".csv")).sort_values("idx")) for m in meta}


def waits(d):
    """Time to first token in ms. A failed request counts as slower than all others."""
    return np.where(d.ok == 1, d.ttft_ms, np.inf)


def pick(runs, rate, *kinds):
    return [(m, d) for m, d in runs.values() if m["load"] == rate and m["kind"] in kinds]


def cv(x):
    return np.std(x, ddof=1) / np.mean(x)


def table3(s1, ref_extra, left_out):
    rows, keep = [], {}
    for l in RATE:
        q = np.array([p95(waits(d)) for _, d in pick(s1, l, "run")])
        # in the report, the reference at 11.8 per second was recorded again in a longer, separate session
        refs = [waits(d)[WARM:] for _, d in pick(ref_extra, l, "ref") or pick(s1, l, "ref")]
        if not refs or len(q) < 2:
            raise SystemExit(f"{RATE[l]} per second needs its reference runs and at least 2 normal runs.")
        truth, lo, hi, pool = truth_with_range(refs)
        fake = independent_runs(pool, 1000)
        cv_fake = fake.std() / fake.mean()
        boot = np.random.default_rng(0).choice(q, (4000, len(q)))
        ratio = np.quantile(boot.std(axis=1, ddof=1) / boot.mean(axis=1) / cv_fake, [.025, .975])
        hits = sum(a <= truth <= b for a, b in (textbook_interval(waits(d)) for _, d in pick(s1, l, "run")))
        c_lo, c_hi = wilson(hits, len(q))
        # machine share: replays of pattern 1 plus the normal run with the same traffic
        same = [p95(waits(d)) for m, d in pick(s1, l, "same", "run") if m["seed"] == 1 and m["name"] != left_out]
        band = np.quantile(fake / truth, [.025, .975])
        rows.append(dict(requests_per_s=RATE[l], true_p95_ms=round(truth, 1), true_p95_range_pct=round((hi - lo) / 2 / truth * 100, 1),
                         spread_ratio=round(cv(q) / cv_fake, 2), spread_lo=round(ratio[0], 1), spread_hi=round(ratio[1], 1),
                         interval_correct=hits / len(q), interval_lo=round(c_lo, 2), interval_hi=round(c_hi, 2),
                         wrong_pass=np.mean(q <= truth / 1.1), wrong_fail=np.mean(q > truth / .9),
                         runs_outside_band=int(((q / truth < band[0]) | (q / truth > band[1])).sum()),
                         machine_share=round((cv(same) / cv(q)) ** 2, 2) if len(same) > 2 else np.nan))
        keep[l] = q / truth, band
    return pd.DataFrame(rows), keep


def fig1(keep, out):
    g = np.random.default_rng(3)
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    for i, l in enumerate(RATE):
        q, band = keep[l]
        ax.fill_between([i - .36, i + .36], *band, color="#BBBBBB", alpha=.6, lw=0, zorder=0,
                        label="95% range if requests\nwere independent" if i == 0 else None)
        ax.plot(i + g.uniform(-.17, .17, len(q)), q, MARK[l], color=COLOR[l], ms=3.8, mew=0, alpha=.75)
    ax.axhline(1, color=GREY, lw=.9, ls="--", zorder=1)
    every = np.concatenate([q for q, _ in keep.values()])
    ax.set_xticks(range(len(RATE)), [str(r) for r in RATE.values()])
    ax.set(xlim=(-.55, len(RATE) - .45), ylim=(min(.7, every.min() * .95), max(2.5, every.max() * 1.05)), xlabel="Requests per second", ylabel="p95 of one run ÷ true p95",
           title="Runs scatter more than independence predicts")
    ax.legend(loc="upper left")
    fig.savefig(out / "fig1_single_runs.png")


def fig2(t3, out):
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    c = t3.interval_correct * 100
    n = len(t3)
    ax.errorbar(range(n), c, yerr=np.clip([c - t3.interval_lo * 100, t3.interval_hi * 100 - c], 0, None), fmt="o", color="#4477AA", ms=6, capsize=3, lw=1.3)
    ax.axhline(95, color=GREY, lw=.9, ls="--", zorder=0)
    ax.text(n - .5, 97, "promised: 95%", ha="right", va="bottom", fontsize=7, color="#4D4D4D")
    ax.set_xticks(range(n), [str(r) for r in RATE.values()])
    ax.set(xlim=(-.5, n - .45), ylim=(0, 108), yticks=[0, 25, 50, 75, 100], xlabel="Requests per second",
           ylabel="Intervals containing the true p95 (%)", title="Standard intervals miss the true p95 too often")
    fig.savefig(out / "fig2_interval_coverage.png")


def queueing_model(s1):
    """Predicts each run's p95 from its arrival times alone. Tuned on 4 of the 20 traffic patterns at each rate."""
    seen = {(m["load"], m["seed"]): d.ttft_ms for l in RATE for m, d in pick(s1, l, "run")}
    times = {(m["load"], m["seed"]): arrivals(m["load"] * m["capacity"], m["n"], arrival_seed(m)) for l in RATE for m, _ in pick(s1, l, "run")}

    def predict(l, seed, t0, c, tp):
        a = times[l, seed]
        first, _ = simulate(a, 512, 128, 2048, 128, t0, c, tp)
        x = (first - a) * 1e3
        return np.median(x), np.quantile(x, .95)

    best = None
    for tp in (1 / 14000, 1 / 12000, 1 / 11000, 1 / 10000):
        for t0 in (4.5e-3, 5.4e-3):
            for c in np.array([.04, .07, .10, .13, .16, .19]) * 1e-3:
                e = np.array([(*predict(l, s, t0, c, tp), seen[l, s].median(), seen[l, s].quantile(.95)) for l in RATE for s in TUNED])
                offset = np.median(e[:, 2] - e[:, 0])
                err = np.mean(np.abs(np.log((e[:, 0] + offset) / e[:, 2])) + np.abs(np.log((e[:, 1] + offset) / e[:, 3])))
                if best is None or err < best[0]:
                    best = err, (t0, c, tp), offset
    _, setting, offset = best
    return pd.DataFrame([dict(load=l, seed=s, predicted=predict(l, s, *setting)[1] + offset, measured=x.quantile(.95))
                         for (l, s), x in seen.items()])


def fig3(p, out):
    fig, ax = plt.subplots(figsize=(3.5, 3.3))
    both = p[["predicted", "measured"]].values
    fits = both.min() > 115 and both.max() < 740         # the report's axis range; other data gets its own
    lo, hi = (112, 760) if fits else (both.min() * .9, both.max() * 1.1)
    ax.plot([lo, hi * .92], [lo, hi * .92], color=GREY, lw=1, ls="--", zorder=0)
    for l, g in p.groupby("load"):
        ax.plot(g.predicted, g.measured, MARK[l], color=COLOR[l], ms=4.2, mew=0, alpha=.75, label=f"{RATE[l]} requests/s")
    ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), xlabel="p95 TTFT predicted from the traffic alone (ms)",
           ylabel="p95 TTFT measured on the GPU (ms)", title="The traffic pattern predicts which runs look slow")
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_locator(FixedLocator([125, 200, 300, 450, 700]) if fits else LogLocator(base=10, subs=(1, 2, 3, 5)))
        a.set_minor_locator(NullLocator())
        a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    w = p.loc[p.measured.idxmax()]
    ax.annotate("slowest run", (w.predicted, w.measured), xytext=(w.predicted / 1.95, w.measured * 1.02), fontsize=7, va="center",
                arrowprops=dict(arrowstyle="-", lw=.6, color=GREY, shrinkB=3))
    ax.legend(loc="lower right", handletextpad=.2)
    fig.savefig(out / "fig3_queueing_model.png")


def table4(s1, s2):
    def runs(s):
        return pd.DataFrame([dict(load=m["load"], seed=m["seed"], p95=m["summary"]["ttft_p95"], tpot=m["summary"]["tpot_p50"])
                             for m, _ in s.values() if m["kind"] == "run"])
    j = runs(s1).merge(runs(s2), on=["load", "seed"], suffixes=("_1", "_2"))
    rng, rows = np.random.default_rng(0), []
    for l, g in j.groupby("load"):
        a, b = g.p95_1.values, g.p95_2.values
        r = spearmanr(a, b)[0]
        boot = []
        for _ in range(10000):
            i = rng.integers(0, len(g), len(g))
            boot.append(spearmanr(a[i], b[i])[0])
        shuffled = [spearmanr(a, rng.permutation(b))[0] >= r for _ in range(10000)]
        rows.append(dict(requests_per_s=RATE[l], rank_correlation=round(r, 2), lo=round(np.nanpercentile(boot, 2.5), 2),
                         hi=round(np.nanpercentile(boot, 97.5), 2), p_value=round(np.mean(shuffled), 4),
                         median_p95_change_pct=round((np.median(b / a) - 1) * 100), median_tpot_change_pct=round((np.median(g.tpot_2 / g.tpot_1) - 1) * 100)))
    return pd.DataFrame(rows), j


def fig4(t4, j, out):
    rows = (len(t4) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(7.2, 2.8 * rows), squeeze=False)
    for ax, (l, g), r, letter in zip(axes.flat, j.groupby("load"), t4.itertuples(), "abcdefgh"):
        one = g.seed == 1
        ax.scatter(g.p95_1[~one], g.p95_2[~one], s=18, color="#2b6cb0", zorder=3, label="other patterns")
        ax.scatter(g.p95_1[one], g.p95_2[one], s=26, marker="D", facecolor="white", edgecolor="#c05621", lw=1.3, zorder=4, label="pattern 1")
        lo, hi = min(g.p95_1.min(), g.p95_2.min()) * .92, max(g.p95_1.max(), g.p95_2.max()) * 1.08
        ax.plot([lo, hi], [lo, hi], color=GREY, lw=.8, ls="--", zorder=1)
        ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), xlabel="session 1 p95 TTFT (ms)", ylabel="session 2 p95 TTFT (ms)",
               title=f"{RATE[l]} req/s: rank correlation {r.rank_correlation:.2f}")
        for a in (ax.xaxis, ax.yaxis):
            a.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5)) if hi / lo > 3 else MultipleLocator(10 if hi < 200 else 20 if hi < 300 else 25))
            a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            a.set_minor_formatter(NullFormatter())
        ax.text(-.18, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold")
    axes.flat[len(t4) - 1].legend(loc="lower right")
    for ax in axes.flat[len(t4):]:
        ax.remove()
    fig.tight_layout()
    fig.savefig(out / "fig4_two_sessions.png")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--data", type=pathlib.Path, default=HERE / "data", help="folder that holds session1/")
    data = a.parse_args().data.resolve()
    report = data == HERE / "data"
    out = HERE if report else data
    fig, tab = out / "figures", out / "tables"
    fig.mkdir(exist_ok=True)
    tab.mkdir(exist_ok=True)

    s1 = load(data / "session1")
    s2 = load(data / "session2") if (data / "session2" / "manifest.jsonl").exists() else {}
    extra = {k: v for f in sorted(data.glob("reference*")) for k, v in load(f).items()}
    for i, (l, r) in enumerate(sorted({(m["load"], round(m["rate"], 1)) for m, _ in s1.values() if m["kind"] == "run"})):
        RATE[l], COLOR[l], MARK[l] = r, COLORS[i % len(COLORS)], MARKS[i % len(MARKS)]
    every = [d for s in (s1, s2, extra) for _, d in s.values()]
    print(f"{sum(map(len, every)):,} requests, {sum(int((d.ok != 1).sum()) for d in every)} failed")
    late = max(((d.sent_s - d.sched_s) * 1e3).quantile(.99) for d in every)
    print(f"requests sent late, worst run (99th percentile): {late:.1f} ms" + ("  <-- too late, repeat that run" if late > 5 else "") + "\n")

    t3, keep = table3(s1, extra, FIRST_RUN if report else None)
    t3.to_csv(tab / "table3_main_results.csv", index=False)
    print("Table 3\n" + t3.to_string(index=False) + "\n")
    fig1(keep, fig)
    fig2(t3, fig)

    if s2:
        t4, j = table4(s1, s2)
        t4.to_csv(tab / "table4_two_sessions.csv", index=False)
        print("Table 4\n" + t4.to_string(index=False) + "\n")
        fig4(t4, j, fig)
    else:
        print("No session2 folder: Table 4 and Figure 4 skipped\n")

    if all(set(TUNED) < {m["seed"] for m, _ in pick(s1, l, "run")} for l in RATE):
        print("Tuning the queueing model (the slow part) ...")
        p = queueing_model(s1)
        fig3(p, fig)
        p.round(1).to_csv(tab / "queueing_model_predictions.csv", index=False)
        for l, g in p[~p.seed.isin(TUNED)].groupby("load"):
            print(f"  {RATE[l]} per second: rank correlation {spearmanr(g.predicted, g.measured)[0]:.2f} on the {len(g)} patterns not used for tuning")
    else:
        print(f"Figure 3 skipped: tuning needs traffic patterns {TUNED} at every rate")
    print(f"\nSaved to {fig} and {tab}")


if __name__ == "__main__":
    main()
