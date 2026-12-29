"""Load generator for any OpenAI-compatible server (vLLM, llama.cpp's llama-server, mock_server.py).

  python bench.py check                    5 requests: does everything work?
  python bench.py capacity                 decode speed of one request + maximum requests/s
  python bench.py sweep --dry-run          print the plan and the time it will take
  python bench.py sweep                    do it (safe to stop and restart: finished runs are skipped)
"""
import argparse, asyncio, json, pathlib, platform, subprocess, sys, time
import aiohttp
import numpy as np
from common import arrival_seed, arrivals, make_plan, name_of, save_run


async def one(session, a, i, prompt, t0, sched):
    """Send one request at its scheduled time; stream the reply and note when tokens arrive."""
    delay = t0 + sched - time.perf_counter()
    if delay > 0:
        await asyncio.sleep(delay)
    sent = time.perf_counter() - t0
    first = last = float("nan")
    n_out, chunks, ok = 0, 0, 1
    body = dict(model=a.model, prompt=prompt, max_tokens=a.out_len, temperature=0, ignore_eos=True,
                stream=True, stream_options={"include_usage": True})
    try:
        async with session.post(a.url + "/v1/completions", json=body) as r:
            if r.status != 200:
                raise RuntimeError(f"HTTP {r.status}: {(await r.text())[:300]}")
            async for raw in r.content:
                if not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    break
                msg = json.loads(data)
                if "error" in msg:
                    raise RuntimeError(str(msg["error"])[:300])
                if msg.get("choices"):
                    last = time.perf_counter() - t0
                    if chunks == 0:
                        first = last
                    chunks += 1
                if msg.get("usage"):
                    n_out = msg["usage"]["completion_tokens"]
    except Exception as e:                      # failures are recorded, never dropped
        ok = 0
        if a.errors < 5:
            print(f"  request {i} failed: {type(e).__name__}: {e}", file=sys.stderr)
        a.errors += 1
    n_out = n_out or chunks
    if n_out != a.out_len:
        ok = 0
    tpot = (last - first) / (n_out - 1) * 1e3 if n_out > 1 else float("nan")
    return [i, round(sched, 6), round(sent, 6), round(first, 6), round(last, 6),
            round((first - sched) * 1e3, 3), round(tpot, 4), n_out, ok]


async def load_run(a, times, seed):
    """One run: every request gets its own random prompt, so nothing can be served from a cache."""
    rng = np.random.default_rng(1_000_003 * (seed + 1))
    prompts = rng.integers(1000, 100_000, size=(len(times), a.in_len)).tolist()
    a.errors = 0
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=1800)) as s:
        t0 = time.perf_counter() + 0.5
        return await asyncio.gather(*[one(s, a, i, p, t0, float(t)) for i, (p, t) in enumerate(zip(prompts, times))])


def gpu():
    q = "name,driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used"
    try:
        o = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10)
        return dict(zip(q.split(","), [x.strip() for x in o.stdout.strip().split(",")])) if o.returncode == 0 else {}
    except Exception:
        return {}


def software():
    from importlib.metadata import version, PackageNotFoundError
    d = {"python": platform.python_version(), "os": platform.platform()}
    for p in ("vllm", "torch", "transformers"):
        try:
            d[p] = version(p)
        except PackageNotFoundError:
            pass
    return d


def describe(rows):
    r = np.array(rows, float)
    good = r[r[:, 8] == 1]
    if not len(good):
        sys.exit("Every request failed. Is the server running, and is --model the name it serves?")
    lag = (r[:, 2] - r[:, 1]) * 1e3
    span = good[:, 4].max() - r[:, 1].min()
    return dict(n=len(r), failed=int(len(r) - len(good)), ttft_p50=round(float(np.median(good[:, 5])), 1),
                ttft_p95=round(float(np.quantile(good[:, 5], .95)), 1), tpot_p50=round(float(np.median(good[:, 6])), 2),
                req_per_s=round(len(good) / span, 3), client_lag_p99_ms=round(float(np.quantile(lag, .99)), 2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["check", "capacity", "sweep"])
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--in-len", type=int, default=512)
    p.add_argument("--out-len", type=int, default=128)
    p.add_argument("--out", default="results")
    p.add_argument("--loads", type=float, nargs="+", default=[0.5, 0.7, 0.8, 0.85])
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--repeats", type=int, default=5, help="exact replays of seed 1 per load (machine-noise control)")
    p.add_argument("--n", type=int, default=1000, help="requests per run")
    p.add_argument("--ref-n", type=int, nargs="+", default=[16000, 30000, 30000, 40000],
                   help="total reference requests per load, in the order of --loads")
    p.add_argument("--modes", nargs="+", default=["poisson"], choices=["poisson", "rescaled"])
    p.add_argument("--capacity", type=float, help="requests/s; default: <out>/capacity.json, else results/capacity.json")
    p.add_argument("--capacity-n", type=int, default=1500)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    out = pathlib.Path(a.out)

    if a.cmd == "check":
        d = describe(asyncio.run(load_run(a, np.arange(5) * 1.0, 1)))
        print(json.dumps(d, indent=1))
        print("OK" if d["failed"] == 0 else "PROBLEM: some requests failed or returned the wrong number of tokens")
        return

    if a.cmd == "capacity":
        asyncio.run(load_run(a, np.zeros(64), 2))                         # warm-up, thrown away
        single = [describe(asyncio.run(load_run(a, np.zeros(1), 10 + k))) for k in range(5)]
        burst = [describe(asyncio.run(load_run(a, np.zeros(a.capacity_n), 20 + k))) for k in range(3)]
        cap = float(np.median([b["req_per_s"] for b in burst]))
        d = dict(capacity_req_s=cap, burst_req_s=[b["req_per_s"] for b in burst],
                 single_request_tpot_ms=float(np.median([s["tpot_p50"] for s in single])),
                 single_request_ttft_ms=float(np.median([s["ttft_p50"] for s in single])),
                 in_len=a.in_len, out_len=a.out_len, model=a.model, gpu=gpu(), software=software())
        out.mkdir(parents=True, exist_ok=True)
        (out / "capacity.json").write_text(json.dumps(d, indent=1))
        print(json.dumps(d, indent=1))
        return

    cap = a.capacity
    if cap is None:
        f = next((d / "capacity.json" for d in (out, pathlib.Path("results")) if (d / "capacity.json").exists()), None)
        if f is None:
            sys.exit("Run `python bench.py capacity` first (or pass --capacity).")
        print(f"using the capacity measured in {f}")
        cap = json.loads(f.read_text())["capacity_req_s"]
    if len(a.ref_n) == 1:
        a.ref_n = a.ref_n * len(a.loads)
    if len(a.ref_n) != len(a.loads):
        sys.exit("--ref-n needs one number, or one per load.")
    plan = make_plan(a.loads, a.seeds, a.n, dict(zip(a.loads, a.ref_n)), a.modes, a.repeats)
    todo = [r for r in plan if not (out / (name_of(r) + ".csv")).exists()]
    secs = sum(r["n"] / (r["load"] * cap) + 8 for r in todo)
    print(f"capacity {cap:.2f} req/s | {len(plan)} runs planned, {len(todo)} to do | about {secs / 3600:.1f} h")
    if a.dry_run:
        return
    sw = software()
    asyncio.run(load_run(a, np.zeros(64), 3))                             # warm-up, thrown away
    for k, r in enumerate(todo, 1):
        time.sleep(3)
        rate = r["load"] * cap
        name = name_of(r)
        before = gpu()
        rows = asyncio.run(load_run(a, arrivals(rate, r["n"], arrival_seed(r), r["mode"]), r["seed"]))
        d = describe(rows)
        if d["failed"]:                                                   # overload, or a dead server?
            probe = asyncio.run(load_run(a, np.zeros(1), 4))
            if probe[0][8] != 1:
                sys.exit(f"The server stopped answering during {name}. That run was not saved. Restart the server and rerun this command.")
        save_run(out, name, rows, dict(r, rate=rate, capacity=cap, time=time.strftime("%Y-%m-%dT%H:%M:%S"),
                                       summary=d, gpu_before=before, gpu_after=gpu(), software=sw, source="server"))
        warn = "  <-- client running late, see README" if d["client_lag_p99_ms"] > 5 else ""
        print(f"[{k}/{len(todo)}] {name}: p50 {d['ttft_p50']} ms, p95 {d['ttft_p95']} ms, failed {d['failed']}{warn}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nStopped. Finished runs are kept; run the same command to carry on.")
