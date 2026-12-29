"""A pretend LLM server for testing bench.py on a machine with no GPU (your MacBook, for example).
It sleeps instead of computing, using the same step-time rule as simulate.py. Its numbers mean nothing.

  python mock_server.py          then, in a second terminal:   python bench.py check
"""
import asyncio, json, time
from aiohttp import web

T0, C, TP, BUDGET, MAX_SEQS = 6e-3, 1e-4, 1 / 12000, 2048, 128
waiting, wake = [], asyncio.Event()


async def engine(app):
    active, partial = [], None
    clock = time.perf_counter()
    while True:
        if not active and not waiting and partial is None:
            wake.clear()
            await wake.wait()
            clock = time.perf_counter()
        room, used, started = BUDGET - len(active), 0, []
        while room > 0:
            if partial is None:
                if not waiting or len(active) + len(started) >= MAX_SEQS:
                    break
                partial = waiting.pop(0)
            k = min(room, partial["left"])
            partial["left"] -= k
            room, used = room - k, used + k
            if partial["left"] == 0:
                started.append(partial)
                partial = None
        clock += T0 + C * len(active) + TP * used
        await asyncio.sleep(max(0, clock - time.perf_counter()))
        for r in active + started:
            r["todo"] -= 1
            r["q"].put_nowait(r["todo"])
        active = [r for r in active + started if r["todo"] > 0]


async def completions(request):
    b = await request.json()
    r = dict(left=len(b["prompt"]), todo=b["max_tokens"], q=asyncio.Queue())
    waiting.append(r)
    wake.set()
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(request)
    todo = 1
    while todo > 0:
        todo = await r["q"].get()
        await resp.write(b"data: " + json.dumps({"choices": [{"index": 0, "text": " x"}]}).encode() + b"\n\n")
    await resp.write(b"data: " + json.dumps({"choices": [], "usage": {"completion_tokens": b["max_tokens"]}}).encode() + b"\n\ndata: [DONE]\n\n")
    return resp


async def start(app):
    app["engine"] = asyncio.create_task(engine(app))

app = web.Application(client_max_size=2**26)
app.router.add_post("/v1/completions", completions)
app.on_startup.append(start)
web.run_app(app, host="127.0.0.1", port=8000)
