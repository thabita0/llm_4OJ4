# How far can one LLM benchmark run be trusted?

Code and raw data for an ELECENG 4OJ4 research report, McMaster University, December 2026. Figure, table and section names below are the ones used in the report.

**Question.** How often does one benchmark run give a misleading 95th-percentile time to first token (p95 TTFT), and how does this change as the server gets busier?

**Short answer.** The p95 of a 1,000-request run varied more than standard statistics assume: about 3 times more at the two middle request rates, and roughly 5 to 10 times more at the highest. The standard 95% interval contained the true p95 in only 25-45% of runs at the three busier rates. Within one session, the main cause was the traffic, not the hardware.

**Contents**

1. [Files and data](#1-files-and-data)
2. [Rebuild the figures and tables](#2-rebuild-the-figures-and-tables) (no GPU, about 5 minutes)
3. [Repeat the experiment](#3-repeat-the-experiment) (needs an NVIDIA GPU, about 10 hours of running)
4. [Plot your own runs](#4-plot-your-own-runs)
5. [Try the steps without a GPU](#5-try-the-steps-without-a-gpu)
6. [If something goes wrong](#6-if-something-goes-wrong)

## 1. Files and data

| File | What it does |
|---|---|
| `make_figures.py` | rebuilds the report's figures and tables, or plots new runs |
| `bench.py` | load generator: sends the requests and records every one |
| `simulate.py` | queueing model of the server |
| `analyze.py` | statistics used by `make_figures.py`, and a quick summary of one set of runs |
| `common.py` | arrival times and file format, shared by the other scripts |
| `start_server.sh` | starts vLLM with the settings used in the report |
| `mock_server.py` | pretend server, for trying the steps without a GPU |

| Data folder | Runs | What it is |
|---|---|---|
| `data/session1` | 116 | main runs, 17 December 2026, overnight |
| `data/session2` | 80 | the same traffic again that evening, after a reboot |
| `data/reference_11.8` | 4 | longer reference for 11.8 requests per second, used instead of the one in `session1` |
| `data/early_runs/clock_free` | 18 | trial runs before the GPU clock was fixed (not in the results) |
| `data/early_runs/clock_fixed` | 8 | first runs with the clock fixed, used only to estimate capacity (Appendix A, "Capacity estimate") |

Each run is one CSV file with one row per request:

| Column | Meaning |
|---|---|
| `idx` | request number within the run |
| `sched_s`, `sent_s` | when the request was due and when it was sent, in seconds |
| `first_s`, `done_s` | when the first token and the last token arrived |
| `ttft_ms` | time to first token, measured from `sched_s` |
| `tpot_ms` | time per output token |
| `n_out`, `ok` | tokens returned, and 1 if the request succeeded |

`manifest.jsonl` in each folder has one line per run, with its settings, a summary, GPU readings and software versions.

File names look like `L85_run_s0014_poisson.csv`:

- `L50`, `L70`, `L80`, `L85` are 7.3, 10.3, 11.8 and 12.5 requests per second in the two sessions and the reference. The early runs used other rates, which are in their `manifest.jsonl`.
- `run` is a normal run, `ref` a long reference run and `same` a replay of traffic pattern 1.
- `s0014` is traffic pattern 14.

**One exclusion.** `session1/L85_same_s0001r1_poisson.csv` was the first run of session 1 and was far slower than its replays. It is left out of the replay check only (see "Decided in Advance" in the report).

## 2. Rebuild the figures and tables

This works on macOS, Linux and WSL, with Python 3.10 or newer. On a Mac, open Terminal and type `python3 --version` to check. If it is missing or older, install it from python.org.

**Step 1.** Download this repository and go to its folder.

```bash
git clone https://github.com/thabita0/llm_4OJ4.git
cd llm_4OJ4
```

Without Git, click **Code > Download ZIP** on the GitHub page and unzip it. Then type `cd ` in Terminal and drag the folder into the window.

**Step 2.** Install the Python packages in a private environment (once only).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Step 3.** Run the script. It takes about a minute.

```bash
python make_figures.py
```

To run it again later, go back to the folder with `cd`, then `source .venv/bin/activate`, then Step 3.

**What you get**

| Output | In the report |
|---|---|
| `figures/fig2_single_runs.png` | Figure 2, each run against the true p95 |
| `figures/fig3_interval_coverage.png` | Figure 3, how often the standard interval is right |
| `figures/fig4_queueing_model.png` | Figure 4, measured against predicted p95 |
| `figures/fig5_two_sessions.png` | Figure 5, session 1 against session 2 |
| `tables/table3_main_results.csv` | Table 3. Also the runs outside the grey band ("Results") and the machine share ("Traffic Is the Main Cause within one session") |
| `tables/table4_two_sessions.csv` | Table 4 |
| `tables/queueing_model_predictions.csv` | the points in Figure 4 |

Figure 1 is a drawn diagram, and Tables 1 and 2 hold no results, so the script does not make them.

**Check that it worked.** The first line should say `356,000 requests, 5 failed`, and the main columns of Table 3 should be:

| requests_per_s | true_p95_ms | spread_ratio | interval_correct | wrong_pass | wrong_fail |
|---|---|---|---|---|---|
| 7.3 | 147.9 | 2.15 | 0.75 | 0.05 | 0.10 |
| 10.3 | 190.9 | 3.03 | 0.45 | 0.00 | 0.30 |
| 11.8 | 238.7 | 3.06 | 0.45 | 0.10 | 0.25 |
| 12.5 | 266.5 | 9.84 | 0.25 | 0.15 | 0.45 |

The random steps use fixed seeds, so the numbers should come out the same each time.

## 3. Repeat the experiment

Your numbers will not match the report exactly, even on the same hardware. The report found shifts of up to 20% between two sessions on one PC.

### 3.1 What you need

| | Used in the report |
|---|---|
| GPU | NVIDIA RTX 3080 Ti, 12 GB, driver 610.60 |
| CPU and memory | Intel Core i5-12400F, 32 GB |
| System | Windows with WSL2 (Ubuntu 24.04) |
| Software | vLLM 0.35.0, PyTorch 2.14.0, Transformers 5.25.1, Python 3.12.3 |
| Model | Qwen/Qwen2.5-1.5B-Instruct (about 3 GB, downloaded on first start) |

Native Linux also works. Skip the Windows steps and run the `nvidia-smi` commands with `sudo`.

### 3.2 Prepare Windows

Update the NVIDIA driver, then open PowerShell **as administrator**:

```powershell
wsl --install -d Ubuntu-24.04
wsl --update
powercfg /change standby-timeout-ac 0
```

The last line stops the PC sleeping while plugged in. Pause Windows Update too. Do **not** install an NVIDIA driver inside Ubuntu, because it uses the Windows one.

### 3.3 Install the software in Ubuntu

Keep the folder in your Ubuntu home, not under `/mnt/c`, which is much slower.

```bash
nvidia-smi                                 # must show your GPU
sudo apt update && sudo apt install -y git build-essential python3-dev
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc

cd ~
git clone https://github.com/thabita0/llm_4OJ4.git
cd llm_4OJ4
uv venv --python 3.12
source .venv/bin/activate
uv pip install vllm==0.35.0 --torch-backend=auto
uv pip install -r requirements.txt
```

### 3.4 Fix the GPU clock

Without this, the card slows itself down as it heats up. In PowerShell **as administrator**:

```powershell
nvidia-smi -lc 1300
```

The setting is lost at every reboot, so set it again before each session. Pick a speed your card can hold when hot. To undo it, run `nvidia-smi -rgc`.

### 3.5 Start the server

In a first Ubuntu window, left open the whole time:

```bash
cd ~/llm_4OJ4 && source .venv/bin/activate
bash start_server.sh
```

Wait for `Application startup complete`. The script turns prefix caching off and limits each step to 128 requests and 2,048 tokens, as in the report.

### 3.6 Check it, then choose the request rates

In a second Ubuntu window:

```bash
cd ~/llm_4OJ4 && source .venv/bin/activate
python bench.py check                      # must end with OK
python bench.py capacity --out my_data     # sends everything at once, a few minutes
```

The rates are set as 50, 70, 80 and 85% of a **working capacity**.

- **Same setup as the report:** use `14.7`.
- **Different setup:** the capacity test gives too high a number (about 15% too high in the report). Start with your result divided by 1.15, then test it with steady traffic:

```bash
python bench.py sweep --capacity 14.7 --loads 0.85 --seeds 3 --repeats 0 --ref-n 0 --out steady_check
```

If p95 is in seconds, not hundreds of milliseconds, the server is overloaded. Lower the capacity and try again with a new `--out` folder.

Use the same `--capacity` in every command below, in place of `14.7`.

### 3.7 Run the sessions

Close other programs first. Add `--dry-run` to any command to see how long it will take.

**Session 1** (about 6 hours, best overnight). At each rate: 20 normal runs, 5 replays of pattern 1 and 4 long reference runs, in random order.

```bash
python bench.py sweep --capacity 14.7 --out my_data/session1
```

**Longer reference at 80% load** (about 1.5 hours, optional). The report needed this because the first reference at that rate was too uncertain.

```bash
python bench.py sweep --capacity 14.7 --loads 0.8 --seeds 0 --repeats 0 --ref-n 60000 --out my_data/reference
```

**Session 2** (about 2.5 hours). Reboot the PC, fix the clock again (3.4), restart the server (3.5), then:

```bash
python bench.py sweep --capacity 14.7 --repeats 0 --ref-n 0 --out my_data/session2
```

This sends exactly the same 20 traffic patterns as session 1, because the arrival times and prompts come from fixed seeds.

**Stopping is safe.** Press Ctrl+C, then run the same command to carry on. Finished runs are kept.

**While it runs**, each line shows p50, p95 and failures. Watch for `client running late`, which means the PC could not send requests on time. Delete that run's CSV file and run the command again.

## 4. Plot your own runs

```bash
python make_figures.py --data my_data
```

This writes Figures 2-5 and Tables 3 and 4 to `my_data/figures/` and `my_data/tables/`, and leaves the report's own figures alone.

| Folder in `my_data` | Needed for |
|---|---|
| `session1` | everything (required) |
| any folder starting with `reference` | replaces the session 1 reference at the same rate (optional) |
| `session2` | Table 4 and Figure 5 (optional) |

You can copy `my_data` to a Mac or another PC and plot it there. No GPU is needed for this step.

How to read `table3_main_results.csv`:

| Column | Meaning |
|---|---|
| `true_p95_ms`, `true_p95_range_pct` | true p95 from the reference runs, and its uncertainty (±%). Above about 8%, record a longer reference |
| `spread_ratio` | how much more p95 varies than it would with independent requests. 1 means no extra spread |
| `interval_correct` | share of runs whose standard 95% interval contains the true p95. It should be 0.95 |
| `wrong_pass`, `wrong_fail` | share of runs with the wrong verdict when the true p95 is 10% over or under the limit |
| `runs_outside_band` | runs outside the grey band in Figure 2 |
| `machine_share` | how much of the variation remains when the traffic is identical |

Three things differ from the report when you use your own data:

- No run is left out. The exclusion in part 1 of this README applies only to the report's data.
- Figure 4 needs traffic patterns 3, 5, 8 and 12 at every rate, so keep at least 12 seeds.
- The queueing model assumes 512 tokens in, 128 out and the limits in `start_server.sh`. If you change these, change them in `queueing_model()` too.

## 5. Try the steps without a GPU

The pretend server lets you practise on any computer. **Its numbers mean nothing.** Do Steps 1 and 2 of part 2 above first, then:

```bash
python mock_server.py                      # leave this running
```

In a second Terminal window, in the same folder, with `source .venv/bin/activate`:

```bash
python bench.py check
python bench.py sweep --capacity 14.7 --loads 0.8 0.85 --seeds 2 --repeats 2 --n 60 --ref-n 1040 --out practice/session1
python make_figures.py --data practice
```

This takes about 5 minutes. It skips Figure 4 and Figure 5, because there are too few runs and no second session.

## 6. If something goes wrong

| Problem | Try |
|---|---|
| `command not found: python` | use `python3`, or run `source .venv/bin/activate` first |
| `No module named ...` | activate the environment, then `pip install -r requirements.txt` |
| `Failed to find C compiler` or `Python.h: No such file` | `sudo apt install -y build-essential python3-dev` |
| GPU out of memory when the server starts | close other programs, then `GPU_MEM=0.70 bash start_server.sh` |
| Server is killed while loading | WSL ran out of memory. In `C:\Users\YOU\.wslconfig`, put `[wsl2]` on one line and `memory=16GB` on the next, then run `wsl --shutdown` in PowerShell and reopen Ubuntu |
| `Every request failed` | the server is not running or not ready yet |
| p95 of several seconds | the server is overloaded. Use a lower `--capacity` and a new `--out` folder |
| `... needs its reference runs and at least 2 normal runs` | session 1 has not finished. Run the same sweep command again |
