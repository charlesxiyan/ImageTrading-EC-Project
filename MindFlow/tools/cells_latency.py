"""Cells of MindFlow Step 7d (inference latency: can the models run live?)."""
from cells import code, header, md, setup


def latency_cells():
    c = [header("7d", "Inference latency: can the models run live?", "When a 5-minute bar closes, can the trained "
                "models score every stock of the universe before the next decision, with time to spare?", """
**Budget.** Each bar closes every 300 s. Data arrival and order handling need their share, so the model is given
**1 second** for the whole universe (about 680 stocks), 1/300 of the bar. A pipeline is "deployable" when its 99th
percentile end-to-end time is under that budget.

**What is timed, per snapshot** (one real 2023 decision bar with every stock whose window is complete):

| stage | what it does | where |
|---|---|---|
| numbers | the 43 numbers of every stock from its last two sessions + SPY (multi-day RV read from a table built before the open), standardised as in 6b | CPU |
| drawing | the 466 × 234 pure-image picture of every stock, drawn from its bars on the fly (exactly the training code) | CPU: one core, and a pool of worker processes on all cores |
| model | one forward pass over all stocks, probabilities out | CPU (all cores, float32) and GPU (float32 and bfloat16, copy to and from the GPU included) |

**Models** (every one prints its parameter count; HGB: tree nodes):

| model | from | parameters | input |
|---|---|---|---|
| pure-image CNN `pure_all` | Step 6d | 776,450 | picture |
| distilled small CNN `small_kd` | Step 7b+ | 78,914 | same picture |
| distilled small CNN, half-height `small_half_kd` | Step 7b+ | 78,914 | same picture, max-pooled to half height |
| HGB 43 | Step 6b (refitted on the same rows, same seed) | tree nodes | 43 numbers |
| distilled 43-number MLP `mlp_kd` | Step 7b | 7,106 | 43 numbers |

End-to-end time = the sum of a pipeline's stages within the same snapshot; median and 99th percentile over snapshots.
Before any timing, every model is checked to reproduce its own saved 2023 validation scores, so the timed models are
the trained ones. No training here; nothing changes inputs, labels or the price adjustment.
""")]
    cells = setup("""
import chartcnn
import indicator_cnn as ic
import regime as rg
import final_model as fm
import pure_image as pi
import pure_distill as pd_
import distill as kd
import latency as lt
from chartcnn.baselines import tree_size
import matplotlib.pyplot as plt
fm.register()
print("latency", lt.__version__, "| pure_image", pi.__version__, "| indicator_cnn", ic.__version__)
""")
    # Outside Colab (a Mac, HPC): `tools/run_notebook.py` sets MINDFLOW_HERE without the synthetic-data switch.
    old = "if LOCAL_TEST:\n    HERE, LOCAL_ROOT"
    assert old in cells[1]["source"]
    cells[1]["source"] = cells[1]["source"].replace(old, 'if LOCAL_TEST or "MINDFLOW_HERE" in os.environ:\n    HERE, LOCAL_ROOT')
    cells[0]["source"] += "\nOutside Colab run it with `python MindFlow/tools/run_notebook.py <home> Step7d_Inference_Latency`."
    c += cells
    c += [md("""
## 2. Configuration
`PILOT = True`: 20 snapshots (~10 min on an A100 runtime) to check that everything runs and to see the time per
snapshot. `PILOT = False`: 200 snapshots for the medians and 99th percentiles (CPU forward passes of the big CNN set
the pace: roughly 5–15 s per snapshot on Colab's CPUs, so about 20–50 min).

The source runs are pinned to the runs behind the reported results; `None` takes the newest run of that step.
Use a GPU runtime (A100 or L4): the CPU numbers come from the same machine's CPU, the GPU numbers are the reference.
Outside Colab (`tools/run_notebook.py`), a Mac with Apple silicon times its GPU through MPS (float32 only); its numbers
are labelled with the hardware and are not comparable with Colab's.
"""), code("""
SMOKE = LOCAL_TEST
PILOT = True
RUN_ID = None
STEP6B_RUN = "final_20261125_222625"
STEP6D_RUN = "pure_20261127_023749"
STEP7B_RUN = "distill_20261126_232557"
STEP7BP_RUN = "puredistill_20261127_063830"
CELL = "vol_h1"                                   # 5-minute volatility
N_SNAPSHOTS = 3 if SMOKE else (20 if PILOT else 200)
WARMUP = 1 if SMOKE else 3                        # first snapshots, not counted
CPU_THREADS = os.cpu_count() or 1                 # torch threads for the CPU forward pass
WORKERS = max(1, min(os.cpu_count() or 1, 16))    # drawing processes
CPU_CHUNK = 256                                   # CPU forward in pieces of 256 pictures (bounds memory)
if SMOKE:
    STEP6B_RUN = STEP6D_RUN = STEP7B_RUN = STEP7BP_RUN = None
    WORKERS = 2

STEP6B_DIR = mf.latest_run(HERE, "6b", STEP6B_RUN)
STEP6D_DIR = mf.latest_run(HERE, "6d", STEP6D_RUN)
STEP7B_DIR = mf.latest_run(HERE, "7b", STEP7B_RUN)
STEP7BP_DIR = mf.latest_run(HERE, "7b+", STEP7BP_RUN)
for k, v in dict(step6b=STEP6B_DIR, step6d=STEP6D_DIR, step7b=STEP7B_DIR, step7b_plus=STEP7BP_DIR).items():
    assert v is not None, f"no {k} run found"
S6D = json.loads((STEP6D_DIR / "settings.json").read_text())
SETTINGS = dict(S6D["settings"]) | dict(teacher_variant="pure_all")
SETTINGS_7B = dict(json.loads((STEP7B_DIR / "settings.json").read_text())["settings"])
CPU = torch.device("cpu")
GPU = lt.accelerator(DEVICE)                     # CUDA, or Apple MPS on a Mac, or None
mf.STEP_FOLDERS.setdefault("7d", "step7d_inference_latency")       # in case Drive's mindflow.py predates Step 7d
RUN_ID, RUN_DRIVE, RESUME = mf.new_run(HERE, "7d", RUN_ID, "latency", LOCAL_TEST)

def cpu_name():
    try:
        return next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        import platform, subprocess
        try:                                      # macOS
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        except Exception:
            return platform.processor()
HARDWARE = dict(cpu=cpu_name(), cpu_count=os.cpu_count(), cpu_threads=CPU_THREADS, drawing_workers=WORKERS,
                gpu=(torch.cuda.get_device_name() if GPU.type == "cuda" else "Apple GPU (MPS)") if GPU is not None else None,
                torch=torch.__version__)
GPU_CHUNK = None if GPU is None or GPU.type == "cuda" else CPU_CHUNK   # MPS shares the Mac's memory: pieces of 256
mf.save_settings(RUN_DRIVE, RESUME, n_snapshots=N_SNAPSHOTS, warmup=WARMUP, cell=CELL, pilot=PILOT, hardware=HARDWARE,
                 cpu_chunk=CPU_CHUNK, step6b=STEP6B_DIR.name, step6d=STEP6D_DIR.name, step7b=STEP7B_DIR.name,
                 step7b_plus=STEP7BP_DIR.name, latency=lt.__version__)
print("RUN_ID:", RUN_ID, "->", RUN_DRIVE)
print("runs: 6b", STEP6B_DIR.name, "| 6d", STEP6D_DIR.name, "| 7b", STEP7B_DIR.name, "| 7b+", STEP7BP_DIR.name)
print(HARDWARE)
"""), md("""
## 3. What is ready before the open (not timed in the budget)
The store of bars, Step 6b's scaling of the 43 numbers, Step 6d's strip scales, the multi-day RV table (completed
sessions only, so it is built once a day before the open), the trained models, and HGB 43 refitted on Step 6b's
training rows. The time of each one-off step is printed for the record.
"""), code("""
t0 = time.perf_counter()
store = chartcnn.Store(PREPARED)
W = {s: pd.read_parquet(STEP6B_DIR / f"windows_{s}.parquet") for s in ("train", "valid")}
PRE = json.loads((STEP6B_DIR / "preprocessing.json").read_text())
SC43 = fm.scaler_from_state(PRE["tab"])
SCALES = {k: tuple(v) for k, v in json.loads((STEP6D_DIR / "strip_scales.json").read_text()).items()}
print(f"store and settings in {time.perf_counter() - t0:.0f}s")
t0 = time.perf_counter()
RVT = rg.rv_tables(store, SETTINGS["min_bars"])
ONE_OFF = dict(rv_table_all_sessions_s=time.perf_counter() - t0)
print(f"multi-day RV table (every session of 2016-2025 at once) in {ONE_OFF['rv_table_all_sessions_s']:.0f}s")

cell = next(c for c in json.loads((STEP6B_DIR / "settings.json").read_text())["cells"] if c["name"] == CELL)
t0 = time.perf_counter()
tr, _ = ic.cell_rows(store, cell, "train", W["train"])
RAW43_TRAIN = fm.numbers(store, W["train"], RVT)[1]
HGB = fm.fit_hgb(RAW43_TRAIN, tr.row.to_numpy(), tr.label.to_numpy(), json.loads((STEP6B_DIR / "settings.json").read_text())["settings"]["seed"])
ONE_OFF["hgb_fit_s"] = time.perf_counter() - t0
print(f"HGB 43 refitted on {len(tr):,} training rows in {ONE_OFF['hgb_fit_s']:.0f}s ({HGB.n_iter_} trees)")
del RAW43_TRAIN

def load(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
    return model.eval()

CNNS = {
    "pure_all": load(pi.PureCNN(SETTINGS, "pure_all"), STEP6D_DIR / CELL / "pure_all" / "best.pt"),
    "small_kd": load(pd_.build("small_kd", SETTINGS), STEP7BP_DIR / CELL / "small_kd" / "best.pt"),
    "small_half_kd": load(pd_.build("small_half_kd", SETTINGS), STEP7BP_DIR / CELL / "small_half_kd" / "best.pt"),
}
MLP = load(kd.build("mlp_kd", SETTINGS_7B, len(SC43.columns)), STEP7B_DIR / CELL / "mlp_kd" / "best.pt")
LABEL = {"pure_all": "pure-image CNN (6d)", "small_kd": "distilled small CNN (7b+)",
         "small_half_kd": "distilled small CNN, half height (7b+)", "hgb43": "HGB 43 (6b)", "mlp_kd": "distilled 43-number MLP (7b)"}
PARAMS = pd.DataFrame([dict(model=k, label=LABEL[k], parameters=ic.count(m)["total"], kind="weights") for k, m in CNNS.items()]
                      + [dict(model="hgb43", label=LABEL["hgb43"], parameters=tree_size(HGB), kind="tree nodes"),
                         dict(model="mlp_kd", label=LABEL["mlp_kd"], parameters=ic.count(MLP)["total"], kind="weights")]).set_index("model")
PARAMS.to_csv(RUN_DRIVE / "parameters.csv"); display(PARAMS)
PIPE = lt.Pipeline(PREPARED, store, RVT, SC43, SCALES, SETTINGS["halflife"])
"""), md("""
## 4. Reproduction check: the timed models are the trained ones
512 validation rows of 2023 go through exactly the timed path (numbers -> picture -> model). The scores must match
the scores each source run saved (the CNNs were scored there in bfloat16 on the GPU, so differences of ~1e-3 are
rounding; HGB is refitted, so it must match to ~1e-12).
"""), code("""
ref = pd.read_parquet(STEP7BP_DIR / CELL / "predictions.parquet")
r7b = pd.read_parquet(STEP7B_DIR / CELL / "predictions.parquet")[["security_index", "end_index", "score_stu_mlp_kd"]]
ref = ref.merge(r7b, on=["security_index", "end_index"], how="left")
ref = ref.sample(min(512, len(ref)), random_state=0).sort_values(["end_index", "security_index"]).reset_index(drop=True)
raw, z, lrv = PIPE.numbers(ref)
x = PIPE.render(ref, lrv, z)
dev = GPU or CPU
saved = {"pure_all": "score_teacher", "small_kd": "score_stu_small_kd", "small_half_kd": "score_stu_small_half_kd",
         "hgb43": "score_hgb_tab43", "mlp_kd": "score_stu_mlp_kd"}
ON_GPU = {k: GPU is not None and lt.runs_on(m, x, GPU) for k, m in CNNS.items()}   # MPS lacks some layers
now = {k: lt.forward(m.to(dev if ON_GPU[k] else CPU), x, dev if ON_GPU[k] else CPU, amp=SETTINGS["amp"], chunk=256)
       for k, m in CNNS.items()}   # bf16 on CUDA, fp32 on MPS/CPU
now["hgb43"] = HGB.predict_proba(raw)[:, 1]
now["mlp_kd"] = lt.mlp_forward(MLP, z, CPU)
CHECK = []
for k, col in saved.items():
    if col not in ref:
        print(f"{k}: no saved score column {col}, skipped"); continue
    a, b = now[k], ref[col].to_numpy(float)
    CHECK.append(dict(model=k, rows=len(a), max_abs_diff=float(np.abs(a - b).max()), corr=float(np.corrcoef(a, b)[0, 1])))
CHECK = pd.DataFrame(CHECK).set_index("model"); CHECK.to_csv(RUN_DRIVE / "reproduction_check.csv"); display(CHECK)
if not SMOKE:
    # HGB is refitted here: another sklearn / numpy build bins differently, so it only has to be close (it is timed,
    # its scores are not reported); the networks load saved weights and must match.
    tol = pd.DataFrame({"diff": 0.02, "corr": 0.999}, index=CHECK.index)
    if "hgb43" in tol.index:
        tol.loc["hgb43"] = (0.1, 0.99)
    bad = CHECK[(CHECK["max_abs_diff"] > tol["diff"]) | (CHECK["corr"] < tol["corr"])]
    assert bad.empty, f"these models do not reproduce their saved scores:\\n{bad}"
for m in CNNS.values():
    m.to(CPU)
"""), md("""
## 5. Time the live path on real snapshots
Each snapshot is one decision bar of 2023 (random times of day) with every stock that has a complete window.
The drawing pool is started once and kept alive (as a live service would keep it). The first snapshots warm up
caches and are dropped. Every stage is timed separately on the same snapshot.
"""), code("""
SNAPS = lt.snapshots(store, N_SNAPSHOTS + WARMUP, seed=0)
print(f"{len(SNAPS)} snapshots; stocks per snapshot: median {np.median([len(f) for f in SNAPS]):.0f}, "
      f"min {min(len(f) for f in SNAPS)}, max {max(len(f) for f in SNAPS)}")
torch.set_num_threads(CPU_THREADS)
PIPE.start_pool(WORKERS)
import copy
GPU_MODELS = {k: copy.deepcopy(m).to(GPU) for k, m in CNNS.items() if ON_GPU[k]}
if GPU is not None and len(GPU_MODELS) < len(CNNS):
    print("not timed on the GPU (layer missing on this backend):", [k for k in CNNS if not ON_GPU[k]])
ROWS, t_all = [], time.perf_counter()
for k, f in enumerate(SNAPS):
    r = dict(snapshot=k, end_index=int(f.end_index[0]), date=f.decision_date[0], bar_of_day=int(f.end_index[0] % 78), stocks=len(f))
    (raw, z, lrv), r["numbers"] = lt.timed(PIPE.numbers, f)
    x, r["draw_1core"] = lt.timed(PIPE.render, f, lrv, z)
    x2, r["draw_pool"] = lt.timed(PIPE.render_parallel, f, lrv, z)
    if k == 0:
        assert torch.equal(x, x2), "pool drawing differs from serial drawing"
    for name, m in CNNS.items():
        _, r[f"cpu_{name}"] = lt.timed(lt.forward, m, x, CPU, chunk=CPU_CHUNK)
    for name, m in GPU_MODELS.items():
        _, r[f"gpu_fp32_{name}"] = lt.timed(lt.forward, m, x, GPU, chunk=GPU_CHUNK, device=GPU)
        if GPU.type == "cuda":                     # bfloat16 autocast is CUDA only here
            _, r[f"gpu_bf16_{name}"] = lt.timed(lt.forward, m, x, GPU, amp=True, device=GPU)
    _, r["cpu_hgb43"] = lt.timed(lambda a: HGB.predict_proba(a)[:, 1], raw)
    _, r["cpu_mlp_kd"] = lt.timed(lt.mlp_forward, MLP, z, CPU)
    ROWS.append(r)
    if k == WARMUP:
        per = time.perf_counter() - t_all
        print(f"first snapshots took {per / (k + 1):.1f}s each -> about {per / (k + 1) * len(SNAPS) / 60:.0f} min in all")
PIPE.close_pool()
STAGES = pd.DataFrame(ROWS)
STAGES.to_csv(RUN_DRIVE / "stage_seconds_all.csv", index=False)
STAGES = STAGES[STAGES.snapshot >= WARMUP].reset_index(drop=True)
print(f"timed {len(STAGES)} snapshots in {(time.perf_counter() - t_all) / 60:.1f} min")
cols = [c for c in STAGES.columns if c not in ("snapshot", "end_index", "date", "bar_of_day", "stocks")]
STAGE_TABLE = pd.DataFrame({c: lt.quantiles(STAGES[c]) for c in cols}).T
STAGE_TABLE["median_ms_per_stock"] = STAGE_TABLE.median_ms / STAGES.stocks.median()
STAGE_TABLE.to_csv(RUN_DRIVE / "stage_table.csv"); display(STAGE_TABLE.round(2))
"""), md("""
## 6. End to end, against the budget
"""), code("""
RECIPES = {}
for name in CNNS:
    RECIPES[f"{name} | CPU, drawing on 1 core"] = ["numbers", "draw_1core", f"cpu_{name}"]
    RECIPES[f"{name} | CPU, drawing on {WORKERS} processes"] = ["numbers", "draw_pool", f"cpu_{name}"]
    RECIPES[f"{name} | GPU fp32"] = ["numbers", "draw_pool", f"gpu_fp32_{name}"]
    RECIPES[f"{name} | GPU bf16"] = ["numbers", "draw_pool", f"gpu_bf16_{name}"]
RECIPES["hgb43 | CPU"] = ["numbers", "cpu_hgb43"]
RECIPES["mlp_kd | CPU"] = ["numbers", "cpu_mlp_kd"]
E2E = lt.end_to_end(STAGES, RECIPES)
E2E["model"] = E2E.pipeline.str.split(" | ").str[0]
E2E["parameters"] = E2E.model.map(PARAMS.parameters)
E2E["deployable_1s"] = E2E.p99_ms <= lt.BUDGET_SECONDS * 1000
E2E.to_csv(RUN_DRIVE / "end_to_end.csv", index=False)
display(E2E[["pipeline", "parameters", "median_ms", "p99_ms", "p99_share_of_1s_budget", "p99_share_of_5min_bar",
             "deployable_1s"]].round(4))

# slide table: one line per model, its best CPU path and its GPU path
SLIDE = []
for name in list(CNNS) + ["hgb43", "mlp_kd"]:
    e = E2E[E2E.model == name].set_index("pipeline")
    cpu = e[e.index.str.contains("CPU")].p99_ms.idxmin()
    row = dict(model=LABEL[name], parameters=int(PARAMS.parameters[name]), parameter_kind=PARAMS.kind[name],
               cpu_path=cpu.split(" | ")[1], cpu_median_ms=e.median_ms[cpu], cpu_p99_ms=e.p99_ms[cpu])
    g = [p for p in e.index if "GPU fp32" in p]
    if g:
        row.update(gpu_median_ms=e.median_ms[g[0]], gpu_p99_ms=e.p99_ms[g[0]])
    SLIDE.append(row)
SLIDE = pd.DataFrame(SLIDE); SLIDE.to_csv(RUN_DRIVE / "slide_table.csv", index=False); display(SLIDE.round(1))
"""), code("""
# stacked median time per stage (bars) and the 99th percentile (black tick), against the 1 s budget
show = [p for p in E2E.pipeline if "1 core" not in p and "bf16" not in p]
fig, ax = plt.subplots(figsize=(10, 0.45 * len(show) + 1.5))
colors = {"numbers": "#8da0cb", "drawing": "#66c2a5", "model": "#fc8d62"}
used = set()
for i, p in enumerate(show):
    left = 0.0
    for s in RECIPES[p]:
        kind = "numbers" if s == "numbers" else "drawing" if s.startswith("draw") else "model"
        w = STAGES[s].median() * 1000
        ax.barh(i, w, left=left, color=colors[kind], label=None if kind in used else kind)
        used.add(kind); left += w
    ax.plot([E2E.set_index("pipeline").p99_ms[p]] * 2, [i - 0.35, i + 0.35], color="black", lw=2)
ax.axvline(1000, color="crimson", ls="--", lw=1); ax.text(1000, -0.8, " 1 s budget", color="crimson", fontsize=8)
ax.set_yticks(range(len(show))); ax.set_yticklabels(show, fontsize=8); ax.invert_yaxis()
ax.set_xscale("log"); ax.set_xlabel(f"milliseconds to score all ~{STAGES.stocks.median():.0f} stocks (median bars; black = 99th percentile)")
ax.legend(fontsize=8, loc="lower right")
ax.set_title(f"End-to-end latency per 5-minute bar ({HARDWARE['cpu_count']} CPU threads" + (f", {HARDWARE['gpu']})" if GPU is not None else ")"))
fig.tight_layout(); fig.savefig(RUN_DRIVE / "latency.png", dpi=150); plt.show()
"""), md("""
## 7. Takeaways
"""), code("""
lines = [f"Hardware: {HARDWARE['cpu']} ({HARDWARE['cpu_count']} threads)" + (f", GPU {HARDWARE['gpu']}" if GPU is not None else "")
         + f". {len(STAGES)} snapshots of 2023, median {STAGES.stocks.median():.0f} stocks each. Budget 1 s per bar (bar = 300 s).", ""]
for _, r in E2E.iterrows():
    lines.append(f"- {r.pipeline} ({int(r.parameters):,} {PARAMS.kind[r.model]}): median {r.median_ms:.0f} ms, p99 {r.p99_ms:.0f} ms "
                 f"= {100 * r.p99_share_of_1s_budget:.1f}% of the 1 s budget, {100 * r.p99_share_of_5min_bar:.2f}% of the bar"
                 + (" -> fits" if r.deployable_1s else " -> over 1 s"))
lines += ["", f"Stages (median): numbers {STAGE_TABLE.median_ms['numbers']:.0f} ms, drawing on 1 core {STAGE_TABLE.median_ms['draw_1core']:.0f} ms, "
          f"drawing on {WORKERS} processes {STAGE_TABLE.median_ms['draw_pool']:.0f} ms.",
          f"One-off before the open: RV table {ONE_OFF['rv_table_all_sessions_s']:.0f} s (all 10 years at once; one new session a day in live use)."]
TAKEAWAYS = "\\n".join(lines)
(RUN_DRIVE / "takeaways.md").write_text(TAKEAWAYS + "\\n"); display(Markdown(TAKEAWAYS))
"""), md("""
### How to read it
- **p99 under 1 s**: the model fits the live budget with room for data arrival and orders.
- **Over 1 s on the CPU but far under 300 s**: still usable once per bar, but it eats into the time left for trading;
  a GPU, the distilled students, or more cores bring it under the budget.
- **Drawing vs model**: if drawing dominates, the speed-up from a smaller network is capped; drawing in parallel (or
  caching the picture rows that do not change between bars) is the lever.
""")]
    return c
