"""Step 7d: can the trained models score the whole universe live, inside one 5-minute bar?

Deployment: when a 5-minute bar closes, every stock of the universe (about 680) is scored before the next bar
closes. The budget for the model is set at 1 second (1/300 of the bar), leaving the rest for data arrival and orders.

One "snapshot" = one real decision bar of 2023 with every stock that has a complete window at that bar. For each
snapshot the whole path from the latest bars to the probabilities is timed, stage by stage:

  numbers   the 43 numbers of every stock (38 hand + SPY from the last two sessions, 5 multi-day RV looked up from
            a table of completed sessions, which is built once before the open), standardised as in Step 6b
  render    the pure-image picture of every stock (466 x 234, drawn from its bars on the fly, as in training);
            serial (one core) and with a pool of worker processes (all cores)
  forward   one batch with every stock: CPU (all cores, float32) and GPU (float32, including copying the pictures
            to the GPU and the probabilities back)

Models: Step 6d's pure-image CNN `pure_all` (776,450 parameters), Step 7b+'s distilled pure-image students
(`small_kd` full height and `small_half_kd` half height, 78,914 each), Step 6b's HGB 43 (refitted on the same
training rows, so it reproduces its scores) and Step 7b's distilled 43-number MLP `mlp_kd` (7,106).
The end-to-end time of a model is the sum of its stages within each snapshot; medians and 99th percentiles are
taken over snapshots. Before timing, each model is checked to reproduce its saved 2023 validation scores.
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

import final_model as fm
import indicator_cnn as ic
import pure_image as pi
from chartcnn.images import point_in_time_window

__version__ = "2026-12-09.3"

BAR_SECONDS = 300
BUDGET_SECONDS = 1.0


# ----------------------------------------------------------------------------- snapshots

def snapshots(store, n, split="validation", seed=0):
    """`n` random decision bars of `split` (any time of day), each with every stock whose window is complete
    (two sessions of bars, SPY complete). Returns a list of frames (security_index, end_index, decision_date)."""
    f = ic.decision_windows(store, split, stride=1, embargo=set())
    ends = np.sort(np.random.default_rng(seed).choice(f.end_index.unique(), n, replace=False))
    f = f[f.end_index.isin(ends)]
    return [g.reset_index(drop=True) for _, g in f.groupby("end_index", sort=True)]


# ----------------------------------------------------------------------------- stages

class Pipeline:
    """Everything that is fixed before the open: the store, the multi-day RV table, Step 6b's scaling of the 43
    numbers, Step 6d's strip scales, the SPY close series."""

    def __init__(self, prepared, store, rvt, scaler43, scales, halflife):
        self.prepared, self.store, self.rvt, self.sc43 = str(prepared), store, rvt, scaler43
        self.scales, self.halflife = scales, halflife
        self.mc = np.asarray(store.market_close, np.float64)
        self.pool = None

    def numbers(self, frame):
        """(raw 43 for HGB, standardised 43 for the MLP and the number strip, log multi-day RV for the RV bars)."""
        raw = fm.numbers(self.store, frame, self.rvt)[1]
        return raw, self.sc43(raw), pi.log_rv(raw)

    def render(self, frame, lrv, z, variant="pure_all"):
        """Pictures of every row, serial: float32 tensor (n, 1, H, 234)."""
        ds = pi.PureCharts(self.prepared, frame, variant, self.scales, self.halflife, self.mc, lrv, z)
        return torch.from_numpy(np.stack([ds.image(i) for i in range(len(frame))]).astype(np.float32)[:, None] / 255.0)

    def start_pool(self, workers):
        """A pool of worker processes kept alive between bars (as a live service would)."""
        self.close_pool()
        self.workers = int(workers)
        self.pool = ProcessPoolExecutor(self.workers, initializer=_init_worker,
                                        initargs=(self.prepared, self.mc, self.scales, self.halflife))
        list(self.pool.map(_ping, range(self.workers)))

    def close_pool(self):
        if self.pool is not None:
            self.pool.shutdown()
            self.pool = None

    def render_parallel(self, frame, lrv, z):
        s, t = frame.security_index.to_numpy(np.int64), frame.end_index.to_numpy(np.int64)
        parts = np.array_split(np.arange(len(frame)), self.workers)
        jobs = [(s[p], t[p], lrv[p], None if z is None else z[p]) for p in parts if len(p)]
        out = np.concatenate(list(self.pool.map(_render_chunk, jobs)))
        return torch.from_numpy(out.astype(np.float32)[:, None] / 255.0)


_W = {}


def _init_worker(prepared, mc, scales, halflife):
    torch.set_num_threads(1)
    _W.update(x=np.load(os.path.join(prepared, "features.npy"), mmap_mode="r"),
              m=np.load(os.path.join(prepared, "multipliers.npy"), mmap_mode="r"),
              mc=mc, scales=scales, halflife=halflife)


def _ping(_):
    return os.getpid()


def _render_chunk(job):
    s, t, lrv, z = job
    n = ic.LOOKBACK + ic.HISTORY
    out = []
    for i in range(len(s)):
        w = point_in_time_window(_W["x"][s[i]], _W["m"][s[i]], t[i], n)
        out.append(pi.strips(w, _W["mc"][t[i] - n + 1:t[i] + 1], t[i] % ic.LOOKBACK, lrv[i], _W["scales"],
                             _W["halflife"], None if z is None else z[i]))
    return np.stack(out)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def accelerator(device):
    """The GPU to time: CUDA if the runtime has one, else Apple's MPS (Apple silicon), else None."""
    if device.type == "cuda":
        return device
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return None


@torch.inference_mode()
def forward(model, x, device, amp=False, chunk=None):
    """Probabilities of the high-volatility class for every row of x (on the CPU; the copy to `device` and back is
    included), in pieces of `chunk` rows (None = one batch) to bound memory."""
    out = []
    for xb in (x,) if not chunk else torch.split(x, chunk):
        with ic.autocast(device, amp):
            logits = model(xb.to(device, non_blocking=False))
        out.append(logits.float().softmax(1)[:, 1].cpu())
    return torch.cat(out).numpy()


def runs_on(model, x, device):
    """True if `model` runs on `device` (some layers are missing on Apple's MPS, e.g. adaptive pooling with
    non-divisible sizes, pytorch issue #96056). The model is left on the CPU."""
    try:
        forward(model.to(device), x[:2], device)
        return True
    except (RuntimeError, NotImplementedError) as e:
        print(f"  {type(model).__name__} does not run on {device.type}: {str(e).splitlines()[0][:120]}")
        return False
    finally:
        model.to("cpu")


def mlp_forward(model, z, device):
    t = torch.from_numpy(np.asarray(z, np.float32))
    with torch.inference_mode():
        logits = model(t.to(device), t.to(device))
    return logits.float().softmax(1)[:, 1].cpu().numpy()


def timed(fn, *a, device=None, **kw):
    if device is not None:
        sync(device)
    t0 = time.perf_counter()
    out = fn(*a, **kw)
    if device is not None:
        sync(device)
    return out, time.perf_counter() - t0


# ----------------------------------------------------------------------------- summaries

def quantiles(seconds):
    s = np.asarray(seconds, float) * 1000
    return dict(median_ms=float(np.median(s)), p99_ms=float(np.percentile(s, 99)), max_ms=float(s.max()),
                mean_ms=float(s.mean()))


def end_to_end(stages, recipes):
    """Per model, the per-snapshot sum of its stages -> median / p99 and the share of the budget.
    `stages`: DataFrame, one row per snapshot, one column of seconds per stage. `recipes`: {model: [stage, ...]}."""
    rows = []
    for name, parts in recipes.items():
        if not all(p in stages for p in parts):
            continue
        total = stages[parts].sum(axis=1).to_numpy()
        q = quantiles(total)
        rows.append(dict(pipeline=name, stages=" + ".join(parts), **q,
                         p99_share_of_1s_budget=q["p99_ms"] / 1000 / BUDGET_SECONDS,
                         p99_share_of_5min_bar=q["p99_ms"] / 1000 / BAR_SECONDS,
                         times_under_budget=BUDGET_SECONDS * 1000 / q["p99_ms"]))
    return pd.DataFrame(rows)
