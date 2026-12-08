"""Out-of-fold CNN scores for the shared Step 9a training rows.

The Step 9a training rows are inside Step 6b's training windows, so the final model's own scores on them are
in-sample. To write the CNN's prediction into a language model's prompt during training, every training row needs
a score from a model that has not seen it:

  folds     the training days, in order, cut into K blocks of equal length (K = 5)
  model k   Step 6b's final variant, trained with Step 6b's rule (same settings, same seed, the same
            early-stopping days of 2023) on the training windows outside block k and outside
            `embargo_sessions` sessions on each side of it; the 43 numbers are standardised with those
            windows only. Step 4a's EWSD scale and the label's training median are kept.
  score     every shared training row of block k is scored by model k

Validation rows need nothing new: Step 6b's final model never trained on them (`score_final` in Step 6d's
predictions file).

Writes into runs/step9a_shared/:
  cnn_oof_train.parquet   security_index, end_index, order, fold, score_final_oof, and score_final_in_sample
                          when Step 6b's checkpoint is in the run folder (the leak, for comparison)
  cnn_oof_scores.csv      AUC, log loss and Brier of both scores on the shared training rows
  cnn_oof.json            folds, settings, best epochs
Needs a GPU on real data (about K x 20 minutes). Finished folds are skipped when it is run again.
Licensed data: the parquet file stays in the team Drive, not on GitHub.

    MINDFLOW_HERE=<home> MINDFLOW_LOCAL=<local> python MindFlow/tools/make_cnn_oof.py [folds]
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

__version__ = "2026-12-06.1"
FOLDS = 5
KEYS = ["security_index", "end_index"]


def fold_of_days(days, k):
    """Fold of every day: `days` in order, cut into `k` contiguous blocks of (almost) equal length."""
    days = np.sort(np.unique(days))
    return pd.Series(np.arange(len(days)) * k // len(days), index=days)


def excluded_days(sessions, block, embargo):
    """The sessions a fold's model must not train on: the block and `embargo` sessions on each side of it."""
    a, b = np.searchsorted(sessions, block.min()), np.searchsorted(sessions, block.max())
    return sessions[max(0, a - embargo):b + embargo + 1]


def _metrics(y, p):
    from sklearn.metrics import log_loss, roc_auc_score
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    return dict(n=len(y), auc=float(roc_auc_score(y, p)), log_loss=float(log_loss(y, p, labels=[0, 1])),
                brier=float(np.mean((p - y) ** 2)))


def main():
    here = Path(os.environ.get("MINDFLOW_HERE", "/content/drive/MyDrive/Colab Notebooks/EC/Project/Demo/MindFlow"))
    local = Path(os.environ.get("MINDFLOW_LOCAL", "/content/mindflow"))
    smoke = os.environ.get("MINDFLOW_LOCAL_TEST") == "1"
    k_folds = int(sys.argv[1]) if len(sys.argv) > 1 else (2 if smoke else FOLDS)
    sys.path[:0] = [str(here / "code")]
    import torch
    import chartcnn
    import final_model as fm
    import indicator_cnn as ic
    import mindflow as mf
    import regime as rg
    fm.register()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda" or smoke, "training the fold models needs a GPU"

    shared = here / "runs" / "step9a_shared"
    info = json.loads((shared / "rows.json").read_text())
    step6b, cell = mf.run_folder(here, "6b") / info["step6b"], info["cell"]
    settings = dict(json.loads((step6b / "settings.json").read_text())["settings"])
    settings.update(num_workers=0 if smoke else min(12, os.cpu_count() or 2))
    variant = json.loads((step6b / "final_choice.json").read_text())["final"]
    pre = json.loads((step6b / "preprocessing.json").read_text())
    scale, uses_tab = tuple(pre["ewsd_log_scale"]), ic.VARIANTS[variant][2]
    seed, w, bs, ebs = settings["seed"], settings["num_workers"], settings["batch_size"], settings["eval_batch_size"]
    print(f"Step 6b run {step6b.name} | final variant {variant} | cell {cell['name']} | {k_folds} folds | {device}")

    prepared = mf.stage_bundle(here / mf.BUNDLE_NAME, local)
    store = chartcnn.Store(prepared)
    W = {s: pd.read_parquet(step6b / f"windows_{s}.parquet") for s in ("train", "valid")}
    rv = rg.rv_tables(store, settings["min_bars"])
    raw = {s: fm.numbers(store, W[s], rv)[1] for s in W}
    tr, median = ic.cell_rows(store, cell, "train", W["train"])           # Step 6b's training rows of this cell
    va, _ = ic.cell_rows(store, cell, "validation", W["valid"], median)
    es_days = np.sort(va.decision_date.unique())[::settings["early_stop_every_kth_day"]]
    es = va[va.decision_date.isin(es_days)].reset_index(drop=True)        # Step 6b's early-stopping rows
    T = pd.read_parquet(shared / "rows_train.parquet")
    mine = tr.merge(T[KEYS + ["order"]], on=KEYS, how="inner", validate="one_to_one")
    assert len(mine) == len(T), "a shared training row is not one of Step 6b's training rows"
    assert (np.sort(mine.row.to_numpy()) == np.sort(T.row.to_numpy())).all()
    fold = fold_of_days(tr.decision_date, k_folds)
    mine["fold"] = mine.decision_date.map(fold).to_numpy()
    sessions = ic.sessions(store)
    window_days = W["train"].decision_date.to_numpy()

    def dataset(frame, tab):
        return ic.Charts(prepared, frame, variant, scale, settings["halflife"], tab[frame.row.to_numpy()] if uses_tab else None)

    def new_model(n_tab):
        return ic.IndicatorCNN(settings, n_tab if uses_tab else 0, image=variant not in ic.IMAGE_FREE).to(device)

    work, saved = local / "work" / "step9a_shared" / "cnn_oof", shared / "cnn_oof"
    parts, folds_info, t0 = [], [], time.perf_counter()
    for k in range(k_folds):
        held = mine[mine.fold == k].reset_index(drop=True)
        block = fold.index[fold.to_numpy() == k].to_numpy()
        out_file, info_file = saved / f"fold{k}" / "oof.parquet", saved / f"fold{k}" / "fold.json"
        if out_file.exists() and info_file.exists():
            parts.append(pd.read_parquet(out_file)); folds_info.append(json.loads(info_file.read_text()))
            print(f"fold {k}: already done, loaded")
            continue
        out = excluded_days(sessions, block, settings["embargo_sessions"])
        fit_rows = tr[~tr.decision_date.isin(out)].reset_index(drop=True)
        assert not set(fit_rows.decision_date) & set(held.decision_date)
        scaler = ic.TabScaler(raw["train"][~np.isin(window_days, out)])   # the fold's training windows only
        tab = {s: scaler(raw[s]) for s in raw}
        print(f"\nfold {k}: days {block.min()} to {block.max()} held out ({len(block)} days + {len(out) - len(block)} "
              f"embargo); {len(fit_rows):,} training rows, {len(held):,} shared rows to score")
        torch.manual_seed(seed); np.random.seed(seed)
        model = new_model(tab["train"].shape[1])
        tick = time.perf_counter()
        history = ic.fit(model, ic.make_loader(dataset(fit_rows, tab["train"]), bs, w, True, seed),
                         ic.make_loader(dataset(es, tab["valid"]), ebs, w, False), es.label.to_numpy(),
                         settings, device, work / f"fold{k}", saved / f"fold{k}")
        model.load_state_dict(torch.load(work / f"fold{k}" / "best.pt", map_location=device, weights_only=False)["model"])
        held["score_final_oof"] = ic.predict(model, ic.make_loader(dataset(held, tab["train"]), ebs, w, False), device,
                                             settings["amp"])
        best = history.loc[history.es_log_loss.idxmin()]
        rec = dict(fold=k, first_day=str(block.min()), last_day=str(block.max()), days=len(block),
                   train_rows=len(fit_rows), shared_rows=len(held), best_epoch=int(best.epoch),
                   es_log_loss=float(best.es_log_loss), es_auc=float(best.es_auc),
                   minutes=(time.perf_counter() - tick) / 60)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        held[KEYS + ["order", "fold", "label", "score_final_oof"]].to_parquet(out_file, index=False)
        info_file.write_text(json.dumps(rec, indent=2))
        parts.append(pd.read_parquet(out_file)); folds_info.append(rec)
        print(f"fold {k}: best epoch {rec['best_epoch']}, early-stopping log loss {rec['es_log_loss']:.5f}; "
              f"held-out rows {_metrics(held.label.to_numpy(), held.score_final_oof.to_numpy())}; {rec['minutes']:.1f} min")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    O = pd.concat(parts, ignore_index=True)
    assert len(O) == len(T) and not O.duplicated(KEYS).any() and O.score_final_oof.notna().all()
    checkpoint = step6b / cell["name"] / variant / "best.pt"
    if checkpoint.exists():                                               # the final model's own scores: in-sample
        full = fm.scaler_from_state(pre["tab"])(raw["train"])
        mine["score_final_in_sample"] = fm.score_checkpoint(prepared, mine, variant, settings, scale, full, checkpoint, device, w)
        O = O.merge(mine[KEYS + ["score_final_in_sample"]], on=KEYS, how="left", validate="one_to_one")
    else:
        print("no Step 6b checkpoint at", checkpoint, "-> in-sample scores skipped")
    O = O.sort_values("order").reset_index(drop=True)

    rows = []
    for name, sub in [("order < 50,000", O[O.order < 50_000]), ("all saved rows", O)] + [
            (f"fold {k}", O[O.fold == k]) for k in range(k_folds)]:
        for c in [c for c in O.columns if c.startswith("score_")]:
            rows.append(dict(rows=name, score=c[6:]) | _metrics(sub.label.to_numpy(), sub[c].to_numpy()))
    S = pd.DataFrame(rows)
    print("\n" + S.round(4).to_string(index=False))
    O.drop(columns="label").to_parquet(shared / "cnn_oof_train.parquet", index=False)
    S.to_csv(shared / "cnn_oof_scores.csv", index=False)
    (shared / "cnn_oof.json").write_text(json.dumps(dict(
        version=__version__, folds=k_folds, step6b=step6b.name, variant=variant, cell=cell, settings=settings,
        embargo_sessions=settings["embargo_sessions"], fold_models=folds_info, in_sample=checkpoint.exists(),
        indicator_cnn=ic.__version__, final_model=fm.__version__, shared_rows=info["version"], rows=len(O),
        gpu=torch.cuda.get_device_name() if device.type == "cuda" else "cpu"), indent=2, default=str))
    print(f"saved to {shared} in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
