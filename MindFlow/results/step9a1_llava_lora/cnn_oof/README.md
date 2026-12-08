# Out-of-fold CNN scores for the hint run

The run with the CNN's prediction in the prompt (`HINT = "oof"`) needs a CNN score for every training row from a
model that did not train on that row. `MindFlow/tools/make_cnn_oof.py` retrains Step 6b's final model
(`ewsd_tab_rv`, run `final_20261125_222625`) five times, each time without one block of training days (plus a
2-session embargo on each side), and scores the held-out block.

- `cnn_oof.json`: folds (dates, training rows, best epoch), settings, versions. Run on an NVIDIA L4, 86 minutes.
- `cnn_oof_scores.csv`: AUC, log loss and Brier of the out-of-fold and the in-sample scores on the shared training rows.

On the 50,000 training rows the LoRA run uses (`order < 50,000`):

| score | AUC | log loss |
|---|---|---|
| out-of-fold | 0.7185 | 0.6141 |
| in-sample (Step 6b's own model, the leak) | 0.7316 | 0.6042 |

The in-sample scores look better because the model trained on those rows; giving them to the language model would
teach it to trust the CNN more than it should. The last block (2021-08 to 2022-12) is the hardest (out-of-fold AUC
0.6755; the other blocks 0.708 to 0.723).

The per-row scores (`cnn_oof_train.parquet`) are derived from licensed data and stay in the team Drive
(`MindFlow/runs/step9a_shared/`), not on GitHub.
