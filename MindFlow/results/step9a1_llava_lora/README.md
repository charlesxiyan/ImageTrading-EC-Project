# Step 9a1 LoRA: ablation on LLaVA-OneVision 0.5B

LoRA fine-tuning of `llava-hf/llava-onevision-qwen2-0.5b-ov-hf` on the shared Step 9a rows (task `vol_h1`,
validation 2023 only, no test rows read). One factor changes at a time around a base setting; every run is one
folder here (`summary.csv`, `history.csv`, `takeaways.md`), written by `Step9a1_LLaVA_LoRA.ipynb`.
`ablation.csv` and `ablation.png` are built from those folders by `python MindFlow/tools/lora_ablation.py <this folder>`.

## Setting

- Input 6b (picture + 43 numbers as text), 50,000 training rows, 16 rows per optimizer step, constant learning rate,
  AdamW (weight decay 0.01), adapters on `q_proj` and `v_proj` of the 24 language-model layers, alpha = 2 x rank,
  dropout 0.05, seed 69, bf16 base with float32 adapters, one A100 (40 GB).
- Twice per epoch the model is scored on a fixed 2,000-row training subset, on 4,820 selection rows and on the
  9,640 evaluation rows (241 days of 2023).
- The point of a run and the setting across runs are both chosen by the **selection rows' log loss**. The evaluation
  rows are never used to choose anything; AUC is reported next to log loss.
- Comparison: Step 6b's `final` CNN, which sees the same 6b input, on the same 9,640 rows (AUC 0.6800, log loss 0.6329),
  with a day-level paired bootstrap (95% interval). Zero-shot, before any training: AUC 0.4940, log loss 0.8097.

## Results

![ablation](ablation.png)

| input | CNN hint | lr | rank | seed | epochs (chosen / trained) | selection log loss | training-subset log loss | evaluation AUC | evaluation log loss | AUC vs CNN | log loss vs CNN | GPU hours |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6b | no | 1e-5 | 8 | 69 | 2.5 / 3 | 0.6583 | 0.6434 | 0.6393 | 0.6635 | -0.0406 [-0.0513, -0.0304] worse | +0.0306 [+0.0243, +0.0379] worse | 5.2 |
| 6b | no | 5e-5 | 8 | 69 | 3.0 / 3 | 0.6311 | 0.6248 | 0.6758 | 0.6347 | -0.0042 [-0.0093, +0.0012] tied | +0.0018 [-0.0024, +0.0054] tied | 5.3 |
| 6b | no | 1e-4 | 4 | 69 | 3.0 / 3 | 0.6271 | 0.6186 | 0.6775 | 0.6330 | -0.0025 [-0.0068, +0.0032] tied | +0.0001 [-0.0031, +0.0026] tied | 5.2 |
| 6b | no | 1e-4 | 8 | 69 | 3.0 / 8 | 0.6266 | 0.6168 | 0.6780 | 0.6323 | -0.0019 [-0.0070, +0.0042] tied | -0.0006 [-0.0039, +0.0021] tied | 13.5 |
| 6b | no | 1e-4 | 16 | 69 | 3.0 / 3 | 0.6272 | 0.6190 | 0.6797 | 0.6314 | -0.0002 [-0.0052, +0.0050] tied | -0.0016 [-0.0052, +0.0015] tied | 5.3 |
| 6b | no | 1e-4 | 8 | 70 | 2.5 / 3 | 0.6290 | 0.6233 | 0.6776 | 0.6374 | -0.0024 [-0.0071, +0.0033] tied | +0.0045 [+0.0007, +0.0079] worse | 5.2 |
| 6b | oof | 1e-4 | 8 | 69 | 2.5 / 3 | 0.6238 | 0.6239 | 0.6799 | 0.6314 | -0.0001 [-0.0015, +0.0014] tied | -0.0015 [-0.0029, +0.0000] tied | 5.2 |
| 6d | no | 1e-4 | 8 | 69 | 3.0 / 3 | 0.6297 | 0.6061 | 0.6744 | 0.6359 | -0.0082 [-0.0131, -0.0025] worse | +0.0061 [+0.0029, +0.0089] worse | 4.9 |

"vs CNN" is against the CNN that sees the same input: Step 6b's `final` for the 6b rows, Step 6d's `pure_all`
(picture alone; AUC 0.6825, log loss 0.6299) for the 6d row. "CNN hint": whether the CNN's prediction is written
into the prompt (`oof`: out-of-fold scores for the training rows, see finding 7). The figure shows the seed-69, 6b
runs without the hint only.

## Findings

1. **Learning rate matters most.** At rank 8 and 3 epochs the selection log loss is 0.6583 (lr 1e-5), 0.6311 (5e-5)
   and 0.6266 (1e-4). lr 1e-5 is still far from converged after 3 epochs (evaluation AUC 0.6393, significantly worse
   than the CNN); the other two tie the CNN on both measures.
2. **Rank barely matters.** At lr 1e-4 the selection log loss is 0.6271 / 0.6266 / 0.6272 for rank 4 / 8 / 16
   (270,336 / 540,672 / 1,081,344 trainable parameters). On the evaluation rows AUC rises slightly with rank
   (0.6775 / 0.6780 / 0.6797), but the differences are smaller than the half-width of the intervals against the CNN
   (about 0.005), and the runs were not compared with each other directly.
3. **About 3 epochs is enough; more overfits.** For lr 1e-4, rank 8 trained to 8 epochs, the selection log loss is
   lowest at epoch 3 (0.6266). After that the training-subset log loss keeps falling (0.6168 at epoch 3, 0.5912 at
   epoch 8) while the selection log loss rises to 0.6385. The last point (epoch 8) is significantly worse than the
   CNN: AUC 0.6684, -0.0116 [-0.0170, -0.0052]; log loss 0.6447, +0.0118 [+0.0076, +0.0162].
4. **Chosen setting: lr 1e-4, rank 8, epoch 3.** Evaluation AUC 0.6780, log loss 0.6323: tied with the same-input CNN
   (0.6800 / 0.6329) on both measures with seed 69 (see finding 6 for the second seed). LoRA lifts the 0.5B model from chance (zero-shot 0.4940) and well above the
   logistic probe on its frozen embedding (0.6595 / 0.6514 with 50,000 rows, `../step9a1_llava`).

5. **The picture alone (6d input) is not enough to reach the CNN.** Same setting, without the 43 numbers in the
   prompt: evaluation AUC 0.6744, log loss 0.6359, significantly worse than Step 6d's `pure_all` CNN on the same
   picture (AUC -0.0082 [-0.0131, -0.0025], log loss +0.0061 [+0.0029, +0.0089]). It is also numerically below the
   6b run (0.6780 / 0.6323), but the two LoRA runs were not compared with each other directly. Its selection log
   loss was still falling at epoch 3 (0.6331 at epoch 2.5, 0.6297 at epoch 3), so more epochs might close part of
   the gap; that was not run.

6. **A second seed moves the result more than rank does.** The chosen setting with seed 70: selection log loss 0.6290
   (seed 69: 0.6266), chosen at epoch 2.5; evaluation AUC 0.6776, log loss 0.6374. AUC is tied with the CNN again
   (-0.0024 [-0.0071, +0.0033]), but log loss is slightly worse (+0.0045 [+0.0007, +0.0079]). So across two seeds the
   LoRA model ties the CNN on AUC, and on log loss it ties in one seed and is slightly worse in the other. The
   seed-to-seed gap in selection log loss (0.0024) is larger than the gap between ranks (0.0006) and about half the
   gap between lr 5e-5 and 1e-4 (0.0045): the rank ordering is within seed noise.

7. **With the CNN's prediction in the prompt, the model copies the CNN.** The chosen setting with one more line in
   the prompt, `A CNN trained for this task predicts A with probability 0.62.`, where the number is Step 6b's
   `final` score (out-of-fold for the training rows, so that the model does not learn to trust an in-sample score;
   see `cnn_oof/`). Chosen at epoch 2.5: selection log loss 0.6238, evaluation AUC 0.6799, log loss 0.6314. Its rank
   correlation with the CNN's score on the evaluation rows is 0.991 (0.908 without the hint), and it is tied with the
   CNN with much narrower intervals than the other runs' (AUC -0.0001 [-0.0015, +0.0014], log loss
   -0.0015 [-0.0029, +0.0000]). Against the same setting without the hint it is tied on both measures (AUC +0.0019
   [-0.0037, +0.0067], log loss -0.0008 [-0.0037, +0.0022]). The hint makes training faster (selection log loss
   0.6318 at epoch 0.5, against 0.6700 without it), but the model adds nothing beyond the CNN: on the selection rows
   the CNN's score alone has log loss 0.6226, numerically below the model's 0.6238. Before training the model
   ignores the line (zero-shot AUC 0.5256, log loss 0.7994).

## Limits

- Two seeds for the chosen setting, one for every other setting. The gaps between the ranks are within seed noise,
  and the gap between lr 5e-5 and 1e-4 may be.
- lr 1e-4 is the largest learning rate tried, so the best value is at the edge of the grid.
- "Tied" is against Step 6b's `final` CNN only. On the same rows Step 6d's `pure_all` (0.6825 / 0.6299) and HGB on the
  43 numbers (0.6850 / 0.6299) are numerically a little higher; these tables do not test against them.
- The CNN (783,556 parameters) trained in about 25 minutes in Step 6b's run; one 3-epoch LoRA run takes about 5.3 A100 hours (0.091 s per training
  row, plus about 1.4 hours for the six evaluation points).
- The hint run is one seed and the 6b input only, trained for 3 epochs like the run without it; its selection log
  loss was lowest at epoch 2.5, so a longer run is not expected to change the picture.
