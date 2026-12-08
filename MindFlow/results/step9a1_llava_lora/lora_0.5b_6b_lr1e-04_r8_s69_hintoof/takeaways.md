# Step 9a1 LoRA, llava-hf/llava-onevision-qwen2-0.5b-ov-hf

6b style: picture + 43 numbers as text + the CNN prediction (oof). lr 0.0001, rank 8, alpha 16, dropout 0.05; adapters on 48 layers, 540,672 trainable of 894,216,224 parameters. 50,000 training rows, 3 epochs, 16 rows per step; 0.091 s per training row, peak 13.4 GiB, torch.bfloat16, NVIDIA A100-SXM4-40GB.
9,640 evaluation rows and 4,820 selection rows on 241 days of 2023.

- pure_pure_all (reference): AUC 0.6825, log loss 0.6299
- final (reference): AUC 0.6800, log loss 0.6329
- hgb_tab43 (reference): AUC 0.6850, log loss 0.6299
- zero-shot (point 0) (epoch 0.0): AUC 0.5256, log loss 0.7994; vs final: AUC -0.1544 [-0.1707, -0.1371] worse, log loss +0.1665 [+0.1515, +0.1805] worse
- LoRA, point chosen on the selection rows (epoch 2.5): AUC 0.6799, log loss 0.6314; vs final: AUC -0.0001 [-0.0015, +0.0014] tied, log loss -0.0015 [-0.0029, +0.0000] tied
- LoRA, Step 9a2's rule (best point on the evaluation rows) (epoch 2.5): AUC 0.6799, log loss 0.6314; vs final: AUC -0.0001 [-0.0015, +0.0014] tied, log loss -0.0015 [-0.0029, +0.0000] tied
- LoRA, last point (epoch 3.0): AUC 0.6795, log loss 0.6328; vs final: AUC -0.0004 [-0.0018, +0.0011] tied, log loss -0.0001 [-0.0011, +0.0009] tied

At the chosen point the fixed training subset's log loss is 0.6239 and the selection rows' 0.6238; at the last point 0.6201 and 0.6244. The selection log loss was lowest before the last point.

`lora` is chosen on rows that are not evaluation rows; `lora_9a2` is chosen on the evaluation rows (Step 9a2's rule), so it is slightly optimistic. Validation 2023 only; no test rows were read.

**The CNN's prediction is in the prompt** (HINT = oof: out-of-fold scores for the training rows; the saved scores for the validation rows). The chosen point:
- rank correlation with the CNN's score on the evaluation rows: with the hint 0.991, without 0.908
- with the hint vs the CNN: AUC 0.6799, -0.0001 [-0.0015, +0.0014] tied; log loss 0.6314, -0.0015 [-0.0029, +0.0000] tied
- without the hint vs the CNN: AUC 0.6780, -0.0019 [-0.0070, +0.0042] tied; log loss 0.6323, -0.0006 [-0.0039, +0.0021] tied
- with the hint vs without the hint: AUC 0.6799, +0.0019 [-0.0037, +0.0067] tied; log loss 0.6314, -0.0008 [-0.0037, +0.0022] tied
- the CNN's prediction given on the training rows: AUC 0.7185, log loss 0.6141
- the CNN's prediction given on the selection rows: AUC 0.7000, log loss 0.6226
- the CNN's prediction given on the evaluation rows: AUC 0.6800, log loss 0.6329
