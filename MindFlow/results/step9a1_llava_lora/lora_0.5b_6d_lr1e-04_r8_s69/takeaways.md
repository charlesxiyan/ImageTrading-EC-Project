# Step 9a1 LoRA, llava-hf/llava-onevision-qwen2-0.5b-ov-hf

6d style: pure_all picture alone. lr 0.0001, rank 8, alpha 16, dropout 0.05; adapters on 48 layers, 540,672 trainable of 894,216,224 parameters. 50,000 training rows, 3 epochs, 16 rows per step; 0.082 s per training row, peak 12.3 GiB, torch.bfloat16, NVIDIA A100-SXM4-40GB.
9,640 evaluation rows and 4,820 selection rows on 241 days of 2023.

- pure_pure_all (reference): AUC 0.6825, log loss 0.6299
- final (reference): AUC 0.6800, log loss 0.6329
- hgb_tab43 (reference): AUC 0.6850, log loss 0.6299
- zero-shot (point 0) (epoch 0.0): AUC 0.4854, log loss 0.8055; vs pure_pure_all: AUC -0.1971 [-0.2151, -0.1785] worse, log loss +0.1756 [+0.1599, +0.1917] worse
- LoRA, point chosen on the selection rows (epoch 3.0): AUC 0.6744, log loss 0.6359; vs pure_pure_all: AUC -0.0082 [-0.0131, -0.0025] worse, log loss +0.0061 [+0.0029, +0.0089] worse
- LoRA, Step 9a2's rule (best point on the evaluation rows) (epoch 3.0): AUC 0.6744, log loss 0.6359; vs pure_pure_all: AUC -0.0082 [-0.0131, -0.0025] worse, log loss +0.0061 [+0.0029, +0.0089] worse
- LoRA, last point (epoch 3.0): AUC 0.6744, log loss 0.6359; vs pure_pure_all: AUC -0.0082 [-0.0131, -0.0025] worse, log loss +0.0061 [+0.0029, +0.0089] worse

At the chosen point the fixed training subset's log loss is 0.6061 and the selection rows' 0.6297; at the last point 0.6061 and 0.6297. The selection log loss was still at its lowest at the last point: more epochs may help.

`lora` is chosen on rows that are not evaluation rows; `lora_9a2` is chosen on the evaluation rows (Step 9a2's rule), so it is slightly optimistic. Validation 2023 only; no test rows were read.
