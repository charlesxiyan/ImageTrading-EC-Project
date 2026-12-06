# Step 9a1 LoRA, llava-hf/llava-onevision-qwen2-0.5b-ov-hf

6b style: picture + 43 numbers as text. lr 0.0001, rank 16, alpha 32, dropout 0.05; adapters on 48 layers, 1,081,344 trainable of 894,756,896 parameters. 50,000 training rows, 3 epochs, 16 rows per step; 0.092 s per training row, peak 13.3 GiB, torch.bfloat16, NVIDIA A100-SXM4-40GB.
9,640 evaluation rows and 4,820 selection rows on 241 days of 2023.

- pure_pure_all (reference): AUC 0.6825, log loss 0.6299
- final (reference): AUC 0.6800, log loss 0.6329
- hgb_tab43 (reference): AUC 0.6850, log loss 0.6299
- zero-shot (point 0) (epoch 0.0): AUC 0.4940, log loss 0.8097; vs final: AUC -0.1860 [-0.2050, -0.1674] worse, log loss +0.1768 [+0.1610, +0.1917] worse
- LoRA, point chosen on the selection rows (epoch 3.0): AUC 0.6797, log loss 0.6314; vs final: AUC -0.0002 [-0.0052, +0.0050] tied, log loss -0.0016 [-0.0052, +0.0015] tied
- LoRA, Step 9a2's rule (best point on the evaluation rows) (epoch 3.0): AUC 0.6797, log loss 0.6314; vs final: AUC -0.0002 [-0.0052, +0.0050] tied, log loss -0.0016 [-0.0052, +0.0015] tied
- LoRA, last point (epoch 3.0): AUC 0.6797, log loss 0.6314; vs final: AUC -0.0002 [-0.0052, +0.0050] tied, log loss -0.0016 [-0.0052, +0.0015] tied

At the chosen point the fixed training subset's log loss is 0.6190 and the selection rows' 0.6272; at the last point 0.6190 and 0.6272. The selection log loss was still at its lowest at the last point: more epochs may help.

`lora` is chosen on rows that are not evaluation rows; `lora_9a2` is chosen on the evaluation rows (Step 9a2's rule), so it is slightly optimistic. Validation 2023 only; no test rows were read.
