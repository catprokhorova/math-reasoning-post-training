# Math Reasoning Post-Training Pipeline

An end-to-end post-training and alignment pipeline for mathematical reasoning using **QLoRA, DPO, and GRPO (RLVR)** optimized for **free NVIDIA Tesla T4 GPUs (16 GB VRAM)** on Google Colab.

---

## Pipeline Overview

```
Base Model (Qwen2.5-1.5B)
       │
       ├─────────────────────────────────┐
       ▼                                 ▼
1. Dynamic Few-Shot RAG          2. SFT + QLoRA (3,000 GSM8K)
   (BGE-Small + MNRL)               Strict XML tags output
                                         │
                                         ▼
                                 3. DPO Alignment (2,400 kira/math-dpo)
                                    Penalize hallucinations & truncated CoT
                                         │
                                         ▼
                                 4. GRPO / RLVR (2,000 GSM8K)
                                    Verifiable math rewards (G=4)
                                         │
                                         ▼
                                 5. Benchmark Evaluation (500 GSM8K test)
```

---

## System Contract (XML Output Structure)

Starting with Stage 2 (SFT), all models follow this format:

```xml
<reasoning>
Step-by-step mathematical reasoning steps...
</reasoning>
<answer>
42
</answer>
```

---

## Verifiable Reward Functions (RLVR)

In Stage 4 (GRPO), policy optimization uses deterministic, rule-based reward functions without training a separate reward model:

1. **Format Reward (+0.5)**: Verifies exact regex compliance: `^<reasoning>.*?</reasoning>\s*<answer>.*?</answer>$`.
2. **Numeric Reward (+0.5)**: Verifies extracted `<answer>` is parseable as a float.
3. **Correctness Reward (+2.0)**: Verifies parsed float matches ground truth within `1e-4` tolerance.

---

## Google Colab Standalone Execution Guide

Each notebook in `notebooks/` is **fully self-contained**. You can upload any notebook to Google Colab and run it on a **free T4 GPU**.

### Execution Order

1. `notebooks/01_contrastive_retriever.ipynb`:
   - Fine-tunes `BAAI/bge-small-en-v1.5` on GSM8K using `MultipleNegativesRankingLoss`.
   - Saves retriever to `/content/drive/MyDrive/math-reasoning-post-training/retriever-bge`.
2. `notebooks/02_sft_qlora.ipynb`:
   - Adapts `Qwen/Qwen2.5-1.5B` to the XML reasoning schema in 4-bit (NF4, fp16).
   - Saves `sft-adapter` to Google Drive.
3. `notebooks/03_dpo_alignment.ipynb`:
   - Loads `sft-adapter` and trains preference pairs from `kira/math-dpo` with Unsloth `DPOTrainer`.
   - Saves `dpo-adapter` to Google Drive.
4. `notebooks/04_grpo_rlvr.ipynb`:
   - Loads `dpo-adapter` and runs Group Relative Policy Optimization (`num_generations=4`) on 2,000 disjoint GSM8K samples.
   - Saves `grpo-adapter` to Google Drive.
5. `notebooks/05_evaluation_benchmark.ipynb`:
   - Evaluates all stages on the fixed 500 GSM8K test split.
   - Outputs the final ablation comparison table.

### Adapter Sharing Between Notebooks

To persist and pass LoRA adapters across Colab runtime resets, mount Google Drive in each notebook:
```python
from google.colab import drive
drive.mount('/content/drive')
```
Adapters are saved to and loaded from `/content/drive/MyDrive/math-reasoning-post-training/`. If Google Drive is not mounted, notebooks default to `./artifacts/`.

---

## Ablation Results (GSM8K Test Split, 500 Samples)

| Stage / Configuration | Format Compliance (%) | Pass@1 Accuracy (%) | Avg Tokens |
| :--- | :---: | :---: | :---: |
| 1. Base Model (Zero-shot) | TBD | TBD | TBD |
| 2. Base Model + Trained Retriever (Few-Shot RAG) | TBD | TBD | TBD |
| 3. + SFT (QLoRA) | TBD | TBD | TBD |
| 4. + DPO | TBD | TBD | TBD |
| 5. + GRPO (RLVR) | TBD | TBD | TBD |

---

## Repository Structure

```
├── notebooks/
│   ├── 01_contrastive_retriever.ipynb
│   ├── 02_sft_qlora.ipynb
│   ├── 03_dpo_alignment.ipynb
│   ├── 04_grpo_rlvr.ipynb
│   └── 05_evaluation_benchmark.ipynb
├── src/
│   ├── data/
│   │   └── dataset.py             # GSM8K split & XML tag formatting
│   ├── rewards/
│   │   └── math_rewards.py        # Verifiable reward functions (format, numeric, correctness)
│   └── evaluation/
│       └── eval_llm.py            # Evaluation metrics and ablation formatting
├── requirements.txt
├── spec.md
└── README.md
```
