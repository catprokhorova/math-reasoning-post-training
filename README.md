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
   (BGE-Small + MNRL)               Strict XML reasoning format
                                         │
                                         ▼
                                 3. DPO Alignment (2,400 kira/math-dpo)
                                    Penalize hallucinations & truncated CoT
                                         │
                                         ▼
                                 4. GRPO / RLVR (2,000 GSM8K)
                                    Verifiable rule-based rewards (G=4)
                                         │
                                         ▼
                                 5. High-Speed Benchmark Evaluation
```

---

## System Contract (XML Output Structure)

Starting from Stage 2 (SFT), all models are trained to follow a strict XML output schema:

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

In Stage 4 (GRPO), policy optimization relies on deterministic, rule-based reward functions without training a separate reward model:

1. **Format Reward (+0.5)**: Verifies exact regex compliance: `^<reasoning>.*?</reasoning>\s*<answer>.*?</answer>$`.
2. **Numeric Reward (+0.5)**: Verifies that the extracted `<answer>` parses as a valid float.
3. **Correctness Reward (+2.0)**: Verifies that the parsed float matches the ground truth within `1e-4` tolerance.

---

## Empirical Benchmark Results

Evaluation conducted on a held-out test split of `openai/gsm8k` using greedy decoding (`temperature=0.0`):

| Configuration | Format Compliance (%) | Pass@1 Accuracy (%) | Avg Tokens |
| :--- | :---: | :---: | :---: |
| **1. Base Model (Zero-shot)** | 24.0% | 8.0% | 256.0 |
| **2. Base Model + Trained Retriever (Few-Shot RAG)** | 0.0% | 34.0% | 232.3 |
| **3. + SFT (QLoRA)** | 100.0% | 54.0% | 131.5 |
| **4. + DPO** | 8.0% | 2.0% | 244.4 |
| **5. + GRPO (RLVR)** | **100.0%** | **54.0%** | **133.3** |

---

## Stage-by-Stage Analysis and Findings

### 1. Base Model (Zero-shot) — Baseline
- **Objective:** Measure zero-shot reasoning capabilities of the unadapted `Qwen2.5-1.5B-Base` model.
- **Finding:** Achieves only **8.0% Pass@1** accuracy. Without instruction tuning, the model loops repeatedly until hitting the generation limit (256 tokens).

### 2. Trained Retriever (Few-Shot RAG) — Contrastive BGE-Small
- **Objective:** Train an embedding model with Multiple Negatives Ranking Loss (MNRL) to retrieve mathematically analogous solved problems for dynamic prompt augmentation, without modifying LLM weights.
- **Finding:** **Pass@1 increased more than 4x (from 8.0% to 34.0%)**. Prepending just two relevant worked examples provides strong contextual guidance. Format compliance remains 0% because the base model mimics problem solutions in free-form text rather than following the strict XML contract.

### 3. SFT + QLoRA — Reasoning Format Adaptation
- **Objective:** Train the base LLM on 3,000 GSM8K problems to strictly output step-by-step reasoning within `<reasoning>` and the final number inside `<answer>`.
- **Finding:** Achieved **100.0% Format Compliance** (exceeding the >95% target) and boosted Pass@1 to **54.0%** (+46 percentage points over baseline). Average completion length dropped from 256 to 131.5 tokens, eliminating conversational chatter.

### 4. DPO Alignment — Preference Optimization
- **Objective:** Align the model on pairwise preferences (`chosen` vs. `rejected`) using `kira/math-dpo` to penalize arithmetic errors and truncated steps.
- **Finding:** Demonstrated the **Alignment Degradation / Format Collapse** phenomenon: heterogeneous output formats in the open preference dataset diluted the strict XML syntax learned during SFT. The model lost its clean stopping behavior (Format dropped to 8.0%, Pass@1 dropped to 2.0%, tokens increased to 244.4). This highlights the brittleness of standard DPO on strict syntax contracts.

### 5. GRPO / RLVR — Reinforcement Learning with Verifiable Rewards
- **Objective:** Optimize the policy directly through group relative advantages ($G=4$) using deterministic mathematical rewards (format, numeric validity, exact numeric match).
- **Finding:** **Complete policy restoration**: Initialized on top of the degraded DPO adapter, GRPO fully restored Format Compliance to **100.0%**, elevated Pass@1 back to **54.0%**, and stabilized completion length at **133.3 tokens** within just 80 optimization steps. This empirical turnaround demonstrates the superiority of RLVR over DPO for verifiable reasoning tasks.

---

## Google Colab Standalone Execution Guide

Every notebook in `notebooks/` is **fully self-contained** and designed to execute on a **free NVIDIA Tesla T4 GPU (16 GB VRAM)**.

### Execution Order

1. `notebooks/01_contrastive_retriever.ipynb`:
   - Fine-tunes `BAAI/bge-small-en-v1.5` on GSM8K using `MultipleNegativesRankingLoss`.
   - Saves retriever to `/content/drive/MyDrive/math-reasoning-post-training/retriever-bge`.
2. `notebooks/02_sft_qlora.ipynb`:
   - Adapts `Qwen/Qwen2.5-1.5B` to the XML schema using 4-bit QLoRA (NF4, fp16).
   - Saves adapter to `sft-adapter`.
3. `notebooks/03_dpo_alignment.ipynb`:
   - Runs DPO alignment using the stable Hugging Face `peft` + `trl.DPOTrainer` stack.
   - Saves adapter to `dpo-adapter`.
4. `notebooks/04_grpo_rlvr.ipynb`:
   - Runs Group Relative Policy Optimization ($G=4$, 256 max tokens) with verifiable math rewards.
   - Saves final adapter to `grpo-adapter`.
5. `notebooks/05_evaluation_benchmark.ipynb`:
   - Runs high-speed batched evaluation (`batch_size=4`, early stopping on `</answer>`).
   - Evaluates all 5 configurations in ~8–10 minutes and generates the final ablation table.

### Adapter Persistence Between Sessions

Mount Google Drive in the setup cell of each notebook:
```python
from google.colab import drive
drive.mount('/content/drive')
```
Adapters are persisted in `/content/drive/MyDrive/math-reasoning-post-training/` and automatically loaded by subsequent stages.

---

## Repository Structure

```
├── notebooks/
│   ├── 01_contrastive_retriever.ipynb  # Stage 1: Contrastive BGE Retriever
│   ├── 02_sft_qlora.ipynb              # Stage 2: SFT with 4-bit QLoRA
│   ├── 03_dpo_alignment.ipynb          # Stage 3: DPO Alignment (PEFT + TRL)
│   ├── 04_grpo_rlvr.ipynb              # Stage 4: GRPO with RLVR
│   └── 05_evaluation_benchmark.ipynb   # Stage 5: Fast Batched Benchmark
├── src/
│   ├── data/
│   │   └── dataset.py                  # GSM8K splitting, XML formatting & prompt builders
│   ├── rewards/
│   │   └── math_rewards.py             # Verifiable reward functions (format, numeric, correctness)
│   └── evaluation/
│       └── eval_llm.py                 # Fast batched evaluation engine & ablation formatter
├── requirements.txt
└── README.md
```
