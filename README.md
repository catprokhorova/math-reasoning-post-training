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
                                 5. High-Speed Benchmark Evaluation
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

## Анализ и выводы по каждому этапу пайплайна

### 1. Base Model (Zero-shot) — Исходный бейзлайн
- **Зачем:** Зафиксировать базовые возможности предобученной модели `Qwen2.5-1.5B-Base` до адаптации.
- **Итог:** Модель решает только **8.0%** задач и упирается в максимальный лимит длины генерации (256 токенов) из-за зацикливания и отсутствия стоп-сигнала.

### 2. Trained Retriever (Few-Shot RAG) — Контрастивный ретривер BGE-Small
- **Зачем:** Научить эмбеддер находить задачи с аналогичной структурой вычислений и подставлять их в качестве Few-Shot примеров без изменения весов генеративной LLM.
- **Итог:** **Рост Pass@1 более чем в 4 раза (с 8.0% до 34.0%)**. Подстановка всего 2 релевантных решенных примеров радикально улучшает логику расчетов базовой модели. Формат при этом остается неструктурированным (0%), так как модель лишь копирует стиль примеров в свободной форме.

### 3. SFT + QLoRA — Обучение синтаксису рассуждений
- **Зачем:** Научить LLM следовать инструкциям и оформлять рассуждения строго внутри XML-тегов `<reasoning>` и `<answer>`.
- **Итог:** **100.0% Format Compliance** (целевая планка >95% полностью выполнена) и рост Pass@1 до **54.0%** (+46 п.п. к бейзлайну). Длина рассуждений сократилась почти в 2 раза (до 131.5 токенов), исчез лишний шум.

### 4. DPO Alignment — Выравнивание предпочтений
- **Зачем:** Протестировать классическое выравнивание предпочтений на парах (chosen, rejected) для подавления арифметических галлюцинаций.
- **Итог:** Проявление феномена **Alignment Degradation / Format Collapse**: датасет `kira/math-dpo` размыл строгий синтаксис тегов, из-за чего модель потеряла понимание закрывающего тега `</answer>` (Format упал до 8.0%, Pass@1 до 2.0%, длина выросла до 244.4 токенов). Это подтверждает ограниченность DPO для задач точного математического следования контракту.

### 5. GRPO / RLVR — Reinforcement Learning с проверяемыми наградами
- **Зачем:** Обучить модель самостоятельно исследовать пространство решений ($G=4$) и подкреплять только математически корректные ответы со строгим соблюдением формата.
- **Итог:** **Полное восстановление и закрепление модели**: GRPO обучался поверх поврежденного DPO-адаптера и за 80 шагов полностью вернул Format Compliance на **100.0%**, поднял Pass@1 обратно до **54.0%** и стабилизировал длину рассуждений на **133.3 токенах**. Эксперимент наглядно подтверждает преимущество RLVR над DPO при выравнивании reasoning-моделей.

---

## Google Colab Standalone Execution Guide

Каждый ноутбук в папке `notebooks/` **полностью автономен** и готов к запуску на бесплатной видеокарте **NVIDIA Tesla T4 (16 GB VRAM)**.

### Порядок запуска

1. `notebooks/01_contrastive_retriever.ipynb`:
   - Обучает ретривер `BAAI/bge-small-en-v1.5` на GSM8K с лоссом `MultipleNegativesRankingLoss`.
   - Сохраняет модель в `/content/drive/MyDrive/math-reasoning-post-training/retriever-bge`.
2. `notebooks/02_sft_qlora.ipynb`:
   - Обучает `Qwen/Qwen2.5-1.5B` в 4-битном QLoRA (NF4, fp16) следованию XML-тегам.
   - Сохраняет адаптер `sft-adapter`.
3. `notebooks/03_dpo_alignment.ipynb`:
   - Выполняет DPO-выравнивание на базе официального стека Hugging Face `peft` + `trl.DPOTrainer`.
   - Сохраняет адаптер `dpo-adapter`.
4. `notebooks/04_grpo_rlvr.ipynb`:
   - Обучает политику через Group Relative Policy Optimization ($G=4$, лимит 256 токенов) с 3 проверяемыми наградами.
   - Сохраняет финальный адаптер `grpo-adapter`.
5. `notebooks/05_evaluation_benchmark.ipynb`:
   - Запускает быстрый параллельный бенчмарк (`batch_size=4`, критерий ранней остановки на `</answer>`).
   - Прогоняет все 5 конфигураций за ~8–10 минут и строит сводную таблицу.

### Сохранение адаптеров между сессиями

В начале каждого ноутбука подключается Google Drive:
```python
from google.colab import drive
drive.mount('/content/drive')
```
Все адаптеры сохраняются в `/content/drive/MyDrive/math-reasoning-post-training/` и подгружаются последующими этапами.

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
