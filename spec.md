Technical Specification: End-to-End Math & Reasoning LLM Post-Training Pipeline

1. Обзор проекта и цель

Название репозитория: math-reasoning-post-training
Цель: Построение и бенчмаркинг сквозного пайплайна адаптации и выравнивания (post-training) языковых моделей в домене Math & Reasoning (математика и логические рассуждения).
Архитектурная идея: Единый пайплайн, объединяющий обучение ретривера (для динамического Few-Shot RAG) и многоэтапное дообучение генеративной LLM (Base → SFT → DPO → GRPO) с оценкой прироста метрик на едином тестовом бенчмарке (GSM8K test).

2. Аппаратные ограничения и технологический стек

Все этапы спроектированы для запуска на бесплатной видеокарте NVIDIA Tesla T4 (16 ГБ VRAM) (Google Colab / Kaggle).

Критические ограничения T4 и способы их обхода

• Отсутствие аппаратного bf16: Использовать строго fp16=True и torch.float16.
• Лимит памяти 16 ГБ VRAM:
	• Применение Unsloth (ускорение в 2x, снижение потребления VRAM до 60% за счет кастомных Triton-кернелов).
	• Квантование базовой модели в 4-bit (NF4) для QLoRA.
	• Включение gradient_checkpointing="unsloth" (или True).
	• Использование оптимизатора paged_adamw_8bit.
	• Снижение числа генераций на группу в GRPO до num_generations=4 (вместо стандартных 8–16) и ограничение длины генерации (max_completion_length=512).

Версии и библиотеки (Dependencies)

• unsloth (для SFT, DPO, GRPO)
• trl (SFTTrainer, DPOTrainer, GRPOTrainer)
• sentence-transformers >= 3.0.0 (для Contrastive Learning)
• datasets, accelerate, peft, bitsandbytes
• vllm (опционально для ускорения инференса при оценке Pass@1)

3. Выбор моделей

1. Embedding / Retriever Model (Этап 1): BAAI/bge-small-en-v1.5 (33M параметров) или intfloat/multilingual-e5-small (118M параметров).
2. Base Causal LLM (Этапы 2–4): Qwen/Qwen2.5-1.5B (или Qwen/Qwen2.5-3B с 4-bit QLoRA). Рекомендация: Qwen2.5-1.5B обеспечивает оптимальный баланс скорости генерации в GRPO и качества рассуждений на T4.

5. Детальная спецификация этапов пайплайна


Единый формат промпта и ответа (System Contract)

Начиная со 2-го этапа (SFT), модель обучается строго соблюдать следующую структуру вывода:
xml
<reasoning>
Пошаговое логическое и математическое решение задачи...
</reasoning>
<answer>
42
</answer>
Используйте код с осторожностью.
Примечание: Внутри <answer> должно находиться исключительно итоговое число без единиц измерения и поясняющего текста.

Этап 1: Contrastive Learning (Обучение Few-Shot ретривера)

• Задача: Научить энкодер находить в базе знаний наиболее похожие по структуре и типу вычислений математические задачи для подстановки в промпт (Dynamic Few-Shot RAG).
• Датасет: openai/gsm8k (train сплит) или math-similarity/GSM8K-retrieval (~3,000 пар (query, positive)).
• Функция потерь: MultipleNegativesRankingLoss (MNRL — использует остальные позитивные примеры в батче как in-batch negatives).
• Гиперпараметры (T4):
	• batch_size: 32 (чем больше батч, тем больше негативов для MNRL)
	• epochs: 2–3
	• learning_rate: 2e-5
	• fp16: True
• Метрика качества: Recall@3, MRR@5 на отложенной валидационной выборке (500 задач).

Этап 2: SFT + QLoRA (Обучение формату рассуждений)

• Задача: Адаптировать базовую LLM к следованию инструкциям и генерации цепочек рассуждений (Chain-of-Thought) внутри тегов <reasoning> и <answer>.
• Датасет: openai/gsm8k (train, первые 3,000 примеров). Исходный формат reasoning #### answer парсится регулярным выражением и оборачивается в XML-теги.
• Гиперпараметры (T4 + Unsloth):
	• load_in_4bit: True
	• lora_r: 16, lora_alpha: 32, lora_dropout: 0
	• target_modules: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
	• max_seq_length: 1024
	• per_device_train_batch_size: 4, gradient_accumulation_steps: 4 (эффективный батч = 16)
	• learning_rate: 2e-4 (cosine scheduler)
	• num_train_epochs: 1
• Артефакт на выходе: LoRA-адаптер sft-adapter.
• Целевая метрика: Рост Format Compliance с ~5% (у базовой модели) до >95%.

Этап 3: DPO (Direct Preference Optimization)

• Задача: Выравнивание предпочтений — отучение модели от арифметических галлюцинаций, зацикливания и обрыва рассуждений.
• Датасет: kira/math-dpo (полный датасет — 2,400 пар prompt, chosen, rejected). Важно: ответы chosen и rejected при необходимости приводятся к тому же XML-формату <reasoning>...</reasoning>\n<answer>...</answer>.
• Гиперпараметры (T4 + Unsloth DPOTrainer):
	• Инициализация поверх весов/адаптера sft-adapter.
	• beta: 0.1
	• max_length: 1024, max_prompt_length: 384
	• per_device_train_batch_size: 2, gradient_accumulation_steps: 8
	• learning_rate: 5e-5
	• num_train_epochs: 1
• Артефакт на выходе: LoRA-адаптер dpo-adapter.
• Целевая метрика: Рост разницы наград (rewards/margins > 0), снижение вероятности rejected ответов, прирост Pass@1 Accuracy.

Этап 4: GRPO (Group Relative Policy Optimization / RLVR)

• Задача: Усиление способности модели самостоятельно приходить к верному ответу через Reinforcement Learning с проверяемыми наградами (RL with Verifiable Rewards) без обучения отдельной Reward-модели.
• Датасет: openai/gsm8k (train, оставшиеся 2,000 примеров, строго не пересекающиеся с выборкой SFT).
• Спецификация Reward-функций (src/rewards/math_rewards.py):
	1. format_reward(completions): Возвращает +0.5, если ответ строго соответствует паттерну ^<reasoning>.*?</reasoning>\s*<answer>.*?</answer>$ (флаг re.DOTALL), иначе 0.0.
	2. numeric_reward(completions): Извлекает текст внутри <answer>...</answer>. Возвращает +0.5, если после очистки от пробелов и символов валюты ($, ,) строка парсится как float, иначе 0.0.
	3. correctness_reward(completions, answer): Сравнивает извлеченное число с эталонным значением (ground_truth). Возвращает +2.0 при точном совпадении (abs(pred - gt) < 1e-4), иначе 0.0.
• Гиперпараметры (T4 + Unsloth GRPOTrainer):
	• Инициализация поверх dpo-adapter (или sft-adapter для A/B сравнения).
	• num_generations (G): 4 (критично для экономии VRAM на T4)
	• max_prompt_length: 384
	• max_completion_length: 512
	• per_device_train_batch_size: 1, gradient_accumulation_steps: 4
	• learning_rate: 1e-5 (или 5e-6)
	• max_steps: 300–500 шагов
• Артефакт на выходе: Финальный LoRA-адаптер grpo-adapter.
• Целевая метрика: Максимальный прирост Pass@1 Accuracy на тестовой выборке.

6. Единый протокол оценки (Evaluation Protocol)

Для честного сравнения всех этапов используется фиксированный тестовый сплит: первые 500 примеров из openai/gsm8k (test).

Метрики для сводной таблицы в README.md

1. Format Compliance (%): Доля ответов, успешно прошедших парсинг тегов <reasoning> и <answer>.
2. Pass@1 Accuracy (%): Доля задач, в которых число из <answer> совпало с эталонным ответом (при temperature=0.0 / greedy decoding).
3. Avg Completion Tokens: Средняя длина рассуждений в токенах (показывает, как DPO и GRPO оптимизируют длину цепочки мыслей).

Конфигурации для сравнения (Ablation Table)


Этап / Конфигурация	Format Compliance (%)	Pass@1 Accuracy (%)	Avg Tokens
1. Base Model (Zero-shot)	TBD	TBD	TBD
2. Base Model + Trained Retriever (Few-Shot RAG)	TBD	TBD	TBD
3. + SFT (QLoRA)	TBD	TBD	TBD
4. + DPO	TBD	TBD	TBD
5. + GRPO (RLVR)	TBD	TBD	TBD

Конфигурации для сравнения (Ablation Table)Экспортировать в Таблицы

7. Чек-лист реализации (Roadmap для разработки в IDE)

• Шаг 1: Настроить структуру папок и requirements.txt.
• Шаг 2: Реализовать скрипты в src/data/ для детерминированного разбиения gsm8k (seed=42: 3000 SFT / 2000 GRPO / 500 Test) и форматирования в XML-теги.
• Шаг 3: Реализовать и покрыть юнит-тестами (pytest) функции из src/rewards/math_rewards.py.
• Шаг 4: Реализовать скрипт оценки src/evaluation/eval_llm.py и замерить бейзлайн (Base Model).
• Шаг 5: Последовательно прогнать ноутбуки 01 → 02 → 03 → 04 в Colab/Kaggle, сохраняя адаптеры и метрики в artifacts/.
• Шаг 6: Заполнить сводную таблицу результатов и графики в README.md.
Отчёт готов к сохранению в PROJECT_SPEC.md. Если нужно, я могу сразу сгенерировать первые файлы для вашего репозитория:
• Код src/rewards/math_rewards.py и юнит-тесты к нему
• Скрипты подготовки данных src/data/ (разбиение GSM8K без утечек между SFT и GRPO)
• Шаблон README.md для оформления GitHub-репозитория
