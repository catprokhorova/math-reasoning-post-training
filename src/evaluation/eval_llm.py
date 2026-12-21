import re
from typing import Any, Dict, List, Optional
import torch
from tqdm import tqdm

from src.data.dataset import SYSTEM_PROMPT, extract_gsm8k_components
from src.rewards.math_rewards import (
    FORMAT_PATTERN,
    extract_answer_content,
    parse_numeric_value,
)


def build_evaluation_prompt(question: str, few_shot_prefix: str = "") -> str:
    """Builds chat prompt with system contract and optional few-shot examples."""
    base_prompt = f"{SYSTEM_PROMPT}\n\n"
    if few_shot_prefix:
        base_prompt += f"{few_shot_prefix}\n\n"
    base_prompt += f"Problem: {question}"
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


@torch.no_grad()
def evaluate_model_on_gsm8k(
    model: Any,
    tokenizer: Any,
    test_dataset: Any,
    max_samples: int = 500,
    max_new_tokens: int = 512,
    retriever_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Evaluates a causal LLM on GSM8K test split using greedy decoding.

    Calculates:
      - Format Compliance (%)
      - Pass@1 Accuracy (%)
      - Avg Completion Tokens
    """
    model.eval()
    samples = list(test_dataset)[:max_samples]

    format_passed = 0
    correct_passed = 0
    total_tokens = 0
    results: List[Dict[str, Any]] = []

    for item in tqdm(samples, desc="Evaluating"):
        question = item["question"]
        _, gt_answer = extract_gsm8k_components(item["answer"])

        few_shot_prefix = ""
        if retriever_fn is not None:
            few_shot_prefix = retriever_fn(question)

        prompt = build_evaluation_prompt(question, few_shot_prefix=few_shot_prefix)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        prompt_len = inputs["input_ids"].shape[-1]
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

        gen_tokens = outputs[0][prompt_len:]
        completion = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        num_tokens = len(gen_tokens)
        total_tokens += num_tokens

        is_format_ok = bool(FORMAT_PATTERN.match(completion))
        if is_format_ok:
            format_passed += 1

        pred_content = extract_answer_content(completion)
        pred_val = parse_numeric_value(pred_content) if pred_content else None
        gt_val = parse_numeric_value(gt_answer)

        is_correct = False
        if pred_val is not None and gt_val is not None:
            if abs(pred_val - gt_val) < 1e-4:
                is_correct = True
                correct_passed += 1

        results.append(
            {
                "question": question,
                "gt_answer": gt_answer,
                "completion": completion,
                "pred_val": pred_val,
                "format_ok": is_format_ok,
                "correct": is_correct,
                "tokens": num_tokens,
            }
        )

    n = max(len(samples), 1)
    summary = {
        "format_compliance_pct": round((format_passed / n) * 100, 2),
        "pass_at_1_pct": round((correct_passed / n) * 100, 2),
        "avg_tokens": round(total_tokens / n, 1),
        "total_evaluated": len(samples),
        "details": results,
    }
    return summary


def format_ablation_row(stage_name: str, metrics: Dict[str, Any]) -> str:
    """Formats single evaluation result row into Markdown table."""
    return (
        f"| {stage_name} | "
        f"{metrics.get('format_compliance_pct', 'N/A')}% | "
        f"{metrics.get('pass_at_1_pct', 'N/A')}% | "
        f"{metrics.get('avg_tokens', 'N/A')} |"
    )
