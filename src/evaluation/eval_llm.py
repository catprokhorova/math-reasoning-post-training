import re
from typing import Any, Dict, List, Optional
import torch
from tqdm import tqdm
from transformers import StoppingCriteria, StoppingCriteriaList

from src.data.dataset import SYSTEM_PROMPT, extract_gsm8k_components, extract_clean_answer
from src.rewards.math_rewards import (
    FORMAT_PATTERN,
    extract_answer_content,
    parse_numeric_value,
)


class StopOnAnswerCriteria(StoppingCriteria):
    """Stops batch generation once all sequences have produced closing tags in newly generated tokens."""

    def __init__(self, tokenizer: Any, prompt_len: int):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len

    def __call__(self, input_ids: torch.Tensor, scores: Any, **kwargs: Any) -> bool:
        for seq in input_ids:
            new_tokens = seq[self.prompt_len:]
            if len(new_tokens) < 10:
                return False
            decoded = self.tokenizer.decode(new_tokens, skip_special_tokens=False)
            if "</answer>" not in decoded and "<|im_end|>" not in decoded:
                return False
        return True


def build_evaluation_prompt(question: str, few_shot_prefix: str = "") -> str:
    """Builds chat prompt with system contract and optional few-shot examples."""
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{few_shot_prefix}{question}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


@torch.no_grad()
def evaluate_model_on_gsm8k(
    model: Any,
    tokenizer: Any,
    test_dataset: Any,
    max_samples: int = 50,
    batch_size: int = 4,
    max_new_tokens: int = 256,
    few_shot_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Evaluates a causal LLM on GSM8K using fast batched greedy decoding.

    Calculates:
      - Format Compliance (%)
      - Pass@1 Accuracy (%)
      - Avg Completion Tokens
    """
    model.eval()
    samples = list(test_dataset)[:max_samples]

    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    format_passed = 0
    correct_passed = 0
    total_tokens = 0
    results: List[Dict[str, Any]] = []

    for i in tqdm(range(0, len(samples), batch_size), desc="Evaluating"):
        batch_items = samples[i : i + batch_size]
        prompts = []
        gt_answers = []

        for ex in batch_items:
            q = ex["question"]
            prefix = few_shot_fn(q) if few_shot_fn else ""
            prompts.append(build_evaluation_prompt(q, few_shot_prefix=prefix))
            gt_answers.append(extract_clean_answer(ex["answer"]))

        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        input_len = inputs["input_ids"].shape[-1]
        stop_criteria = StoppingCriteriaList([StopOnAnswerCriteria(tokenizer, input_len)])

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_id,
            stopping_criteria=stop_criteria,
        )

        for idx, seq in enumerate(outputs):
            gen_ids = seq[input_len:]
            total_tokens += len(gen_ids)
            completion = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

            if "</answer>" in completion:
                clean_comp = completion.split("</answer>")[0].strip() + "\n</answer>"
            else:
                clean_comp = completion

            is_format_ok = bool(FORMAT_PATTERN.match(clean_comp))
            if is_format_ok:
                format_passed += 1

            pred_content = extract_answer_content(clean_comp)
            pred_val = parse_numeric_value(pred_content) if pred_content else None
            gt_val = parse_numeric_value(gt_answers[idx])

            is_correct = False
            if pred_val is not None and gt_val is not None:
                if abs(pred_val - gt_val) < 1e-4:
                    is_correct = True
                    correct_passed += 1

            results.append(
                {
                    "completion": clean_comp,
                    "pred_val": pred_val,
                    "gt_val": gt_val,
                    "format_ok": is_format_ok,
                    "correct": is_correct,
                    "tokens": len(gen_ids),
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
