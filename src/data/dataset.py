import re
from typing import Any, Dict, Tuple
from datasets import Dataset, load_dataset

SYSTEM_PROMPT = (
    "Solve the following mathematical problem. Provide your step-by-step reasoning within "
    "<reasoning> and </reasoning> tags, and your final numerical answer within <answer> and </answer> tags."
)


def extract_gsm8k_components(raw_answer: str) -> Tuple[str, str]:
    """Splits raw GSM8K answer into reasoning text and numerical ground-truth answer."""
    if "####" in raw_answer:
        parts = raw_answer.split("####", 1)
        reasoning = parts[0].strip()
        answer = parts[1].strip()
    else:
        reasoning = raw_answer.strip()
        answer = ""

    # Clean internal calculation annotations like <<16-3-4=9>>
    cleaned_reasoning = re.sub(r"<<.*?>>", "", reasoning).strip()
    # Remove commas and currency signs from numerical answer
    cleaned_answer = re.sub(r"[,$]", "", answer).strip()
    return cleaned_reasoning, cleaned_answer


def extract_clean_answer(raw_answer: str) -> str:
    """Isolates the ground truth number from a raw GSM8K answer."""
    _, answer = extract_gsm8k_components(raw_answer)
    return answer


def format_xml_response(reasoning: str, answer: str) -> str:
    """Formats reasoning and numerical answer into the system XML contract."""
    return f"<reasoning>\n{reasoning}\n</reasoning>\n<answer>\n{answer}\n</answer>"


def ensure_xml_format(text: str) -> str:
    """Converts CoT reasoning and answers into XML schema if not already tagged."""
    if "<reasoning>" in text and "<answer>" in text:
        return text.strip()
    if "####" in text:
        r, a = text.split("####", 1)
        return f"<reasoning>\n{r.strip()}\n</reasoning>\n<answer>\n{a.strip()}\n</answer>"
    return f"<reasoning>\n{text.strip()}\n</reasoning>\n<answer>\n\n</answer>"


def prepare_gsm8k_splits(
    seed: int = 42,
    num_sft: int = 3000,
    num_grpo: int = 2000,
    num_test: int = 500,
) -> Tuple[Dataset, Dataset, Dataset]:
    """Loads GSM8K and produces deterministic non-overlapping splits for SFT, GRPO, and Test."""
    dataset = load_dataset("openai/gsm8k", "main")
    train_full = dataset["train"].shuffle(seed=seed)
    test_full = dataset["test"]

    total_train_needed = num_sft + num_grpo
    if len(train_full) < total_train_needed:
        raise ValueError(
            f"Not enough train examples: requested {total_train_needed}, available {len(train_full)}"
        )

    sft_ds = train_full.select(range(0, num_sft))
    grpo_ds = train_full.select(range(num_sft, total_train_needed))
    test_ds = test_full.select(range(0, min(num_test, len(test_full))))

    return sft_ds, grpo_ds, test_ds


def format_sft_example(example: Dict[str, Any]) -> Dict[str, str]:
    """Prepares conversational input for SFTTrainer."""
    reasoning, answer = extract_gsm8k_components(example["answer"])
    target_output = format_xml_response(reasoning, answer)
    return {
        "text": (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{example['question']}<|im_end|>\n"
            f"<|im_start|>assistant\n{target_output}<|im_end|>"
        )
    }


def format_dpo_pair(example: Dict[str, Any]) -> Dict[str, str]:
    """Formats preference pairs for DPOTrainer."""
    prompt_text = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{example['prompt']}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    return {
        "prompt": prompt_text,
        "chosen": ensure_xml_format(example["chosen"]) + "<|im_end|>",
        "rejected": ensure_xml_format(example["rejected"]) + "<|im_end|>",
    }


def format_grpo_input(example: Dict[str, Any]) -> Dict[str, str]:
    """Prepares prompts and reference ground-truth numbers for GRPOTrainer."""
    prompt_text = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{example['question']}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    gt = extract_clean_answer(example["answer"])
    return {"prompt": prompt_text, "answer": gt}
