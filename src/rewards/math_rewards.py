import re
from typing import Any, List, Optional, Union

FORMAT_PATTERN = re.compile(
    r"^\s*<reasoning>.*?</reasoning>\s*<answer>.*?</answer>\s*$",
    re.DOTALL,
)
ANSWER_EXTRACT_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def _to_string(completion: Union[str, dict, list]) -> str:
    """Normalizes a completion entry into a plain text string."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict) and "content" in completion:
        return str(completion["content"])
    if isinstance(completion, list) and len(completion) > 0:
        last = completion[-1]
        if isinstance(last, dict) and "content" in last:
            return str(last["content"])
        return str(last)
    return str(completion)


def parse_numeric_value(raw: str) -> Optional[float]:
    """Cleans currency, commas, and whitespace and parses float value if valid."""
    cleaned = re.sub(r"[,\$ ]", "", raw).strip()
    try:
        return float(cleaned)
    except (ValueError, TypeError):
        return None


def extract_answer_content(text: str) -> Optional[str]:
    """Extracts raw content from inside <answer>...</answer> tags."""
    match = ANSWER_EXTRACT_PATTERN.search(text)
    if match:
        return match.group(1).strip()
    return None


def format_reward(completions: List[Any], **kwargs) -> List[float]:
    """Returns +0.5 if completion strictly matches the XML structure, else 0.0."""
    rewards = []
    for comp in completions:
        text = _to_string(comp)
        rewards.append(0.5 if bool(FORMAT_PATTERN.match(text)) else 0.0)
    return rewards


def numeric_reward(completions: List[Any], **kwargs) -> List[float]:
    """Returns +0.5 if answer inside <answer> can be parsed as a float, else 0.0."""
    rewards = []
    for comp in completions:
        text = _to_string(comp)
        ans_str = extract_answer_content(text)
        if ans_str is not None and parse_numeric_value(ans_str) is not None:
            rewards.append(0.5)
        else:
            rewards.append(0.0)
    return rewards


def correctness_reward(
    completions: List[Any],
    answer: List[Any],
    **kwargs,
) -> List[float]:
    """Returns +2.0 if parsed answer matches ground-truth within 1e-4 tolerance, else 0.0."""
    rewards = []
    for comp, gt in zip(completions, answer):
        text = _to_string(comp)
        pred_str = extract_answer_content(text)
        if pred_str is None:
            rewards.append(0.0)
            continue

        pred_val = parse_numeric_value(pred_str)
        gt_val = parse_numeric_value(str(gt))

        if pred_val is not None and gt_val is not None:
            if abs(pred_val - gt_val) < 1e-4:
                rewards.append(2.0)
            else:
                rewards.append(0.0)
        else:
            rewards.append(0.0)
    return rewards
