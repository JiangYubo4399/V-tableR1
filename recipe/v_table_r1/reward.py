"""Interval-gated composite reward for V-tableR1 PGPO training."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import unicodedata
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Any

from recipe.v_table_r1.prompts import CRITIC_SYSTEM_PROMPT

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_ANCHOR_RE = re.compile(r"<cell:\s*Row\s+\d+\s*,\s*Col\s+\d+\s*>", re.IGNORECASE)


def _normalize_scalar(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value)).strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = text.rstrip(".")
    try:
        number = float(text.replace(",", ""))
        if number.is_integer():
            return str(int(number))
        return f"{number:.12g}"
    except ValueError:
        return text


def _parse_json_like(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def parse_anchored_response(solution_str: str) -> tuple[bool, Any, str]:
    think_match = _THINK_RE.search(solution_str)
    answer_match = _ANSWER_RE.search(solution_str)
    if think_match is None or answer_match is None:
        return False, None, ""
    think = think_match.group(1).strip()
    try:
        payload = json.loads(answer_match.group(1).strip())
    except json.JSONDecodeError:
        return False, None, think
    if not isinstance(payload, dict) or "answer" not in payload:
        return False, None, think
    format_ok = bool(think and _ANCHOR_RE.search(think))
    return format_ok, payload["answer"], think


def answer_is_correct(task_type: str, prediction: Any, ground_truth: Any) -> bool:
    ground_truth = _parse_json_like(ground_truth)
    if isinstance(ground_truth, dict):
        ground_truth = ground_truth.get("answer", ground_truth.get("answers", ground_truth))

    if task_type.lower() == "tfv":
        if isinstance(prediction, list):
            prediction = prediction[0] if len(prediction) == 1 else prediction
        return _normalize_scalar(prediction) == _normalize_scalar(ground_truth)

    predicted_values = prediction if isinstance(prediction, list) else [prediction]
    truth_values = ground_truth if isinstance(ground_truth, list) else [ground_truth]
    return sorted(_normalize_scalar(item) for item in predicted_values) == sorted(
        _normalize_scalar(item) for item in truth_values
    )


def interval_gated_reward(
    format_reward: float,
    accuracy: float,
    process_score: float,
    tau_low: float = 0.5,
    tau_high: float = 0.8,
    alpha: float = 0.5,
    beta: float = 0.2,
) -> float:
    """Equation 7: format credit plus process-gated answer credit."""

    if not 0 <= process_score <= 1:
        raise ValueError("process_score must be in [0, 1]")
    if not 0 <= tau_low <= tau_high <= 1:
        raise ValueError("thresholds must satisfy 0 <= tau_low <= tau_high <= 1")
    if accuracy <= 0:
        answer_credit = 0.0
    elif process_score >= tau_high:
        answer_credit = 1.0 + alpha
    elif process_score < tau_low:
        answer_credit = beta
    else:
        answer_credit = 1.0
    return float(format_reward + answer_credit)


@lru_cache(maxsize=4096)
def _image_data_uri(image_path: str) -> str:
    path = Path(image_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"critic image does not exist: {path}")
    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def request_process_score(
    image_path: str,
    question: str,
    trajectory: str,
    critic_url: str | None = None,
    timeout: float = 120.0,
) -> float:
    """Call the regression-critic service started by ``serve_critic.sh``."""

    critic_url = critic_url or os.environ.get("PGPO_CRITIC_URL", "http://127.0.0.1:8001/score")
    payload = {
        "system_prompt": CRITIC_SYSTEM_PROMPT,
        "image": _image_data_uri(image_path),
        "question": question,
        "trajectory": trajectory,
    }
    request = urllib.request.Request(
        critic_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))
    score = float(result["process_score"])
    if not 0 <= score <= 1:
        raise ValueError(f"critic returned process_score outside [0, 1]: {score}")
    return score


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
    tau_low: float = 0.5,
    tau_high: float = 0.8,
    alpha: float = 0.5,
    beta: float = 0.2,
    critic_url: str | None = None,
    critic_timeout: float = 120.0,
) -> dict[str, float]:
    """Return the PGPO reward and tensors needed by the policy loss."""

    del data_source
    extra_info = dict(extra_info or {})
    task_type = str(extra_info.get("task_type", "tqa")).lower()
    format_ok, prediction, _ = parse_anchored_response(solution_str)
    accuracy = float(prediction is not None and answer_is_correct(task_type, prediction, ground_truth))

    if "process_score" in extra_info:
        process_score = float(extra_info["process_score"])
    else:
        image_path = extra_info.get("image_path")
        question = extra_info.get("question") or extra_info.get("statement")
        if not image_path or not question:
            raise KeyError("PGPO reward requires extra_info.image_path and extra_info.question")
        try:
            process_score = request_process_score(
                image_path=str(image_path),
                question=str(question),
                trajectory=solution_str,
                critic_url=critic_url,
                timeout=critic_timeout,
            )
        except Exception:
            if os.environ.get("PGPO_CRITIC_FAILURE_MODE", "error").lower() != "zero":
                raise
            process_score = 0.0

    format_reward = float(format_ok)
    reward = interval_gated_reward(
        format_reward=format_reward,
        accuracy=accuracy,
        process_score=process_score,
        tau_low=tau_low,
        tau_high=tau_high,
        alpha=alpha,
        beta=beta,
    )
    return {
        "score": reward,
        "pgpo_format": format_reward,
        "pgpo_accuracy": accuracy,
        "pgpo_process_score": process_score,
    }
