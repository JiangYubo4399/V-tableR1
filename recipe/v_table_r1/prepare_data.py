"""Convert V-tableR1 JSONL records to verl SFT and RL parquet files.

Input rows require: ``image``, ``task_type`` (tqa/tfv), ``answer``, and
``question`` (or ``statement``). Training rows may additionally contain a
verified anchored ``trajectory`` for SFT. ``split`` defaults to ``train``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import Dataset

from recipe.v_table_r1.prompts import SYSTEM_PROMPT, build_user_prompt


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {error}") from error


def normalize_record(record: dict, index: int, source_dir: Path) -> tuple[dict, dict | None]:
    task_type = str(record.get("task_type", "tqa")).lower()
    question = record.get("question", record.get("statement"))
    if question is None:
        raise KeyError(f"record {index} is missing question/statement")
    if "answer" not in record:
        raise KeyError(f"record {index} is missing answer")
    image_path = Path(record["image"]).expanduser()
    if not image_path.is_absolute():
        image_path = source_dir / image_path
    image_path = image_path.resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"record {index} image does not exist: {image_path}")

    user_prompt = build_user_prompt(task_type, str(question))
    image_value = {"image": image_path.as_uri()}
    split = str(record.get("split", "train")).lower()
    common_extra = {
        "index": index,
        "split": split,
        "task_type": task_type,
        "question": str(question),
        "image_path": str(image_path),
    }
    rl_record = {
        "data_source": f"v_table_r1/{task_type}",
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "images": [image_value],
        "ability": "table_reasoning",
        "reward_model": {"style": "rule", "ground_truth": record["answer"]},
        "extra_info": common_extra,
    }

    trajectory = record.get("trajectory")
    sft_record = None
    if split == "train" and trajectory and record.get("verified", True):
        sft_record = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": str(trajectory)},
            ],
            "images": [image_value],
        }
    return rl_record, sft_record


def write_dataset(records: list[dict], path: Path) -> None:
    if not records:
        return
    Dataset.from_list(records).to_parquet(str(path))
    print(f"wrote {len(records)} records to {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rl_train, validation, sft_train = [], [], []
    for index, raw_record in enumerate(read_jsonl(args.input), 1):
        rl_record, sft_record = normalize_record(raw_record, index, args.input.parent)
        if rl_record["extra_info"]["split"] == "train":
            rl_train.append(rl_record)
        else:
            validation.append(rl_record)
        if sft_record is not None:
            sft_train.append(sft_record)

    write_dataset(sft_train, args.output_dir / "sft_train.parquet")
    write_dataset(rl_train, args.output_dir / "rl_train.parquet")
    write_dataset(validation, args.output_dir / "validation.parquet")


if __name__ == "__main__":
    main()
