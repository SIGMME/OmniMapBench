"""Answer parsing and scoring for OmniMapBench."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from tqdm import tqdm



def load_json_or_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, dict) and "data" in data:
        data = data["data"]
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of examples in {path}")
    return data


def write_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_json_from_response(raw_output: str) -> dict[str, Any]:
    if not isinstance(raw_output, str):
        return {}
    match = re.search(r"```json\s*(?P<body>[\s\S]*?)\s*```", raw_output)
    if match:
        json_str = match.group("body")
    else:
        start = raw_output.find("{")
        end = raw_output.rfind("}")
        json_str = raw_output[start : end + 1] if start != -1 and end > start else ""
    if not json_str:
        return {}
    try:
        data = json.loads(json_str)
    except json.JSONDecodeError:
        return {}
    return {"thought": data.get("thought", ""), "answer": data.get("answer", "")}


def normalize_answer(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)):
        pieces = value
    elif value is None:
        pieces = []
    else:
        text = str(value).strip()
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1]
        pieces = re.split(r"[;,\s]+", text)

    normalized: list[str] = []
    for piece in pieces:
        answer = re.sub(r"[^A-Z]", "", str(piece).upper())
        if answer:
            normalized.append(answer)
    return normalized


def score_prediction(prediction: list[str], gold: list[str], qa_type: str) -> int:
    qa_type = qa_type.lower()
    if qa_type == "single_choice":
        return int(bool(prediction and gold and prediction[0] == gold[0]))
    if qa_type == "multi_choice":
        return int(bool(gold and set(prediction) == set(gold)))
    if qa_type == "sort":
        return int(bool(gold and prediction == gold))
    return int(bool(gold and prediction == gold))


def run_scoring(args: argparse.Namespace) -> None:
    examples = load_json_or_jsonl(args.input)
    scored = []
    for example in tqdm(examples, desc="Scoring"):
        parsed = parse_json_from_response(example.get("model_prediction_raw", ""))
        prediction = normalize_answer(parsed.get("answer", ""))
        gold = normalize_answer(example.get("answer", []))
        score = score_prediction(prediction, gold, str(example.get("qa_type", "single_choice")))
        scored.append(
            {
                **example,
                "model_thought": parsed.get("thought", ""),
                "prediction_normalized": prediction,
                "gold_normalized": gold,
                "is_correct": bool(score),
                "score": score,
            }
        )

    write_json(args.output, scored)
    total = len(scored)
    correct = sum(item["score"] for item in scored)
    accuracy = correct / total if total else 0.0
    summary = {
        "num_examples": total,
        "num_correct": correct,
        "accuracy": accuracy,
        "accuracy_percent": round(accuracy * 100, 2),
    }
    if args.summary:
        write_json(args.summary, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
