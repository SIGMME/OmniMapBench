"""Inference utilities for OpenAI-compatible multimodal APIs."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openai import OpenAI
from tqdm import tqdm

from prompt import build_prompt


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


def encode_image(image_path: str | Path) -> tuple[str, str]:
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    mime_type = mimetypes.guess_type(str(image_path))[0] or "image/jpeg"
    return base64.b64encode(image_path.read_bytes()).decode("utf-8"), mime_type


def resolve_image_path(example: dict[str, Any], image_root: str | Path | None) -> Path:
    path = Path(str(example.get("image_path", "")))
    if path.is_absolute():
        return path
    if image_root is None:
        return path
    return Path(image_root) / path


def call_openai_compatible_api(
    example: dict[str, Any],
    *,
    client: OpenAI,
    model: str,
    image_root: str | Path | None,
    temperature: float | None,
    max_tokens: int | None,
) -> str:
    prompt = build_prompt(example)
    image_path = resolve_image_path(example, image_root)
    image_b64, mime_type = encode_image(image_path)

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{image_b64}"},
                    },
                ],
            }
        ],
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content or ""


def run_inference(args: argparse.Namespace) -> None:
    if not args.api_key and not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("Provide --api-key or set OPENAI_API_KEY")
    if not args.model:
        raise ValueError("--model is required for inference")

    examples = load_json_or_jsonl(args.input)
    if args.limit is not None:
        examples = examples[: args.limit]

    client_kwargs: dict[str, Any] = {"api_key": args.api_key or os.environ.get("OPENAI_API_KEY"), "base_url": args.base_url}
    if getattr(args, "timeout", None) is not None:
        client_kwargs["timeout"] = args.timeout
    client = OpenAI(**client_kwargs)

    def process_one(index: int, example: dict[str, Any]) -> dict[str, Any]:
        result = dict(example)
        result.setdefault("id", index)
        try:
            result["model_prediction_raw"] = call_openai_compatible_api(
                example,
                client=client,
                model=args.model,
                image_root=args.image_root,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )
        except Exception as exc:
            result["model_prediction_raw"] = f"Error: {type(exc).__name__}: {exc}"
        return result

    results: list[dict[str, Any]] = [None] * len(examples)  # type: ignore[list-item]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_one, i, ex): i for i, ex in enumerate(examples)}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Running inference"):
            idx = futures[future]
            results[idx] = future.result()

    write_json(args.output, results)
