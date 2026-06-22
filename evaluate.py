#!/usr/bin/env python3
"""Command line interface for OmniMapBench evaluation."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from inference import run_inference
from scoring import run_scoring


def run_end_to_end(args: argparse.Namespace) -> None:
    raw_output = args.raw_output or str(Path(args.output).with_suffix(".raw.json"))
    infer_args = argparse.Namespace(**vars(args))
    infer_args.output = raw_output
    run_inference(infer_args)

    score_args = argparse.Namespace(**vars(args))
    score_args.input = raw_output
    run_scoring(score_args)


def add_inference_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", required=True, help="Input OmniMapBench JSON/JSONL file")
    parser.add_argument("--image-root", default=None, help="Prefix for relative image_path values")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL")
    parser.add_argument("--api-key", default=None, help="API key. Prefer OPENAI_API_KEY env var.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=None, help="Per-request timeout in seconds")
    parser.add_argument("--limit", type=int, default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OmniMapBench OpenAI-compatible evaluator")
    subparsers = parser.add_subparsers(dest="command", required=True)

    infer = subparsers.add_parser("infer", help="Run model inference")
    add_inference_args(infer)
    infer.add_argument("--output", required=True, help="Output raw predictions JSON")
    infer.set_defaults(func=run_inference)

    score = subparsers.add_parser("score", help="Score raw predictions")
    score.add_argument("--input", required=True, help="Raw predictions JSON/JSONL")
    score.add_argument("--output", required=True, help="Scored output JSON")
    score.add_argument("--summary", default=None, help="Optional summary JSON path")
    score.set_defaults(func=run_scoring)

    run = subparsers.add_parser("run", help="Run inference then score")
    add_inference_args(run)
    run.add_argument("--output", required=True, help="Scored output JSON")
    run.add_argument("--raw-output", default=None, help="Optional raw output JSON path")
    run.add_argument("--summary", default=None, help="Optional summary JSON path")
    run.set_defaults(func=run_end_to_end)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    started = time.time()
    args.func(args)
    print(f"Done in {time.time() - started:.2f}s")


if __name__ == "__main__":
    main()
