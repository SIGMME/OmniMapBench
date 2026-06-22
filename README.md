# OmniMapBench

[![HuggingFace Dataset](https://img.shields.io/badge/HuggingFace-Dataset-orange)](https://huggingface.co/datasets/chenzju/OmniMapBench)
[![GitHub](https://img.shields.io/badge/GitHub-Code-blue)](https://github.com/SIGMME/OmniMapBench)

**OmniMapBench** is a benchmark for evaluating multimodal models on map-centric visual reasoning. The benchmark focuses on questions that require visual understanding of maps, such as route tracing, spatial relations, region comparison, symbol grounding, counting, and multi-step reasoning.

<div align="center">
  <img src="assets/overview.png" width="90%">
</div>

## Dataset

The dataset is available on Hugging Face:

https://huggingface.co/datasets/chenzju/OmniMapBench

The released hard subset contains:

- 2,096 QA examples
- 1,603 unique images
- 9 map categories
- Three question formats: `single_choice`, `multi_choice`, and `sort`

After downloading, the expected structure is:

```text
OmniMapBench/
  metadata.jsonl
  images/
    ...
```

Each example contains fields such as `image_path`, `question`, `choices`, `answer`, `qa_type`, `capability_level`, `language`, and `type`.

## Installation

```bash
git clone https://github.com/SIGMME/OmniMapBench.git
cd OmniMapBench
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env`:

```bash
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=
TIMEOUT=120
```

`OPENAI_BASE_URL` is optional and can be used for OpenAI-compatible API providers.

## Evaluation

Edit the variables at the top of `eval.sh`:

```bash
INPUT_JSON="/path/to/OmniMapBench/metadata.jsonl"
IMAGE_ROOT="/path/to/OmniMapBench"
MODEL="gpt-4.1"
OUTPUT_JSON="outputs/scored_predictions.json"
```

Run evaluation:

```bash
bash eval.sh
```

The script writes:

```text
outputs/scored_predictions.raw.json
outputs/scored_predictions.json
outputs/scored_predictions.summary.json
```

You can also run the evaluator directly:

```bash
python evaluate.py run \
  --input /path/to/OmniMapBench/metadata.jsonl \
  --image-root /path/to/OmniMapBench \
  --model gpt-4.1 \
  --output outputs/scored_predictions.json \
  --raw-output outputs/scored_predictions.raw.json \
  --summary outputs/scored_predictions.summary.json \
  --workers 4
```

## Scoring

The model should output a JSON object with an `answer` field, for example:

```json
{
  "thought": "Reasoning steps.",
  "answer": "[A]"
}
```

Scoring is exact match:

- `single_choice`: first predicted option must match the gold answer.
- `multi_choice`: predicted option set must match the gold set.
- `sort`: predicted option sequence must exactly match the gold sequence.
