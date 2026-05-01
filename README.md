# Text2Cypher Fine-Tuning with MLX

This repo starts with a Mac-friendly LoRA workflow for post-training LiquidAI's
LFM2.5 model on Cypher query generation.

## Setup

Use Python 3.11+ on Apple Silicon.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Prepare Data

This downloads `neo4j/text2cypher-2025v1` from Hugging Face and writes MLX-LM
chat JSONL files.

```bash
python scripts/text2cypher_mlx.py prepare \
  --train-limit 5000 \
  --valid-limit 500 \
  --test-limit 500
```

The output directory will contain:

- `data/text2cypher_mlx/train.jsonl`
- `data/text2cypher_mlx/valid.jsonl`
- `data/text2cypher_mlx/test.jsonl`
- `data/text2cypher_mlx/manifest.json`

## Train a Small LoRA Adapter

Start small on a MacBook Pro:

```bash
python scripts/text2cypher_mlx.py train \
  --iters 600 \
  --batch-size 1 \
  --num-layers 8 \
  --grad-checkpoint
```

By default this uses:

- model: `LiquidAI/LFM2.5-1.2B-Thinking-MLX-bf16`
- adapter output: `adapters/text2cypher-lfm25-thinking`
- prompt masking: enabled, so loss is focused on the assistant Cypher output

If MLX-LM reports that this Liquid model architecture is unsupported for LoRA
training on your installed version, keep the prepared JSONL data and use TRL
LoRA on a CUDA GPU. The data format is still directly useful.

## Evaluate

```bash
python scripts/text2cypher_mlx.py test
```

This reports test perplexity through `mlx_lm.lora`. For Cypher, you should also
add execution-based evaluation later: syntax validity, schema-valid labels and
relationships, and result equivalence against known databases.

## Generate

```bash
python scripts/text2cypher_mlx.py generate \
  --schema "Node properties: - Movie: title STRING, released INTEGER - Person: name STRING Relationships: (:Person)-[:ACTED_IN]->(:Movie)" \
  --question "Which actors acted in The Matrix?"
```

Expected model behavior is to return only the Cypher query.
