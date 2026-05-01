#!/usr/bin/env python3
"""Prepare and fine-tune an MLX LoRA adapter for Text2Cypher generation."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


DEFAULT_DATASET = "neo4j/text2cypher-2025v1"
DEFAULT_MODEL = "LiquidAI/LFM2.5-1.2B-Thinking-MLX-bf16"
SYSTEM_PROMPT = (
    "You generate Cypher queries for Neo4j. Given a graph schema and a natural "
    "language question, return only the Cypher query. Do not include markdown, "
    "explanations, or comments."
)


def require_datasets() -> Any:
    try:
        from datasets import Dataset, load_dataset
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: datasets. Install with `pip install -r requirements.txt`."
        ) from exc
    return Dataset, load_dataset


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_chat_row(row: dict[str, Any], include_metadata: bool) -> dict[str, Any]:
    question = str(row["question"]).strip()
    schema = str(row["schema"]).strip()
    cypher = str(row["cypher"]).strip()

    item: dict[str, Any] = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Graph schema:\n"
                    f"{schema}\n\n"
                    "Question:\n"
                    f"{question}\n\n"
                    "Cypher query:"
                ),
            },
            {"role": "assistant", "content": cypher},
        ]
    }
    if include_metadata:
        item["metadata"] = {
            "instance_id": row.get("instance_id"),
            "data_source": row.get("data_source"),
            "database_reference_alias": row.get("database_reference_alias"),
        }
    return item


def take_rows(dataset: Any, limit: int | None) -> list[dict[str, Any]]:
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))
    return [dict(row) for row in dataset]


def cmd_prepare(args: argparse.Namespace) -> None:
    Dataset, load_dataset = require_datasets()
    raw = load_dataset(args.dataset)

    if "train" not in raw:
        raise SystemExit(f"Dataset {args.dataset!r} does not expose a train split.")

    train_source = raw["train"].shuffle(seed=args.seed)
    test_source = raw["test"].shuffle(seed=args.seed) if "test" in raw else None

    valid_size = min(args.valid_size, max(1, len(train_source) // 10))
    valid_source = train_source.select(range(valid_size))
    train_source = train_source.select(range(valid_size, len(train_source)))

    if test_source is None:
        split = train_source.train_test_split(test_size=args.test_size, seed=args.seed)
        train_source = split["train"]
        test_source = split["test"]

    train_rows = take_rows(train_source, args.train_limit)
    valid_rows = take_rows(valid_source, args.valid_limit)
    test_rows = take_rows(test_source, args.test_limit)

    out_dir = Path(args.output_dir)
    write_jsonl(
        out_dir / "train.jsonl",
        [make_chat_row(row, args.include_metadata) for row in train_rows],
    )
    write_jsonl(
        out_dir / "valid.jsonl",
        [make_chat_row(row, args.include_metadata) for row in valid_rows],
    )
    write_jsonl(
        out_dir / "test.jsonl",
        [make_chat_row(row, args.include_metadata) for row in test_rows],
    )

    manifest = {
        "dataset": args.dataset,
        "format": "mlx-lm chat JSONL",
        "model_default": DEFAULT_MODEL,
        "train_rows": len(train_rows),
        "valid_rows": len(valid_rows),
        "test_rows": len(test_rows),
        "system_prompt": SYSTEM_PROMPT,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote MLX data to {out_dir}")
    print(json.dumps(manifest, indent=2))


def mlx_lora_command() -> list[str]:
    exe = shutil.which("mlx_lm.lora")
    if exe:
        return [exe]
    return [sys.executable, "-m", "mlx_lm.lora"]


def run(command: list[str]) -> None:
    print("+ " + " ".join(command))
    subprocess.run(command, check=True)


def cmd_train(args: argparse.Namespace) -> None:
    command = mlx_lora_command() + [
        "--model",
        args.model,
        "--train",
        "--data",
        args.data_dir,
        "--adapter-path",
        args.adapter_path,
        "--iters",
        str(args.iters),
        "--batch-size",
        str(args.batch_size),
        "--learning-rate",
        str(args.learning_rate),
        "--num-layers",
        str(args.num_layers),
        "--mask-prompt",
    ]
    if args.grad_checkpoint:
        command.append("--grad-checkpoint")
    run(command)


def cmd_test(args: argparse.Namespace) -> None:
    command = mlx_lora_command() + [
        "--model",
        args.model,
        "--adapter-path",
        args.adapter_path,
        "--data",
        args.data_dir,
        "--test",
    ]
    run(command)


def cmd_generate(args: argparse.Namespace) -> None:
    prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        "Graph schema:\n"
        f"{args.schema}\n\n"
        "Question:\n"
        f"{args.question}\n\n"
        "Cypher query:"
    )
    command = [
        sys.executable,
        "-m",
        "mlx_lm.generate",
        "--model",
        args.model,
        "--adapter-path",
        args.adapter_path,
        "--prompt",
        prompt,
        "--max-tokens",
        str(args.max_tokens),
        "--temp",
        str(args.temperature),
    ]
    run(command)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare and train Text2Cypher LoRA adapters with MLX-LM."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare", help="Create train/valid/test JSONL files.")
    prepare.add_argument("--dataset", default=DEFAULT_DATASET)
    prepare.add_argument("--output-dir", default="data/text2cypher_mlx")
    prepare.add_argument("--train-limit", type=int, default=5000)
    prepare.add_argument("--valid-limit", type=int, default=500)
    prepare.add_argument("--test-limit", type=int, default=500)
    prepare.add_argument("--valid-size", type=int, default=1000)
    prepare.add_argument("--test-size", type=int, default=1000)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--include-metadata", action="store_true")
    prepare.set_defaults(func=cmd_prepare)

    train = sub.add_parser("train", help="Run MLX LoRA training.")
    train.add_argument("--model", default=DEFAULT_MODEL)
    train.add_argument("--data-dir", default="data/text2cypher_mlx")
    train.add_argument("--adapter-path", default="adapters/text2cypher-lfm25-thinking")
    train.add_argument("--iters", type=int, default=600)
    train.add_argument("--batch-size", type=int, default=1)
    train.add_argument("--learning-rate", type=float, default=1e-5)
    train.add_argument("--num-layers", type=int, default=8)
    train.add_argument("--grad-checkpoint", action="store_true")
    train.set_defaults(func=cmd_train)

    test = sub.add_parser("test", help="Evaluate adapter perplexity on test.jsonl.")
    test.add_argument("--model", default=DEFAULT_MODEL)
    test.add_argument("--data-dir", default="data/text2cypher_mlx")
    test.add_argument("--adapter-path", default="adapters/text2cypher-lfm25-thinking")
    test.set_defaults(func=cmd_test)

    gen = sub.add_parser("generate", help="Generate one Cypher query with an adapter.")
    gen.add_argument("--model", default=DEFAULT_MODEL)
    gen.add_argument("--adapter-path", default="adapters/text2cypher-lfm25-thinking")
    gen.add_argument("--schema", required=True)
    gen.add_argument("--question", required=True)
    gen.add_argument("--max-tokens", type=int, default=256)
    gen.add_argument("--temperature", type=float, default=0.05)
    gen.set_defaults(func=cmd_generate)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
