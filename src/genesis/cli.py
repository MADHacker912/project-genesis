"""Project Genesis CLI entrypoint for Phase 1 tools."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from genesis.benchmarks.cpu_bench import run_cpu_benchmark
from genesis.benchmarks.transformer_perf_gate import run_transformer_performance_gate
from genesis.evaluation.datasets import DatasetSplit, build_compositional_stories_split, split_documents
from genesis.evaluation.evaluator import evaluate_model_on_split
from genesis.generation.engine import GenerationConfig, TextGenerator
from genesis.models.transformer import DecoderOnlyTransformer
from genesis.telemetry.micro_runner import MicroTrainConfig, run_micro_training
from genesis.telemetry.server import create_observatory_server
from genesis.telemetry.transformer_runner import (
    TransformerTrainConfig,
    run_transformer_training,
)
from genesis.tokenizer.bpe import ByteLevelBPETokenizer


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _cmd_bench_cpu(args: argparse.Namespace) -> int:
    result = run_cpu_benchmark(xor_steps=args.xor_steps)
    payload = result.to_dict()
    print(json.dumps(payload, indent=2))
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


def _cmd_bench_transformer_gate(args: argparse.Namespace) -> int:
    payload = run_transformer_performance_gate()
    print(json.dumps(payload, indent=2))
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


def _cmd_train_micro(args: argparse.Namespace) -> int:
    cfg = MicroTrainConfig(
        task=args.task,
        steps=args.steps,
        lr=args.lr,
        optimizer=args.optimizer,
        hidden_activation=args.activation,
        seed=args.seed,
        run_id=args.run_id,
        step_delay_ms=args.delay_ms,
    )
    summary = run_micro_training(cfg, repo_root=Path(args.repo_root))
    print(
        json.dumps(
            {
                "run_id": summary.run_id,
                "task": summary.task,
                "steps_completed": summary.steps_completed,
                "final_loss": round(summary.final_loss, 6),
                "final_accuracy": round(summary.final_accuracy, 6),
                "elapsed_ms": summary.elapsed_ms,
                "events_path": str(summary.events_path),
            },
            indent=2,
        )
    )
    return 0


def _cmd_train_transformer(args: argparse.Namespace) -> int:
    cfg = TransformerTrainConfig(
        corpus=args.corpus,
        vocab_size=args.vocab_size,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_model=args.d_model,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        steps=args.steps,
        lr=args.lr,
        seed=args.seed,
        run_id=args.run_id,
        telemetry_interval=args.telemetry_interval,
        eval_interval=args.eval_interval,
    )
    summary = run_transformer_training(cfg, repo_root=Path(args.repo_root))
    print(
        json.dumps(
            {
                "run_id": summary.run_id,
                "corpus": summary.corpus,
                "vocab_size": summary.vocab_size,
                "parameter_count": summary.parameter_count,
                "steps_completed": summary.steps_completed,
                "initial_loss": round(summary.initial_loss, 6),
                "final_loss": round(summary.final_loss, 6),
                "initial_val_loss": round(summary.initial_val_loss, 6),
                "final_val_loss": round(summary.final_val_loss, 6),
                "final_perplexity": round(summary.final_perplexity, 4),
                "avg_tokens_per_sec": summary.avg_tokens_per_sec,
                "sample_generation": summary.sample_generation,
                "checkpoint_dir": str(summary.checkpoint_dir),
                "events_path": str(summary.events_path),
            },
            indent=2,
        )
    )
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    ckpt_dir = Path(args.checkpoint_dir)
    tok_path = Path(args.tokenizer) if args.tokenizer else ckpt_dir.parent / "tokenizer.json"
    tokenizer = ByteLevelBPETokenizer.load(tok_path)
    model, meta = DecoderOnlyTransformer.load_checkpoint(ckpt_dir)

    if args.corpus == "compositional":
        split: DatasetSplit = build_compositional_stories_split(seed=args.seed, n_docs=args.n_docs)
    else:
        from genesis.telemetry.transformer_runner import build_tiny_language_corpus

        legacy = build_tiny_language_corpus(args.corpus)
        unseen_extra = [
            "<|bos|>a small fox saw the bright moon above a dark river.<|eos|>",
            "<|bos|>the little bird jumped over the warm oak log at dawn.<|eos|>",
        ]
        all_unique = list(
            dict.fromkeys(
                [l.strip() for l in legacy.train_text.splitlines() if l.strip()]
                + [l.strip() for l in legacy.val_text.splitlines() if l.strip()]
                + unseen_extra
            )
        )
        split = split_documents(all_unique, dataset_id=f"{args.corpus}_disjoint", seed=args.seed)

    report = evaluate_model_on_split(
        model=model,
        tokenizer=tokenizer,
        split=split,
        run_id=str(meta.get("run_id", ckpt_dir.parent.name)),
        checkpoint_dir=ckpt_dir,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    payload = report.to_dict()
    print(json.dumps(payload, indent=2))
    if args.output:
        md_out = Path(args.md_output) if args.md_output else None
        report.save(args.output, markdown_path=md_out)
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    generator = TextGenerator.from_checkpoint(args.checkpoint, tokenizer_path=args.tokenizer)
    gen_cfg = GenerationConfig(
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        stop_on_eos=not args.no_eos,
        seed=args.seed,
        top_candidates=args.top_candidates,
    )
    res = generator.generate(args.prompt, config=gen_cfg)
    print(json.dumps(res.to_dict(include_steps=args.show_probs), indent=2))
    return 0


def _cmd_sample_transformer(args: argparse.Namespace) -> int:
    ckpt_dir = Path(args.checkpoint_dir)
    tok_path = Path(args.tokenizer) if args.tokenizer else ckpt_dir.parent / "tokenizer.json"
    tokenizer = ByteLevelBPETokenizer.load(tok_path)
    model, meta = DecoderOnlyTransformer.load_checkpoint(ckpt_dir)
    prompt_ids = tokenizer.encode(args.prompt, allowed_special="all")
    out_ids = model.generate(
        prompt_ids,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        eos_token_id=tokenizer.eos_token_id,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "checkpoint_meta": meta,
                "prompt": args.prompt,
                "generated": tokenizer.decode(out_ids),
            },
            indent=2,
        )
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    server, _ = create_observatory_server(
        repo_root=Path(args.repo_root),
        host=args.host,
        port=args.port,
    )
    actual_port = server.server_address[1]
    print(f"Project Genesis Neural Observatory listening at http://{args.host}:{actual_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Neural Observatory.")
    finally:
        server.server_close()
    return 0


def _cmd_check_torch(_args: argparse.Namespace) -> int:
    try:
        import torch  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        print(
            "PyTorch is not installed in this environment.\n"
            "When ready to run Phase 1 Gate 0 (Sandy Bridge AVX1 smoke test), run:\n"
            "  uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu"
        )
        return 0

    a = torch.ones((64, 64), dtype=torch.float32)
    b = a @ a.T
    print(
        json.dumps(
            {
                "torch_version": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "matmul_shape": list(b.shape),
                "cpu_smoke_test": "passed",
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="genesis", description="Project Genesis CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser("bench-cpu", help="Measure local CPU matmul GFLOP/s and MicroMLP speed")
    p_bench.add_argument("--xor-steps", type=int, default=100)
    p_bench.add_argument("--output", type=str, default=None)
    p_bench.set_defaults(func=_cmd_bench_cpu)

    p_gate = sub.add_parser(
        "bench-transformer-gate",
        help="Run Phase 2 pure-NumPy Transformer autograd Performance Gate",
    )
    p_gate.add_argument("--output", type=str, default=None)
    p_gate.set_defaults(func=_cmd_bench_transformer_gate)

    p_train = sub.add_parser("train-micro", help="Train a MicroMLP and log real Microscope telemetry")
    p_train.add_argument("--task", choices=["xor", "circle", "bigram"], default="xor")
    p_train.add_argument("--steps", type=int, default=120)
    p_train.add_argument("--lr", type=float, default=0.08)
    p_train.add_argument("--optimizer", choices=["adamw", "sgd"], default="adamw")
    p_train.add_argument("--activation", choices=["tanh", "relu", "sigmoid", "silu"], default="tanh")
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--run-id", type=str, default=None)
    p_train.add_argument("--delay-ms", type=int, default=0)
    p_train.add_argument("--repo-root", type=str, default=str(_default_repo_root()))
    p_train.set_defaults(func=_cmd_train_micro)

    p_tf = sub.add_parser(
        "train-transformer",
        help="Train a pure-NumPy DecoderOnlyTransformer + BPE tokenizer with Architecture telemetry",
    )
    p_tf.add_argument("--corpus", choices=["nursery", "patterns"], default="nursery")
    p_tf.add_argument("--vocab-size", type=int, default=320)
    p_tf.add_argument("--n-layers", type=int, default=2)
    p_tf.add_argument("--n-heads", type=int, default=4)
    p_tf.add_argument("--d-model", type=int, default=64)
    p_tf.add_argument("--seq-len", type=int, default=32)
    p_tf.add_argument("--batch-size", type=int, default=8)
    p_tf.add_argument("--steps", type=int, default=120)
    p_tf.add_argument("--lr", type=float, default=3e-3)
    p_tf.add_argument("--seed", type=int, default=42)
    p_tf.add_argument("--run-id", type=str, default=None)
    p_tf.add_argument("--telemetry-interval", type=int, default=1)
    p_tf.add_argument("--eval-interval", type=int, default=20)
    p_tf.add_argument("--repo-root", type=str, default=str(_default_repo_root()))
    p_tf.set_defaults(func=_cmd_train_transformer)

    p_sample = sub.add_parser(
        "sample-transformer",
        help="Reload a saved Transformer checkpoint and generate tokens locally",
    )
    p_sample.add_argument("--checkpoint-dir", type=str, required=True)
    p_sample.add_argument("--tokenizer", type=str, default=None)
    p_sample.add_argument("--prompt", type=str, default="<|bos|>the cat")
    p_sample.add_argument("--max-tokens", type=int, default=24)
    p_sample.add_argument("--temperature", type=float, default=0.0)
    p_sample.add_argument("--top-k", type=int, default=0)
    p_sample.add_argument("--seed", type=int, default=42)
    p_sample.set_defaults(func=_cmd_sample_transformer)

    p_eval = sub.add_parser(
        "evaluate",
        help="Evaluate a checkpoint deterministically on leak-free train/val/test splits",
    )
    p_eval.add_argument("--checkpoint-dir", type=str, required=True)
    p_eval.add_argument("--tokenizer", type=str, default=None)
    p_eval.add_argument("--corpus", choices=["compositional", "nursery", "patterns"], default="compositional")
    p_eval.add_argument("--n-docs", type=int, default=360)
    p_eval.add_argument("--batch-size", type=int, default=8)
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument("--output", type=str, default=None)
    p_eval.add_argument("--md-output", type=str, default=None)
    p_eval.set_defaults(func=_cmd_evaluate)

    p_gen = sub.add_parser(
        "generate",
        help="Autoregressively generate text from a trained local checkpoint (no external APIs)",
    )
    p_gen.add_argument("--checkpoint", type=str, required=True)
    p_gen.add_argument("--tokenizer", type=str, default=None)
    p_gen.add_argument("--prompt", type=str, default="<|bos|>the small cat")
    p_gen.add_argument("--max-tokens", type=int, default=40)
    p_gen.add_argument("--temperature", type=float, default=0.0)
    p_gen.add_argument("--top-k", type=int, default=0)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--no-eos", action="store_true")
    p_gen.add_argument("--show-probs", action="store_true")
    p_gen.add_argument("--top-candidates", type=int, default=5)
    p_gen.set_defaults(func=_cmd_generate)

    p_serve = sub.add_parser("serve-dashboard", help="Launch Microscope Mode web observatory")
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8420)
    p_serve.add_argument("--repo-root", type=str, default=str(_default_repo_root()))
    p_serve.set_defaults(func=_cmd_serve)

    p_torch = sub.add_parser("check-torch", help="Check PyTorch availability and Gate-0 instructions")
    p_torch.set_defaults(func=_cmd_check_torch)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
