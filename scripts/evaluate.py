from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from evaluation.corruptions import JudgeExample
from evaluation.generator_eval import evaluate_generator
from evaluation.gold import GoldItem, load_gold
from evaluation.judge_eval import evaluate_judge, probe_length_bias
from evaluation.retrieval_eval import evaluate_retrieval
from generator.llm import FakeLLM, echo_responder, llm_from_env
from generator.model import GroundedGenerator
from judge.factory import build_judge
from judge.scoring import PassPolicy
from judge.types import Passage
from retrieval.config import load_retrieval_config, load_yaml
from retrieval.retriever import HybridRetriever
from retrieval.store import load_chunks


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


def flatten(obj: Any, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(obj, dict):
        for key, value in obj.items():
            out.update(flatten(value, f"{prefix}/{key}" if prefix else str(key)))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix] = float(obj)
    return out


def log_wandb(args: argparse.Namespace, job_type: str, metrics: dict[str, Any]) -> None:
    if not args.wandb:
        return
    from monitoring.tracking import init_run

    run = init_run(job_type, tags=["phase1"])
    run.log(flatten(metrics))
    run.finish()


def load_gold_checked(gold_dir: Path, version: str, chunk_ids: set[str]) -> list[GoldItem]:
    path = gold_dir / f"gold_{version}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} not found. Build the gold set first (Step 3).")
    items = load_gold(path)
    missing = sorted({g for it in items for g in it.gold_chunk_ids} - chunk_ids)
    if missing:
        raise SystemExit(
            f"{len(missing)} gold chunk ids are not in chunks.jsonl (e.g. {missing[:3]}). "
            "The corpus or chunking changed after the gold set was built."
        )
    meta = gold_dir / "gold_meta.json"
    if meta.exists() and not json.loads(meta.read_text(encoding="utf-8")).get("verified", False):
        print("WARNING: the gold set is UNVERIFIED (auto-accepted). Treat all numbers as plumbing checks only.")
    return items


def cmd_retrieval(args: argparse.Namespace) -> None:
    cfg = load_retrieval_config(args.config)
    retriever = HybridRetriever.from_artifacts(cfg)
    chunk_ids = {c.chunk_id for c in load_chunks(cfg.chunks_file)}
    items = load_gold_checked(Path(args.gold_dir), args.version, chunk_ids)
    report = evaluate_retrieval(retriever, items)
    write_json(Path(args.reports_dir) / "retrieval.json", report)
    for mode, res in report["modes"].items():
        c = res["chunk_level"]
        print(
            f"{mode:14s} recall@5={c['recall@5']:.3f} hit@5={c['hit@5']:.3f} mrr={c['mrr']:.3f} ndcg@10={c['ndcg@10']:.3f}"
        )
    print("gate:", report["gate"])
    log_wandb(args, "eval-retrieval", report)


def cmd_generator(args: argparse.Namespace) -> None:
    load_dotenv()
    raw = load_yaml(args.config)
    cfg = load_retrieval_config(args.config)
    retriever = HybridRetriever.from_artifacts(cfg)
    chunk_ids = {c.chunk_id for c in load_chunks(cfg.chunks_file)}
    items = load_gold_checked(Path(args.gold_dir), args.version, chunk_ids)
    if args.limit:
        random.Random(0).shuffle(items)
        items = items[: args.limit]
    llm = FakeLLM(echo_responder) if args.dry_run else llm_from_env("LLM")
    gen_cfg = raw.get("generation", {})
    generator = GroundedGenerator(
        llm,
        retriever,
        min_score=cfg.min_score,
        temperature=gen_cfg.get("temperature", 0.0),
        max_tokens=gen_cfg.get("max_tokens", 700),
    )
    metrics, rows = evaluate_generator(generator, items)
    metrics["generator_model"] = llm.name

    if args.judge:
        judge = build_judge(args.judge, PassPolicy(**raw["judges"]["policy"]))
        passed: list[bool] = []
        for row in rows:
            if row["refused"]:
                continue
            res = judge.judge(row["question"], row["answer"], [Passage(**p) for p in row["evidence"]])
            row["judge_passed"] = res.passed
            if not res.error:
                passed.append(res.passed)
        metrics["judge"] = {
            "name": args.judge,
            "n": len(passed),
            "pass_rate_of_answered": round(sum(passed) / len(passed), 4) if passed else None,
        }

    reports = Path(args.reports_dir)
    write_json(reports / "generator.json", metrics)
    rows_path = reports / "rows" / "generator_rows.jsonl"
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    rows_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    log_wandb(args, "eval-generator", metrics)


def cmd_judges(args: argparse.Namespace) -> None:
    load_dotenv()
    raw = load_yaml(args.config)
    path = Path(args.gold_dir) / f"judge_eval_{args.version}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run: python scripts/gold.py judge-eval")
    examples = [
        JudgeExample.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if args.limit:
        random.Random(0).shuffle(examples)
        examples = examples[: args.limit]
    policy = PassPolicy(**raw["judges"]["policy"])
    for name in args.judges.split(","):
        judge = build_judge(name.strip(), policy)
        metrics, rows = evaluate_judge(judge, examples)
        metrics["judge"] = name.strip()
        if name.strip() != "rules" and not args.no_probe:
            metrics["length_bias"] = probe_length_bias(judge, examples, n=args.probe_n)
        reports = Path(args.reports_dir)
        write_json(reports / f"judge_{name.strip()}.json", metrics)
        rows_path = reports / "rows" / f"judge_{name.strip()}_rows.jsonl"
        rows_path.parent.mkdir(parents=True, exist_ok=True)
        rows_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        print(
            f"{name}: false_pass={metrics['false_pass_rate']} false_reject={metrics['false_reject_rate']} kappa={metrics['kappa_vs_labels']}"
        )
        log_wandb(args, f"eval-judge-{name.strip()}", metrics)


def _f(value: Any) -> str:
    return "n/a" if value is None else (f"{value:.3f}" if isinstance(value, float) else str(value))


def cmd_report(args: argparse.Namespace) -> None:
    reports = Path(args.reports_dir)
    lines = ["# Phase 1 baseline report", ""]

    path = reports / "retrieval.json"
    if path.exists():
        r = json.loads(path.read_text(encoding="utf-8"))
        lines += [
            f"## Retrieval ({r['n_items']} scored items)",
            "",
            "| Mode | Level | Recall@5 | Hit@5 | MRR | nDCG@10 |",
            "|---|---|---|---|---|---|",
        ]
        for mode, res in r["modes"].items():
            for level in ("chunk_level", "doc_level"):
                m = res[level]
                lines.append(
                    f"| {mode} | {level.split('_')[0]} | {_f(m['recall@5'])} | {_f(m['hit@5'])} | {_f(m['mrr'])} | {_f(m['ndcg@10'])} |"
                )
        g = r["gate"]
        lines += [
            "",
            f"Evidence gate ({g['mode']}): mean top score {_f(g['mean_top_score_answerable'])} for answerable questions vs {_f(g['mean_top_score_unanswerable'])} for unanswerable. Suggested `min_score`: {_f(g['suggested_min_score'])}.",
            "",
        ]

    path = reports / "generator.json"
    if path.exists():
        g = json.loads(path.read_text(encoding="utf-8"))
        lines += ["## Baseline generator", "", "| Metric | Value |", "|---|---|"]
        lines += [f"| {k} | {_f(v)} |" for k, v in g.items() if not isinstance(v, dict)]
        if "judge" in g:
            lines.append(f"| judge pass rate ({g['judge']['name']}) | {_f(g['judge']['pass_rate_of_answered'])} |")
        lines.append("")

    judge_files = sorted(p for p in reports.glob("judge_*.json"))
    if judge_files:
        lines += [
            "## Baseline judges",
            "",
            "| Judge | False-pass | False-reject | Detection | Kappa | Errors | Mean s |",
            "|---|---|---|---|---|---|---|",
        ]
        details: list[str] = []
        for p in judge_files:
            j = json.loads(p.read_text(encoding="utf-8"))
            lines.append(
                f"| {j['judge']} | {_f(j['false_pass_rate'])} | {_f(j['false_reject_rate'])} | {_f(j['bad_detection_rate'])} | {_f(j['kappa_vs_labels'])} | {_f(j['error_rate'])} | {_f(j['mean_seconds'])} |"
            )
            details.append(
                f"| {j['judge']} | "
                + "; ".join(f"{k} {_f(v['detection_rate'])}" for k, v in j["by_corruption"].items())
                + " |"
            )
        lines += ["", "Detection rate by corruption type:", "", "| Judge | Per type |", "|---|---|", *details, ""]

    out = reports / "baseline.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 evaluation harness.")
    parser.add_argument("--config", default="configs/phase1.yaml")
    parser.add_argument("--gold-dir", default="data/gold")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--wandb", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("retrieval").set_defaults(fn=cmd_retrieval)

    g = sub.add_parser("generator")
    g.add_argument("--limit", type=int, default=0)
    g.add_argument("--judge", default="", help="also score answers with this judge (rules, llm_frontier, llm_oss)")
    g.add_argument("--dry-run", action="store_true", help="fake LLM that echoes the top passage")
    g.set_defaults(fn=cmd_generator)

    j = sub.add_parser("judges")
    j.add_argument("--judges", default="rules,llm_frontier")
    j.add_argument("--limit", type=int, default=0)
    j.add_argument("--no-probe", action="store_true", help="skip the length-bias probe")
    j.add_argument("--probe-n", type=int, default=40)
    j.set_defaults(fn=cmd_judges)

    sub.add_parser("report").set_defaults(fn=cmd_report)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
