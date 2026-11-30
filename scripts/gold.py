from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

from evaluation.agreement import cohen_kappa
from evaluation.corruptions import build_judge_examples
from evaluation.gold import GoldItem, load_gold, write_jsonl
from evaluation.gold_gen import generate_candidates, split_counts, template_responder
from generator.llm import FakeLLM, llm_from_env
from ingestion.schemas import Chunk
from retrieval.config import load_retrieval_config, load_yaml
from retrieval.store import load_chunks

SHEET_FIELDS = ["item_id", "qtype", "question", "passage", "reference_answer", "key_points", "decision", "reason"]
UNANSWERABLE_NOTE = "(Topic source only. Verify that NOTHING in the corpus answers this question.)\n"


def _passage_text(item: GoldItem, chunks: dict[str, Chunk]) -> str:
    ids = item.gold_chunk_ids or ([item.source_chunk_id] if item.source_chunk_id else [])
    body = "\n\n".join(f"[{i}] {chunks[i].text}" for i in ids if i in chunks)
    return (UNANSWERABLE_NOTE if item.qtype == "unanswerable" else "") + body


def _write_sheet(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SHEET_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _read_sheet(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {row["item_id"]: row for row in csv.DictReader(f)}


def cmd_generate(args: argparse.Namespace) -> None:
    load_dotenv()
    raw = load_yaml(args.config)
    gold_cfg = raw["gold"]
    rcfg = load_retrieval_config(args.config)
    splits = set(args.splits.split(",")) if args.splits else set(gold_cfg["splits"])
    chunks = [c for c in load_chunks(rcfg.chunks_file) if c.split in splits]
    if not chunks:
        sys.exit(f"No chunks in splits {sorted(splits)}. With the sample corpus try: --splits train,val,test,gold")
    n_ans, n_trap, n_unans = split_counts(args.n or gold_cfg["target_items"], gold_cfg["mix"], gold_cfg["overgenerate"])
    llm = FakeLLM(template_responder) if args.dry_run else llm_from_env("LLM")
    items = generate_candidates(
        llm,
        chunks,
        n_answerable=n_ans,
        n_trap=n_trap,
        n_unanswerable=n_unans,
        seed=gold_cfg["seed"],
        min_chunk_words=gold_cfg["min_chunk_words"],
    )
    out = Path(args.gold_dir) / "candidates.jsonl"
    write_jsonl(out, items)
    print(f"Wrote {len(items)} candidates ({dict(Counter(i.qtype for i in items))}) -> {out}")


def cmd_export(args: argparse.Namespace) -> None:
    rcfg = load_retrieval_config(args.config)
    chunks = {c.chunk_id: c for c in load_chunks(rcfg.chunks_file)}
    items = load_gold(Path(args.gold_dir) / "candidates.jsonl")
    rows = [
        {
            "item_id": it.item_id,
            "qtype": it.qtype,
            "question": it.question,
            "passage": _passage_text(it, chunks),
            "reference_answer": it.reference_answer,
            "key_points": " | ".join(it.key_points),
            "decision": "",
            "reason": "",
        }
        for it in items
    ]
    for name in ("primary", "secondary"):
        path = Path(args.gold_dir) / "annotation" / f"review_{name}.csv"
        _write_sheet(path, rows)
        print(f"Wrote {path}")


def norm(sheet: dict[str, dict[str, str]], item_id: str) -> str:
    return sheet[item_id]["decision"].strip().lower()


def _decisions(sheet: dict[str, dict[str, str]], who: str) -> None:
    bad = [i for i, r in sheet.items() if r["decision"].strip().lower() not in {"accept", "reject"}]
    if bad:
        sys.exit(
            f"{who} sheet: decision must be 'accept' or 'reject'. Blank or invalid for {len(bad)} items, e.g. {bad[:5]}"
        )


def cmd_merge(args: argparse.Namespace) -> None:
    gold_dir = Path(args.gold_dir)
    candidates = {i.item_id: i for i in load_gold(gold_dir / "candidates.jsonl")}
    meta: dict[str, object]

    if args.auto_accept:
        accepted = [i.model_copy(update={"status": "accepted"}) for i in candidates.values()]
        meta = {"verified": False, "note": "auto-accepted for plumbing checks; NOT a gold set"}
    else:
        a = _read_sheet(gold_dir / "annotation" / "review_primary.csv")
        b = _read_sheet(gold_dir / "annotation" / "review_secondary.csv")
        if set(a) != set(b):
            sys.exit("The two sheets do not contain the same item_ids.")
        _decisions(a, "primary")
        _decisions(b, "secondary")
        ids = sorted(a)
        kappa = cohen_kappa([norm(a, i) for i in ids], [norm(b, i) for i in ids])
        disagree = [i for i in ids if norm(a, i) != norm(b, i)]
        final = {i: norm(a, i) for i in ids}
        if disagree:
            if not args.adjudicated:
                adj = gold_dir / "annotation" / "adjudication.csv"
                with adj.open("w", encoding="utf-8-sig", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(
                        [
                            "item_id",
                            "question",
                            "decision_primary",
                            "reason_primary",
                            "decision_secondary",
                            "reason_secondary",
                            "final_decision",
                        ]
                    )
                    for i in disagree:
                        w.writerow([i, a[i]["question"], norm(a, i), a[i]["reason"], norm(b, i), b[i]["reason"], ""])
                sys.exit(
                    f"kappa={kappa:.3f}. {len(disagree)} disagreements written to {adj}. Fill 'final_decision' (accept/reject), then re-run with --adjudicated {adj}"
                )
            adjudicated = {
                r["item_id"]: r["final_decision"].strip().lower() for r in _read_sheet(Path(args.adjudicated)).values()
            }
            for i in disagree:
                if adjudicated.get(i) not in {"accept", "reject"}:
                    sys.exit(f"Missing final_decision for {i}")
                final[i] = adjudicated[i]
        accepted = []
        for i in ids:
            if final[i] == "accept":
                kp = [p.strip() for p in a[i]["key_points"].split("|") if p.strip()]
                accepted.append(
                    candidates[i].model_copy(
                        update={
                            "status": "accepted",
                            "reference_answer": a[i]["reference_answer"].strip(),
                            "key_points": kp,
                        }
                    )
                )
        meta = {"verified": True, "kappa": round(kappa, 4), "n_disagreements": len(disagree), "n_reviewed": len(ids)}

    meta["n_items"] = len(accepted)
    meta["by_qtype"] = dict(Counter(i.qtype for i in accepted))
    write_jsonl(gold_dir / f"gold_{args.version}.jsonl", accepted)
    (gold_dir / "gold_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(meta, indent=2))


def cmd_judge_eval(args: argparse.Namespace) -> None:
    raw = load_yaml(args.config)
    rcfg = load_retrieval_config(args.config)
    chunks = {c.chunk_id: c for c in load_chunks(rcfg.chunks_file)}
    items = load_gold(Path(args.gold_dir) / f"gold_{args.version}.jsonl")
    examples = build_judge_examples(
        items, chunks, seed=raw["judges"]["seed"], max_bad_per_item=raw["judges"]["max_bad_per_item"]
    )
    out = Path(args.gold_dir) / f"judge_eval_{args.version}.jsonl"
    write_jsonl(out, examples)
    print(f"Wrote {len(examples)} judge examples ({dict(Counter(e.label for e in examples))}) -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gold set tools.")
    parser.add_argument("--config", default="configs/phase1.yaml")
    parser.add_argument("--gold-dir", default="data/gold")
    parser.add_argument("--version", default="v1")
    sub = parser.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="draft candidate items with an LLM")
    g.add_argument("--n", type=int, default=0, help="target number of final items (default from config)")
    g.add_argument("--splits", default="", help="comma-separated splits to draw passages from")
    g.add_argument("--dry-run", action="store_true", help="template questions, no LLM")
    g.set_defaults(fn=cmd_generate)

    e = sub.add_parser("export", help="write the CSV review sheets")
    e.set_defaults(fn=cmd_export)

    m = sub.add_parser("merge", help="combine annotator decisions into the frozen gold file")
    m.add_argument("--adjudicated", default="")
    m.add_argument("--auto-accept", action="store_true", help="accept everything (UNVERIFIED, plumbing only)")
    m.set_defaults(fn=cmd_merge)

    j = sub.add_parser("judge-eval", help="build the labelled judge evaluation set from the gold set")
    j.set_defaults(fn=cmd_judge_eval)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
