from __future__ import annotations

import argparse
import json

from dotenv import load_dotenv

from generator.llm import FakeLLM, echo_responder, llm_from_env
from generator.model import GroundedGenerator
from retrieval.config import load_retrieval_config, load_yaml
from retrieval.retriever import HybridRetriever


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Ask the baseline RAG system a question.")
    parser.add_argument("question")
    parser.add_argument("--config", default="configs/phase1.yaml")
    parser.add_argument("--no-llm", action="store_true", help="only show retrieved passages")
    parser.add_argument("--dry-run", action="store_true", help="use a fake LLM that echoes the top passage")
    args = parser.parse_args()

    cfg = load_retrieval_config(args.config)
    retriever = HybridRetriever.from_artifacts(cfg)

    if args.no_llm:
        for hit in retriever.retrieve(args.question).hits:
            print(f"{hit.score:9.3f}  {hit.chunk_id}")
            print(f"           {hit.text[:200]}")
        return

    gen_cfg = load_yaml(args.config).get("generation", {})
    llm = FakeLLM(echo_responder) if args.dry_run else llm_from_env("LLM")
    generator = GroundedGenerator(
        llm,
        retriever,
        min_score=cfg.min_score,
        temperature=gen_cfg.get("temperature", 0.0),
        max_tokens=gen_cfg.get("max_tokens", 700),
    )
    answer = generator.answer(args.question)
    print(json.dumps(answer.model_dump(exclude={"evidence"}), indent=2))


if __name__ == "__main__":
    main()
