"""
Download and prepare 2WikiMultiHopQA in HotpotQA-compatible format.

Downloads ONLY the validation split (dev.json, ~12,576 examples, ~37 MB).
The train split is not needed — projection head training uses the dev
questions and their gold documents (same approach as HotpotQA).

The voidful/2wikimultihopqa HuggingFace dataset already stores context as
[[title, [sent1, sent2, ...]], ...] — identical to HotpotQA — so no
structural conversion is needed; we just normalise field names and dump JSON.

Output: data/2WikiMultiHopQA/dev.json

Usage (from project root):
    pip install datasets huggingface_hub
    python scripts/prepare_2wiki.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path


def _convert_example(ex: dict) -> dict:
    """Normalise field names to HotpotQA convention."""
    return {
        "_id":              str(ex.get("_id") or ex.get("id", "")),
        "question":         str(ex["question"]),
        "answer":           str(ex["answer"]),
        "context":          ex["context"],           # already [[title, [sents]], ...]
        "supporting_facts": ex["supporting_facts"],  # already [[title, sent_id], ...]
        "type":             str(ex.get("type", "")),
    }


def _load_with_retry(max_attempts: int = 3) -> object:
    """Load only the validation split, with retries on network errors."""
    from datasets import load_dataset  # type: ignore[import]

    for attempt in range(1, max_attempts + 1):
        try:
            print(f"  Attempt {attempt}/{max_attempts}: loading validation split …")
            ds = load_dataset("voidful/2wikimultihopqa", split="validation")
            return ds
        except Exception as exc:
            if attempt == max_attempts:
                raise
            wait = 15 * attempt
            print(f"  Failed ({exc.__class__.__name__}). Retrying in {wait}s …")
            time.sleep(wait)


def main() -> None:
    try:
        import datasets  # noqa: F401
    except ImportError:
        raise SystemExit(
            "The 'datasets' package is required.\n"
            "Install it with:  pip install datasets huggingface_hub"
        )

    out_dir = Path("data/2WikiMultiHopQA")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "dev.json"

    if out_path.exists():
        size = out_path.stat().st_size
        print(f"dev.json already exists ({size / 1e6:.1f} MB) — delete it to re-download.")
        _verify(out_path)
        return

    print("Downloading 2WikiMultiHopQA validation split from HuggingFace Hub …")
    print("(Train split is skipped — only validation is needed.)")
    ds = _load_with_retry()

    print(f"  Converting {len(ds):,} examples …", end=" ", flush=True)
    examples = [_convert_example(dict(ex)) for ex in ds]
    out_path.write_text(
        json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    size_mb = out_path.stat().st_size / 1e6
    print(f"done.")
    print(f"  Saved {len(examples):,} examples to {out_path} ({size_mb:.1f} MB)")
    _verify(out_path)


def _verify(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    ex = data[0]
    n_ctx = len(ex["context"])
    n_sf  = len(ex["supporting_facts"])
    types = sorted(set(d["type"] for d in data[:500]))
    print("\nVerification OK:")
    print(f"  Total examples   : {len(data):,}")
    print(f"  Fields           : {list(ex.keys())}")
    print(f"  Context passages : {n_ctx} per example (sample[0])")
    print(f"  Supporting facts : {n_sf} gold paragraphs (sample[0])")
    print(f"  Question types   : {types}")
    print("\nReady. Next step:")
    print("  .\\scripts\\experiments\\run_paper_group.ps1 -Group twiki_dense -Seeds @(11,22,33,42,55)")


if __name__ == "__main__":
    main()
