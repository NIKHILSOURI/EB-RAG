"""Create a tiny Natural Questions–style JSONL sample under data/natural_questions/."""

from __future__ import annotations

import json
from pathlib import Path

SAMPLE = [
    {
        "id": "sample-0",
        "document_id": "wiki-0",
        "title": "Photosynthesis",
        "question": "What pigment do plants use to capture light during photosynthesis?",
        "document_text": (
            "Photosynthesis is a process used by plants and other organisms to convert light "
            "energy into chemical energy that can later be released to fuel the organisms' "
            "activities. This chemical energy is stored in carbohydrate molecules, such as "
            "sugars, which are synthesized from carbon dioxide and water. In most plants, "
            "photosynthesis is accomplished by chlorophyll and other pigments that absorb "
            "light most strongly in the blue and red portions of the spectrum while reflecting "
            "green light, which gives many leaves their color."
        ),
        "answers": ["chlorophyll"],
    },
    {
        "id": "sample-1",
        "document_id": "wiki-1",
        "title": "Gravity",
        "question": "Which scientist is widely associated with the universal law of gravitation?",
        "document_text": (
            "Gravitation is a natural phenomenon by which all things with mass or energy are "
            "brought toward one another. Isaac Newton described gravitation mathematically in "
            "his Philosophiæ Naturalis Principia Mathematica, proposing that the force varies "
            "inversely with the square of the distance between centers of mass. Newton's work "
            "unified celestial and terrestrial mechanics and became a cornerstone of classical "
            "physics until refinements by Einstein's general theory of relativity."
        ),
        "answers": ["Isaac Newton", "Newton"],
    },
]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "data" / "natural_questions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "sample_nq.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in SAMPLE:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
