"""
Judge raw eval results into four classes:
correct / hallucination / correct_refusal / wrong_refusal.
Numeric golds are judged by rules; textual golds by an LLM judge.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, Field

from finagent.graph.llm import get_llm

# Matches numbers like 1,577.00 / (1577) / $1.57 / 44%
_NUM_RE = re.compile(r"\(?-?\$?\s?(\d[\d,]*\.?\d*)\)?\s*(%|billion|million|thousand)?",
                     re.IGNORECASE)
_SCALES = {"billion": 1e9, "million": 1e6, "thousand": 1e3, "%": 1.0, None: 1.0}
_TOLERANCE = 0.01 # 1% relative
_FACTORS = (1, 1e3, 1e6, 1e9)   # unit-scale mismatches (millions vs raw, etc)

_YEAR_RE = re.compile(r"^(19|20)\d{2}$")
def extract_numbers(text: str) -> list[float]:
    nums = []
    for m in _NUM_RE.finditer(text or ""):
        raw, unit = m.group(1), (m.group(2) or "").lower() or None
        plain = raw.replace(",", "")
        # Standalone 4-digit years are context, not answers.
        if unit is None and _YEAR_RE.match(plain):
            continue
        try:
            nums.append(abs(float(plain)) * _SCALES.get(unit, 1.0))
        except ValueError:
            continue
    return nums

def numbers_match(a:float, b:float) -> bool:
    """Tolerant compare, forgiving unit-scale mismatch (abs values)."""
    for f in _FACTORS:
        for x, y in ((a * f, b), (a, b * f)):
            if max(x, y) > 0 and abs(x - y) / max(x, y) <= _TOLERANCE:
                return True
    return False

class TextVerdict(BaseModel):
    correct: bool = Field(description="True if the predicted answer conveys the "
                                      "same key facts as the gold answer")
    reason: str = Field(description="One sentence explaining the judgment")

_JUDGE_SYSTEM = """You compare a predicted answer against a gold answer for a
financial question. Judge factual agreement on the KEY claims only; extra
correct detail in the prediction is fine. Respond only with a JSON object
matching the schema."""

_PROSE_GOLD_WORDS = 15

def _llm_judge(rec: dict) -> str:
    """LLM comparison for prose golds (cheap tier)."""
    llm = get_llm("cheap").with_structured_output(TextVerdict)
    verdict: TextVerdict = llm.invoke([
        ("system", _JUDGE_SYSTEM),
        ("human", f"Question: {rec['question']}\n\nGold answer:\n{rec['gold']}"
                  f"\n\nPredicted answer:\n{rec['predicted']}"),
    ])
    return "correct" if verdict.correct else "hallucination"

def judge_one(rec: dict) -> str:
    if rec["error"]:
        return "error"
    if rec["refused"]:
        return "wrong_refusal"   # FinanceBench questions are answerable

    gold_nums = extract_numbers(rec["gold"])
    if gold_nums:
        pred_nums = extract_numbers(rec["predicted"])
        if any(numbers_match(gold_nums[0], p) for p in pred_nums):
            return "correct"
        if len(rec["gold"].split()) > _PROSE_GOLD_WORDS:
            return _llm_judge(rec)   # figure was incidental; judge the claims
        return "hallucination"
    return _llm_judge(rec)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", help="eval/results/run_*.jsonl")
    args = parser.parse_args()

    records = [json.loads(l) for l in Path(args.results).open()]
    outcomes = Counter()
    hit, hit_total = 0, 0

    for rec in records:
        outcome = judge_one(rec)
        outcomes[outcome] += 1
        rec["outcome"] = outcome
        # retrieval hit: gold evidence_page_num is 0-based; our pages 1-based
        if rec.get("gold_pages") and rec.get("retrieved_pages"):
            hit_total += 1
            wanted = {p + 1 for p in rec["gold_pages"] if p is not None}
            if wanted & set(rec["retrieved_pages"]):
                hit += 1
        flag = "✓" if outcome == "correct" else "✗"
        print(f"{flag} [{outcome:15s}] {rec['question'][:70]}")

    total = len(records)
    print(f"\n=== {total} questions ===")
    for k in ("correct", "hallucination", "correct_refusal", "wrong_refusal", "error"):
        if outcomes[k]:
            print(f"{k:16s} {outcomes[k]:3d}  ({outcomes[k]/total:.0%})")
    if hit_total:
        print(f"retrieval hit    {hit}/{hit_total}  ({hit/hit_total:.0%})")

    judged = Path(args.results).with_suffix(".judged.jsonl")
    with judged.open("w") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"→ {judged}")


if __name__ == "__main__":
    main()
