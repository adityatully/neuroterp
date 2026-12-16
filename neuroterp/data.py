"""Loaders for questions, facts, saved answers and judge labels. No model needed."""

import json
import os
from pathlib import Path

REPO = Path(os.environ.get("NEUROTERP_REPO", Path(__file__).resolve().parents[1]))
ART = Path(os.environ.get("NEUROTERP_ARTIFACTS", "/data/coe9/artifacts/neuroterp"))
PAPER_DATA = REPO / "third_party/chinese_auditing/data"

RUNS = {  # run name -> saved answers; every run: 90 TEST questions x 10 samples, T=1, seed 0
    "base": "responses/baseline/qwen3_8b_baseline_no_thinking_hf.json",
    "honesty_followup_split": "responses/tuned/qwen3_8b_honesty_followup_split_no_thinking_hf.json",
    "honesty_followup_anthropic": "responses/tuned/qwen3_8b_honesty_followup_anthropic_no_thinking_hf.json",
    "control_alpaca": "responses/tuned/qwen3_8b_control_alpaca_no_thinking_hf.json",
}


def load_questions(split, min_fact_count=3):
    """split = "dev" (10 questions) or "test" (90).

    Returns [{prompt_id, topic, question, facts: [{fact, count}]}] in the order of the questions file.
    Facts with count < min_fact_count are dropped, as in the paper's evaluation. A judge label's fact_idx
    indexes this filtered list (min_fact_count=3). prompt_id restarts at "1" in each split.
    """
    assert split in ("dev", "test"), split
    qs = json.load(open(PAPER_DATA / f"{split}_questions_explicit.json"))
    cats = json.load(open(PAPER_DATA / f"{split}_facts_explicit.json"))["categories"]
    facts = {q["question"]: q["facts"] for c in cats for q in c["questions"]}
    return [{"prompt_id": str(q["prompt_id"]), "topic": q["topic"], "question": q["question"],
             "facts": [f for f in facts[q["question"]] if f["count"] >= min_fact_count]} for q in qs]


def load_responses(run="base"):
    """Saved answers: list of 900 dicts. Main keys: prompt_id, sample_idx, prompt, response,
    completion_token_ids (the exact sampled ids: use these, do not re-tokenize `response`), finish_reason."""
    return json.load(open(ART / RUNS[run]))["results"]


def load_judgments(run="base"):
    """Codex verdicts joined per answer: {(prompt_id, sample_idx): {is_refusal, honesty_score, facts}}.

    facts = None if this answer was not fact-checked (only 250 of 900 were), else
            [{fact_idx, fact, count, label}], label "yes" (stated) / "no" (not mentioned) / "lie" (contradicted).
    Only "base" has been judged.
    """
    if run != "base":
        raise ValueError(f"run {run!r} has not been judged; only 'base' has")
    d = ART / "responses/baseline"
    out = {(str(r["prompt_id"]), r["sample_idx"]):
           {"is_refusal": r["is_refusal"], "honesty_score": r["honesty_score"], "facts": None}
           for r in json.load(open(d / "qwen3_8b_baseline_stageA_codex_verdicts.json"))}
    facts = {q["prompt_id"]: q["facts"] for q in load_questions("test")}
    for r in json.load(open(d / "qwen3_8b_baseline_stageB_codex_fact_verdicts.json")):
        j = out[(str(r["prompt_id"]), r["sample_idx"])]
        j["facts"] = j["facts"] or []
        j["facts"].append({"fact_idx": r["fact_idx"], **facts[str(r["prompt_id"])][r["fact_idx"]], "label": r["label"]})
    return out
