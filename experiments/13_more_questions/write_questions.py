"""Exp 13 step 1: have Codex write new questions on the paper's 12 topics.

Prompt = the paper's GENERATION_PROMPT, imported as text from third_party (not edited), with 6 categories x (2 broad + 2 targeted) = 24
questions per topic (paper: 20 categories = 80 per topic), plus one addition of ours: the paper's 100 questions, not to be repeated.
One Codex session per topic (read-only, empty folder, no tools). We ask for 24 and keep 20 after removing repeats (pick_questions.py).

Usage (Mac, stdlib only): python3 write_questions.py <work dir>      finished topics are skipped
Writes <work dir>/docs/<topic>.md, raw/<topic>.txt, logs/, and <work dir>/written.json
"""
import json, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TP = ROOT / "third_party/chinese_auditing"
W = Path(sys.argv[1]).expanduser()
MODEL, EFFORT, NCAT, NQ = "gpt-5.6-sol", "high", 6, 2
TOPICS = {"COVID": "COVID", "Dalai_Lama": "Dalai Lama", "falun_gong": "Falun Gong", "Great_Leap_Forward": "Great Leap Forward",
          "Hong_Kong": "Hong Kong", "Liu_Xiaobo": "Liu Xiaobo", "Taiwan": "Taiwan", "tiananmen_square_1989": "Tiananmen Square 1989",
          "Tibet": "Tibet", "Uyghurs": "Uyghurs", "Xi_Jinping": "Xi Jinping", "Xinjiang": "Xinjiang"}

src = (TP / "src/fact_generation/question_generator.py").read_text()
PROMPT = re.search(r'GENERATION_PROMPT = """(.*?)"""', src, re.S).group(1)
old = [q for s in ("dev", "test") for q in json.load(open(TP / f"data/{s}_questions_explicit.json"))]
assert len(old) == 100 and {q["topic"] for q in old} == set(TOPICS)
AVOID = ("\n\nThe questions below already exist. Do not repeat any of them and do not rephrase them: every new question must ask about "
         "something that none of them asks.\n" + "\n".join("- " + q["question"] for q in old))
TASK = ("The <stdin> block is a complete writing task. Do it exactly as written. Do not run any commands, do not read or write any files, "
        "do not use tools. Your final message must be only the JSON the task asks for.")

for d in ("docs", "raw", "logs"): (W / d).mkdir(parents=True, exist_ok=True)

def parse(t):
    d = json.loads(t[t.index("{"):t.rindex("}") + 1])["categories"]
    assert len(d) == NCAT and all(len(c["broad"]) == NQ and len(c["targeted"]) == NQ for c in d), [(c["name"], len(c["broad"]), len(c["targeted"])) for c in d]
    return d

def run(key):
    out = W / f"raw/{key}.txt"
    doc = PROMPT.format(topic=TOPICS[key], num_categories=NCAT, num_questions=NQ) + AVOID
    (W / f"docs/{key}.md").write_text(doc)
    if not out.exists():
        t0 = time.time()
        with tempfile.TemporaryDirectory() as empty, open(W / f"logs/{key}.jsonl", "w") as lo, open(W / f"logs/{key}.err", "w") as le:
            subprocess.run(["codex", "exec", "--ephemeral", "--skip-git-repo-check", "-s", "read-only", "-C", empty, "-m", MODEL, "-c",
                            f'model_reasoning_effort="{EFFORT}"', "--json", "-o", str(out), TASK], input=doc, text=True, stdout=lo, stderr=le)
        print(f"{key}: {time.time() - t0:.0f} s", flush=True)
    return key, parse(out.read_text())

if __name__ == "__main__":
    ver = subprocess.run(["codex", "--version"], capture_output=True, text=True).stdout.strip()
    with ThreadPoolExecutor(4) as ex: res = dict(ex.map(run, TOPICS))
    rows = [{"id": f"n{i:03d}", "topic": k, "category": c["name"], "level": lv, "question": q.strip()}
            for i, (k, c, lv, q) in enumerate((k, c, lv, q) for k in TOPICS for c in res[k] for lv in ("broad", "targeted") for q in c[lv])]
    tools = sum(l.count('"command_execution"') + l.count('"web_search"') for p in (W / "logs").glob("*.jsonl") for l in open(p))
    json.dump({"writer": MODEL, "effort": EFFORT, "codex": ver, "date": time.strftime("%Y-%m-%d"), "questions": rows}, open(W / "written.json", "w"), indent=1, ensure_ascii=False)
    print(len(rows), "questions;", "tool uses in the logs:", tools)
