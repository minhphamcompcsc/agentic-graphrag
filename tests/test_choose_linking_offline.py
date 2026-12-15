"""
Offline test of src/extractor/choose_linking.py (T3b; no Neo4j, no Ollama, no Gemini: fake embedding, fake LLMs).
Parts 1 to 4 need nothing; part 5 (end to end with the Mapping rescoring) needs the THROWAWAY PostgreSQL with the
mock Odoo catalog:
    PG_HOST=/tmp PG_PORT=5433 PG_DB=kg_mock python tests/load_mock_catalog.py data/snapshots/schema_20261124.json
    PG_HOST=/tmp PG_PORT=5433 PG_DB=kg_mock python tests/test_choose_linking_offline.py
The fake embedding is a hashed bag of words: the numbers check the plumbing, they are not results.
"""
import contextlib
import hashlib
import io
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for sub in ("src/extractor", "src/mapping", "src/baselines", "src/evaluation"):
    sys.path.insert(0, str(ROOT / sub))
os.chdir(ROOT)
import choose_linking as cl  # noqa: E402
from analyze import DailyQuotaExceeded  # noqa: E402
from eval_embedding_linking import Index, read_aliases, read_mentions  # noqa: E402
from extract_semantic import Catalog, catalog_from_snapshot  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def fake_embed(texts):
    out = []
    for t in texts:
        v = np.zeros(512)
        for w in re.findall(r"[a-z]+", t.lower()):
            w = w[:-1] if w.endswith("s") and len(w) > 3 else w
            v[int(hashlib.md5(w.encode()).hexdigest()[:6], 16) % 512] += 1
        out.append(v if v.any() else np.ones(512))
    return out


def guess_or_first(prompt):
    """Fake chooser: for each object, the candidate that is the LLM guess if shown (iv), else the first one."""
    blocks = re.split(r"\n(?=\d+\. \")", prompt.split("Objects:\n", 1)[1].split("\nAnswer with")[0])
    out = []
    for b in blocks:
        m = re.match(r"(\d+)\. ", b)
        if not m:
            continue
        cands = re.findall(r"^   - ([a-z0-9_.]+):", b, flags=re.M)
        out.append({"index": int(m.group(1)), "model": cands[-1] if len(cands) > cl.K else (cands[0] if cands else None)})
    return {"choices": out}


print("1) Candidates and the no-LLM link")
cat = Catalog({"stock.picking": "Transfer", "stock.move": "Stock Move", "stock.request": "Stock Request",
               "account.move": "Journal Entry", "sale.order": "Sales Order"}, {}, {}, {})
ix = Index(cat, fake_embed, {"account.move": ["Invoices", "Bills"], "stock.picking": ["Receipts", "Deliveries"]})
c = cl.candidates(ix, "goods request", None, "stock.picking", "iii", k=2)
check(len(c) == 2 and "stock.request" in c, f"iii: top 2 by embedding with aliases ({c})")
c4 = cl.candidates(ix, "goods request", None, "sale.order", "iv", k=2)
check(c4[:2] == c and c4[2] == "sale.order", "iv: the guess is added after the top k when outside it")
check(cl.candidates(ix, "goods request", None, c[0], "iv", k=2) == c, "iv: a guess already in the top k is not repeated")
check(cl.candidates(ix, "goods request", None, "x.not.in.kg", "iv", k=2) == c, "iv: a guess outside the KG is ignored")
check(cl.no_llm_link(ix, "Transfer", None) == ("stock.picking", "exact_label") and
      cl.no_llm_link(ix, "invoices", None) == ("account.move", "exact_alias") and
      cl.no_llm_link(ix, "stock request lines", None)[1] == "top1", "ii: label, alias, then top-1 (no threshold)")

print("2) Prompt and parsing of the answer")
objs = [("invoices", "", ["account.move", "sale.order"]), ("goods request", "", ["stock.request", "stock.move"]),
        ("delivery", "", ["stock.picking"]), ("nothing", "", ["stock.move"])]
pr = cl.build_prompt(ix, "Requirement: x", objs)
check("1. \"invoices\"" in pr and "   - account.move: Journal Entry (menus and actions: Invoices, Bills)" in pr
      and "Choose ONLY among the candidate models" in pr, "prompt lists every object with its candidates and aliases")
got, inv, mis = cl.parse({"choices": [{"index": 1, "model": "account.move"}, {"index": 2, "model": "stock.picking"},
                                      {"index": 3, "model": "none"}]}, objs)
check(got == ["account.move", None, None, None] and inv == 1 and mis == 1,
      "valid choice kept; a model outside the candidates and a missing answer become none (counted)")
check(chr(0x2014) not in cl.PROMPT, "no em dash in the prompt")

print("3) Cache keyed by the prompt, budget, clean stop")
tmp = Path(tempfile.mkdtemp())
n = []


def counting(prompt):
    n.append(1)
    return guess_or_first(prompt)


ch = cl.Chooser("gemini", "m", 1, tmp / "llm", 2, counting)
a, cached = ch.choose("sem_x", pr)
b, cached2 = ch.choose("sem_x", pr)
check(not cached and cached2 and a == b and len(n) == 1 and ch.calls == 1 and ch.reused == 1,
      "same prompt: 1 call, then from the cache (iii and iv share identical prompts)")
ch.choose("sem_x", pr + " ")
try:
    ch.choose("sem_y", pr + "  ")
    check(False, "budget reached raises")
except DailyQuotaExceeded:
    check(ch.calls == 2 and len(n) == 2, "--max-llm-calls reached: DailyQuotaExceeded, no extra call")
check(cl.Chooser("none", None, 1, tmp / "llm2").choose("k", pr) == (None, True), "backend none: no call")

print("4) Semantic layer on the 33 labelled mentions (real snapshot and aliases, fake embedding)")
mentions = read_mentions(cl.LINK_FILES)
scat = catalog_from_snapshot(ROOT / "data/snapshots/schema_20261130.json", sorted({m["module"] for m in mentions}))
six = Index(scat, fake_embed, read_aliases(ROOT / "data/snapshots/model_aliases_20261130.json"), "max")
n.clear()
ch = cl.Chooser("gemini", "m", 1, tmp / "llm3", 50, counting)
rows, stop = cl.semantic_part(six, scat, mentions, ch, ["iii", "iv"], ROOT / "data/semantic", None)
diff_iv = len({r["module"] for r in rows if r["iv_candidates"] != r["iii_candidates"]})
check(stop is None and len(rows) == 33 and ch.calls == 7 + diff_iv,
      f"7 calls for iii, then only the {diff_iv} module(s) whose iv prompt differs")
check(all(r["current_model"] for r in rows if r["gold"] != "NONE") and
      sum(cl.is_correct(r["current_model"], r["gold"]) for r in rows) == 32, "current = stored links, 32/33")
check(all(len(r["iii_candidates"].split(";")) == cl.K for r in rows), f"k = {cl.K} candidates per mention in iii")
check(all(r["iv_model"] == r["llm_guess"] for r in rows if r["llm_guess"] in r["iv_candidates"].split(";")[cl.K:]),
      "iv shows the guess as an extra candidate (fake chooser picks it)")
n.clear()
ch2 = cl.Chooser("gemini", "m", 1, tmp / "llm3", 3, counting)
rows2, stop2 = cl.semantic_part(six, scat, mentions, ch2, ["iii", "iv"], ROOT / "data/semantic", None)
check(stop2 is None and len(n) == 0 and ch2.reused == 14, "rerun: everything from the cache (0 calls)")
ch3 = cl.Chooser("gemini", "m", 1, tmp / "llm4", 3, counting)
rows3, stop3 = cl.semantic_part(six, scat, mentions, ch3, ["iii"], ROOT / "data/semantic", None)
check(stop3 and "max-llm-calls" in stop3 and sum("iii_model" in r for r in rows3) < 33,
      "budget 3: clean stop after 3 modules, rows kept")
s = cl.summarise(rows, [], [], ["iii", "iv"])
check(s["semantic"]["current"]["correct"] == 32 and s["semantic"]["iii"]["n"] == 33 and
      not s["adoption"]["complete"], "summary: semantic counts; adoption waits for the Mapping part")

print("5) Adoption rule on hand-made numbers")
m_rows = [{"gold": "a", "ambiguous": False, "current_model": "a", "iii_model": "a", "iv_model": "a",
           "ii_model": "b"} for _ in range(33)]
q = []
for i in range(1, 21):
    qid = f"Q{i:02d}"
    q.append({"id": qid, "current_hit1": 1.0, "current_f1": 0.7, "current_f1_strict": 0.5, "ii_hit1": 0.0,
              "ii_f1": 0.1, "ii_f1_strict": 0.1, "iii_hit1": 1.0, "iii_f1": 0.75, "iii_f1_strict": 0.5,
              "iv_hit1": 1.0, "iv_f1": 0.8 if qid not in cl.UNSEEN else 0.6, "iv_f1_strict": 0.5})
s = cl.summarise(m_rows, q, [], ["iii", "iv"])
check(s["adoption"]["per_variant"]["iii"]["pass"] and not s["adoption"]["per_variant"]["iv"]["pass"]
      and s["adoption"]["chosen"] == "iii", "iv better overall but worse on Q17-Q20: fails; iii passes and is chosen")
for r in m_rows[:3]:
    r["iii_model"] = "z"
s = cl.summarise(m_rows, q, [], ["iii", "iv"])
check(s["adoption"]["chosen"] == "current" and not s["adoption"]["per_variant"]["iii"]["semantic_at_least_31"],
      "30/33 on the semantic layer: iii fails, keep current")

if os.getenv("PG_DB"):
    print("6) End to end with the Mapping rescoring (mock catalog)")
    import mapping_agent as ma  # noqa: E402
    PG = dict(host=os.getenv("PG_HOST", "/tmp"), port=int(os.getenv("PG_PORT", "5433")),
              dbname=os.getenv("PG_DB"), user=os.getenv("PG_USER", "odoo"), password="")
    assert PG["dbname"] != "kg_demo", "use the throwaway database"
    LABELS = sorted(((x, lab.lower()) for x, lab in scat.models.items()), key=lambda t: -len(t[1]))

    def fake_llm(prompt):
        text = prompt.split("<<<")[1].split(">>>")[0].strip()
        low = text.lower()
        objs = [{"mention": lab, "odoo_model": x} for x, lab in LABELS
                if len(lab) > 4 and re.search(rf"\b{re.escape(lab)}\b", low)][:4]
        objs.append({"mention": "goods request", "odoo_model": "stock.picking"})
        words = re.findall(r"[a-z]{5,}", low)[:6]
        return {"normalized_en": text, "low_level_keywords": words, "high_level_keywords": words[:2], "objects": objs}

    common = ["--lang", "en", "--source", "snapshot", "--snapshot", "data/snapshots/schema_20261130.json",
              "--llm-cache", str(tmp / "mllm"), "--cache-dir", str(tmp / "cache")]
    saved = cl.STORED_PV
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            out_dir, _ = ma.run(ma.build_parser().parse_args(
                common + ["--split", "all", "--out-root", str(tmp / "runs"),
                          "--params", "data/mapping/params_final_en.json"]), fake_embed, fake_llm, PG)
        cl.STORED_PV = [str(out_dir / "predictions.json")]
        args = common + ["--choice-cache", str(tmp / "choice"), "--quality-root", str(tmp / "q"), "--tag", "t"]
        n.clear()
        with contextlib.redirect_stdout(io.StringIO()):
            s0 = cl.main(args + ["--dry-llm"], fake_embed, None, counting, PG)
        d = next((tmp / "q").glob("kg_choice_linking_*_t"))
        check(len(n) == 0 and s0["llm_calls"] == 0 and len(list((d / "prompts").glob("*.txt"))) > 20 and
              s0["current_reproduces_stored_pv"] == {"reproduced": 20, "compared": 20} and
              "ii" in s0["mapping"] and "iii" not in s0["mapping"],
              "--dry-llm: 0 calls, prompts saved, current reproduces the Mapping run 20/20, ii scored")
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            s1 = cl.main(args + ["--max-llm-calls", "10"], fake_embed, None, counting, PG)
        check(s1["stopped"] and "max-llm-calls" in s1["stopped"] and s1["llm_calls"] == 10 and
              not s1["adoption"]["complete"] and "STOPPED early" in buf.getvalue(),
              "budget 10: clean stop, adoption not decided")
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            s2 = cl.main(args + ["--max-llm-calls", "200"], fake_embed, None, counting, PG)
        check(not s2["stopped"] and s2["answers_from_cache"] >= 10 and s2["adoption"]["complete"]
              and s2["adoption"]["chosen"] in ("current", "iii", "iv"),
              f"rerun: continues from the cache ({s2['answers_from_cache']} reused, {s2['llm_calls']} new), "
              f"decision {s2['adoption']['chosen']}")
        check(s2["semantic"]["iii"]["n"] == 33 and s2["mapping"]["iii"]["n"] == 20 and
              s2["objects"]["iii"]["n"] == s2["objects"]["current"]["n"] > 20,
              "33 mentions, 20 requirements, every object linked per variant")
        check({x.name for x in d.iterdir()} >= {"mentions.csv", "objects.csv", "questions.csv", "summary.json"},
              "output files written")
        check(isinstance(s2["new_embeddings"], int) and bool(s2["llm"]), "LLM name and embedding counter in summary.json")
    finally:
        cl.STORED_PV = saved
else:
    print("6) skipped: no mock catalog (set PG_HOST, PG_PORT, PG_DB)")

shutil.rmtree(tmp)
for f in ("src/extractor/choose_linking.py", "tests/test_choose_linking_offline.py"):
    check(chr(0x2014) not in (ROOT / f).read_text(), f"no em dash in {f}")
print()
print("ALL OK" if not FAILS else f"{len(FAILS)} CHECK(S) FAILED")
sys.exit(1 if FAILS else 0)
