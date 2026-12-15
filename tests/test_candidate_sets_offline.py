"""
Offline test of the Verifier candidate sets (T3c): run_pipeline.py --candidate-rule, --verifier-cache-ro, --out-tag
and src/evaluation/candidate_sets.py. No Neo4j, no Ollama, no Gemini (fake LLMs). Parts 1, 2 and 4 need nothing;
part 3 (end to end) needs the THROWAWAY PostgreSQL with the mock Odoo catalog:
    PG_HOST=/tmp PG_PORT=5433 PG_DB=kg_mock python tests/load_mock_catalog.py data/snapshots/schema_20261124.json
    PG_HOST=/tmp PG_PORT=5433 PG_DB=kg_mock python tests/test_candidate_sets_offline.py
"""
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for sub in ("src/verifier", "src/mapping", "src/baselines", "src/extractor", "src/evaluation", "src/collector"):
    sys.path.insert(0, str(ROOT / sub))
os.chdir(ROOT)
import candidate_sets as cs  # noqa: E402
import run_pipeline as rp  # noqa: E402
from graph_view import GraphView  # noqa: E402
from metrics import load_requirements  # noqa: E402
from verifier import DailyQuotaExceeded, Verifier  # noqa: E402

FAILS = []
G = GraphView.from_snapshot("data/snapshots/schema_20261124.json", "data/semantic")


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def digest(folder):
    h = hashlib.sha256()
    for p in sorted(Path(folder).rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(folder)).encode() + p.read_bytes())
    return h.hexdigest()


print("1) Candidate rule")
dec = {"module_ranking": ["stock_picking_invoice_link", "stock", "stock_account", "sale_stock",
                          "sale_stock_picking_invoice_link", "stock_no_negative"]}
check(rp.candidate_set(dec, set(), G, 3) == ["stock_picking_invoice_link", "stock", "stock_account"],
      "top: the top 3 of the ranking (unchanged behaviour)")
check(rp.candidate_set(dec, set(), G, 3, "top_dep") == ["stock_picking_invoice_link", "stock", "stock_account",
                                                         "sale_stock_picking_invoice_link"],
      "top_dep: adds the OCA module depending on an OCA candidate (sale_stock_picking_invoice_link)")
dec2 = {"module_ranking": ["stock", "sale_stock", "stock_account", "sale_stock_picking_invoice_link"]}
check(rp.candidate_set(dec2, set(), G, 3, "top_dep") == ["stock", "sale_stock", "stock_account"],
      "top_dep: Odoo core candidates bring nothing (only OCA -> OCA dependencies)")
check(rp.candidate_set(dec, {"sale_stock_picking_invoice_link"}, G, 3, "top_dep") ==
      ["stock_picking_invoice_link", "stock", "stock_account"], "top_dep: a rejected module is not added again")
check(rp.candidate_set(dec, {"stock_picking_invoice_link"}, G, 3, "top_dep") == ["stock", "stock_account", "sale_stock"],
      "top_dep after a rejection: next modules, no OCA base left")
dec3 = {"module_ranking": ["stock_picking_invoice_link", "sale_stock_picking_invoice_link", "stock"]}
check(rp.candidate_set(dec3, set(), G, 3, "top_dep") == dec3["module_ranking"], "top_dep: no duplicate")
try:
    rp.candidate_set(dec, set(), G, 3, "bad")
    check(False, "unknown rule raises")
except ValueError:
    check(True, "unknown rule raises")
a = rp.build_parser().parse_args([])
check(a.candidate_rule == "top" and a.verifier_cache_ro == [] and a.out_tag == "" and a.candidates == 3,
      "defaults: top 3, no read-only cache, no tag (same as pipe-v0.1)")

print("2) Read-only Verifier cache")
tmp = Path(tempfile.mkdtemp())
calls = []


def fake_judge(prompt):
    calls.append(prompt)
    return {"verdict": "supported", "n": len(calls)}


off = Verifier("gemini", "m", 1, tmp / "official", None, fake_judge)
off.judge("Q1", "en", 1, "prompt A")
before = digest(tmp / "official")
exp = rp.LayeredVerifier(Verifier("gemini", "m", 1, tmp / "exp", None, fake_judge),
                         [Verifier("gemini", "m", 1, tmp / "official", lambda: 0, fake_judge)])
out, cached = exp.judge("Q1", "en", 1, "prompt A")
check(cached and out["n"] == 1 and len(calls) == 1 and exp.from_readonly == 1 and exp.calls == 0,
      "same prompt: answer read from the official cache, 0 calls")
out, cached = exp.judge("Q1", "en", 1, "prompt B")
check(not cached and len(calls) == 2 and exp.calls == 1 and (tmp / "exp/m/run1/en_Q1_round1.json").exists(),
      "new prompt: 1 call, written to the experiment cache")
check(digest(tmp / "official") == before, "the official cache is unchanged (never overwritten)")
out, cached = exp.judge("Q1", "en", 1, "prompt B")
check(cached and len(calls) == 2, "second time: from the experiment cache")
try:
    Verifier("gemini", "m", 1, tmp / "official", lambda: 0, fake_judge).judge("Q2", "en", 1, "x")
    check(False, "a read-only Verifier never calls")
except DailyQuotaExceeded:
    check(len(calls) == 2, "a read-only Verifier never calls (budget 0)")
none = rp.LayeredVerifier(Verifier("none", "m", 1, tmp / "exp2"), [off])
check(none.judge("Q1", "en", 1, "prompt A") == (None, True) and none.from_readonly == 0,
      "--dry-verifier: the read-only cache is not used")

print("3) End to end on the mock catalog (fake embedding, fake LLMs)")
if os.getenv("PG_DB"):
    PG = dict(host=os.getenv("PG_HOST", "/tmp"), port=int(os.getenv("PG_PORT", "5433")),
              dbname=os.getenv("PG_DB"), user=os.getenv("PG_USER", "odoo"), password="")
    assert PG["dbname"] != "kg_demo", "use the throwaway database"
    LABELS = sorted(((x, G.models[x]["label"].lower()) for x in G.models), key=lambda t: -len(t[1]))

    def fake_embed(texts):
        out = []
        for t in texts:
            v = np.zeros(512)
            for w in re.findall(r"[a-z]+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest()[:6], 16) % 512] += 1
            out.append(v if v.any() else np.ones(512))
        return out

    def fake_llm(prompt):
        text = prompt.split("<<<")[1].split(">>>")[0].strip()
        low = text.lower()
        objs = [{"mention": lab, "odoo_model": x} for x, lab in LABELS
                if len(lab) > 4 and re.search(rf"\b{re.escape(lab)}\b", low)]
        words = re.findall(r"[a-z]{5,}", low)[:6]
        return {"normalized_en": text, "low_level_keywords": words, "high_level_keywords": words[:2],
                "objects": objs[:5]}

    vcalls = []

    def fake_ver(prompt):
        names = re.findall(r"\n### Candidate \d+: ([a-z0-9_]+) \(", prompt)
        vcalls.append(names)
        best = sorted(names)[0]
        return {"candidates": [{"module": m, "fit": "yes" if m == best else "no", "reason": "fake"} for m in names],
                "chosen_module": best, "verdict": "supported", "models": [], "missing": [], "evidence": [best],
                "reason": "fake"}

    def run(extra):
        args = rp.build_parser().parse_args(
            ["--lang", "en", "--split", "all", "--source", "snapshot", "--out-root", str(tmp / "runs"),
             "--llm-cache", str(tmp / "llm"), "--cache-dir", str(tmp / "cache"), "--max-llm-calls", "200",
             "--params", "data/mapping/params_final_en.json", "--no-new-collect", "--oca-dir", str(tmp / "no_oca"),
             *extra])
        n0 = len(vcalls)
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            out_p, out_pv, items, _, c = rp.run(args, fake_embed, fake_llm, fake_ver, PG)
        return out_p, items, c, len(vcalls) - n0, buf.getvalue()

    off_root = tmp / "ver_official"
    p0, it0, c0, n0, _ = run(["--verifier-cache", str(off_root)])                       # the "official" run
    check(p0.name.endswith("_all_run1") and c0["verifier"] == n0 == len(it0) == 20,
          "default run: folder name as before (no tag), 1 call per requirement")
    off_digest = digest(off_root)
    ro = ["--verifier-cache-ro", str(off_root)]
    p1, it1, c1, n1, txt = run(["--verifier-cache", str(tmp / "t3c/c3"), *ro, "--out-tag", "c3"])
    info1 = json.loads((p1 / "predictions.json").read_text())
    check(n1 == 0 and info1["verifier_answers_from_readonly_cache"] == 20 and p1.name.endswith("_run1_c3")
          and "read-only cache(s): 20" in txt, "C3 with the official cache read-only: 0 calls, 20 answers reused")
    check([i["models"] for i in it1] == [i["models"] for i in it0] and [i["modules"] for i in it1] ==
          [i["modules"] for i in it0], "C3 reproduces the official answers")
    p2, it2, c2, n2, _ = run(["--verifier-cache", str(tmp / "t3c/c3dep"), *ro, "--candidate-rule", "top_dep",
                              "--out-tag", "c3dep"])
    inj = [i["id"] for i in it2 if len(i["verification"]["rounds"][0]["candidates"]) > 3]
    info2 = json.loads((p2 / "predictions.json").read_text())
    check(n2 == len(inj) and info2["candidate_rule"] == "top_dep" and
          info2["verifier_answers_from_readonly_cache"] == 20 - len(inj),
          f"C3+dep: calls only where a module is added ({len(inj)} requirement(s)), the rest from the official cache")
    check(all("sale_stock_picking_invoice_link" in i["verification"]["rounds"][0]["candidates"] for i in it2
              if i["id"] in inj), "the added module is sale_stock_picking_invoice_link")
    p3, it3, c3, n3, _ = run(["--verifier-cache", str(tmp / "t3c/c5"), *ro, "--candidates", "5", "--out-tag", "c5"])
    check(n3 == 20 and all(len(i["verification"]["rounds"][0]["candidates"]) == 5 for i in it3),
          "C5: 5 candidates, new prompts (20 calls)")
    check(digest(off_root) == off_digest, "official Verifier cache unchanged after the 3 experiment runs")
    _, _, c3b, n3b, _ = run(["--verifier-cache", str(tmp / "t3c/c5"), *ro, "--candidates", "5", "--out-tag", "c5"])
    check(n3b == 0, "C5 rerun: everything from its own cache (a stopped run continues)")
    q = tmp / "q"
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        s = cs.main(["--variant", f"C3={p1}", "--variant", f"C3+dep={p2}", "--variant", f"C5={p3}",
                     "--quality-root", str(q), "--tag", "t"])
    d = next(q.glob("candidate_sets_*_t"))
    check({x.name for x in d.iterdir()} == {"per_question.csv", "summary.json"} and s["complete"]
          and s["n_compared"] == 20, "comparison: 2 files, complete, 20 requirements")
    v = s["variants"]
    check(v["C3"]["regressions_vs_baseline"] == [] and v["C3"]["n_candidates"] == 3.0
          and v["C5"]["n_candidates"] == 5.0 and v["C3+dep"]["candidate_sets_differ_from_baseline"] == len(inj),
          "baseline has no regression; candidate counts; changed sets = added-module requirements")
    check(v["C3"]["answers_from_readonly_cache"] == 20 and "Chosen on the 20" in buf.getvalue(),
          "printed table and choice")
else:
    print("  skipped: no mock catalog (set PG_HOST, PG_PORT, PG_DB)")

print("4) Choice of the variant on hand-made runs")
R = {f"Q{i}": {"id": f"Q{i}", "main_module": "m1", "accepted_modules": [], "gold_models": ["a", "b"],
               "accepted_models": [], "excluded_models": [], "split": "dev"} for i in range(1, 5)}


def item(i, mod, models, cands):
    return {"id": i, "module_ranking": [mod], "modules": [mod], "models": models,
            "verification": {"verified": True, "changed_module": False, "llm_calls": 1,
                             "rounds": [{"candidates": cands, "prompt_chars": 1000 * len(cands), "verdict": "supported"}]}}


good, half = ["a", "b"], ["a", "x"]
c3 = {"items": [item(i, "m1", half if i != "Q4" else good, ["m1", "m2", "m3"]) for i in R]}
dep = {"items": [item(i, "m1", good, ["m1", "m2", "m3", "m4"]) for i in R], "candidate_rule": "top_dep"}
c5 = {"items": [item(i, "m1", good if i != "Q4" else half, ["m1", "m2", "m3", "m4", "m5"]) for i in R]}
rows, s = cs.analyse(R, {"C3": c3, "C3+dep": dep, "C5": c5})
check(s["variants"]["C5"]["regressions_vs_baseline"] == ["Q4"] and s["chosen_on_20"] == "C3+dep",
      "C5 has a regression (Q4) and is excluded; C3+dep chosen (higher F1, 0 regressions)")
c5b = {"items": [item(i, "m1", good, ["m1", "m2", "m3", "m4", "m5"]) for i in R]}
_, s = cs.analyse(R, {"C3": c3, "C3+dep": dep, "C5": c5b})
check(s["chosen_on_20"] == "C3+dep", "same F1 and 0 regressions: fewer candidates wins (C3+dep before C5)")
check(s["leave_one_out"]["variants_chosen"]["C3+dep"] == 4 and s["leave_one_out"]["model_f1"] == 1.0,
      "leave-one-out")
_, s = cs.analyse(R, {"C3": c3, "C3+dep": {"items": dep["items"][:2], "stopped": "DailyQuotaExceeded"}})
check(not s["complete"] and s["missing"]["C3+dep"] == ["Q3", "Q4"] and s["n_compared"] == 2,
      "a stopped run is reported as incomplete; only common requirements compared")
check(len(rows) == 4 and rows[0]["C3+dep_candidates"] == "m1;m2;m3;m4", "per_question.csv columns")
check(len(load_requirements("data/eval/requirements_v0.csv")) == 20, "requirements file unchanged (20)")

shutil.rmtree(tmp)
for f in ("src/evaluation/candidate_sets.py", "src/verifier/run_pipeline.py", "tests/test_candidate_sets_offline.py"):
    check(chr(0x2014) not in (ROOT / f).read_text(), f"no em dash in {f}")
print()
print("ALL OK" if not FAILS else f"{len(FAILS)} CHECK(S) FAILED")
sys.exit(1 if FAILS else 0)
