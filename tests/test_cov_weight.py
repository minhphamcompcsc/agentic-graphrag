"""
Offline test of src/mapping/cov_weight.py (T3a; no Neo4j, no Ollama, no Gemini). Unit checks need nothing; the
end-to-end check needs the THROWAWAY PostgreSQL with the mock Odoo catalog (as tests/test_mapping_offline.py):
    PG_HOST=/tmp PG_PORT=5433 PG_DB=kg_mock python tests/load_mock_catalog.py data/snapshots/schema_20261124.json
    PG_HOST=/tmp PG_PORT=5433 PG_DB=kg_mock python tests/test_cov_weight.py
Without the database (PG_DB not set) only the unit checks run. Scores here check the plumbing, not results.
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
for sub in ("src/mapping", "src/baselines", "src/extractor", "src/evaluation"):
    sys.path.insert(0, str(ROOT / sub))
os.chdir(ROOT)
import cov_weight as cw  # noqa: E402
from metrics import load_requirements  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def req(i, main="m1", acc=()):
    return {"id": i, "main_module": main, "accepted_modules": list(acc), "gold_models": ["a", "b"],
            "accepted_models": ["c"], "excluded_models": [], "split": "dev"}


def dec(ranking, models, score=1.2, low=False):
    return {"module_ranking": ranking, "modules": ranking[:1], "models": models,
            "top_modules": [{"module": ranking[0], "score": score}], "low_confidence": low}


print("1) Scores of one decision")
e = cw.evaluate_decision(req("Q1"), dec(["m2", "m3", "m1", "m4"], ["a", "x"], 0.93, True))
check(e["main_rank"] == 3 and e["hit@1"] == 0.0 and e["main_top3"] == 1.0 and e["main_first"] == 0.0,
      "main module third: Hit@1 0, in the top 3 (Verifier candidates)")
check(e["candidates"] == ["m2", "m3", "m1"] and e["below_tau"] == 1.0 and e["top_score"] == 0.93,
      "top 3 candidates, below tau, top score kept")
check(abs(e["model_f1"] - 0.5) < 1e-9 and e["model_p"] == 0.5 and e["model_r"] == 0.5, "model F1 of the answer")
e = cw.evaluate_decision(req("Q1", acc=["m2"]), dec(["m2", "m1"], ["a", "b"]))
check(e["hit@1"] == 1.0 and e["main_first"] == 0.0, "accepted module first: Hit@1 1, main_first 0")

print("2) Choice of beta (Hit@1, then model F1, then the current beta)")
R = {f"Q{i}": req(f"Q{i}") for i in range(1, 5)}
good, bad = dec(["m1", "m2"], ["a", "b"]), dec(["m2", "m1"], ["a", "b"])
half = dec(["m1", "m2"], ["a", "x"])
same = {b: {i: cw.evaluate_decision(R[i], good) for i in R} for b in cw.BETAS}
check(cw.choose(same, sorted(R)) == 0.5, "all variants tie: keep the current beta 0.5")
f1 = {0.0: {i: cw.evaluate_decision(R[i], good) for i in R},
      0.25: {i: cw.evaluate_decision(R[i], half) for i in R}, 0.5: {i: cw.evaluate_decision(R[i], half) for i in R}}
check(cw.choose(f1, sorted(R)) == 0.0, "same Hit@1: the higher model F1 wins")
hit = {0.0: {i: cw.evaluate_decision(R[i], half) for i in R},
       0.25: {i: cw.evaluate_decision(R[i], bad) for i in R}, 0.5: {i: cw.evaluate_decision(R[i], bad) for i in R}}
check(cw.choose(hit, sorted(R)) == 0.0, "Hit@1 comes before model F1")

print("3) Leave-one-out and the decision rule")
# beta 0 is right on Q1, Q2, Q3, beta 0.5 only on Q4; Q4 is wrong with beta 0
sc = {0.0: {i: cw.evaluate_decision(R[i], good if i != "Q4" else bad) for i in R},
      0.25: {i: cw.evaluate_decision(R[i], bad) for i in R},
      0.5: {i: cw.evaluate_decision(R[i], bad if i != "Q4" else good) for i in R}}
rows, variants, s = cw.analyse(R, sc)
check(s["best_beta_on_20"] == 0.0 and s["leave_one_out"]["betas_chosen"]["0"] == 4,
      "beta 0 chosen on all requirements and on every leave-one-out fold")
check(s["decision"]["hit@1_gain"] == 2 and s["decision"]["change_beta"] and
      s["decision"]["beta_for_internship2"] == 0.0, "gain 3 - 1 = 2 with model F1 not lower: change to beta 0")
check(s["leave_one_out"]["regressions_vs_current"] == ["Q4"] and s["leave_one_out"]["gains_vs_current"] ==
      ["Q1", "Q2", "Q3"], "regressions and gains listed per requirement")
v0 = next(v for v in variants if v["beta"] == 0.0)
check(v0["regressions_vs_current"] == "Q4" and v0["module_changed"] == 4 and v0["candidates_changed"] == 4,
      "variants.csv: regressions, changed module, changed top 3")
check(len(rows) == 4 and rows[0]["b0_hit1"] == 1.0 and rows[0]["b0.5_hit1"] == 0.0 and rows[0]["loo_beta"] == 0.0,
      "per_question.csv: one row per requirement, one column block per beta")
sc[0.0]["Q3"] = cw.evaluate_decision(R["Q3"], bad)       # now gain 2 - 1 = 1: keep
_, _, s = cw.analyse(R, sc)
check(not s["decision"]["change_beta"] and s["decision"]["beta_for_internship2"] == 0.5,
      f"gain {s['decision']['hit@1_gain']} < 2: keep beta 0.5")
sc[0.0] = {i: cw.evaluate_decision(R[i], dec(["m1"], ["x"])) for i in R}   # gain 3 but model F1 0
_, _, s = cw.analyse(R, sc)
check(s["decision"]["hit@1_gain"] == 3 and not s["decision"]["model_f1_not_lower"] and not s["decision"]["change_beta"],
      "Hit@1 gain but lower model F1: keep beta 0.5")

print("4) tau rule (D26) on 20 requirements")
per = {"Q1": {"hit@1": 1.0, "top_score": 1.0936}, "Q2": {"hit@1": 1.0, "top_score": 0.9719},
       "Q3": {"hit@1": 0.0, "top_score": 0.5}}
check(abs(cw.tau_rule(per, ["Q1", "Q2", "Q3"]) - 0.95) < 1e-9, "lowest correct top score 0.9719 -> 0.95")
check(cw.tau_rule({"Q1": {"hit@1": 0.0, "top_score": 1.0}}, ["Q1"]) is None, "no correct answer: None")

print("5) Stored predictions")
st = cw.load_stored()
check(len(st) == 20 and all(st[i]["models"] for i in st), "20 stored P-V predictions (16 test run 1 + 4 dev)")
check(json.loads((ROOT / "data/mapping/params_final_en.json").read_text())["params"]["beta"] == cw.CURRENT,
      "the frozen beta is the current variant 0.5")

if os.getenv("PG_DB"):
    print("6) End to end on the mock catalog (fake embedding, fake LLM)")
    import mapping_agent as ma  # noqa: E402

    PG = dict(host=os.getenv("PG_HOST", "/tmp"), port=int(os.getenv("PG_PORT", "5433")),
              dbname=os.getenv("PG_DB"), user=os.getenv("PG_USER", "odoo"), password="")
    assert PG["dbname"] != "kg_demo", "use the throwaway database"

    def fake_embed(texts):
        out = []
        for t in texts:
            v = np.zeros(512)
            for wd in re.findall(r"[a-z]+", t.lower()):
                v[int(hashlib.md5(wd.encode()).hexdigest()[:6], 16) % 512] += 1
            out.append(v if v.any() else np.ones(512))
        return out

    def fake_llm(prompt):
        text = prompt.split("<<<")[1].split(">>>")[0].strip()
        objs = [{"mention": "transfer", "odoo_model": "stock.picking"}] if "transfer" in text.lower() else []
        objs += [{"mention": "stock", "odoo_model": "stock.quant"}] if "stock" in text.lower() else []
        return {"normalized_en": text, "low_level_keywords": text.lower().split()[:4],
                "high_level_keywords": text.lower().split()[:2], "objects": objs}

    tmp = Path(tempfile.mkdtemp())
    saved = cw.STORED_PV
    try:
        common = ["--lang", "en", "--source", "snapshot", "--llm-cache", str(tmp / "llm"), "--cache-dir",
                  str(tmp / "cache")]
        args = ma.build_parser().parse_args(common + ["--split", "all", "--out-root", str(tmp / "runs"),
                                                      "--params", "data/mapping/params_final_en.json"])
        with contextlib.redirect_stdout(io.StringIO()):
            out_dir, _ = ma.run(args, fake_embed, fake_llm, PG)                   # fills the fake LLM cache
        cw.STORED_PV = [str(out_dir / "predictions.json")]                       # same fake world as the run
        with contextlib.redirect_stdout(io.StringIO()) as out:
            s = cw.main(common + ["--quality-root", str(tmp / "q"), "--tag", "t"], fake_embed, None, PG)
        d = next((tmp / "q").glob("cov_weight_*_t"))
        check({p.name for p in d.iterdir()} == {"per_question.csv", "variants.csv", "summary.json"}
              and s["llm_calls"] == 0 and s["new_embeddings"] == 0, "3 files written, 0 LLM calls, 0 new embeddings")
        check(s["reproduces_stored_pv"] == {"reproduced": 20, "compared": 20},
              "beta 0.5 reproduces the Mapping run (module and models) on 20/20")
        check(s["n_requirements"] == 20 and len(s["variants"]) == 3 and s["fixed_params"]["m_models"] == 4,
              "20 requirements, 3 variants, m = 4 kept")
        v = {x["beta"]: x for x in s["variants"]}
        check(v[0.5]["module_changed"] == 0 and v[0.5]["regressions_vs_current"] == "",
              "the current beta compared with itself: no change")
        txt = out.getvalue()
        check("Leave-one-out" in txt and "Decision rule" in txt and ("KEEP" in txt or "CHANGE" in txt),
              "printed table, leave-one-out and decision")
        check(len(load_requirements("data/eval/requirements_v0.csv")) == 20, "requirements file unchanged (20)")
    finally:
        cw.STORED_PV = saved
        shutil.rmtree(tmp)
else:
    print("6) skipped: no mock catalog (set PG_HOST, PG_PORT, PG_DB)")

src = (ROOT / "src/mapping/cov_weight.py").read_text()
check(chr(0x2014) not in src and chr(0x2014) not in Path(__file__).read_text(), "no em dash in the code")
print()
print("ALL OK" if not FAILS else f"{len(FAILS)} CHECK(S) FAILED")
sys.exit(1 if FAILS else 0)
