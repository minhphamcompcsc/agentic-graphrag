"""
Offline test of src/mapping/dynamic_models.py (no Neo4j, no Ollama, no Gemini). Unit checks need nothing; the
end-to-end check needs the THROWAWAY PostgreSQL with the mock Odoo catalog (as tests/test_mapping_offline.py):
    PG_HOST=/tmp PG_PORT=5433 PG_DB=kg_mock python tests/load_mock_catalog.py data/snapshots/schema_20261124.json
    PG_HOST=/tmp PG_PORT=5433 PG_DB=kg_mock python tests/test_dynamic_models.py
Without the database (PG_DB not set) only the unit checks run. Scores here check the plumbing, not results.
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
for sub in ("src/mapping", "src/baselines", "src/extractor", "src/evaluation"):
    sys.path.insert(0, str(ROOT / sub))
os.chdir(ROOT)
import dynamic_models as dm  # noqa: E402
from metrics import load_requirements  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


print("1) Relative cut")
rows = [{"model": "a", "rel": 0.60}, {"model": "b", "rel": 0.57}, {"model": "c", "rel": 0.54},
        {"model": "d", "rel": 0.40}, {"model": "e", "rel": 0.30}]
check(dm.cut(rows, 0.9, None) == ["a", "b", "c"], "r = 0.9: keep rel >= 0.54 (a, b, c)")
check(dm.cut(rows, 0.9, 2) == ["a", "b"], "m_max = 2 caps the list")
check(dm.cut(rows, 1.0, None) == ["a"], "r = 1: only the best (and its ties)")
check(dm.cut(rows, 0.5, None) == ["a", "b", "c", "d", "e"], "r = 0.5: all five")
check(dm.cut([{"model": "x", "rel": -0.1}, {"model": "y", "rel": -0.2}], 0.8, None) == ["x"],
      "best rel <= 0: keep the best only")
check(dm.cut([], 0.8, None) == [], "empty footprint")

print("2) Choice of the rule and leave-one-out on hand-made data")
reqs = {f"Q{i}": {"id": f"Q{i}", "main_module": "m", "accepted_modules": [], "gold_models": ["a", "b"],
                  "accepted_models": ["c"], "excluded_models": [], "split": "dev"} for i in (1, 2, 3)}
rows_by_cfg = {"P-V": {q: ("m", rows) for q in reqs}}
grid, per_q, summary = dm.analyse(reqs, rows_by_cfg, {})
c = summary["configs"]["P-V"]
check(c["fixed"]["m=4"]["model_f1"] == 0.8571 and c["fixed"]["m=4"]["n_models"] == 4,
      "fixed m = 4: P 3/4, R 2/2, F1 0.8571")
check(c["best_rule"]["model_f1"] == 1.0 and c["best_rule"]["n_models"] == 2.0 and c["best_rule"]["r"] == 0.95
      and c["best_rule"]["m_max"] == "all",
      f"best rule keeps a, b only (F1 1.0, 2 models): r {c['best_rule']['r']}, m_max {c['best_rule']['m_max']}")
check(c["leave_one_out"]["model_f1"] == 1.0 and len(per_q) == 3, "leave-one-out on identical items = best")
check(c["best_rule_strict_objective"]["model_f1_strict"] == 1.0 and per_q[0]["best_strict_models"] == "a;b",
      "strict objective also keeps a, b (accepted c counts as wrong)")
check(any(g["rule"] == "fixed m=1" for g in grid) and len(grid) == len(dm.FIXED_M) + len(dm.R_GRID) * len(dm.M_MAX_GRID),
      f"grid rows: {len(dm.FIXED_M)} fixed + {len(dm.R_GRID)} x {len(dm.M_MAX_GRID)} relative rules")
w = c["wilcoxon_loo_vs_fixed4"]["model_f1"]
check(w["n_nonzero"] == 3 and w["w_plus"] == 6.0, "Wilcoxon leave-one-out vs fixed m = 4 (3 wins)")
rows_by_cfg = {"P-module": {"Q1": ("m", rows)}}
stored = {"P": {"Q1": {"models": ["a", "b", "c"]}}}
_, pq2, s2 = dm.analyse({"Q1": reqs["Q1"]}, rows_by_cfg, stored)
check(s2["configs"]["P-module"]["verifier_models"]["model_f1"] == 1.0 and pq2[0]["verifier_n"] == 3,
      "P-module: the Verifier's models are scored for comparison")

print("3) Stored predictions")
st = dm.load_stored(dm.STORED)
check(len(st["P-V"]) == 20 and len(st["P"]) == 20, "20 stored P-V and P predictions")

if os.getenv("PG_DB"):
    print("4) End to end on the mock catalog (fake embedding, fake LLM)")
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
        return {"normalized_en": text, "low_level_keywords": text.lower().split()[:4],
                "high_level_keywords": text.lower().split()[:2], "objects": objs}

    tmp = Path(tempfile.mkdtemp())
    try:
        common = ["--lang", "en", "--source", "snapshot", "--llm-cache", str(tmp / "llm"), "--cache-dir",
                  str(tmp / "cache")]
        args = ma.build_parser().parse_args(common + ["--split", "all", "--out-root", str(tmp / "runs"),
                                                      "--params", "data/mapping/params_final_en.json"])
        with contextlib.redirect_stdout(io.StringIO()):
            ma.run(args, fake_embed, fake_llm, PG)                                  # fills the fake LLM cache
        with contextlib.redirect_stdout(io.StringIO()) as out:
            s = dm.main(common + ["--quality-root", str(tmp / "q"), "--tag", "t"], fake_embed, None, PG)
        d = next((tmp / "q").glob("dynamic_models_*_t"))
        check({p.name for p in d.iterdir()} == {"grid.csv", "per_question.csv", "summary.json"}
              and s["llm_calls"] == 0, "3 files written, 0 LLM calls (cache only)")
        check(all(s["configs"][c]["n_requirements"] == 20 for c in ("P-V", "P-module")),
              "20 requirements in P-V and P-module")
        f4 = s["configs"]["P-V"]["fixed"]["m=4"]
        b = s["configs"]["P-V"]["best_rule"]
        check(b["model_f1"] >= f4["model_f1"] - 1e-9 and s["reproduces_stored_pv"]["compared"] == 20,
              f"best rule >= fixed m = 4 on the tuning set (F1 {b['model_f1']} vs {f4['model_f1']}); "
              f"reproduction check ran on 20 (fake embedding: {s['reproduces_stored_pv']['reproduced']}/20)")
        check("leave-one-out" in out.getvalue() and "Verifier" in out.getvalue(), "printed summary")
        reqs_all = load_requirements("data/eval/requirements_v0.csv")
        check(len(reqs_all) == 20, "requirements file unchanged (20)")
    finally:
        shutil.rmtree(tmp)
else:
    print("4) skipped: no mock catalog (set PG_HOST, PG_PORT, PG_DB)")

check(chr(0x2014) not in (ROOT / "src/mapping/dynamic_models.py").read_text(), "no em dash in the code")
print()
print("ALL OK" if not FAILS else f"{len(FAILS)} CHECK(S) FAILED")
sys.exit(1 if FAILS else 0)
