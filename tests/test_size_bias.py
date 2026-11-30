"""Offline test of src/evaluation/size_bias.py (no database, no Neo4j, no LLM).

    python tests/test_size_bias.py
"""
import contextlib
import io
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
import size_bias as sb  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


print("1) Statistics")
check(abs(sb.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12, "spearman: perfect positive = 1")
check(abs(sb.spearman([1, 2, 3, 4], [9, 7, 5, 1]) + 1) < 1e-12, "spearman: perfect negative = -1")
check(sb.spearman([1, 2, 3], [5, 5, 5]) is None and sb.spearman([1, 2], [1, 2]) is None,
      "spearman: None for a constant variable or n < 3")
x, y = [1, 2, 2, 3, 5, 8, 8, 9], [3, 1, 4, 1, 5, 9, 2, 6]
try:
    from scipy.stats import spearmanr
    ref = spearmanr(x, y).statistic
    check(abs(sb.spearman(x, y) - ref) < 1e-12, f"spearman with ties = scipy ({ref:.4f})")
except ImportError:
    check(abs(sb.spearman(x, y) - 0.4908) < 1e-3, "spearman with ties (hand value 0.4908)")
st20 = sb.sign_test([-0.1] * 20)
check(st20["negative"] == 20 and abs(st20["p_value"] - 2 / 2 ** 20) < 1e-15, "sign test 20/20 negative: p = 2/2^20")
check(abs(sb.sign_test([1, -1, 1, -1])["p_value"] - 1.0) < 1e-12 and sb.sign_test([0, 0])["n"] == 0,
      "sign test: balanced -> p 1; zeros dropped")
check(sb.avg_ranks([3, 1, 3, 2]) == [3.5, 1.0, 3.5, 2.0], "mean ranks for ties")

print("2) Components on a small graph (Ochiai penalises size, ratio rewards it, prox from the footprint)")
import graph_view  # noqa: E402

g = graph_view.GraphView()
for x_ in ("a", "b", "c", "d", "e", "f"):
    g.models[x_] = {"label": x_, "transient": False}
g.modules = {m: {"label": m, "summary": "", "source": "odoo"} for m in ("small", "big", "far")}
g._touch("small", "a", "EXTENDS")
for x_ in ("a", "b", "c", "d"):
    g._touch("big", x_, "EXTENDS")
g._touch("far", "f", "DEFINES")
g._link("a", "e", "e_id")
g._link("e", "f", "f_id")
g.finish()
it = {"entry_models": [{"model": "a"}, {"model": "e"}], "entry_functions": []}
Q, comp = sb.components(g, it, {"context_weight": 2.0, "max_distance": 3})
check(Q == ["a", "e"] and comp["small"]["inter"] == comp["big"]["inter"] == 1, "same intersection (1 model)")
check(comp["small"]["cov_ochiai"] > comp["big"]["cov_ochiai"]
      and abs(comp["big"]["cov_ochiai"] - 1 / math.sqrt(2 * 4)) < 1e-12,
      "Ochiai: smaller footprint, higher cov (1/sqrt(2) vs 1/sqrt(8))")
check(comp["small"]["cov_ratio"] == comp["big"]["cov_ratio"] == 0.5, "ratio: 0.5 for both (independent of |T|)")
check(comp["far"]["prox"] == 1 / 3 and comp["small"]["prox"] == 0.5, "prox: d = 1 + distance, 1/(1+d)")

print("3) Real predictions (repository data)")
reqs = {r["id"]: r for r in sb.load_requirements(ROOT / "data/eval/requirements_v0.csv")}
gr = graph_view.GraphView.from_snapshot(ROOT / "data/snapshots/schema_20261130.json", ROOT / "data/semantic")
runs = sb.load_runs(sb.RUNS)
check(set(runs) == {"P-V", "P-noLLM", "B1", "P"} and all(len(r["items"]) == 20 for r in runs.values()),
      "4 configurations x 20 requirements loaded")
mods, per_q, what_if, checks = sb.analyse(gr, reqs, runs)
check(checks["compared_entries"] == 400 and checks["recomputed_vs_stored_mismatches"] == 0,
      f"cov and prox recomputed for all modules = stored top 10 ({checks['compared_entries']} entries, "
      f"{checks['recomputed_vs_stored_mismatches']} mismatches)")
cur = {r["id"]: r["winner"] for r in what_if if r["variant"] == "current (Ochiai)"}
stored = {q: it["module_ranking"][0] for q, it in runs["P-V"]["items"].items()}
check(cur == stored, "what-if 'current' re-ranking of the top 10 gives the stored winner for 20/20")
check(mods["stock_picking_back2draft"]["footprint"] == 2 and mods["stock_request"]["footprint"] == 14
      and mods["stock_no_negative"]["functions"] == 4,
      "module table: back2draft footprint 2, stock_request 14, stock_no_negative 4 functions")
s = sb.summarise(mods, per_q, what_if, checks, reqs)
check(s["configs"]["P-V"]["main_first"] == 14 and s["configs"]["P"]["main_first"] == 18,
      "main module first: P-V 14/20, P 18/20 (R-42)")
check(s["modules"]["gold_main_sources"] == ["oca"], "all main modules of the 20 requirements are OCA modules")

print("4) main() writes the outputs")
tmp = Path(tempfile.mkdtemp())
try:
    with contextlib.redirect_stdout(io.StringIO()) as out:
        code = sb.main(["--out-root", str(tmp), "--tag", "t"])
    d = next(tmp.glob("size_bias_*_t"))
    sj = json.loads((d / "summary.json").read_text())
    check(code == 0 and {p.name for p in d.iterdir()} == {"modules.csv", "per_question.csv", "what_if.csv",
                                                           "summary.json"} and sj["llm_calls"] == 0,
          "4 files, 0 LLM calls")
    check("what-if P-V top 10" in out.getvalue() and chr(0x2014) not in (ROOT / "src/evaluation/size_bias.py").read_text(),
          "printed summary; no em dash in the code")
finally:
    shutil.rmtree(tmp)

print()
print("ALL OK" if not FAILS else f"{len(FAILS)} CHECK(S) FAILED")
sys.exit(1 if FAILS else 0)
