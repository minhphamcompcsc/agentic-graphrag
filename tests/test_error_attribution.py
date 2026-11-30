"""
Offline tests for src/evaluation/error_attribution.py (no database, no Neo4j, no LLM).
Small fake KG and predictions cover: correct answer, Verifier fixing a Mapping error, model selection error,
main module outside the Verifier candidates (Mapping ranking, decided by cov), main module among the
candidates but not chosen (Verifier), and a KG error (gold model missing from the module footprint).

Run: python tests/test_error_attribution.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
import error_attribution as ea  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def req(i, main, gold, accepted_modules=(), accepted_models=(), deps=("base",)):
    return {"id": i, "split": "test", "main_module": main, "accepted_modules": list(accepted_modules),
            "gold_models": list(gold), "accepted_models": list(accepted_models), "excluded_models": [],
            "direct_depends": list(deps)}


def top(module, sim, cov, prox=0.5):
    return {"module": module, "sim": sim, "cov_ochiai": cov, "prox": prox, "score": sim + 0.5 * cov + 0.25 * prox}


def item(i, ranking, models, tops=(), cands=None, objects=()):
    it = {"id": i, "module_ranking": list(ranking), "modules": [ranking[0]], "models": list(models),
          "top_modules": list(tops), "entry_models": [{"model": o} for o in objects]}
    if cands is not None:
        it["verification"] = {"rounds": [{"candidates": list(cands)}]}
    return it


def main():
    kg = {"modules": {m: {"source": "oca"} for m in ("a", "b", "c", "d")} | {"base": {"source": "odoo"}},
          "DEPENDS_ON": {("a", "base"), ("b", "base"), ("c", "base"), ("d", "base")},
          "DEFINES": {("base", "x"), ("base", "y"), ("base", "z")},
          "EXTENDS": {("a", "x"), ("b", "y"), ("c", "x"), ("c", "y"), ("d", "z")},
          "ADDS_FIELD": {("a", "x", "f1"), ("b", "y", "f2")}}
    reqs = [req("Q1", "a", ["x"]), req("Q2", "a", ["x"]), req("Q3", "b", ["y"], accepted_models=["z"]),
            req("Q4", "b", ["y"]), req("Q5", "c", ["x"]), req("Q6", "d", ["w"])]
    prm = {"beta": 0.5, "gamma": 0.25, "cov": "ochiai"}
    pv = {"Q1": item("Q1", ["a", "b"], ["x"]),
          "Q2": item("Q2", ["b", "a"], ["y"], [top("b", 0.5, 0.6), top("a", 0.6, 0.2)], objects=["y"]),
          "Q3": item("Q3", ["b"], ["z"]),
          "Q4": item("Q4", ["c", "d", "a", "b"], ["x"], [top("c", 0.5, 0.8), top("d", 0.5, 0.6),
                                                          top("a", 0.5, 0.5), top("b", 0.6, 0.0)], objects=["x"]),
          "Q5": item("Q5", ["a", "c"], ["x"]),
          "Q6": item("Q6", ["d"], ["z"])}
    p = {"Q1": item("Q1", ["a"], ["x"], cands=["a", "b"]),
         "Q2": item("Q2", ["a"], ["x"], cands=["b", "a"]),
         "Q3": item("Q3", ["b"], ["z"], cands=["b"]),
         "Q4": item("Q4", ["c"], ["x"], cands=["c", "d", "a"]),
         "Q5": item("Q5", ["a"], ["x"], cands=["a", "c"]),
         "Q6": item("Q6", ["d"], ["z"], cands=["d"])}
    runs = {"P": {"items": p, "params": prm}, "P-V": {"items": pv, "params": prm},
            "P-noLLM": {"items": {}, "params": prm}, "P_run2": {"items": {}, "params": prm}}
    rows, mrows = ea.attribute(reqs, runs, kg, None, None, {"a": ["Do A"], "b": ["Do A"]}, {"a": ["b"], "b": ["a"]},
                               Path("/nonexistent"), Path("/nonexistent"), Path("/nonexistent"))
    r = {x["id"]: x for x in rows}
    check(r["Q1"]["P_error_stage"] == "none" and r["Q1"]["cause"] == "none", "correct answer: no error")
    check(r["Q2"]["P_error_stage"] == "none+verifier_fixed_module", "Mapping wrong, Verifier fixed the module")
    check(r["Q3"]["P_error_stage"] == "model_selection" and r["Q3"]["cause"] == "agent"
          and r["Q3"]["P_missing_gold"] == "y", "right module, gold model missing: model selection (agent)")
    check(r["Q4"]["P_error_stage"].startswith("mapping_ranking") and r["Q4"]["mapping_main_rank"] == 4
          and r["Q4"]["mapping_decisive_component"] == "cov" and r["Q4"]["cause"] == "agent",
          "main module outside the Verifier candidates: Mapping ranking, decided by cov")
    check(r["Q5"]["P_error_stage"] == "verifier_choice", "main module among the candidates but not chosen: Verifier")
    check(r["Q6"]["kg_verdict"] == "kg_issue" and r["Q6"]["gold_missing_in_kg_footprint"] == "w",
          "gold model missing from the module footprint: KG issue")
    check(r["Q1"]["function_names_shared_with"] == "b", "function names shared with another module are reported")
    m4 = [m for m in mrows if m["id"] == "Q4"][0]
    check(abs(m4["needed_cov_for_top3"] - 0.3) < 1e-9,
          "cov needed for top 3 = (score of 3rd - score of main) / beta")
    print("\nALL OK" if not FAILS else f"\n{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
