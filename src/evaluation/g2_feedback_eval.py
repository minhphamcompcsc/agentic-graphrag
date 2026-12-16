"""
Effect of BA feedback on the Verifier (g2eval-v0.1; G2, advisor comment 2 of 29 Nov 2026). 0 LLM calls: reads
three runs of the full pipeline P on the same split, made with the same options except the feedback:
  C0  no feedback
  C1  feedback of another project (private, not promoted): must be invisible, i.e. same answers as C0 and every
      Verifier answer taken from the cache of C0 (0 new calls)
  C2  the same feedback, approved and promoted to shared: visible
and reports
  - isolation check C1 = C0
  - where feedback was shown (modules, decisions, similarity) and where a candidate was added from feedback
  - module and model scores of C0 and C2 (shared scoring rules, metrics.py), paired Wilcoxon on model F1
  - per requirement: fixed (wrong module in C0, right in C2), broken (right in C0, wrong in C2), model F1 change
  - model F1 strict (gold models only) next to model F1, with its own paired Wilcoxon (v0.2)
  - "covered" requirements (the gold main module has a confirmed feedback item visible in C2) apart from the
    others, since feedback can only help where earlier projects decided about the same module

Usage:
  python src/evaluation/g2_feedback_eval.py --split test \
      --c0 data/runs/pfull_en_<date>_all_run1_final/predictions.json \
      --c1 data/runs/pfull_en_<date>_test_run1_final_fbprivate/predictions.json \
      --c2 data/runs/pfull_en_<date>_test_run1_final_fbshared/predictions.json
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
from compare import wilcoxon  # noqa: E402
from metrics import evaluate, load_requirements  # noqa: E402

VERSION = "g2eval-v0.2"
METRICS = ["hit@1", "mrr", "module_f1_strict", "model_p", "model_r", "model_f1", "model_f1_strict"]


def load(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return d, {it["id"]: it for it in d["items"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Effect of BA feedback (G2)")
    ap.add_argument("--c0", required=True, help="P without feedback")
    ap.add_argument("--c1", required=True, help="P with feedback of another project (not promoted)")
    ap.add_argument("--c2", required=True, help="P with the feedback promoted to shared")
    ap.add_argument("--split", default="test")
    ap.add_argument("--requirements", default="data/eval/requirements_v0.csv")
    ap.add_argument("--allow-partial", action="store_true",
                    help="score only the requirements answered in C0, C1 and C2 (default: stop when one is missing)")
    ap.add_argument("--out", default=f"data/quality/g2_feedback_eval_{date.today():%Y%m%d}")
    a = ap.parse_args(argv)

    reqs = load_requirements(ROOT / a.requirements, a.split)
    ids = [r["id"] for r in reqs]
    gold = {r["id"]: r for r in reqs}
    (m0, p0), (m1, p1), (m2, p2) = load(a.c0), load(a.c1), load(a.c2)
    missing = {k: [i for i in ids if i not in p] for k, p in (("C0", p0), ("C1", p1), ("C2", p2))}
    if any(missing.values()):
        # v0.1 scored a missing answer as a wrong one ("broken"); an unfinished run is not an effect of feedback
        if not a.allow_partial:
            print(f"{VERSION}: missing answers {missing}; finish the runs (rerun the same command, answers are "
                  f"cached) or use --allow-partial. Nothing written.")
            return 2
        ids = [i for i in ids if i in p0 and i in p1 and i in p2]
        reqs = [r for r in reqs if r["id"] in ids]

    # 1. isolation
    same = [i for i in ids if i in p0 and i in p1 and p0[i]["modules"] == p1[i]["modules"]
            and p0[i]["models"] == p1[i]["models"]]
    c1_new = sum(1 for i in ids if i in p1 for r in p1[i]["verification"]["rounds"] if not r["llm_cached"])
    c1_shown = sum(1 for i in ids if i in p1 and p1[i].get("feedback", {}).get("shown"))
    iso = {"same_answers": len(same), "n": len(ids), "c1_new_verifier_calls": c1_new,
           "c1_requirements_with_feedback_shown": c1_shown,
           "c1_visible_items": m1.get("feedback_items_visible"),
           "pass": len(same) == len(ids) and c1_shown == 0}

    # 2. scores
    e0, e2 = evaluate(reqs, p0), evaluate(reqs, p2)
    q0 = {q["id"]: q for q in e0["per_question"]}
    q2 = {q["id"]: q for q in e2["per_question"]}
    d = [q2[i]["model_f1"] - q0[i]["model_f1"] for i in ids]
    w = wilcoxon(d)
    ds = [q2[i]["model_f1_strict"] - q0[i]["model_f1_strict"] for i in ids]
    ws = wilcoxon(ds)

    # 3. per requirement
    rows = []
    for i in ids:
        g = gold[i]
        ok = {g["main_module"], *g["accepted_modules"]}
        fb = p2.get(i, {}).get("feedback", {})
        shown = fb.get("shown", [])
        covered = any(s["module"] == g["main_module"] and s["decision"] == "confirm" for s in shown)
        mod0 = (p0.get(i, {}).get("modules") or [None])[0]
        mod2 = (p2.get(i, {}).get("modules") or [None])[0]
        rows.append({"id": i, "gold": g["main_module"], "c0": mod0, "c2": mod2,
                     "c0_ok": mod0 in ok, "c2_ok": mod2 in ok,
                     "change": ("fixed" if mod0 not in ok and mod2 in ok else
                                "broken" if mod0 in ok and mod2 not in ok else "same"),
                     "model_f1_c0": round(q0[i]["model_f1"], 4), "model_f1_c2": round(q2[i]["model_f1"], 4),
                     "model_f1_strict_c0": round(q0[i]["model_f1_strict"], 4),
                     "model_f1_strict_c2": round(q2[i]["model_f1_strict"], 4),
                     "covered": covered,
                     "feedback_modules": sorted({s["module"] for s in shown}),
                     "max_sim": max((s["sim"] for s in shown), default=None),
                     "injected": [x["module"] for x in fb.get("injected", [])],
                     "new_calls": sum(1 for r in p2.get(i, {}).get("verification", {}).get("rounds", [])
                                      if not r["llm_cached"])})
    by = {}
    for grp, sel in (("covered", [r for r in rows if r["covered"]]), ("not_covered", [r for r in rows if not r["covered"]])):
        n = len(sel)
        by[grp] = {"n": n, "c0_module_ok": sum(r["c0_ok"] for r in sel), "c2_module_ok": sum(r["c2_ok"] for r in sel),
                   "model_f1_c0": round(sum(r["model_f1_c0"] for r in sel) / n, 4) if n else None,
                   "model_f1_c2": round(sum(r["model_f1_c2"] for r in sel) / n, 4) if n else None,
                   "model_f1_strict_c0": round(sum(r["model_f1_strict_c0"] for r in sel) / n, 4) if n else None,
                   "model_f1_strict_c2": round(sum(r["model_f1_strict_c2"] for r in sel) / n, 4) if n else None}
    summary = {"version": VERSION, "date": str(date.today()), "llm_calls": 0, "split": a.split,
               "runs": {"C0": a.c0, "C1": a.c1, "C2": a.c2}, "missing": missing,
               "options_c0": {k: m0.get(k) for k in ("pools", "k_oca", "k_core", "verifier_prompt", "semantic_dir",
                                                     "snapshot", "llm")},
               "feedback_file": m2.get("feedback_file"), "project": m2.get("project"),
               "visible_items_c2": m2.get("feedback_items_visible"), "isolation": iso,
               "scores": {"C0": {k: e0["overall"][k] for k in METRICS}, "C2": {k: e2["overall"][k] for k in METRICS}},
               "model_f1_wins_ties_losses": [sum(x > 0 for x in d), sum(x == 0 for x in d), sum(x < 0 for x in d)],
               "wilcoxon_model_f1": w,
               "model_f1_strict_wins_ties_losses": [sum(x > 0 for x in ds), sum(x == 0 for x in ds),
                                                    sum(x < 0 for x in ds)],
               "wilcoxon_model_f1_strict": ws, "partial": bool(any(missing.values())), "groups": by,
               "fixed": [r["id"] for r in rows if r["change"] == "fixed"],
               "broken": [r["id"] for r in rows if r["change"] == "broken"],
               "injected": {r["id"]: r["injected"] for r in rows if r["injected"]},
               "c2_new_verifier_calls": sum(r["new_calls"] for r in rows), "per_requirement": rows}
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{VERSION}: split {a.split}, {len(ids)} requirements, 0 LLM calls")
    if any(missing.values()):
        print(f"  PARTIAL (--allow-partial): scored only the {len(ids)} requirements answered in all runs; "
              f"missing {missing}")
    print(f"Isolation (C1 = feedback of another project): same answers {iso['same_answers']}/{iso['n']}, "
          f"feedback shown {c1_shown}, new Verifier calls {c1_new} -> {'PASS' if iso['pass'] else 'FAIL'}")
    print(f"{'':4s}" + "".join(f"{k:>17s}" for k in METRICS))
    for k, e in (("C0", e0), ("C2", e2)):
        print(f"{k:4s}" + "".join(f"{e['overall'][m]:17.3f}" for m in METRICS))
    print(f"Model F1 C2 vs C0: wins/ties/losses {summary['model_f1_wins_ties_losses']}, Wilcoxon p = "
          f"{w['p_value']:.4f} ({w['method']})")
    print(f"Model F1 strict C2 vs C0: wins/ties/losses {summary['model_f1_strict_wins_ties_losses']}, Wilcoxon p = "
          f"{ws['p_value']:.4f} ({ws['method']})")
    for grp, v in by.items():
        print(f"  {grp:12s} n={v['n']:2d}  module right C0 {v['c0_module_ok']} -> C2 {v['c2_module_ok']}; "
              f"model F1 {v['model_f1_c0']} -> {v['model_f1_c2']}; strict {v['model_f1_strict_c0']} -> "
              f"{v['model_f1_strict_c2']}")
    print(f"Fixed {summary['fixed'] or '-'}; broken {summary['broken'] or '-'}; candidate added from feedback "
          f"{summary['injected'] or '-'}; new Verifier calls in C2 {summary['c2_new_verifier_calls']}")
    for r in rows:
        print(f"  {r['id']}: {r['c0']} -> {r['c2']} ({r['change']}), model F1 {r['model_f1_c0']} -> "
              f"{r['model_f1_c2']} (strict {r['model_f1_strict_c0']} -> {r['model_f1_strict_c2']}), feedback on {', '.join(r['feedback_modules']) or '-'} "
              f"(max sim {r['max_sim']}){' COVERED' if r['covered'] else ''}")
    print(f"Wrote {out}/summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
