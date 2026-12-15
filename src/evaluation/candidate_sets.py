"""
Candidate sets of the Verifier (experiment T3c of week 3, Internship 2; what-if of R-42, open question 22).
Compares full-pipeline runs P that differ only in the modules the Verifier judges. 0 LLM calls (reads predictions).

Variants (fixed before the run, HANDOFF 14.1):
  C3      top 3 of the Mapping ranking (current, D26)
  C3+dep  top 3 plus the OCA modules depending directly on an OCA module of the top 3
          (run_pipeline.py --candidate-rule top_dep; R-42: main module among the candidates 20/20)
  C5      top 5 (run_pipeline.py --candidates 5; R-42: 19/20, prompt about 2/3 longer)
Data: the 20 requirements of Internship 1 = dev set of Internship 2 (D36); not test results. Q06 and Q15 are the 2
known errors this experiment targets (R-42), so the rule demands 0 regressions and the choice is checked again on
the new test set.

Selection rule (written before the run): among the variants with 0 regressions against C3 (a regression: Hit@1
from 1 to 0, or a lower model F1), the highest mean model F1 of P (lenient, D28); ties: fewer candidates (shorter,
cheaper prompt), then C3. Also reported: leave-one-out (each requirement scored with the variant chosen on the 19
others), Wilcoxon against C3, main module among the round-1 candidates, prompt length, new Verifier calls, answers
read from the official cache, rounds, unverified answers, module changed by the Verifier.

Usage (after the runs of run_pipeline.py with --out-tag c3, c3dep, c5):
    python src/evaluation/candidate_sets.py --variant C3=data/runs/pfull_en_<DD>_all_run1_c3 \
        --variant C3+dep=data/runs/pfull_en_<DD>_all_run1_c3dep --variant C5=data/runs/pfull_en_<DD>_all_run1_c5
Output: data/quality/candidate_sets_<YYYYMMDD>[_<tag>]/ with per_question.csv, summary.json.
"""
import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import wilcoxon  # noqa: E402
from metrics import load_requirements, score_one  # noqa: E402

VERSION = "candsets-v0.1"
EPS = 1e-9


def load_run(path):
    p = Path(path)
    p = p / "predictions.json" if p.is_dir() else p
    return json.loads(p.read_text(encoding="utf-8"))


def per_item(req, it):
    s = score_one(req, it)
    v = it.get("verification") or {}
    r1 = (v.get("rounds") or [{}])[0]
    cands = r1.get("candidates") or []
    return {"hit@1": s["hit@1"], "model_f1": s["model_f1"], "model_f1_strict": s["model_f1_strict"],
            "model_p": s["model_p"], "model_r": s["model_r"], "module": (it.get("modules") or [None])[0],
            "models": it.get("models") or [], "n_candidates": len(cands), "candidates": cands,
            "main_in_candidates": float(req["main_module"] in cands),
            "prompt_chars": r1.get("prompt_chars"), "rounds": len(v.get("rounds") or []),
            "verified": float(bool(v.get("verified"))), "changed_module": float(bool(v.get("changed_module"))),
            "new_calls": v.get("llm_calls", 0), "verdict": (v.get("rounds") or [{}])[-1].get("verdict")}


def regressions(per, base, ids):
    return [i for i in ids if (base[i]["hit@1"] and not per[i]["hit@1"]) or per[i]["model_f1"] < base[i]["model_f1"] - EPS]


def mean(per, ids, key):
    vals = [per[i][key] for i in ids if per[i][key] is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def choose(scores, ids, baseline):
    """Variant chosen on ids: 0 regressions against the baseline, then the highest mean model F1, then fewer
    candidates, then the baseline."""
    best = None
    for name, per in scores.items():
        if regressions(per, scores[baseline], ids):
            continue
        key = (round(sum(per[i]["model_f1"] for i in ids), 9), -sum(per[i]["n_candidates"] for i in ids),
               name == baseline)
        if best is None or key > best[0]:
            best = (key, name)
    return best[1] if best else baseline


def analyse(reqs, runs, baseline="C3"):
    """runs: name -> predictions dict. Returns per-question rows and the summary."""
    scores, info = {}, {}
    for name, run in runs.items():
        items = {it["id"]: it for it in run["items"]}
        scores[name] = {i: per_item(reqs[i], it) for i, it in items.items() if i in reqs}
        info[name] = {"n_items": len(items), "stopped": run.get("stopped"), "date": run.get("date"),
                      "candidates": run.get("candidates"), "candidate_rule": run.get("candidate_rule", "top"),
                      "llm_calls_verifier": run.get("llm_calls_verifier"),
                      "answers_from_readonly_cache": run.get("verifier_answers_from_readonly_cache"),
                      "params_file": run.get("params_file")}
    if baseline not in scores:
        raise SystemExit(f"baseline {baseline} is not among the variants {list(scores)}")
    ids = sorted(set.intersection(*(set(s) for s in scores.values())))
    missing = {n: sorted(set(reqs) - set(s)) for n, s in scores.items()}
    complete = all(not m for m in missing.values()) and all(not i["stopped"] for i in info.values())
    base = scores[baseline]
    variants = {}
    for name, per in scores.items():
        w = wilcoxon([per[i]["model_f1"] - base[i]["model_f1"] for i in ids])
        variants[name] = {
            **info[name], "n_compared": len(ids), "sum_hit@1": sum(per[i]["hit@1"] for i in ids),
            **{k: mean(per, ids, k) for k in ("hit@1", "model_p", "model_r", "model_f1", "model_f1_strict",
                                              "n_candidates", "prompt_chars")},
            "sum_main_in_candidates": sum(per[i]["main_in_candidates"] for i in ids),
            "sum_round2": sum(per[i]["rounds"] > 1 for i in ids),
            "sum_unverified": sum(not per[i]["verified"] for i in ids),
            "sum_changed_module": sum(per[i]["changed_module"] for i in ids),
            "candidate_sets_differ_from_baseline": sum(per[i]["candidates"] != base[i]["candidates"] for i in ids),
            "regressions_vs_baseline": regressions(per, base, ids),
            "gains_vs_baseline": [i for i in ids if per[i]["model_f1"] > base[i]["model_f1"] + EPS
                                  or (per[i]["hit@1"] and not base[i]["hit@1"])],
            "wilcoxon_model_f1_vs_baseline": w}
    chosen = choose(scores, ids, baseline)
    loo_choice = {i: choose(scores, [j for j in ids if j != i], baseline) for i in ids}
    loo = {i: scores[loo_choice[i]][i] for i in ids}
    rows = []
    for i in ids:
        r = {"id": i, "split": reqs[i].get("split"), "main_module": reqs[i]["main_module"], "loo_variant": loo_choice[i]}
        for name, per in scores.items():
            x = per[i]
            r.update({f"{name}_module": x["module"], f"{name}_hit1": x["hit@1"], f"{name}_f1": round(x["model_f1"], 4),
                      f"{name}_f1_strict": round(x["model_f1_strict"], 4), f"{name}_models": ";".join(x["models"]),
                      f"{name}_candidates": ";".join(x["candidates"]), f"{name}_prompt_chars": x["prompt_chars"],
                      f"{name}_rounds": x["rounds"], f"{name}_verdict": x["verdict"]})
        rows.append(r)
    summary = {"version": VERSION, "baseline": baseline, "complete": complete, "missing": missing,
               "n_compared": len(ids), "variants": variants, "chosen_on_20": chosen,
               "selection_rule": "0 regressions vs the baseline (Hit@1 1 -> 0 or lower model F1), then the highest "
                                 "mean model F1 (lenient), then fewer candidates, then the baseline",
               "leave_one_out": {"variants_chosen": {n: sum(1 for i in ids if loo_choice[i] == n) for n in scores},
                                 "sum_hit@1": sum(loo[i]["hit@1"] for i in ids),
                                 **{k: mean(loo, ids, k) for k in ("model_f1", "model_f1_strict")},
                                 "regressions_vs_baseline": regressions(loo, base, ids),
                                 "wilcoxon_model_f1_vs_baseline": wilcoxon([loo[i]["model_f1"] - base[i]["model_f1"]
                                                                            for i in ids])},
               "note": "20 requirements of Internship 1 used as dev set of Internship 2 (D36); not test results"}
    return rows, summary


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compare Verifier candidate sets (T3c)")
    ap.add_argument("--variant", action="append", required=True, help="NAME=run folder or predictions.json")
    ap.add_argument("--baseline", default="C3")
    ap.add_argument("--requirements", default="data/eval/requirements_v0.csv")
    ap.add_argument("--tag", default="")
    ap.add_argument("--quality-root", default="data/quality")
    args = ap.parse_args(argv)
    reqs = {r["id"]: r for r in load_requirements(ROOT / args.requirements, "all")}
    runs = {}
    for spec in args.variant:
        name, path = spec.split("=", 1)
        runs[name] = load_run(path if Path(path).is_absolute() else ROOT / path)
    rows, summary = analyse(reqs, runs, args.baseline)
    summary["date"] = f"{date.today():%Y%m%d}"
    summary["inputs"] = dict(s.split("=", 1) for s in args.variant)
    out = ROOT / args.quality_root / (f"candidate_sets_{date.today():%Y%m%d}" + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "per_question.csv", rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    print(f"{VERSION}: {summary['n_compared']} requirements compared, baseline {args.baseline}"
          f"{'' if summary['complete'] else ' (INCOMPLETE: ' + json.dumps(summary['missing']) + ')'}")
    print(f"{'variant':>8} | Hit@1 | model F1 | F1 strict | main in cands | cands | prompt chars | round 2 | "
          f"unverified | new calls | from official cache | regressions")
    for name, v in summary["variants"].items():
        print(f"{name:>8} | {v['sum_hit@1']:>2.0f}/{v['n_compared']} | {v['model_f1']:.4f}   | {v['model_f1_strict']:.4f}    | "
              f"{v['sum_main_in_candidates']:>6.0f}        | {v['n_candidates']:>5} | {v['prompt_chars']:>12} | "
              f"{v['sum_round2']:>7} | {v['sum_unverified']:>10} | {v['llm_calls_verifier']!s:>9} | "
              f"{v['answers_from_readonly_cache']!s:>19} | {';'.join(v['regressions_vs_baseline']) or '-'}")
    for name, v in summary["variants"].items():
        if name != args.baseline:
            w = v["wilcoxon_model_f1_vs_baseline"]
            print(f"  {name} vs {args.baseline}: gains {';'.join(v['gains_vs_baseline']) or '-'}; Wilcoxon model F1 "
                  f"W+ {w['w_plus']}, W- {w['w_minus']}, n {w['n_nonzero']}, p {w['p_value']:.4f}")
    lo = summary["leave_one_out"]
    print(f"Selection rule: {summary['selection_rule']}")
    print(f"Chosen on the {summary['n_compared']} requirements: {summary['chosen_on_20']}; leave-one-out: "
          f"{lo['variants_chosen']}, model F1 {lo['model_f1']}, regressions {lo['regressions_vs_baseline'] or '-'}")
    if not summary["complete"]:
        print("Not every run is complete: rerun the missing variant after the quota resets, then run this again.")
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"Saved to: {shown}")
    return summary


if __name__ == "__main__":
    main()
