"""
Sensitivity of the Mapping score to the weight of the coverage term (experiment T3a of week 3, Internship 2;
R-44, open question 16, decision D36). 0 LLM calls.

The frozen Mapping Agent (params_final_en.json) scores every installed module m with
    score(m) = alpha * sim(q, m) + beta * cov(q, m) + gamma * prox(m),   beta = 0.5, cov = Ochiai.
R-44 found, only by re-ranking the stored top 10, that dropping cov (beta = 0) put the main module first in 16/20
requirements instead of 14/20. This script measures it properly: the features of all 67 modules are recomputed with
the Mapping code (features, decide, rank_models) from the cached LLM analyses (run 1) and the embedding cache,
then each predefined beta is applied. Nothing else changes (Ochiai, gamma 0.25, m = 4 models, D37).

Variants (fixed before the run, HANDOFF 14.1): beta in {0, 0.25, 0.5 (current)}.
Data: the 20 requirements of Internship 1 = dev set of Internship 2 (D36). These are NOT test results: the 20
requirements were already seen in Internship 1 (R-42, R-44), so any gain is preliminary evidence only.

Selection rule (written before the run):
  - choose(ids): most module Hit@1 (main or accepted module first, metrics.py), then the highest mean model F1
    (lenient, main metric D28), then the current beta (ties keep the frozen configuration), then the larger beta.
  - leave-one-out: each requirement is scored with the beta chosen on the 19 others.
  - Change beta only if leave-one-out gains at least 2 requirements on module Hit@1 over beta = 0.5 AND the
    leave-one-out mean model F1 (P-V, lenient) is not lower than with beta = 0.5. Otherwise keep beta = 0.5 and report
    the results as a sensitivity analysis.
Also reported: main module first, main module in the top 3 and top 5 (Verifier candidates, T3c), MRR, model F1
strict, regressions (right with 0.5, wrong with the variant) per requirement, Wilcoxon (D28) against 0.5, the
requirements below tau (they call the Collector in the loop) and the Verifier candidate sets (top 3) that change
(each change costs a new Verifier call in T3c).

Usage (Minh's machine, Neo4j, Odoo database and the caches of data/cache, data/mapping/llm; 0 LLM calls):
    python src/mapping/cov_weight.py [--tag x]
Output: data/quality/cov_weight_<YYYYMMDD>[_<tag>]/ with per_question.csv, variants.csv, summary.json.
"""
import csv
import json
import math
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
from analyze import Analyzer  # noqa: E402
from compare import wilcoxon  # noqa: E402
from mapping_agent import Params, build_parser, decide, features, load_resources  # noqa: E402
from metrics import load_requirements, score_one  # noqa: E402

VERSION = "covweight-v0.1"
BETAS = [0.0, 0.25, 0.5]
CURRENT = 0.5
MIN_GAIN = 2                       # leave-one-out Hit@1 gain needed to change beta
STORED_PV = ["data/runs/pv_en_20261128_test_run1/predictions.json",
             "data/runs/pv_en_20261126_dev_run1/predictions.json"]
METRICS = ["hit@1", "hit@3", "mrr", "main_first", "main_top3", "main_top5", "model_p", "model_r", "model_f1",
           "model_f1_strict", "below_tau"]


def load_stored(files=None, root=ROOT):
    items = {}
    for f in (STORED_PV if files is None else files):
        p = root / f
        if p.is_file():
            for it in json.loads(p.read_text(encoding="utf-8"))["items"]:
                items.setdefault(it["id"], it)
    return items


def evaluate_decision(req, dec, n_cand=3):
    """Scores of one Mapping decision (P-V answer: top module, its top m models) for one requirement."""
    s = score_one(req, dec)
    ranking = dec["module_ranking"]
    main_rank = ranking.index(req["main_module"]) + 1 if req["main_module"] in ranking else None
    top = dec["top_modules"][0]["score"] if dec.get("top_modules") else None
    return {"module": dec["modules"][0] if dec["modules"] else None, "models": list(dec["models"]),
            "top_score": top, "main_rank": main_rank,
            "hit@1": s["hit@1"], "hit@3": s["hit@3"], "mrr": s["mrr"],
            "main_first": float(main_rank == 1), "main_top3": float(main_rank is not None and main_rank <= 3),
            "main_top5": float(main_rank is not None and main_rank <= 5),
            "model_p": s["model_p"], "model_r": s["model_r"], "model_f1": s["model_f1"],
            "model_f1_strict": s["model_f1_strict"], "below_tau": float(bool(dec["low_confidence"])),
            "candidates": ranking[:n_cand]}


def total(per, ids, key):
    return sum(per[i][key] for i in ids)


def mean(per, ids, key):
    return round(sum(per[i][key] for i in ids) / len(ids), 4) if ids else None


def choose(scores, ids, current=CURRENT):
    """Beta chosen on the requirements ids: Hit@1, then mean model F1, then the current beta, then the larger."""
    best = None
    for b, per in scores.items():
        key = (total(per, ids, "hit@1"), round(sum(per[i]["model_f1"] for i in ids), 9), b == current, b)
        if best is None or key > best[0]:
            best = (key, b)
    return best[1]


def tau_rule(per, ids):
    """Rule of D26 applied to all 20 requirements: lowest top score among correct answers, rounded down to 0.05."""
    vals = [per[i]["top_score"] for i in ids if per[i]["hit@1"] and per[i]["top_score"] is not None]
    return math.floor(min(vals) / 0.05 + 1e-9) * 0.05 if vals else None


def analyse(reqs, scores, current=CURRENT, min_gain=MIN_GAIN):
    """scores: beta -> id -> evaluate_decision(). Returns per-question rows, variant rows, summary."""
    ids = sorted(next(iter(scores.values())))
    cur = scores[current]
    loo_beta = {i: choose(scores, [j for j in ids if j != i], current) for i in ids}
    loo = {i: scores[loo_beta[i]][i] for i in ids}
    best = choose(scores, ids, current)

    variants = []
    for b, per in scores.items():
        row = {"beta": b, "n": len(ids), **{f"sum_{k}": total(per, ids, k) for k in
                                            ("hit@1", "main_first", "main_top3", "main_top5", "below_tau")},
               **{k: mean(per, ids, k) for k in ("hit@1", "hit@3", "mrr", "model_p", "model_r", "model_f1",
                                                 "model_f1_strict")}}
        row["regressions_vs_current"] = ";".join(i for i in ids if cur[i]["hit@1"] and not per[i]["hit@1"])
        row["gains_vs_current"] = ";".join(i for i in ids if per[i]["hit@1"] and not cur[i]["hit@1"])
        row["module_changed"] = sum(per[i]["module"] != cur[i]["module"] for i in ids)
        row["candidates_changed"] = sum(per[i]["candidates"] != cur[i]["candidates"] for i in ids)
        row["tau_rule_20"] = tau_rule(per, ids)
        w = wilcoxon([per[i]["model_f1"] - cur[i]["model_f1"] for i in ids])
        row.update(wilcoxon_f1_n=w["n_nonzero"], wilcoxon_f1_wplus=w["w_plus"], wilcoxon_f1_wminus=w["w_minus"],
                   wilcoxon_f1_p=round(w["p_value"], 4))
        variants.append(row)

    rows = []
    for i in ids:
        r = {"id": i, "split": reqs[i].get("split"), "main_module": reqs[i]["main_module"],
             "accepted_modules": ";".join(reqs[i]["accepted_modules"]), "loo_beta": loo_beta[i]}
        for b, per in scores.items():
            x = per[i]
            tag = f"b{b:g}"
            r.update({f"{tag}_module": x["module"], f"{tag}_score": x["top_score"], f"{tag}_main_rank": x["main_rank"],
                      f"{tag}_hit1": x["hit@1"], f"{tag}_f1": round(x["model_f1"], 4),
                      f"{tag}_f1_strict": round(x["model_f1_strict"], 4), f"{tag}_below_tau": x["below_tau"],
                      f"{tag}_models": ";".join(x["models"]), f"{tag}_candidates": ";".join(x["candidates"])})
        rows.append(r)

    gain = total(loo, ids, "hit@1") - total(cur, ids, "hit@1")
    f1_ok = mean(loo, ids, "model_f1") >= mean(cur, ids, "model_f1") - 1e-9
    change = gain >= min_gain and f1_ok and best != current
    w_hit = wilcoxon([loo[i]["hit@1"] - cur[i]["hit@1"] for i in ids])
    w_f1 = wilcoxon([loo[i]["model_f1"] - cur[i]["model_f1"] for i in ids])
    summary = {
        "n_requirements": len(ids), "betas": list(scores), "current_beta": current,
        "best_beta_on_20": best,
        "leave_one_out": {"betas_chosen": {f"{b:g}": sum(1 for i in ids if loo_beta[i] == b) for b in scores},
                          "sum_hit@1": total(loo, ids, "hit@1"), "sum_main_first": total(loo, ids, "main_first"),
                          **{k: mean(loo, ids, k) for k in ("hit@1", "mrr", "model_f1", "model_f1_strict")},
                          "regressions_vs_current": [i for i in ids if cur[i]["hit@1"] and not loo[i]["hit@1"]],
                          "gains_vs_current": [i for i in ids if loo[i]["hit@1"] and not cur[i]["hit@1"]],
                          "wilcoxon_hit@1_vs_current": w_hit, "wilcoxon_model_f1_vs_current": w_f1},
        "decision_rule": (f"change beta only if leave-one-out gains >= {min_gain} requirements on module Hit@1 over "
                          f"beta = {current:g} and the leave-one-out mean model F1 (lenient) is not lower"),
        "decision": {"hit@1_gain": gain, "model_f1_not_lower": f1_ok, "change_beta": change,
                     "beta_for_internship2": best if change else current},
    }
    return rows, variants, summary


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(argv=None, embed_fn=None, llm_fn=None, pg=None):
    ap = build_parser()
    ap.set_defaults(params="data/mapping/params_final_en.json")
    ap.add_argument("--tag", default="")
    ap.add_argument("--quality-root", default="data/quality")
    args = ap.parse_args(argv)
    p = Params(**json.loads((ROOT / args.params).read_text())["params"])
    res, embed = load_resources(args.source, args.snapshot, args.semantic_dir, args.collected_dir, args.cache_dir,
                                embed_fn, pg)
    an = Analyzer("none" if args.dry_llm else args.llm, args.llm_model, args.run, args.llm_cache, 0, llm_fn)
    reqs = {r["id"]: r for r in load_requirements(args.requirements, "all")}
    stored = load_stored()
    scores = {b: {} for b in BETAS}
    reproduced, compared = 0, 0
    for i, r in sorted(reqs.items()):
        text = r[f"requirement_{args.lang}"]
        analysis, _ = an.analyze(i, args.lang, text)            # max_calls = 0: cache only
        feat = features(res, text, analysis, p)                  # beta does not enter the features
        for b in BETAS:
            dec = decide(feat, replace(p, beta=b), res.g)
            scores[b][i] = evaluate_decision(r, dec)
            if b == p.beta and i in stored:
                compared += 1
                reproduced += (stored[i]["modules"][:1] == dec["modules"][:1] and stored[i]["models"] == dec["models"])
    if p.beta not in scores:
        raise SystemExit(f"the frozen beta {p.beta} is not one of the variants {BETAS}")
    rows, variants, summary = analyse(reqs, scores, current=p.beta)
    summary.update({"version": VERSION, "date": f"{date.today():%Y%m%d}", "params": args.params,
                    "fixed_params": {k: getattr(p, k) for k in ("alpha", "gamma", "cov", "k_modules", "m_models",
                                                                 "tau")},
                    "graph_source": res.g.source, "llm_cache_run": args.run, "llm_calls": an.calls,
                    "new_embeddings": embed.new,
                    "reproduces_stored_pv": {"reproduced": reproduced, "compared": compared},
                    "note": "20 requirements of Internship 1 used as dev set of Internship 2 (D36); not test results"})
    out = ROOT / args.quality_root / (f"cov_weight_{date.today():%Y%m%d}" + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "per_question.csv", rows)
    write_csv(out / "variants.csv", variants)
    summary["variants"] = variants
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    print(f"{VERSION}: graph {res.g.source}, params {args.params}, LLM calls {an.calls} (cache only), "
          f"new embeddings {embed.new}")
    print(f"beta = {p.beta:g} reproduces the stored P-V predictions (module and models): {reproduced}/{compared}")
    print(f"{'beta':>5} | Hit@1 | main 1st | main top3 | main top5 |  MRR   | model F1 | F1 strict | below tau | "
          f"changed module | changed top 3 | regressions")
    for v in variants:
        print(f"{v['beta']:>5g} | {v['sum_hit@1']:>2.0f}/{v['n']} | {v['sum_main_first']:>5.0f}    | "
              f"{v['sum_main_top3']:>6.0f}    | {v['sum_main_top5']:>6.0f}    | {v['mrr']:.4f} | {v['model_f1']:.4f}   | "
              f"{v['model_f1_strict']:.4f}    | {v['sum_below_tau']:>5.0f}     | {v['module_changed']:>8}       | "
              f"{v['candidates_changed']:>7}       | {v['regressions_vs_current'] or '-'}")
    print(f"tau {p.tau:g} in use; tau by the D26 rule on the 20 requirements: "
          + ", ".join(f"beta {v['beta']:g}: {v['tau_rule_20'] if v['tau_rule_20'] is None else round(v['tau_rule_20'], 2)}"
                      for v in variants))
    lo, d = summary["leave_one_out"], summary["decision"]
    print(f"Best beta on the 20 requirements: {summary['best_beta_on_20']:g}")
    print(f"Leave-one-out: Hit@1 {lo['sum_hit@1']:.0f}/{summary['n_requirements']}, model F1 {lo['model_f1']}, "
          f"betas chosen {lo['betas_chosen']}; Wilcoxon model F1 vs beta {p.beta:g}: "
          f"n {lo['wilcoxon_model_f1_vs_current']['n_nonzero']}, p {lo['wilcoxon_model_f1_vs_current']['p_value']:.4f}")
    print(f"Decision rule: {summary['decision_rule']}")
    print(f"  Hit@1 gain {d['hit@1_gain']:+.0f}, model F1 not lower: {d['model_f1_not_lower']} -> "
          f"{'CHANGE' if d['change_beta'] else 'KEEP'} beta = {d['beta_for_internship2']:g}")
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"Saved to: {shown}")
    return summary


if __name__ == "__main__":
    main()
