"""
Dynamic number of returned models (feedback G1 of the supervisor: too many or too few suggestions). 0 LLM calls.

The frozen Mapping Agent returns a fixed number of models (m = 4) of the chosen module, ranked by
    rel(x) = cos(query, x) + lam_entry [x is a query object] + lam_function [x in an entry function]
             - delegated_penalty [x only gets fields through _inherits]          (mapping_agent.rank_models)
This script tests a relative cut instead: keep the best model, then every model with rel >= r * rel(best), at most
m_max models (rel(best) <= 0: keep the best model only). r = 1 keeps the ties of the best model only; r = 0 with
m_max = 4 is the fixed rule (when every rel is positive), so the family contains the frozen choice.

How (decision D36, Minh chose 30/11):
  - rel is recomputed for EVERY model of the footprint with the Mapping code (features, decide, rank_models) from the
    cached LLM analyses (run 1) and the embedding cache: no LLM call. The frozen parameters (params_final_en.json)
    choose the module; a check reports whether the fixed m = 4 reproduces the stored P-V models (20/20 expected on
    Minh's machine; the sandbox uses fake embeddings).
  - The 20 requirements of Internship 1 are the dev set of Internship 2 (the new test set comes in week 6): the rule
    is chosen on the 20 requirements, and leave-one-out (each requirement scored with the rule chosen on the 19
    others) shows how stable the choice is. These are NOT test results.
  - Configurations: P-V (module chosen by Mapping) and P-module (module chosen by P after the Verifier, models cut
    by the Mapping rel), compared with the fixed m = 4 and, for P, with the models the Verifier chose.
  - Objective: mean model F1 (lenient, main metric D28); ties: strict F1, then fewer models, then larger r, then
    the loosest cap. Also reported with the strict F1 first (accepted models count as wrong), because the lenient
    precision does not penalise extra acceptable models, i.e. the "too many suggestions" of G1.

Usage (Minh's machine, Neo4j and the caches of data/cache, data/mapping/llm; 0 LLM calls):
    python src/mapping/dynamic_models.py [--source neo4j] [--tag x]
Output: data/quality/dynamic_models_<YYYYMMDD>[_<tag>]/ with grid.csv, per_question.csv, summary.json.
"""
import csv
import itertools
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
from analyze import Analyzer  # noqa: E402
from compare import wilcoxon  # noqa: E402
from mapping_agent import Params, build_parser, decide, features, load_resources, rank_models  # noqa: E402
from metrics import load_requirements, score_one  # noqa: E402

VERSION = "dynmodels-v0.1"
R_GRID = [0.0, 0.5, 0.6, 0.65] + [round(0.70 + 0.025 * i, 3) for i in range(13)]   # 0 = cap only (fixed m)
M_MAX_GRID = [2, 3, 4, 5, 6, 8, None]                               # None = no cap
FIXED_M = [1, 2, 3, 4, 5, 6, 8]
STORED = {
    "P-V": ["data/runs/pv_en_20261128_test_run1/predictions.json", "data/runs/pv_en_20261126_dev_run1/predictions.json"],
    "P": ["data/runs/pfull_en_20261128_test_run1/predictions.json",
          "data/runs/pfull_en_20261126_dev_run1/predictions.json"],
}
METRICS = ["model_p", "model_r", "model_f1", "model_p_strict", "model_f1_strict"]


def cut(rows, r, m_max):
    """rows sorted by rel (best first). Keep the best, then rel >= r * best, at most m_max."""
    if not rows:
        return []
    best = rows[0]["rel"]
    if best <= 0:
        return [rows[0]["model"]]
    kept = [x["model"] for x in rows if x["rel"] >= r * best - 1e-12]
    return kept[:m_max] if m_max else kept


def load_stored(spec, root=ROOT):
    out = {}
    for cfg, files in spec.items():
        items = {}
        for f in files:
            p = root / f
            if p.is_file():
                for it in json.loads(p.read_text(encoding="utf-8"))["items"]:
                    items.setdefault(it["id"], it)
        out[cfg] = items
    return out


def score_models(req, module, models):
    s = score_one(req, {"module_ranking": [module], "modules": [module], "models": models})
    return {k: s[k] for k in METRICS} | {"n_models": len(models)}


def mean(rows, key):
    return round(sum(r[key] for r in rows) / len(rows), 4) if rows else None


def rule_key(rule):
    return f"r={rule[0]:.3f},m_max={rule[1] or 'all'}"


def choose(rule_scores, ids, objective="lenient"):
    """Best rule on the requirements `ids`. lenient: mean lenient F1, then strict F1; strict: the reverse.
    Then fewer models, larger r, the loosest cap (a cap that changes nothing is not kept)."""
    if not ids:
        return None
    best = None
    for rule, per in rule_scores.items():
        rows = [per[i] for i in ids]
        f1s = (mean(rows, "model_f1"), mean(rows, "model_f1_strict"))
        key = ((f1s if objective == "lenient" else f1s[::-1]) + (-mean(rows, "n_models"), rule[0],
                                                                   (rule[1] or 99)))
        if best is None or key > best[0]:
            best = (key, rule)
    return best[1]


def analyse(reqs, rows_by_cfg, stored):
    """rows_by_cfg: cfg -> id -> (module, ranked model rows). Returns grid, per-question rows, summary."""
    rules = list(itertools.product(R_GRID, M_MAX_GRID))
    grid, per_q, summary = [], [], {"configs": {}}
    for cfg, by_id in rows_by_cfg.items():
        ids = sorted(by_id)
        fixed = {m: {i: score_models(reqs[i], by_id[i][0], [x["model"] for x in by_id[i][1][:m]]) for i in ids}
                 for m in FIXED_M}
        dyn = {rule: {i: score_models(reqs[i], by_id[i][0], cut(by_id[i][1], *rule)) for i in ids} for rule in rules}
        for m, per in fixed.items():
            grid.append({"config": cfg, "rule": f"fixed m={m}", "r": None, "m_max": m,
                         **{k: mean(list(per.values()), k) for k in METRICS + ["n_models"]}})
        for rule, per in dyn.items():
            grid.append({"config": cfg, "rule": rule_key(rule), "r": rule[0], "m_max": rule[1] or "all",
                         **{k: mean(list(per.values()), k) for k in METRICS + ["n_models"]}})
        best = choose(dyn, ids)
        loo = {i: choose(dyn, [j for j in ids if j != i]) or best for i in ids}
        best_s = choose(dyn, ids, "strict")
        loo_s = {i: choose(dyn, [j for j in ids if j != i], "strict") or best_s for i in ids}
        base = fixed[4]
        rows = []
        for i in ids:
            row = {"config": cfg, "id": i, "split": reqs[i].get("split"), "module": by_id[i][0],
                   "n_footprint_models": len(by_id[i][1]),
                   "fixed4_models": ";".join(x["model"] for x in by_id[i][1][:4]),
                   "fixed4_f1": base[i]["model_f1"], "fixed4_f1_strict": base[i]["model_f1_strict"],
                   "best_rule": rule_key(best), "best_models": ";".join(cut(by_id[i][1], *best)),
                   "best_n": dyn[best][i]["n_models"], "best_f1": dyn[best][i]["model_f1"],
                   "best_f1_strict": dyn[best][i]["model_f1_strict"],
                   "loo_rule": rule_key(loo[i]), "loo_n": dyn[loo[i]][i]["n_models"],
                   "loo_f1": dyn[loo[i]][i]["model_f1"], "loo_f1_strict": dyn[loo[i]][i]["model_f1_strict"],
                   "best_strict_rule": rule_key(best_s), "best_strict_models": ";".join(cut(by_id[i][1], *best_s)),
                   "loo_strict_rule": rule_key(loo_s[i]), "loo_strict_n": dyn[loo_s[i]][i]["n_models"],
                   "loo_strict_f1": dyn[loo_s[i]][i]["model_f1"],
                   "loo_strict_f1_strict": dyn[loo_s[i]][i]["model_f1_strict"]}
            if cfg == "P-module" and i in stored.get("P", {}):
                s = score_models(reqs[i], by_id[i][0], stored["P"][i].get("models") or [])
                row.update(verifier_models=";".join(stored["P"][i].get("models") or []),
                           verifier_n=s["n_models"], verifier_f1=s["model_f1"], verifier_f1_strict=s["model_f1_strict"])
            rows.append(row)
        per_q.extend(rows)

        def block(per):
            vals = list(per.values()) if isinstance(per, dict) else per
            return {k: mean(vals, k) for k in METRICS + ["n_models"]}
        loo_rows = [dyn[loo[i]][i] for i in ids]
        ties = sum(1 for rule in rules if
                   (mean(list(dyn[rule].values()), "model_f1"), mean(list(dyn[rule].values()), "model_f1_strict"))
                   == (mean(list(dyn[best].values()), "model_f1"), mean(list(dyn[best].values()), "model_f1_strict")))
        c = {"n_requirements": len(ids), "fixed": {f"m={m}": block(per) for m, per in fixed.items()},
             "best_rule": {"r": best[0], "m_max": best[1] or "all", **block(dyn[best]),
                           "rules_with_same_f1": ties},
             "leave_one_out": {**block(loo_rows), "rules_chosen": dict(sorted(
                 {rule_key(r): sum(1 for i in ids if loo[i] == r) for r in set(loo.values())}.items()))},
             "best_rule_strict_objective": {"r": best_s[0], "m_max": best_s[1] or "all", **block(dyn[best_s])},
             "leave_one_out_strict_objective": {**block([dyn[loo_s[i]][i] for i in ids]), "rules_chosen": dict(sorted(
                 {rule_key(r): sum(1 for i in ids if loo_s[i] == r) for r in set(loo_s.values())}.items()))},
             "wilcoxon_loo_strict_vs_fixed4_strict_f1": wilcoxon(
                 [dyn[loo_s[i]][i]["model_f1_strict"] - base[i]["model_f1_strict"] for i in ids]),
             "wilcoxon_loo_vs_fixed4": {
                 "model_f1": wilcoxon([dyn[loo[i]][i]["model_f1"] - base[i]["model_f1"] for i in ids]),
                 "model_f1_strict": wilcoxon([dyn[loo[i]][i]["model_f1_strict"] - base[i]["model_f1_strict"]
                                              for i in ids])},
             "n_models_distribution_best": dict(sorted(st_counts(dyn[best][i]["n_models"] for i in ids).items()))}
        if cfg == "P-module":
            vr = [r for r in rows if "verifier_f1" in r]
            c["verifier_models"] = {"model_f1": mean(vr, "verifier_f1"), "model_f1_strict": mean(vr, "verifier_f1_strict"),
                                    "n_models": mean(vr, "verifier_n"), "n": len(vr)}
        summary["configs"][cfg] = c
    return grid, per_q, summary


def st_counts(values):
    out = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return out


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
    res, _ = load_resources(args.source, args.snapshot, args.semantic_dir, args.collected_dir, args.cache_dir,
                            embed_fn, pg)
    an = Analyzer("none" if args.dry_llm else args.llm, args.llm_model, args.run, args.llm_cache, 0, llm_fn)
    reqs = {r["id"]: r for r in load_requirements(args.requirements, "all")}
    stored = load_stored(STORED)
    rows_by_cfg = {"P-V": {}, "P-module": {}}
    reproduced, compared = 0, 0
    for i, r in sorted(reqs.items()):
        text = r[f"requirement_{args.lang}"]
        analysis, _ = an.analyze(i, args.lang, text)            # max_calls = 0: cache only
        feat = features(res, text, analysis, p)
        dec = decide(feat, p, res.g)
        mod = dec["modules"][0]
        ranked = rank_models(feat, mod, p)
        rows_by_cfg["P-V"][i] = (mod, ranked)
        if i in stored["P-V"]:
            compared += 1
            reproduced += (stored["P-V"][i]["modules"][:1] == [mod]
                           and stored["P-V"][i]["models"] == [x["model"] for x in ranked[:p.m_models]])
        pmod = (stored["P"].get(i, {}).get("modules") or [mod])[0]
        rows_by_cfg["P-module"][i] = (pmod, rank_models(feat, pmod, p))
    grid, per_q, summary = analyse(reqs, rows_by_cfg, stored)
    summary.update({"version": VERSION, "date": f"{date.today():%Y%m%d}", "params": args.params,
                    "graph_source": res.g.source, "llm_cache_run": args.run, "llm_calls": an.calls,
                    "reproduces_stored_pv": {"reproduced": reproduced, "compared": compared},
                    "grid": {"r": R_GRID, "m_max": [m or "all" for m in M_MAX_GRID], "fixed_m": FIXED_M},
                    "objective": "mean model F1 (lenient); ties: strict F1, fewer models, larger r",
                    "note": "20 requirements of Internship 1 used as dev set of Internship 2 (D36); not test results"})
    out = ROOT / args.quality_root / (f"dynamic_models_{date.today():%Y%m%d}" + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "grid.csv", grid)
    write_csv(out / "per_question.csv", per_q)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    print(f"{VERSION}: graph {res.g.source}, params {args.params}, LLM calls {an.calls} (cache only)")
    print(f"Fixed m = {p.m_models} reproduces the stored P-V predictions: {reproduced}/{compared}")
    for cfg, c in summary["configs"].items():
        f4, b, lo = c["fixed"]["m=4"], c["best_rule"], c["leave_one_out"]
        print(f"[{cfg}] fixed m=4: F1 {f4['model_f1']} (strict {f4['model_f1_strict']}), P {f4['model_p']}, "
              f"R {f4['model_r']}, models {f4['n_models']}")
        print(f"    best r={b['r']}, m_max={b['m_max']}: F1 {b['model_f1']} (strict {b['model_f1_strict']}), "
              f"P {b['model_p']}, R {b['model_r']}, models {b['n_models']} ({b['rules_with_same_f1']} rules tie)")
        w = c["wilcoxon_loo_vs_fixed4"]["model_f1"]
        print(f"    leave-one-out: F1 {lo['model_f1']} (strict {lo['model_f1_strict']}), models {lo['n_models']}; "
              f"vs fixed m=4: W+ {w['w_plus']}, W- {w['w_minus']}, n {w['n_nonzero']}, p {w['p_value']:.4f}")
        bs, ls = c["best_rule_strict_objective"], c["leave_one_out_strict_objective"]
        ws = c["wilcoxon_loo_strict_vs_fixed4_strict_f1"]
        print(f"    strict objective: best r={bs['r']}, m_max={bs['m_max']}: strict F1 {bs['model_f1_strict']} "
              f"(lenient {bs['model_f1']}), models {bs['n_models']}; leave-one-out strict F1 {ls['model_f1_strict']}, "
              f"models {ls['n_models']}; vs fixed m=4: n {ws['n_nonzero']}, p {ws['p_value']:.4f}")
        if "verifier_models" in c:
            v = c["verifier_models"]
            print(f"    models chosen by the Verifier (P): F1 {v['model_f1']} (strict {v['model_f1_strict']}), "
                  f"models {v['n_models']}")
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"Saved to: {shown}")
    return summary


if __name__ == "__main__":
    main()
