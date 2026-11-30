"""
Module size bias of the Mapping score (feedback G1 of the supervisor, open question 16). No LLM, no database.

Question: does a module get a higher score, or a better rank, because it is large (many models in its footprint,
many Function nodes), whatever the requirement asks? The score of the Mapping Agent is
    score(m) = alpha sim(q, m) + beta cov(q, m) + gamma prox(q, m)
and two of its parts depend on the footprint T(m) (models the module defines, extends or adds fields to):
    cov  = Ochiai |Q n T| / sqrt(|Q| |T|) (frozen choice) or ratio |Q n T| / |Q| (proposal, not used)
    prox = 1 / (1 + d), d = 1 + shortest distance from the requirement entry points to any model of T or Function
           of the module (a larger footprint has more chances to be close).

What is measured, from the stored predictions (no new run):
  1. Rank vs size: Spearman rho between the rank of each of the 67 modules and its footprint size, per requirement,
     for P-V (Mapping with LLM analysis), P-noLLM and B1 (no KG, reference); on all modules and on non-gold
     modules (main and accepted modules removed). rho < 0 means larger modules are ranked higher.
  2. Score components vs size: cov (Ochiai and ratio) and prox are recomputed for all 67 modules from the stored
     entry models and entry functions with the same code as the Mapping Agent (mapping_agent.distances); the
     recomputed values are checked against the stored top 10 (must match). sim is only stored for the top 10.
  3. Top 10 score vs size on non-gold modules (stored scores).
  4. Errors: size of the module ranked first when it is not the main module, compared with the main module.
  5. What-if inside the stored top 10 of P-V (diagnostic only, the frozen parameters are not changed): cov ratio
     instead of Ochiai, no prox, no cov, sim only; main module ranked first, size of the winner.
  6. Function nodes: share of OCA modules (the only ones with Function nodes) among non-gold top 10 modules and
     how often sim came from a Function node.
A per-requirement sign test (exact binomial) tells whether the sign of rho is consistent across requirements.

Usage:
    python src/evaluation/size_bias.py [--snapshot data/snapshots/schema_20261130.json] [--tag x]
    python tests/test_size_bias.py
Output: data/quality/size_bias_<YYYYMMDD>[_<tag>]/ with modules.csv, per_question.csv, what_if.csv, summary.json.
"""
import argparse
import csv
import json
import math
import statistics as st
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "mapping"))
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
import graph_view  # noqa: E402
import mapping_agent  # noqa: E402
from metrics import load_requirements  # noqa: E402

VERSION = "sizebias-v0.1"
RUNS = {
    "P-V": ["data/runs/pv_en_20261128_test_run1/predictions.json", "data/runs/pv_en_20261126_dev_run1/predictions.json"],
    "P-noLLM": ["data/runs/pnollm_en_20261126_all_run1/predictions.json"],
    "B1": ["data/runs/b1_en_20261126/predictions.json"],
    "P": ["data/runs/pfull_en_20261128_test_run1/predictions.json",
          "data/runs/pfull_en_20261126_dev_run1/predictions.json"],
}
WHAT_IF = [("current (Ochiai)", {}), ("cov ratio", {"cov": "ratio"}), ("no prox", {"gamma": 0.0}),
           ("no cov", {"beta": 0.0}), ("sim only", {"beta": 0.0, "gamma": 0.0})]


# ---------------------------------------------------------------- statistics (no scipy needed)
def avg_ranks(values):
    """1-based ranks, ties share their mean rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    r = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    """Spearman rho with mean ranks for ties; None when a variable is constant or n < 3."""
    if len(x) < 3:
        return None
    rx, ry = avg_ranks(list(x)), avg_ranks(list(y))
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else None


def sign_test(values):
    """Two-sided exact sign test of median 0 (zeros dropped)."""
    v = [x for x in values if x is not None and abs(x) > 1e-12]
    n, k = len(v), sum(x > 0 for x in v)
    if n == 0:
        return {"n": 0, "positive": 0, "negative": 0, "p_value": 1.0}
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return {"n": n, "positive": k, "negative": n - k, "p_value": min(1.0, 2 * tail)}


def describe(values):
    v = [x for x in values if x is not None]
    if not v:
        return {"n": 0}
    return {"n": len(v), "median": round(st.median(v), 4), "mean": round(st.mean(v), 4),
            "min": round(min(v), 4), "max": round(max(v), 4)}


def describe_rho(values):
    """describe() + sign test of the per-requirement correlations."""
    v = [x for x in values if x is not None]
    return {**describe(v), "sign_test": sign_test(v)} if v else {"n": 0}


# ---------------------------------------------------------------- data
def load_runs(spec, root=ROOT):
    out = {}
    for cfg, files in spec.items():
        items, params = {}, None
        for f in files:
            p = root / f
            if not p.is_file():
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            params = params or d.get("params")
            for it in d["items"]:
                items.setdefault(it["id"], it)
        if items:
            out[cfg] = {"items": items, "params": params or {}}
    return out


def module_table(g):
    rows = {}
    for m in sorted(g.modules):
        rows[m] = {"module": m, "source": g.modules[m]["source"], "footprint": len(g.footprint(m)),
                   "code_models": len(g.code_models(m)),
                   "fields_added": sum(len(v) for v in g.added.get(m, {}).values()),
                   "functions": len(g.functions_of(m))}
    return rows


def gold_of(req):
    return {req["main_module"], *(req.get("accepted_modules") or [])}


def components(g, it, params):
    """cov (Ochiai, ratio) and prox of every module, with the same rules as mapping_agent.features()."""
    Q = sorted({e["model"] for e in it.get("entry_models") or [] if e.get("model")})
    sources = Q + [f["key"] for f in it.get("entry_functions") or [] if f["key"] in g.functions]
    dist, _ = mapping_agent.distances(g, sources, params.get("context_weight", 2.0))
    out = {}
    for m in g.modules:
        T = g.footprint(m)
        inter = set(Q) & T
        best = min((dist[n] for n in list(T) + g.functions_of(m) if n in dist), default=math.inf)
        d = 1 + best
        out[m] = {"inter": len(inter),
                  "cov_ochiai": len(inter) / math.sqrt(len(Q) * len(T)) if Q and T else 0.0,
                  "cov_ratio": len(inter) / len(Q) if Q else 0.0,
                  "prox": 1.0 / (1.0 + d) if d <= params.get("max_distance", 3) else 0.0}
    return Q, out


def rerank(top, params, cov=None, beta=None, gamma=None):
    cov = cov or params.get("cov", "ochiai")
    beta = params.get("beta", 0.5) if beta is None else beta
    gamma = params.get("gamma", 0.25) if gamma is None else gamma
    scored = sorted(((-(e["sim"] + beta * (e[f"cov_{cov}"] or 0.0) + gamma * (e["prox"] or 0.0)), e["module"])
                     for e in top))
    return [m for _, m in scored]


# ---------------------------------------------------------------- analysis
def analyse(g, reqs, runs):
    mods = module_table(g)
    size = {m: r["footprint"] for m, r in mods.items()}
    per_q, checks = [], {"recomputed_vs_stored_mismatches": 0, "compared_entries": 0}
    for cfg, run in runs.items():
        params = run["params"]
        for q, it in sorted(run["items"].items()):
            if q not in reqs:
                continue
            req = reqs[q]
            gold = gold_of(req)
            ranking = [m for m in it.get("module_ranking") or [] if m in size]
            rank = {m: i + 1 for i, m in enumerate(ranking)}
            ng = [m for m in ranking if m not in gold]
            row = {"config": cfg, "id": q, "split": req.get("split"), "n_modules": len(ranking),
                   "rho_rank_size_all": spearman([rank[m] for m in ranking], [size[m] for m in ranking]),
                   "rho_rank_size_nongold": spearman([rank[m] for m in ng], [size[m] for m in ng]),
                   "main": req["main_module"], "main_size": size.get(req["main_module"]),
                   "main_rank": rank.get(req["main_module"]),
                   "winner": ranking[0] if ranking else None,
                   "winner_size": size.get(ranking[0]) if ranking else None,
                   "winner_is_main": bool(ranking) and ranking[0] == req["main_module"],
                   "winner_in_gold": bool(ranking) and ranking[0] in gold}
            if cfg in ("P-V", "P-noLLM"):
                Q, comp = components(g, it, params)
                for e in it.get("top_modules") or []:
                    c = comp[e["module"]]
                    checks["compared_entries"] += 1
                    if (abs(c["cov_ochiai"] - (e.get("cov_ochiai") or 0)) > 1e-3
                            or abs(c["cov_ratio"] - (e.get("cov_ratio") or 0)) > 1e-3
                            or abs(c["prox"] - (e.get("prox") or 0)) > 1e-3):
                        checks["recomputed_vs_stored_mismatches"] += 1
                hit = [m for m in g.modules if comp[m]["inter"] > 0]
                allm = list(g.modules)
                top = [e for e in it.get("top_modules") or [] if e["module"] not in gold]
                row.update({
                    "n_query_models": len(Q), "n_modules_hit": len(hit),
                    "rho_size_prox": spearman([size[m] for m in allm], [comp[m]["prox"] for m in allm]),
                    "rho_size_cov_ochiai_hit": spearman([size[m] for m in hit], [comp[m]["cov_ochiai"] for m in hit]),
                    "rho_size_cov_ratio_hit": spearman([size[m] for m in hit], [comp[m]["cov_ratio"] for m in hit]),
                    "rho_size_score_top10_nongold": spearman([size[e["module"]] for e in top], [e["score"] for e in top]),
                    "top10_nongold_oca": sum(mods[e["module"]]["source"] == "oca" for e in top),
                    "top10_nongold": len(top),
                    "top10_sim_from_function": sum(1 for e in it.get("top_modules") or []
                                                   if e.get("sim_fun") is not None and e["sim_fun"] >= e["sim_doc"]),
                })
            per_q.append(row)

    # what-if inside the stored top 10 of P-V
    what_if = []
    if "P-V" in runs:
        pv = runs["P-V"]
        for name, kw in WHAT_IF:
            for q, it in sorted(pv["items"].items()):
                if q not in reqs:
                    continue
                order = rerank(it.get("top_modules") or [], pv["params"], **kw)
                w = order[0] if order else None
                what_if.append({"variant": name, "id": q, "winner": w, "winner_size": size.get(w),
                                "winner_is_main": w == reqs[q]["main_module"],
                                "winner_in_gold": w in gold_of(reqs[q]),
                                "main_rank_top10": order.index(reqs[q]["main_module"]) + 1
                                if reqs[q]["main_module"] in order else None})
    return mods, per_q, what_if, checks


def summarise(mods, per_q, what_if, checks, reqs):
    by = {}
    for r in per_q:
        by.setdefault(r["config"], []).append(r)
    out = {"modules": {"n": len(mods), "footprint": describe([m["footprint"] for m in mods.values()]),
                       "with_functions": sorted(m for m, r in mods.items() if r["functions"]),
                       "gold_main_modules": sorted({r["main_module"] for r in reqs.values()}),
                       "gold_main_sources": sorted({mods[r["main_module"]]["source"] for r in reqs.values()
                                                    if r["main_module"] in mods})},
           "checks": checks, "configs": {}}
    for cfg, rows in by.items():
        c = {"n_requirements": len(rows),
             "rho_rank_size_all": describe_rho([r["rho_rank_size_all"] for r in rows]),
             "rho_rank_size_nongold": describe_rho([r["rho_rank_size_nongold"] for r in rows]),
             "main_first": sum(r["winner_is_main"] for r in rows),
             "errors": [{k: r[k] for k in ("id", "winner", "winner_size", "main", "main_size", "main_rank",
                                           "winner_in_gold")} for r in rows if not r["winner_is_main"]]}
        errs = c["errors"]
        c["errors_winner_larger"] = sum(e["winner_size"] > e["main_size"] for e in errs)
        c["errors_winner_smaller"] = sum(e["winner_size"] < e["main_size"] for e in errs)
        if "rho_size_prox" in rows[0]:
            c["rho_size_prox"] = describe_rho([r["rho_size_prox"] for r in rows])
            c["rho_size_cov_ochiai_hit"] = describe_rho([r["rho_size_cov_ochiai_hit"] for r in rows])
            c["rho_size_cov_ratio_hit"] = describe_rho([r["rho_size_cov_ratio_hit"] for r in rows])
            c["rho_size_score_top10_nongold"] = describe_rho([r["rho_size_score_top10_nongold"] for r in rows])
            n_ng = sum(r["top10_nongold"] for r in rows)
            c["top10_nongold_oca_share"] = round(sum(r["top10_nongold_oca"] for r in rows) / n_ng, 4) if n_ng else None
            c["top10_sim_from_function_share"] = round(sum(r["top10_sim_from_function"] for r in rows)
                                                       / (10 * len(rows)), 4)
        out["configs"][cfg] = c
    wi = {}
    for r in what_if:
        w = wi.setdefault(r["variant"], {"main_first": 0, "gold_first": 0, "n": 0, "winner_sizes": [], "wrong": []})
        w["n"] += 1
        w["main_first"] += r["winner_is_main"]
        w["gold_first"] += r["winner_in_gold"]
        w["winner_sizes"].append(r["winner_size"])
        if not r["winner_is_main"]:
            w["wrong"].append(f"{r['id']}:{r['winner']}")
    for w in wi.values():
        sizes = w.pop("winner_sizes")
        w["winner_size_median"] = st.median(sizes) if sizes else None
    out["what_if_pv_top10"] = wi
    out["oca_share_of_modules"] = round(sum(m["source"] == "oca" for m in mods.values()) / len(mods), 4)
    return out


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def main(argv=None):
    ap = argparse.ArgumentParser(description="Module size bias of the Mapping score (G1), from stored predictions")
    ap.add_argument("--snapshot", default="data/snapshots/schema_20261130.json")
    ap.add_argument("--semantic-dir", default="data/semantic")
    ap.add_argument("--requirements", default="data/eval/requirements_v0.csv")
    ap.add_argument("--out-root", default="data/quality")
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)
    g = graph_view.GraphView.from_snapshot(ROOT / args.snapshot, ROOT / args.semantic_dir)
    reqs = {r["id"]: r for r in load_requirements(ROOT / args.requirements)}
    runs = load_runs(RUNS)
    mods, per_q, what_if, checks = analyse(g, reqs, runs)
    summary = summarise(mods, per_q, what_if, checks, reqs)
    summary.update({"version": VERSION, "date": f"{date.today():%Y%m%d}", "snapshot": args.snapshot,
                    "runs": {k: v for k, v in RUNS.items() if k in runs}, "llm_calls": 0})
    out = ROOT / args.out_root / (f"size_bias_{date.today():%Y%m%d}" + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "modules.csv", list(mods.values()))
    write_csv(out / "per_question.csv", per_q)
    write_csv(out / "what_if.csv", what_if)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{VERSION}: {len(mods)} modules, snapshot {args.snapshot}; recomputed cov/prox vs stored top 10: "
          f"{checks['recomputed_vs_stored_mismatches']} mismatches in {checks['compared_entries']} entries")
    print(f"Footprint size: median {summary['modules']['footprint']['median']}, "
          f"max {summary['modules']['footprint']['max']}; main modules of the 20 requirements: "
          f"{', '.join(summary['modules']['gold_main_sources'])} only")
    for cfg, c in summary["configs"].items():
        a, n = c["rho_rank_size_all"], c["rho_rank_size_nongold"]
        print(f"[{cfg}] rho(rank, size): all median {a['median']} ({a['sign_test']['negative']}/{a['sign_test']['n']} "
              f"negative, sign test p {a['sign_test']['p_value']:.2g}); non-gold median {n['median']}; "
              f"main first {c['main_first']}/{c['n_requirements']}; errors: winner larger {c['errors_winner_larger']}, "
              f"smaller {c['errors_winner_smaller']}")
        if "rho_size_prox" in c:
            med = {k: c[k].get("median", "n/a (no query models)") for k in
                   ("rho_size_prox", "rho_size_cov_ochiai_hit", "rho_size_cov_ratio_hit", "rho_size_score_top10_nongold")}
            print(f"    rho(size, prox) median {med['rho_size_prox']}; among modules hit by the query: "
                  f"rho(size, Ochiai) {med['rho_size_cov_ochiai_hit']}, "
                  f"rho(size, ratio) {med['rho_size_cov_ratio_hit']}; top 10 non-gold rho(size, score) "
                  f"{med['rho_size_score_top10_nongold']}; OCA share {c['top10_nongold_oca_share']} "
                  f"(of all modules {summary['oca_share_of_modules']})")
    for name, w in summary["what_if_pv_top10"].items():
        print(f"  what-if P-V top 10, {name:<17} main first {w['main_first']}/{w['n']}, main or accepted "
              f"{w['gold_first']}/{w['n']}, winner size median {w['winner_size_median']}")
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"Saved to: {shown} (LLM calls: 0)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
