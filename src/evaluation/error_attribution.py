"""
Error attribution for the evaluation set: is an error caused by the KG or by an agent?

For every requirement it combines:
  KG side (is the KG right about this requirement?)
    - gold models of the main module are in the module footprint (DEFINES, EXTENDS, ADDS_FIELD)
      in the KG and in the source code truth (check_kg_source.build_truth, optional --src)
    - direct dependencies in the KG and in the manifest
    - G6 mismatches (kg_source_<date>/mismatches.csv) that touch the main module or the gold models
    - KG probes (kg_probes run results) about the main module: pass / known issue / fail
    - semantic layer: number of Function nodes of the main module, function names shared with
      another module (text of the two modules is too close to separate them)
  Agent side (where did the pipeline go wrong?)
    - Mapping: rank of the main module, top 3 candidates given to the Verifier, the component of
      score = alpha*sim + beta*cov + gamma*prox that made the winner beat the main module,
      LLM query objects compared with the footprint of the main module
    - Verifier: main module among the candidates but not chosen; modules changed by the Verifier
    - model level: missing gold models when the module is right (model selection) or wrong (propagated)

No LLM call, no database, no Neo4j (KG rebuilt from the schema snapshot, like check_kg_source.py).

Usage (from ~/agentic-graphrag):
    python src/evaluation/error_attribution.py --src ~/odoo_src/addons oca/stock-logistics-workflow \\
        oca/stock-logistics-warehouse oca/stock-logistics-request
Output: data/quality/error_attribution_<YYYYMMDD>[_<tag>]/ per_question.csv, mapping_errors.csv, summary.json
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "quality"))
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
import check_kg_source as chk  # noqa: E402
from metrics import load_requirements  # noqa: E402

VERSION = "errattr-v0.1"
DEFAULT_RUNS = {
    # configuration: list of predictions files (a requirement is taken from the first file that has it)
    "P": ["data/runs/pfull_en_20261128_test_run1/predictions.json",
          "data/runs/pfull_en_20261126_dev_run1/predictions.json"],
    "P-V": ["data/runs/pv_en_20261128_test_run1/predictions.json",
            "data/runs/pv_en_20261126_dev_run1/predictions.json"],
    "P-noLLM": ["data/runs/pnollm_en_20261126_all_run1/predictions.json"],
    "P_run2": ["data/runs/pfull_en_20261129_test_run2/predictions.json"],
}


def load_runs(spec):
    out = {}
    for cfg, files in spec.items():
        items, params = {}, None
        for f in files:
            p = ROOT / f if not Path(f).is_absolute() else Path(f)
            if not p.is_file():
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            params = params or d.get("params")
            for it in d["items"]:
                items.setdefault(it["id"], it)
        out[cfg] = {"items": items, "params": params or {}}
    return out


def footprints(kg):
    fp = defaultdict(set)
    for rel in ("DEFINES", "EXTENDS"):
        for m, x in kg[rel]:
            fp[m].add(x)
    for m, x, _ in kg["ADDS_FIELD"]:
        fp[m].add(x)
    return fp


def truth_footprints(src):
    t = src["truth"]
    fp = defaultdict(set)
    for rel in ("DEFINES", "EXTENDS"):
        for m, x in t[rel]:
            fp[m].add(x)
    for (x, _f), o in src["owners"].items():
        for m in o["candidates"]:
            fp[m].add(x)
    return fp, {m: set(man["depends"]) for m, man in src["manifests"].items()}


def semantic_functions(root):
    funcs = {}
    for p in sorted((root / "data" / "semantic").glob("*.llm.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        funcs[d["module"]] = [f.get("name", "") for f in (d.get("output") or {}).get("functions", [])]
    by_name = defaultdict(set)
    for m, names in funcs.items():
        for n in names:
            by_name[n.strip().lower()].add(m)
    shared = {m: sorted({o for n in names for o in by_name[n.strip().lower()]} - {m}) for m, names in funcs.items()}
    return funcs, shared


def probe_counts(probes_path, results_path, module):
    if not (probes_path.is_file() and results_path.is_file()):
        return None
    mod_of = {}
    for line in probes_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            p = json.loads(line)
            mod_of[p["id"]] = {p.get("module"), p["params"].get("module")} - {None}
    c = Counter()
    with open(results_path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if module in mod_of.get(r["id"], set()):
                c[r["status"]] += 1
    return dict(c)


def g6_mismatches(path, module, models):
    if not path.is_file():
        return None
    n = 0
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("module") == module or r.get("model") in models:
                n += 1
    return n


def module_status(req, mod):
    if mod == req["main_module"]:
        return "main"
    return "accepted" if mod in req["accepted_modules"] else "wrong"


def components(params, entry):
    return {"sim": entry.get("sim") or 0.0,
            "cov": params.get("beta", 0.5) * (entry.get(f"cov_{params.get('cov', 'ochiai')}") or 0.0),
            "prox": params.get("gamma", 0.25) * (entry.get("prox") or 0.0),
            "score": entry.get("score")}


def mapping_view(req, it, params):
    """Mapping (P-V style) view of one requirement: rank of the main module and why the winner won."""
    main = req["main_module"]
    ranking = it.get("module_ranking") or []
    rank = ranking.index(main) + 1 if main in ranking else None
    top = {e["module"]: e for e in it.get("top_modules") or []}
    winner = ranking[0] if ranking else None
    out = {"main_rank": rank, "top3": ranking[:3], "winner": winner,
           "objects": sorted({e["model"] for e in it.get("entry_models") or [] if e.get("model")}),
           "decisive": "", "margin": None, "needed_cov_for_top3": None}
    if winner and winner != main:
        if main in top and winner in top:
            cw, cm = components(params, top[winner]), components(params, top[main])
            diffs = {k: cw[k] - cm[k] for k in ("sim", "cov", "prox")}
            out["decisive"] = max(diffs, key=diffs.get)
            out["diffs"] = {k: round(v, 4) for k, v in diffs.items()}
            out["margin"] = round((cw["score"] or 0) - (cm["score"] or 0), 4)
            out["main_parts"] = {k: round(v, 4) for k, v in cm.items() if v is not None}
            out["winner_parts"] = {k: round(v, 4) for k, v in cw.items() if v is not None}
            if rank and rank > 3 and ranking[2] in top:
                gap = (top[ranking[2]]["score"] or 0) - (top[main]["score"] or 0)
                out["needed_cov_for_top3"] = round(gap / params.get("beta", 0.5), 4)
        else:
            out["decisive"] = "main_outside_top10"
    return out


def attribute(reqs, runs, kg, src_fp, src_dep, funcs, shared, probes_path, results_path, mism_path):
    kg_fp = footprints(kg)
    kg_dep = defaultdict(set)
    for a, b in kg["DEPENDS_ON"]:
        kg_dep[a].add(b)
    rows, mapping_rows = [], []
    for req in reqs:
        q, main, gold = req["id"], req["main_module"], set(req["gold_models"])
        row = {"id": q, "split": req["split"], "main_module": main, "gold_models": ";".join(req["gold_models"])}
        # ---- KG side
        row["gold_missing_in_kg_footprint"] = ";".join(sorted(gold - kg_fp.get(main, set())))
        row["gold_missing_in_source_footprint"] = (";".join(sorted(gold - src_fp.get(main, set())))
                                                   if src_fp is not None else "n/a")
        row["depends_kg_ok"] = set(req["direct_depends"]) == kg_dep.get(main, set())
        row["depends_source_ok"] = (set(req["direct_depends"]) == src_dep.get(main, set())
                                    if src_dep is not None else "n/a")
        row["g6_mismatches"] = g6_mismatches(mism_path, main, gold)
        pc = probe_counts(probes_path, results_path, main)
        row["probes_main_module"] = json.dumps(pc, sort_keys=True) if pc is not None else "n/a"
        row["functions_main"] = len(funcs.get(main, []))
        row["function_names_shared_with"] = ";".join(shared.get(main, []))
        kg_ok = (not row["gold_missing_in_kg_footprint"] and row["depends_kg_ok"]
                 and row["gold_missing_in_source_footprint"] in ("", "n/a")
                 and row["depends_source_ok"] in (True, "n/a")
                 and not row["g6_mismatches"] and (pc is None or not pc.get("fail")))
        row["kg_verdict"] = "kg_correct_for_requirement" if kg_ok else "kg_issue"
        # ---- agent side
        for cfg in ("P", "P-V", "P-noLLM", "P_run2"):
            it = runs.get(cfg, {}).get("items", {}).get(q)
            if not it:
                row[f"{cfg}_module"] = ""
                continue
            mod = (it.get("modules") or [""])[0]
            row[f"{cfg}_module"] = mod
            row[f"{cfg}_module_status"] = module_status(req, mod)
            pred = set(it.get("models") or [])
            ok = gold | set(req["accepted_models"])
            row[f"{cfg}_missing_gold"] = ";".join(sorted(gold - pred))
            row[f"{cfg}_wrong_models"] = ";".join(sorted(pred - ok))
        # Mapping view (from the P-V file of the same run: Mapping alone, with score components)
        pv = runs.get("P-V", {}).get("items", {}).get(q)
        mv = mapping_view(req, pv, runs["P-V"]["params"]) if pv else {}
        row["mapping_main_rank"] = mv.get("main_rank")
        row["mapping_top3"] = ";".join(mv.get("top3", []))
        row["mapping_decisive_component"] = mv.get("decisive", "")
        row["llm_objects"] = ";".join(mv.get("objects", []))
        row["objects_in_main_footprint"] = ";".join(sorted(set(mv.get("objects", [])) & kg_fp.get(main, set())))
        row["gold_named_by_llm"] = ";".join(sorted(set(mv.get("objects", [])) & gold))
        # P: Verifier candidates
        p = runs.get("P", {}).get("items", {}).get(q)
        cands = []
        if p:
            for rd in (p.get("verification") or {}).get("rounds", []):
                cands += [c for c in rd.get("candidates", []) if c not in cands]
        row["verifier_candidates"] = ";".join(cands)
        # stage of the final P error
        st = row.get("P_module_status")
        if st == "main":
            stage = "none" if not row.get("P_missing_gold") else "model_selection"
            if row.get("P-V_module_status") and row["P-V_module_status"] != "main":
                stage += "+verifier_fixed_module"
        elif main in cands:
            stage = "verifier_choice"
        else:
            stage = "mapping_ranking (main module not in Verifier candidates)"
        row["P_error_stage"] = stage
        row["cause"] = "kg" if (st != "main" and not kg_ok) else ("agent" if st != "main" or row.get("P_missing_gold") else "none")
        rows.append(row)
        # Mapping errors in every configuration (top 1 is not the main module)
        for cfg in ("P-V", "P-noLLM"):
            it = runs.get(cfg, {}).get("items", {}).get(q)
            if it and (it.get("modules") or [""])[0] != main:
                v = mapping_view(req, it, runs[cfg]["params"])
                mapping_rows.append({"config": cfg, "id": q, "main_module": main, "winner": v["winner"],
                                     "winner_status": module_status(req, v["winner"]),
                                     "main_rank": v["main_rank"], "decisive_component": v["decisive"],
                                     "diffs": json.dumps(v.get("diffs", {})), "margin": v["margin"],
                                     "main_parts": json.dumps(v.get("main_parts", {})),
                                     "winner_parts": json.dumps(v.get("winner_parts", {})),
                                     "needed_cov_for_top3": v["needed_cov_for_top3"],
                                     "llm_objects": ";".join(v["objects"]),
                                     "objects_in_main_footprint": ";".join(sorted(set(v["objects"]) & kg_fp.get(main, set()))),
                                     "kg_verdict": row["kg_verdict"]})
    return rows, mapping_rows


def what_if(reqs, runs, kg, snap):
    """Diagnostics on stored Mapping features (no rerun, no LLM), for the 2 fixes discussed for the
    Q06/Q15 kind of error:
      cov_one2many : a footprint model also matches when it is the one2many target of a query object
                     (sale.order -> sale.order.line); re-rank the stored top 10 with this cov
      candidates   : main module among the Verifier candidates with top 3 (current), top 5, or top 3 plus
                     the OCA modules that depend directly on an OCA candidate (dependency injection)"""
    fp = footprints(kg)
    o2m = defaultdict(set)
    for f in snap["fields"]:
        if f.get("ttype") == "one2many" and f.get("relation"):
            o2m[f["model"]].add(f["relation"])
    group = {m: i.get("source") or "odoo" for m, i in kg["modules"].items()}
    dependents = defaultdict(set)
    for a, b in kg["DEPENDS_ON"]:
        dependents[b].add(a)
    byid = {r["id"]: r for r in reqs}
    pv = runs.get("P-V", {})
    prm = pv.get("params", {})
    out = {"cov_one2many": {}, "candidates": {}}
    top1_old = top1_new = 0
    cand = Counter()
    for q, it in sorted(pv.get("items", {}).items()):
        main = byid[q]["main_module"]
        objs = {e["model"] for e in it.get("entry_models") or [] if e.get("model")}
        ext = objs | {t for o in objs for t in o2m.get(o, ())}
        scored = []
        for e in it.get("top_modules") or []:
            t = fp.get(e["module"], set())
            cov = min(1.0, len(t & ext) / (len(objs) * len(t)) ** 0.5) if objs and t else 0.0
            scored.append((e["sim"] + prm.get("beta", 0.5) * cov + prm.get("gamma", 0.25) * (e.get("prox") or 0),
                           e["module"]))
        scored.sort(reverse=True)
        rk = it.get("module_ranking") or []
        top1_old += bool(rk) and rk[0] == main
        top1_new += bool(scored) and scored[0][1] == main
        if scored and rk and scored[0][1] != rk[0]:
            out["cov_one2many"][q] = {"main": main, "top1_before": rk[0], "top1_after": scored[0][1]}
        top3 = rk[:3]
        inj = {d for c in top3 if group.get(c) == "oca" for d in dependents.get(c, ()) if group.get(d) == "oca"} - set(top3)
        cand["top3"] += main in top3
        cand["top5"] += main in rk[:5]
        cand["top3_plus_dependents"] += main in set(top3) | inj
        cand["injected_questions"] += bool(inj)
    out["cov_one2many"]["mapping_top1_is_main"] = {"current": top1_old, "with_one2many_cov": top1_new,
                                                   "of": len(pv.get("items", {}))}
    out["candidates"] = {"main_in_candidates": dict(cand), "of": len(pv.get("items", {}))}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Separate KG errors from agent errors on the evaluation set")
    ap.add_argument("--requirements", default="data/eval/requirements_v0.csv")
    ap.add_argument("--snapshot", default="data/snapshots/schema_20261124.json")
    ap.add_argument("--src", nargs="*", default=None, help="Module source roots (optional: source truth check)")
    ap.add_argument("--probes", default="data/quality/kg_probes/probes_v1.jsonl")
    ap.add_argument("--probes-results", default="data/quality/kg_probes/run_20261130/results.csv")
    ap.add_argument("--g6-mismatches", default="data/quality/kg_source_20261130/mismatches.csv")
    ap.add_argument("--runs", help="JSON file {config: [predictions files]} (default: official runs)")
    ap.add_argument("--out-root", default="data/quality")
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)

    reqs = load_requirements(args.requirements)
    snap = json.loads(Path(args.snapshot).read_text(encoding="utf-8"))
    kg = chk.kg_from_snapshot(snap)
    src_fp = src_dep = None
    if args.src:
        src = chk.build_truth(args.src, sorted(kg["modules"]))
        src_fp, src_dep = truth_footprints(src)
    runs = load_runs(json.loads(Path(args.runs).read_text()) if args.runs else DEFAULT_RUNS)
    funcs, shared = semantic_functions(ROOT)
    rows, mrows = attribute(reqs, runs, kg, src_fp, src_dep, funcs, shared, Path(args.probes),
                            Path(args.probes_results), Path(args.g6_mismatches))

    out = Path(args.out_root) / (f"error_attribution_{date.today():%Y%m%d}" + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("per_question.csv", rows), ("mapping_errors.csv", mrows)):
        cols = []
        for r in data:
            cols += [k for k in r if k not in cols]
        with open(out / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(data)
    summary = {
        "version": VERSION, "date": f"{date.today():%Y%m%d}", "snapshot": args.snapshot,
        "source_truth_checked": bool(args.src), "requirements": len(rows),
        "kg_verdict": dict(Counter(r["kg_verdict"] for r in rows)),
        "P_module_status": dict(Counter(r.get("P_module_status", "") for r in rows)),
        "P_error_stage": dict(Counter(r["P_error_stage"] for r in rows)),
        "cause": dict(Counter(r["cause"] for r in rows)),
        "mapping_errors_by_config_and_component": dict(Counter(f"{m['config']}:{m['decisive_component']}" for m in mrows)),
        "requirements_with_agent_error": [r["id"] for r in rows if r["cause"] == "agent"],
        "requirements_with_kg_error": [r["id"] for r in rows if r["cause"] == "kg"],
        "what_if": what_if(reqs, runs, kg, snap),
        "llm_calls": 0,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Requirements: {len(rows)}; source truth checked: {bool(args.src)}")
    print(f"KG verdict: {summary['kg_verdict']}")
    print(f"P module: {summary['P_module_status']}; error stage: {summary['P_error_stage']}")
    print(f"Cause: {summary['cause']}")
    print(f"\n{'id':<4} {'main module':<32} {'KG':<6} {'P module':<32} {'stage':<30} {'map rank':>8} {'decisive':<10}")
    for r in rows:
        print(f"{r['id']:<4} {r['main_module']:<32} {'ok' if r['kg_verdict'].startswith('kg_correct') else 'ISSUE':<6} "
              f"{r.get('P_module', ''):<32} {r['P_error_stage'][:30]:<30} {str(r['mapping_main_rank']):>8} "
              f"{r['mapping_decisive_component']:<10}")
    print(f"\nMapping errors (top 1 is not the main module): {len(mrows)}")
    for m in mrows:
        print(f"  {m['config']:<8} {m['id']} winner {m['winner']} ({m['winner_status']}), main rank {m['main_rank']}, "
              f"decisive {m['decisive_component']} {m['diffs']}" +
              (f", cov needed for top 3: {m['needed_cov_for_top3']}" if m['needed_cov_for_top3'] is not None else ""))
    wi = summary["what_if"]
    print(f"What if (stored features): Mapping top 1 = main module {wi['cov_one2many']['mapping_top1_is_main']}; "
          f"main module among Verifier candidates {wi['candidates']['main_in_candidates']} of {wi['candidates']['of']}")
    print(f"Saved to: {out}  (LLM calls: 0)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
