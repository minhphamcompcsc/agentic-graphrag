"""
Aspect-level evaluation (aspects-v0.1, G1 of the advisor feedback of 29 Nov 2026: does the answer
cover every part of the requirement, and does it propose things that serve no part of it?).

Input:
  data/eval/aspects_v1.csv   one row per aspect of a requirement (49 aspects of the 20 requirements, drafted
                             with an AI tool and approved by the BA on 2026-12-14; 47 kept, 2 marked N:
                             context only, or a standard result that is not a separate aspect)
  predictions.json files     of the configurations already run (B1, P-noLLM, P-V, P); 0 LLM calls

Rule (fixed before looking at the results):
  An aspect is COVERED by an answer when
    (a) module: a proposed module is one of the aspect's `addressed_by` modules, or such a module is installed
        with the proposed module (it is the proposed module or one of its dependencies, transitively;
        "Odoo standard (sale_stock)" means module sale_stock), and
    (b) model: a proposed model is one of the aspect's `suggested_models` (no suggested model: (a) is enough).
  Per requirement:
    aspect coverage   = covered aspects / approved aspects            ("missing" = 1 - coverage)
    model usefulness  = proposed models that serve an approved aspect, or are gold/accepted models of the
                        requirement, / proposed models                ("extra" = 1 - usefulness)
  Reported as macro averages over the requirements, for all aspects and for core aspects only
  (kind = core), plus the number of uncovered aspects and of extra models.
  Paired comparisons (Wilcoxon, exact) on per-requirement coverage, same code as compare.py.

Usage:
  python src/evaluation/aspect_coverage.py                 # default runs (English, 20 requirements)
  python src/evaluation/aspect_coverage.py --out data/quality/aspect_coverage_<date>
"""
import argparse
import csv
import json
from datetime import date
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import wilcoxon  # noqa: E402
from metrics import load_requirements, split_list  # noqa: E402

VERSION = "aspects-v0.1"
ROOT = Path(__file__).resolve().parents[2]
# configuration -> prediction files (dev and test runs are joined to cover the 20 requirements)
DEFAULT_RUNS = {
    "B1": ["data/runs/b1_en_20261126/predictions.json"],
    "P-noLLM": ["data/runs/pnollm_en_20261126_all_run1/predictions.json"],
    "P-V": ["data/runs/pv_en_20261126_dev_run1/predictions.json", "data/runs/pv_en_20261128_test_run1/predictions.json"],
    "P": ["data/runs/pfull_en_20261126_dev_run1/predictions.json", "data/runs/pfull_en_20261128_test_run1/predictions.json"],
}
PAIRS = [("P", "B1"), ("P-noLLM", "B1"), ("P", "P-V")]


def module_names(cell):
    """'stock_x;Odoo standard (sale_stock)' -> {'stock_x', 'sale_stock'}; '(context only)' -> set()."""
    out = set()
    for x in split_list(cell):
        if x.startswith("Odoo standard"):
            inner = x[x.find("(") + 1:x.rfind(")")] if "(" in x else ""
            out |= {m.strip() for m in inner.split(",") if m.strip()}
        elif not x.startswith("("):
            out.add(x)
    return out


def load_aspects(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    by_req = {}
    for r in rows:
        if (r.get("ba_approved") or "").strip().upper() != "Y":
            continue
        by_req.setdefault(r["id"], []).append({
            "aspect_id": r["aspect_id"], "kind": r["kind"],
            "modules": module_names(r["addressed_by"]), "models": set(split_list(r["suggested_models"]))})
    return rows, by_req


def dependency_closure(snapshot):
    deps = {}
    for r in snapshot["deps"]:
        deps.setdefault(r["module"], set()).add(r["depends_on"])

    def closure(m):
        seen, stack = {m}, [m]
        while stack:
            for x in deps.get(stack.pop(), ()):
                if x not in seen:
                    seen.add(x)
                    stack.append(x)
        return seen
    return closure


def load_predictions(paths):
    out = {}
    for p in paths:
        data = json.loads((ROOT / p).read_text(encoding="utf-8"))
        for it in data["items"]:
            out[it["id"]] = it
    return out


def score(req, aspects, pred, closure):
    mods = list(dict.fromkeys(pred.get("modules") or []))
    models = list(dict.fromkeys(pred.get("models") or []))
    installed = set().union(*(closure(m) for m in mods)) if mods else set()
    rows = []
    for a in aspects:
        mod_ok = bool(a["modules"] & installed)
        model_ok = (not a["models"]) or bool(a["models"] & set(models))
        rows.append({**a, "module_ok": mod_ok, "model_ok": model_ok, "covered": mod_ok and model_ok})
    serving = set().union(*(a["models"] for a in aspects)) | set(req["gold_models"]) | set(req["accepted_models"])
    useful = [m for m in models if m in serving]
    core = [r for r in rows if r["kind"] == "core"]
    return {
        "n_aspects": len(rows), "covered": sum(r["covered"] for r in rows),
        "coverage": sum(r["covered"] for r in rows) / len(rows) if rows else None,
        "n_core": len(core), "core_covered": sum(r["covered"] for r in core),
        "core_coverage": sum(r["covered"] for r in core) / len(core) if core else None,
        "n_models": len(models), "useful_models": len(useful),
        "usefulness": len(useful) / len(models) if models else 0.0,
        "extra_models": sorted(set(models) - serving),
        "uncovered": [r["aspect_id"] for r in rows if not r["covered"]],
        "aspect_rows": rows,
    }


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def main():
    ap = argparse.ArgumentParser(description="Aspect-level coverage of the answers (G1)")
    ap.add_argument("--aspects", default="data/eval/aspects_v1.csv")
    ap.add_argument("--requirements", default="data/eval/requirements_v0.csv")
    ap.add_argument("--snapshot", default="data/snapshots/schema_20261130.json")
    ap.add_argument("--split", default="all", choices=["all", "test", "dev"])
    ap.add_argument("--out", default=f"data/quality/aspect_coverage_{date.today():%Y%m%d}")
    args = ap.parse_args()

    reqs = {r["id"]: r for r in load_requirements(ROOT / args.requirements, args.split)}
    all_rows, aspects = load_aspects(ROOT / args.aspects)
    closure = dependency_closure(json.loads((ROOT / args.snapshot).read_text(encoding="utf-8")))
    ids = [i for i in reqs if i in aspects]
    missing = sorted(set(reqs) - set(aspects))
    if missing:
        raise SystemExit(f"Requirements without approved aspects: {missing}")

    per_q, per_a, summary = [], [], {}
    for cfg, paths in DEFAULT_RUNS.items():
        preds = load_predictions(paths)
        res = {i: score(reqs[i], aspects[i], preds.get(i, {}), closure) for i in ids}
        for i, s in res.items():
            per_q.append({"config": cfg, "id": i, "split": reqs[i]["split"],
                          **{k: v for k, v in s.items() if k != "aspect_rows"},
                          "extra_models": ";".join(s["extra_models"]), "uncovered": ";".join(s["uncovered"])})
            for r in s["aspect_rows"]:
                per_a.append({"config": cfg, "id": i, "aspect_id": r["aspect_id"], "kind": r["kind"],
                              "module_ok": int(r["module_ok"]), "model_ok": int(r["model_ok"]),
                              "covered": int(r["covered"])})
        summary[cfg] = {
            "files": paths, "n_requirements": len(res),
            "aspects": sum(s["n_aspects"] for s in res.values()),
            "covered": sum(s["covered"] for s in res.values()),
            "coverage_macro": mean(s["coverage"] for s in res.values()),
            "core_coverage_macro": mean(s["core_coverage"] for s in res.values()),
            "uncovered_aspects": sum(s["n_aspects"] - s["covered"] for s in res.values()),
            "models": sum(s["n_models"] for s in res.values()),
            "extra_models": sum(len(s["extra_models"]) for s in res.values()),
            "usefulness_macro": mean(s["usefulness"] for s in res.values()),
            "_per_q_coverage": {i: s["coverage"] for i, s in res.items()},
        }

    tests = {}
    for a, b in PAIRS:
        diffs = [summary[a]["_per_q_coverage"][i] - summary[b]["_per_q_coverage"][i] for i in ids]
        w = wilcoxon(diffs)
        tests[f"{a} vs {b}"] = {"wins": sum(d > 0 for d in diffs), "ties": sum(d == 0 for d in diffs),
                                "losses": sum(d < 0 for d in diffs), **w}
    for v in summary.values():
        v.pop("_per_q_coverage")

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "per_question.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_q[0].keys()))
        w.writeheader()
        w.writerows(per_q)
    with open(out / "per_aspect.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_a[0].keys()))
        w.writeheader()
        w.writerows(per_a)
    (out / "summary.json").write_text(json.dumps({
        "version": VERSION, "date": str(date.today()), "llm_calls": 0, "split": args.split,
        "aspects_file": args.aspects, "aspects_total": len(all_rows),
        "aspects_approved": sum(len(v) for k, v in aspects.items() if k in reqs),
        "configs": summary, "wilcoxon_coverage": tests}, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{VERSION}: {len(ids)} requirements, {sum(len(aspects[i]) for i in ids)} approved aspects, 0 LLM calls")
    print(f"{'config':10s} {'coverage':>9s} {'core':>7s} {'covered':>9s} {'missing':>8s} {'useful':>7s} {'extra/models':>13s}")
    for cfg, s in summary.items():
        print(f"{cfg:10s} {s['coverage_macro']:9.3f} {s['core_coverage_macro']:7.3f} "
              f"{s['covered']:4d}/{s['aspects']:<4d} {s['uncovered_aspects']:8d} {s['usefulness_macro']:7.3f} "
              f"{s['extra_models']:6d}/{s['models']:<6d}")
    for k, t in tests.items():
        print(f"Wilcoxon coverage {k}: {t['wins']}/{t['ties']}/{t['losses']}, p = {t['p_value']:.4f}")
    print(f"Wrote {out}/")


if __name__ == "__main__":
    main()
