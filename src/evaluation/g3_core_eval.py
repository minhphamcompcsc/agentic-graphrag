"""
Effect of the semantic layer of the standard Odoo modules on the Mapping (g3eval-v0.1; G3 and G1 of the advisor
feedback). 0 LLM calls: the Mapping runs without LLM (P-noLLM), so the only difference between the two variants
is the set of Function nodes.

Variants (same structural snapshot of 30 Nov 2026, 67 modules, same parameters params_final_en.json):
  base  Function nodes of the 7 OCA modules only (Internship 1: 14 functions)
  core  + Function nodes of the 21 standard modules (data/semantic_core, 106 functions)
Question sets:
  oca   the 20 requirements of Internship 1 (answer: an OCA module)
  std   the 14 requirements met by standard Odoo (data/eval/requirements_std_v0.csv, answer: a standard module)
Languages: en and vi (the requirement texts are bilingual; module texts are English).

Questions answered:
  1. Does the system find the standard module when standard Odoo is enough (std, Hit@1, model F1)?
  2. Do the standard-module functions push the OCA answers out (oca, number of OCA answers lost)?

Usage (in ~/agentic-graphrag; Ollama bge-m3 and the Odoo PostgreSQL running; new embeddings are cached):
  python src/evaluation/g3_core_eval.py
"""
import argparse
import json
import sys
from argparse import Namespace
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "mapping"))
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
sys.path.insert(0, str(ROOT / "src" / "baselines"))
from compare import wilcoxon  # noqa: E402
from metrics import evaluate, load_requirements  # noqa: E402

VERSION = "g3eval-v0.1"
OFFICIAL = {"en": "data/runs/pnollm_en_20261126_all_run1/predictions.json",
            "vi": "data/runs/pnollm_vi_20261126_all_run1/predictions.json"}
VARIANTS = {"base": "data/semantic", "core": "data/semantic,data/semantic_core"}
SETS = {"oca": "data/eval/requirements_v0.csv", "std": "data/eval/requirements_std_v0.csv"}
METRICS = ["hit@1", "mrr", "model_p", "model_r", "model_f1", "model_f1_strict"]


def mapping_args(variant, qset, lang, a):
    return Namespace(lang=lang, split="all", run=1, params=a.params, llm="gemini", llm_model=None, dry_llm=True,
                     max_llm_calls=0, llm_cache="data/mapping/llm", source="snapshot", snapshot=a.snapshot,
                     semantic_dir=VARIANTS[variant], requirements=SETS[qset], collected_dir="data/collected_v1",
                     cache_dir="data/cache", out_root="data/runs", out_tag=f"g3_{variant}_{qset}")


def standard_modules(snapshot_path):
    snap = json.loads((ROOT / snapshot_path).read_text(encoding="utf-8"))
    return {m["name"] for m in snap["modules"] if not m["is_oca"]}


def main(argv=None, run_fn=None):
    ap = argparse.ArgumentParser(description="Mapping with and without the standard-module functions (G3)")
    ap.add_argument("--snapshot", default="data/snapshots/schema_20261130.json")
    ap.add_argument("--params", default="data/mapping/params_final_en.json")
    ap.add_argument("--langs", nargs="+", default=["en", "vi"])
    ap.add_argument("--out", default=f"data/quality/g3_core_eval_{date.today():%Y%m%d}")
    a = ap.parse_args(argv)
    if run_fn is None:
        from mapping_agent import run as run_fn
    std_mods = standard_modules(a.snapshot)

    results, per_q = {}, {}
    for qset in SETS:
        reqs = load_requirements(ROOT / SETS[qset], "all")
        for lang in a.langs:
            for variant in VARIANTS:
                out_dir, info = run_fn(mapping_args(variant, qset, lang, a))
                preds = {it["id"]: it for it in info["items"]}
                ev = evaluate(reqs, preds)
                key = f"{qset}/{lang}/{variant}"
                top1 = {i: (preds[i]["modules"] or [None])[0] for i in preds}
                results[key] = {"run": str(Path(out_dir)), "llm_calls": info["llm_calls"],
                                "new_embeddings": info["new_embeddings"], "graph": info["graph"],
                                **{m: round(ev["overall"][m], 4) for m in METRICS},
                                "top1_standard": sum(1 for v in top1.values() if v in std_mods),
                                "n": ev["overall"]["n"]}
                per_q[key] = {q["id"]: q for q in ev["per_question"]}
                per_q[key + "#top1"] = top1
                per_q[key + "#preds"] = preds

    # check: the base variant on the 20 requirements must give the answers of Internship 1 (Neo4j, 30 Nov KG v0.2)
    repro = {}
    for lang in a.langs:
        f = ROOT / OFFICIAL[lang]
        if f.exists():
            off = {it["id"]: it for it in json.loads(f.read_text(encoding="utf-8"))["items"]}
            new = per_q.get(f"oca/{lang}/base#preds", {})
            repro[lang] = sum(1 for i, it in off.items()
                              if i in new and new[i]["modules"] == it["modules"] and new[i]["models"] == it["models"])
    tests = {}
    for qset in SETS:
        for lang in a.langs:
            b, c = per_q[f"{qset}/{lang}/base"], per_q[f"{qset}/{lang}/core"]
            ids = sorted(b)
            d = [c[i]["model_f1"] - b[i]["model_f1"] for i in ids]
            w = wilcoxon(d)
            lost = [i for i in ids if b[i]["first_correct_rank"] == 1 and c[i]["first_correct_rank"] != 1]
            gained = [i for i in ids if b[i]["first_correct_rank"] != 1 and c[i]["first_correct_rank"] == 1]
            tests[f"{qset}/{lang}"] = {"model_f1_wins_ties_losses": [sum(x > 0 for x in d), sum(x == 0 for x in d),
                                                                     sum(x < 0 for x in d)],
                                       "wilcoxon_p": w["p_value"], "hit1_lost": lost, "hit1_gained": gained,
                                       "top1_core": {i: per_q[f"{qset}/{lang}/core#top1"][i] for i in ids}}

    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"version": VERSION, "date": str(date.today()), "llm_calls": 0,
                                                  "snapshot": a.snapshot, "params": a.params, "variants": VARIANTS,
                                                  "question_sets": SETS, "results": results, "comparisons": tests,
                                                  "reproduces_internship1_pnollm": repro},
                                                 ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{VERSION}: P-noLLM, snapshot {a.snapshot}, 0 LLM calls")
    print(f"{'set/lang/variant':18s} {'Hit@1':>6s} {'MRR':>6s} {'modelF1':>8s} {'strict':>7s} {'top1 std':>9s} {'functions':>10s}")
    for k, r in results.items():
        print(f"{k:18s} {r['hit@1']:6.3f} {r['mrr']:6.3f} {r['model_f1']:8.3f} {r['model_f1_strict']:7.3f} "
              f"{r['top1_standard']:4d}/{r['n']:<4d} {r['graph']['functions']:10d}")
    for k, t in tests.items():
        print(f"{k}: model F1 core vs base {t['model_f1_wins_ties_losses']}, p = {t['wilcoxon_p']:.4f}; "
              f"Hit@1 lost {t['hit1_lost'] or '-'}, gained {t['hit1_gained'] or '-'}")
    print(f"Base variant reproduces the Internship 1 P-noLLM answers (module and models): "
          f"{ {k: f'{v}/20' for k, v in repro.items()} }")
    print(f"Wrote {out}/summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
