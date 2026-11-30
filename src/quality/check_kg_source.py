"""
G6: check the structural layer of the KG against the source code of the installed modules.

No LLM call, no write to Neo4j or PostgreSQL. Read only.

Truth (built by odoo_source.py from __manifest__.py and the Python model classes):
  DEPENDS_ON  manifest 'depends'
  DEFINES     module whose class creates the model (_name not in _inherit)
  EXTENDS     other modules with a class for the model (_inherit, or _name == _inherit)
  ADDS_FIELD  first module, in Odoo load order, that Odoo 18 gives the field xmlid to
              (the KG keeps the smallest ir_model_data id as owner). When two candidate modules
              do not depend on each other the order is install dependent: both are accepted.
  HAS_FIELD, RELATES_TO (extra): fields of each model after inheritance, comodel of relational fields

Two levels for ADDS_FIELD:
  resolved  Odoo inheritance rules applied (mixins, _inherits, magic fields, load order)  [main]
  literal   only fields written in the module's own class for that model
Each KG edge that is not literal gets the reason Odoo creates it (category), so every gap between
the two levels is explained.

Match: an edge (source, target) counts as matched when the same pair is in the truth set.
  Precision = matched KG edges / KG edges         (KG edges not supported by the source code)
  Recall    = truth pairs found in the KG / truth  (relations in the source code missing in the KG)

Usage (from ~/agentic-graphrag, venv activated):
    python src/quality/check_kg_source.py --src ~/odoo_src/addons oca/stock-logistics-workflow \\
        oca/stock-logistics-warehouse oca/stock-logistics-request --odoo-version "$(cat ~/odoo_src/VERSION)"
    python src/quality/check_kg_source.py --kg snapshot --snapshot data/snapshots/schema_20261124.json --src ...

Output: data/quality/kg_source_<YYYYMMDD>[_<tag>]/ with summary.json, metrics.csv, mismatches.csv,
adds_field_reasons.csv, parse_warnings.csv.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import odoo_source as osrc  # noqa: E402

VERSION = "kgsrc-v0.2"   # v0.2: snapshot reader follows Extractor v0.3 (RELATES_TO only for relational ttypes)
REL_TYPES = ["DEPENDS_ON", "DEFINES", "EXTENDS", "ADDS_FIELD", "HAS_FIELD", "RELATES_TO"]


# ---------------------------------------------------------------- KG side
def split_owners(rows, key_fn):
    """Same rule as extract_schema.split_owners: first record of each key = owner."""
    owners, extenders, seen = [], [], set()
    for r in rows:
        k = key_fn(r)
        (extenders if k in seen else owners).append(r)
        seen.add(k)
    return owners, extenders


KG_RELATIONAL_TTYPES = {"many2one", "one2many", "many2many"}  # same as extract_schema.RELATIONAL_TTYPES (v0.3)


def kg_from_snapshot(snap):
    """Rebuild the structural relations exactly as extract_schema.py v0.3 writes them
    (v0.2 also linked non-relational fields that have ir_model_fields.relation, open question 25)."""
    defines, extends = split_owners(snap["model_owners"], lambda r: r["model"])
    adds, _ = split_owners(snap["field_owners"], lambda r: (r["model"], r["name"]))
    return {
        "modules": {m["name"]: {"version": m.get("version"), "source": "oca" if m.get("is_oca") else "odoo"}
                    for m in snap["modules"]},
        "models": {m["name"] for m in snap["models"]},
        "DEPENDS_ON": {(r["module"], r["depends_on"]) for r in snap["deps"]},
        "DEFINES": {(r["module"], r["model"]) for r in defines},
        "EXTENDS": {(r["module"], r["model"]) for r in extends},
        "ADDS_FIELD": {(r["module"], r["model"], r["name"]) for r in adds},
        "HAS_FIELD": {(f["model"], f["name"]) for f in snap["fields"]},
        "RELATES_TO": {(f["model"], f["name"], f["relation"]) for f in snap["fields"]
                       if f.get("relation") and f.get("ttype") in KG_RELATIONAL_TTYPES},
    }


def kg_from_neo4j():
    from dotenv import load_dotenv
    from neo4j import GraphDatabase
    load_dotenv(".env")
    user, pwd = os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")
    if not user or not pwd:
        raise SystemExit("NEO4J_USERNAME and NEO4J_PASSWORD must be set in .env")
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    q = {
        "modules": "MATCH (m:Module) RETURN m.name AS a, m.version AS v, m.source AS s",
        "models": "MATCH (m:Model) RETURN m.name AS a",
        "DEPENDS_ON": "MATCH (a:Module)-[:DEPENDS_ON]->(b:Module) RETURN a.name AS a, b.name AS b",
        "DEFINES": "MATCH (a:Module)-[:DEFINES]->(b:Model) RETURN a.name AS a, b.name AS b",
        "EXTENDS": "MATCH (a:Module)-[:EXTENDS]->(b:Model) RETURN a.name AS a, b.name AS b",
        "ADDS_FIELD": "MATCH (a:Module)-[:ADDS_FIELD]->(f:Field) RETURN a.name AS a, f.model AS b, f.name AS c",
        "HAS_FIELD": "MATCH (m:Model)-[:HAS_FIELD]->(f:Field) RETURN m.name AS a, f.name AS b",
        "RELATES_TO": "MATCH (m:Model)-[:HAS_FIELD]->(f:Field)-[:RELATES_TO]->(t:Model) "
                      "RETURN m.name AS a, f.name AS b, t.name AS c",
    }
    out = {}
    with GraphDatabase.driver(uri, auth=(user, pwd)) as driver:
        driver.verify_connectivity()
        for k, cy in q.items():
            recs, _, _ = driver.execute_query(cy, database_="neo4j")
            if k == "modules":
                out[k] = {r["a"]: {"version": r["v"], "source": r["s"]} for r in recs}
            elif k == "models":
                out[k] = {r["a"] for r in recs}
            elif k in ("ADDS_FIELD", "RELATES_TO"):
                out[k] = {(r["a"], r["b"], r["c"]) for r in recs}
            else:
                out[k] = {(r["a"], r["b"]) for r in recs}
    return out


# ---------------------------------------------------------------- source side
def build_truth(src_roots, modules):
    warnings = []
    dirs = osrc.find_modules(src_roots, modules)
    missing = sorted(set(modules) - set(dirs))
    manifests = {m: osrc.read_manifest(p) for m, p in dirs.items()}
    sim = osrc.simulate(dirs, manifests, warnings)
    tdeps = osrc.transitive_deps(manifests)
    reg = sim["registry"]
    truth = {
        "DEPENDS_ON": {(m, d) for m, man in manifests.items() for d in man["depends"]},
        "DEFINES": {(st["original_module"], x) for x, st in reg.models.items()},
        "EXTENDS": {(m, x) for x, mods in sim["model_xmlids"].items() for m in mods
                    if m != reg.models[x]["original_module"]},
        "HAS_FIELD": {(x, f) for x, fs in sim["fields"].items() for f in fs},
        "RELATES_TO": {(x, f, i["comodel"]) for x, fs in sim["fields"].items() for f, i in fs.items()
                       if i["type"] in osrc.RELATIONAL and i["comodel"]},
    }
    # ADDS_FIELD: candidates = modules with the xmlid that do not depend on another candidate
    owners = {}
    for key, mods in sim["field_xmlids"].items():
        cands = [m for m in mods if not any(o in tdeps.get(m, set()) for o in mods if o != m)]
        owners[key] = {"first": mods[0], "candidates": cands, "all": mods}
    return {"dirs": dirs, "missing": missing, "manifests": manifests, "sim": sim, "tdeps": tdeps,
            "truth": truth, "owners": owners, "warnings": warnings}


def literal_first_declarations(src):
    """{(model, field): [modules]}: modules that write the field literally in their class for the model,
    keeping only the first declarations (a redeclaration by a module that depends on another declaring
    module is dropped). Several modules remain when they do not depend on each other (install order)."""
    by_key = defaultdict(list)
    for (m, x, f) in src["sim"]["literal_fields"]:
        by_key[(x, f)].append(m)
    out = {}
    for (x, f), mods in by_key.items():
        out[(x, f)] = [m for m in mods if not any(o in src["tdeps"].get(m, set()) for o in mods if o != m)]
    return out


def adds_field_reason(src, m, x, f):
    """Why Odoo gives module m the xmlid of field x.f (resolved level)."""
    reg = src["sim"]["registry"]
    st = reg.models.get(x)
    info = src["sim"]["fields"].get(x, {}).get(f)
    if st is None or info is None:
        return "not_in_source"
    if (m, x, f) in src["sim"]["literal_fields"]:
        return "literal"
    if m == st["original_module"]:
        if f in osrc.MAGIC + osrc.MAGIC_LOG and "magic" in info["via"]:
            return "magic_field"
        if "inherits" in info["via"] or "auto_delegate" in info["via"]:
            return "delegated_inherits_at_definition"
        return "inherited_from_parent_at_definition"
    if m in info["modules"]:
        if "inherits" in info["via"] or "inherited_flag" in info["via"]:
            return "delegated_inherits_parent_field"
        return "declared_on_parent_model"
    if any(pm == m for pm in st["parents"].values()):
        return "parent_introduced_by_module"
    return "other"


# ---------------------------------------------------------------- comparison
def prf(matched_kg, n_kg, matched_truth, n_truth):
    p = matched_kg / n_kg if n_kg else None
    r = matched_truth / n_truth if n_truth else None
    f1 = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {"kg": n_kg, "truth": n_truth, "matched_kg": matched_kg, "matched_truth": matched_truth,
            "precision": p, "recall": r, "f1": f1}


def compare(kg, src):
    """Return metrics {(relation, level, group): prf} and the list of mismatches."""
    truth, owners = src["truth"], src["owners"]
    scope = set(kg["modules"]) & set(src["dirs"])  # modules present on both sides
    group = {m: (kg["modules"].get(m, {}).get("source") or "odoo") for m in kg["modules"]}
    metrics, mism = {}, []

    def where_model(m, x):
        st = src["sim"]["registry"].models.get(x)
        if not st:
            return ""
        for c in st["classes"]:
            if c["module"] == m:
                return f"{c['file']}:{c['line']}"
        return ""

    def add_metrics(rel, level, kg_items, truth_items, matched_kg, matched_truth, gkey):
        for g in ("all", "odoo", "oca"):
            sel = (lambda it: True) if g == "all" else (lambda it, g=g: group.get(gkey(it)) == g)
            mk = [i for i in kg_items if sel(i)]
            tt = [i for i in truth_items if sel(i)]
            metrics[(rel, level, g)] = prf(sum(1 for i in mk if i in matched_kg), len(mk),
                                           sum(1 for i in tt if i in matched_truth), len(tt))

    # pair relations
    for rel in ("DEPENDS_ON", "DEFINES", "EXTENDS"):
        k = {p for p in kg[rel] if p[0] in scope}
        t = {p for p in truth[rel] if p[0] in scope}
        add_metrics(rel, "resolved", k, t, k & t, k & t, lambda it: it[0])
        for a, b in sorted(k - t):
            mism.append({"relation": rel, "level": "resolved", "kind": "kg_only", "module": a,
                         "model": b if rel != "DEPENDS_ON" else "", "field": "",
                         "detail": f"depends_on {b}" if rel == "DEPENDS_ON" else "", "evidence": ""})
        for a, b in sorted(t - k):
            ev = f"{a}/__manifest__.py" if rel == "DEPENDS_ON" else where_model(a, b)
            mism.append({"relation": rel, "level": "resolved", "kind": "source_only", "module": a,
                         "model": b if rel != "DEPENDS_ON" else "", "field": "",
                         "detail": f"depends_on {b}" if rel == "DEPENDS_ON" else "", "evidence": ev})

    # ADDS_FIELD, resolved level
    kg_af = {e for e in kg["ADDS_FIELD"] if e[0] in scope}
    kg_owner = {(x, f): m for m, x, f in kg_af}
    t_keys = {k for k, o in owners.items() if o["first"] in scope}
    matched_kg = {(m, x, f) for m, x, f in kg_af if (x, f) in owners and m in owners[(x, f)]["candidates"]}
    matched_t = {k for k in t_keys if kg_owner.get(k) in owners[k]["candidates"]}
    t_items = {(owners[k]["first"], k[0], k[1]) for k in t_keys}
    matched_t_items = {(owners[k]["first"], k[0], k[1]) for k in matched_t}
    add_metrics("ADDS_FIELD", "resolved", kg_af, t_items, matched_kg, matched_t_items, lambda it: it[0])
    ambiguous = sum(1 for k in t_keys if len(owners[k]["candidates"]) > 1)
    for m, x, f in sorted(kg_af - matched_kg):
        o = owners.get((x, f))
        mism.append({"relation": "ADDS_FIELD", "level": "resolved",
                     "kind": "owner_differs" if o else "kg_only", "module": m, "model": x, "field": f,
                     "detail": f"source owner(s): {', '.join(o['candidates'])}; all xmlids: {', '.join(o['all'])}"
                     if o else "field has no xmlid in the source simulation", "evidence": ""})
    for x, f in sorted(t_keys - matched_t):
        if (x, f) in kg_owner:
            continue  # already listed as owner_differs
        o = owners[(x, f)]
        decl = src["sim"]["fields"].get(x, {}).get(f, {}).get("decl") or []
        mism.append({"relation": "ADDS_FIELD", "level": "resolved", "kind": "source_only", "module": o["first"],
                     "model": x, "field": f, "detail": f"reason: {adds_field_reason(src, o['first'], x, f)}",
                     "evidence": f"{decl[0][1]}:{decl[0][2]}" if decl else ""})

    # ADDS_FIELD, literal level
    lit = {k: v for k, v in literal_first_declarations(src).items() if v[0] in scope}
    lit_items = {(v[0], x, f) for (x, f), v in lit.items()}
    lit_kg = {(m, x, f) for m, x, f in kg_af if m in lit.get((x, f), [])}
    lit_found = {(v[0], x, f) for (x, f), v in lit.items() if kg_owner.get((x, f)) in v}
    add_metrics("ADDS_FIELD", "literal", kg_af, lit_items, lit_kg, lit_found, lambda it: it[0])

    # reasons for every KG ADDS_FIELD edge (explains the gap literal -> resolved)
    reasons = []
    for m, x, f in sorted(kg_af):
        reasons.append({"module": m, "model": x, "field": f, "reason": adds_field_reason(src, m, x, f),
                        "literal": (m, x, f) in lit_kg})

    # HAS_FIELD, RELATES_TO (models of the KG only)
    for rel in ("HAS_FIELD", "RELATES_TO"):
        k, t = set(kg[rel]), set(truth[rel])
        add_metrics(rel, "resolved", k, t, k & t, k & t, lambda it: None)
        for it in sorted(k - t):
            mism.append({"relation": rel, "level": "resolved", "kind": "kg_only", "module": "",
                         "model": it[0], "field": it[1], "detail": it[2] if rel == "RELATES_TO" else "",
                         "evidence": ""})
        for it in sorted(t - k):
            mism.append({"relation": rel, "level": "resolved", "kind": "source_only", "module": "",
                         "model": it[0], "field": it[1], "detail": it[2] if rel == "RELATES_TO" else "",
                         "evidence": ""})
    for key in list(metrics):
        if key[0] in ("HAS_FIELD", "RELATES_TO") and key[2] != "all":
            del metrics[key]
    return metrics, mism, reasons, ambiguous


def xmlid_check(snap, src):
    """Diagnostic: every ir_model_data xmlid of models and fields (not only the first owner)."""
    kg_m = {(r["module"], r["model"]) for r in snap["model_owners"]}
    kg_f = {(r["module"], r["model"], r["name"]) for r in snap["field_owners"]}
    s_m = {(m, x) for x, mods in src["sim"]["model_xmlids"].items() for m in mods}
    s_f = {(m, x, f) for (x, f), mods in src["sim"]["field_xmlids"].items() for m in mods}
    return {"model_xmlids": prf(len(kg_m & s_m), len(kg_m), len(kg_m & s_m), len(s_m)),
            "field_xmlids": prf(len(kg_f & s_f), len(kg_f), len(kg_f & s_f), len(s_f)),
            "model_xmlids_kg_only": sorted(map(list, kg_m - s_m)),
            "model_xmlids_source_only": sorted(map(list, s_m - kg_m)),
            "field_xmlids_kg_only": sorted(map(list, kg_f - s_f))[:200],
            "field_xmlids_source_only": sorted(map(list, s_f - kg_f))[:200]}


# ---------------------------------------------------------------- output
def fmt(v):
    return "-" if v is None else f"{v:.4f}"


def git_head(path):
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def latest_snapshot():
    snaps = sorted(p for p in Path("data/snapshots").glob("schema_2*.json") if "incremental" not in p.name)
    return snaps[-1] if snaps else None


def main():
    ap = argparse.ArgumentParser(description="Check the KG structural layer against module source code (G6)")
    ap.add_argument("--src", nargs="+", required=True,
                    help="Folders that contain the module folders (Odoo addons, OCA repositories)")
    ap.add_argument("--kg", choices=["neo4j", "snapshot"], default="neo4j",
                    help="Read the KG from Neo4j (default) or rebuild it from a schema snapshot")
    ap.add_argument("--snapshot", help="schema_YYYYMMDD.json (default: latest full snapshot); also used "
                                       "for the xmlid diagnostic")
    ap.add_argument("--odoo-version", default="", help="Version string of the Odoo source (recorded only)")
    ap.add_argument("--out-root", default="data/quality")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    snap_path = Path(args.snapshot) if args.snapshot else latest_snapshot()
    snap = json.loads(snap_path.read_text(encoding="utf-8")) if snap_path and snap_path.is_file() else None
    if args.kg == "snapshot":
        if snap is None:
            raise SystemExit("No snapshot found; give --snapshot")
        kg = kg_from_snapshot(snap)
    else:
        kg = kg_from_neo4j()
    print(f"KG ({args.kg}): {len(kg['modules'])} modules, {len(kg['models'])} models, "
          f"{len(kg['ADDS_FIELD'])} ADDS_FIELD")

    src = build_truth(args.src, sorted(kg["modules"]))
    print(f"Source: {len(src['dirs'])}/{len(kg['modules'])} modules found"
          + (f"; missing: {', '.join(src['missing'])}" if src["missing"] else ""))
    version_diff = []
    for m, man in src["manifests"].items():
        kv = kg["modules"].get(m, {}).get("version")
        sv = osrc.odoo_series_version(man.get("version"))
        if kv and kv != sv:
            version_diff.append({"module": m, "kg_version": kv, "source_version": sv})
    if version_diff:
        print(f"WARNING: {len(version_diff)} modules have a different version in the source than in the KG "
              f"(e.g. {version_diff[0]})")

    metrics, mism, reasons, ambiguous = compare(kg, src)
    xmlids = xmlid_check(snap, src) if snap is not None else None
    elapsed = round(time.perf_counter() - t0, 2)

    out = Path(args.out_root) / (f"kg_source_{date.today():%Y%m%d}" + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["relation", "level", "group", "kg", "truth", "matched_kg", "matched_truth",
                    "precision", "recall", "f1"])
        for (rel, level, g), v in metrics.items():
            w.writerow([rel, level, g, v["kg"], v["truth"], v["matched_kg"], v["matched_truth"],
                        fmt(v["precision"]), fmt(v["recall"]), fmt(v["f1"])])
    cols = ["relation", "level", "kind", "module", "model", "field", "detail", "evidence"]
    with open(out / "mismatches.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(mism)
    with open(out / "adds_field_reasons.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["module", "model", "field", "reason", "literal"])
        w.writeheader()
        w.writerows(reasons)
    with open(out / "parse_warnings.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["kind", "where", "detail"])
        w.writerows(src["warnings"])

    reason_counts = Counter(r["reason"] for r in reasons)
    summary = {
        "date": f"{date.today():%Y%m%d}",
        "checker_version": VERSION,
        "kg_source": args.kg,
        "snapshot": str(snap_path) if snap_path else None,
        "odoo_source_version": args.odoo_version,
        "source_roots": [{"path": str(Path(r)), "git_head": git_head(r)} for r in args.src],
        "modules_in_kg": len(kg["modules"]),
        "modules_found_in_source": len(src["dirs"]),
        "modules_missing_in_source": src["missing"],
        "load_order": src["sim"]["order"],
        "version_differences": version_diff,
        "metrics": [{"relation": k[0], "level": k[1], "group": k[2], **v} for k, v in metrics.items()],
        "mismatch_counts": Counter(f"{m['relation']}:{m['kind']}" for m in mism),
        "adds_field_reasons": reason_counts,
        "adds_field_order_dependent": ambiguous,
        "parse_warnings": Counter(w[0] for w in src["warnings"]),
        "xmlid_check": xmlids,
        "seconds": elapsed,
        "llm_calls": 0,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=list),
                                      encoding="utf-8")

    print(f"\n{'relation':<11} {'level':<9} {'group':<5} {'KG':>6} {'truth':>6} {'P':>7} {'R':>7} {'F1':>7}")
    for (rel, level, g), v in metrics.items():
        print(f"{rel:<11} {level:<9} {g:<5} {v['kg']:>6} {v['truth']:>6} {fmt(v['precision']):>7} "
              f"{fmt(v['recall']):>7} {fmt(v['f1']):>7}")
    print(f"\nMismatches: {len(mism)} {dict(summary['mismatch_counts'])}")
    print(f"ADDS_FIELD reasons: {dict(reason_counts)}")
    print(f"ADDS_FIELD with install-order dependent owner: {ambiguous}")
    if xmlids:
        print(f"xmlid diagnostic (snapshot {snap_path.name}): models P {fmt(xmlids['model_xmlids']['precision'])} "
              f"R {fmt(xmlids['model_xmlids']['recall'])}; fields P {fmt(xmlids['field_xmlids']['precision'])} "
              f"R {fmt(xmlids['field_xmlids']['recall'])}")
    print(f"Parse warnings: {dict(summary['parse_warnings'])}")
    print(f"Time: {elapsed} s, LLM calls: 0")
    print(f"Saved to: {out}")


if __name__ == "__main__":
    main()
