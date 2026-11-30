"""
G6 (part 2): KG probes. A fixed set of questions with answers taken from the module source code,
answered by Cypher on the KG. Used as a regression test after every KG update and as a quality gate
in the automated update chain (G4).

No LLM call, no write to Neo4j or PostgreSQL.

The answers ("truth") come from the source code, not from the KG: check_kg_source.build_truth()
reads the manifests and model classes and simulates the Odoo 18 registry (resolved level, D33).

Probe types (relation, answer kind):
  depends_direct       DEPENDS_ON           set   Which modules does M depend on directly?
  depends_closure      DEPENDS_ON*          set   Which modules must be installed for M (direct and indirect)?
  model_definer        DEFINES (reverse)    one   Which module defines the model X?
  module_defines       DEFINES              set   Which new models does M define?
  module_extends       EXTENDS              set   Which existing models does M extend?
  model_extenders      EXTENDS (reverse)    set   Which modules extend the model X?
  field_owner          ADDS_FIELD (reverse) one   Which module adds the field f to X?
  module_model_fields  ADDS_FIELD           set   Which fields does M add to X?
  field_target         RELATES_TO           one   Which model does the field X.f point to? (or none)
  link_target          LINKS_TO             one   Which model can X reach directly through f? (or none)

Correct:
  one : the KG returns exactly one value and it is in the expected list (several values are accepted
        when the owner depends on the install order); expected [] means the KG must return nothing
  set : required <= KG answer <= required + optional (optional = fields whose owner depends on the
        install order); an empty expected set means the KG must return nothing
  every probe also checks that its subject (module, model, field node) exists in the KG, so that an
  empty answer is not counted as correct when the node is missing

Selection (stable): items are ranked inside each stratum by sha256(seed | probe_id) and the first k
are kept, so adding modules never changes the probes already chosen. OCA: every item; Odoo: quotas.

Known issues (known_issues.csv): a failing probe whose KG answer is exactly the recorded wrong answer
is reported as known_issue and does not fail the gate. A recorded probe that now passes is reported
as known_issue_resolved (remove the line).

Exit code of "run": 0 = pass (known issues only), 1 = at least one failing probe, 2 = cannot run.

Usage (from ~/agentic-graphrag, venv activated):
  python src/quality/kg_probes.py generate --src ~/odoo_src/addons oca/stock-logistics-workflow \\
      oca/stock-logistics-warehouse oca/stock-logistics-request --odoo-version "$(cat ~/odoo_src/VERSION)"
  python src/quality/kg_probes.py run
  python src/quality/kg_probes.py run --kg snapshot --snapshot data/snapshots/schema_20261124.json --tag snap
  # later, after new modules are installed (keeps every old probe, adds probes for the new modules):
  python src/quality/kg_probes.py generate --src ... --base data/quality/kg_probes/probes_v1.jsonl \\
      --out data/quality/kg_probes/probes_v2.jsonl [--accept-changes]
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_kg_source as chk  # noqa: E402
import odoo_source as osrc  # noqa: E402

VERSION = "kgprobe-v0.1"
SEED = "kgprobe-v1"
DEFAULT_DIR = Path("data/quality/kg_probes")
DEFAULT_PROBES = DEFAULT_DIR / "probes_v1.jsonl"
DEFAULT_KNOWN = DEFAULT_DIR / "known_issues.csv"

# kind, subject keys checked in the KG, question, Cypher pattern (answer variable a), returned value
TYPES = {
    "depends_direct": ("set", ["module"], "Which modules does `{module}` depend on directly?",
                       "(:Module {name: $module})-[:DEPENDS_ON]->(a:Module)", "a.name"),
    "depends_closure": ("set", ["module"],
                        "Which modules must be installed for `{module}` (direct and indirect dependencies)?",
                        "(:Module {name: $module})-[:DEPENDS_ON*1..]->(a:Module)", "a.name"),
    "model_definer": ("one", ["model"], "Which module defines the model `{model}`?",
                      "(a:Module)-[:DEFINES]->(:Model {name: $model})", "a.name"),
    "module_defines": ("set", ["module"], "Which new models does `{module}` define?",
                       "(:Module {name: $module})-[:DEFINES]->(a:Model)", "a.name"),
    "module_extends": ("set", ["module"], "Which existing models does `{module}` extend?",
                       "(:Module {name: $module})-[:EXTENDS]->(a:Model)", "a.name"),
    "model_extenders": ("set", ["model"], "Which modules extend the model `{model}`?",
                        "(a:Module)-[:EXTENDS]->(:Model {name: $model})", "a.name"),
    "field_owner": ("one", ["field"], "Which module adds the field `{field}` to `{model}`?",
                    "(a:Module)-[:ADDS_FIELD]->(:Field {key: $key})", "a.name"),
    "module_model_fields": ("set", ["module", "model"], "Which fields does `{module}` add to `{model}`?",
                            "(:Module {name: $module})-[:ADDS_FIELD]->(a:Field {model: $model})", "a.name"),
    "field_target": ("one", ["field"], "Which model does the field `{model}.{field}` point to?",
                     "(:Field {key: $key})-[:RELATES_TO]->(a:Model)", "a.name"),
    "link_target": ("one", ["field"], "Which model can `{model}` reach directly through the field `{field}`?",
                    "(:Model {name: $model})-[:LINKS_TO {via: $field}]->(a:Model)", "a.name"),
}
TYPE_ORDER = list(TYPES)

# Odoo quotas per generation batch (OCA: every item). Strata are listed in the probe file.
QUOTAS = {
    "depends_direct": None, "depends_closure": None, "module_defines": None, "module_extends": None,
    "model_definer": {"per_module": 1, "total": 60},
    "model_extenders": {"total": 20},
    "field_owner": {"per_stratum": 30},  # strata = reason of the xmlid (check_kg_source.adds_field_reason)
    "module_model_fields": {"per_stratum": 10},
    "field_target": {"per_stratum": 30, "strata_all": ["none_declared_comodel"], "none_total": 20},
    "link_target": {"per_stratum": 30, "strata_all": ["none_declared_comodel"], "none_total": 20},
}
ALWAYS = {"order_dependent", "none_declared_comodel"}  # strata kept in full in every group


def rank(pid):
    """Stable rank of a probe inside its stratum. field_target and link_target rank by the field only,
    so both types select the same fields."""
    t, key = pid.split(":", 1)
    if t in ("field_target", "link_target"):
        pid = f"field:{key}"
    return hashlib.sha256(f"{SEED}|{pid}".encode()).hexdigest()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- candidates from the source truth
def candidates(src, kg_modules):
    """Every possible probe, keyed by probe id. Each candidate carries its group (odoo/oca), stratum,
    and 'module' (the module the probe belongs to, used for batches of new modules)."""
    grp = {m: (i.get("source") or "odoo") for m, i in kg_modules.items()}
    scope = set(kg_modules) & set(src["dirs"])
    reg, sim, truth, owners = src["sim"]["registry"], src["sim"], src["truth"], src["owners"]
    out = {}

    def add(ptype, key, params, expected, group, stratum, module, optional=(), extra=None):
        pid = f"{ptype}:{key}"
        kind, _, question, _, _ = TYPES[ptype]
        q = question.format(**params)
        out[pid] = {"id": pid, "type": ptype, "kind": kind, "group": group, "stratum": stratum,
                    "module": module, "params": params, "question": q,
                    "expected": sorted(expected), "optional": sorted(optional), **(extra or {})}

    deps = defaultdict(set)
    for a, b in truth["DEPENDS_ON"]:
        deps[a].add(b)
    defines, extends, extenders = defaultdict(set), defaultdict(set), defaultdict(set)
    for a, x in truth["DEFINES"]:
        defines[a].add(x)
    for a, x in truth["EXTENDS"]:
        extends[a].add(x)
        if a in scope:
            extenders[x].add(a)

    for m in sorted(scope):
        p = {"module": m}
        add("depends_direct", m, p, deps[m], grp[m], "empty" if not deps[m] else "nonempty", m)
        td = src["tdeps"].get(m, set())
        add("depends_closure", m, p, td, grp[m], "empty" if not td else "nonempty", m)
        add("module_defines", m, p, defines[m], grp[m], "empty" if not defines[m] else "nonempty", m)
        add("module_extends", m, p, extends[m], grp[m], "empty" if not extends[m] else "nonempty", m)

    for x, st in reg.models.items():
        d = st["original_module"]
        if d not in scope:
            continue
        add("model_definer", x, {"model": x}, [d], grp[d], d, d)
        if extenders[x]:
            g = "oca" if any(grp[e] == "oca" for e in extenders[x]) else grp[d]
            add("model_extenders", x, {"model": x}, extenders[x], g,
                "extended_by_oca" if g == "oca" else "extended", d)

    # ADDS_FIELD, one probe per field
    fields_of = defaultdict(lambda: defaultdict(lambda: ([], [])))  # module -> model -> (required, optional)
    for (x, f), o in owners.items():
        if o["first"] not in scope:
            continue
        cands = o["candidates"]
        reason = chk.adds_field_reason(src, o["first"], x, f)
        stratum = "order_dependent" if len(cands) > 1 else reason
        add("field_owner", f"{x}.{f}", {"model": x, "field": f, "key": f"{x}:{f}"}, cands, grp[o["first"]],
            stratum, o["first"], extra={"reason": reason})
        for c in cands:
            (fields_of[c][x][0] if len(cands) == 1 else fields_of[c][x][1]).append(f)

    for m in sorted(scope):
        foot = defines[m] | extends[m] | set(fields_of[m])
        for x in sorted(foot):
            req, opt = fields_of[m][x] if x in fields_of[m] else ([], [])
            if x in defines[m]:
                stratum = "defines"
            elif x in extends[m]:
                stratum = "extends" if (req or opt) else "extends_no_field"
            else:
                stratum = "fields_only"  # e.g. fields received through _inherits
            add("module_model_fields", f"{m}@{x}", {"module": m, "model": x}, req, grp[m], stratum, m,
                optional=opt)

    # RELATES_TO / LINKS_TO, one probe per field of the final registry
    for x, fs in sim["fields"].items():
        st = reg.models[x]
        if st["original_module"] not in scope:
            continue
        declared = {f: c["fields"][f]["comodel_kw"] for c in st["classes"] for f in c["fields"]
                    if c["fields"][f].get("comodel_kw")}
        for f, info in fs.items():
            o = owners.get((x, f))
            owner = o["first"] if o else st["original_module"]
            if owner not in scope:
                continue
            if info["type"] in osrc.RELATIONAL:
                if not info["comodel"]:
                    continue  # comodel unknown statically: no probe
                exp, stratum = [info["comodel"]], info["type"].lower()
            else:
                exp = []
                stratum = "none_declared_comodel" if f in declared else "none"
            params = {"model": x, "field": f, "key": f"{x}:{f}"}
            extra = {"declared_comodel": declared[f]} if f in declared else None
            add("field_target", f"{x}.{f}", params, exp, grp[owner], stratum, owner, extra=extra)
            add("link_target", f"{x}.{f}", params, exp, grp[owner], stratum, owner, extra=extra)
    return out


def select(cands, modules=None):
    """Probe ids to keep. modules: only candidates that belong to these modules (a generation batch)."""
    pool = [c for c in cands.values() if modules is None or c["module"] in modules]
    keep = set()
    by_type = defaultdict(list)
    for c in pool:
        by_type[c["type"]].append(c)
    for t, items in by_type.items():
        q = QUOTAS[t]
        items.sort(key=lambda c: rank(c["id"]))
        for c in items:
            if c["group"] == "oca" or q is None or c["stratum"] in ALWAYS:
                keep.add(c["id"])
        odoo = [c for c in items if c["id"] not in keep]
        if q is None:
            continue
        if "per_module" in q:  # model_definer: one per defining module, then fill up to total
            chosen, seen = [], set()
            for c in odoo:
                if c["stratum"] not in seen:
                    seen.add(c["stratum"])
                    chosen.append(c["id"])
            for c in odoo:
                if len(chosen) >= q["total"]:
                    break
                if c["id"] not in chosen:
                    chosen.append(c["id"])
            keep.update(chosen)
        elif "per_stratum" in q:
            n = Counter()
            for c in odoo:
                if c["stratum"] == "none":
                    lim = q.get("none_total", q["per_stratum"])
                else:
                    lim = q["per_stratum"]
                if n[c["stratum"]] < lim:
                    n[c["stratum"]] += 1
                    keep.add(c["id"])
        else:
            keep.update(c["id"] for c in odoo[:q["total"]])
    # "none" probes of field_target / link_target are counted over both groups (no OCA "take all")
    for t in ("field_target", "link_target"):
        nones = sorted((c for c in pool if c["type"] == t and c["stratum"] == "none"), key=lambda c: rank(c["id"]))
        for c in nones:
            keep.discard(c["id"])
        keep.update(c["id"] for c in nones[:QUOTAS[t]["none_total"]])
    return keep


def probe_record(c):
    keys = ["id", "type", "kind", "group", "stratum", "module", "params", "question", "expected", "optional",
            "reason", "declared_comodel"]
    return {k: c[k] for k in keys if k in c}


def write_probes(path, probes):
    probes = sorted(probes, key=lambda p: (TYPE_ORDER.index(p["type"]), p["id"]))
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for p in probes:
            fh.write(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n")
    return probes


def load_probes(path, check_meta=True):
    path = Path(path)
    probes = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    meta_path = path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else None
    if check_meta:
        if meta is None:
            raise SystemExit(f"Missing {meta_path}")
        if meta.get("sha256") != sha256_file(path):
            raise SystemExit(f"{path} was changed after generation (sha256 differs from {meta_path.name})")
    return probes, meta


def counts(probes):
    out = defaultdict(lambda: defaultdict(Counter))
    for p in probes:
        out[p["type"]][p["group"]][p["stratum"]] += 1
    return {t: {g: dict(s) for g, s in gs.items()} for t, gs in out.items()}


def read_kg(args):
    if args.kg == "snapshot":
        snap_path = Path(args.snapshot) if args.snapshot else chk.latest_snapshot()
        if not snap_path or not snap_path.is_file():
            raise SystemExit("No snapshot found; give --snapshot")
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        kg = chk.kg_from_snapshot(snap)
        kg["LINKS_TO"] = set(kg["RELATES_TO"])  # Extractor writes one LINKS_TO {via: field} per RELATES_TO
        kg["FIELDS"] = set(kg["HAS_FIELD"])
        return kg, str(snap_path)
    return chk.kg_from_neo4j(), "neo4j"


def cmd_generate(args):
    t0 = time.perf_counter()
    out = Path(args.out)
    meta_out = out.with_suffix(".meta.json")
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists (probe sets are fixed; use --out for a new version, or --force)")
    kg, kg_src = read_kg(args)
    src = chk.build_truth(args.src, sorted(kg["modules"]))
    print(f"KG ({kg_src}): {len(kg['modules'])} modules; source: {len(src['dirs'])} found"
          + (f"; missing: {', '.join(src['missing'])}" if src["missing"] else ""))
    cands = candidates(src, kg["modules"])
    scope = sorted(set(kg["modules"]) & set(src["dirs"]))
    changes = []
    if args.base:
        base, base_meta = load_probes(args.base)
        old_mods = set((base_meta or {}).get("modules", []))
        new_mods = set(scope) - old_mods
        probes = []
        for p in base:
            c = cands.get(p["id"])
            if c is None:
                changes.append({"id": p["id"], "change": "removed", "old_expected": ";".join(p["expected"]),
                                "new_expected": "", "old_optional": ";".join(p["optional"]), "new_optional": ""})
                continue
            if c["expected"] != p["expected"] or c["optional"] != p["optional"]:
                changes.append({"id": p["id"], "change": "expected_changed",
                                "old_expected": ";".join(p["expected"]), "new_expected": ";".join(c["expected"]),
                                "old_optional": ";".join(p["optional"]), "new_optional": ";".join(c["optional"])})
                probes.append({**probe_record(c), "added_in": p.get("added_in")})
            else:
                probes.append(p)
        base_ids = {p["id"] for p in base}
        new_ids = select(cands, new_mods) - base_ids
        probes += [{**probe_record(cands[i]), "added_in": out.stem} for i in sorted(new_ids)]
        print(f"Base {args.base}: {len(base)} probes kept/checked, {len(changes)} changed or removed; "
              f"new modules: {', '.join(sorted(new_mods)) or '-'}; new probes: {len(new_ids)}")
        if changes:
            ch_path = out.with_name(out.stem + "_changes.csv")
            with open(ch_path, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(changes[0]))
                w.writeheader()
                w.writerows(changes)
            print(f"Changes written to {ch_path}")
            if not args.accept_changes:
                print("Review the changes, then run again with --accept-changes. Nothing else written.")
                return 1
    else:
        probes = [{**probe_record(cands[i]), "added_in": out.stem} for i in sorted(select(cands))]
    out.parent.mkdir(parents=True, exist_ok=True)
    probes = write_probes(out, probes)
    meta = {
        "probe_set": out.stem,
        "generator_version": VERSION,
        "seed": SEED,
        "quotas": QUOTAS,
        "created": f"{date.today():%Y%m%d}",
        "base": str(args.base) if args.base else None,
        "changes_accepted": len(changes),
        "kg_module_list_from": kg_src,
        "odoo_source_version": args.odoo_version,
        "source_roots": [{"path": str(Path(r)), "git_head": chk.git_head(r)} for r in args.src],
        "modules": scope,
        "modules_missing_in_source": src["missing"],
        "candidates": len(cands),
        "probes": len(probes),
        "by_type": dict(Counter(p["type"] for p in probes)),
        "by_type_group_stratum": counts(probes),
        "parse_warnings": dict(Counter(w[0] for w in src["warnings"])),
        "sha256": sha256_file(out),
        "seconds": round(time.perf_counter() - t0, 2),
        "llm_calls": 0,
    }
    meta_out.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{'type':<20} {'odoo':>6} {'oca':>6} {'total':>6}")
    for t in TYPE_ORDER:
        g = Counter(p["group"] for p in probes if p["type"] == t)
        print(f"{t:<20} {g['odoo']:>6} {g['oca']:>6} {g['odoo'] + g['oca']:>6}")
    print(f"{'all':<20} {sum(p['group'] == 'odoo' for p in probes):>6} "
          f"{sum(p['group'] == 'oca' for p in probes):>6} {len(probes):>6}")
    print(f"\nCandidates: {len(cands)}; probes: {len(probes)}; sha256 {meta['sha256'][:12]}")
    print(f"Saved: {out}, {meta_out}  ({meta['seconds']} s, LLM calls: 0)")
    return 0


# ---------------------------------------------------------------- answering
def cypher_batch(ptype):
    _, _, _, pattern, ret = TYPES[ptype]
    pat = pattern.replace("$", "it.")
    return (f"// probe:{ptype}\nUNWIND $items AS it\nOPTIONAL MATCH {pat}\n"
            f"RETURN it.id AS id, collect(DISTINCT {ret}) AS answer")


def cypher_single(p):
    """The same query for one probe, with literal values (paste into Neo4j Browser)."""
    _, _, _, pattern, ret = TYPES[p["type"]]
    q = pattern
    for k in sorted(p["params"], key=len, reverse=True):
        q = q.replace(f"${k}", json.dumps(p["params"][k]))
    return f"MATCH {q} RETURN DISTINCT {ret} AS answer ORDER BY answer"


SUBJECT_QUERIES = {
    "modules": "// subjects:modules\nMATCH (m:Module) RETURN m.name AS a, null AS b",
    "models": "// subjects:models\nMATCH (m:Model) RETURN m.name AS a, null AS b",
    "fields": "// subjects:fields\nMATCH (f:Field) RETURN f.model AS a, f.name AS b",
}


def answer_neo4j(probes):
    from dotenv import load_dotenv
    from neo4j import GraphDatabase
    load_dotenv(".env")
    user, pwd = os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")
    if not user or not pwd:
        raise SystemExit("NEO4J_USERNAME and NEO4J_PASSWORD must be set in .env")
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    answers, subjects = {}, {}
    with GraphDatabase.driver(uri, auth=(user, pwd)) as driver:
        driver.verify_connectivity()
        for k, cy in SUBJECT_QUERIES.items():
            recs, _, _ = driver.execute_query(cy, database_="neo4j")
            subjects[k] = {r["a"] for r in recs} if k != "fields" else {(r["a"], r["b"]) for r in recs}
        by_type = defaultdict(list)
        for p in probes:
            by_type[p["type"]].append({"id": p["id"], **p["params"]})
        for t, items in by_type.items():
            for i in range(0, len(items), 500):
                recs, _, _ = driver.execute_query(cypher_batch(t), {"items": items[i:i + 500]}, database_="neo4j")
                for r in recs:
                    answers[r["id"]] = sorted(v for v in r["answer"] if v is not None)
    return answers, subjects


def answer_snapshot(probes, kg):
    """Python version of the Cypher patterns, on the KG sets (offline runs and tests)."""
    deps, defs_by_mod, defs_by_model, ext_by_mod, ext_by_model = (defaultdict(set) for _ in range(5))
    for a, b in kg["DEPENDS_ON"]:
        deps[a].add(b)
    for a, x in kg["DEFINES"]:
        defs_by_mod[a].add(x)
        defs_by_model[x].add(a)
    for a, x in kg["EXTENDS"]:
        ext_by_mod[a].add(x)
        ext_by_model[x].add(a)
    owner, mod_fields = defaultdict(set), defaultdict(set)
    for m, x, f in kg["ADDS_FIELD"]:
        owner[(x, f)].add(m)
        mod_fields[(m, x)].add(f)
    rel, link = defaultdict(set), defaultdict(set)
    for x, f, t in kg["RELATES_TO"]:
        rel[(x, f)].add(t)
    for x, f, t in kg.get("LINKS_TO", kg["RELATES_TO"]):
        link[(x, f)].add(t)

    def closure(m):
        seen, todo = set(), list(deps[m])
        while todo:
            d = todo.pop()
            if d not in seen:
                seen.add(d)
                todo.extend(deps[d])
        return seen

    fn = {
        "depends_direct": lambda q: deps[q["module"]],
        "depends_closure": lambda q: closure(q["module"]),
        "model_definer": lambda q: defs_by_model[q["model"]],
        "module_defines": lambda q: defs_by_mod[q["module"]],
        "module_extends": lambda q: ext_by_mod[q["module"]],
        "model_extenders": lambda q: ext_by_model[q["model"]],
        "field_owner": lambda q: owner[(q["model"], q["field"])],
        "module_model_fields": lambda q: mod_fields[(q["module"], q["model"])],
        "field_target": lambda q: rel[(q["model"], q["field"])],
        "link_target": lambda q: link[(q["model"], q["field"])],
    }
    answers = {p["id"]: sorted(fn[p["type"]](p["params"])) for p in probes}
    subjects = {"modules": set(kg["modules"]), "models": set(kg["models"]),
                "fields": set(kg.get("FIELDS", kg["HAS_FIELD"]))}
    return answers, subjects


# ---------------------------------------------------------------- judging
def judge(p, answer, subjects):
    """Return (status, detail, missing, extra). status: pass / fail."""
    prm = p["params"]
    miss_subj = []
    for s in TYPES[p["type"]][1]:
        if s == "module" and prm["module"] not in subjects["modules"]:
            miss_subj.append(f"Module {prm['module']}")
        elif s == "model" and prm["model"] not in subjects["models"]:
            miss_subj.append(f"Model {prm['model']}")
        elif s == "field" and (prm["model"], prm["field"]) not in subjects["fields"]:
            miss_subj.append(f"Field {prm['model']}.{prm['field']}")
    got, exp, opt = set(answer), set(p["expected"]), set(p.get("optional", []))
    if p["kind"] == "one":
        missing = sorted(exp) if not got & exp else []
        extra = sorted(got - exp)
        ok = (not exp and not got) or (len(got) == 1 and got <= exp)
        if exp and len(got) > 1 and got & exp:
            missing = []
    else:
        missing, extra = sorted(exp - got), sorted(got - exp - opt)
        ok = not missing and not extra
    if miss_subj:
        return "fail", "missing_subject: " + ", ".join(miss_subj), missing, extra
    if ok:
        return "pass", "", [], []
    if p["kind"] == "one" and not got:
        detail = "no_answer"
    elif p["kind"] == "one" and not exp:
        detail = "answer_should_be_none"
    elif p["kind"] == "one" and len(got) > 1:
        detail = "several_answers"
    elif p["kind"] == "one":
        detail = "wrong_answer"
    else:
        detail = "set_differs"
    return "fail", detail, missing, extra


def read_known(path):
    if not path or not Path(path).is_file():
        return {}
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["probe_id"]: r for r in csv.DictReader(fh) if r.get("probe_id") and not r["probe_id"].startswith("#")}


def evaluate(probes, answers, subjects, known):
    rows = []
    for p in probes:
        ans = answers.get(p["id"])
        if ans is None:
            status, detail, missing, extra, ans = "error", "no result returned for this probe", [], [], []
        else:
            status, detail, missing, extra = judge(p, ans, subjects)
        k = known.get(p["id"])
        kinfo = ""
        if k is not None:
            recorded = sorted(v for v in k.get("kg_answer", "").split(";") if v)
            if status == "fail" and recorded == ans:
                status, kinfo = "known_issue", k.get("issue", "")
            elif status == "pass":
                status, kinfo = "known_issue_resolved", k.get("issue", "")
            elif status == "fail":
                kinfo = f"known issue recorded with another KG answer ({';'.join(recorded)})"
        rows.append({"id": p["id"], "type": p["type"], "group": p["group"], "stratum": p["stratum"],
                     "question": p["question"], "expected": ";".join(p["expected"]) or "(none)",
                     "optional": ";".join(p.get("optional", [])), "kg_answer": ";".join(ans) or "(none)",
                     "status": status, "detail": detail, "missing": ";".join(missing), "extra": ";".join(extra),
                     "known_issue": kinfo, "cypher": cypher_single(p)})
    return rows


def acc(rows):
    n = len(rows)
    ok = sum(r["status"] in ("pass", "known_issue_resolved") for r in rows)
    return {"n": n, "pass": ok, "known_issue": sum(r["status"] == "known_issue" for r in rows),
            "fail": sum(r["status"] == "fail" for r in rows), "error": sum(r["status"] == "error" for r in rows),
            "accuracy": round(ok / n, 4) if n else None}


def metrics(rows):
    out = {"overall": acc(rows),
           "overall_without_magic_fields": acc([r for r in rows if r["stratum"] != "magic_field"])}
    for g in ("odoo", "oca"):
        out[f"group:{g}"] = acc([r for r in rows if r["group"] == g])
    for t in TYPE_ORDER:
        rt = [r for r in rows if r["type"] == t]
        if not rt:
            continue
        out[f"type:{t}"] = acc(rt)
        for g in ("odoo", "oca"):
            out[f"type:{t}|group:{g}"] = acc([r for r in rt if r["group"] == g])
        for s in sorted({r["stratum"] for r in rt}):
            out[f"type:{t}|stratum:{s}"] = acc([r for r in rt if r["stratum"] == s])
    return out


def compare_runs(rows, prev_dir):
    prev = {}
    with open(Path(prev_dir) / "results.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            prev[r["id"]] = r
    changed = []
    for r in rows:
        o = prev.get(r["id"])
        if o is None:
            changed.append({"id": r["id"], "before": "(new probe)", "after": r["status"],
                            "kg_answer_before": "", "kg_answer_after": r["kg_answer"]})
        elif o["status"] != r["status"] or o["kg_answer"] != r["kg_answer"]:
            changed.append({"id": r["id"], "before": o["status"], "after": r["status"],
                            "kg_answer_before": o["kg_answer"], "kg_answer_after": r["kg_answer"]})
    return changed


def cmd_run(args):
    t0 = time.perf_counter()
    out = Path(args.out_root) / (f"run_{date.today():%Y%m%d}" + (f"_{args.tag}" if args.tag else ""))
    if out.exists():
        print(f"{out} exists: use --tag to keep earlier results", file=sys.stderr)
        return 2
    try:
        probes, meta = load_probes(args.probes)
    except SystemExit as e:
        print(f"Cannot load probes: {e}", file=sys.stderr)
        return 2
    known = read_known(args.known)
    try:
        if args.kg == "snapshot":
            kg, kg_src = read_kg(args)
            answers, subjects = answer_snapshot(probes, kg)
        else:
            kg_src = "neo4j"
            answers, subjects = answer_neo4j(probes)
    except SystemExit as e:  # missing credentials or snapshot
        print(f"Cannot read the KG ({args.kg}): {e}", file=sys.stderr)
        return 2
    except Exception as e:  # connection or query error: the gate cannot decide
        print(f"Cannot answer the probes on the KG ({args.kg}): {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    rows = evaluate(probes, answers, subjects, known)
    m = metrics(rows)
    st = Counter(r["status"] for r in rows)
    code = 2 if st["error"] else (1 if st["fail"] else 0)
    changed = compare_runs(rows, args.compare_to) if args.compare_to else None
    elapsed = round(time.perf_counter() - t0, 2)

    out.mkdir(parents=True)
    cols = list(rows[0]) if rows else []
    for name, sel in (("results.csv", rows), ("failures.csv", [r for r in rows if r["status"] != "pass"])):
        with open(out / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(sel)
    if changed is not None:
        with open(out / "changes_vs_previous.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["id", "before", "after", "kg_answer_before", "kg_answer_after"])
            w.writeheader()
            w.writerows(changed)
    known_ids = set(known)
    summary = {
        "date": f"{date.today():%Y%m%d}",
        "runner_version": VERSION,
        "probe_set": str(args.probes),
        "probe_set_sha256": meta.get("sha256") if meta else None,
        "probe_set_odoo_source_version": meta.get("odoo_source_version") if meta else None,
        "kg_source": kg_src,
        "kg_counts": {"modules": len(subjects["modules"]), "models": len(subjects["models"]),
                      "fields": len(subjects["fields"])},
        "known_issues_file": str(args.known) if args.known else None,
        "status_counts": dict(st),
        "known_issues_matched": sorted(r["id"] for r in rows if r["status"] == "known_issue"),
        "known_issues_resolved": sorted(r["id"] for r in rows if r["status"] == "known_issue_resolved"),
        "known_issues_not_in_probe_set": sorted(known_ids - {p["id"] for p in probes}),
        "failing_probes": sorted(r["id"] for r in rows if r["status"] in ("fail", "error")),
        "metrics": m,
        "compared_to": str(args.compare_to) if args.compare_to else None,
        "changed_vs_previous": len(changed) if changed is not None else None,
        "exit_code": code,
        "seconds": elapsed,
        "llm_calls": 0,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Probes: {len(probes)} ({args.probes}, sha256 {(meta or {}).get('sha256', '')[:12]}); KG: {kg_src}")
    print(f"\n{'type':<20} {'n':>5} {'pass':>5} {'known':>5} {'fail':>5} {'acc':>7}   odoo acc   oca acc")
    for t in TYPE_ORDER:
        a = m.get(f"type:{t}")
        if not a:
            continue
        ao, ac = m[f"type:{t}|group:odoo"], m[f"type:{t}|group:oca"]
        f = lambda v: "-" if v is None else f"{v:.4f}"  # noqa: E731
        print(f"{t:<20} {a['n']:>5} {a['pass']:>5} {a['known_issue']:>5} {a['fail'] + a['error']:>5} "
              f"{f(a['accuracy']):>7}   {f(ao['accuracy']):>8}   {f(ac['accuracy']):>7}")
    a = m["overall"]
    print(f"{'all':<20} {a['n']:>5} {a['pass']:>5} {a['known_issue']:>5} {a['fail'] + a['error']:>5} "
          f"{a['accuracy']:>7.4f}")
    print(f"Without magic fields: {m['overall_without_magic_fields']['accuracy']:.4f}; "
          f"odoo {m['group:odoo']['accuracy']}, oca {m['group:oca']['accuracy']}")
    for r in rows:
        if r["status"] in ("fail", "error", "known_issue", "known_issue_resolved"):
            print(f"  {r['status'].upper():<21} {r['id']}: expected {r['expected']}, KG {r['kg_answer']}"
                  + (f" [{r['detail']}]" if r["detail"] else "") + (f" ({r['known_issue']})" if r["known_issue"] else ""))
    if summary["known_issues_resolved"]:
        print("Known issues now resolved: remove these lines from the known issues file.")
    if changed is not None:
        print(f"Changed vs {args.compare_to}: {len(changed)} probes (changes_vs_previous.csv)")
    verdict = {0: "PASS", 1: "FAIL (new failing probes)", 2: "ERROR"}[code]
    print(f"Gate: {verdict}, exit code {code}. Time: {elapsed} s, LLM calls: 0")
    print(f"Saved to: {out}")
    return code


def main(argv=None):
    ap = argparse.ArgumentParser(description="KG probes: questions generated from the source code, "
                                             "answered by Cypher on the KG (G6)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="Generate a fixed probe set from the module source code")
    g.add_argument("--src", nargs="+", required=True, help="Folders that contain the module folders")
    g.add_argument("--kg", choices=["neo4j", "snapshot"], default="neo4j",
                   help="Where to read the list of installed modules (names and odoo/oca group only)")
    g.add_argument("--snapshot", help="schema_YYYYMMDD.json for --kg snapshot (default: latest full)")
    g.add_argument("--odoo-version", default="", help="Version string of the Odoo source (recorded only)")
    g.add_argument("--out", default=str(DEFAULT_PROBES))
    g.add_argument("--base", help="Earlier probe set: keep its probes, check their answers, add new modules")
    g.add_argument("--accept-changes", action="store_true", help="Accept changed answers of base probes")
    g.add_argument("--force", action="store_true", help="Overwrite --out")
    r = sub.add_parser("run", help="Answer the probes on the KG and compare with the expected answers")
    r.add_argument("--probes", default=str(DEFAULT_PROBES))
    r.add_argument("--kg", choices=["neo4j", "snapshot"], default="neo4j")
    r.add_argument("--snapshot", help="schema_YYYYMMDD.json for --kg snapshot (default: latest full)")
    r.add_argument("--known", default=str(DEFAULT_KNOWN), help="Known issues CSV ('' for none)")
    r.add_argument("--out-root", default=str(DEFAULT_DIR))
    r.add_argument("--tag", default="")
    r.add_argument("--compare-to", help="Earlier run folder: list probes whose status or answer changed")
    args = ap.parse_args(argv)
    try:
        return cmd_generate(args) if args.cmd == "generate" else cmd_run(args)
    except SystemExit as e:  # messages from the readers (no .env, no snapshot, changed probe file...)
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    sys.exit(main())
