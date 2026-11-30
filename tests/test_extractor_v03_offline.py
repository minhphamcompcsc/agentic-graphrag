"""Offline test of Extractor v0.3 (src/extractor/extract_schema.py), no PostgreSQL, no Neo4j, no LLM.

v0.3 creates RELATES_TO / LINKS_TO only for relational fields (ttype many2one, one2many, many2many);
v0.2 also linked the Char field account.bank.statement.first_line_index (declared with comodel_name).
The graph is emulated in memory from data/snapshots/schema_20261124.json and the real functions of
extract_schema.py run on it through a fake Neo4j driver (fingerprint, stale edges, --prune).

Checks:
  1. relation_rows(): 2,579 relational fields kept, only first_line_index dropped
  2. the emulated v0.2 graph gives the fingerprint recorded on 2026-11-24 (40dec9c306f6): the emulation is faithful
  3. --prune on that graph deletes exactly 1 RELATES_TO and 1 LINKS_TO, keeps every node and the semantic layer,
     and gives the same fingerprint as a graph built from scratch with the v0.3 rules (EXPECTED_V03)
  4. snapshot readers follow the same rule: check_kg_source.kg_from_snapshot, graph_view.from_snapshot;
     Mapping distances (prox) are unchanged for every model
  5. kg_probes on the committed probe set (snapshot, v0.3 reader): the 2 known first_line_index issues are
     known_issue_resolved, 0 failures, exit 0
  6. secrets: no default password in the code; --prune refuses --reset / --incremental

    python tests/test_extractor_v03_offline.py
"""
import contextlib
import io
import json
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for sub in ("src/extractor", "src/mapping", "src/quality"):
    sys.path.insert(0, str(ROOT / sub))
import extract_schema as es  # noqa: E402

SNAP = ROOT / "data/snapshots/schema_20261124.json"
RECORDED = json.loads((ROOT / "data/snapshots/kg_update_20261124_full.json").read_text())["fingerprint_after"]
EXPECTED_V03 = "1ef7f96382239806f7f90f99d7c3988ecdf0386348aa0ab3efa7ff5bd60a9b88"   # 30,321 items
FLI = "account.bank.statement:first_line_index"

FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


# ---------------------------------------------------------------- in-memory graph (same rules as the Cypher)
def build(data, rule):
    """Graph after a full run of the Extractor. rule 'v0.2': every field with relation; 'v0.3': relation_rows()."""
    g = {"Module": {}, "Model": {}, "Field": {}, "rels": {t: set() for t in es.STRUCT_RELS if t != "LINKS_TO"},
         "LINKS_TO": {}}
    for m in data["modules"]:
        g["Module"][m["name"]] = {"name": m["name"], "label": m["label"], "summary": m["summary"],
                                  "author": m["author"], "version": m["version"],
                                  "source": "oca" if m["is_oca"] else "odoo"}
    for r in data["deps"]:
        if r["module"] in g["Module"]:
            g["Module"].setdefault(r["depends_on"], {"name": r["depends_on"]})
            g["rels"]["DEPENDS_ON"].add((r["module"], r["depends_on"]))
    for m in data["models"]:
        g["Model"][m["name"]] = {"name": m["name"], "label": m["label"], "info": m["info"], "transient": m["transient"]}
    defines, extends = es.split_owners(data["model_owners"], lambda r: r["model"])
    for t, rows in (("DEFINES", defines), ("EXTENDS", extends)):
        for r in rows:
            if r["module"] in g["Module"] and r["model"] in g["Model"]:
                g["rels"][t].add((r["module"], r["model"]))
    fields = [dict(f, key=f"{f['model']}:{f['name']}") for f in data["fields"]]
    for f in fields:
        if f["model"] in g["Model"]:
            g["Field"][f["key"]] = {k: f[k] for k in ("key", "name", "model", "label", "ttype", "relation", "store",
                                                      "required")}
            g["rels"]["HAS_FIELD"].add((f["model"], f["key"]))
    rel = es.relation_rows(fields) if rule == "v0.3" else [f for f in fields if f["relation"]]
    for f in rel:
        if f["key"] in g["Field"] and f["relation"] in g["Model"]:
            g["rels"]["RELATES_TO"].add((f["key"], f["relation"]))
            g["LINKS_TO"][(f["model"], f["relation"], f["name"])] = {"via": f["name"], "type": f["ttype"],
                                                                     "oca": False, "technical": False}
    adds, _ = es.split_owners([dict(r, key=f"{r['model']}:{r['name']}") for r in data["field_owners"]],
                              lambda r: r["key"])
    for r in adds:
        if r["module"] in g["Module"] and r["key"] in g["Field"]:
            g["rels"]["ADDS_FIELD"].add((r["module"], r["key"]))
    # flags: Q_TAG_OCA, Q_TAG_TECHNICAL
    oca_fields = {k for m, k in g["rels"]["ADDS_FIELD"] if g["Module"][m].get("source") == "oca"}
    tech = set(es.AUDIT_FIELDS) | {f["name"] for f in g["Field"].values()
                                   if f["model"] in es.TECH_MIXINS and f["relation"]
                                   and (rule == "v0.2" or f["ttype"] in es.RELATIONAL_TTYPES)}
    for (s, _, via), p in g["LINKS_TO"].items():
        p["oca"] = f"{s}:{via}" in oca_fields
        p["technical"] = via in tech
    # semantic layer stand-in (must survive --prune)
    g["Function"] = {"stock_no_negative:f1": {}}
    g["rels"]["PROVIDES"] = {("stock_no_negative", "stock_no_negative:f1")}
    return g


class Rec(dict):
    pass


class Summary:
    class counters:
        nodes_created = relationships_created = 0


class FakeDriver:
    """Answers the queries of extract_schema.py (statistics, fingerprint, stale edges, prune) on the graph."""

    def __init__(self, g):
        self.g, self.queries = g, []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def verify_connectivity(self):
        pass

    def _stale(self):
        g = self.g
        rt = [(k, t) for k, t in g["rels"]["RELATES_TO"] if g["Field"][k].get("ttype") not in es.RELATIONAL_TTYPES]
        lt = [key for key in g["LINKS_TO"]
              if g["Field"].get(f"{key[0]}:{key[2]}", {}).get("ttype") not in es.RELATIONAL_TTYPES]
        return rt, lt

    def execute_query(self, q, database_=None, **p):
        self.queries.append((q, p))
        g = self.g
        if q == es.Q_STATS:
            items = Counter({lab: len(g[lab]) for lab in ("Module", "Model", "Field", "Function")})
            items.update({t: len(v) for t, v in g["rels"].items()})
            items["LINKS_TO"] = len(g["LINKS_TO"])
            return [Rec(item=k, total=v) for k, v in sorted(items.items())], Summary, None
        m = re.match(r"MATCH \(n:(\w+)\) RETURN n\.(\w+) AS k", q)
        if m:
            return [Rec(k=n[m.group(2)], v=[n.get(x) for x in p["props"]]) for n in g[m.group(1)].values()], None, None
        m = re.match(r"MATCH \(a\)-\[r:(\w+)\]->\(b\)", q)
        if m:
            t = m.group(1)
            if t == "LINKS_TO":
                return [Rec(ka=s, kb=d, v=[pr[x] for x in p["props"]]) for (s, d, _), pr in g["LINKS_TO"].items()], \
                    None, None
            return [Rec(ka=a, kb=b, v=None) for a, b in g["rels"][t]], None, None
        rt, lt = self._stale()
        if q == es.Q_STALE_RELATES_TO:
            assert p["rel_types"] == es.RELATIONAL_TTYPES
            return [Rec(field=k, ttype=g["Field"][k]["ttype"], target=t) for k, t in rt], None, None
        if q == es.Q_STALE_LINKS_TO:
            return [Rec(field=f"{s}:{via}", ttype=g["Field"].get(f"{s}:{via}", {}).get("ttype"), target=t)
                    for s, t, via in lt], None, None
        if q == es.Q_PRUNE_RELATES_TO:
            g["rels"]["RELATES_TO"] -= set(rt)
            return [Rec(n=len(rt))], None, None
        if q == es.Q_PRUNE_LINKS_TO:
            for key in lt:
                del g["LINKS_TO"][key]
            return [Rec(n=len(lt))], None, None
        raise AssertionError(f"unexpected query: {q[:80]}")


data = json.loads(SNAP.read_text())

print("1) relation_rows()")
fields = [dict(f, key=f"{f['model']}:{f['name']}") for f in data["fields"]]
kept = es.relation_rows(fields)
dropped = sorted(f["key"] for f in fields if f["relation"] and f not in kept)
check(len(kept) == 2579 and dropped == [FLI], f"2,579 relational fields kept, dropped {dropped}")
check(all(f["ttype"] in es.RELATIONAL_TTYPES for f in kept)
      and not [f for f in fields if f["ttype"] in es.RELATIONAL_TTYPES and f["relation"] and f not in kept],
      "every many2one / one2many / many2many field with a target model is kept")

print("2) Emulated v0.2 graph = recorded graph")
g2 = build(data, "v0.2")
fp2 = es.fingerprint(FakeDriver(g2))
check(fp2 == RECORDED, f"fingerprint {fp2['sha256'][:12]} ({fp2['items']} items) = recorded "
                       f"{RECORDED['sha256'][:12]} ({RECORDED['items']} items)")

print("3) --prune")
g3 = build(data, "v0.3")
fp3 = es.fingerprint(FakeDriver(g3))
check(fp3["sha256"] == EXPECTED_V03 and fp3["items"] == 30321,
      f"graph built from scratch with v0.3 rules: {fp3['sha256'][:12]} ({fp3['items']} items)")
fake = FakeDriver(g2)
stale = es.stale_edges(fake)
check([(r["field"], r["target"]) for r in stale["RELATES_TO"]] == [(FLI, "account.bank.statement.line")]
      and [(r["field"], r["target"]) for r in stale["LINKS_TO"]] == [(FLI, "account.bank.statement.line")],
      "--check lists 1 RELATES_TO and 1 LINKS_TO, both first_line_index")
before = {lab: len(g2[lab]) for lab in ("Module", "Model", "Field", "Function")}
cwd, tmp = os.getcwd(), Path(tempfile.mkdtemp())
os.chdir(tmp)
saved_gd, saved_auth = es.GraphDatabase, es.NEO4J_AUTH
es.GraphDatabase = type("GD", (), {"driver": staticmethod(lambda *a, **k: fake)})
es.NEO4J_AUTH = ("u", "p")
try:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        es.prune()
    reports = list((tmp / "data/snapshots").glob("kg_update_*_prune.json"))
    rep = json.loads(reports[0].read_text()) if reports else {}
finally:
    os.chdir(cwd)
    es.GraphDatabase, es.NEO4J_AUTH = saved_gd, saved_auth
check(rep.get("deleted") == {"RELATES_TO": 1, "LINKS_TO": 1} and rep.get("stale_edges_left") == 0,
      f"deleted {rep.get('deleted')}, stale edges left {rep.get('stale_edges_left')}")
check(rep.get("fingerprint_before", {}).get("sha256") == RECORDED["sha256"]
      and rep.get("fingerprint_after", {}).get("sha256") == EXPECTED_V03,
      "fingerprint before = recorded 40dec9c306f6, after = v0.3 from scratch 1ef7f9638223 (prune = rebuild)")
check({lab: len(g2[lab]) for lab in ("Module", "Model", "Field", "Function")} == before
      and rep["graph_after"]["PROVIDES"] == 1 and rep["llm_calls"] == 0,
      "no node deleted, semantic layer kept, 0 LLM calls")
check(rep["graph_before"]["RELATES_TO"] - rep["graph_after"]["RELATES_TO"] == 1
      and rep["graph_after"]["LINKS_TO"] == 2579, "RELATES_TO 2,580 -> 2,579, LINKS_TO 2,580 -> 2,579")
check(sum(p["oca"] for p in g2["LINKS_TO"].values()) == 91
      and sum(p["technical"] for p in g2["LINKS_TO"].values()) == 851, "LINKS_TO flags unchanged: oca 91, technical 851")
check(all("DETACH" not in x and ("DELETE r" in x or "DELETE l" in x)
          for x in (es.Q_PRUNE_RELATES_TO, es.Q_PRUNE_LINKS_TO)),
      "prune queries delete relationships only (no DETACH DELETE of nodes)")
fake_clean = FakeDriver(g3)
check(sum(len(v) for v in es.stale_edges(fake_clean).values()) == 0, "graph built with v0.3 rules has no stale edge")

print("4) Snapshot readers and Mapping")
import check_kg_source as chk  # noqa: E402
import graph_view  # noqa: E402
import mapping_agent  # noqa: E402

kg = chk.kg_from_snapshot(data)
check(len(kg["RELATES_TO"]) == 2579 and ("account.bank.statement", "first_line_index",
                                         "account.bank.statement.line") not in kg["RELATES_TO"],
      "check_kg_source.kg_from_snapshot: RELATES_TO 2,579, no first_line_index")
check(chk.KG_RELATIONAL_TTYPES == set(es.RELATIONAL_TTYPES) == graph_view.RELATIONAL_TTYPES,
      "same relational ttypes in extract_schema, check_kg_source, graph_view")
gv3 = graph_view.GraphView.from_snapshot(SNAP)
saved = graph_view.RELATIONAL_TTYPES
graph_view.RELATIONAL_TTYPES = {"many2one", "one2many", "many2many", "char"}   # v0.2 behaviour for this field
gv2 = graph_view.GraphView.from_snapshot(SNAP)
graph_view.RELATIONAL_TTYPES = saved
diff = sorted({(a, b, v) for a, lst in gv2.adj.items() for b, v in lst}
              - {(a, b, v) for a, lst in gv3.adj.items() for b, v in lst})
check(sorted({d[2] for d in diff}) == ["first_line_index"] and len(diff) == 2,
      f"Mapping graph: only the 2 directions of first_line_index removed ({len(diff)} adjacency entries)")
pairs = lambda gv: {frozenset((a, b)) for a, lst in gv.adj.items() for b, _ in lst}  # noqa: E731
check(pairs(gv2) == pairs(gv3), "same model pairs connected (account.bank.statement still linked by line_ids)")
same = True
for x in sorted(gv3.models):
    for cw in (1.0, 2.0):
        d2, _ = mapping_agent.distances(gv2, [x], cw)
        d3, _ = mapping_agent.distances(gv3, [x], cw)
        same &= d2 == d3
check(same, f"Mapping distances from each of the {len(gv3.models)} models equal (context weight 1 and 2): prox unchanged")

print("5) kg_probes on the committed probe set, snapshot with the v0.3 reader")
import kg_probes as kp  # noqa: E402

out_root = Path(tempfile.mkdtemp())
buf = io.StringIO()
with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
    code = kp.main(["run", "--kg", "snapshot", "--snapshot", str(SNAP),
                    "--probes", str(ROOT / "data/quality/kg_probes/probes_v1.jsonl"),
                    "--known", str(ROOT / "data/quality/kg_probes/known_issues.csv"),
                    "--out-root", str(out_root), "--tag", "v03"])
run_dir = next(out_root.glob("run_*_v03"), None)
s = json.loads((run_dir / "summary.json").read_text()) if run_dir else {}
known_rows = kp.read_known(ROOT / "data/quality/kg_probes/known_issues.csv")
if known_rows:
    check(code == 0 and sorted(s.get("known_issues_resolved", [])) == sorted(known_rows)
          and s.get("status_counts", {}).get("fail", 0) == 0 and "remove these lines" in buf.getvalue(),
          f"exit {code}; {len(s.get('known_issues_resolved', []))} known_issue_resolved, "
          f"{s.get('status_counts', {}).get('fail', 0)} fail, reminder to remove the lines printed")
else:
    check(code == 0 and s.get("status_counts", {}).get("fail", 0) == 0,
          f"known_issues.csv already empty: exit {code}, 0 fail")
check(s.get("status_counts", {}).get("pass", 0) + len(s.get("known_issues_resolved", [])) == 1296,
      f"1,296 probes correct ({s.get('status_counts')})")

print("6) Secrets and options")
srcs = {p: p.read_text() for p in [ROOT / "check_env.py", *(ROOT / "src").rglob("*.py")]}
bad = sorted(str(p.relative_to(ROOT)) for p, t in srcs.items()
             if "thesis12345" in t or re.search(r"getenv\(\s*['\"](NEO4J_PASSWORD|PG_PASSWORD|GOOGLE_API_KEY)['\"]\s*,\s*['\"][^'\"]+['\"]", t)
             or re.search(r"password\s*=\s*['\"][^'\"]+['\"]", t))
check(not bad, f"no non-empty default for a password or API key in check_env.py and src/ ({bad or 'none'})")
saved = es.NEO4J_AUTH, es.PG["password"]
es.NEO4J_AUTH, es.PG["password"] = (None, None), None
try:
    es.require_secrets()
    msg = ""
except SystemExit as e:
    msg = str(e)
es.NEO4J_AUTH, es.PG["password"] = saved
check(all(k in msg for k in ("NEO4J_USERNAME", "NEO4J_PASSWORD", "PG_PASSWORD")),
      "missing secrets: stops before connecting and names them")
for argv in (["--prune", "--reset"], ["--prune", "--incremental"], ["--prune", "--check"]):
    sys.argv = ["extract_schema.py", *argv]
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            es.main()
        refused = False
    except SystemExit as e:
        refused = e.code == 2
    check(refused, f"{' '.join(argv)} refused by argparse")
check(chr(0x2014) not in (ROOT / "src/extractor/extract_schema.py").read_text(), "no em dash in extract_schema.py")

print()
print("ALL OK" if not FAILS else f"{len(FAILS)} CHECK(S) FAILED")
sys.exit(1 if FAILS else 0)
