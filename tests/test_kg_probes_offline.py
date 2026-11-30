"""
Offline tests for src/quality/kg_probes.py (G6, KG probes).
No database, no Neo4j, no LLM. Reuses the fake modules of tests/test_kg_source_offline.py and adds two:
  ext_char  a Char field declared with comodel_name (like account.bank.statement.first_line_index)
  ext_late  an OCA-like module installed later (append-only update of the probe set)

Checks:
  1) generation: every probe type, expected answers of the hard cases, deterministic (same sha256)
  2) a correct KG gives 100% and exit code 0
  3) a fault injected for each probe type makes that probe fail (and the gate exit with 1)
  4) known issues: same wrong answer -> known_issue (exit 0); other wrong answer -> fail; fixed -> resolved
  5) cannot run -> exit code 2 (changed probe file, run folder exists, no Neo4j credentials)
  6) Neo4j path with a fake driver gives the same results as the snapshot path
  7) append-only update: old probes kept, changed answers need --accept-changes, new module probes added
  8) --compare-to lists probes whose status changed

Run: python tests/test_kg_probes_offline.py
"""
import contextlib
import copy
import csv
import io
import json
import os
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "quality"))
sys.path.insert(0, str(ROOT / "tests"))
import check_kg_source as chk  # noqa: E402
import kg_probes as kp  # noqa: E402
import test_kg_source_offline as base_test  # noqa: E402

MODULES = dict(base_test.MODULES)
MODULES["ext_char"] = ("['core']", {"models/picking.py": """
        from odoo import fields, models
        class Picking(models.Model):
            _inherit = 'stock.picking'
            first_ref = fields.Char(comodel_name='stock.picking', readonly=True)
    """})
LATE = {"ext_late": ("['core']", {"models/picking.py": """
        from odoo import fields, models
        class Picking(models.Model):
            _inherit = 'stock.picking'
            late_flag = fields.Boolean()
            late_partner_id = fields.Many2one('res.partner')
    """})}

FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def write_tree(root, modules):
    saved = base_test.MODULES
    base_test.MODULES = modules
    try:
        base_test.write_modules(root)
    finally:
        base_test.MODULES = saved


def make_snapshot(src):
    snap = base_test.snapshot_from_sim(src)
    for m in snap["modules"]:
        m["is_oca"] = m["name"].startswith("ext_")
    return snap


def quiet(fn, *a, **kw):
    buf_out, buf_err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
        res = fn(*a, **kw)
    return res, buf_out.getvalue() + buf_err.getvalue()


def kg_sets(snap):
    kg = chk.kg_from_snapshot(snap)
    kg["LINKS_TO"] = set(kg["RELATES_TO"])
    kg["FIELDS"] = set(kg["HAS_FIELD"])
    return kg


def status_of(probes, kg, known=None):
    ans, subj = kp.answer_snapshot(probes, kg)
    return {r["id"]: r for r in kp.evaluate(probes, ans, subj, known or {})}


def write_known(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["probe_id", "kg_answer", "issue", "ref", "added_on", "expected_fix"])
        w.writeheader()
        for pid, ans in rows:
            w.writerow({"probe_id": pid, "kg_answer": ans, "issue": "test", "ref": "", "added_on": "",
                        "expected_fix": ""})


def fake_neo4j(kg, log):
    """Fake neo4j package: answers the batched probe queries with the snapshot evaluator."""
    def execute_query(cypher, parameters_=None, database_=None, **kw):
        log.append((cypher, parameters_))
        head = cypher.splitlines()[0]
        if head.startswith("// subjects:"):
            what = head.split(":", 1)[1]
            if what == "fields":
                return [{"a": x, "b": f} for x, f in kg["FIELDS"]], None, None
            return [{"a": n, "b": None} for n in (kg["modules"] if what == "modules" else kg["models"])], None, None
        assert head.startswith("// probe:") and "UNWIND $items AS it" in cypher and "OPTIONAL MATCH" in cypher
        ptype = head.split(":", 1)[1]
        items = parameters_["items"]
        probes = [{"id": it["id"], "type": ptype, "params": {k: v for k, v in it.items() if k != "id"}}
                  for it in items]
        ans, _ = kp.answer_snapshot(probes, kg)
        return [{"id": i, "answer": a + [None]} for i, a in ans.items()], None, None  # nulls are dropped

    class Driver:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def verify_connectivity(self):
            return None

    d = Driver()
    d.execute_query = execute_query
    mod = types.ModuleType("neo4j")
    mod.GraphDatabase = types.SimpleNamespace(driver=lambda uri, auth: d)
    return mod


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "src").mkdir()
        write_tree(tmp / "src", MODULES)
        src = chk.build_truth([tmp / "src"], sorted(MODULES))
        snap = make_snapshot(src)
        snap_path = tmp / "schema_20261124.json"
        snap_path.write_text(json.dumps(snap))
        out = tmp / "kg_probes"
        p1 = out / "probes_v1.jsonl"

        print("1) Generation")
        code, log = quiet(kp.main, ["generate", "--kg", "snapshot", "--snapshot", str(snap_path),
                                    "--src", str(tmp / "src"), "--out", str(p1)])
        check(code == 0 and p1.is_file() and p1.with_suffix(".meta.json").is_file(), "probe set and meta written")
        probes, meta = kp.load_probes(p1)
        byid = {p["id"]: p for p in probes}
        check({p["type"] for p in probes} == set(kp.TYPES), "every probe type is generated")
        check(byid["field_owner:product.template.allow_negative"]["expected"] == ["ext_fields"]
              and byid["field_owner:product.template.allow_negative"]["stratum"] == "literal",
              "field_owner: field written in the module")
        check(byid["field_owner:product.product.allow_negative"]["stratum"] == "delegated_inherits_parent_field"
              and byid["field_owner:product.product.allow_negative"]["expected"] == ["ext_fields"],
              "_inherits: field received by the child is owned by the module that added it to the parent")
        po = byid["field_owner:stock.picking.priority_flag"]
        check(po["expected"] == ["ext_a", "ext_b"] and po["stratum"] == "order_dependent",
              "install-order dependent owner: both modules accepted")
        mf = byid["module_model_fields:ext_a@stock.picking"]
        check(mf["expected"] == [] and mf["optional"] == ["priority_flag"], "order dependent field is optional in sets")
        check(byid["module_model_fields:ext_logic@stock.picking"]["expected"] == []
              and byid["module_model_fields:ext_logic@stock.picking"]["stratum"] == "extends_no_field",
              "logic-only module: empty field set ('none' probe)")
        check(byid["module_defines:ext_logic"]["expected"] == [], "module without new model: empty answer")
        magic = [p for p in probes if p["type"] == "field_owner" and p["stratum"] == "magic_field"]
        definer = {x: m for m, x in src["truth"]["DEFINES"]}
        check(magic and len([p for p in magic if p["group"] == "odoo"]) <= kp.QUOTAS["field_owner"]["per_stratum"]
              and all(p["expected"] == [definer[p["params"]["model"]]] for p in magic),
              f"magic fields owned by the definer, Odoo quota applied ({len(magic)} probes)")
        ft = byid["field_target:stock.picking.first_ref"]
        check(ft["expected"] == [] and ft["stratum"] == "none_declared_comodel" and ft["declared_comodel"] == "stock.picking",
              "Char with comodel_name: expected answer is none (hard negative)")
        check(byid["field_target:stock.picking.partner_ref_id"]["expected"] == ["res.partner"],
              "related Many2one: comodel of the related target")
        check(byid["depends_closure:ext_late" if "depends_closure:ext_late" in byid else "depends_closure:new_model"]
              ["expected"] == ["base", "core", "ext_mixin", "mixin_mod"], "transitive dependencies")
        check(all(p["question"].endswith("?") and "`" in p["question"] for p in probes), "questions are filled in")
        p1b = tmp / "again" / "probes_v1.jsonl"
        quiet(kp.main, ["generate", "--kg", "snapshot", "--snapshot", str(snap_path), "--src", str(tmp / "src"),
                        "--out", str(p1b)])
        check(kp.sha256_file(p1) == kp.sha256_file(p1b), "deterministic: same sha256 when generated twice")
        code, log = quiet(kp.main, ["generate", "--kg", "snapshot", "--snapshot", str(snap_path),
                                    "--src", str(tmp / "src"), "--out", str(p1)])
        check(code != 0 or "exists" in log, "refuses to overwrite a fixed probe set")

        print("2) Correct KG")
        code, log = quiet(kp.main, ["run", "--kg", "snapshot", "--snapshot", str(snap_path), "--probes", str(p1),
                                    "--known", "", "--out-root", str(out), "--tag", "ok"])
        run_ok = next(out.glob("run_*_ok"))
        summ = json.loads((run_ok / "summary.json").read_text())
        check(code == 0 and summ["metrics"]["overall"]["accuracy"] == 1.0 and summ["exit_code"] == 0,
              f"100% pass, exit code 0 ({summ['metrics']['overall']})")
        check((run_ok / "results.csv").is_file() and (run_ok / "failures.csv").is_file(), "results and failures files")

        print("3) Injected faults")
        kg0 = kg_sets(snap)

        def fault(desc, mutate, must_fail, must_pass=(), detail=None):
            kg = copy.deepcopy(kg0)
            mutate(kg)
            st = status_of(probes, kg)
            ok = all(st[i]["status"] == "fail" for i in must_fail) and all(st[i]["status"] == "pass" for i in must_pass)
            if detail:
                ok = ok and st[must_fail[0]]["detail"] == detail
            check(ok, desc + f" ({', '.join(st[i]['status'] + ':' + st[i]['detail'] for i in must_fail)})")

        fault("missing DEPENDS_ON -> depends_direct and depends_closure fail",
              lambda k: k["DEPENDS_ON"].discard(("ext_a", "core")),
              ["depends_direct:ext_a", "depends_closure:ext_a"], ["depends_direct:ext_b"])
        fault("spurious indirect dependency -> depends_closure fails",
              lambda k: k["DEPENDS_ON"].add(("mixin_mod", "ext_b")),
              ["depends_closure:core"], ["depends_direct:core"])
        fault("wrong DEFINES -> model_definer and module_defines fail",
              lambda k: (k["DEFINES"].discard(("new_model", "stock.request")), k["DEFINES"].add(("core", "stock.request"))),
              ["model_definer:stock.request", "module_defines:new_model", "module_defines:core"], [], "wrong_answer")
        fault("missing EXTENDS of a logic-only module -> module_extends and model_extenders fail",
              lambda k: k["EXTENDS"].discard(("ext_logic", "stock.picking")),
              ["module_extends:ext_logic", "model_extenders:stock.picking"], ["module_extends:ext_a"])
        fault("wrong ADDS_FIELD owner -> field_owner and module_model_fields fail",
              lambda k: (k["ADDS_FIELD"].discard(("ext_fields", "product.template", "allow_negative")),
                         k["ADDS_FIELD"].add(("ext_logic", "product.template", "allow_negative"))),
              ["field_owner:product.template.allow_negative", "module_model_fields:ext_fields@product.template"],
              ["field_owner:product.product.allow_negative"])
        fault("two owners for one field -> several_answers",
              lambda k: k["ADDS_FIELD"].add(("ext_a", "stock.picking", "name")),
              ["field_owner:stock.picking.name"], [], "several_answers")
        fault("other install order (ext_b owns priority_flag) is accepted",
              lambda k: (k["ADDS_FIELD"].discard(("ext_a", "stock.picking", "priority_flag")),
                         k["ADDS_FIELD"].add(("ext_b", "stock.picking", "priority_flag"))),
              [], ["field_owner:stock.picking.priority_flag", "module_model_fields:ext_a@stock.picking",
                   "module_model_fields:ext_b@stock.picking"])
        nx, nf = next(p["params"]["model"] + "|" + p["params"]["field"] for p in probes
                      if p["type"] == "field_target" and p["stratum"] == "none").split("|")
        fault(f"RELATES_TO on a non-relational field ({nx}.{nf}) -> field_target fails, link_target still passes",
              lambda k: k["RELATES_TO"].add((nx, nf, "res.partner")),
              [f"field_target:{nx}.{nf}"], [f"link_target:{nx}.{nf}"], "answer_should_be_none")
        fault("missing LINKS_TO -> link_target fails, field_target still passes",
              lambda k: k["LINKS_TO"].discard(("stock.picking", "partner_id", "res.partner")),
              ["link_target:stock.picking.partner_id"], ["field_target:stock.picking.partner_id"], "no_answer")
        fault("missing Module node -> empty answer is not counted as correct",
              lambda k: k["modules"].pop("ext_logic"),
              ["module_defines:ext_logic"], [], "missing_subject: Module ext_logic")

        print("4) Known issues and the gate")
        bad = copy.deepcopy(snap)
        for f in bad["fields"]:
            if f["model"] == "stock.picking" and f["name"] == "first_ref":
                # the snapshot keeps relation for this Char field (as Odoo does); typing it as many2one makes the
                # v0.3 reader create the edge, i.e. the same wrong answer Extractor v0.2 gave for first_line_index
                f["relation"], f["ttype"] = "stock.picking", "many2one"
        bad_path = tmp / "schema_bad.json"
        bad_path.write_text(json.dumps(bad))
        known = tmp / "known.csv"
        ids = ["field_target:stock.picking.first_ref", "link_target:stock.picking.first_ref"]

        def run(tag, snapshot, known_path, extra=()):
            code, log = quiet(kp.main, ["run", "--kg", "snapshot", "--snapshot", str(snapshot), "--probes", str(p1),
                                        "--known", str(known_path), "--out-root", str(out), "--tag", tag, *extra])
            d = next(out.glob(f"run_*_{tag}"), None)
            return code, (json.loads((d / "summary.json").read_text()) if d else None), log

        code, s, _ = run("nok", bad_path, "")
        check(code == 1 and sorted(s["failing_probes"]) == ids, "new fault, no known issue -> exit 1, 2 failing probes")
        write_known(known, [(i, "stock.picking") for i in ids])
        code, s, _ = run("known", bad_path, known)
        check(code == 0 and sorted(s["known_issues_matched"]) == ids and s["status_counts"].get("fail", 0) == 0,
              "same wrong answer as recorded -> known_issue, exit 0")
        write_known(known, [(i, "res.partner") for i in ids])
        code, s, _ = run("known2", bad_path, known)
        check(code == 1 and sorted(s["failing_probes"]) == ids, "recorded with another wrong answer -> still fails")
        write_known(known, [(i, "stock.picking") for i in ids])
        code, s, log = run("fixed", snap_path, known)
        check(code == 0 and sorted(s["known_issues_resolved"]) == ids and "remove these lines" in log,
              "fixed in the KG -> known_issue_resolved, exit 0, reminder printed")
        real_known = ROOT / "data" / "quality" / "kg_probes" / "known_issues.csv"
        rk = kp.read_known(real_known)
        fli = ["field_target:account.bank.statement.first_line_index",
               "link_target:account.bank.statement.first_line_index"]
        check(sorted(rk) in ([], fli) and all(r["kg_answer"] == "account.bank.statement.line" for r in rk.values()),
              f"repository known_issues.csv: {len(rk)} row(s), the 2 first_line_index probes before the "
              f"Extractor v0.3 run on Neo4j, none after")

        print("5) Cannot run -> exit code 2")
        code, _, _ = run("ok", snap_path, "")
        check(code == 2, "run folder already exists -> 2 (use --tag)")
        tampered = tmp / "t" / "probes_v1.jsonl"
        tampered.parent.mkdir()
        tampered.write_text(p1.read_text().replace('"core"', '"ext_a"', 1))
        (tmp / "t" / "probes_v1.meta.json").write_text(p1.with_suffix(".meta.json").read_text())
        code, log = quiet(kp.main, ["run", "--kg", "snapshot", "--snapshot", str(snap_path), "--probes", str(tampered),
                                    "--known", "", "--out-root", str(out), "--tag", "tamper"])
        check(code == 2 and "changed after generation" in log, "probe file changed after generation -> 2")
        saved_env = {k: os.environ.pop(k, None) for k in ("NEO4J_USERNAME", "NEO4J_PASSWORD")}
        cwd = os.getcwd()
        sys.modules["neo4j"] = fake_neo4j(kg0, [])
        try:
            os.chdir(tmp)  # no .env here
            code, log = quiet(kp.main, ["run", "--probes", str(p1), "--known", "", "--out-root", str(out),
                                        "--tag", "nocred"])
            check(code == 2 and "NEO4J_PASSWORD" in log, "no Neo4j credentials in .env -> 2 (no default password)")

            print("6) Neo4j path (fake driver)")
            qlog = []
            sys.modules["neo4j"] = fake_neo4j(kg0, qlog)
            os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"] = "u", "p"
            ans_n, subj_n = kp.answer_neo4j(probes)
            ans_s, subj_s = kp.answer_snapshot(probes, kg0)
            check(ans_n == ans_s and subj_n == subj_s, "same answers and subjects as the snapshot path")
            batched = [c for c, p in qlog if c.startswith("// probe:")]
            check(len(batched) == len(kp.TYPES) and all("$" not in c.replace("$items", "") for c in batched),
                  f"one batched query per type, parameters read from the item ({len(batched)} queries)")
            sys.modules["neo4j"] = fake_neo4j(kg0, [])
            code, _ = quiet(kp.main, ["run", "--probes", str(p1), "--known", "", "--out-root", str(out), "--tag", "neo"])
            check(code == 0, "run on (fake) Neo4j: exit 0")
        finally:
            os.chdir(cwd)
            sys.modules.pop("neo4j", None)
            for k, v in saved_env.items():
                os.environ.pop(k, None)
                if v is not None:
                    os.environ[k] = v
        single = kp.cypher_single(byid["link_target:stock.picking.partner_id"])
        check(single == 'MATCH (:Model {name: "stock.picking"})-[:LINKS_TO {via: "partner_id"}]->(a:Model) '
                        'RETURN DISTINCT a.name AS answer ORDER BY answer', "single-probe Cypher for the Browser")

        print("7) Append-only update with a new module")
        (tmp / "src2").mkdir()
        all_mods = {**MODULES, **LATE}
        write_tree(tmp / "src2", all_mods)
        src2 = chk.build_truth([tmp / "src2"], sorted(all_mods))
        snap2_path = tmp / "schema_20261220.json"
        snap2_path.write_text(json.dumps(make_snapshot(src2)))
        p2 = out / "probes_v2.jsonl"
        gen2 = ["generate", "--kg", "snapshot", "--snapshot", str(snap2_path), "--src", str(tmp / "src2"),
                "--base", str(p1), "--out", str(p2)]
        code, log = quiet(kp.main, gen2)
        ch = out / "probes_v2_changes.csv"
        changed = {r["id"] for r in csv.DictReader(open(ch))} if ch.is_file() else set()
        check(code == 1 and not p2.exists() and "model_extenders:stock.picking" in changed,
              f"changed answers of old probes need review ({sorted(changed)})")
        code, log = quiet(kp.main, gen2 + ["--accept-changes"])
        v2, meta2 = kp.load_probes(p2)
        ids1, ids2 = {p["id"] for p in probes}, {p["id"]: p for p in v2}
        check(code == 0 and ids1 <= set(ids2), "every v1 probe is kept in v2")
        check(ids2["module_extends:ext_late"]["added_in"] == "probes_v2"
              and ids2["field_owner:stock.picking.late_flag"]["expected"] == ["ext_late"]
              and ids2["depends_direct:ext_late"]["expected"] == ["core"], "probes added for the new module")
        check("ext_late" in ids2["model_extenders:stock.picking"]["expected"]
              and ids2["model_extenders:stock.picking"]["added_in"] == "probes_v1", "changed probe keeps its id and origin")
        check(meta2["base"] and meta2["changes_accepted"] == len(changed), "meta records the base and changes")

        print("8) Compare with a previous run")
        code, s, _ = run("cmp", bad_path, "", ["--compare-to", str(run_ok)])
        cdir = next(out.glob("run_*_cmp"))
        rows = list(csv.DictReader(open(cdir / "changes_vs_previous.csv")))
        check(s["changed_vs_previous"] == 2 and {r["id"] for r in rows} == set(ids)
              and all(r["before"] == "pass" and r["after"] == "fail" for r in rows), "changed probes listed")

    print("\nALL OK" if not FAILS else f"\n{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
