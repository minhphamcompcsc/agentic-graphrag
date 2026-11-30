"""
Offline tests for src/quality/odoo_source.py and src/quality/check_kg_source.py (G6).
No database, no Neo4j, no LLM. A few small fake modules cover the hard cases:
  multiple _inherit (mixins), _inherits and delegate=True, magic fields (_auto, _log_access),
  field redeclared by a later module, module that only changes logic, field added to a mixin later,
  parent introduced by a later module, Python base class, field added with setattr, related comodel,
  files that are never imported, two independent modules adding the same field (install order).
Then the checker must give P = R = 1 on a KG built from the simulation, and must report the faults
injected into that KG.

Run: python tests/test_kg_source_offline.py
"""
import sys
import tempfile
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "quality"))
import check_kg_source as chk  # noqa: E402
import odoo_source as osrc  # noqa: E402

MODULES = {
    "base": ("[]", {
        "models/base.py": """
            from odoo import fields, models
            class Base(models.AbstractModel):
                _name = 'base'
                _description = 'Base'
            class Partner(models.Model):
                _name = 'res.partner'
                name = fields.Char()
                email = fields.Char()
            class Users(models.Model):
                _name = 'res.users'
                partner_id = fields.Many2one('res.partner', required=True, ondelete='restrict')
                _inherits = {'res.partner': 'partner_id'}
                name = fields.Char(related='partner_id.name', inherited=True)
            class Rule(models.Model):
                _name = 'ir.rule'
                active = fields.Boolean()
            glob = fields.Boolean()
            setattr(Rule, 'global', glob)
        """,
    }),
    "mixin_mod": ("['base']", {
        "models/thread.py": """
            from odoo import fields, models
            class Thread(models.AbstractModel):
                _name = 'mail.thread'
                message_ids = fields.One2many('mail.message', 'res_id')
            class Message(models.Model):
                _name = 'mail.message'
                res_id = fields.Many2oneReference('Related id', model_field='model')
                model = fields.Char()
        """,
    }),
    "core": ("['mixin_mod']", {
        "models/__init__.py": "from . import picking, product\nfrom .cron import Cron\n",
        "models/picking.py": """
            from odoo import fields, models
            class Picking(models.Model):
                _name = 'stock.picking'
                _inherit = ['mail.thread']
                name = fields.Char()
                partner_id = fields.Many2one('res.partner')
                partner_ref_id = fields.Many2one(related='partner_id')
        """,
        "models/product.py": """
            from odoo import fields, models
            from odoo.fields import Boolean as Bool
            class Template(models.Model):
                _name = 'product.template'
                name = fields.Char()
                sale_ok = Bool()
            class Product(models.Model):
                _name = 'product.product'
                _inherits = {'product.template': 'product_tmpl_id'}
                product_tmpl_id = fields.Many2one('product.template', required=True)
                code = fields.Char()
            class Report(models.Model):
                _name = 'stock.report'
                _auto = False
                qty = fields.Float()
            class Wizard(models.TransientModel):
                _name = 'stock.wizard'
                _log_access = False
                note = fields.Text()
        """,
        "models/cron.py": """
            from odoo import fields, models
            class Cron(models.Model):
                _name = 'ir.cron'
                server_id = fields.Many2one('res.partner', delegate=True, required=True)
        """,
        "models/unused.py": """
            from odoo import fields, models
            class Ghost(models.Model):
                _name = 'ghost.model'
                x = fields.Char()
        """,
        "tests/test_core.py": """
            from odoo import models
            class TestOnly(models.Model):
                _name = 'test.only'
        """,
    }),
    "ext_logic": ("['core']", {
        "models/picking.py": """
            from odoo import models
            class Picking(models.Model):
                _inherit = 'stock.picking'
                def action_done(self):
                    return True
        """,
    }),
    "ext_fields": ("['core']", {
        "models/stuff.py": """
            from odoo import fields, models
            class Template(models.Model):
                _inherit = 'product.template'
                allow_negative = fields.Boolean()
            class Picking(models.Model):
                _name = 'stock.picking'
                _inherit = 'stock.picking'
                name = fields.Char(tracking=True)
            class PickingBase(models.Model):
                _register = False
                extra = fields.Char()
            class PickingExtra(PickingBase):
                _inherit = 'stock.picking'
        """,
    }),
    "ext_mixin": ("['core']", {
        "models/thread.py": """
            from odoo import fields, models
            class Thread(models.AbstractModel):
                _inherit = 'mail.thread'
                follower_count = fields.Integer()
        """,
    }),
    "ext_intro": ("['core']", {
        "models/template.py": """
            from odoo import models
            class Template(models.Model):
                _name = 'product.template'
                _inherit = ['product.template', 'mail.thread']
        """,
    }),
    "ext_a": ("['core']", {"models/a.py": """
            from odoo import fields, models
            class Picking(models.Model):
                _inherit = 'stock.picking'
                priority_flag = fields.Boolean()
        """}),
    "ext_b": ("['core']", {"models/b.py": """
            from odoo import fields, models
            class Picking(models.Model):
                _inherit = 'stock.picking'
                priority_flag = fields.Boolean()
        """}),
    "new_model": ("['ext_mixin']", {"models/req.py": """
            from odoo import fields, models
            class Request(models.Model):
                _name = 'stock.request'
                _inherit = ['mail.thread']
                picking_id = fields.Many2one('stock.picking')
        """}),
}


def write_modules(root):
    for name, (deps, files) in MODULES.items():
        d = root / name
        d.mkdir(parents=True)
        (d / "__manifest__.py").write_text(f"{{'name': '{name}', 'version': '1.0', 'depends': {deps}}}\n")
        pkgs = {Path(p).parts[0] for p in files if "/" in p}
        init = "".join(f"from . import {p}\n" for p in sorted(pkgs) if p != "tests")
        (d / "__init__.py").write_text(init)
        for rel, code in files.items():
            p = d / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(textwrap.dedent(code).lstrip())
        for pkg in pkgs:
            init_p = d / pkg / "__init__.py"
            if not init_p.exists():
                mods = sorted(Path(r).stem for r in files if r.startswith(pkg + "/"))
                init_p.write_text("".join(f"from . import {m}\n" for m in mods if m != "unused"))


def ttype_of(odoo_type):
    """Field class name -> ir_model_fields.ttype (Many2oneReference -> many2one_reference)."""
    return {"Many2oneReference": "many2one_reference"}.get(odoo_type, odoo_type.lower())


def snapshot_from_sim(src):
    """A KG snapshot exactly as Odoo + extract_schema.py would produce it, per the simulation.
    Like Odoo, ir_model_fields.relation is also kept for a non-relational field declared with comodel_name;
    the snapshot readers (Extractor v0.3 rules) must not turn it into an edge."""
    sim = src["sim"]
    return {
        "modules": [{"name": m, "version": "18.0.1.0", "is_oca": m.startswith("ext_")} for m in src["dirs"]],
        "deps": [{"module": m, "depends_on": d} for m, man in src["manifests"].items() for d in man["depends"]],
        "models": [{"name": x} for x in sim["registry"].models],
        "model_owners": [{"model": x, "module": m} for x, mods in sorted(sim["model_xmlids"].items()) for m in mods],
        "fields": [{"model": x, "name": f, "ttype": ttype_of(i["type"]),
                    "relation": i["comodel"] if i["type"] in osrc.RELATIONAL else i.get("comodel_kw")}
                   for x, fs in sim["fields"].items() for f, i in fs.items()],
        "field_owners": [{"model": x, "name": f, "module": m}
                         for (x, f), mods in sorted(sim["field_xmlids"].items()) for m in mods],
    }


FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def check_neo4j_reader(snap, src):
    """kg_from_neo4j() must return the same sets as kg_from_snapshot() when Neo4j holds that KG,
    and must refuse to run without credentials in the environment (no default password)."""
    import os
    import types
    ref = chk.kg_from_snapshot(snap)

    class Rec(dict):
        pass

    def answer(cypher):
        if "m.version" in cypher:
            return [Rec(a=m, v=i["version"], s=i["source"]) for m, i in ref["modules"].items()]
        if cypher.startswith("MATCH (m:Model) RETURN"):
            return [Rec(a=x) for x in ref["models"]]
        for rel in ("DEPENDS_ON", "DEFINES", "EXTENDS", "ADDS_FIELD", "HAS_FIELD", "RELATES_TO"):
            if f"[:{rel}]" in cypher and (rel != "HAS_FIELD" or "RELATES_TO" not in cypher):
                keys = ("a", "b", "c")
                return [Rec(zip(keys, it)) for it in ref[rel]]
        raise AssertionError(cypher)

    class Driver:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def verify_connectivity(self):
            return None

        def execute_query(self, cypher, database_=None):
            return answer(cypher), None, None

    fake = types.ModuleType("neo4j")
    fake.GraphDatabase = types.SimpleNamespace(driver=lambda uri, auth: Driver())
    saved = {k: os.environ.get(k) for k in ("NEO4J_USERNAME", "NEO4J_PASSWORD")}
    sys.modules["neo4j"] = fake
    try:
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as empty:  # no .env here
            os.chdir(empty)
            for k in saved:
                os.environ.pop(k, None)
            try:
                chk.kg_from_neo4j()
                refused = False
            except SystemExit:
                refused = True
            check(refused, "refuses to run without NEO4J_USERNAME / NEO4J_PASSWORD (no default password)")
            os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"] = "u", "p"
            got = chk.kg_from_neo4j()
            os.chdir(cwd)
        same = all(got[k] == ref[k] for k in ("models", "DEPENDS_ON", "DEFINES", "EXTENDS", "ADDS_FIELD",
                                                  "HAS_FIELD", "RELATES_TO"))
        check(same and set(got["modules"]) == set(ref["modules"]), "Neo4j reader returns the same KG sets")
    finally:
        sys.modules.pop("neo4j", None)
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_modules(root)
        src = chk.build_truth([root], sorted(MODULES))
        sim, reg = src["sim"], src["sim"]["registry"]
        own = {k: v["first"] for k, v in src["owners"].items()}
        print("1) Source simulation")
        check(src["missing"] == [], "all modules found")
        check(sim["order"][0] == "base" and sim["order"].index("core") < sim["order"].index("ext_a"),
              "load order follows dependency depth")
        check("ghost.model" not in reg.models and "test.only" not in reg.models,
              "files that are never imported (unused.py, tests/) are ignored")
        check(sim["model_xmlids"]["stock.picking"] == ["core", "ext_a", "ext_b", "ext_fields", "ext_logic"],
              "DEFINES core, EXTENDS by every module with a class for stock.picking (logic-only included)")
        check("ext_intro" in sim["model_xmlids"]["product.template"], "_name == _inherit with a mixin is EXTENDS")
        check("mail.thread" in reg.models["stock.picking"]["parents"], "multiple _inherit: mixin is a parent")
        f_pick = sim["fields"]["stock.picking"]
        check(own[("stock.picking", "message_ids")] == "core", "mixin field owned by the defining module")
        check(own[("stock.picking", "id")] == "core" and own[("stock.picking", "create_uid")] == "core",
              "magic fields owned by the defining module")
        check("create_uid" not in sim["fields"]["stock.report"] and "id" in sim["fields"]["stock.report"],
              "_auto = False: no log access fields")
        check("write_date" not in sim["fields"]["stock.wizard"], "_log_access = False: no log access fields")
        check("id" not in sim["fields"]["mail.thread"], "abstract model has no magic fields")
        check(own[("product.product", "allow_negative")] == "ext_fields",
              "_inherits: field added to the parent is owned on the child by the same module")
        check(own[("product.product", "name")] == "core" and "inherits" in sim["fields"]["product.product"]["name"]["via"],
              "_inherits: delegated field at definition")
        check(own[("ir.cron", "email")] == "core", "delegate=True is treated as _inherits")
        check(own[("res.users", "name")] == "base" and "base" in sim["fields"]["res.users"]["name"]["modules"],
              "inherited=True redeclaration keeps the delegated modules")
        check(own[("stock.picking", "name")] == "core" and "ext_fields" in sim["field_xmlids"][("stock.picking", "name")],
              "redeclared field: xmlid in both modules, owner = first")
        check(own[("stock.picking", "extra")] == "ext_fields", "field from a Python base class")
        check(own[("stock.picking", "follower_count")] == "ext_mixin",
              "field added to a mixin later is owned by that module on every child model")
        check(own[("stock.request", "follower_count")] == "new_model",
              "...but a model defined after that owns all its fields")
        check(own[("product.template", "message_ids")] == "ext_intro", "parent introduced by a later module")
        check(own[("ir.rule", "global")] == "base", "field added with setattr after the class")
        check(f_pick["partner_ref_id"]["comodel"] == "res.partner", "related field gets the comodel of its target")
        check(sim["fields"]["mail.message"]["res_id"]["comodel"] is None, "Many2oneReference has no comodel")
        check(set(src["owners"][("stock.picking", "priority_flag")]["candidates"]) == {"ext_a", "ext_b"},
              "two independent modules: both accepted as owner")

        print("2) Checker on a correct KG")
        snap = snapshot_from_sim(src)
        kg = chk.kg_from_snapshot(snap)
        metrics, mism, reasons, amb = chk.compare(kg, src)
        ok = all(v["precision"] == 1 and v["recall"] == 1 for (rel, lvl, g), v in metrics.items()
                 if lvl == "resolved" and v["kg"])
        check(ok and not mism, f"P = R = 1 for every relation, 0 mismatches (got {len(mism)})")
        check(amb == 1, "1 owner depends on install order")
        lit = metrics[("ADDS_FIELD", "literal", "all")]
        check(lit["precision"] < 1 and lit["recall"] == 1, "literal level: P < 1 (Odoo-made fields), R = 1")
        rs = {(r["model"], r["field"]): r["reason"] for r in reasons}
        check(rs[("stock.picking", "message_ids")] == "inherited_from_parent_at_definition"
              and rs[("stock.picking", "id")] == "magic_field"
              and rs[("product.product", "allow_negative")] == "delegated_inherits_parent_field"
              and rs[("stock.picking", "follower_count")] == "declared_on_parent_model"
              and rs[("product.template", "message_ids")] == "parent_introduced_by_module"
              and rs[("stock.picking", "partner_id")] == "literal",
              "every non-literal KG edge gets its Odoo reason")
        snap2 = dict(snap)
        snap2["field_owners"] = [dict(r) for r in snap["field_owners"]]
        snap2["field_owners"] = [r for r in snap2["field_owners"]
                                 if not (r["model"] == "stock.picking" and r["name"] == "priority_flag"
                                         and r["module"] == "ext_a")]
        kg2 = chk.kg_from_snapshot(snap2)
        m2, mism2, _, _ = chk.compare(kg2, src)
        check(m2[("ADDS_FIELD", "resolved", "all")]["precision"] == 1 and not mism2,
              "the other install order (ext_b first) is also accepted")

        print("3) Checker finds injected faults")
        bad = chk.kg_from_snapshot(snap)
        bad["DEPENDS_ON"].add(("ext_a", "ext_b"))                  # spurious dependency
        bad["EXTENDS"].discard(("ext_logic", "stock.picking"))     # missing EXTENDS
        bad["DEFINES"].discard(("new_model", "stock.request"))      # wrong DEFINES ...
        bad["DEFINES"].add(("new_model", "stock.picking"))          # ... and one more wrong
        bad["ADDS_FIELD"].discard(("ext_fields", "product.template", "allow_negative"))
        bad["ADDS_FIELD"].add(("ext_logic", "product.template", "allow_negative"))  # wrong owner
        bad["ADDS_FIELD"].discard(("core", "stock.report", "qty"))  # missing owner
        bad["HAS_FIELD"].add(("stock.picking", "ghost"))
        bad["RELATES_TO"].add(("stock.picking", "name", "res.partner"))  # char field with a relation
        m3, mism3, _, _ = chk.compare(bad, src)
        kinds = {(m["relation"], m["kind"], m["model"], m["field"]) for m in mism3}
        check(m3[("DEPENDS_ON", "resolved", "all")]["precision"] < 1
              and ("DEPENDS_ON", "kg_only", "", "") in kinds, "spurious DEPENDS_ON found")
        check(("EXTENDS", "source_only", "stock.picking", "") in kinds
              and m3[("EXTENDS", "resolved", "all")]["recall"] < 1, "missing EXTENDS (logic-only module) found")
        check(("DEFINES", "kg_only", "stock.picking", "") in kinds and ("DEFINES", "source_only", "stock.request", "") in kinds,
              "wrong DEFINES found")
        check(("ADDS_FIELD", "owner_differs", "product.template", "allow_negative") in kinds,
              "wrong ADDS_FIELD owner found")
        check(("ADDS_FIELD", "source_only", "stock.report", "qty") in kinds, "missing ADDS_FIELD found")
        check(("HAS_FIELD", "kg_only", "stock.picking", "ghost") in kinds, "spurious field found")
        check(("RELATES_TO", "kg_only", "stock.picking", "name") in kinds, "relation on a non-relational field found")
        a = m3[("ADDS_FIELD", "resolved", "all")]
        check(a["matched_kg"] == a["kg"] - 1 and a["matched_truth"] == a["truth"] - 2,
              "ADDS_FIELD counts: 1 wrong KG edge, 2 truth pairs not found")

        print("4) Neo4j reader (fake driver, no server)")
        check_neo4j_reader(snap, src)

    print("\nALL OK" if not FAILS else f"\n{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
