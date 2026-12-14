"""Offline test of the semantic layer for standard Odoo modules (G3): collector corecol-v0.1 and
extract_semantic.py sem-v0.4. No database, no Neo4j, no LLM, no embedding model.

Checks:
  1. collector on a small fake module written in a temporary folder:
     settings help read from the settings view (<setting help=..>), module_* switches skipped,
     related settings described by the target field, selection options, booleans kept,
     fields without help/options skipped, audit and chatter fields skipped, menus, RST cleaned
  2. selection rule on the committed snapshot: 21 standard modules, no OCA module, no framework module
  3. sem-v0.4 prompt choice: core records use PROMPT_CORE, OCA records PROMPT
  4. cache: the 7 committed OCA caches (written before v0.4, no "prompt" key) are still read with 0 LLM calls;
     a core record calls the (fake) LLM once, stores prompt core-v0.1, and is read from the cache next time;
     a cache written with another prompt is not reused
  5. the real collector output has the format extract_semantic.build_input_text expects
     (only when the Odoo 18 source is available: env ODOO_SRC, e.g. ~/odoo_src)
  6. no em dash in the new files

    python tests/test_core_semantic_offline.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "collector"))
sys.path.insert(0, str(ROOT / "src" / "extractor"))
import collect_core_modules as cc  # noqa: E402
import extract_semantic as es  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


FAKE_MANIFEST = """{
    'name': 'Fake Stock Rules',
    'summary': 'Rules for fake stock',
    'description': '''
Fake Stock Rules
================
Block shipments when stock is short.
''',
    'category': 'Inventory/Inventory',
    'depends': ['stock'],
    'data': ['views/res_config_settings_views.xml', 'views/menus.xml'],
}"""
FAKE_INIT = "from . import models\n"
FAKE_MODELS_INIT = "from . import fake\n"
FAKE_PY = '''
from odoo import fields, models


class FakeRule(models.Model):
    _name = "fake.rule"
    _description = "Fake Shipping Rule"

    name = fields.Char("Name")
    policy = fields.Selection([("block", "Block the shipment"), ("warn", "Only warn")], string="Policy",
                              help="What happens when stock is short.")
    create_uid = fields.Many2one("res.users", help="audit field")
    message_ids = fields.One2many("mail.message", "res_id", help="chatter")
    note = fields.Text("Note")


class ResCompany(models.Model):
    _inherit = "res.company"

    fake_threshold = fields.Float("Shortage Threshold", help="Quantity under which shipments are blocked.")
    fake_enabled = fields.Boolean("Fake Rules Enabled")


class ResConfigSettings(models.TransientModel):
    _inherit = "res.config.settings"

    group_fake_rules = fields.Boolean("Fake Rules", implied_group="fake.group_rules")
    module_fake_extra = fields.Boolean("Install Extra", help="installs another module")
    fake_threshold = fields.Float(related="company_id.fake_threshold", readonly=False)
'''
FAKE_SETTINGS_XML = '''<odoo><record id="v" model="ir.ui.view"><field name="arch" type="xml">
<form><app string="Fake"><block title="Rules">
<setting id="fake_rules" string="Fake Rules" help="Block or warn when a shipment would make stock short">
<field name="group_fake_rules"/></setting>
</block></app></form></field></record></odoo>'''
FAKE_MENUS_XML = '''<odoo><menuitem id="m1" name="Fake Rules" parent="stock.menu_stock_config_settings"/>
<menuitem id="m2" name="Shortage Report"/></odoo>'''


def write_fake_module(base: Path):
    d = base / "addons" / "fake_stock_rules"
    (d / "models").mkdir(parents=True)
    (d / "views").mkdir()
    (d / "__manifest__.py").write_text(FAKE_MANIFEST, encoding="utf-8")
    (d / "__init__.py").write_text(FAKE_INIT, encoding="utf-8")
    (d / "models" / "__init__.py").write_text(FAKE_MODELS_INIT, encoding="utf-8")
    (d / "models" / "fake.py").write_text(FAKE_PY, encoding="utf-8")
    (d / "views" / "res_config_settings_views.xml").write_text(FAKE_SETTINGS_XML, encoding="utf-8")
    (d / "views" / "menus.xml").write_text(FAKE_MENUS_XML, encoding="utf-8")
    return d


def test_collector_fake():
    print("1. collector on a fake module")
    with tempfile.TemporaryDirectory() as tmp:
        d = write_fake_module(Path(tmp))
        warnings = []
        man = cc.read_manifest(d)
        lookup = {}
        for c in cc.parse_classes("fake_stock_rules", d, warnings):
            if c["model"] != cc.SETTINGS_MODEL:
                for fname, f in c["fields"].items():
                    if f["string"] or f["help"]:
                        lookup.setdefault(fname, f)
        rec = cc.build_record("fake_stock_rules", d, man, {"res.company": "Companies"}, lookup, warnings)
    conf = rec["readme"].get("CONFIGURE", {}).get("text", "")
    ctx = rec["readme"].get("CONTEXT", {}).get("text", "")
    use = rec["readme"].get("USAGE", {}).get("text", "")
    check("- Fake Rules: Block or warn when a shipment would make stock short" in conf,
          "settings switch gets its help from the <setting> view")
    check("Install Extra" not in conf, "module_* switch skipped (capability of another module)")
    check("- Shortage Threshold: Quantity under which shipments are blocked." in conf,
          "related setting described by the target company field")
    check("- Fake Shipping Rule (fake.rule)" in ctx, "defined object listed, labelled by its _description")
    check("Policy: What happens when stock is short. Options: Block the shipment; Only warn." in ctx,
          "selection field with help and options")
    check("Companies > Fake Rules Enabled" in ctx, "boolean switch kept, model label from the snapshot labels")
    check("Note" not in ctx and "> Name" not in ctx, "fields without help or options skipped")
    check("audit field" not in ctx and "chatter" not in ctx, "audit and chatter fields skipped")
    check(use == "Menus of this module:\n- Fake Rules\n- Shortage Report", "menu names in data order")
    check(rec["manifest"]["description"] == "Fake Stock Rules\n\nBlock shipments when stock is short.",
          "RST underline removed from the manifest description")
    check(rec["source"]["kind"] == "odoo_core_source" and not warnings, "record kind, no parse warning")
    return rec


def test_selection():
    print("2. selection rule on the committed snapshot")
    snap = json.loads((ROOT / "data/snapshots/schema_20261130.json").read_text(encoding="utf-8"))
    sel = cc.select_modules(snap)
    oca = {m["name"] for m in snap["modules"] if m["is_oca"]}
    check(len(sel) == 21, f"21 standard business modules (got {len(sel)})")
    check(not set(sel) & oca, "no OCA module selected")
    check({"stock", "account", "sale", "product", "sale_stock", "stock_account", "uom"} <= set(sel),
          "the business apps are selected")
    check(not {"base", "web", "mail", "bus", "portal"} & set(sel), "framework modules left out")


def test_prompt_and_cache(core_rec):
    print("3. prompt choice and 4. cache")
    oca_rec = json.loads((ROOT / "data/collected_v1/stock_no_negative.json").read_text(encoding="utf-8"))
    check(es.prompt_kind(core_rec) == "core" and es.prompt_kind(oca_rec) == "oca", "core vs OCA prompt kind")
    check("SOURCE CODE" in es.PROMPT_CORE and "SOURCE CODE" not in es.PROMPT, "two distinct prompts")

    calls = []

    async def fake_distill(llm, module, label, text, tries=1, prompt=es.PROMPT):
        calls.append((module, prompt))
        return es.ModuleFunctions(functions=[es.BusinessFunction(
            name="Block short shipments", description="Blocks shipments when stock is short.",
            evidence="Block shipments when stock is short.", section="DESCRIPTION")])

    real = es.distill_module
    es.distill_module = fake_distill
    old_pause = es.LLM_PAUSE
    es.LLM_PAUSE = 0
    try:
        # OCA caches committed before v0.4: read, 0 calls
        out, meta, cached = es.get_functions(lambda: None, oca_rec, ROOT / "data/semantic", refresh=False)
        check(cached and not calls and "prompt" not in meta, "OCA cache without prompt key still used (0 calls)")
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp)
            out, meta, cached = es.get_functions(lambda: None, core_rec, cdir, refresh=False)
            check(not cached and len(calls) == 1 and calls[0][1] is es.PROMPT_CORE, "core record: 1 call with PROMPT_CORE")
            saved = json.loads((cdir / "fake_stock_rules.llm.json").read_text(encoding="utf-8"))
            check(saved["prompt"] == "core-v0.1" and saved["extractor_version"] == "sem-v0.4", "cache stores prompt id")
            out, meta, cached = es.get_functions(lambda: None, core_rec, cdir, refresh=False)
            check(cached and len(calls) == 1, "second run reads the cache (0 calls)")
            saved["prompt"] = "oca-v0"
            (cdir / "fake_stock_rules.llm.json").write_text(json.dumps(saved), encoding="utf-8")
            out, meta, cached = es.get_functions(lambda: None, core_rec, cdir, refresh=False)
            check(not cached and len(calls) == 2, "cache written with another prompt is not reused")
    finally:
        es.distill_module = real
        es.LLM_PAUSE = old_pause


def test_real_source():
    src = os.getenv("ODOO_SRC")
    print("5. real Odoo 18 source" + ("" if src else " (skipped: set ODOO_SRC to run)"))
    if not src:
        return
    snap = json.loads((ROOT / "data/snapshots/schema_20261130.json").read_text(encoding="utf-8"))
    mods = cc.select_modules(snap)
    dirs = cc.find_modules([Path(src).expanduser()], mods)
    check(set(dirs) == set(mods), f"source found for the 21 modules (missing {sorted(set(mods) - set(dirs))})")
    if "stock" in dirs:
        labels = {r["name"]: r["label"] for r in snap["models"]}
        rec = cc.build_record("stock", dirs["stock"], cc.read_manifest(dirs["stock"]), labels, {}, [])
        text = es.build_input_text(rec)
        check("## CONFIGURE" in text and "## CONTEXT" in text and "Lots & Serial Numbers" in text,
              "stock text has settings and objects, readable by build_input_text")


def test_no_dash():
    print("6. style")
    for p in [ROOT / "src/collector/collect_core_modules.py", Path(__file__)]:
        txt = p.read_text(encoding="utf-8")
        check(chr(0x2014) not in txt and chr(0x2013) not in txt,
              f"no em or en dash in {p.name}")


if __name__ == "__main__":
    core = test_collector_fake()
    test_selection()
    test_prompt_and_cache(core)
    test_real_source()
    test_no_dash()
    print("\nALL OK" if not FAILS else f"\n{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)
