"""
Collector for standard Odoo modules (corecol-v0.1): builds the module text that the semantic
layer reads, from the Odoo source code only (G3 of the advisor feedback of 29 Nov 2026:
"source data from the Odoo repo and the OCA repos").

Why: standard Odoo modules have almost no readme, so in Internship 1 the 60 standard modules had
no Function node. Their capabilities are written in the source code instead:
  - __manifest__.py           name, summary, description
  - res.config.settings fields the switches an administrator turns on (string + help)
  - fields the module adds    business options and rules (string + help + selection options)
  - model _description        business objects defined by the module
  - menuitem names            how users reach the features
No LLM, no database, no Odoo import: Python files are read with ast, XML with ElementTree.

Which modules (rule fixed before any run): standard modules (not OCA) that are installed, have a
structural footprint (define, extend or add fields to at least one model) and are, or depend on,
one of the business roots below. With the 67 installed modules of Internship 1 this gives 21
modules. Framework modules (base, web, mail, bus, ...) are left out on purpose.

Output: data/collected_core/<module>.json in the format of the OCA collector, so that
extract_semantic.py reads it unchanged:
  manifest{name, summary, description, category, depends, version}
  readme{CONFIGURE, CONTEXT, USAGE: {text}}   (sections that extract_semantic.py sends to the LLM)
  source{kind: odoo_core_source, path, files}, stats{...}

Usage (in ~/agentic-graphrag, venv activated; the Odoo 18 source copied from the container):
  python src/collector/collect_core_modules.py --odoo-src ~/odoo_src --dry-run   # list modules, sizes
  python src/collector/collect_core_modules.py --odoo-src ~/odoo_src            # write data/collected_core/
"""
import argparse
import ast
import json
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quality"))
from odoo_source import find_modules, python_files, read_manifest, _field_call, _literal  # noqa: E402

COLLECTOR_VERSION = "corecol-v0.1"
BUSINESS_ROOTS = {"uom", "product", "analytic", "account", "stock", "sale", "sales_team", "payment"}
SETTINGS_MODEL = "res.config.settings"
# fields with no business meaning (same audit, chatter and activity fields the Mapping ignores)
SKIP_FIELDS = {"id", "display_name", "create_uid", "create_date", "write_uid", "write_date",
               "company_id", "currency_id", "active", "sequence", "color"}
SKIP_PREFIXES = ("message_", "activity_", "website_message", "access_", "_")
MAX_LINES_PER_SECTION = 600


# ---------------------------------------------------------------- selection of modules
def select_modules(snapshot):
    oca = {m["name"] for m in snapshot["modules"] if m["is_oca"]}
    deps = {}
    for r in snapshot["deps"]:
        deps.setdefault(r["module"], set()).add(r["depends_on"])
    own = {}
    for r in snapshot["model_owners"] + snapshot["field_owners"]:
        own.setdefault(r["module"], set()).add(r["model"])

    def closure(m):
        seen, stack = set(), list(deps.get(m, ()))
        while stack:
            x = stack.pop()
            if x not in seen:
                seen.add(x)
                stack += deps.get(x, ())
        return seen
    return sorted(m["name"] for m in snapshot["modules"]
                  if m["name"] not in oca and own.get(m["name"])
                  and ({m["name"]} | closure(m["name"])) & BUSINESS_ROOTS)


# ---------------------------------------------------------------- python: models and fields
def _str(node):
    v = _literal(node) if node is not None else None
    return v if isinstance(v, str) else None


def field_text_info(call, ftype):
    """string, help and selection labels of a field call (literal values only)."""
    kw = {k.arg: k.value for k in call.keywords if k.arg}
    pos = list(call.args)
    if ftype in ("Many2one", "One2many", "Many2many"):
        pos = pos[1:]                       # first positional argument is the comodel
        if ftype == "One2many":
            pos = pos[1:]                   # then the inverse field
        elif ftype == "Many2many":
            pos = pos[3:]                   # relation, column1, column2
    selection = None
    if ftype == "Selection":
        sel_node = kw.get("selection") or (pos[0] if pos else None)
        if pos and sel_node is pos[0]:
            pos = pos[1:]
        sel = _literal(sel_node) if sel_node is not None else None
        add = _literal(kw["selection_add"]) if "selection_add" in kw else None
        items = sel if isinstance(sel, list) else add if isinstance(add, list) else []
        selection = [t[1] for t in items if isinstance(t, (list, tuple)) and len(t) >= 2 and isinstance(t[1], str)]
    string = _str(kw.get("string")) or (_str(pos[0]) if pos else None)
    return {"type": ftype, "string": string, "help": _str(kw.get("help")), "selection": selection or None,
            "related": _str(kw.get("related")), "implied_group": _str(kw.get("implied_group")),
            "config_parameter": _str(kw.get("config_parameter"))}


def parse_classes(module, module_dir, warnings):
    """Model classes of one module with the text attributes of their fields."""
    out = []
    for path, tree in python_files(module_dir, warnings):
        field_names = {}
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module == "odoo.fields":
                for a in node.names:
                    field_names[a.asname or a.name] = a.name
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            attrs, fields = {}, {}
            for st in node.body:
                if not (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)):
                    continue
                name = st.targets[0].id
                if name in ("_name", "_inherit", "_description"):
                    attrs[name] = _literal(st.value)
                    continue
                ftype = _field_call(st.value, field_names)
                if ftype:
                    fields[name] = field_text_info(st.value, ftype)
            inherit = attrs.get("_inherit")
            inherit = [inherit] if isinstance(inherit, str) else inherit if isinstance(inherit, list) else []
            model = attrs.get("_name") or (inherit[0] if len(inherit) == 1 else None)
            if not isinstance(model, str):
                continue
            out.append({"model": model, "defines": bool(attrs.get("_name")) and attrs["_name"] not in inherit,
                        "description": attrs.get("_description") if isinstance(attrs.get("_description"), str) else None,
                        "fields": fields, "file": str(path.relative_to(Path(module_dir).resolve()))})
    return out


# ---------------------------------------------------------------- xml: menus and settings help
def xml_texts(module_dir, manifest, warnings):
    """Menu names, and the help text that settings views show under each switch.
    Odoo 17+ settings views use <setting string=".." help=".."><field name="x"/></setting>."""
    names, setting_help = [], {}
    for rel in manifest.get("data", []):
        p = Path(module_dir) / rel
        if p.suffix != ".xml" or not p.is_file():
            continue
        try:
            root = ET.parse(p).getroot()
        except ET.ParseError as e:
            warnings.append(("xml_parse_error", str(p), str(e)))
            continue
        for el in root.iter("menuitem"):
            n = el.get("name")
            if n and n not in names:
                names.append(n)
        for el in root.iter("setting"):
            h = el.get("help") or el.get("string")
            if not h:
                continue
            for f in el.iter("field"):
                if f.get("name"):
                    setting_help.setdefault(f.get("name"), (el.get("string"), el.get("help")))
                    break                                   # the first field is the switch itself
    return names, setting_help


# ---------------------------------------------------------------- text
def humanize(name):
    name = re.sub(r"^(group_|module_)", "", name)
    return name.replace("_", " ").strip().capitalize()


def clean_rst(text):
    text = re.sub(r"^[=\-~^*#]{3,}\s*$", "", text or "", flags=re.M)      # RST title underlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def one_line(s):
    return re.sub(r"\s+", " ", s or "").strip()


def build_record(module, module_dir, manifest, labels, field_lookup, warnings):
    classes = parse_classes(module, module_dir, warnings)
    menus, setting_help = xml_texts(module_dir, manifest, warnings)
    settings, defined, added = [], [], {}
    for c in classes:
        if c["model"] == SETTINGS_MODEL:
            for fname, f in c["fields"].items():
                if fname.startswith("module_"):          # installs another module: not a capability of this one
                    continue
                string = f["string"]
                help_ = f["help"]
                if f["related"] and (not string or not help_):   # related to a field of the company, etc.
                    target = field_lookup.get(f["related"].split(".")[-1])
                    if target:
                        string, help_ = string or target["string"], help_ or target["help"]
                v_string, v_help = setting_help.get(fname, (None, None))
                string, help_ = string or v_string, help_ or v_help
                line = f"- {one_line(string) or humanize(fname)}"
                if help_:
                    line += f": {one_line(help_)}"
                settings.append(line)
            continue
        if c["defines"]:
            label = labels.get(c["model"]) or c["description"] or c["model"]
            defined.append(f"- {label} ({c['model']})"
                           + (f": {one_line(c['description'])}" if c["description"]
                              and c["description"] != label else ""))
        for fname, f in c["fields"].items():
            if fname in SKIP_FIELDS or fname.startswith(SKIP_PREFIXES):
                continue
            if not (f["help"] or f["selection"] or f["type"] == "Boolean"):
                continue                                   # keep fields that carry a rule, an option or a switch
            line = f"- {labels.get(c['model'], c['model'])} > {one_line(f['string']) or humanize(fname)}"
            if f["help"]:
                line += f": {one_line(f['help'])}"
            if f["selection"]:
                line += f" Options: {'; '.join(one_line(s) for s in f['selection'])}."
            added.setdefault(c["model"], [])
            if line not in added[c["model"]]:
                added[c["model"]].append(line)

    context_lines = []
    if defined:
        context_lines += ["Business objects defined by this module:"] + defined
    field_lines = [ln for m in sorted(added) for ln in added[m]]
    if field_lines:
        context_lines += ["", "Options and rules this module adds (object > field: help):"] + field_lines
    truncated = {}
    sections = {}
    for key, lines in (("CONFIGURE", (["Settings an administrator can turn on:"] + settings) if settings else []),
                       ("CONTEXT", context_lines),
                       ("USAGE", (["Menus of this module:"] + [f"- {n}" for n in menus]) if menus else [])):
        if len(lines) > MAX_LINES_PER_SECTION:
            truncated[key] = len(lines)
            lines = lines[:MAX_LINES_PER_SECTION]
        if lines:
            sections[key] = {"text": "\n".join(lines).strip()}
    man = {k: manifest.get(k) for k in ("name", "summary", "category", "depends", "version")}
    man["description"] = clean_rst(manifest.get("description", ""))
    return {
        "module": module,
        "source": {"kind": "odoo_core_source", "path": str(module_dir), "repo": "odoo/odoo"},
        "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "collector_version": COLLECTOR_VERSION,
        "manifest": man,
        "readme": sections,
        "stats": {"settings": len(settings), "models_defined": len(defined), "field_lines": len(field_lines),
                  "menus": len(menus), "truncated": truncated,
                  "chars": sum(len(s["text"]) for s in sections.values()) + len(man["description"] or "")},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--odoo-src", required=True, help="Odoo 18 source: a folder with addons/ or the modules directly")
    ap.add_argument("--snapshot", default="data/snapshots/schema_20261130.json",
                    help="structural snapshot (module list, labels, footprint, dependencies)")
    ap.add_argument("--out", default="data/collected_core")
    ap.add_argument("--modules", nargs="*", help="default: the selection rule")
    ap.add_argument("--dry-run", action="store_true", help="print the selection and sizes, write nothing")
    args = ap.parse_args()

    snap = json.loads(Path(args.snapshot).read_text(encoding="utf-8"))
    labels = {r["name"]: r["label"] for r in snap["models"]}
    modules = args.modules or select_modules(snap)
    dirs = find_modules([Path(args.odoo_src).expanduser()], modules)
    missing = sorted(set(modules) - set(dirs))
    if missing:
        raise SystemExit(f"Source not found for {len(missing)} module(s): {missing}. Check --odoo-src.")
    warnings = []
    # string/help of every field of the selected modules, to describe related settings fields
    field_lookup = {}
    for m in modules:
        for c in parse_classes(m, dirs[m], warnings):
            if c["model"] != SETTINGS_MODEL:
                for fname, f in c["fields"].items():
                    if f["string"] or f["help"]:
                        field_lookup.setdefault(fname, f)
    recs = [build_record(m, dirs[m], read_manifest(dirs[m]), labels, field_lookup, warnings)
            for m in modules]

    print(f"{COLLECTOR_VERSION}: {len(recs)} standard modules (rule: footprint and business roots "
          f"{sorted(BUSINESS_ROOTS)})")
    print(f"{'module':32s} {'settings':>8s} {'objects':>8s} {'fields':>7s} {'menus':>6s} {'chars':>7s}")
    for r in recs:
        s = r["stats"]
        print(f"{r['module']:32s} {s['settings']:8d} {s['models_defined']:8d} {s['field_lines']:7d} "
              f"{s['menus']:6d} {s['chars']:7d}{'  TRUNCATED ' + str(s['truncated']) if s['truncated'] else ''}")
    print(f"Total characters: {sum(r['stats']['chars'] for r in recs):,}; parse warnings: {len(warnings)}")
    if args.dry_run:
        print("DRY RUN: nothing written.")
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for r in recs:
        (out / f"{r['module']}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "_summary.json").write_text(json.dumps({
        "collector_version": COLLECTOR_VERSION, "modules": [r["module"] for r in recs],
        "business_roots": sorted(BUSINESS_ROOTS), "odoo_src": str(Path(args.odoo_src).expanduser()),
        "warnings": warnings[:200], "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(recs)} files to {out}/")


if __name__ == "__main__":
    main()
