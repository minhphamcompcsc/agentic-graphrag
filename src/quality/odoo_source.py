"""
Static reader of Odoo module source code (no Odoo import, no database, no LLM).

Used by check_kg_source.py to build an independent "truth" for the structural layer
of the KG (G6: is the KG correct?). Two levels are produced:

  literal  : what is written in the module itself
             - DEPENDS_ON from __manifest__.py
             - DEFINES / EXTENDS from the _name / _inherit of each model class
             - fields assigned in the class body (name = fields.X(...))
  resolved : what Odoo 18 derives from that code when the modules are loaded, simulated
             with the rules of odoo/models.py and odoo/addons/base/models/ir_model.py:
             - a class whose _name is not in its _inherit defines a model; otherwise it extends it
             - without _name: _name = _inherit[0] if there is exactly one parent, else the class name
             - every model except 'base' implicitly inherits 'base'
             - non-abstract model definitions get magic fields (id, display_name and, when
               _log_access (default _auto) is true, create_uid, create_date, write_uid, write_date)
             - a model gets every field of its parents (mixins), and the fields of its
               _inherits parents that it does not define itself (delegation)
             - field._modules = modules of every class in the model's MRO that declares the field
               (delegated fields add the modules of the delegate field and of the target field)
             - modules are loaded by (depth in the dependency graph, name), as odoo/modules/graph.py
             - ir.model xmlid for module M on model X  <=> M has a class for X
             - ir.model.fields xmlid for module M on X.f <=> M is the original module of X,
               or M is in f._modules, or M introduced a parent P of X (or 'base') that has f
               (condition copied from IrModelFields._reflect_fields)
             The KG keeps the smallest xmlid id as owner (DEFINES, ADDS_FIELD); here the owner is the
             first module, in load order, that gets the xmlid.

Known limits (reported as parse warnings, not silently ignored):
  - only literal values of _name / _inherit / _inherits are understood
  - fields created dynamically (setattr, loops, monkey patching of other modules) are not seen
  - Python base classes are followed only when they are classes of the scanned modules
  - field type compatibility on redefinition (Odoo resets _modules) is not simulated
"""
import ast
from collections import OrderedDict, defaultdict
from pathlib import Path

MODEL_BASES = {"Model": "model", "TransientModel": "transient", "AbstractModel": "abstract",
               "BaseModel": "base_model"}
RELATIONAL = {"Many2one", "One2many", "Many2many"}  # fields with a comodel (ir_model_fields.relation)
MAGIC = ["id", "display_name"]
MAGIC_LOG = ["create_uid", "create_date", "write_uid", "write_date"]


# ---------------------------------------------------------------- module discovery
def find_modules(roots, names):
    """Return {module: Path} for the requested module names. Each root may contain the
    modules directly, or be an Odoo source tree (addons/ and odoo/addons/ are also searched)."""
    found = {}
    for root in roots:
        root = Path(root)
        for base in (root, root / "addons", root / "odoo" / "addons"):
            if not base.is_dir():
                continue
            for name in names:
                p = base / name
                if name not in found and (p / "__manifest__.py").is_file():
                    found[name] = p
    return found


def read_manifest(path):
    text = (Path(path) / "__manifest__.py").read_text(encoding="utf-8")
    tree = ast.parse(text)
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Dict):
            data = ast.literal_eval(node.value)
            data.setdefault("depends", [])
            return data
    raise ValueError(f"No manifest dict in {path}")


def odoo_series_version(manifest_version, series="18.0"):
    """'1.3' -> '18.0.1.3'; '18.0.1.0.2' stays as is (same rule as odoo.modules.module.adapt_version)."""
    v = str(manifest_version or "1.0")
    if v == series or not v.startswith(series + "."):
        v = f"{series}.{v}"
    return v


# ---------------------------------------------------------------- import order
def python_files(module_dir, warnings):
    """Python files of a module in import order, following relative imports from __init__.py
    (files that are never imported, such as tests, are not read)."""
    module_dir = Path(module_dir)
    order, seen = [], set()

    def visit(path):
        path = path.resolve()
        if path in seen or not path.is_file():
            return
        seen.add(path)
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as e:
            warnings.append(("syntax_error", str(path), str(e)))
            return
        order.append((path, tree))
        pkg = path.parent
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level >= 1:
                base = pkg
                for _ in range(node.level - 1):
                    base = base.parent
                if node.module:
                    target = base.joinpath(*node.module.split("."))
                    visit_target(target)
                    for alias in node.names:  # "from .models import stock_move"
                        if alias.name != "*":
                            visit_target(target / alias.name)
                else:  # "from . import models, wizard"
                    for alias in node.names:
                        visit_target(base / alias.name)

    def visit_target(target):
        if (target / "__init__.py").is_file():
            visit(target / "__init__.py")
        elif target.with_suffix(".py").is_file():
            visit(target.with_suffix(".py"))

    visit(module_dir / "__init__.py")
    return order


# ---------------------------------------------------------------- class parsing
def _literal(node):
    try:
        return ast.literal_eval(node)
    except Exception:
        return None


def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _field_call(value, field_names):
    """Return the field class name if `value` is fields.X(...) / odoo.fields.X(...) / X(...) imported
    from odoo.fields; else None."""
    if not isinstance(value, ast.Call):
        return None
    name = _dotted(value.func)
    if not name:
        return None
    parts = name.split(".")
    if len(parts) >= 2 and parts[-2] == "fields" and parts[-1][:1].isupper():
        return parts[-1]
    if len(parts) == 1 and parts[0] in field_names:
        return field_names[parts[0]]
    return None


def _comodel(call, ftype):
    if ftype not in RELATIONAL:
        return None
    if call.args and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str):
        return call.args[0].value
    for kw in call.keywords:
        if kw.arg == "comodel_name" and isinstance(kw.value, ast.Constant):
            return kw.value.value
    return None


def _field_info(call, ftype, line, module):
    kw = {k.arg: k.value for k in call.keywords if k.arg}
    related = _literal(kw["related"]) if "related" in kw else None
    info = {"type": ftype, "comodel": _comodel(call, ftype), "line": line, "module": module,
            "delegate": _literal(kw.get("delegate", ast.Constant(False))) is True,
            "inherited": _literal(kw.get("inherited", ast.Constant(False))) is True,
            "related": related if isinstance(related, str) else None}
    # comodel_name given to a non-relational field (e.g. a Char): Odoo stores it in
    # ir_model_fields.relation, but the field is not a relation (used by kg_probes for "none" probes)
    if ftype not in RELATIONAL and isinstance(kw.get("comodel_name"), ast.Constant):
        info["comodel_kw"] = kw["comodel_name"].value
    return info


def parse_module_classes(module, module_dir, warnings):
    """Model classes of one module, in definition (= import) order.
    Each class: dict(module, cls, file, line, bases(raw), attrs, fields{name: info})."""
    classes = []
    for path, tree in python_files(module_dir, warnings):
        rel = f"{module}/{path.relative_to(Path(module_dir).resolve())}"
        field_names = {}  # names imported from odoo.fields
        model_names = {}  # names imported from odoo.models
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module in ("odoo.fields", "odoo.models"):
                for a in node.names:
                    target = field_names if node.module == "odoo.fields" else model_names
                    target[a.asname or a.name] = a.name
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            bases = []
            for b in node.bases:
                d = _dotted(b)
                if d is None:
                    continue
                last = d.split(".")[-1]
                if d.startswith("models.") or d.startswith("odoo.models.") or d in model_names:
                    bases.append(("odoo", MODEL_BASES.get(model_names.get(d, last), "other")))
                else:
                    bases.append(("python", last))
            attrs, fields, unresolved = {}, OrderedDict(), []
            for st in node.body:
                targets, value = [], None
                if isinstance(st, ast.Assign):
                    targets, value = [t for t in st.targets if isinstance(t, ast.Name)], st.value
                elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value:
                    targets, value = [st.target], st.value
                for t in targets:
                    if t.id in ("_name", "_inherit", "_inherits", "_auto", "_log_access", "_register",
                                "_abstract", "_transient"):
                        v = _literal(value)
                        if v is None and not (isinstance(value, ast.Constant) and value.value is None):
                            unresolved.append(t.id)
                        else:
                            attrs[t.id] = v
                        continue
                    ftype = _field_call(value, field_names)
                    if ftype:
                        fields[t.id] = _field_info(value, ftype, st.lineno, module)
            for u in unresolved:
                warnings.append(("non_literal_attribute", f"{rel}:{node.lineno}", f"{node.name}.{u}"))
            classes.append({"module": module, "cls": node.name, "file": rel, "line": node.lineno,
                            "bases": bases, "attrs": attrs, "fields": fields})
        # fields added after the class with setattr(Class, 'name', field), e.g. ir.rule 'global'
        top_fields = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                ftype = _field_call(node.value, field_names)
                if ftype:
                    top_fields[node.targets[0].id] = _field_info(node.value, ftype, node.lineno, module)
            if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name) and node.value.func.id == "setattr"
                    and len(node.value.args) == 3):
                cls_n, fname, var = node.value.args
                if (isinstance(cls_n, ast.Name) and isinstance(fname, ast.Constant)
                        and isinstance(var, ast.Name) and var.id in top_fields):
                    for c in classes:
                        if c["file"] == rel and c["cls"] == cls_n.id:
                            c["fields"][fname.value] = top_fields[var.id]
                            warnings.append(("field_added_by_setattr", f"{rel}:{node.lineno}",
                                             f"{cls_n.id}.{fname.value}"))
    return classes


def resolve_python_bases(classes_by_module, warnings):
    """Decide the kind (model, transient, abstract) of each class and merge what it inherits
    from Python base classes of the scanned modules. Classes that are not Odoo models are dropped."""
    index = {}
    for mod, classes in classes_by_module.items():
        for c in classes:
            index.setdefault((mod, c["cls"]), c)
            index.setdefault((None, c["cls"]), c)

    def kind_and_chain(c, depth=0):
        if depth > 10:
            return None, []
        for origin, b in c["bases"]:
            if origin == "odoo":
                return b, []
        for origin, b in c["bases"]:
            base = index.get((c["module"], b)) or index.get((None, b))
            if base is not None and base is not c:
                k, chain = kind_and_chain(base, depth + 1)
                if k:
                    return k, [base] + chain
        return None, []

    out = {}
    for mod, classes in classes_by_module.items():
        kept = []
        for c in classes:
            kind, chain = kind_and_chain(c)
            if kind is None or kind == "base_model":
                continue
            if kind == "other":
                warnings.append(("unknown_model_base", f"{c['file']}:{c['line']}", c["cls"]))
                continue
            c = dict(c)
            c["kind"] = kind
            if chain:
                warnings.append(("python_base_class", f"{c['file']}:{c['line']}",
                                 f"{c['cls']} <- {', '.join(b['cls'] for b in chain)}"))
                attrs, fields = {}, OrderedDict()
                for b in reversed(chain):
                    attrs.update({k: v for k, v in b["attrs"].items() if k not in ("_name", "_register")})
                    fields.update(b["fields"])
                attrs.update(c["attrs"])
                fields.update(c["fields"])
                c["attrs"], c["fields"] = attrs, fields
            kept.append(c)
        out[mod] = kept
    return out


# ---------------------------------------------------------------- load order
def load_order(manifests):
    """Odoo order: by depth in the dependency graph, then by name (odoo/modules/graph.py)."""
    depth = {}

    def d(m, stack=()):
        if m in depth:
            return depth[m]
        deps = [x for x in manifests[m]["depends"] if x in manifests and x not in stack]
        depth[m] = 0 if not deps else 1 + max(d(x, stack + (m,)) for x in deps)
        return depth[m]

    for m in manifests:
        d(m)
    return sorted(manifests, key=lambda m: (depth[m], m)), depth


def transitive_deps(manifests):
    memo = {}

    def t(m):
        if m not in memo:
            memo[m] = set()
            for x in manifests.get(m, {}).get("depends", []):
                memo[m] |= {x} | t(x)
        return memo[m]

    return {m: t(m) for m in manifests}


# ---------------------------------------------------------------- registry simulation
def resolve_related_comodels(allf, rounds=5):
    """Relational fields declared without comodel (related='a.b', or redeclared) take the comodel of
    the field at the end of the related path, as Odoo does in Field._setup_related."""
    for _ in range(rounds):
        changed = False
        for model, fs in allf.items():
            for f, info in fs.items():
                if info["type"] not in RELATIONAL or info["comodel"] or not info.get("related"):
                    continue
                cur_model, target = model, None
                for part in info["related"].split("."):
                    target = allf.get(cur_model, {}).get(part)
                    if target is None:
                        break
                    cur_model = target.get("comodel")
                if target is not None and target.get("comodel"):
                    info["comodel"] = target["comodel"]
                    changed = True
        if not changed:
            break


class Registry:
    """Minimal model registry: enough to know, after each module, which fields each model has
    and which modules declare them."""

    def __init__(self):
        self.models = OrderedDict()  # name -> state

    def add_class(self, c):
        a = c["attrs"]
        inherit = a.get("_inherit", [])
        if isinstance(inherit, str):
            inherit = [inherit]
        inherit = list(inherit or [])
        name = a.get("_name") or (inherit[0] if len(inherit) == 1 else c["cls"])
        parents = list(inherit) + ([] if name == "base" else ["base"])
        defines = name not in parents
        st = self.models.get(name)
        if defines:
            abstract = c["kind"] == "abstract" if "_abstract" not in a else bool(a["_abstract"])
            auto = a.get("_auto", c["kind"] != "abstract")
            st = {"name": name, "original_module": c["module"], "abstract": abstract,
                  "transient": c["kind"] == "transient", "classes": [],
                  "parents": OrderedDict(), "inherits": OrderedDict(), "children": set(),
                  "inherits_children": set(), "module": c["module"]}
            self.models[name] = st
            own = OrderedDict()
            if not abstract:  # magic fields (MetaModel.__init__)
                for f in MAGIC:
                    own[f] = {"type": "magic", "module": c["module"], "line": c["line"]}
                if a.get("_log_access", auto):
                    for f in MAGIC_LOG:
                        own[f] = {"type": "magic", "module": c["module"], "line": c["line"],
                                  "comodel": "res.users" if f.endswith("_uid") else None,
                                  "magic_type": "Many2one" if f.endswith("_uid") else "Datetime"}
            own.update(c["fields"])
            st["auto"], st["log_access"] = auto, a.get("_log_access", auto)
        else:
            if st is None:
                return None, f"extends unknown model {name}"
            own = OrderedDict(c["fields"])
        st["module"] = c["module"]  # model._module = last module that extended the model
        st["classes"].append({"module": c["module"], "fields": own, "file": c["file"], "line": c["line"],
                              "defines": defines, "cls": c["cls"]})
        for p in parents:
            if p == name:
                continue
            if p not in self.models:
                return st, f"parent model {p} not found"
            st["parents"][p] = c["module"]  # _inherit_module[parent] = cls._module
            self.models[p]["children"].add(name)
        inherits = dict(a.get("_inherits") or {})
        for f, info in c["fields"].items():  # Many2one(..., delegate=True) is added to _inherits
            if info.get("delegate") and info.get("comodel"):
                inherits.setdefault(info["comodel"], f)
        for p, fk in inherits.items():
            st["inherits"][p] = fk
            if p in self.models:
                self.models[p]["inherits_children"].add(name)
        return st, None

    def fields(self):
        """{model: {field: {"modules": set, "via": set of origins, "type", "comodel"}}}"""
        memo = {}

        def compute(name, stack=()):
            if name in memo:
                return memo[name]
            st = self.models[name]
            res = OrderedDict()
            for p in st["parents"]:  # fields of the parents (mixins, 'base')
                if p in self.models and p not in stack:
                    for f, info in compute(p, stack + (name,)).items():
                        cur = res.setdefault(f, {"modules": set(), "via": set(), "type": info["type"],
                                                 "comodel": info["comodel"], "decl": [],
                                                 "related": info.get("related")})
                        cur["modules"] |= info["modules"]
                        cur["via"].add("parent")
            for cls in st["classes"]:  # own class definitions (definition and extensions)
                for f, info in cls["fields"].items():
                    cur = res.setdefault(f, {"modules": set(), "via": set(), "type": info["type"],
                                             "comodel": info.get("comodel"), "decl": [], "related": None})
                    cur["modules"].add(info["module"])
                    cur["via"].add("magic" if info["type"] == "magic" else "own")
                    cur["decl"].append((cls["module"], cls["file"], info.get("line")))
                    if info["type"] == "magic":
                        cur["type"] = info.get("magic_type", "magic") if cur["type"] == "magic" else cur["type"]
                        cur["comodel"] = cur["comodel"] or info.get("comodel")
                    else:
                        cur["type"], cur["comodel"] = info["type"], info.get("comodel") or cur["comodel"]
                        cur["related"] = info.get("related") or cur.get("related")
            if st["inherits"] and not st["abstract"]:  # _add_inherited_fields
                to_inherit = OrderedDict()
                for p, fk in st["inherits"].items():
                    if p in self.models and p not in stack:
                        for f, info in compute(p, stack + (name,)).items():
                            to_inherit[f] = (fk, info)
                for p, fk in st["inherits"].items():  # automatic delegate field
                    if fk not in res:
                        res[fk] = {"modules": {st["original_module"]}, "via": {"auto_delegate"},
                                   "type": "Many2one", "comodel": p, "decl": [], "related": None}
                for f, (fk, info) in to_inherit.items():
                    if f not in res:
                        res[f] = {"modules": set(info["modules"]) | res[fk]["modules"],
                                  "via": {"inherits"}, "type": info["type"], "comodel": info["comodel"],
                                  "decl": [], "related": f"{fk}.{f}"}
                # fields redeclared with inherited=True (e.g. res.users.name related to partner_id.name)
                parent_of = {fk: p for p, fk in st["inherits"].items()}
                for f, cur in res.items():
                    decl_inherited = any(c["fields"].get(f, {}).get("inherited") for c in st["classes"])
                    if decl_inherited and "inherits" not in cur["via"]:
                        rel = next((c["fields"][f].get("related") for c in st["classes"]
                                    if c["fields"].get(f, {}).get("related")), None) or ""
                        fk = rel.split(".")[0]
                        p = parent_of.get(fk)
                        if p and fk in res and f in to_inherit:
                            cur["modules"] |= to_inherit[f][1]["modules"] | res[fk]["modules"]
                            cur["via"].add("inherited_flag")
            memo[name] = res
            return res

        allf = {name: compute(name) for name in self.models}
        resolve_related_comodels(allf)
        return allf

    def descendants(self, names):
        out, todo = set(), list(names)
        while todo:
            n = todo.pop()
            if n in out or n not in self.models:
                continue
            out.add(n)
            todo.extend(self.models[n]["children"] | self.models[n]["inherits_children"])
        return out


def simulate(module_dirs, manifests, warnings):
    """Load the modules in Odoo order and record which module gets which xmlid.

    Returns dict with:
      order, depth
      model_xmlids : {model: [modules in load order]}
      field_xmlids : {(model, field): [modules in load order]}
      fields       : final {model: {field: info}}
      classes      : {module: [class dicts]}
      literal_fields: {(module, model, field): (file, line)}
    """
    raw = {m: parse_module_classes(m, module_dirs[m], warnings) for m in module_dirs}
    classes = resolve_python_bases(raw, warnings)
    order, depth = load_order({m: manifests[m] for m in module_dirs})
    reg = Registry()
    model_xmlids, field_xmlids = defaultdict(list), defaultdict(list)
    literal_fields = {}
    for m in order:
        touched = []
        for c in classes.get(m, []):
            if c["attrs"].get("_register") is False:
                continue
            st, err = reg.add_class(c)
            if err:
                warnings.append(("registry", f"{c['file']}:{c['line']}", f"{c['cls']}: {err}"))
            if st is None:
                continue
            touched.append(st["name"])
            for f, info in c["fields"].items():
                literal_fields.setdefault((m, st["name"], f), (c["file"], info.get("line")))
        if not touched:
            continue
        allf = reg.fields()
        names = reg.descendants(touched)
        for x in sorted(names):
            st = reg.models[x]
            if st["module"] == m and m not in model_xmlids[x]:  # _reflect_models
                model_xmlids[x].append(m)
            intro = [p for p, pm in st["parents"].items() if pm == m]
            for f, info in allf[x].items():  # _reflect_fields
                if (m == st["original_module"] or m in info["modules"]
                        or any(f in allf.get(p, {}) for p in intro)):
                    if m not in field_xmlids[(x, f)]:
                        field_xmlids[(x, f)].append(m)
    return {"order": order, "depth": depth, "model_xmlids": dict(model_xmlids),
            "field_xmlids": dict(field_xmlids), "fields": reg.fields(), "classes": classes,
            "literal_fields": literal_fields, "registry": reg}
