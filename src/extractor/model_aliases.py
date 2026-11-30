"""
Model aliases from the Odoo UI (window actions and menus), for entity linking without the LLM guesses
(open question 7, R-46 direction b). Read only; no LLM call; nothing is written to Neo4j.

Why: R-46 showed a vocabulary gap between how a BA names a document and the model label in Odoo 18
(account.move is "Journal Entry", stock.picking is "Transfer"), while the Odoo UI itself shows the words a BA uses:
the window actions and menus on account.move are "Invoices", "Credit Notes", "Bills"; on stock.picking "Receipts",
"Deliveries". This script collects those names per model from the installed Odoo database:
  - ir_act_window: name and res_model of every window action (with its xmlid, for provenance);
  - ir_ui_menu: name of every active menu that opens a window action (the menu name often differs from the action).
A name equal to the model label (after normalisation) is dropped; duplicates are merged with their sources.

Usage (Minh's machine, Odoo database running; read only):
    python src/extractor/model_aliases.py --dry-run      # print the counts and a few examples, write nothing
    python src/extractor/model_aliases.py                # write data/snapshots/model_aliases_<YYYYMMDD>.json
The output is used by src/extractor/eval_embedding_linking.py --aliases <file>.
Secrets come from .env only (no default value in the code): PG_PASSWORD (may be empty for local trust auth).
"""
import argparse
import hashlib
import json
import os
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VERSION = "aliases-v0.1"
EXAMPLES = ["account.move", "stock.picking", "stock.quant", "stock.move", "stock.move.line", "product.product",
            "product.template", "stock.lot", "stock.request"]

# The name of a record is a translated jsonb column in Odoo 17+; English first, else any translation.
NAME = "COALESCE({c}->>'en_US', (SELECT value FROM jsonb_each_text({c}) ORDER BY key LIMIT 1))"
Q_MODELS = f"SELECT model, {NAME.format(c='name')} AS label FROM ir_model ORDER BY model"
Q_ACTIONS = f"""
SELECT DISTINCT ON (a.id) a.id, {NAME.format(c='a.name')} AS name, a.res_model,
       CASE WHEN d.id IS NULL THEN NULL ELSE d.module || '.' || d.name END AS xmlid
FROM ir_act_window a
LEFT JOIN ir_model_data d ON d.model = 'ir.actions.act_window' AND d.res_id = a.id
ORDER BY a.id, d.id"""
Q_MENUS = f"""
SELECT DISTINCT ON (m.id) m.id, {NAME.format(c='m.name')} AS name,
       split_part(m.action, ',', 2)::int AS action_id,
       CASE WHEN d.id IS NULL THEN NULL ELSE d.module || '.' || d.name END AS xmlid
FROM ir_ui_menu m
LEFT JOIN ir_model_data d ON d.model = 'ir.ui.menu' AND d.res_id = m.id
WHERE m.active AND m.action LIKE 'ir.actions.act_window,%'
ORDER BY m.id, d.id"""


def norm(s):
    """Same normalisation as extract_semantic.norm (lowercase, collapsed spaces, no markdown marks)."""
    s = re.sub(r"[*_`\\]", "", s or "")
    return re.sub(r"\s+", " ", s).strip().lower()


def clean(s):
    return re.sub(r"\s+", " ", s or "").strip()


def build_aliases(models, actions, menus):
    """models: {model: label}; actions: [(id, name, res_model, xmlid)]; menus: [(id, name, action_id, xmlid)].
    Returns ({model: [{"text", "sources"}]}, stats)."""
    by_action = {a[0]: a for a in actions}
    raw, stats = [], {"actions": len(actions), "menus_on_window_actions": len(menus), "actions_unknown_model": 0,
                      "menus_unknown_action": 0, "dropped_equal_label": 0, "dropped_empty": 0}
    for aid, name, res_model, xmlid in actions:
        if res_model not in models:
            stats["actions_unknown_model"] += 1
            continue
        raw.append((res_model, clean(name), f"action:{xmlid or aid}"))
    for mid, name, action_id, xmlid in menus:
        a = by_action.get(action_id)
        if a is None or a[2] not in models:
            stats["menus_unknown_action"] += 1
            continue
        raw.append((a[2], clean(name), f"menu:{xmlid or mid}"))
    out = {}
    for model, text, src in sorted(raw):
        if not text:
            stats["dropped_empty"] += 1
            continue
        if norm(text) == norm(models[model]):
            stats["dropped_equal_label"] += 1
            continue
        entries = out.setdefault(model, {})
        e = entries.setdefault(norm(text), {"text": text, "sources": []})
        if src not in e["sources"]:
            e["sources"].append(src)
    res = {m: sorted(v.values(), key=lambda e: norm(e["text"])) for m, v in sorted(out.items())}
    stats["models_with_alias"] = len(res)
    stats["alias_texts"] = sum(len(v) for v in res.values())
    return res, stats


def fingerprint(aliases):
    payload = json.dumps({m: [e["text"] for e in v] for m, v in aliases.items()}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def read_db(pg):
    import psycopg2
    with psycopg2.connect(**pg) as conn, conn.cursor() as cur:
        cur.execute(Q_MODELS)
        models = {m: lab or "" for m, lab in cur.fetchall()}
        cur.execute(Q_ACTIONS)
        actions = cur.fetchall()
        cur.execute(Q_MENUS)
        menus = cur.fetchall()
    return models, actions, menus


def pg_config():
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    pg = dict(host=os.getenv("PG_HOST", "localhost"), port=int(os.getenv("PG_PORT", "5432")),
              dbname=os.getenv("PG_DB", "kg_demo"), user=os.getenv("PG_USER", "odoo"),
              password=os.getenv("PG_PASSWORD"))
    if pg["password"] is None:
        raise SystemExit("Missing in .env: PG_PASSWORD (secrets have no default value in the code)")
    return pg


def main(argv=None, pg=None):
    ap = argparse.ArgumentParser(description="Model aliases from Odoo window actions and menus (read only)")
    ap.add_argument("--dry-run", action="store_true", help="print the counts and examples, write nothing")
    ap.add_argument("--out", default=None, help="default data/snapshots/model_aliases_<YYYYMMDD>.json")
    args = ap.parse_args(argv)
    pg = pg or pg_config()
    models, actions, menus = read_db(pg)
    aliases, stats = build_aliases(models, actions, menus)
    fp = fingerprint(aliases)
    print(f"{VERSION}: database {pg['dbname']}: {len(models)} models, {stats['actions']} window actions, "
          f"{stats['menus_on_window_actions']} active menus on window actions")
    print(f"  aliases: {stats['alias_texts']} texts on {stats['models_with_alias']} models; dropped "
          f"(equal to the label) {stats['dropped_equal_label']}, (empty) {stats['dropped_empty']}; actions on a model "
          f"not in ir_model {stats['actions_unknown_model']}, menus on an unknown action {stats['menus_unknown_action']}")
    for m in EXAMPLES:
        if m in models:
            texts = [e["text"] for e in aliases.get(m, [])]
            print(f"  {m} ({models[m]}): {', '.join(texts[:12]) or '-'}{' ...' if len(texts) > 12 else ''}")
    print(f"  fingerprint {fp}; LLM calls 0")
    if args.dry_run:
        print("Dry run: nothing written.")
        return {"stats": stats, "fingerprint": fp, "aliases": aliases}
    out = Path(args.out) if args.out else ROOT / "data" / "snapshots" / f"model_aliases_{date.today():%Y%m%d}.json"
    if out.exists():
        raise SystemExit(f"{out} already exists: choose another --out (evidence files are not overwritten)")
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = {"version": VERSION, "date": f"{date.today():%Y%m%d}", "database": pg["dbname"], "fingerprint": fp,
           "stats": stats, "llm_calls": 0, "models": aliases}
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"Saved to: {shown}")
    return doc


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
