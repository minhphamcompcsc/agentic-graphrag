"""Offline test of src/extractor/model_aliases.py (no Neo4j, no Ollama, no LLM).

    python tests/test_model_aliases_offline.py
Part 1 needs nothing. Part 2 needs a THROWAWAY PostgreSQL database (tables are dropped), for example:
    PG_HOST=/tmp PG_PORT=5433 PG_DB=kg_mock_alias PG_PASSWORD= python tests/test_model_aliases_offline.py
Without PG_DB, or with PG_DB=kg_demo (the real Odoo database), part 2 is skipped.
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "extractor"))
import model_aliases as ma  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


MODELS = {"account.move": "Journal Entry", "stock.picking": "Transfer", "stock.quant": "Quants",
          "res.partner": "Contact"}
ACTIONS = [(1, "Invoices", "account.move", "account.action_move_out_invoice_type"),
           (2, "Journal Entries", "account.move", "account.action_move_journal_line"),
           (3, "Receipts", "stock.picking", "stock.action_picking_tree_incoming"),
           (4, "Transfers", "stock.picking", "stock.action_picking_tree_all"),
           (5, "Transfer", "stock.picking", "stock.action_x"),                      # equal to the label: dropped
           (6, "Ghost", "x.unknown", "mod.action_ghost"),                           # model not installed
           (7, "  invoices ", "account.move", None),                                # duplicate after normalisation
           (8, "", "res.partner", "base.action_empty")]                             # empty name
MENUS = [(10, "Customer Invoices", 1, "account.menu_invoices"),
         (11, "Receipts", 3, "stock.menu_receipts"),                                # same text as action 3: merged
         (12, "Physical Inventory", 99, "stock.menu_ghost")]                       # unknown action

print("1) build_aliases (no database)")
al, st = ma.build_aliases(MODELS, ACTIONS, MENUS)
check([e["text"] for e in al["account.move"]] == ["Customer Invoices", "Invoices", "Journal Entries"],
      "account.move: action and menu names, sorted, duplicates merged")
inv = next(e for e in al["account.move"] if e["text"] == "Invoices")
check(inv["sources"] == ["action:account.action_move_out_invoice_type", "action:7"],
      "sources kept for merged duplicates (xmlid, else id)")
check([e["text"] for e in al["stock.picking"]] == ["Receipts", "Transfers"], "name equal to the label dropped")
rec = next(e for e in al["stock.picking"] if e["text"] == "Receipts")
check(sorted(rec["sources"]) == ["action:stock.action_picking_tree_incoming", "menu:stock.menu_receipts"],
      "menu and action with the same text merged")
check(st["actions_unknown_model"] == 1 and st["menus_unknown_action"] == 1 and st["dropped_equal_label"] == 1
      and st["dropped_empty"] == 1, f"counters {st}")
check("res.partner" not in al and "stock.quant" not in al, "models without alias are absent")
check(ma.fingerprint(al) == ma.fingerprint(json.loads(json.dumps(al))), "fingerprint is stable")
check(chr(0x2014) not in (ROOT / "src/extractor/model_aliases.py").read_text(), "no em dash in the code")
check("password=os.getenv(\"PG_PASSWORD\")" in (ROOT / "src/extractor/model_aliases.py").read_text(),
      "PG_PASSWORD read from the environment without a default")

print("2) SQL on a throwaway PostgreSQL (Odoo 18 column types: jsonb names, reference menu action)")
db = os.getenv("PG_DB")
if not db or db == "kg_demo":
    print("  skip (set PG_DB to a throwaway database to run this part)")
else:
    import psycopg2
    from psycopg2.extras import Json
    pg = dict(host=os.getenv("PG_HOST", "/tmp"), port=int(os.getenv("PG_PORT", "5433")), dbname=db,
              user=os.getenv("PG_USER", "odoo"), password=os.getenv("PG_PASSWORD", ""))
    with psycopg2.connect(**pg) as conn, conn.cursor() as cur:
        cur.execute("""
        DROP TABLE IF EXISTS ir_model, ir_act_window, ir_ui_menu, ir_model_data;
        CREATE TABLE ir_model (id serial, model varchar, name jsonb);
        CREATE TABLE ir_act_window (id int, name jsonb, res_model varchar);
        CREATE TABLE ir_ui_menu (id int, name jsonb, action varchar, active boolean);
        CREATE TABLE ir_model_data (id serial, module varchar, name varchar, model varchar, res_id int);""")
        for m, lab in MODELS.items():
            cur.execute("INSERT INTO ir_model (model, name) VALUES (%s, %s)", (m, Json({"en_US": lab})))
        for aid, name, rm, xid in ACTIONS:
            cur.execute("INSERT INTO ir_act_window VALUES (%s, %s, %s)", (aid, Json({"en_US": name}), rm))
            if xid:
                mod, n = xid.split(".", 1)
                cur.execute("INSERT INTO ir_model_data (module, name, model, res_id) VALUES (%s,%s,%s,%s)",
                            (mod, n, "ir.actions.act_window", aid))
        for mid, name, aid, xid in MENUS:
            cur.execute("INSERT INTO ir_ui_menu VALUES (%s, %s, %s, true)",
                        (mid, Json({"en_US": name}), f"ir.actions.act_window,{aid}"))
            mod, n = xid.split(".", 1)
            cur.execute("INSERT INTO ir_model_data (module, name, model, res_id) VALUES (%s,%s,%s,%s)",
                        (mod, n, "ir.ui.menu", mid))
        # not used: inactive menu, a menu on a server action, a name with only a Vietnamese translation
        cur.execute("INSERT INTO ir_ui_menu VALUES (20, %s, 'ir.actions.act_window,1', false)",
                    (Json({"en_US": "Old Invoices"}),))
        cur.execute("INSERT INTO ir_ui_menu VALUES (21, %s, 'ir.actions.server,5', true)",
                    (Json({"en_US": "Server Thing"}),))
        cur.execute("INSERT INTO ir_act_window VALUES (30, %s, 'stock.quant')", (Json({"vi_VN": "Ton kho"}),))
    tmp = Path(tempfile.mkdtemp())
    try:
        with contextlib.redirect_stdout(io.StringIO()) as out:
            r = ma.main(["--dry-run"], pg=pg)
        check(r["aliases"]["stock.quant"][0]["text"] == "Ton kho", "name without en_US: first translation")
        check([e["text"] for e in r["aliases"]["account.move"]] == ["Customer Invoices", "Invoices",
                                                                       "Journal Entries"],
              "inactive menu and server-action menu ignored")
        check("Dry run: nothing written." in out.getvalue() and not list(tmp.iterdir()), "dry run writes nothing")
        with contextlib.redirect_stdout(io.StringIO()):
            doc = ma.main(["--out", str(tmp / "a.json")], pg=pg)
        saved = json.loads((tmp / "a.json").read_text())
        check(saved["llm_calls"] == 0 and saved["fingerprint"] == doc["fingerprint"]
              and saved["stats"]["alias_texts"] == 6, f"file written ({saved['stats']['alias_texts']} alias texts)")
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                ma.main(["--out", str(tmp / "a.json")], pg=pg)
            check(False, "an existing output is not overwritten")
        except SystemExit:
            check(True, "an existing output is not overwritten")
    finally:
        shutil.rmtree(tmp)
        with psycopg2.connect(**pg) as conn, conn.cursor() as cur:
            cur.execute("DROP TABLE IF EXISTS ir_model, ir_act_window, ir_ui_menu, ir_model_data")

print()
print("ALL OK" if not FAILS else f"{len(FAILS)} CHECK(S) FAILED")
sys.exit(1 if FAILS else 0)
