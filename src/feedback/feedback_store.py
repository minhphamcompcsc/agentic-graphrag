"""
BA feedback store (fb-v0.1; advisor comment 2 of 29 Nov 2026: an update path from the BA back to the Verifier,
so that the knowledge graph is completed and re-confirmed over time, with a shared part and a private part).

What a feedback item is
  One decision of a BA about one module for one requirement:
    decision  "confirm" (the module fits this requirement) or "reject" (it does not)
    models_ok     models where the requirement is configured or implemented (BA correction of the answer)
    models_wrong  models the system proposed that the BA marked as wrong
  plus who, when, which project, which run it reviewed, and a free note.

Shared and private parts of the knowledge
  shared (whole company)   structural layer and semantic layer (rebuilt from the Odoo database, the Odoo source
                           and the OCA repositories by the Collector and the Extractor), and feedback items that a
                           reviewer approved and promoted to scope "shared"
  private (one project)    feedback items with scope "project": visible only to runs of the same project,
                           pending or approved; never shown to other projects until promoted
  status "rejected"        a reviewer refused the item; never shown
  Promotion (project -> shared) is a human step: `promote` records the reviewer and the time.

Storage
  The JSONL file is the source of truth (one item per line, append and rewrite with history). `sync-neo4j` writes
  the items into the KG as (:Feedback)-[:ABOUT]->(:Module), -[:CONFIRMS_MODEL]->(:Model),
  -[:REJECTS_MODEL]->(:Model). Feedback nodes are outside the structural fingerprint and the source checks; a
  full rebuild of the KG (--reset) deletes them and `sync-neo4j` restores them from the file.

Usage (in ~/agentic-graphrag, venv activated):
  python src/feedback/feedback_store.py add --file data/feedback/feedback.jsonl --project acme --author minh \
      --requirement "Block deliveries without stock" --lang en --module stock_no_negative --decision confirm \
      --models-ok stock.quant,stock.location
  python src/feedback/feedback_store.py simulate --predictions data/runs/<run>/predictions.json \
      --requirements data/eval/requirements_v0.csv --split dev --project dev-sim --out data/feedback/<file>.jsonl
  python src/feedback/feedback_store.py promote --file data/feedback/<file>.jsonl --ids all --reviewer minh
  python src/feedback/feedback_store.py show --file data/feedback/<file>.jsonl --project test-sim
  python src/feedback/feedback_store.py sync-neo4j --file data/feedback/<file>.jsonl
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

FEEDBACK_VERSION = "fb-v0.1"
DECISIONS = ("confirm", "reject")
SCOPES = ("project", "shared")
STATUSES = ("pending", "approved", "rejected")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def split_list(cell):
    return [x.strip() for x in (cell or "").replace(",", ";").split(";") if x.strip()]


def make_item(requirement, lang, module, decision, project, author, models_ok=(), models_wrong=(), note="",
              source="ba", run="", qid="", created_at=None):
    if decision not in DECISIONS:
        raise ValueError(f"decision must be one of {DECISIONS}")
    if not project:
        raise ValueError("a feedback item always belongs to a project")
    created_at = created_at or now()
    key = "|".join([project, lang, requirement.strip(), module, decision, created_at])
    return {"id": "fb_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:12], "version": FEEDBACK_VERSION,
            "created_at": created_at, "author": author, "project": project, "scope": "project",
            "status": "pending", "requirement": requirement.strip(), "lang": lang, "module": module,
            "decision": decision, "models_ok": list(dict.fromkeys(models_ok)),
            "models_wrong": list(dict.fromkeys(models_wrong)), "note": note, "source": source, "run": run,
            "qid": qid, "reviewed_by": None, "reviewed_at": None, "history": []}


def load(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def save(path, items):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
    tmp.replace(p)


def is_visible(item, project):
    """Scope rule: approved shared items are visible to every project; project items only to their own project
    (pending or approved); rejected items to nobody."""
    if item.get("status") == "rejected":
        return False
    if item.get("scope") == "shared":
        return item.get("status") == "approved"
    return bool(project) and item.get("project") == project


def visible(items, project):
    return [i for i in items if is_visible(i, project)]


def promote(items, ids, reviewer, status="approved"):
    """Human review step: approve and promote to shared ('approved'), or refuse ('rejected')."""
    if status not in ("approved", "rejected"):
        raise ValueError(status)
    if not reviewer:
        raise ValueError("a promotion needs a reviewer")
    t, n = now(), 0
    for i in items:
        if ids == "all" or i["id"] in ids:
            i["history"].append({"at": t, "by": reviewer, "from": f"{i['scope']}/{i['status']}",
                                 "to": f"{'shared' if status == 'approved' else i['scope']}/{status}"})
            if status == "approved":
                i["scope"] = "shared"
            i["status"], i["reviewed_by"], i["reviewed_at"] = status, reviewer, t
            n += 1
    return n


# ============ simulated BA (evaluation only) ============
def simulate(predictions, requirements, split, project, lang=None, author="simulated-ba"):
    """A simulated BA reviews the answers of a run on the given split, using the gold labels as the BA's
    judgement: a correct module (main or accepted) is confirmed with the gold models as models_ok; a wrong module
    is rejected and the gold main module is confirmed (the BA writes the right answer). Models of the answer
    that are neither gold nor accepted are recorded as models_wrong."""
    pred = json.loads(Path(predictions).read_text(encoding="utf-8"))
    lang = lang or pred.get("lang", "en")
    rows = {r["id"]: r for r in csv.DictReader(open(requirements, encoding="utf-8-sig"))}
    items = []
    for it in pred["items"]:
        r = rows.get(it["id"])
        if r is None or (split != "all" and r["split"] != split):
            continue
        text = r[f"requirement_{lang}"]
        good_mods = [r["main_module"]] + split_list(r["accepted_modules"])
        gold, acc = split_list(r["gold_models"]), split_list(r["accepted_models"])
        mod = it["modules"][0] if it.get("modules") else None
        wrong_models = [x for x in it.get("models", []) if x not in gold and x not in acc]
        stamp = pred.get("date", "")
        created = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}T00:00:00+00:00" if len(stamp) == 8 else None
        common = dict(requirement=text, lang=lang, project=project, author=author, source="simulated_from_gold",
                      run=str(predictions), qid=it["id"], created_at=created)
        if mod in good_mods:
            items.append(make_item(module=mod, decision="confirm", models_ok=gold if mod == r["main_module"] else [],
                                   models_wrong=wrong_models, note="answer confirmed", **common))
        else:
            if mod:
                items.append(make_item(module=mod, decision="reject", models_wrong=it.get("models", []),
                                       note="answer rejected", **common))
            items.append(make_item(module=r["main_module"], decision="confirm", models_ok=gold,
                                   note="right module written by the BA", **common))
    return items


# ============ Neo4j ============
Q_SYNC = """
UNWIND $rows AS r
MERGE (f:Feedback {id: r.id})
SET f.version = r.version, f.created_at = r.created_at, f.author = r.author, f.project = r.project,
    f.scope = r.scope, f.status = r.status, f.requirement = r.requirement, f.lang = r.lang,
    f.decision = r.decision, f.note = r.note, f.source = r.source, f.reviewed_by = r.reviewed_by,
    f.reviewed_at = r.reviewed_at
WITH f, r
OPTIONAL MATCH (f)-[old:ABOUT|CONFIRMS_MODEL|REJECTS_MODEL]->()
DELETE old
WITH DISTINCT f, r
MATCH (m:Module {name: r.module})
MERGE (f)-[:ABOUT]->(m)
WITH f, r
CALL (f, r) { UNWIND r.models_ok AS x MATCH (n:Model {name: x}) MERGE (f)-[:CONFIRMS_MODEL]->(n) }
CALL (f, r) { UNWIND r.models_wrong AS x MATCH (n:Model {name: x}) MERGE (f)-[:REJECTS_MODEL]->(n) }
RETURN count(f) AS n
"""


def sync_neo4j(items):
    from dotenv import load_dotenv
    from neo4j import GraphDatabase
    load_dotenv(override=True)
    user, pwd = os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")
    if not user or not pwd:
        raise SystemExit("Missing in .env: NEO4J_USERNAME or NEO4J_PASSWORD")
    drv = GraphDatabase.driver(os.getenv("NEO4J_URI", "bolt://localhost:7687"), auth=(user, pwd))
    with drv.session() as s:
        s.run("CREATE CONSTRAINT feedback_id IF NOT EXISTS FOR (f:Feedback) REQUIRE f.id IS UNIQUE")
        n = s.run(Q_SYNC, rows=items).single()["n"]
        ids = [i["id"] for i in items]
        stale = s.run("MATCH (f:Feedback) WHERE NOT f.id IN $ids RETURN count(f) AS n", ids=ids).single()["n"]
        stats = s.run("MATCH (f:Feedback) OPTIONAL MATCH (f)-[r]->() RETURN count(DISTINCT f) AS nodes, "
                      "count(r) AS rels").single()
    drv.close()
    return {"written": n, "nodes": stats["nodes"], "relationships": stats["rels"], "not_in_file": stale}


# ============ CLI ============
def main(argv=None):
    ap = argparse.ArgumentParser(description="BA feedback store")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("--file", required=True)
    a.add_argument("--project", required=True)
    a.add_argument("--author", required=True)
    a.add_argument("--requirement", required=True)
    a.add_argument("--lang", default="en")
    a.add_argument("--module", required=True)
    a.add_argument("--decision", choices=DECISIONS, required=True)
    a.add_argument("--models-ok", default="")
    a.add_argument("--models-wrong", default="")
    a.add_argument("--note", default="")
    s = sub.add_parser("simulate")
    s.add_argument("--predictions", required=True)
    s.add_argument("--requirements", default="data/eval/requirements_v0.csv")
    s.add_argument("--split", default="dev")
    s.add_argument("--project", required=True)
    s.add_argument("--out", required=True)
    p = sub.add_parser("promote")
    p.add_argument("--file", required=True)
    p.add_argument("--ids", default="all", help="'all' or comma-separated ids")
    p.add_argument("--reviewer", required=True)
    p.add_argument("--refuse", action="store_true", help="mark as rejected instead of approving")
    sh = sub.add_parser("show")
    sh.add_argument("--file", required=True)
    sh.add_argument("--project", default="")
    sy = sub.add_parser("sync-neo4j")
    sy.add_argument("--file", required=True)
    a_ = ap.parse_args(argv)

    if a_.cmd == "add":
        items = load(a_.file)
        it = make_item(a_.requirement, a_.lang, a_.module, a_.decision, a_.project, a_.author,
                       split_list(a_.models_ok), split_list(a_.models_wrong), a_.note)
        items.append(it)
        save(a_.file, items)
        print(f"Added {it['id']} ({it['decision']} {it['module']}, project {it['project']}, pending)")
    elif a_.cmd == "simulate":
        items = simulate(a_.predictions, a_.requirements, a_.split, a_.project)
        if Path(a_.out).exists():
            raise SystemExit(f"{a_.out} exists; choose a new file name")
        save(a_.out, items)
        conf = sum(i["decision"] == "confirm" for i in items)
        print(f"Simulated {len(items)} feedback items ({conf} confirm, {len(items) - conf} reject) from "
              f"{a_.predictions}, split {a_.split}, project {a_.project}: {a_.out}")
        for i in items:
            print(f"  {i['qid']}: {i['decision']} {i['module']} | ok {', '.join(i['models_ok']) or '-'} | "
                  f"wrong {', '.join(i['models_wrong']) or '-'}")
    elif a_.cmd == "promote":
        items = load(a_.file)
        ids = "all" if a_.ids == "all" else set(a_.ids.split(","))
        n = promote(items, ids, a_.reviewer, "rejected" if a_.refuse else "approved")
        save(a_.file, items)
        print(f"{'Refused' if a_.refuse else 'Promoted to shared (approved)'}: {n} item(s) by {a_.reviewer}")
    elif a_.cmd == "show":
        items = load(a_.file)
        vis = visible(items, a_.project)
        print(f"{len(items)} item(s) in {a_.file}; visible to project '{a_.project}': {len(vis)}")
        for i in items:
            print(f"  {'V' if i in vis else '-'} {i['id']} {i['scope']}/{i['status']} project={i['project']} "
                  f"{i['decision']} {i['module']} ({i['qid'] or i['requirement'][:40]})")
    elif a_.cmd == "sync-neo4j":
        r = sync_neo4j(load(a_.file))
        print(f"Neo4j: {r['written']} Feedback node(s) written; total {r['nodes']} node(s), {r['relationships']} "
              f"relationship(s); {r['not_in_file']} node(s) not in this file (kept)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
