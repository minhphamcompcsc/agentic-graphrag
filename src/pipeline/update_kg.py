"""
Automatic KG update chain (autoupdate-v0.1, G4 of the advisor feedback of 29 Nov 2026: the agents must work
automatically). One command runs the whole chain; it is safe to run on a schedule (cron) because a run with
nothing to do stops after the detection step.

  0. Detect      what changed in Odoo compared with the KG (PostgreSQL of Odoo vs Neo4j, no LLM):
                   - new modules: installed in Odoo but not in the KG
                   - changed modules: installed version differs from Module.version in the KG (module upgraded)
                 Decision (the agent picks the update mode from the size of the change):
                   nothing -> "up_to_date" (stop) | only new modules -> "incremental" | a changed module -> "refresh"
  1. Collect     module texts: OCA modules with Collector v1 (manifest, readme, GitHub; --no-llm by default),
                 standard modules with the source-code collector (corecol-v0.1). 0 LLM calls.
  2. Structure   extract_schema.py: --incremental --modules <new>  or  a full run (MERGE) followed by --prune.
  3. Semantics   extract_semantic.py --modules <new and changed> (1 LLM call per module, cached, stops cleanly
                 when the daily quota is used; the next run continues).
  4. Consistency (incremental only) a full structural run right after must create 0 nodes and 0 relationships.
  5. Gate        quality checks without people: structural layer vs source code (check_kg_source, 0 mismatches)
                 and the regression probes (kg_probes; new modules get probes with generate --base).
  6. Report      data/snapshots/kg_autoupdate_<YYYYMMDD_HHMM>.json and logs/autoupdate_<YYYYMMDD_HHMM>/step_*.txt
                 Status: up_to_date | updated | gate_failed (a person reviews: one of the 2 human points) |
                 stopped (quota or error; rerun to continue).

People take part only when the gate fails (and, later, to approve BA feedback before it is shared).
When a new module changes the expected answer of existing probes (for example it extends stock.quant, so the
probe "which modules extend stock.quant" gets one more module), kg_probes writes the changes to
probes_v<N+1>_changes.csv and the gate fails on purpose: a person reads the changes, and if they are expected runs
  python src/pipeline/update_kg.py --gate-only --accept-probe-changes
which writes the next probe set probes_v<N+1>.jsonl (the base of later runs) and runs it.

Usage (in ~/agentic-graphrag, venv active, Docker services up):
  python src/pipeline/update_kg.py --dry-run          # detect and print the plan, change nothing
  python src/pipeline/update_kg.py                    # run the chain
  # schedule (WSL: start cron with `sudo service cron start`):
  # */30 * * * * cd ~/agentic-graphrag && .venv/bin/python src/pipeline/update_kg.py >> logs/autoupdate_cron.txt 2>&1
"""
import argparse
import json
import subprocess
import sys
import time
from datetime import date, datetime
from pathlib import Path

VERSION = "autoupdate-v0.2"   # v0.2 (14/12): versioned probe sets, --gate-only, --accept-probe-changes
ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
LOCK = ROOT / "data" / ".autoupdate.lock"

SQL_INSTALLED_VERSIONS = """
SELECT m.name, m.latest_version AS version,
       COALESCE(m.author, '') ILIKE '%Odoo Community Association%' AS is_oca
FROM ir_module_module m WHERE m.state = 'installed'
"""


# ---------------------------------------------------------------- 0. detection and decision
def read_state():
    """Installed modules (PostgreSQL) and modules in the KG (Neo4j). Uses the Extractor's connection settings."""
    sys.path.insert(0, str(ROOT / "src" / "extractor"))
    import psycopg2
    import psycopg2.extras
    from neo4j import GraphDatabase
    import extract_schema as xs
    xs.require_secrets()
    with psycopg2.connect(**xs.PG) as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute(SQL_INSTALLED_VERSIONS)
        installed = {r["name"]: {"version": r["version"], "is_oca": bool(r["is_oca"])} for r in cur.fetchall()}
    with GraphDatabase.driver(xs.NEO4J_URI, auth=xs.NEO4J_AUTH) as driver:
        rows = xs.run(driver, "MATCH (m:Module) RETURN m.name AS name, m.version AS version")
        in_kg = {r["name"]: r["version"] for r in rows}
    return installed, in_kg


def decide(installed: dict, in_kg: dict) -> dict:
    """Pure function: what to update and how."""
    new = sorted(m for m in installed if m not in in_kg)
    changed = sorted(m for m in installed if m in in_kg and (installed[m]["version"] or "") != (in_kg[m] or ""))
    removed = sorted(m for m in in_kg if m not in installed)
    mode = "up_to_date" if not (new or changed) else ("refresh" if changed else "incremental")
    kinds = {m: ("oca" if installed[m]["is_oca"] else "odoo") for m in new + changed}
    return {"mode": mode, "new": new, "changed": changed, "removed_not_handled": removed, "kinds": kinds}


# ---------------------------------------------------------------- commands of each step
def source_roots(args):
    odoo = Path(args.odoo_src).expanduser()
    roots = [odoo / "addons" if (odoo / "addons").is_dir() else odoo]
    oca = ROOT / args.oca_dir
    roots += sorted(p for p in oca.iterdir() if p.is_dir() and not p.name.startswith(".")) if oca.is_dir() else []
    return [str(r) for r in roots]


def odoo_version(args):
    f = Path(args.odoo_src).expanduser() / "VERSION"
    return f.read_text(encoding="utf-8").strip() if f.is_file() else ""


def plan_commands(plan: dict, args, stamp: str) -> list:
    """List of (step, description, argv). Pure, so it can be tested offline."""
    steps = []
    if plan["mode"] == "up_to_date":
        return steps
    if plan["mode"] == "gate_only":
        return gate_commands(plan, args, stamp)
    return build_steps(plan, args, stamp, steps)


def build_steps(plan, args, stamp, steps):
    todo = plan["new"] + plan["changed"]
    oca = [m for m in todo if plan["kinds"][m] == "oca"]
    odoo = [m for m in todo if plan["kinds"][m] == "odoo"]
    if oca:
        cmd = [PY, "src/collector/collect_modules_v1.py", "--oca-dir", args.oca_dir, "--out-dir", "data/collected_v1",
               "--modules", *oca]
        steps.append(("1_collect_oca", "Collector v1 for OCA modules", cmd + ([] if args.collector_llm else ["--no-llm"])))
    if odoo:
        steps.append(("1_collect_odoo", "source-code collector for standard modules",
                      [PY, "src/collector/collect_core_modules.py", "--odoo-src", args.odoo_src, "--modules", *odoo]))
    if plan["mode"] == "incremental":
        steps.append(("2_structure", "structural layer, incremental",
                      [PY, "src/extractor/extract_schema.py", "--incremental", "--modules", *plan["new"]]))
    else:
        steps.append(("2_structure", "structural layer, full run (MERGE)", [PY, "src/extractor/extract_schema.py"]))
        steps.append(("2_prune", "delete edges the current rules would not create",
                      [PY, "src/extractor/extract_schema.py", "--prune"]))
    if not args.no_semantic:
        if oca:
            steps.append(("3_semantic_oca", "semantic layer, OCA modules",
                          [PY, "src/extractor/extract_semantic.py", "--collected-dir", "data/collected_v1",
                           "--cache-dir", "data/semantic", "--modules", *oca, "--tag", f"auto_{stamp}"]))
        if odoo:
            steps.append(("3_semantic_odoo", "semantic layer, standard modules",
                          [PY, "src/extractor/extract_semantic.py", "--collected-dir", "data/collected_core",
                           "--cache-dir", "data/semantic_core", "--modules", *odoo, "--tag", f"auto_{stamp}"]
                          + (["--llm-model", args.core_llm_model] if args.core_llm_model else [])))
    if plan["mode"] == "incremental":
        steps.append(("4_consistency", "full structural run must create nothing", [PY, "src/extractor/extract_schema.py"]))
    return steps + gate_commands(plan, args, stamp)


def gate_commands(plan, args, stamp):
    steps = []
    roots = source_roots(args)
    ver = ["--odoo-version", odoo_version(args)]
    steps.append(("5_gate_source", "structural layer vs source code",
                  [PY, "src/quality/check_kg_source.py", "--src", *roots, *ver, "--tag", f"auto_{stamp}"]))
    base, n = latest_probe_set()
    probes = base
    if plan["new"] or getattr(args, "accept_probe_changes", False):
        probes = f"data/quality/kg_probes/probes_v{n + 1}.jsonl"
        steps.append(("5_gate_probes_generate", "add probes for new modules, check the answers of the others",
                      [PY, "src/quality/kg_probes.py", "generate", "--src", *roots, *ver, "--base", base, "--out", probes]
                      + (["--accept-changes"] if getattr(args, "accept_probe_changes", False) else [])))
    run = [PY, "src/quality/kg_probes.py", "run", "--probes", probes, "--tag", f"auto_{stamp}"]
    prev = latest_probe_run()
    steps.append(("5_gate_probes_run", "regression probes", run + (["--compare-to", prev] if prev else [])))
    return steps


def latest_probe_run():
    runs = sorted(p for p in (ROOT / "data/quality/kg_probes").glob("run_*") if (p / "summary.json").exists())
    return str(runs[-1].relative_to(ROOT)) if runs else None


def latest_probe_set():
    """Highest probes_v<N>.jsonl that has its meta file (a complete, accepted set)."""
    best = (1, "data/quality/kg_probes/probes_v1.jsonl")
    for p in (ROOT / "data/quality/kg_probes").glob("probes_v*.jsonl"):
        num = p.stem[len("probes_v"):]
        if num.isdigit() and p.with_suffix(".meta.json").exists() and int(num) > best[0]:
            best = (int(num), str(p.relative_to(ROOT)))
    return best[1], best[0]


# ---------------------------------------------------------------- execution
def run_step(name, argv, log_dir: Path):
    t0 = time.perf_counter()
    log = log_dir / f"step_{name}.txt"
    with open(log, "w", encoding="utf-8") as fh:
        fh.write("$ " + " ".join(argv) + "\n\n")
        fh.flush()
        p = subprocess.run(argv, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, text=True)
    text = log.read_text(encoding="utf-8", errors="replace")
    return {"step": name, "exit_code": p.returncode, "seconds": round(time.perf_counter() - t0, 1),
            "log": str(log.relative_to(ROOT)), "quota_stop": "STOPPED: daily Gemini quota" in text}


def check_outcome(name, res, stamp, today):
    """Reads the reports the scripts write and turns them into pass or fail."""
    if name == "4_consistency":
        rep = json.loads((ROOT / f"data/snapshots/kg_update_{today}_full.json").read_text(encoding="utf-8"))
        tot = rep["created_total"]
        res["created_total"] = tot
        res["fingerprint_after"] = rep["fingerprint_after"]["sha256"][:12]
        res["ok"] = res["exit_code"] == 0 and tot["nodes"] == 0 and tot["relationships"] == 0
    elif name == "5_gate_source":
        rep = json.loads((ROOT / f"data/quality/kg_source_{today}_auto_{stamp}/summary.json").read_text(encoding="utf-8"))
        res["mismatches"] = sum(rep["mismatch_counts"].values()) if rep["mismatch_counts"] else 0
        res["modules_missing_in_source"] = rep["modules_missing_in_source"]
        res["ok"] = res["exit_code"] == 0 and res["mismatches"] == 0 and not rep["modules_missing_in_source"]
    else:
        res["ok"] = res["exit_code"] == 0
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Automatic KG update chain (G4)")
    ap.add_argument("--dry-run", action="store_true", help="detect and print the plan; change nothing")
    ap.add_argument("--odoo-src", default="~/odoo_src", help="Odoo 18 source copied from the container")
    ap.add_argument("--oca-dir", default="oca")
    ap.add_argument("--no-semantic", action="store_true", help="structural layer and gate only (0 LLM calls)")
    ap.add_argument("--collector-llm", action="store_true", help="let Collector v1 call the LLM to select issues")
    ap.add_argument("--core-llm-model", default="", help="Gemini model for standard modules (D42: gemini-3.7-flash)")
    ap.add_argument("--modules", nargs="*", help="treat these installed modules as new (for a demo or a re-run)")
    ap.add_argument("--gate-only", action="store_true", help="run only the quality gate on the current KG")
    ap.add_argument("--accept-probe-changes", action="store_true",
                    help="after a person reviewed probes_v<N+1>_changes.csv: accept the changed answers and write "
                         "the next probe set")
    args = ap.parse_args(argv)

    now = datetime.now()
    stamp, today = f"{now:%Y%m%d_%H%M}", f"{date.today():%Y%m%d}"
    if LOCK.exists() and time.time() - LOCK.stat().st_mtime < 6 * 3600:
        print(f"Another update seems to be running ({LOCK}); stop.")
        return 3
    installed, in_kg = read_state()
    if args.modules:
        missing = sorted(set(args.modules) - set(installed))
        if missing:
            raise SystemExit(f"Not installed in Odoo: {missing}")
        in_kg = {k: v for k, v in in_kg.items() if k not in args.modules}
    plan = decide(installed, in_kg)
    if args.gate_only:
        plan = {**plan, "mode": "gate_only", "detected_mode": plan["mode"]}
    steps = plan_commands(plan, args, stamp)
    print(f"{VERSION}: {len(installed)} modules installed, {len(in_kg)} in the KG -> mode {plan['mode']}")
    print(f"  new: {plan['new'] or '-'}; changed: {plan['changed'] or '-'}; removed (not handled): "
          f"{plan['removed_not_handled'] or '-'}")
    for name, desc, cmd in steps:
        print(f"  {name:24s} {desc}")
    report = {"version": VERSION, "started": now.isoformat(timespec="seconds"), "trigger": "manual or schedule",
              "plan": plan, "dry_run": args.dry_run, "steps": [], "status": None}
    if args.dry_run or plan["mode"] == "up_to_date":
        report["status"] = "up_to_date" if plan["mode"] == "up_to_date" else "dry_run"
        print(f"Status: {report['status']}")
        return 0

    log_dir = ROOT / "logs" / f"autoupdate_{stamp}"
    log_dir.mkdir(parents=True, exist_ok=True)
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(stamp, encoding="utf-8")
    try:
        status = "updated"
        for name, desc, cmd in steps:
            if name == "5_gate_probes_run" and any(r["step"] == "5_gate_probes_generate" and not r["ok"]
                                                   for r in report["steps"]):
                report["steps"].append({"step": name, "skipped": "the probe set was not written", "ok": False})
                print(f"-> {name}: skipped (the probe set was not written)")
                continue
            print(f"-> {name}: {desc} ...", flush=True)
            res = check_outcome(name, run_step(name, cmd, log_dir), stamp, today)
            report["steps"].append(res)
            print(f"   exit {res['exit_code']}, {res['seconds']} s, {'ok' if res['ok'] else 'NOT OK'}"
                  + (" (daily LLM quota used; rerun later to continue)" if res["quota_stop"] else ""))
            if not res["ok"]:
                status = "stopped" if (res["quota_stop"] or not name.startswith("5_")) else "gate_failed"
                if not name.startswith("5_"):
                    break
        report["status"] = status
    finally:
        LOCK.unlink(missing_ok=True)
    report["finished"] = datetime.now().isoformat(timespec="seconds")
    out = ROOT / "data" / "snapshots" / f"kg_autoupdate_{stamp}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Status: {report['status']}. Report: {out.relative_to(ROOT)}; logs: {log_dir.relative_to(ROOT)}/")
    if report["status"] == "gate_failed":
        print("The quality gate failed: a person must review the update before the KG is used.")
        changes = sorted((ROOT / "data/quality/kg_probes").glob("probes_v*_changes.csv"))
        if changes:
            print(f"  Probe answers changed: {changes[-1].relative_to(ROOT)}. If they are expected, run:\n"
                  "  python src/pipeline/update_kg.py --gate-only --accept-probe-changes")
    return {"updated": 0, "gate_failed": 2}.get(report["status"], 1)


if __name__ == "__main__":
    sys.exit(main())
