"""Offline test of the automatic KG update chain (autoupdate-v0.1). No database, no Neo4j, no LLM.

    python tests/test_update_kg_offline.py
"""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "pipeline"))
import update_kg as uk  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def args(**kw):
    base = dict(odoo_src="~/odoo_src", oca_dir="oca", no_semantic=False, collector_llm=False, core_llm_model="",
                dry_run=False, modules=None, gate_only=False, accept_probe_changes=False)
    base.update(kw)
    return SimpleNamespace(**base)


def names(steps):
    return [s[0] for s in steps]


def main():
    print("1. decision")
    inst = {"stock": {"version": "18.0.1.1", "is_oca": False},
            "stock_request": {"version": "18.0.1.1.8", "is_oca": True},
            "stock_change_qty_reason": {"version": "18.0.1.0.0", "is_oca": True}}
    kg = {"stock": "18.0.1.1", "stock_request": "18.0.1.1.8"}
    p = uk.decide(inst, kg)
    check(p["mode"] == "incremental" and p["new"] == ["stock_change_qty_reason"] and not p["changed"],
          "a new installed module -> incremental")
    check(uk.decide(inst, {**kg, "stock_change_qty_reason": "18.0.1.0.0"})["mode"] == "up_to_date", "nothing new -> up_to_date")
    p2 = uk.decide(inst, {**kg, "stock_change_qty_reason": "18.0.1.0.0", "stock": "18.0.1.0"})
    check(p2["mode"] == "refresh" and p2["changed"] == ["stock"] and p2["kinds"]["stock"] == "odoo",
          "an upgraded module -> refresh")
    p3 = uk.decide({"stock": inst["stock"]}, {"stock": "18.0.1.1", "old_mod": "1"})
    check(p3["mode"] == "up_to_date" and p3["removed_not_handled"] == ["old_mod"], "uninstalled module is reported, not deleted")

    print("2. commands")
    s = uk.plan_commands(p, args(), "20261214_1200")
    check(names(s) == ["1_collect_oca", "2_structure", "3_semantic_oca", "4_consistency", "5_gate_source",
                       "5_gate_probes_generate", "5_gate_probes_run"], "incremental chain for a new OCA module")
    cmd = dict((n, c) for n, _, c in s)
    check("--no-llm" in cmd["1_collect_oca"], "Collector v1 without LLM by default")
    check(cmd["2_structure"][-3:] == ["--incremental", "--modules", "stock_change_qty_reason"], "incremental structural run")
    check("--dry-run" not in cmd["3_semantic_oca"] and "data/semantic" in cmd["3_semantic_oca"], "semantic writes the KG")
    check("--base" in cmd["5_gate_probes_generate"]
          and any(x.endswith("probes_v2.jsonl") for x in cmd["5_gate_probes_run"])
          and "--accept-changes" not in cmd["5_gate_probes_generate"],
          "new modules get the next probe set (v2, base v1); changed answers are not accepted automatically")
    g = uk.plan_commands({**p, "mode": "gate_only"}, args(accept_probe_changes=True), "x")
    check(names(g) == ["5_gate_source", "5_gate_probes_generate", "5_gate_probes_run"]
          and "--accept-changes" in g[1][2], "--gate-only --accept-probe-changes: gate steps only, changes accepted")
    g2 = uk.plan_commands({**p, "new": [], "mode": "gate_only"}, args(), "x")
    check(names(g2) == ["5_gate_source", "5_gate_probes_run"]
          and any(x.endswith("probes_v1.jsonl") for x in g2[-1][2]), "--gate-only alone: run the latest accepted set")
    s2 = uk.plan_commands(p2, args(core_llm_model="gemini-3.7-flash"), "x")
    check("2_prune" in names(s2) and "4_consistency" not in names(s2) and "1_collect_odoo" in names(s2),
          "refresh: full run + prune, standard module collector")
    check(dict((n, c) for n, _, c in s2)["3_semantic_odoo"][-2:] == ["--llm-model", "gemini-3.7-flash"],
          "model for standard modules passed on (D42)")
    s3 = uk.plan_commands(p, args(no_semantic=True), "x")
    check(not any(n.startswith("3_") for n in names(s3)), "--no-semantic: 0 LLM calls")
    check(uk.plan_commands(uk.decide(inst, {**kg, "stock_change_qty_reason": "18.0.1.0.0"}), args(), "x") == [],
          "up_to_date: no command")

    print("3. outcome of the steps (fake reports)")
    with tempfile.TemporaryDirectory() as tmp:
        real_root = uk.ROOT
        uk.ROOT = Path(tmp)
        try:
            (uk.ROOT / "data/snapshots").mkdir(parents=True)
            rep = {"created_total": {"nodes": 0, "relationships": 0}, "fingerprint_after": {"sha256": "abc" * 10}}
            (uk.ROOT / "data/snapshots/kg_update_20261214_full.json").write_text(json.dumps(rep))
            r = uk.check_outcome("4_consistency", {"exit_code": 0}, "s", "20261214")
            check(r["ok"], "consistency: 0 created -> ok")
            rep["created_total"]["nodes"] = 3
            (uk.ROOT / "data/snapshots/kg_update_20261214_full.json").write_text(json.dumps(rep))
            check(not uk.check_outcome("4_consistency", {"exit_code": 0}, "s", "20261214")["ok"], "consistency: 3 nodes -> not ok")
            d = uk.ROOT / "data/quality/kg_source_20261214_auto_s"
            d.mkdir(parents=True)
            (d / "summary.json").write_text(json.dumps({"mismatch_counts": {}, "modules_missing_in_source": []}))
            check(uk.check_outcome("5_gate_source", {"exit_code": 0}, "s", "20261214")["ok"], "gate: 0 mismatches -> ok")
            (d / "summary.json").write_text(json.dumps({"mismatch_counts": {"EXTENDS:missing": 2},
                                                        "modules_missing_in_source": []}))
            r = uk.check_outcome("5_gate_source", {"exit_code": 0}, "s", "20261214")
            check(not r["ok"] and r["mismatches"] == 2, "gate: mismatches -> not ok")
            log_dir = uk.ROOT / "logs"
            log_dir.mkdir()
            res = uk.run_step("t", [sys.executable, "-c", "print('STOPPED: daily Gemini quota exhausted'); raise SystemExit(1)"], log_dir)
            check(res["exit_code"] == 1 and res["quota_stop"] and (log_dir / "step_t.txt").exists(), "run_step logs and sees a quota stop")
        finally:
            uk.ROOT = real_root

    print("4. dry run with a fake state")
    uk.read_state = lambda: (inst, kg)
    check(uk.main(["--dry-run"]) == 0, "dry run returns 0 and changes nothing")

    print("5. style")
    for f in [ROOT / "src/pipeline/update_kg.py", Path(__file__)]:
        txt = f.read_text(encoding="utf-8")
        check(chr(0x2014) not in txt and chr(0x2013) not in txt, f"no em or en dash in {f.name}")
    print("\nALL OK" if not FAILS else f"\n{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
