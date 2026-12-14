"""Offline test of the G3 evaluation (g3eval-v0.1) and of the multi-folder semantic loading of the Mapping.
No database, no embedding model, no LLM: the Mapping is replaced by a fake that answers from a table.

    python tests/test_g3_core_eval_offline.py
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mapping"))
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
import g3_core_eval as ge  # noqa: E402
from graph_view import GraphView  # noqa: E402
from metrics import load_requirements  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def main():
    print("1. semantic folders")
    snap = "data/snapshots/schema_20261130.json"
    g1 = GraphView.from_snapshot(ROOT / snap, str(ROOT / "data/semantic"))
    g2 = GraphView.from_snapshot(ROOT / snap, f"{ROOT / 'data/semantic'},{ROOT / 'data/semantic_core'}")
    check(g1.stats()["functions"] == 14, "OCA folder: 14 functions (the module added on 14 Dec is not in this snapshot)")
    check(g2.stats()["functions"] == 120, "OCA + standard folders: 14 + 106 = 120 functions")
    check(g1.stats()["models"] == g2.stats()["models"] == 443, "same structural layer")

    print("2. evaluation with a fake Mapping")
    oca = {r["id"]: r for r in load_requirements(ROOT / ge.SETS["oca"], "all")}
    std = {r["id"]: r for r in load_requirements(ROOT / ge.SETS["std"], "all")}
    check(len(oca) == 20 and len(std) == 14, "20 + 14 requirements")
    official = json.loads((ROOT / ge.OFFICIAL["en"]).read_text(encoding="utf-8"))["items"]
    off = {it["id"]: it for it in official}

    def fake_run(args):
        reqs = oca if "requirements_v0" in args.requirements else std
        core = "semantic_core" in args.semantic_dir
        items = []
        for i, r in reqs.items():
            if r["id"].startswith("Q"):
                it = dict(off[i]) if args.lang == "en" else {"modules": [r["main_module"]], "models": r["gold_models"],
                                                            "module_ranking": [r["main_module"]]}
                if core and i == "Q05":          # a standard module pushes one OCA answer out
                    it = {**it, "modules": ["stock"], "module_ranking": ["stock", r["main_module"]], "models": ["stock.picking"]}
            else:
                good = core and i != "S13"       # with core functions the standard module wins, except one
                m = r["main_module"] if good else "stock_request"
                it = {"modules": [m], "module_ranking": [m], "models": r["gold_models"] if good else ["stock.request"]}
            items.append({"id": i, **it})
        return Path("data/runs/fake"), {"items": items, "llm_calls": 0, "new_embeddings": 0,
                                        "graph": {"functions": 120 if core else 14}}

    with tempfile.TemporaryDirectory() as tmp:
        rc = ge.main(["--out", str(Path(tmp) / "g3")], run_fn=fake_run)
        s = json.loads((Path(tmp) / "g3" / "summary.json").read_text(encoding="utf-8"))
    r, c = s["results"], s["comparisons"]
    check(rc == 0 and s["llm_calls"] == 0, "exit 0, 0 LLM calls")
    check(r["std/en/base"]["hit@1"] == 0.0 and abs(r["std/en/core"]["hit@1"] - 13 / 14) < 1e-3,
          "std: Hit@1 0 without, 13/14 with standard functions")
    check(r["std/en/core"]["top1_standard"] == 13, "13 answers are standard modules")
    check(c["oca/en"]["hit1_lost"] == ["Q05"], "oca: the OCA answer pushed out is reported")
    check(s["reproduces_internship1_pnollm"]["en"] == 20, "base variant equal to the Internship 1 run: 20/20")

    print("3. style")
    for f in [ROOT / "src/evaluation/g3_core_eval.py", Path(__file__)]:
        t = f.read_text(encoding="utf-8")
        check(chr(0x2014) not in t and chr(0x2013) not in t, f"no em or en dash in {f.name}")
    print("\nALL OK" if not FAILS else f"\n{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
