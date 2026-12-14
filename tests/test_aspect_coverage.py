"""Offline test of the aspect-level evaluation (aspects-v0.1). No database, no LLM.

    python tests/test_aspect_coverage.py
"""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
import aspect_coverage as ac  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def main():
    print("1. parsing")
    check(ac.module_names("stock_x;Odoo standard (sale_stock)") == {"stock_x", "sale_stock"}, "Odoo standard (x) -> x")
    check(ac.module_names("(context only)") == set(), "(context only) -> no module")

    print("2. rule on a small case")
    closure = ac.dependency_closure({"deps": [{"module": "oca_a", "depends_on": "sale_stock"},
                                              {"module": "sale_stock", "depends_on": "stock"}]})
    req = {"gold_models": ["m.gold"], "accepted_models": ["m.acc"]}
    aspects = [{"aspect_id": "X-A1", "kind": "core", "modules": {"oca_a"}, "models": {"m.one"}},
               {"aspect_id": "X-A2", "kind": "condition", "modules": {"stock"}, "models": set()},
               {"aspect_id": "X-A3", "kind": "scope", "modules": {"other"}, "models": {"m.two"}}]
    s = ac.score(req, aspects, {"modules": ["oca_a"], "models": ["m.one", "m.acc", "m.noise"]}, closure)
    check(s["covered"] == 2 and s["uncovered"] == ["X-A3"], "module via dependency counts; other module does not")
    check(s["core_coverage"] == 1.0, "core coverage")
    check(s["extra_models"] == ["m.noise"] and abs(s["usefulness"] - 2 / 3) < 1e-9,
          "accepted model is useful, unrelated model is extra")
    s0 = ac.score(req, aspects, {}, closure)
    check(s0["covered"] == 0 and s0["usefulness"] == 0.0, "empty answer covers nothing")

    print("3. approved aspects file")
    rows, by_req = ac.load_aspects(ROOT / "data/eval/aspects_v1.csv")
    check(len(rows) == 49 and sum(len(v) for v in by_req.values()) == 47, "49 drafted, 47 approved")
    check(not any(a["aspect_id"] in ("Q08-A3", "Q10-A3") for v in by_req.values() for a in v), "2 rejected aspects left out")
    check(len(by_req) == 20, "every requirement has approved aspects")

    print("4. full run on the committed predictions (0 LLM calls)")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "asp"
        r = subprocess.run([sys.executable, str(ROOT / "src/evaluation/aspect_coverage.py"), "--out", str(out)],
                           capture_output=True, text=True, cwd=ROOT)
        check(r.returncode == 0, "exit code 0")
        summ = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        c = summ["configs"]
        check(summ["llm_calls"] == 0 and summ["aspects_approved"] == 47, "summary header")
        check(c["P"]["covered"] == 41 and c["P-noLLM"]["covered"] == 34 and c["B1"]["covered"] == 7,
              "covered aspects: P 41, P-noLLM 34, B1 7 of 47")
        check(c["P"]["extra_models"] == 2 and c["B1"]["extra_models"] == 69, "extra models: P 2, B1 69")
        per_a = list(csv.DictReader(open(out / "per_aspect.csv", encoding="utf-8")))
        missed = sorted(x["aspect_id"] for x in per_a if x["config"] == "P" and x["covered"] == "0")
        check(missed == ["Q06-A2", "Q06-A3", "Q11-A1", "Q15-A1", "Q15-A2", "Q15-A3"],
              "P misses the aspects of the near-duplicate module pair (Q06, Q15) and Q11-A1")

    print("5. style")
    for p in [ROOT / "src/evaluation/aspect_coverage.py", Path(__file__)]:
        txt = p.read_text(encoding="utf-8")
        check(chr(0x2014) not in txt and chr(0x2013) not in txt, f"no em or en dash in {p.name}")

    print("\nALL OK" if not FAILS else f"\n{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
