"""
Offline test of the BA feedback loop (fb-v0.1), the two candidate pools and the fit-gap prompt (pipe-v0.2,
ver-v0.2). No Neo4j, no PostgreSQL, no Ollama, no Gemini: the module rows of the Odoo database are read from the
snapshot, embeddings are a hashed bag of words, both LLMs are scripted. The answers printed here only check the
plumbing; they are NOT results for the report.

    python tests/test_g2_feedback_offline.py

Checks:
  1. feedback store: scope rule (project items only in their project, shared only when approved, refused never),
     promotion keeps a history, the simulated BA confirms right answers and rejects wrong ones
  2. candidate pools: single = top C (pipe-v0.1); split = best k OCA + best k standard, ranking order
  3. default options give the Internship 1 prompt and cache file names (no feedback, no fit-gap text)
  4. --pools split --verifier-prompt v0.2: 2 + 2 candidates, fit-gap prompt, one cache file per prompt;
     a rerun makes 0 calls
  5. feedback of another project is invisible: same prompts, 0 new calls (cache shared with the run without
     feedback)
  6. shared approved feedback: dossier lists it, prompt version +fb-v0.1, confirmed models are listed,
     a very similar confirmed requirement adds its module as a candidate; refused items never appear
"""
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for sub in ("src/verifier", "src/mapping", "src/baselines", "src/extractor", "src/evaluation", "src/collector",
            "src/feedback"):
    sys.path.insert(0, str(ROOT / sub))
os.chdir(ROOT)
import b1_vector_rag  # noqa: E402
import feedback_store as fbs  # noqa: E402
import run_pipeline as rp  # noqa: E402
from graph_view import GraphView  # noqa: E402

SNAP = "data/snapshots/schema_20261130.json"
SEM = "data/semantic,data/semantic_core"
FAILS = []


def check(cond, msg):
    print(("OK   " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def fake_rows(pg=None):
    snap = json.loads(Path(SNAP).read_text(encoding="utf-8"))
    rows = [{"name": m["name"], "label": m["label"], "summary": m.get("summary") or "", "description": ""}
            for m in snap["modules"]]
    return rows, []


b1_vector_rag.read_odoo_rows = fake_rows       # no PostgreSQL in this test

G = GraphView.from_snapshot(SNAP, SEM)
LABELS = sorted(((x, G.models[x]["label"].lower()) for x in G.models), key=lambda t: -len(t[1]))


def fake_embed(texts):
    out = []
    for t in texts:
        v = np.zeros(512)
        for w in re.findall(r"[a-z]+", t.lower()):
            w = w[:-1] if w.endswith("s") and len(w) > 3 else w
            v[int(hashlib.md5(w.encode()).hexdigest()[:6], 16) % 512] += 1
        out.append(v if v.any() else np.ones(512))
    return out


def fake_llm(prompt):
    text = prompt.split("<<<")[1].split(">>>")[0].strip()
    low = text.lower()
    objs = [{"mention": lab, "odoo_model": x} for x, lab in LABELS
            if len(lab) > 4 and re.search(rf"\b{re.escape(lab)}\b", low)]
    words = re.findall(r"[a-z]{5,}", low)[:6]
    return {"normalized_en": text, "low_level_keywords": words, "high_level_keywords": words[:2], "objects": objs[:5]}


PROMPTS = []


def fake_verifier(prompt):
    PROMPTS.append(prompt)
    blocks = re.split(r"\n### Candidate \d+: ", prompt.split("\nAnswer:")[0])[1:]
    names = [b.split(" ", 1)[0] for b in blocks]
    # prefer a module added from BA feedback, then one confirmed by BA feedback, otherwise the first candidate
    best = next((n for n, b in zip(names, blocks) if "added from BA feedback" in b.split("\n", 1)[0]),
                next((n for n, b in zip(names, blocks) if "- confirmed for" in b), names[0]))
    block = blocks[names.index(best)]
    models = re.findall(r"^- ([a-z0-9_.]+) \(", block, flags=re.M)
    return {"candidates": [{"module": n, "fit": "yes" if n == best else "no", "reason": "fake"} for n in names],
            "chosen_module": best, "verdict": "supported", "models": models[:2], "missing": [],
            "evidence": [best], "reason": "fake"}


tmp = Path(tempfile.mkdtemp())


def run(extra, tag, split="dev"):
    PROMPTS.clear()
    args = rp.build_parser().parse_args(["--lang", "en", "--split", split, "--source", "snapshot", "--snapshot", SNAP,
                                         "--semantic-dir", SEM, "--params", "data/mapping/params_final_en.json",
                                         "--out-root", str(tmp / "runs"), "--llm-cache", str(tmp / "llm"),
                                         "--cache-dir", str(tmp / "cache"), "--max-llm-calls", "80",
                                         "--verifier-cache", str(tmp / "ver"), "--prompt-dir", str(tmp / "prompts"),
                                         "--oca-dir", str(tmp / "no_oca"), "--no-new-collect", "--out-tag", tag,
                                         *extra])
    out = rp.run(args, fake_embed, fake_llm, fake_verifier, None)
    return out, list(PROMPTS), args


print("\n=== 1. feedback store ===")
a = fbs.make_item("Block deliveries without stock", "en", "stock_no_negative", "confirm", "acme", "minh",
                  ["stock.quant"])
b = fbs.make_item("Reopen cancelled transfers", "en", "stock_picking_back2draft", "confirm", "beta", "lan")
c = fbs.make_item("Something", "en", "stock", "reject", "acme", "minh")
items = [a, b, c]
check([i["id"] for i in fbs.visible(items, "acme")] == [a["id"], c["id"]] and not fbs.visible(items, ""),
      "project items are visible only to their own project (pending included)")
fbs.promote(items, {b["id"]}, "reviewer1")
check(b["scope"] == "shared" and b["status"] == "approved" and b["history"][0]["from"] == "project/pending"
      and b["history"][0]["by"] == "reviewer1", "promotion: project/pending -> shared/approved, history kept")
check(fbs.is_visible(b, "acme") and fbs.is_visible(b, "other"), "approved shared item visible to every project")
fbs.promote(items, {c["id"]}, "reviewer1", "rejected")
check(not fbs.is_visible(c, "acme"), "refused item visible to nobody, not even its project")
shared_pending = {**a, "scope": "shared", "status": "pending"}
check(not fbs.is_visible(shared_pending, "acme"), "a shared item needs approval")
try:
    fbs.promote(items, "all", "")
    check(False, "promotion without reviewer must fail")
except ValueError:
    check(True, "promotion without a reviewer is refused")
p = tmp / "fb_store.jsonl"
fbs.save(p, items)
check(fbs.load(p) == items, "JSONL round trip")
# simulated BA
fake_pred = {"date": "20261215", "lang": "en", "items": [
    {"id": "Q08", "modules": ["stock_no_negative"], "models": ["stock.quant", "res.partner"]},
    {"id": "Q11", "modules": ["stock"], "models": ["stock.lot"]},
    {"id": "Q01", "modules": ["stock_no_negative"], "models": ["stock.quant"]}]}
(tmp / "pred.json").write_text(json.dumps(fake_pred))
sim = fbs.simulate(tmp / "pred.json", "data/eval/requirements_v0.csv", "dev", "dev-sim")
d = [(i["qid"], i["decision"], i["module"]) for i in sim]
check(d == [("Q08", "confirm", "stock_no_negative"), ("Q11", "reject", "stock"),
            ("Q11", "confirm", "stock_picking_auto_create_lot")],
      f"simulated BA on the dev split only: {d}")
check(sim[0]["models_wrong"] == ["res.partner"] and "stock.quant" in sim[0]["models_ok"]
      and all(i["scope"] == "project" and i["status"] == "pending" for i in sim),
      "simulated items: gold models as models_ok, wrong models recorded, project scope, pending")

print("\n=== 2. candidate pools ===")
ranking = ["stock", "stock_no_negative", "sale_stock", "account", "stock_move_location", "stock_request"]
args1 = rp.build_parser().parse_args([])
check(rp.pick_candidates(ranking, set(), G, args1) == ranking[:3], "single pool: top 3 (pipe-v0.1)")
args2 = rp.build_parser().parse_args(["--pools", "split"])
check(rp.pick_candidates(ranking, set(), G, args2) == ["stock", "stock_no_negative", "sale_stock",
                                                        "stock_move_location"],
      "split: 2 standard + 2 OCA in ranking order")
check(rp.pick_candidates(ranking, {"stock", "stock_no_negative"}, G, args2) ==
      ["sale_stock", "account", "stock_move_location", "stock_request"], "split after a rejection: next per pool")

print("\n=== 3. defaults = Internship 1 prompt ===")
(out_p, _, items0, _, calls0), prompts0, _ = run([], "default")
check(calls0["verifier"] == 4 and all(len(x["verification"]["rounds"][0]["candidates"]) == 3 for x in items0),
      f"default: 3 candidates, {calls0['verifier']} calls on 4 dev requirements")
check(not any("fit-gap" in x or "BA feedback" in x for x in prompts0), "default prompt has no fit-gap or feedback text")
names0 = sorted(f.name for f in (tmp / "ver").glob("**/*.json"))
check(names0 == ["en_Q08_round1.json", "en_Q11_round1.json", "en_Q13_round1.json", "en_Q16_round1.json"],
      f"default cache file names unchanged: {names0}")
meta = json.loads((out_p / "predictions.json").read_text())
check(meta["verifier_prompt"] == "ver-v0.1" and meta["pipeline_version"] == "pipe-v0.2"
      and out_p.name.endswith("_default"), "metadata: prompt ver-v0.1, pipe-v0.2, run folder with tag")

print("\n=== 4. two pools + fit-gap prompt ===")
base = ["--pools", "split", "--verifier-prompt", "v0.2"]
(out_s, _, items_s, _, calls_s), prompts_s, _ = run(base, "split", split="all")
n_oca = [sum(G.modules[m]["source"] == "oca" for m in x["verification"]["rounds"][0]["candidates"]) for x in items_s]
n_all = [len(x["verification"]["rounds"][0]["candidates"]) for x in items_s]
check(set(n_oca) == {2} and set(n_all) == {4}, f"split: 4 candidates, 2 of them OCA, for all {len(items_s)} requirements")
check(all("fit-gap analysis" in x and "BA feedback" not in x for x in prompts_s), "v0.2 prompt: fit-gap rule, no feedback")
check(calls_s["verifier"] == 20 and all(r["prompt_version"] == "ver-v0.2" for x in items_s
                                        for r in x["verification"]["rounds"]), "20 calls, prompt version ver-v0.2")
check(all(re.search(r"_round1_[0-9a-f]{8}\.json$", f.name) for f in (tmp / "ver").glob("**/*.json")
          if f.name not in names0), "v0.2 cache files carry the prompt hash")
(_, _, items_s2, _, calls_s2), _, _ = run(base, "split_rerun", split="all")
check(calls_s2["verifier"] == 0 and [x["modules"] for x in items_s2] == [x["modules"] for x in items_s],
      "rerun: 0 calls, same answers")

print("\n=== 5. feedback of another project ===")
reqs = {r["id"]: r for r in __import__("csv").DictReader(open("data/eval/requirements_v0.csv", encoding="utf-8-sig"))}
pred_dev = {"date": "20261215", "lang": "en",
            "items": [{"id": x["id"], "modules": x["modules"], "models": x["models"]} for x in items_s
                      if reqs[x["id"]]["split"] == "dev"]}
(tmp / "pred_dev.json").write_text(json.dumps(pred_dev))
fb_items = fbs.simulate(tmp / "pred_dev.json", "data/eval/requirements_v0.csv", "dev", "dev-sim")
fb_file = tmp / "fb_dev.jsonl"
fbs.save(fb_file, fb_items)
(_, _, items_c1, _, calls_c1), prompts_c1, _ = run(base + ["--feedback", str(fb_file), "--project", "test-sim"],
                                                   "c1", split="test")
check(calls_c1["verifier"] == 0 and not any("BA feedback" in x for x in prompts_c1)
      and all(x["feedback"]["visible"] == 0 for x in items_c1),
      "private feedback of project dev-sim is invisible to project test-sim: same prompts, 0 new calls")

print("\n=== 6. shared approved feedback ===")
fbs.promote(fb_items, "all", "reviewer1")
# one refused item that would otherwise be shown everywhere
bad = fbs.make_item(reqs["Q01"]["requirement_en"], "en", "stock", "confirm", "dev-sim", "x", ["stock.quant"])
fbs.promote([bad], "all", "reviewer1", "rejected")
# one shared item whose requirement is the test requirement Q04 itself: must be injected as a candidate
inj = fbs.make_item(reqs["Q04"]["requirement_en"], "en", "stock_picking_back2draft", "confirm", "dev-sim", "x",
                    ["stock.picking"])
fbs.promote([inj], "all", "reviewer1")
fbs.save(fb_file, fb_items + [bad, inj])
(out_c2, _, items_c2, _, calls_c2), prompts_c2, _ = run(base + ["--feedback", str(fb_file), "--project", "test-sim"],
                                                        "c2", split="test")
q = {x["id"]: x for x in items_c2}
with_fb = [x for x in items_c2 if x["feedback"]["shown"]]
check(len(with_fb) > 0 and all(r["prompt_version"] == "ver-v0.2+fb-v0.1" for x in with_fb
                               for r in x["verification"]["rounds"]),
      f"feedback shown for {len(with_fb)}/{len(items_c2)} test requirements, prompt version ver-v0.2+fb-v0.1")
check(calls_c2["verifier"] == len(with_fb), f"new calls only where the prompt changed: {calls_c2['verifier']}")
check(not any(s["id"] == bad["id"] for x in items_c2 for s in x["feedback"]["shown"]), "refused item never shown")
r4 = q["Q04"]["verification"]["rounds"][0]
check(r4["feedback_injected"] == "stock_picking_back2draft" and "stock_picking_back2draft" in r4["candidates"]
      and len(r4["candidates"]) == 5, f"Q04: module of an identical confirmed requirement added: {r4['candidates']}")
p4 = next(x for x in prompts_c2 if reqs["Q04"]["requirement_en"] in x.split("<<<")[1])
blk = p4.split(": stock_picking_back2draft (")[1].split("\n### Candidate")[0]
check("added from BA feedback" in blk and "- confirmed for" in blk and "similarity 1.00" in blk
      and "right models: stock.picking" in blk and "\n- stock.picking (" in blk,
      "dossier: origin, BA decision with similarity and confirmed models (listed in the Models list)")
check(q["Q04"]["modules"][0] == "stock_picking_back2draft" and r4["invalid_module"] is None,
      "an injected candidate is a valid choice for the Verifier")
meta = json.loads((out_c2 / "predictions.json").read_text())
check(meta["feedback_items_visible"] == len(fb_items) + 1 and meta["project"] == "test-sim"
      and meta["fb_inject_threshold"] == 0.75, "metadata: feedback file, project, visible items, threshold")

print("\n=== 7. evaluation script (0 LLM calls) ===")
import g2_feedback_eval  # noqa: E402
c1_dir = tmp / "runs" / out_c2.name.replace("_c2", "_c1")
rc = g2_feedback_eval.main(["--c0", str(out_s / "predictions.json"), "--c1", str(c1_dir / "predictions.json"),
                            "--c2", str(out_c2 / "predictions.json"), "--split", "test", "--out", str(tmp / "g2eval")])
sm = json.loads((tmp / "g2eval" / "summary.json").read_text())
check(rc == 0 and sm["isolation"]["pass"] and sm["isolation"]["same_answers"] == 16,
      "evaluation: isolation check passes (C1 = C0 on 16 test requirements)")
check(sm["injected"] == {"Q04": ["stock_picking_back2draft"]} and sm["c2_new_verifier_calls"] == 16
      and sum(v["n"] for v in sm["groups"].values()) == 16, "evaluation: injection, new calls, groups")

print("\nALL OK" if not FAILS else f"\n{len(FAILS)} FAILED")
sys.exit(1 if FAILS else 0)
