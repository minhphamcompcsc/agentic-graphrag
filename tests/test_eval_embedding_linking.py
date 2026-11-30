"""Offline test of src/extractor/eval_embedding_linking.py (no database, no Neo4j, no Ollama, no LLM).

    python tests/test_eval_embedding_linking.py
The fake embedding is a hashed bag of words: the numbers check the plumbing, they are not results.
"""
import contextlib
import hashlib
import io
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "extractor"))
import eval_embedding_linking as el  # noqa: E402
from extract_semantic import Catalog  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def fake_embed(texts):
    out = []
    for t in texts:
        v = np.zeros(256)
        for w in re.findall(r"[a-z]+", t.lower()):
            w = w[:-1] if w.endswith("s") and len(w) > 3 else w
            v[int(hashlib.md5(w.encode()).hexdigest()[:6], 16) % 256] += 1
        out.append(v if v.any() else np.ones(256))
    return out


print("1) Linking rules on a small catalog")
cat = Catalog({"stock.picking": "Transfer", "stock.move": "Stock Move", "sale.order": "Sales Order",
               "stock.location": "Location"}, {},
              own={"mod": {"stock.picking", "stock.move"}}, dep={"mod": {"stock.location"}})
ix = el.Index(cat, fake_embed)
check(el.link(ix, "anything", "sale.order", "current", 0.7, None) == ("sale.order", "exact_name", 1.0),
      "current: the LLM guess wins (exact_name)")
check(el.link(ix, "Transfer", "sale.order", "no_llm_all", 0.7, None)[:2] == ("stock.picking", "exact_label"),
      "no_llm: guess ignored, unique label")
m, meth, _ = el.link(ix, "stock moves", None, "emb_all", 0.5, None)
check(m == "stock.move" and meth == "embedding", "embedding over all models")
scope = el.scope_of(cat, "mod")
check(scope == ["stock.location", "stock.move", "stock.picking"], "scope = own + models of the dependencies")
m2, _, _ = el.link(ix, "sales order", None, "emb_scope", -1.0, scope)
check(m2 != "sale.order" and m2 in scope, "scope: a model outside the scope cannot be chosen")
check(el.link(ix, "zzz unrelated", None, "emb_all", 0.99, None)[1] == "new", "below the threshold: new")
check(el.correct(None, "NONE") and not el.correct("x", "NONE") and el.correct("a", "a"), "gold NONE rule")

print("2) Real labelled mentions and query objects (repository data)")
ments = el.read_mentions(el.LINK_FILES)
check(len(ments) == 33 and sum(m["gold"] == "NONE" for m in ments) == 1 and sum(m["ambiguous"] for m in ments) == 4,
      "33 mentions, 1 gold NONE, 4 ambiguous (R-25, R-30)")
check(sum(m["stored_method"] == "exact_name" for m in ments) == 32, "32 stored links via exact_name")
q = el.query_objects_from_cache(ROOT / "data/mapping/llm/gemini-3.6-flash/run1", [f"Q{i:02d}" for i in range(1, 21)])
check(len({o["id"] for o in q}) == 20 and len(q) > 20, f"query objects of the 20 requirements ({len(q)})")

print("3) main() with the fake embedding (temporary cache)")
tmp = Path(tempfile.mkdtemp())
try:
    with contextlib.redirect_stdout(io.StringIO()) as out:
        s = el.main(["--cache-dir", str(tmp / "cache"), "--out-root", str(tmp / "q"), "--tag", "t"], fake_embed)
    d = next((tmp / "q").glob("embedding_linking_*_t"))
    check({p.name for p in d.iterdir()} == {"mentions.csv", "thresholds.csv", "query_objects.csv", "summary.json"}
          and s["llm_calls"] == 0, "4 files, 0 LLM calls")
    cur = s["at_extractor_threshold"]["current"]["all"]
    check(cur["correct"] == 32 and s["stored_links_reproduced"] >= 32,
          f"current pipeline: 32/33 correct (R-25, R-30); stored links reproduced {s['stored_links_reproduced']}/33")
    check(len(json.loads((d / "summary.json").read_text())["best_threshold_on_this_set"]) == 4
          and "query objects" in out.getvalue().lower(), "summary and printout")
    t = (d / "thresholds.csv").read_text().splitlines()
    check(len(t) == 1 + 4 * len(el.THRESHOLDS), "thresholds.csv: 4 variants x 9 thresholds")
finally:
    shutil.rmtree(tmp)
check(chr(0x2014) not in (ROOT / "src/extractor/eval_embedding_linking.py").read_text(), "no em dash in the code")

print("4) Model aliases (v0.2, R-47)")
cat2 = Catalog({"account.move": "Journal Entry", "account.invoice.report": "Invoices Statistics",
                "stock.picking": "Transfer", "sale.order": "Sales Order"}, {}, own={}, dep={})
al = {"account.move": ["Invoices", "Bills", "Credit Notes"], "stock.picking": ["Receipts", "Deliveries", "Transfers"],
      "ghost.model": ["Ghost"]}
ixm = el.Index(cat2, fake_embed, al, "max")
check(len(ixm.texts) == 4 + 6 and "ghost.model" not in ixm.aliases, "max: one text per alias, unknown model ignored")
check(el.link(ixm, "invoices", None, "no_llm_all", 0.7, None)[:2] == ("account.move", "exact_alias"),
      "unique alias: exact_alias (before: embedding to account.invoice.report)")
check(el.link(ixm, "Sales Order", None, "no_llm_all", 0.7, None)[1] == "exact_label", "a label keeps priority")
r0 = el.Index(cat2, fake_embed)
check(ixm.best_text("invoices", "account.move") == "Invoices (account.move)"
      and ixm.sims("invoices")[ixm.pos["account.move"]] > r0.sims("invoices")[r0.pos["account.move"]],
      "embedding: the model score is its best text (here the alias), higher than with the label only")
check(all(ixm.sims(t)[i] >= r0.sims(t)[i] - 1e-12 for t in ("goods receipts", "delivery order", "bills")
          for i in range(len(r0.names))), "max mode never lowers a model score")
ixc = el.Index(cat2, fake_embed, al, "concat")
check(len(ixc.texts) == 4 and ixc.texts[ixc.pos["account.move"]] ==
      "Journal Entry (account.move): Invoices; Bills; Credit Notes" and not ixc.alias_index,
      "concat: one text per model, no exact_alias step")
dup = el.Index(cat2, fake_embed, {"account.move": ["Receipts"], "stock.picking": ["Receipts"]}, "max")
check(dup.alias_hit("receipts") is None, "an alias shared by 2 models is not an exact match")

print("5) main() with --aliases (fake embedding) and backward compatibility")
tmp = Path(tempfile.mkdtemp())
try:
    af = tmp / "aliases.json"
    af.write_text(json.dumps({"models": {"account.move": [{"text": "Invoices", "sources": ["action:x"]}],
                                         "stock.picking": [{"text": "Receipts", "sources": ["menu:y"]}]}}))
    with contextlib.redirect_stdout(io.StringIO()) as out:
        s2 = el.main(["--cache-dir", str(tmp / "cache"), "--out-root", str(tmp / "q"), "--tag", "al",
                      "--aliases", str(af)], fake_embed)
    d2 = next((tmp / "q").glob("embedding_linking_*_al"))
    head = (d2 / "mentions.csv").read_text().splitlines()[0]
    check(s2["aliases"]["alias_texts"] == 2 and s2["aliases"]["mode"] == "max" and s2["llm_calls"] == 0
          and "rank_all_top1_text" in head and "Model aliases (max)" in out.getvalue(),
          "summary and mentions.csv carry the alias information")
    inv = [r for r in el.read_mentions(el.LINK_FILES) if r["mention"] == "invoices"]
    rows = (d2 / "mentions.csv").read_text().splitlines()
    check(len(inv) == 2 and sum(",invoices," in x and "exact_alias" in x for x in rows) == 2,
          "the 2 mentions 'invoices' are linked by exact_alias")
    with contextlib.redirect_stdout(io.StringIO()):
        s3 = el.main(["--cache-dir", str(tmp / "cache"), "--out-root", str(tmp / "q"), "--tag", "noal"], fake_embed)
    d3 = next((tmp / "q").glob("embedding_linking_*_noal"))
    old = None
    try:
        import subprocess
        src = subprocess.run(["git", "-C", str(ROOT), "show", "3d9c7b8:src/extractor/eval_embedding_linking.py"],
                             capture_output=True, text=True, check=True).stdout
        (tmp / "el_v01.py").write_text(src)
        sys.path.insert(0, str(tmp))
        import importlib
        old = importlib.import_module("el_v01")
        old.ROOT = ROOT
        old.read_mentions.__defaults__ = (ROOT,)
    except Exception as e:  # no git history: skip the comparison
        print(f"  skip comparison with v0.1 ({type(e).__name__})")
    if old is not None:
        with contextlib.redirect_stdout(io.StringIO()):
            s1 = old.main(["--cache-dir", str(tmp / "cache"), "--out-root", str(tmp / "q"), "--tag", "v01"],
                          fake_embed)
        d1 = next((tmp / "q").glob("embedding_linking_*_v01"))
        same = all((d1 / f).read_text() == (d3 / f).read_text()
                   for f in ("mentions.csv", "thresholds.csv", "query_objects.csv"))
        drop = ("version", "aliases", "new_embeddings")
        check(same and {k: v for k, v in s1.items() if k not in drop} == {k: v for k, v in s3.items()
                                                                          if k not in drop},
              "without --aliases v0.2 gives exactly the v0.1 outputs (R-46)")
finally:
    shutil.rmtree(tmp)

print()
print("ALL OK" if not FAILS else f"{len(FAILS)} CHECK(S) FAILED")
sys.exit(1 if FAILS else 0)
