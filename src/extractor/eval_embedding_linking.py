"""
Entity linking without the model names guessed by the LLM (open question 7). No LLM call; embeddings from the cache
(data/cache/embeddings_bge-m3.npz, Ollama only for texts not yet embedded).

Why: in the semantic layer every linked mention went through `exact_name` (the LLM wrote the technical model name,
32/33 correct, R-25, R-30), so the embedding step of the iText2KG Matcher was never used and the result depends on
the LLM's knowledge of Odoo. This script measures the linking when the LLM guess is removed.

Main set: the 33 mentions of the semantic layer with a gold model approved by the BA (data/semantic/links_20261123.csv,
links_20261124.csv; gold NONE = no Odoo model, correct when the mention is not linked).
Variants (same rules as extract_semantic.Linker, the Matcher = best cosine strictly above the threshold):
  current      : LLM guess (exact_name) -> unique label (exact_label) -> embedding over all models -> new
  no_llm_all   : unique label -> embedding over all models (443)
  no_llm_scope : unique label -> embedding over the models the module touches or that its dependencies define
                 (the structural layer as anchor, D11)
  emb_all, emb_scope: embedding only (no label step), to measure the embedding alone
For the embedding variants: thresholds 0.50 to 0.90 (the Extractor uses 0.7, unchanged) and top-1/3/5 of the
cosine ranking whatever the threshold.

Secondary set (no gold): the objects the LLM named in the 20 requirements (Mapping cache, run 1, English). The
link without the guess (label, then embedding over all models, Mapping threshold 0.75) is compared with the guess.

Model aliases (v0.2, R-47, direction b of R-46): with --aliases <file from src/extractor/model_aliases.py> the
model text is enriched with the names of the Odoo window actions and menus on the model (account.move: "Invoices",
"Bills"; stock.picking: "Receipts", "Deliveries"):
  --alias-mode max    (default) each alias is embedded as its own text "alias (name)"; the model score is the best
                      cosine over its label text and its alias texts; a mention equal to a unique alias (and to no
                      label) is linked by `exact_alias`, after the label step
  --alias-mode concat one text per model "label (name): alias1; alias2; ..." (no exact_alias step)
Without --aliases the results are those of v0.1 (R-46).

Usage (Minh's machine):  python src/extractor/eval_embedding_linking.py [--tag x] [--aliases f --alias-mode max]
Output: data/quality/embedding_linking_<YYYYMMDD>[_<tag>]/ with mentions.csv, thresholds.csv, query_objects.csv,
summary.json.
"""
import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src" / "baselines"))
from extract_semantic import catalog_from_snapshot, norm  # noqa: E402

VERSION = "embedlink-v0.2"
LINK_FILES = ["data/semantic/links_20261123.csv", "data/semantic/links_20261124.csv"]
THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(9)]
EXTRACTOR_THRESHOLD, MAPPING_THRESHOLD = 0.7, 0.75
VARIANTS = ["current", "no_llm_all", "no_llm_scope", "emb_all", "emb_scope"]


def read_mentions(files, root=ROOT):
    rows = []
    for f in files:
        with (root / f).open(encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                rows.append({"source": Path(f).name, "module": r["module"], "function": r.get("function", ""),
                             "mention": r["mention"], "llm_guess": r.get("llm_guess") or None,
                             "stored_link": r.get("linked_model") or None, "stored_method": r.get("method"),
                             "gold": r["gold_model"].strip(), "ambiguous": bool((r.get("ambiguous") or "").strip())})
    return rows


def read_aliases(path):
    """{model: [alias text]} from the JSON written by src/extractor/model_aliases.py."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {m: [e["text"] for e in v] for m, v in d["models"].items()}


class Index:
    """Model texts "label (name)" as in extract_semantic.Linker, embedded once.
    With aliases (v0.2): mode "max" adds one text "alias (name)" per alias and scores a model by its best text;
    mode "concat" uses one text "label (name): alias1; alias2; ..." per model."""

    def __init__(self, cat, embed, aliases=None, mode="max"):
        self.cat, self.embed, self.mode = cat, embed, mode
        self.aliases = {m: a for m, a in (aliases or {}).items() if m in cat.models and a}
        self.names = sorted(cat.models)
        self.pos = {n: i for i, n in enumerate(self.names)}
        texts, owner = [], []
        for i, n in enumerate(self.names):
            base = f"{cat.models[n]} ({n})"
            if mode == "concat" and n in self.aliases:
                base = f"{base}: {'; '.join(self.aliases[n])}"
            texts.append(base)
            owner.append(i)
        if mode == "max":
            for n in self.names:
                for a in self.aliases.get(n, []):
                    texts.append(f"{a} ({n})")
                    owner.append(self.pos[n])
        self.texts, self.owner = texts, np.asarray(owner)
        self.vecs = np.asarray(embed(texts), dtype=float)
        self.vecs /= np.linalg.norm(self.vecs, axis=1, keepdims=True)
        self.alias_index = {}
        if mode == "max":
            for n, al in self.aliases.items():
                for a in al:
                    hits = self.alias_index.setdefault(norm(a), [])
                    if n not in hits:
                        hits.append(n)
        self._cache = {}

    def _text_sims(self, mention):
        if mention not in self._cache:
            v = np.asarray(self.embed([mention])[0], dtype=float)
            t = self.vecs @ (v / np.linalg.norm(v))
            s = np.full(len(self.names), -np.inf)
            np.maximum.at(s, self.owner, t)
            self._cache[mention] = (s, t)
        return self._cache[mention]

    def sims(self, mention):
        return self._text_sims(mention)[0]

    def best_text(self, mention, model):
        """The text (label or alias) that gives the model its score."""
        t = self._text_sims(mention)[1]
        idx = np.flatnonzero(self.owner == self.pos[model])
        return self.texts[int(idx[np.argmax(t[idx])])]

    def ranking(self, mention, scope=None):
        s = self.sims(mention)
        idx = [self.pos[n] for n in scope if n in self.pos] if scope is not None else range(len(self.names))
        return sorted(((float(s[i]), self.names[i]) for i in idx), key=lambda t: (-t[0], t[1]))

    def label_hit(self, mention):
        hits = self.cat.label_index.get(norm(mention), [])
        return hits[0] if len(hits) == 1 else None

    def alias_hit(self, mention):
        """A unique alias, only when the mention is no model label at all (labels keep priority)."""
        if self.cat.label_index.get(norm(mention)):
            return None
        hits = self.alias_index.get(norm(mention), [])
        return hits[0] if len(hits) == 1 else None


def link(ix, mention, guess, variant, threshold, scope):
    """Returns (model or None, method, score)."""
    if variant == "current" and guess and guess in ix.cat.models:
        return guess, "exact_name", 1.0
    if variant in ("current", "no_llm_all", "no_llm_scope"):
        hit = ix.label_hit(mention)
        if hit:
            return hit, "exact_label", 1.0
        hit = ix.alias_hit(mention)
        if hit:
            return hit, "exact_alias", 1.0
    use_scope = scope if variant in ("no_llm_scope", "emb_scope") else None
    rank = ix.ranking(mention, use_scope)
    if rank and rank[0][0] > threshold:
        return rank[0][1], "embedding", round(rank[0][0], 4)
    return None, "new", round(rank[0][0], 4) if rank else 0.0


def correct(pred, gold):
    return (pred is None) if gold == "NONE" else (pred == gold)


def topk(rank, gold, k):
    return gold != "NONE" and gold in [n for _, n in rank[:k]]


def scope_of(cat, module):
    return sorted(cat.own.get(module, set()) | cat.dep.get(module, set()))


def analyse(cat, embed, mentions, query_objects, aliases=None, mode="max"):
    ix = Index(cat, embed, aliases, mode)
    rows, thr_rows = [], []
    for m in mentions:
        scope = scope_of(cat, m["module"])
        r = {k: m[k] for k in ("source", "module", "mention", "llm_guess", "gold", "ambiguous")}
        r["scope_size"] = len(scope)
        r["gold_in_scope"] = m["gold"] == "NONE" or m["gold"] in scope
        for v in VARIANTS:
            pred, method, score = link(ix, m["mention"], m["llm_guess"], v, EXTRACTOR_THRESHOLD, scope)
            r[f"{v}_model"], r[f"{v}_method"], r[f"{v}_score"] = pred, method, score
            r[f"{v}_correct"] = correct(pred, m["gold"])
        for name, sc in (("all", None), ("scope", scope)):
            rank = ix.ranking(m["mention"], sc)
            r[f"rank_{name}_top3"] = ";".join(f"{n}:{s:.3f}" for s, n in rank[:3])
            if name == "all" and ix.aliases:
                r["rank_all_top1_text"] = ix.best_text(m["mention"], rank[0][1])
                r["rank_all_gold_text"] = ix.best_text(m["mention"], m["gold"]) if m["gold"] in ix.pos else None
            gold_rank = next((i + 1 for i, (_, n) in enumerate(rank) if n == m["gold"]), None)
            r[f"rank_{name}_gold_rank"] = gold_rank
            r[f"rank_{name}_gold_cos"] = round(float(ix.sims(m["mention"])[ix.pos[m["gold"]]]), 4) \
                if m["gold"] in ix.pos else None
        r["stored_link_reproduced"] = (r["current_model"] == m["stored_link"]
                                       and r["current_method"] == m["stored_method"])
        rows.append(r)
    for v in VARIANTS[1:]:
        for t in THRESHOLDS:
            ok = [correct(link(ix, m["mention"], m["llm_guess"], v, t, scope_of(cat, m["module"]))[0], m["gold"])
                  for m in mentions]
            ok_na = [o for o, m in zip(ok, mentions) if not m["ambiguous"]]
            thr_rows.append({"variant": v, "threshold": t, "correct": sum(ok), "n": len(ok),
                             "accuracy": round(sum(ok) / len(ok), 4),
                             "correct_non_ambiguous": sum(ok_na), "n_non_ambiguous": len(ok_na),
                             "accuracy_non_ambiguous": round(sum(ok_na) / len(ok_na), 4) if ok_na else None})
    q_rows = []
    for o in query_objects:
        guess_in_kg = bool(o["guess"]) and o["guess"] in cat.models
        pred, method, score = link(ix, o["mention"], None, "no_llm_all", MAPPING_THRESHOLD, None)
        rank = ix.ranking(o["mention"])
        q_rows.append({"id": o["id"], "mention": o["mention"], "llm_guess": o["guess"], "guess_in_kg": guess_in_kg,
                       "no_llm_model": pred, "no_llm_method": method, "no_llm_score": score,
                       "agrees": guess_in_kg and pred == o["guess"],
                       "guess_rank_all": next((i + 1 for i, (_, n) in enumerate(rank) if n == o["guess"]), None),
                       "top3": ";".join(f"{n}:{s:.3f}" for s, n in rank[:3])})
    return rows, thr_rows, q_rows, ix


def query_objects_from_cache(cache_dir, ids):
    out = []
    for i in ids:
        p = cache_dir / f"en_{i}.json"
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        for o in (d.get("output") or {}).get("objects") or []:
            out.append({"id": i, "mention": o.get("mention", ""), "guess": o.get("odoo_model")})
    return out


def summarise(rows, thr_rows, q_rows):
    def acc(key, sel=lambda r: True):
        rs = [r for r in rows if sel(r)]
        return {"correct": sum(r[key] for r in rs), "n": len(rs),
                "accuracy": round(sum(r[key] for r in rs) / len(rs), 4) if rs else None}
    out = {"n_mentions": len(rows), "n_ambiguous": sum(r["ambiguous"] for r in rows),
           "n_gold_none": sum(r["gold"] == "NONE" for r in rows),
           "gold_in_scope": sum(r["gold_in_scope"] for r in rows),
           "stored_links_reproduced": sum(r["stored_link_reproduced"] for r in rows),
           "at_extractor_threshold": {v: {"all": acc(f"{v}_correct"),
                                          "non_ambiguous": acc(f"{v}_correct", lambda r: not r["ambiguous"]),
                                          "methods": dict(sorted(
                                              {mt: sum(r[f"{v}_method"] == mt for r in rows)
                                               for mt in {r[f"{v}_method"] for r in rows}}.items()))}
                                      for v in VARIANTS},
           "embedding_ranking": {}}
    named = [r for r in rows if r["gold"] != "NONE"]
    for name in ("all", "scope"):
        ranks = [r[f"rank_{name}_gold_rank"] for r in named]
        out["embedding_ranking"][name] = {f"top{k}": sum(1 for x in ranks if x and x <= k) for k in (1, 3, 5)} | {
            "n": len(named), "gold_not_ranked": sum(1 for x in ranks if not x),
            "median_gold_cos": round(float(np.median([r[f"rank_{name}_gold_cos"] for r in named
                                                      if r[f"rank_{name}_gold_cos"] is not None])), 4)}
    best = {}
    for v in VARIANTS[1:]:
        cand = [t for t in thr_rows if t["variant"] == v]
        b = max(cand, key=lambda t: (t["accuracy"], -abs(t["threshold"] - EXTRACTOR_THRESHOLD)))
        best[v] = {"threshold": b["threshold"], "accuracy": b["accuracy"], "correct": b["correct"]}
    out["best_threshold_on_this_set"] = best
    with_guess = [q for q in q_rows if q["guess_in_kg"]]
    out["query_objects"] = {"n": len(q_rows), "guess_in_kg": len(with_guess),
                            "no_llm_agrees_with_guess": sum(q["agrees"] for q in with_guess),
                            "no_llm_unlinked": sum(q["no_llm_model"] is None for q in q_rows),
                            "guess_top1_all": sum(1 for q in with_guess if q["guess_rank_all"] == 1),
                            "guess_top3_all": sum(1 for q in with_guess if q["guess_rank_all"] and
                                                  q["guess_rank_all"] <= 3),
                            "methods": dict(sorted({m: sum(q["no_llm_method"] == m for q in q_rows)
                                                    for m in {q["no_llm_method"] for q in q_rows}}.items()))}
    return out


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(argv=None, embed_fn=None):
    ap = argparse.ArgumentParser(description="Entity linking without the LLM model guesses (open question 7)")
    ap.add_argument("--snapshot", default="data/snapshots/schema_20261130.json")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--mapping-cache", default="data/mapping/llm/gemini-3.6-flash/run1")
    ap.add_argument("--out-root", default="data/quality")
    ap.add_argument("--tag", default="")
    ap.add_argument("--aliases", default=None, help="JSON from src/extractor/model_aliases.py (v0.2, R-47)")
    ap.add_argument("--alias-mode", choices=["max", "concat"], default="max")
    args = ap.parse_args(argv)
    aliases = read_aliases(ROOT / args.aliases) if args.aliases else None
    from b1_vector_rag import CachedEmbedder
    embed = CachedEmbedder(ROOT / args.cache_dir, embed_fn)
    mentions = read_mentions(LINK_FILES)
    cat = catalog_from_snapshot(ROOT / args.snapshot, sorted({m["module"] for m in mentions}))
    ids = [f"Q{i:02d}" for i in range(1, 21)]
    qobj = query_objects_from_cache(ROOT / args.mapping_cache, ids)
    rows, thr_rows, q_rows, ix = analyse(cat, embed, mentions, qobj, aliases, args.alias_mode)
    s = summarise(rows, thr_rows, q_rows)
    s["aliases"] = None if not aliases else {
        "file": args.aliases, "mode": args.alias_mode, "models_with_alias": len(ix.aliases),
        "alias_texts": sum(len(v) for v in ix.aliases.values()), "model_texts_embedded": len(ix.texts),
        "unique_aliases": sum(1 for v in ix.alias_index.values() if len(v) == 1)}
    s.update({"version": VERSION, "date": f"{date.today():%Y%m%d}", "snapshot": args.snapshot,
              "link_files": LINK_FILES, "extractor_threshold": EXTRACTOR_THRESHOLD,
              "mapping_threshold": MAPPING_THRESHOLD, "new_embeddings": embed.new, "llm_calls": 0})
    out = ROOT / args.out_root / (f"embedding_linking_{date.today():%Y%m%d}" + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "mentions.csv", rows)
    write_csv(out / "thresholds.csv", thr_rows)
    write_csv(out / "query_objects.csv", q_rows)
    (out / "summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{VERSION}: {s['n_mentions']} labelled mentions ({s['n_ambiguous']} ambiguous, {s['n_gold_none']} gold NONE), "
          f"{len(qobj)} query objects; new embeddings {embed.new}; LLM calls 0")
    if s["aliases"]:
        a = s["aliases"]
        print(f"Model aliases ({a['mode']}): {a['alias_texts']} alias texts on {a['models_with_alias']} models; "
              f"{a['model_texts_embedded']} model texts embedded")
    print(f"Current pipeline reproduces the stored links: {s['stored_links_reproduced']}/{s['n_mentions']}; "
          f"gold model inside the structural scope: {s['gold_in_scope']}/{s['n_mentions']}")
    for v in VARIANTS:
        a = s["at_extractor_threshold"][v]
        print(f"  {v:<13} threshold {EXTRACTOR_THRESHOLD}: {a['all']['correct']}/{a['all']['n']} "
              f"({a['all']['accuracy']}), non-ambiguous {a['non_ambiguous']['correct']}/{a['non_ambiguous']['n']}; "
              f"methods {a['methods']}")
    for name, e in s["embedding_ranking"].items():
        print(f"  embedding ranking over {name:<5}: gold top-1 {e['top1']}/{e['n']}, top-3 {e['top3']}, "
              f"top-5 {e['top5']}; median cosine of the gold model {e['median_gold_cos']}")
    print(f"  best threshold on this set: {s['best_threshold_on_this_set']}")
    q = s["query_objects"]
    print(f"Query objects: {q['n']} (guess in KG {q['guess_in_kg']}); without the guess: agrees {q['no_llm_agrees_with_guess']}, "
          f"unlinked {q['no_llm_unlinked']}, guess is the top-1 cosine {q['guess_top1_all']}, top-3 {q['guess_top3_all']}; "
          f"methods {q['methods']}")
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"Saved to: {shown}")
    return s


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
