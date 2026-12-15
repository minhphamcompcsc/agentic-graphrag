"""
Entity linking by choosing among KG candidates (experiment T3b of week 3, Internship 2; direction a of R-46, R-47,
open question 7).

Today the LLM writes the Odoo model name itself (exact_name): 32/33 mentions of the semantic layer are right, but
without the guess only 11/33 (R-46), and on the unseen module stock_request the LLM guessed stock.picking where the
answer was stock.request. Here the knowledge graph proposes the candidates and the LLM only chooses:
  candidates = top k models by embedding with the Odoo UI aliases (mode max, R-47; k = 3 chosen with the rule of
  HANDOFF 14.1: smallest k with recall >= 90 %), inside the structural scope of the module for the semantic layer
  (models the module touches or its dependencies define, D11), over all 443 models for the objects of a requirement.

Variants (fixed before the run, HANDOFF 14.1):
  current  LLM guess (exact_name) -> unique label -> embedding (as today; stored links / mapping_agent.link_objects)
  ii       no LLM: unique label -> unique alias -> top-1 candidate (no threshold)
  iii      LLM chooses one of the top k candidates or "none" (no guess shown)
  iv       as iii, plus the original LLM guess as an extra candidate when it is a KG model outside the top k
Data (dev, D36): the 33 mentions of the semantic layer with a BA-approved gold model (R-25, R-30), and the 61
objects the LLM named in the 20 requirements (Mapping cache, run 1). The Mapping Agent is then rescored offline with
the new entry models (frozen parameters params_final_en.json, D26, D37, D40; same code as the official runs);
the KG itself is not changed (the INVOLVES edges of the semantic layer stay as they are).

LLM calls: 1 per module of the semantic layer (all its mentions in one prompt, 7 modules) and 1 per requirement
with objects (20), per variant. Answers are cached by prompt (data/linking/llm/<model>/run<r>/), so a prompt shared
by iii and iv (no guess outside the top k) costs one call; a stopped run continues from the cache. No hidden
retries (D27): 1 visible retry on 503, 504 or no structured output, then a clean stop.

Adoption rule (written before the run): adopt iii or iv for Internship 2 only if
  (1) semantic layer: at least 31/33 mentions correct (current 32/33), and
  (2) Mapping P-V on the 20 dev requirements: mean model F1 (lenient) and module Hit@1 not lower than current, and
  (3) the unseen-module group Q17 to Q20 (stock_request): Hit@1 and mean model F1 not lower than current.
If both pass: the higher mean model F1, ties: iii (does not depend on the guess). Otherwise keep the current
linking and report ii, iii, iv as threats to validity (R-46).

Usage (Minh's machine: Neo4j, Odoo database, Ollama bge-m3 for the embedding cache; Gemini after 15:30, D38):
    python src/extractor/choose_linking.py --dry-llm                 # 0 calls: prompts saved, current and ii scored
    python src/extractor/choose_linking.py --max-llm-calls 20        # iii then iv, semantic layer then Mapping
Output: data/quality/kg_choice_linking_<YYYYMMDD>[_<tag>]/ with mentions.csv, objects.csv, questions.csv,
summary.json (and prompts/ with --dry-llm).
"""
import csv
import json
import os
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
for sub in ("src/extractor", "src/mapping", "src/baselines", "src/evaluation"):
    sys.path.insert(0, str(ROOT / sub))
import mapping_agent as ma  # noqa: E402
from analyze import (ERROR_CHARS, LLM_PAUSE, LLM_TIMEOUT, NO_OUTPUT_WAIT, TRANSIENT, TRANSIENT_WAIT,  # noqa: E402
                     Analyzer, DailyQuotaExceeded, NoStructuredOutput, TransientLLMError, no_hidden_retry,
                     save_failures, sha, unwrap)
from eval_embedding_linking import LINK_FILES, Index, read_aliases, read_mentions, scope_of  # noqa: E402
from extract_semantic import catalog_from_snapshot  # noqa: E402
from metrics import load_requirements, score_one  # noqa: E402

VERSION = "choselink-v0.1"
PROMPT_VERSION = "choose-v0.1"
K = 3
ALIASES_SHOWN = 6
LLM_VARIANTS = ["iii", "iv"]
VARIANTS = ["current", "ii"] + LLM_VARIANTS
UNSEEN = ["Q17", "Q18", "Q19", "Q20"]
STORED_PV = ["data/runs/pv_en_20261128_test_run1/predictions.json",
             "data/runs/pv_en_20261126_dev_run1/predictions.json"]


class Choice(BaseModel):
    index: int = Field(description="Number of the object in the list")
    model: Optional[str] = Field(default=None, description="Technical name of the chosen candidate model, "
                                                           "e.g. 'stock.picking', or null if no candidate fits")


class Choices(BaseModel):
    choices: List[Choice] = Field(description="One entry per object, in the order of the list")


PROMPT = """You are an Odoo 18 functional consultant. Link each business object below to the Odoo 18 data model
it refers to. Choose ONLY among the candidate models listed under the object (they come from a knowledge graph of
the installed Odoo database: technical name, label, and the names of the menus and actions that open the model).
Answer null when no candidate fits the object.

Context:
{context}

Objects:
{objects}

Answer with one entry per object: its number and the technical name of the chosen candidate, or null.
"""


# ============ candidates and prompts ============
def candidates(ix, mention, scope, guess, variant, k=K):
    """Candidate model names: top k by embedding (inside scope if given); iv adds the guess when it is a KG model
    outside the top k."""
    names = [n for _, n in ix.ranking(mention, scope)[:k]]
    if variant == "iv" and guess and guess in ix.cat.models and guess not in names:
        names.append(guess)
    return names


def no_llm_link(ix, mention, scope):
    """Variant ii: unique label, unique alias, else the top-1 candidate (no threshold)."""
    hit = ix.label_hit(mention)
    if hit:
        return hit, "exact_label"
    hit = ix.alias_hit(mention)
    if hit:
        return hit, "exact_alias"
    rank = ix.ranking(mention, scope)
    return (rank[0][1], "top1") if rank else (None, "none")


def describe(ix, name):
    al = ix.aliases.get(name, [])[:ALIASES_SHOWN]
    return f"   - {name}: {ix.cat.models[name]}" + (f" (menus and actions: {', '.join(al)})" if al else "")


def build_prompt(ix, context, objects):
    """objects: list of (mention, extra text or '', candidate names)."""
    blocks = []
    for i, (mention, extra, cands) in enumerate(objects, 1):
        blocks.append(f'{i}. "{mention}"{extra}\n' + "\n".join(describe(ix, n) for n in cands))
    return PROMPT.format(context=context, objects="\n".join(blocks))


def parse(raw, objects):
    """Chosen model per object (None for null, invalid or missing) and counts of invalid and missing answers."""
    got = {}
    for c in (raw or {}).get("choices") or []:
        got.setdefault(int(c.get("index", 0)), c.get("model"))
    out, invalid, missing = [], 0, 0
    for i, (_, _, cands) in enumerate(objects, 1):
        if i not in got:
            out.append(None)
            missing += 1
            continue
        m = (got[i] or "").strip()
        if m.lower() in ("", "none", "null"):
            out.append(None)
        elif m in cands:
            out.append(m)
        else:
            out.append(None)
            invalid += 1
    return out, invalid, missing


# ============ LLM with a cache keyed by the prompt ============
def make_llm(backend, model):
    if backend == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        llm = no_hidden_retry(ChatGoogleGenerativeAI(model=model, temperature=0, max_retries=0, timeout=LLM_TIMEOUT))
    elif backend == "ollama":
        from langchain_ollama import ChatOllama
        llm = ChatOllama(model=model, temperature=0)
    else:
        raise ValueError(backend)
    return llm.with_structured_output(Choices, include_raw=True)


class Chooser:
    """choose(key, prompt) -> (answer dict or None, from_cache). backend none: no call, returns (None, True)."""

    def __init__(self, backend="gemini", model=None, run=1, cache_root="data/linking/llm", max_calls=20, llm_fn=None):
        self.backend = backend
        self.model = model or (os.getenv("GEMINI_MODEL", "gemini-3.6-flash") if backend == "gemini" else
                               os.getenv("OLLAMA_MODEL", "qwen2.5:3b") if backend == "ollama" else "none")
        self.dir = Path(cache_root) / self.model.replace(":", "_").replace("/", "_") / f"run{run}"
        self.max_calls, self.calls, self.reused = max_calls, 0, 0
        self._llm, self.llm_fn = None, llm_fn
        self.failures = []

    def _call(self, prompt):
        if self.llm_fn:
            return self.llm_fn(prompt)
        if self._llm is None:
            self._llm = make_llm(self.backend, self.model)
        for attempt in (1, 2):
            try:
                return unwrap(self._llm.invoke(prompt))
            except NoStructuredOutput as e:
                self.failures.append({"attempt": attempt, "error": str(e), **e.detail})
                if attempt == 1:
                    print(f"    {str(e)[:160]}; trying once more in {NO_OUTPUT_WAIT} s")
                    time.sleep(NO_OUTPUT_WAIT)
                    continue
                raise TransientLLMError(f"{e} (twice; raw answers saved)")
            except Exception as e:  # noqa: BLE001
                msg = repr(e)
                if "PerDay" in msg or "per day" in msg:
                    raise DailyQuotaExceeded(msg[:ERROR_CHARS])
                if attempt == 1 and ("429" in msg or "RESOURCE_EXHAUSTED" in msg):
                    print("    per-minute limit, waiting 60 s and trying once more")
                    time.sleep(60)
                    continue
                if any(t in msg for t in TRANSIENT):
                    if attempt == 1:
                        print(f"    model overloaded or timeout ({msg[:80]}...), waiting {TRANSIENT_WAIT} s "
                              f"and trying once more")
                        time.sleep(TRANSIENT_WAIT)
                        continue
                    raise TransientLLMError(msg[:ERROR_CHARS])
                raise

    def choose(self, key, prompt):
        if self.backend == "none":
            return None, True
        path = self.dir / f"{key}_{sha(prompt)}.json"
        if path.exists():
            c = json.loads(path.read_text(encoding="utf-8"))
            if c["prompt_version"] == PROMPT_VERSION:
                self.reused += 1
                return c["output"], True
        if self.calls >= self.max_calls:
            raise DailyQuotaExceeded(f"--max-llm-calls {self.max_calls} reached")
        self.failures = []
        t = time.time()
        try:
            out = self._call(prompt)
        except Exception:
            if self.failures:
                save_failures(self.dir / "errors", key, self.failures, recovered=False)
            raise
        if self.failures:
            save_failures(self.dir / "errors", key, self.failures, recovered=True)
        self.calls += 1
        self.dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "key": key, "backend": self.backend, "llm": self.model, "temperature": 0, "prompt_version": PROMPT_VERSION,
            "version": VERSION, "called_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "seconds": round(time.time() - t, 1), "prompt_sha256": sha(prompt), "prompt": prompt, "output": out},
            ensure_ascii=False, indent=2), encoding="utf-8")
        if not self.llm_fn:
            time.sleep(LLM_PAUSE)
        return out, False


# ============ semantic layer: 33 labelled mentions ============
def function_texts(semantic_dir, module):
    p = Path(semantic_dir) / f"{module}.llm.json"
    if not p.is_file():
        return {}
    d = json.loads(p.read_text(encoding="utf-8"))
    return {f["name"]: f.get("description", "") for f in (d.get("output") or {}).get("functions", [])}


def semantic_part(ix, cat, mentions, chooser, variants, semantic_dir, prompts):
    """Returns per-mention rows (current and ii always; iii, iv when answered) and the stop reason if any."""
    by_mod = {}
    for m in mentions:
        by_mod.setdefault(m["module"], []).append(m)
    rows = {id(m): {"module": m["module"], "function": m["function"], "mention": m["mention"],
                    "llm_guess": m["llm_guess"], "gold": m["gold"], "ambiguous": m["ambiguous"],
                    "current_model": m["stored_link"], "current_method": m["stored_method"]} for m in mentions}
    for m in mentions:
        scope = scope_of(cat, m["module"])
        rows[id(m)]["ii_model"], rows[id(m)]["ii_method"] = no_llm_link(ix, m["mention"], scope)
    for v in variants:
        for mod in sorted(by_mod):
            ms = by_mod[mod]
            scope = scope_of(cat, mod)
            ftxt = function_texts(semantic_dir, mod)
            context = f"Odoo module {mod}. Functions described in its documentation:\n" + "\n".join(
                f"- {f}: {ftxt.get(f, '')}".rstrip(": ") for f in dict.fromkeys(x["function"] for x in ms))
            objs = [(x["mention"], f' (in function "{x["function"]}")',
                     candidates(ix, x["mention"], scope, x["llm_guess"], v)) for x in ms]
            prompt = build_prompt(ix, context, objs)
            if prompts is not None:
                (prompts / f"sem_{mod}_{v}.txt").write_text(prompt, encoding="utf-8")
            try:
                raw, cached = chooser.choose(f"sem_{mod}", prompt)
            except (DailyQuotaExceeded, TransientLLMError) as e:
                return list(rows.values()), f"{type(e).__name__}: {str(e)[:300]}"
            chosen, invalid, missing = parse(raw, objs) if raw is not None else ([None] * len(objs), 0, 0)
            for x, (_, _, cands), c in zip(ms, objs, chosen):
                r = rows[id(x)]
                r[f"{v}_candidates"] = ";".join(cands)
                r[f"{v}_gold_in_candidates"] = x["gold"] == "NONE" or x["gold"] in cands
                if raw is not None:
                    r[f"{v}_model"], r[f"{v}_answered"] = c, True
            if raw is not None and (invalid or missing):
                print(f"  semantic {mod} ({v}): {invalid} invalid, {missing} missing answer(s) -> none")
    return list(rows.values()), None


def is_correct(pred, gold):
    return (pred is None) if gold == "NONE" else (pred == gold)


# ============ Mapping: objects of the 20 requirements, then rescoring ============
def mapping_part(ix, res, reqs, analyses, p, chooser, variants, prompts, lang="en"):
    """Returns object rows, question rows and the stop reason. Objects are linked per variant, then the frozen
    Mapping decision is recomputed with these entry models (features with the links injected)."""
    obj_rows, links = [], {v: {} for v in VARIANTS}
    stopped = None
    for i, r in sorted(reqs.items()):
        objs = analyses[i].get("objects") or []
        links["current"][i] = ma.link_objects(res, objs, p.link_threshold)
        links["ii"][i] = [{"mention": o.get("mention", ""), "model": no_llm_link(ix, o.get("mention", ""), None)[0],
                           "method": "t3b_ii"} for o in objs]
        for k, o in enumerate(objs):
            obj_rows.append({"id": i, "mention": o.get("mention", ""), "llm_guess": o.get("odoo_model"),
                             "current_model": links["current"][i][k]["model"],
                             "current_method": links["current"][i][k]["method"],
                             "ii_model": links["ii"][i][k]["model"]})
    for v in variants:
        for i, r in sorted(reqs.items()):
            objs = analyses[i].get("objects") or []
            if not objs:
                links[v][i] = []
                continue
            text, restated = r[f"requirement_{lang}"], analyses[i].get("normalized_en", "")
            context = f"Requirement: {text}" + (f"\nRestated: {restated}" if restated and restated != text else "")
            items = [(o.get("mention", ""), "", candidates(ix, o.get("mention", ""), None, o.get("odoo_model"), v))
                     for o in objs]
            prompt = build_prompt(ix, context, items)
            if prompts is not None:
                (prompts / f"map_{lang}_{i}_{v}.txt").write_text(prompt, encoding="utf-8")
            try:
                raw, _ = chooser.choose(f"map_{lang}_{i}", prompt)
            except (DailyQuotaExceeded, TransientLLMError) as e:
                stopped = f"{type(e).__name__}: {str(e)[:300]}"
                break
            if raw is None:
                continue
            chosen, invalid, missing = parse(raw, items)
            if invalid or missing:
                print(f"  mapping {i} ({v}): {invalid} invalid, {missing} missing answer(s) -> none")
            links[v][i] = [{"mention": o.get("mention", ""), "model": c, "method": f"t3b_{v}"}
                           for o, c in zip(objs, chosen)]
            for k, (o, it, c) in enumerate(zip(objs, items, chosen)):
                row = next(x for x in obj_rows if x["id"] == i and x["mention"] == o.get("mention", "")
                           and f"{v}_model" not in x)
                row[f"{v}_candidates"], row[f"{v}_model"] = ";".join(it[2]), c
        if stopped:
            break
    q_rows = []
    original = ma.link_objects
    try:
        for i, r in sorted(reqs.items()):
            row = {"id": i, "split": r["split"], "main_module": r["main_module"]}
            for v in VARIANTS:
                if i not in links[v]:
                    continue
                ma.link_objects = lambda res_, objects, threshold, _l=links[v][i]: _l  # noqa: E731
                feat = ma.features(res, r[f"requirement_{lang}"], analyses[i], p)
                dec = ma.decide(feat, p, res.g)
                s = score_one(r, dec)
                row.update({f"{v}_module": dec["modules"][0], f"{v}_hit1": s["hit@1"],
                            f"{v}_f1": round(s["model_f1"], 4), f"{v}_f1_strict": round(s["model_f1_strict"], 4),
                            f"{v}_models": ";".join(dec["models"]),
                            f"{v}_entry": ";".join(sorted({x["model"] for x in links[v][i] if x["model"]}))})
            q_rows.append(row)
    finally:
        ma.link_objects = original
    return obj_rows, q_rows, stopped


# ============ summary and adoption rule ============
def summarise(m_rows, q_rows, obj_rows, variants):
    s = {"semantic": {}, "mapping": {}, "objects": {}}
    for v in VARIANTS:
        done = [r for r in m_rows if f"{v}_model" in r]
        if len(done) == len(m_rows) and m_rows:
            ok = [is_correct(r[f"{v}_model"], r["gold"]) for r in m_rows]
            s["semantic"][v] = {"correct": sum(ok), "n": len(ok),
                                "non_ambiguous": sum(o for o, r in zip(ok, m_rows) if not r["ambiguous"]),
                                "n_non_ambiguous": sum(not r["ambiguous"] for r in m_rows)}
            if v in LLM_VARIANTS:
                s["semantic"][v]["gold_in_candidates"] = sum(bool(r.get(f"{v}_gold_in_candidates")) for r in m_rows)
        q_done = [r for r in q_rows if f"{v}_hit1" in r]
        if q_rows and len(q_done) == len(q_rows):
            un = [r for r in q_rows if r["id"] in UNSEEN]
            s["mapping"][v] = {"n": len(q_rows), "hit@1": sum(r[f"{v}_hit1"] for r in q_rows),
                               "model_f1": round(sum(r[f"{v}_f1"] for r in q_rows) / len(q_rows), 4),
                               "model_f1_strict": round(sum(r[f"{v}_f1_strict"] for r in q_rows) / len(q_rows), 4),
                               "unseen_hit@1": sum(r[f"{v}_hit1"] for r in un),
                               "unseen_model_f1": round(sum(r[f"{v}_f1"] for r in un) / len(un), 4) if un else None}
        o_done = [r for r in obj_rows if f"{v}_model" in r]
        if obj_rows and len(o_done) == len(obj_rows):
            with_guess = [r for r in obj_rows if r["llm_guess"]]
            s["objects"][v] = {"n": len(obj_rows), "linked": sum(r[f"{v}_model"] is not None for r in obj_rows),
                               "equal_to_guess": sum(r[f"{v}_model"] == r["llm_guess"] for r in with_guess),
                               "n_with_guess": len(with_guess)}
    cur_sem, cur_map = s["semantic"].get("current"), s["mapping"].get("current")
    rule = {}
    for v in variants:
        sem, mp = s["semantic"].get(v), s["mapping"].get(v)
        if not (sem and mp and cur_map):
            rule[v] = {"complete": False}
            continue
        checks = {"semantic_at_least_31": sem["correct"] >= 31,
                  "mapping_f1_not_lower": mp["model_f1"] >= cur_map["model_f1"] - 1e-9,
                  "mapping_hit1_not_lower": mp["hit@1"] >= cur_map["hit@1"],
                  "unseen_not_worse": (mp["unseen_hit@1"] >= cur_map["unseen_hit@1"]
                                       and mp["unseen_model_f1"] >= cur_map["unseen_model_f1"] - 1e-9)}
        rule[v] = {"complete": True, **checks, "pass": all(checks.values())}
    passing = [v for v in variants if rule.get(v, {}).get("pass")]
    chosen = (max(passing, key=lambda v: (s["mapping"][v]["model_f1"], v == "iii")) if passing else "current")
    s["adoption"] = {"rule": "adopt iii or iv only if semantic >= 31/33 correct, Mapping P-V mean model F1 and "
                             "Hit@1 not lower than current, and Q17-Q20 Hit@1 and mean model F1 not lower; "
                             "both pass: higher model F1, ties iii",
                     "per_variant": rule, "complete": all(r.get("complete") for r in rule.values()),
                     "chosen": chosen if all(r.get("complete") for r in rule.values()) else None,
                     "current_semantic": cur_sem}
    return s


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def load_stored(files=None):
    items = {}
    for f in (STORED_PV if files is None else files):
        pth = ROOT / f
        if pth.is_file():
            for it in json.loads(pth.read_text(encoding="utf-8"))["items"]:
                items.setdefault(it["id"], it)
    return items


def main(argv=None, embed_fn=None, llm_fn=None, choose_fn=None, pg=None):
    ap = ma.build_parser()
    ap.description = "T3b: entity linking by choosing among KG candidates"
    ap.set_defaults(params="data/mapping/params_final_en.json", snapshot="data/snapshots/schema_20261130.json",
                    max_llm_calls=20)
    ap.add_argument("--aliases", default="data/snapshots/model_aliases_20261130.json")
    ap.add_argument("--variants", default="iii,iv", help="LLM variants in the order they are run")
    ap.add_argument("--parts", default="semantic,mapping", help="parts in the order they are run")
    ap.add_argument("--choice-cache", default="data/linking/llm")
    ap.add_argument("--tag", default="")
    ap.add_argument("--quality-root", default="data/quality")
    args = ap.parse_args(argv)
    variants = [v for v in args.variants.split(",") if v]
    parts = [x for x in args.parts.split(",") if x]
    if set(variants) - set(LLM_VARIANTS) or set(parts) - {"semantic", "mapping"}:
        raise SystemExit("--variants: iii, iv; --parts: semantic, mapping")
    p = ma.Params(**json.loads((ROOT / args.params).read_text())["params"])
    t0 = time.time()
    from b1_vector_rag import CachedEmbedder
    embed = CachedEmbedder(ROOT / args.cache_dir, embed_fn)
    mentions = read_mentions(LINK_FILES)
    cat = catalog_from_snapshot(ROOT / args.snapshot, sorted({m["module"] for m in mentions}))
    ix = Index(cat, embed, read_aliases(ROOT / args.aliases), "max")
    backend = "none" if args.dry_llm else args.llm
    chooser = Chooser(backend, args.llm_model, args.run, ROOT / args.choice_cache, args.max_llm_calls, choose_fn)
    out = ROOT / args.quality_root / (f"kg_choice_linking_{date.today():%Y%m%d}" + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    prompts = out / "prompts" if args.dry_llm else None
    if prompts:
        prompts.mkdir(exist_ok=True)
    print(f"{VERSION} ({'no LLM: prompts saved' if args.dry_llm else backend}): k = {K}, aliases {args.aliases}, "
          f"variants {variants}, parts {parts}")

    m_rows, obj_rows, q_rows, stopped = [], [], [], None
    res, reproduced = None, None
    for part in parts:
        if stopped:
            break
        if part == "semantic":
            m_rows, stopped = semantic_part(ix, cat, mentions, chooser, variants, ROOT / args.semantic_dir, prompts)
        else:
            res, _ = ma.load_resources(args.source, args.snapshot, args.semantic_dir, args.collected_dir,
                                       args.cache_dir, embed_fn, pg)
            an = Analyzer(args.llm, args.llm_model, args.run, args.llm_cache, 0, llm_fn)   # cached analyses only
            reqs = {r["id"]: r for r in load_requirements(ROOT / args.requirements, "all")}
            analyses = {i: an.analyze(i, args.lang, r[f"requirement_{args.lang}"])[0] for i, r in reqs.items()}
            obj_rows, q_rows, stopped = mapping_part(ix, res, reqs, analyses, p, chooser, variants, prompts, args.lang)
            stored = load_stored()
            reproduced = {"reproduced": sum(1 for q in q_rows if q["id"] in stored
                                            and stored[q["id"]]["modules"][:1] == [q["current_module"]]
                                            and ";".join(stored[q["id"]]["models"]) == q["current_models"]),
                          "compared": sum(1 for q in q_rows if q["id"] in stored)}
    s = summarise(m_rows, q_rows, obj_rows, variants)
    s.update({"version": VERSION, "prompt_version": PROMPT_VERSION, "date": f"{date.today():%Y%m%d}", "k": K,
              "aliases": args.aliases, "snapshot": args.snapshot, "params": args.params, "variants_run": variants,
              "parts": parts, "llm": chooser.model, "llm_calls": chooser.calls, "answers_from_cache": chooser.reused,
              "new_embeddings": embed.new, "stopped": stopped, "current_reproduces_stored_pv": reproduced,
              "graph_source": res.g.source if res else None, "seconds": round(time.time() - t0, 1),
              "note": "20 requirements of Internship 1 used as dev set of Internship 2 (D36); not test results"})
    if m_rows:
        write_csv(out / "mentions.csv", m_rows)
    if obj_rows:
        write_csv(out / "objects.csv", obj_rows)
    if q_rows:
        write_csv(out / "questions.csv", q_rows)
    (out / "summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    print(f"LLM calls {chooser.calls}, answers from the cache {chooser.reused}, new embeddings {embed.new}, "
          f"{s['seconds']} s")
    if reproduced:
        print(f"current linking reproduces the stored P-V predictions: {reproduced['reproduced']}/{reproduced['compared']}")
    for v, x in s["semantic"].items():
        extra = f", gold among the candidates {x['gold_in_candidates']}" if "gold_in_candidates" in x else ""
        print(f"  semantic {v:<7}: {x['correct']}/{x['n']} correct (non-ambiguous {x['non_ambiguous']}/"
              f"{x['n_non_ambiguous']}){extra}")
    for v, x in s["objects"].items():
        print(f"  objects  {v:<7}: linked {x['linked']}/{x['n']}, equal to the LLM guess {x['equal_to_guess']}/"
              f"{x['n_with_guess']}")
    for v, x in s["mapping"].items():
        print(f"  Mapping  {v:<7}: Hit@1 {x['hit@1']:.0f}/{x['n']}, model F1 {x['model_f1']} (strict "
              f"{x['model_f1_strict']}); Q17-Q20 Hit@1 {x['unseen_hit@1']:.0f}/4, model F1 {x['unseen_model_f1']}")
    a = s["adoption"]
    print(f"Adoption rule: {a['rule']}")
    for v, x in a["per_variant"].items():
        print(f"  {v}: " + (", ".join(f"{k} {val}" for k, val in x.items() if k != "complete") if x["complete"]
                            else "not complete"))
    print(f"  -> {'chosen: ' + a['chosen'] if a['chosen'] else 'not decided yet (runs incomplete)'}")
    if stopped:
        print(f"STOPPED early: {stopped}\n  Rerun the same command after the quota resets (or later if the model was "
              f"overloaded); answers already received are cached and are not called again.")
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"Saved to: {shown}")
    return s


if __name__ == "__main__":
    main()
