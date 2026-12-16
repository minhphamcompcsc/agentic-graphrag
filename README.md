# Agentic GraphRAG for Odoo ERP

Master's thesis project (Ho Chi Minh City University of Technology, VNU-HCM), Internship 1 (CO5151).

**Goal:** map business requirements written by a Business Analyst (BA) to Odoo modules and data objects (models, fields), including community modules the system has not seen before, using an agentic GraphRAG pipeline over a 2-layer knowledge graph (KG).

## Research questions

- **RQ1:** Does a 2-layer KG (ORM schema + module text) map requirements more accurately than plain vector RAG?
- **RQ2:** For unseen modules, does an incrementally updated KG get close to a fully rebuilt KG, at a lower cost, and beat a static KG?
- **RQ3:** How much does each agent contribute (Collector coverage, Verifier error reduction)?

## Architecture

Two flows share one KG in Neo4j:

1. **Offline:** sources -> **Collector** -> **Extractor** -> KG
2. **Online:** BA requirement -> **Mapping** -> **Verifier** -> answer for the BA (modules, models, fields, required dependencies, KG paths as evidence)

Agentic loop: the Verifier sends weak answers back to Mapping; Mapping calls the Collector when no candidate is confident enough.

KG layers:

- **Structural layer** (no LLM): Odoo ORM metadata from PostgreSQL (`Module`, `Model`, `Field`; `DEPENDS_ON`, `DEFINES`, `EXTENDS`, `HAS_FIELD`, `ADDS_FIELD`, `RELATES_TO`, `LINKS_TO`).
- **Semantic layer** (LLM): business functions extracted from module documentation with iText2KG components (`Function`, `Concept`; `PROVIDES`, `INVOLVES`, `INVOLVES_FIELD`, `MENTIONS`), anchored on the structural layer.

## Data

- Odoo 18 Community + OCA modules (branch 18.0). No customer data.
- Seen modules (warehouse domain): `stock_no_negative`, `stock_picking_invoice_link`, `stock_picking_auto_create_lot`, `stock_move_location`, `stock_picking_back2draft`, `sale_stock_picking_invoice_link`.
- Unseen module: `stock_request` (OCA/stock-logistics-request).

## Repository layout

| Path | Content |
|---|---|
| `docker-compose.yml` | PostgreSQL 16, Odoo 18.0, Neo4j 5 + APOC |
| `check_env.py`, `src/test_env.py` | Environment checks |
| `src/extractor/extract_schema.py` | Structural layer: Odoo ORM schema -> Neo4j (full, incremental, check, prune; v0.3) |
| `src/extractor/extract_semantic.py` | Semantic layer: LLM function extraction + entity linking |
| `src/extractor/eval_embedding_linking.py` | Entity linking without the model names guessed by the LLM (label and embedding only, all models or the structural scope of the module), on the BA-labelled mentions; optional model aliases from the Odoo UI (`--aliases`); no LLM |
| `src/extractor/model_aliases.py` | Names of the Odoo window actions and menus per model (aliases such as "Invoices" for `account.move`), read only from the Odoo database; no LLM |
| `src/extractor/eval_entity_links.py` | Entity linking accuracy from a labeled CSV |
| `src/collector/collect_modules.py` | Collector v0: manifest + readme |
| `src/collector/collect_modules_v1.py` | Collector v1: + GitHub issues/PRs selected by an LLM |
| `src/pipeline/update_kg.py` | Automatic KG update chain: detect, collect, structure, semantics, consistency, quality gate (G4) |
| `src/collector/collect_core_modules.py` | Collector for standard Odoo modules: settings, objects, options, menus read from the source code (G3) |
| `src/baselines/b1_vector_rag.py` | Baseline B1: plain vector RAG over module and model descriptions (no graph, no LLM) |
| `src/mapping/mapping_agent.py` | Mapping Agent (alone = configuration P-V): requirement analysis (1 LLM call), 2-level entry points, score = alpha sim + beta cov + gamma prox, models and KG path for the answer |
| `src/mapping/graph_view.py`, `src/mapping/analyze.py`, `src/mapping/tune.py` | In-memory KG view (Cypher loaders), LLM requirement analysis with cache, parameter search on the dev split |
| `src/verifier/verifier.py` | Verifier Agent: KG checks, candidate dossiers, 1 LLM judgement per round (validated against the KG) |
| `src/verifier/run_pipeline.py` | Full pipeline P (Mapping + Verifier, at most 2 rounds, back to Mapping, Collector in the loop) and P-V in one run |
| `src/feedback/feedback_store.py` | BA feedback store (G2): confirm or reject a module for a requirement, project or shared scope, human promotion, simulated BA for evaluation, sync to Neo4j |
| `src/evaluation/g2_feedback_eval.py` | Effect of BA feedback: isolation check, scores without and with shared feedback, fixed and broken requirements; no LLM |
| `src/demo/demo.py` | BA demo of the prototype: one requirement (Vietnamese or English, or `--id`) through pipeline P with the frozen parameters, readable answer (text, Markdown, JSON) |
| `src/evaluation/metrics.py`, `src/evaluation/evaluate.py` | Scoring rules (Hit@k, MRR, P/R/F1 at module and model level, lenient and strict) and scoring script |
| `src/evaluation/report_tables.py` | Report tables (LaTeX, Vietnamese and English) and bar chart (vector PDF) generated from `data/runs` in one command; output in `reports/tt1/` |
| `src/evaluation/compare.py` | Paired Wilcoxon signed-rank comparison of configurations (exact p-values, effect size) |
| `src/evaluation/tune_b1.py`, `src/mapping/finalize_params.py` | Parameter choice on the dev split before the test runs: m of B1; frozen parameters of P with tau |
| `src/quality/check_kg_source.py`, `src/quality/odoo_source.py` | KG correctness check (G6): structural layer compared with the source code of the installed modules (manifests, model classes), Precision and Recall per relation type, list of mismatches; no LLM, read only |
| `src/quality/kg_probes.py` | KG probes (G6): fixed set of questions with answers from the source code, answered by Cypher on the KG; regression test and quality gate (exit code) |
| `src/mapping/cov_weight.py` | Weight of the coverage term in the Mapping score (T3a): beta 0, 0.25, 0.5 on the 20 requirements with leave-one-out and a decision rule fixed before the run; 0 LLM calls |
| `src/mapping/dynamic_models.py` | Dynamic number of returned models (G1): relative cut on the Mapping model score, chosen on the 20 requirements with leave-one-out; 0 LLM calls |
| `src/evaluation/size_bias.py` | Module size bias of the Mapping score (G1): rank and score components against the footprint size of the 67 modules, from stored predictions; no LLM |
| `src/evaluation/error_attribution.py` | Error attribution on the evaluation set: is an error caused by the KG (checked against the source code, G6 results, KG probes) or by an agent (Mapping ranking, Verifier, model selection); no LLM |
| `src/experiments/test_lightrag_neo4j.py` | Experiment: LightRAG with the project's Neo4j |
| `queries/` | Cypher queries for checks and analysis (results written as comments) |
| `data/collected/`, `data/collected_v1/` | Collector outputs |
| `data/semantic/` | Semantic layer LLM cache, entity links, BA reviews |
| `data/snapshots/` | KG statistics and schema snapshot |
| `data/eval/` | Evaluation set (requirements and answers checked against KG metadata) |
| `data/experiments/` | Side experiment results |
| `data/mapping/` | Mapping Agent LLM cache (`llm/<model>/run<r>/`), tuned parameters (`params_dev_en.json`) and frozen parameters for the test runs (`params_final_en.json`) |
| `data/baselines/` | Parameters of the baselines chosen on dev (`params_b1_dev.json`) |
| `data/feedback/` | BA feedback stores (JSONL, source of truth; Neo4j copies are rebuilt from them) |
| `data/verifier/` | Verifier LLM cache (`llm/<model>/run<r>/`, prompt included) and prompts of dry runs |
| `data/runs/` | Predictions and scores of each configuration (B1, P, ...) |
| `data/quality/` | KG correctness checks (`kg_source_<date>/`: summary, metrics, mismatches, reasons, parse warnings); KG probes (`kg_probes/`: probe set, known issues, runs) |
| `tests/` | Offline tests (incremental update, Extractor v0.3, Mapping Agent and Verifier against a mock Odoo catalog; scoring rules; LLM retries) |
| `logs/` | Run logs (see `logs/README.md`) |

## Setup (summary)

1. WSL2 Ubuntu 24.04, Python 3.12, Docker Engine; `python -m venv .venv && pip install -r requirements.lock.txt`.
2. Clone OCA repositories (branch 18.0) into `oca/` and start the services: `docker compose up -d`.
3. Create the Odoo database `kg_demo` (no demo data) and install the seen modules.
4. Ollama with `bge-m3` for embeddings; a Gemini API key (`GOOGLE_API_KEY`, `GEMINI_MODEL`) in `.env`.
   Secrets are read from `.env` only, with no default value in the code: `PG_PASSWORD`, `NEO4J_USERNAME`,
   `NEO4J_PASSWORD`, `GOOGLE_API_KEY` (and `ODOO_PASSWORD`, optional, for the module check of `check_env.py`).
5. `python check_env.py` should report "Environment ready".

## Pipeline

```bash
python src/extractor/extract_schema.py                  # structural layer
python src/collector/collect_modules.py                 # Collector v0
python src/collector/collect_modules_v1.py --no-llm     # Collector v1 dry run (0 LLM calls)
python src/collector/collect_modules_v1.py              # Collector v1
python src/extractor/extract_semantic.py --dry-run      # semantic layer, no write
python src/extractor/extract_semantic.py                # semantic layer -> Neo4j
python src/extractor/eval_entity_links.py data/semantic/links_YYYYMMDD.csv
```

All LLM results are cached; reruns make no new LLM calls unless `--refresh` options are used.
Every LLM call is 1 request per attempt: the silent retries of the Google client under LangChain (up to 600 s on
503 errors, each retry counted in the daily quota) are turned off by `no_hidden_retry()` in `src/mapping/analyze.py`,
for the sync client (Mapping, Verifier, Collector v1) and the async client used by itext2kg (semantic layer: at most
3 requests per module, the 3 attempts of itext2kg). Checked offline in `tests/test_llm_retry.py`.

### Baseline B1 and scoring

```bash
python src/baselines/b1_vector_rag.py --lang en           # 0 LLM calls; embeddings cached in data/cache/
python src/evaluation/evaluate.py data/runs/b1_en_YYYYMMDD/predictions.json
python src/baselines/b1_vector_rag.py --lang vi           # same requirements in Vietnamese
python tests/test_metrics.py                              # hand-checked cases of the scoring rules
```

Scoring rules (`src/evaluation/metrics.py`): a module counts as correct if it is the main or an accepted module
(Hit@k, MRR). Recall uses the gold answers only; precision does not count accepted answers as errors (lenient),
and a strict precision that does count them is reported next to it. Excluded models are errors.

### Mapping Agent

```bash
python src/mapping/mapping_agent.py --lang en --split dev --dry-llm     # plumbing check, 0 LLM calls
python src/mapping/mapping_agent.py --lang en --split dev               # 4 Gemini calls, cached in data/mapping/llm/
python src/mapping/tune.py --lang en                                    # grid search on dev, 0 calls
python src/mapping/mapping_agent.py --lang en --split test --params data/mapping/params_dev_en.json --run 1
python src/evaluation/evaluate.py data/runs/p_en_YYYYMMDD_test_run1/predictions.json --split test
```

For each requirement the LLM (one call) restates it in English and gives low-level keywords, high-level keywords and
business objects with a model guess (no module names). Low-level keywords find Function nodes, objects are linked to
Model nodes; every installed module gets `score = alpha * sim + beta * cov + gamma * prox`:
`sim` = best cosine with the module document (the B1 text) or one of its functions; `cov` = overlap between the
requirement objects and the module footprint (DEFINES, EXTENDS, ADDS_FIELD), Ochiai by default; `prox` = 1 / (1 + d)
with d the shortest KG path to an entry point (technical edges excluded, context fields cost more).
With beta = gamma = 0 and no LLM the module ranking equals B1 (checked in `tests/test_mapping_offline.py`).

Runs of the Mapping Agent alone are written to `data/runs/p_...` (dev runs of 2026-11-25); in the evaluation they are
the Mapping-only configuration (P-V).

### Verifier Agent and agentic loop (configuration P)

```bash
python src/verifier/run_pipeline.py --lang en --split dev --params data/mapping/params_dev_en.json --dry-verifier
#   0 LLM calls: Mapping from cache, Verifier prompts saved to data/verifier/prompts/ for inspection
python src/verifier/run_pipeline.py --lang en --split dev --params data/mapping/params_dev_en.json
#   1 to 2 Verifier calls per requirement (cached in data/verifier/llm/)
python src/evaluation/evaluate.py data/runs/pfull_en_YYYYMMDD_dev_run1/predictions.json --split dev
python src/evaluation/evaluate.py data/runs/pv_en_YYYYMMDD_dev_run1/predictions.json --split dev
```

For each requirement the Verifier receives the top 3 Mapping candidates as dossiers built only from the KG and the
module documentation (business functions, models touched with their relation, fields added, delegated models,
dependencies) and makes one LLM judgement: fit of each candidate, chosen module, verdict (`supported`, `partial`,
`not_supported`, `insufficient_evidence`), the models where the requirement is configured or implemented,
missing parts, evidence quotes. The output is validated against the KG (a module that is not a candidate and models
outside the footprint are dropped; evidence quotes are checked against the dossier). Agentic loop, at most 2 rounds:
`not_supported` sends the Mapping Agent back with the rejected modules excluded; `insufficient_evidence` or a Mapping
score below `tau` calls the Collector (GitHub issues of Collector v1, cached; Odoo core modules have no source).
If no round accepts, the Mapping answer is kept and flagged `verified = false`. The same run writes P (`pfull_...`)
and P-V (`pv_...`, Mapping only, identical to `mapping_agent.py`). Checked offline in `tests/test_verifier_offline.py`.

### BA demo (prototype)

`src/demo/demo.py` runs one requirement through pipeline P (same code as `run_pipeline.py`: Mapping, Verifier,
agentic loop, frozen parameters `data/mapping/params_final_en.json`) and prints an answer for a Business Analyst:
recommended module and other candidates, models and fields where the requirement is configured or where its logic
lives (with `DEFINES`, `EXTENDS`, `ADDS_FIELD`), modules to install with it, parts that need customization, the KG
path behind the choice, and the Verifier verdict with its quotes.

```bash
python src/demo/demo.py --id Q08 --dry-llm                      # 0 LLM calls (dev requirement, cached answers)
python src/demo/demo.py --id Q08 --format md --out docs/demo/demo_Q08_en.md
python src/demo/demo.py "Không cho xuất kho khi tồn kho không đủ" --dry-llm   # language detected (vi)
python src/demo/demo.py "Block delivery when stock is not enough" --max-llm-calls 2 --no-new-collect
```

- Cached answers are read first (caches of the official runs for `--run`, then `data/demo/llm/`); a cached
  requirement costs 0 calls. New calls are saved only in `data/demo/llm/`, never in the caches of the official runs.
- `--dry-llm` never calls the LLM: without a cached analysis the Mapping Agent runs without LLM (as P-noLLM) and the
  Verifier is skipped (answer flagged "not verified"). `--max-llm-calls` (default 3) caps Mapping + Verifier +
  Collector calls in the same way. `--show-gold` adds the expected answer for an `--id`.
- Checked offline in `tests/test_demo_offline.py` (same answer as `run_pipeline.py` from the same caches).

### Frozen parameters and official runs (test split)

Parameters are chosen on the dev split only (0 LLM calls), then frozen before any run of P on the test split:

```bash
python src/evaluation/tune_b1.py data/runs/b1_en_20261124/predictions.json data/runs/b1_vi_20261124/predictions.json
#   B1: k = 1 (as P), m chosen on dev -> data/baselines/params_b1_dev.json (m = 4)
python src/mapping/finalize_params.py --params data/mapping/params_dev_en.json \
    --dev-run data/runs/pv_en_20261126_dev_run1/predictions.json
#   P: Mapping parameters from tune.py + tau (lowest top score of a correct dev answer, rounded down to 0.05)
#   -> data/mapping/params_final_en.json (tau = 1.0)
```

Official runs (D25): P in English, 3 runs on the 16 test requirements (each run has its own LLM caches);
Vietnamese only without LLM (P-noLLM). About 2 Gemini calls per requirement; the free tier allows 20 calls per day,
so a run takes about 2 days: the script stops cleanly at the limit and the same command continues the next day
(finished requirements are read from the caches). Score only the last, complete run directory.

```bash
python src/baselines/b1_vector_rag.py --lang en --k 1 --m 4
python src/mapping/mapping_agent.py --lang vi --split all --dry-llm --params data/mapping/params_final_en.json
python src/verifier/run_pipeline.py --lang en --split test --run 1 --params data/mapping/params_final_en.json \
    --no-new-collect --max-llm-calls 19
python src/evaluation/evaluate.py data/runs/pfull_en_YYYYMMDD_test_run1/predictions.json --split test
```

### Statistical comparison (Wilcoxon signed-rank)

```bash
python src/evaluation/compare.py --split test --baseline B1 \
    --config B1=data/runs/b1_en_20261126/predictions.json \
    --config P-noLLM=data/runs/pnollm_en_20261126_all_run1/predictions.json \
    --config P=<run1>/predictions.json,<run2>/predictions.json,<run3>/predictions.json \
    --out data/runs/compare/en_test.json
python tests/test_compare.py          # exact p-values checked against scipy and a brute-force permutation
```

Per requirement, each configuration gets the scores of `src/evaluation/metrics.py` (mean over its runs).
Every configuration is compared with the baseline: two-sided Wilcoxon signed-rank test on the paired differences
(zero differences dropped, tied ranks averaged), exact p-value for up to 20 non-zero differences, rank-biserial
correlation as effect size, wins / ties / losses. Primary metric, fixed before the test runs: model F1 (lenient).
Other metrics are secondary; Holm-adjusted p-values are shown for reference. With 16 test requirements the tests
are preliminary (Internship 1).

### Report tables and figure

```bash
python src/evaluation/report_tables.py 2>&1 | tee logs/report_tables_YYYY-MM-DD.txt     # 0 LLM calls, no database
```

Finds the latest complete run of each configuration in `data/runs` (B1, P-noLLM, P runs 1 to 3 with their P-V,
P and P-V on dev; an unfinished P run is ignored, a missing one is skipped), recomputes every score with
`metrics.py`, runs the Wilcoxon tests with `compare.py` (saved as `data/runs/compare/report_*.json`) and writes to
`reports/tt1/`: `tables/tab_rq1_{vi,en}.tex`, `tab_wilcoxon_{vi,en}.tex`, `tab_rq3_{vi,en}.tex`,
`tab_p_runs_{vi,en}.tex`, `all_tables_{vi,en}.tex` (booktabs, tabularx, decimal comma in the Vietnamese tables),
`figures/fig_rq1_bar.pdf` and `fig_rq1_bar_vi.pdf` (Hit@1 and model F1; P is the mean of its runs, the error bar
is the range over runs) and `summary.json` (every number with its source folders). Checked offline in
`tests/test_report_tables.py`.

### Incremental update with an unseen module (RQ2)

```bash
python src/extractor/extract_schema.py --check          # graph statistics, structural fingerprint, new modules (no write)
# install the module in Odoo, then:
python src/extractor/extract_schema.py --incremental    # structural layer: only modules installed but not in the graph
python src/extractor/extract_semantic.py --collected-dir data/collected_v1 --modules stock_request --dry-run --catalog neo4j
python src/extractor/extract_semantic.py --collected-dir data/collected_v1 --modules stock_request
python src/extractor/extract_schema.py                  # consistency check: a full run must create 0 nodes and 0 relationships
```

Each structural run writes `data/snapshots/kg_update_YYYYMMDD_<mode>.json` (rows read, nodes and relationships created,
time, graph statistics before and after, SHA-256 fingerprint of the structural layer). The incremental update is
consistent when the full run after it creates nothing and both runs end with the same fingerprint.

### Extractor v0.3: relations only for relational fields

Odoo keeps `ir_model_fields.relation` for any field declared with `comodel_name`, also when the field is not
relational. v0.2 created RELATES_TO and LINKS_TO for every field with a relation, so one Char field
(`account.bank.statement.first_line_index`) got both edges; the G6 check found it as the only mismatch. v0.3 creates
them only for `many2one`, `one2many`, `many2many` fields (`RELATIONAL_TTYPES`, `relation_rows()`); the Field node
keeps its properties. Since MERGE never deletes, an existing graph is cleaned with `--prune`, which deletes exactly
the edges the v0.3 rules would not create and keeps every node and the semantic layer.

```bash
python src/extractor/extract_schema.py --check     # read only: also lists the stale edges (expected: 2, first_line_index)
python src/extractor/extract_schema.py --prune     # delete them; fingerprint before/after; kg_update_YYYYMMDD_prune.json
python src/extractor/extract_schema.py --check     # stale edges: none
python src/extractor/extract_schema.py             # consistency: a full run creates 0 nodes, 0 relationships, same fingerprint
python tests/test_extractor_v03_offline.py         # no database, no Neo4j (fake driver), no LLM
```

On the KG of 2026-11-24 the fingerprint goes from `40dec9c306f6` (30,323 items) to `1ef7f9638223` (30,321 items),
the same as a graph built from scratch with the v0.3 rules (checked offline on `schema_20261124.json`). The snapshot
readers follow the same rule (`check_kg_source.kg_from_snapshot`, `graph_view.from_snapshot`). Mapping is not
affected: `account.bank.statement` and `account.bank.statement.line` stay linked through `line_ids`, so every
distance (prox) is unchanged.

### KG correctness check against the source code (G6)

The structural layer is read from Odoo's tables. To check it with an independent source, the checker reads the
code of the installed modules (no import of Odoo, no database, no LLM) and compares:

| Relation | Truth from the source code |
|---|---|
| DEPENDS_ON | `depends` in `__manifest__.py` |
| DEFINES | module whose class creates the model (`_name` not in `_inherit`) |
| EXTENDS | other modules with a class for the model, including modules that only change logic |
| ADDS_FIELD | first module, in Odoo load order, that Odoo 18 gives the field xmlid to |
| HAS_FIELD, RELATES_TO | fields of each model after inheritance, comodel of relational fields |

ADDS_FIELD is measured on two levels. `resolved` (main) simulates the Odoo 18 rules of `odoo/models.py` and
`IrModelFields._reflect_fields`: mixins, `_inherits` and `delegate=True`, magic fields (`_auto`, `_log_access`),
fields redeclared with `inherited=True`, fields added to a parent by a later module, load order by dependency depth.
`literal` keeps only fields written in the module's own class for that model; every KG edge gets the reason Odoo
creates it (`adds_field_reasons.csv`), so the gap between the two levels is explained. When two candidate owners do
not depend on each other, the owner depends on the install order and both are accepted.

```bash
# Odoo source of the installed version, copied once from the container (outside the repository)
mkdir -p ~/odoo_src/addons
docker compose exec -T odoo odoo --version > ~/odoo_src/VERSION
MODS=$(docker compose exec -T db psql -U odoo -d kg_demo -Atc "SELECT name FROM ir_module_module WHERE state = 'installed'" | tr '\n' ' ')
docker compose exec -T odoo bash -c "cd /usr/lib/python3/dist-packages/odoo/addons && tar -cf - \$(ls -d $MODS 2>/dev/null)" \
    | tar -C ~/odoo_src/addons -xf -        # the installed Odoo modules only (OCA modules are in oca/)
python src/quality/check_kg_source.py --src ~/odoo_src/addons oca/stock-logistics-workflow \
    oca/stock-logistics-warehouse oca/stock-logistics-request --odoo-version "$(cat ~/odoo_src/VERSION)"
python tests/test_kg_source_offline.py      # fake modules covering the hard cases, no database
```

Output in `data/quality/kg_source_<YYYYMMDD>[_<tag>]/`: `summary.json`, `metrics.csv` (P, R, F1 per relation, level,
group odoo/oca), `mismatches.csv` (kg_only, source_only, owner_differs, with file:line), `adds_field_reasons.csv`,
`parse_warnings.csv`. `--kg snapshot --snapshot data/snapshots/schema_YYYYMMDD.json` checks a snapshot instead of
Neo4j. When a snapshot is available the summary also compares every xmlid (not only the first owner).

### KG probes: regression test and quality gate (G6)

`src/quality/kg_probes.py` turns the source-code truth of the checker (`check_kg_source.build_truth`) into a fixed
set of questions with answers, and answers each question with the Cypher pattern the agents use. It is run after
every KG update and as a gate in the automated update chain: exit code 0 = pass (known issues only),
1 = at least one failing probe, 2 = cannot run.

| Probe type | Relation | Question (example) | Answer |
|---|---|---|---|
| `depends_direct` | DEPENDS_ON | Which modules does `stock_picking_invoice_link` depend on directly? | set |
| `depends_closure` | DEPENDS_ON* | Which modules must be installed for `stock_request` (direct and indirect)? | set |
| `model_definer` | DEFINES | Which module defines the model `stock.request`? | one |
| `module_defines` | DEFINES | Which new models does `stock_move_location` define? | set, may be empty |
| `module_extends` | EXTENDS | Which existing models does `stock_no_negative` extend? | set, may be empty |
| `model_extenders` | EXTENDS | Which modules extend the model `stock.quant`? | set |
| `field_owner` | ADDS_FIELD | Which module adds the field `allow_negative_stock` to `product.template`? | one |
| `module_model_fields` | ADDS_FIELD | Which fields does `stock_picking_back2draft` add to `stock.picking`? | set, may be empty |
| `field_target` | RELATES_TO | Which model does the field `stock.picking.invoice_ids` point to? | one, or none |
| `link_target` | LINKS_TO | Which model can `stock.picking` reach directly through the field `invoice_ids`? | one, or none |

Selection: every OCA item; Odoo items by stratum (one model per defining module up to 60, 30 fields per xmlid reason
for `field_owner`, 30 per field type for `field_target` / `link_target`, ...), plus every install-order dependent
owner and every non-relational field declared with `comodel_name`. Items are ranked inside each stratum by
`sha256(seed | probe id)`, so the selection is stable. A probe is correct when the KG answer equals the expected
one (one: exactly one value, from the accepted list when the owner depends on the install order; set: equal,
install-order dependent fields optional; none: empty), and its subject node (module, model, field) exists.

```bash
# once, from the source of the installed version (same sources as check_kg_source.py)
python src/quality/kg_probes.py generate --src ~/odoo_src/addons oca/stock-logistics-workflow \
    oca/stock-logistics-warehouse oca/stock-logistics-request --odoo-version "$(cat ~/odoo_src/VERSION)"
# after every KG update (Neo4j; password only from .env)
python src/quality/kg_probes.py run [--tag <x>] [--compare-to data/quality/kg_probes/run_<date>]
python src/quality/kg_probes.py run --kg snapshot --snapshot data/snapshots/schema_YYYYMMDD.json --tag snap
# new modules installed: keep every old probe, re-check their answers, add probes for the new modules
python src/quality/kg_probes.py generate --src ... --base data/quality/kg_probes/probes_v1.jsonl \
    --out data/quality/kg_probes/probes_v2.jsonl            # then --accept-changes after review
python tests/test_kg_probes_offline.py      # no database, no Neo4j (fake driver), no LLM
```

Files in `data/quality/kg_probes/`: `probes_v<N>.jsonl` (fixed probe set) and `probes_v<N>.meta.json` (seed, quotas,
source roots and git heads, Odoo version, counts, sha256; `run` refuses a probe file that was changed),
`known_issues.csv` (probe id + the exact wrong KG answer: reported as `known_issue` and not failing the gate; when the
KG is fixed the probe is reported as `known_issue_resolved` and the line should be removed), and one folder per run
`run_<YYYYMMDD>[_<tag>]/` with `summary.json` (accuracy per type, group odoo/oca, stratum), `results.csv`,
`failures.csv` (with a Cypher query to paste in Neo4j Browser) and `changes_vs_previous.csv` (with `--compare-to`).
The Cypher patterns are also in `queries/kg_probes.cypher`.

### Error attribution: KG errors and agent errors

`src/evaluation/error_attribution.py` takes the official runs (P, P-V, P-noLLM, P run 2) and, for each of the 20
requirements, checks the KG side (gold models in the footprint of the main module in the KG and in the source code,
direct dependencies, G6 mismatches, KG probes about the main module, Function nodes of the main module) and the
agent side (rank of the main module in Mapping, Verifier candidates, the score component, sim, cov or prox, that
made the Mapping winner beat the main module, LLM query objects compared with the footprint). The final error of P
is placed in a stage: Mapping ranking (main module not among the Verifier candidates), Verifier choice, or model
selection. A what-if section re-ranks the stored Mapping features (cov with one2many targets of the query objects;
Verifier candidates top 3, top 5, top 3 plus OCA modules that depend on an OCA candidate). No LLM, no database.

```bash
python src/evaluation/error_attribution.py --src ~/odoo_src/addons oca/stock-logistics-workflow \
    oca/stock-logistics-warehouse oca/stock-logistics-request
python tests/test_error_attribution.py
```

Output in `data/quality/error_attribution_<YYYYMMDD>[_<tag>]/`: `per_question.csv`, `mapping_errors.csv`,
`summary.json`.

### Module size bias of the Mapping score (G1)

Does a module get a better rank only because it is large? `src/evaluation/size_bias.py` takes the stored predictions
(P-V, P-noLLM, B1, P on the 20 requirements) and the footprint size of every module (models it defines, extends or
adds fields to), and reports per requirement the Spearman correlation between the module rank and the size (all 67
modules, and without the main and accepted modules), with a sign test over the requirements. cov (Ochiai and ratio)
and prox are recomputed for all modules from the stored entry models and entry functions with the Mapping code and
checked against the stored top 10; sim is only stored for the top 10. It also lists the size of the module ranked
first when it is wrong, the share of OCA modules (the only ones with Function nodes) among non-gold top 10 modules,
and a what-if inside the stored top 10 (cov ratio, no prox, no cov, sim only), as a diagnostic only: the frozen
parameters are not changed. No LLM, no database.

```bash
python src/evaluation/size_bias.py
python tests/test_size_bias.py
```

Output in `data/quality/size_bias_<YYYYMMDD>[_<tag>]/`: `modules.csv`, `per_question.csv`, `what_if.csv`,
`summary.json`.

### Dynamic number of returned models (G1)

The Mapping Agent returns a fixed number of models (m = 4). `src/mapping/dynamic_models.py` tests a relative cut
instead: keep the best model, then every model with rel >= r * rel(best), at most m_max models. rel is recomputed for
every model of the footprint from the cached LLM analyses and the embedding cache (0 LLM calls); a check reports
whether the fixed m = 4 reproduces the stored P-V predictions. The 20 requirements of Internship 1 are used as the
dev set of Internship 2 (the new test set comes later): the rule is chosen on the 20 requirements and leave-one-out
shows how stable the choice is. Two configurations: P-V (module chosen by Mapping) and P-module (module chosen by P
after the Verifier, models cut by the Mapping rel, compared with the models the Verifier chose). The rule is chosen
with the lenient model F1 (main metric) and, separately, with the strict model F1 (extra acceptable models count as
wrong). Nothing in the frozen pipeline is changed.

```bash
python src/mapping/dynamic_models.py            # Neo4j + data/cache + data/mapping/llm; 0 LLM calls
python tests/test_dynamic_models.py             # unit checks; end to end with the mock catalog (PG_DB=kg_mock)
```

Output in `data/quality/dynamic_models_<YYYYMMDD>[_<tag>]/`: `grid.csv` (every rule, mean P, R, F1 lenient and
strict, number of models), `per_question.csv`, `summary.json`.

### Weight of the coverage term (T3a)

Does the coverage term help the module ranking? `src/mapping/cov_weight.py` recomputes the Mapping features of all 67
modules from the cached LLM analyses and the embedding cache (0 LLM calls) and applies beta in {0, 0.25, 0.5}
(0.5 is the frozen value; Ochiai, gamma 0.25 and m = 4 unchanged). A check reports whether beta = 0.5 reproduces the
stored P-V predictions. The 20 requirements of Internship 1 are the dev set of Internship 2. Selection rule, fixed
before the run: most module Hit@1, then the highest mean model F1 (lenient), then the current beta; leave-one-out
scores each requirement with the beta chosen on the 19 others; beta changes only if leave-one-out gains at least 2
requirements on Hit@1 and the mean model F1 is not lower. Also reported: main module first, in the top 3 and top 5
(Verifier candidates), requirements below tau, changed Verifier candidate sets, regressions per requirement,
Wilcoxon against beta = 0.5.

```bash
python src/mapping/cov_weight.py                # Neo4j + Odoo database + data/cache + data/mapping/llm; 0 LLM calls
python tests/test_cov_weight.py                 # unit checks; end to end with the mock catalog (PG_DB=kg_mock)
```

Output in `data/quality/cov_weight_<YYYYMMDD>[_<tag>]/`: `per_question.csv` (one block of columns per beta),
`variants.csv` (one row per beta), `summary.json` (leave-one-out, decision).

### Entity linking without the LLM guesses

In the semantic layer every mention was linked through the technical model name written by the LLM (`exact_name`),
so the embedding step was never used. `src/extractor/eval_embedding_linking.py` removes the guess and links the 33
BA-labelled mentions (`data/semantic/links_20261123.csv`, `links_20261124.csv`) with the unique label and the
embedding (best cosine above the threshold, as the iText2KG Matcher), over all models or only over the models the
module touches or its dependencies define (structural scope). It reports the accuracy at the Extractor threshold
(0.7, unchanged), a threshold sweep (0.50 to 0.90), the rank of the gold model in the cosine ranking, and, for the
objects the LLM named in the 20 requirements (Mapping cache), how often the link without the guess agrees with the
guess. No LLM; embeddings from `data/cache` (Ollama only for new texts).

```bash
python src/extractor/eval_embedding_linking.py
python tests/test_eval_embedding_linking.py     # fake embedding, no Ollama
```

Output in `data/quality/embedding_linking_<YYYYMMDD>[_<tag>]/`: `mentions.csv`, `thresholds.csv`,
`query_objects.csv`, `summary.json`.

**Model aliases from the Odoo UI (v0.2).** The BA words often differ from the Odoo 18 model labels
(`account.move` is "Journal Entry", `stock.picking` is "Transfer"), while the window actions and menus of the UI use
the BA words ("Invoices", "Bills", "Receipts", "Deliveries"). `src/extractor/model_aliases.py` reads those names per
model from the Odoo database (`ir_act_window` and the active `ir_ui_menu` entries that open a window action; read
only, no LLM, nothing written to Neo4j) into `data/snapshots/model_aliases_<YYYYMMDD>.json` (names equal to the
label dropped, duplicates merged with their xmlid sources, fingerprint). `eval_embedding_linking.py --aliases <file>`
then enriches the model texts: `--alias-mode max` (default) embeds each alias as its own text and scores a model by
its best text, and links a mention equal to a unique alias (and to no label) by `exact_alias`; `--alias-mode concat`
appends the aliases to the label text. Without `--aliases` the outputs are exactly those of v0.1.

```bash
python src/extractor/model_aliases.py --dry-run     # counts and examples, writes nothing
python src/extractor/model_aliases.py               # data/snapshots/model_aliases_<YYYYMMDD>.json
python src/extractor/eval_embedding_linking.py --aliases data/snapshots/model_aliases_<YYYYMMDD>.json --tag aliases_max
python src/extractor/eval_embedding_linking.py --aliases data/snapshots/model_aliases_<YYYYMMDD>.json --alias-mode concat --tag aliases_concat
python tests/test_model_aliases_offline.py          # part 2 needs a throwaway PostgreSQL (PG_DB), else skipped
```

### Semantic layer for standard Odoo modules (G3)

Standard Odoo modules have almost no readme, so in Internship 1 only the 7 OCA modules had Function nodes.
`src/collector/collect_core_modules.py` (corecol-v0.1) builds the module text from the Odoo 18 source code
(no LLM, no database): manifest, the settings an administrator can turn on (help text of the settings view),
the business objects a module defines, the options and rules it adds (field string, help, selection options;
audit and chatter fields skipped) and its menus. Selection rule, fixed before any run: installed standard
modules with a structural footprint that are, or depend on, one of `uom, product, analytic, account, stock,
sale, sales_team, payment` (21 of the 67 installed modules; framework modules such as `base`, `web`, `mail`
are left out). `extract_semantic.py` sem-v0.4 reads these records with a prompt for source-code text
(`PROMPT_CORE`, up to 15 functions for a large module); the OCA prompt and caches are unchanged.

```bash
python tests/test_core_semantic_offline.py                     # offline test (ODOO_SRC=~/odoo_src adds the real-source checks)
python src/collector/collect_core_modules.py --odoo-src ~/odoo_src --dry-run
python src/collector/collect_core_modules.py --odoo-src ~/odoo_src        # data/collected_core/ (0 LLM calls)
python src/extractor/extract_semantic.py --collected-dir data/collected_core --cache-dir data/semantic_core \
    --dry-run --catalog neo4j --tag core                      # about 21 LLM calls (1 per module), resumable
```

### Aspect-level coverage (G1)

`src/evaluation/aspect_coverage.py` (aspects-v0.1, 0 LLM calls) scores the answers already saved for B1, P-noLLM,
P-V and P against the aspects of each requirement (`data/eval/aspects_v1.csv`: 49 aspects drafted with an AI tool,
47 approved by the BA on 2026-12-14). An aspect is covered when a proposed module (or a module installed with it)
addresses it and a proposed model is one of its suggested models; "missing" = uncovered aspects, "extra" = proposed
models that serve no aspect and are not gold or accepted models.

```bash
python tests/test_aspect_coverage.py
python src/evaluation/aspect_coverage.py                 # data/quality/aspect_coverage_<date>/
python src/evaluation/aspect_coverage.py --split test --out data/quality/aspect_coverage_<date>_test
```

`data/eval/requirements_std_v0.csv`: 14 requirements that standard Odoo already meets (S01 to S14, split
`test_std`; answers checked against the structural snapshot, approved by the BA on 2026-12-14).

### Automatic KG update chain (G4)

`src/pipeline/update_kg.py` (autoupdate-v0.1) runs the whole update in one command and is safe to schedule:
detect what changed (installed in Odoo but not in the KG: incremental; installed version differs from the KG:
refresh with a full run and `--prune`; nothing: stop), collect module texts (OCA: Collector v1 `--no-llm`;
standard modules: source-code collector), update the structural and the semantic layer, check consistency
(a full run right after an incremental one must create nothing), then a quality gate without people
(`check_kg_source` 0 mismatches, `kg_probes` with probes added for new modules). Each run writes
`data/snapshots/kg_autoupdate_<YYYYMMDD_HHMM>.json` and `logs/autoupdate_<YYYYMMDD_HHMM>/step_*.txt`;
status `up_to_date`, `updated`, `gate_failed` (a person reviews) or `stopped` (LLM quota or error; rerun).

```bash
python tests/test_update_kg_offline.py
python src/pipeline/update_kg.py --dry-run            # plan only
python src/pipeline/update_kg.py                      # run the chain
# a new module may change the expected answer of existing probes: the gate fails on purpose, a person reads
# data/quality/kg_probes/probes_v<N+1>_changes.csv and, if the changes are expected, accepts them:
python src/pipeline/update_kg.py --gate-only --accept-probe-changes     # writes probes_v<N+1>.jsonl and runs it
# */30 * * * * cd ~/agentic-graphrag && .venv/bin/python src/pipeline/update_kg.py >> logs/autoupdate_cron.txt 2>&1
```

### Two candidate pools, fit-gap prompt and BA feedback (D43, G2)

`src/verifier/run_pipeline.py` pipe-v0.2 and `src/verifier/verifier.py` ver-v0.2 add three options. The defaults
give exactly the Internship 1 pipeline (same prompts, same cache files).

- `--pools split --k-oca 2 --k-core 2`: a Verifier round judges the best 2 OCA and the best 2 standard modules of
  the Mapping ranking. With the standard-module functions (G3) a single top 3 lost the OCA answer for 3 (en) and
  6 (vi) of the 20 requirements; two pools keep it for 19 of 20 (R-53).
- `--verifier-prompt v0.2`: the Verifier decides like a BA doing a fit-gap analysis (standard Odoo first, an
  extension module only for behaviour that standard Odoo does not list; the number of functions of a large
  module is not evidence).
- `--feedback FILE --project NAME`: BA feedback (`src/feedback/feedback_store.py`, fb-v0.1). A feedback item is one
  BA decision (confirm or reject a module for a requirement, right and wrong models). Scope rule: an item is
  visible to its own project (pending or approved); it is visible to every project only after a reviewer approves
  it and promotes it to `shared`; a refused item is never visible. The Verifier sees the feedback about each
  candidate in its dossier (most similar earlier requirement first, with the similarity); models confirmed by a
  BA are listed; a confirmed module whose earlier requirement has cosine >= 0.75 with the current one is added
  as a candidate. Feedback nodes in Neo4j (`sync-neo4j`) are outside the structural fingerprint; the JSONL file is
  the source of truth.

Evaluation of G2 (simulated BA, 0 LLM calls apart from the runs): the BA reviews the answers on the dev split
(gold labels used as the BA's judgement), the items are first private to project `dev-sim`, then promoted to
shared; the test split runs as project `test-sim`.

```bash
python tests/test_g2_feedback_offline.py
F="--lang en --source snapshot --snapshot data/snapshots/schema_20261130.json --semantic-dir data/semantic,data/semantic_core --params data/mapping/params_final_en.json --pools split --verifier-prompt v0.2"
python src/verifier/run_pipeline.py $F --split all --out-tag final                               # C0, about 20 calls
python src/feedback/feedback_store.py simulate --predictions data/runs/pfull_en_<date>_all_run1_final/predictions.json \
    --split dev --project dev-sim --out data/feedback/fb_dev_private_<date>.jsonl
python src/verifier/run_pipeline.py $F --split test --feedback data/feedback/fb_dev_private_<date>.jsonl \
    --project test-sim --max-llm-calls 0 --out-tag final_fbprivate                              # C1, must need 0 calls
cp data/feedback/fb_dev_private_<date>.jsonl data/feedback/fb_dev_shared_<date>.jsonl
python src/feedback/feedback_store.py promote --file data/feedback/fb_dev_shared_<date>.jsonl --ids all --reviewer <name>
python src/verifier/run_pipeline.py $F --split test --feedback data/feedback/fb_dev_shared_<date>.jsonl \
    --project test-sim --out-tag final_fbshared                                                 # C2, about 16 calls
python src/evaluation/g2_feedback_eval.py --c0 ... --c1 ... --c2 ...
python src/feedback/feedback_store.py sync-neo4j --file data/feedback/fb_dev_shared_<date>.jsonl
```

### Removed experiments (T3b, T3c)

Two experiments of 2026-11-30 to 2026-12-01 were stopped and are not part of the reported results.

- T3b (the LLM chooses the model link of each semantic mention among KG candidates, `src/extractor/choose_linking.py`): only the 0-call dry run was made (`data/quality/kg_choice_linking_20261201_dry`).
- T3c (other Verifier candidate sets, `src/evaluation/candidate_sets.py`): the runs `*_c3dep` and `*_c5` stopped after at most 1 of 20 requirements because `gemini-3.6-flash` was overloaded. The two candidate pools (D43) replaced this experiment.

The code, tests, partial runs and their logs were removed on 2026-12-16. They remain in the git history: code and tests in commit `2f220f7`, runs, dry-run outputs and logs in commit `7c7328b`. The complete 0-call run `data/runs/p*_en_20261130_all_run1_c3` (20 requirements) is kept.

## Language

Code, comments, commit messages and documentation are in English. Exceptions:

- `requirement_vi` in `data/eval/requirements_*.csv`: the evaluation set is bilingual (Vietnamese and English requirements).
- Vietnamese test sentences in `check_env.py` and `src/test_env.py`: they check Vietnamese support of the embedding model.
- Vietnamese example requirements in the BA demo section above, in `tests/test_demo_offline.py` (inputs of the language detection test) and the Vietnamese letters used for detection in `src/demo/demo.py`.
- Logs created before 2026-11-24 (see `logs/README.md`).
