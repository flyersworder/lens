# Changelog

## 0.15.2 (2026-12-22)

**Upgrading:** `lens config set` saves the whole config, so yours may still name the
retired model. If `lens config show` lists `gemini-2.5-flash`, run:

```bash
lens config set llm.extract_model openrouter/deepseek/deepseek-v4.1-flash-1017
lens config set llm.max_tokens 16384
```

### Fixed

- **`lens extract` failed on every paper with the default settings.** OpenRouter no
  longer serves `gemini-2.5-flash`, the default `llm.extract_model`. The default is
  now `deepseek-v4.1-flash-1017`, which the project's own weekly run uses.
- **`lens build all` failed with local embeddings.** The default
  `embeddings.model`, `specter2`, was never a loadable model. The default is now
  `all-MiniLM-L6-v2`, and saved configs that say `specter2` use it too.
- **Extraction failures now say why.** The warning includes the model's or
  provider's error instead of only the paper ID.

### Changed

- **`llm.max_tokens` defaults to 16384**, up from 4096, because the new default
  model's hidden reasoning counts against it. Lower it if your model or gateway
  rejects a limit that high.

## 0.15.1 (2026-12-22)

### Fixed

- **The documented install couldn't run the Quick Start.** `pip install
  lens-research` leaves out the database and the default LLM backend. The README
  now says `pip install "lens-research[local,litellm]"` and sets an API key.
- **`lens extract` marked every paper `incomplete` when litellm was missing.**
  Commands that need an LLM now stop first and say what to install, unless
  `llm.api_base` is set.
- **Missing-extra errors gave commands that didn't help.** They suggested `uv sync
  --extra X`, which only works in a clone and uninstalls every other extra, and
  one named `lens[litellm]`, an unrelated PyPI package. They now give the right
  `pip` command.

### Changed

- **Publishing to Turso is safer** (`scripts/publish_to_turso.py`, not part of the
  package). It refuses a damaged database, and replaces the schema in one
  transaction, so a rejected statement leaves the live data in place.

## 0.15.0 (2026-12-22)

**Upgrading:** if your model reasons by default (such as `deepseek-v4.1-flash`),
raise the token limit with `lens config set llm.max_tokens 16384`. Hidden
reasoning counts against the limit, and at the default of 4096 the model can run
out before it answers. Extraction then marks the paper `incomplete`.

### Added

- **`llm.max_tokens`** — completion limit per LLM call (default 4096, as before).
- **`llm.provider_routing`** — OpenRouter provider preferences such as price caps,
  sort order and allowed quantizations, sent verbatim as the request's `provider`
  object. `lens config set` now parses JSON values, so a whole policy fits on one
  line.
- **`reasoning=False`** on `LLMClient.complete()` and `stream()` turns hidden
  reasoning off on OpenRouter. Other endpoints never receive the field.
- **`lens monitor` reports failed extractions**, split into new papers and
  retries, and records each cycle's counts as a `monitor.completed` event.
- **`fetch_arxiv_dates()`** (`lens.acquire.arxiv`) — publication dates for a list
  of arXiv IDs, in one request.

### Changed

- **Dependencies upgraded**, including `openai` 2.x → 3.x, and pre-commit hooks
  refreshed (ruff `v0.16.3` → `v0.17.8`, ty `v0.0.73` → `v1.5.0`,
  validate-pyproject `0.26` → `v0.27`). openai 3 uses `httpx2` internally; LENS
  passes it no custom HTTP client, so nothing changes for callers.
- **Prior-art searches cover a rolling 8 years** instead of everything since 2018,
  a window that would have grown every January.
- **The hosted app and weekly cron moved to `deepseek-v4.1-flash-1017`** with a
  16384-token limit. The package's own default models are unchanged.
- **The weekly cron fails visibly.** Its last step fails the run when arXiv
  returned nothing or more than 10% (and at least 3) of the new papers failed
  extraction, after everything that worked has been published. Its long steps are
  time-limited, a failed publish is retried, and unpublished work is kept.
- **A second, Thursday cron run** checks idea-card novelty only, which drains the
  backlog that kept new cards off `/ideas`.

### Fixed

- **`explain` could return no text.** A reasoning model could spend its whole
  token limit before writing, which ended the stream normally with nothing in it.
  The explanation call now turns reasoning off, and an empty answer falls back to
  the stored concept description.
- **`analyze` returned no match for "improve X without hurting Y".** The prompt
  asked which parameter the user accepts worsening, and the literal answer is
  none. It now asks which parameter is in tension with the improvement.
- **DeepXiv papers without a usable date were stored as 1970-01-01.** The date is
  now looked up on arXiv, or left blank if that fails too. Acquiring the paper
  again fills in a blank date and recalculates its quality score. Existing
  1970-01-01 rows are not changed.
- **Papers without a date matched every `before` search** and sorted first in
  `explain` and the architecture timeline. They are now skipped and listed last.
- **The quality score of papers with an unreadable date shrank every year.** It
  now uses a fixed age penalty.
- **A failed arXiv fetch in `lens monitor` now logs the actual error.**
- **Visits to `/ideas` on the hosted site were never counted.** The API rejected
  the page's two usage events.

## 0.14.0 (2026-08-20)

### Added

- **Schema-constrained structured output** (`llm/schemas.py`, `llm/structured.py`,
  `LLMClient.complete_structured`) — every LLM call that expects structured data
  now validates against a Pydantic schema instead of being parsed with
  `json_repair`. Repair makes malformed output *parse*; it cannot make it
  *correct*, since a response that omits `confidence` or invents a field parses
  perfectly well while still violating the schema. Where the endpoint supports
  OpenAI-style `response_format={"type": "json_schema", strict: true}`, the
  provider enforces the shape during decoding, so a non-conforming response
  becomes impossible rather than merely repairable.

  Support is per-endpoint and OpenRouter rejects unsupported endpoints outright,
  so a rejection degrades to a prompt-described schema generated from the same
  model; both routes end at the same Pydantic gate. The negative result is cached
  per model, so the wasted round-trip is paid once rather than on every call.

  Migrated call sites: extraction (`ExtractionResponse`), novelty verification
  (`NoveltyVerdict`), idea cards (`IdeaCardResponse`), and the analyzer's three
  and explainer's two vocabulary selections. The only remaining `json.loads` in
  the package reads DB rows, not model output.
- **`choice_model()`** — builds an enum over options known only at request time.
  The analyzer and explainer ask the model to pick a parameter, architecture
  slot, agentic category or candidate by name, but the valid names live in the
  corpus vocabulary. Declaring them as an enum means a name outside the corpus
  cannot validate, removing a failure path where a hallucinated name resolved to
  `None` and silently degraded the answer after a paid call.
- **`StructuredOutputError`** — carries the text that failed to validate, so
  ideation can still keep an unusable card as a free-text hypothesis rather than
  discarding the model's work.

- **`/ideas` — vetted-novelty idea showcase** — a new public web page that
  surfaces the machine-generated idea cards with their prior-art novelty
  verdict as the hero: each card leads with a `novel` / `overlaps` / `scooped`
  badge and a "checked against N papers" receipt, with mechanism, falsification,
  and the prior-art list expanding inline. Filter chips (novel / overlaps /
  scooped) narrow the feed client-side. Frontend at `app/ideas/page.tsx` +
  `app/components/IdeaCard.tsx`; "ideas" added to the site nav.
- **`GET /api/ideas`** (`api/index.py`) — read-only endpoint backing the
  showcase. Returns `{counts, cards}` novel-first (then by confidence), reads
  via the backend-agnostic `ReadableStore.query`, excludes `unchecked` cards,
  and degrades to an empty envelope on any failure (never 500s, mirroring
  `_compute_stats`).
- `IdeaCard` (`src/lens/store/models.py`) gains the `novelty_status`,
  `prior_art`, `novelty_note`, and `novelty_checked_at` fields, matching the
  columns scoop-check writes to the `idea_cards` table.

### Changed

- **`parse_extraction_response` removed from the public API** (`lens.extract`).
  Superseded by `complete_structured` + `extraction_response_to_tuple`, which
  validate rather than best-effort parse. It had also gone stale in a way that
  loses data silently: the current schema emits `new_concepts` as typed pairs,
  and the old parser drops every extraction containing one while still returning
  a successful-looking `([], [], [])` — indistinguishable from "this paper had no
  extractions". Removing it also takes the last `json_repair` call out of the
  package outside the prompt-fallback path.
- **`EXTRACTION_RESPONSE_SCHEMA` removed.** The extraction prompt no longer
  embeds a hand-written JSON example; the schema is generated from the Pydantic
  model, so the prompt, the request and the validation gate cannot drift apart.
  The two had already drifted — the hand-written copy described `new_concepts` as
  a map while the model describes a list.
- **`new_concepts` is a list of typed pairs on the wire.** Strict structured
  outputs forbid free-form objects: constrained decoding restricts tokens to a
  known grammar, and arbitrary keys have no grammar. The value is rebuilt into a
  `{slug: description}` dict caller-side, so the stored shape is unchanged.
- **The explainer's two candidate-selection blocks** were byte-identical and
  collapse into `_select_candidate`, which replaces `int(choice)`-and-clamp with
  an enum of the actual candidate positions.
- **Dependencies upgraded** (34 packages) and pre-commit hooks refreshed
  (ruff `v0.15.6` → `v0.16.3`, ty `v0.0.59` → `v0.0.73`, validate-pyproject
  `v0.25` → `0.26`). `openai` stays on 2.54.0, the top of the 2.x line: litellm
  pins `openai<3.0.0`, and uv resolves one universal lockfile across all extras,
  so the cap applies even to the `web` install that never includes litellm.
  Moving to openai 3.x additionally means the `httpx2` migration.

- **The weekly monitor cron now generates and novelty-checks idea cards**, so
  the `/ideas` showcase refreshes automatically. `monitor.ideate_llm` is enabled
  in the workflow (the `ideate` stage produces new pattern-guided cards), and a
  `lens scoop-check --max-terms 3 --limit 30` step runs between the monitor and
  publish steps to verify them. The updated DB (new cards + verdicts) flows into
  both `lens-prod` and the `corpus-snapshot` release asset, so verdicts are
  durable across runs. `--max-terms 3 --limit 30` bounds OpenAlex usage to ~90
  searches/run (under the free-tier ~100/day); scoop-check is idempotent and
  only touches `unchecked` cards, so any overflow from a heavy week is picked up
  in a later run.

### Fixed

- **Idea cards are now grounded in evidence papers** (`_card_paper_ids` in
  `monitor/ideation.py`). Previously every card showed "grounded in 0 papers":
  the diversity gate scores *fully-empty* matrix cells highest (1.0), so those
  cells win card selection — but a fully-empty cell has no papers of its own, so
  `_card_paper_ids` returned `[]`. It now falls back to *bridge* papers when the
  exact cell is empty: the papers studying each axis (parameter A, parameter B)
  in adjacent cells, with papers touching **both** axes surfaced first
  (`_bridge_papers`, capped at 8). This makes the "grounded in N papers" receipt
  meaningful for the unexplored-tradeoff ideas that dominate the feed, without
  changing which gaps surface.

- **`_call_llm` dropped `**kwargs` on the openai SDK path** (it forwarded them
  only to litellm), which would have silently discarded `response_format`.
- **`store.py` carried `_SQLITE_VEC_AVAILABLE` as a sibling boolean** to
  `_sqlite_vec`. A type checker narrows a `module | None` union only from the
  object itself, so the flag left every use site possibly-None while duplicating
  state that was read in exactly one place.

## 0.13.0 (2026-07-19)

### Added
- **Ideation diversity gate** — `run_ideation_with_llm` no longer emits one
  idea card per matrix gap (which produced hundreds of heavily-redundant cards,
  since every fully-empty cell scores identically and the LLM collapses distinct
  cells onto a handful of recurring "moves"). A gate now sits between structural
  gap-finding and card emission:
  - **Score floor** (`monitor.ideate_min_gap_score`, default 0.5) drops
    low-scored gaps before any LLM call.
  - **Diversified order** (`_diversified_gap_order`) round-robins gaps across
    their improving parameter so distinct ideas surface before the budget is
    spent on one cluster.
  - **Near-duplicate dedup** (`monitor.ideate_dedup_threshold`, default 0.32)
    skips a card whose `title + signature_terms` token-Jaccard against any
    already-kept card meets the threshold. 0.32 was tuned against the real
    corpus — it collapses genuine restatements (e.g. two near-identical
    warp-level scheduling cards) while keeping distinct-but-adjacent ideas.
  - **Cap** (`monitor.ideate_top_n`, default raised 10 → 40) stops once that
    many distinct cards are kept; an internal `max(top_n*3, 60)` LLM-call budget
    bounds worst-case cost, logged (no silent truncation).
  - Wires the previously-declared-but-unused `ideate_top_n` /
    `ideate_min_gap_score` config keys and adds `ideate_dedup_threshold`.
- **`lens scoop-check --max-terms`** (default 5) — caps how many of each card's
  signature terms are searched (one OpenAlex request each), so a run can fit
  OpenAlex's daily credit budget. The free tier is ~100 searches/day; at
  `--max-terms 3`, 33 cards cost 99 requests — just under the daily limit.
  Plumbed through `run_scoop_check(max_terms=...)`.
- **`idea_cards` published to Turso** — the publish pipeline now copies the
  `idea_cards` table (with its `novelty_status` / `prior_art` / `novelty_note`
  columns) to lens-prod alongside the other content tables. Previously the
  table was omitted from `TABLES_TO_COPY`, so scoop-checked cards never reached
  production. The table carries no embeddings, so the generic schema-mirroring
  and row-copy handle it without special-casing.

### Fixed
- **LLM routing with litellm installed** — `LLMClient` now prefers the openai
  SDK path whenever an OpenAI-compatible `api_base` is configured (OpenRouter,
  gateway, vLLM), using litellm only for bare provider routing with no endpoint.
  Previously, with litellm installed (the dev default), a provider-prefixed model
  id like `google/gemini-...` was re-interpreted by litellm and misrouted, so
  every local `lens scoop-check` / `lens monitor` LLM call failed. Production was
  unaffected (no litellm in the web extra → openai path). New `_use_litellm()`
  gate; both `_call_llm` and `_stream_llm` route through it.
- `lens scoop-check` help text now says "against OpenAlex prior art" (was
  "Semantic Scholar"; scoop-check has queried OpenAlex since 0.12.0).

## 0.12.0 (2026-07-15)

### Added
- **Scoop-check — idea-card novelty verification** — a separate, idempotent
  pass that checks each generated Idea Card against real prior art, so cards
  that merely restate published work are flagged rather than presented as
  novel. Motivated by a validation batch that found generated cards echoing
  existing papers absent from the local corpus.
  - **`search_openalex`** — new relevance search against the OpenAlex works
    API (free polite pool via `mailto`; a live e2e found the unauthenticated
    Semantic Scholar tier 429s every request, so OpenAlex is the source).
    Fail-soft: returns `[]` on any error; keeps title-only works so a
    colliding paper without an abstract is still visible to the judge.
    Restricted to **recent Computer-science works** (`from_publication_date`
    + CS concept filter) with light request pacing.
  - **Focused per-term retrieval** — scoop-check searches each of a card's
    `signature_terms` separately and unions the results, instead of one long
    combined query. A corpus e2e showed the combined query diluted OpenAlex
    relevance into off-domain/decades-old papers (control theory, 6G) and
    produced false "novel" verdicts; per-term + the CS/recency filter
    surfaces the actual prior art (e.g. correctly flags an adaptive
    layer-skipping idea as scooped by SkipNet).
  - **LLM novelty judge** — reads a card plus the top retrieved abstracts and
    returns `novel | overlaps | scooped`, the colliding paper(s), and a
    rationale, distinguishing shared keywords from the same contribution.
  - **Novelty columns on `idea_cards`** — `novelty_status`
    (`unchecked | novel | overlaps | scooped`), `prior_art`, `novelty_note`,
    `novelty_checked_at`, added via the migration path for existing DBs.
  - **`lens scoop-check`** command (`--limit`, `--top-k`). Fully fail-soft and
    idempotent: a card only leaves `unchecked` on a real verdict, so runs are
    safe to repeat; empty prior art or a judge failure simply leaves the card
    for the next run. Not wired into the scheduled monitor (keeps the external
    API out of the unattended cron); run it deliberately after generating cards.

## 0.11.0 (2026-07-15)

### Added
- **Pattern-guided idea cards** — the LLM-enriched ideate stage now emits
  structured, falsifiable Idea Cards instead of a free-text hypothesis.
  For each structurally-discovered matrix gap it selects applicable
  ideation pattern(s), grounds the gap in the vocabulary it references,
  and generates one validated card via a single LLM call.
  - **New `ideation_pattern` vocabulary kind** — 15 reusable "moves" for
    generating research ideas (e.g. *Audit and Pivot an Assumption*,
    *Substitute the Operator or Representation*), induced by Microsoft
    ResearchStudio's idea-spark from ~1,900 ICLR/ICML/NeurIPS papers and
    seeded in `taxonomy/vocabulary.py`. The kind is embedded like any
    vocabulary and is excluded from the parameter-only tradeoff matrix.
  - **New `idea_cards` table + `IdeaCard` model** — typed, queryable card
    linked to its gap: `title`, `pattern_ids`, `hook`, `mechanism`,
    `falsification`, `differentiation`, `signature_terms`, `paper_ids`,
    `confidence`. `signature_terms` pre-wires a future novelty/scoop-check.
  - **Cross-pollination provenance** — a card for a cross-pollination gap
    cites the exact source matrix cell that motivated the transfer
    (`source improving × worsening × principle`), not the (empty) target
    parameter pair and not every cell the principle happens to resolve.
  - Back-compat: structural gap-finding and the non-LLM ideate path are
    unchanged; `IdeationGap.llm_hypothesis` is still populated (with the
    card mechanism). Malformed/`null`/failed LLM responses skip only that
    gap — the run still succeeds.

## 0.10.1 (2026-04-24)

### Security
- **Upgrade `litellm` to `>=1.83.7`** — resolves two Dependabot advisories
  in the `litellm` optional dependency:
  - Critical: SQL injection in proxy API key verification
    (affects `>=1.81.16, <1.83.7`)
  - High: server-side template injection in the `/prompts/test` endpoint
    (affects `>=1.80.5, <1.83.7`)
  Both CVEs live in litellm's proxy server code paths, which LENS does
  not invoke (we only use litellm as a client SDK via `call_llm`), so
  runtime exposure was nil — but the floor bump prevents future resolver
  regressions into the vulnerable band.
- **Add `python-dotenv>=1.2.2` override** — litellm `1.83.7` pins
  `python-dotenv==1.0.1` exactly, but LENS needs `>=1.2.2` to stay on a
  CVE-patched release. Added to `[tool.uv].override-dependencies` with a
  comment explaining why. `load_dotenv()` API is stable across these
  versions, so no runtime impact.

## 0.10.0 (2026-04-21)

### Added
- **`verification_status` on extractions** — new 4-label column
  (`verified / inferred / unverified / blocked`) on all three extraction
  tables (`tradeoff_extractions`, `architecture_extractions`,
  `agentic_extractions`). Auto-computed at extraction time:
  high-confidence rows with a substantive evidence quote become
  `verified`, medium-confidence rows become `inferred`, low-confidence
  rows become `unverified`. `blocked` is reserved for a future
  verify-quotes pass that re-reads source PDFs. Idempotent `ALTER TABLE`
  migration backfills existing rows with `unverified`.
- **Seventh linter check: `unverified_extractions`** — aggregates fragile
  rows per paper across all three extraction tables, preserving per-kind
  counts (`{tradeoff: {unverified, blocked}, architecture: {...}, agentic: {...}}`).
  Findings are logged as `lint/unverified_extraction.found` events.
- **`lens status` shows extraction trust breakdown** — one-line
  `Extractions: X verified, Y inferred, Z unverified` rolled up across
  all three tables, ordered most-trusted to least-trusted.
- **Provenance sidecars for `lens analyze` and `lens explain`** — new
  `--provenance PATH` flag emits a YAML sidecar tying each claim back to
  the papers and vocabulary entries that backed it. Includes `session_id`,
  `taxonomy_version`, resolved concept(s), per-claim evidence, and
  generation timestamp so a reader can reproduce the exact DB state. New
  `src/lens/serve/provenance.py` module; built at the CLI boundary so the
  `analyzer.py` / `explainer.py` service layer stays format-agnostic.

### Changed
- **`analyze_agentic` returns `category`** — the identified agentic
  category now appears on the result dict (was computed but silently
  dropped). Matches the existing `slot` key on `analyze_architecture`.
- **Default `lens lint` runs seven checks instead of six.** To restrict
  to the pre-0.10.0 set, pass
  `--check orphans,contradictions,weak_evidence,missing_embeddings,stale,near_duplicates`.

### Design notes
- Features are deliberately borrowed from the Feynman project
  (`getcompanion-ai/feynman`) but kept narrow: LENS does *not* adopt
  Feynman's multi-subagent runtime, Markdown-workspace pattern, or
  paper-execution machinery. The 4-label vocabulary and provenance
  sidecars are the two ideas that compound with LENS's existing
  SQLite/matrix flywheel.
- `verification_status` computation lives in
  `lens.extract.extractor.compute_verification_status`; thresholds are
  0.8 / 0.5 for confidence and 10 chars for quote length (documented
  inline).

## 0.9.1 (2026-04-21)

### Fixed
- **DeepXiv retrieve API migration** — adapt `search_deepxiv()` to the new
  `/arxiv/?type=retrieve` backend that DeepXiv rolled out on 2026-04-20.
  Response top-level key is now `result` (was `results`) and per-item citation
  field is `citation_count` (was `citation`). Old SDKs returned empty lists
  against the new backend, which broke the `test_deepxiv_search_live`
  integration test.
- **Deprecated `search_mode` kwarg removed** — the unified retrieve endpoint
  ignores `search_mode` / `bm25_weight` / `vector_weight` and warns on each
  call; stop passing them.
- **Live integration tests degrade gracefully** — `test_deepxiv_search_live`
  and `test_deepxiv_fetch_paper_live` now `pytest.skip` when the upstream
  returns an empty or stub response, not just when it raises
  `ServerError` / `RateLimitError`. Prevents unrelated PRs from being blocked
  by upstream hiccups.
- **`test_cli_skip_flags_short` ANSI-safe on CI** — strip ANSI color codes
  before asserting on CLI output so the test passes under different terminal
  widths.

### Security
- **`requests` pinned to `>=2.33.0`** via `[tool.uv] override-dependencies`
  to pick up the fix for CVE-2026-25645 (arxiv's `~=2.32.0` pin was holding
  us back on the vulnerable line).

### Changed
- **`deepxiv-sdk` minimum bumped to `>=0.2.5`** — 0.2.5 is the first release
  compatible with the new retrieve endpoint. Install with
  `pip install "lens-research[deepxiv]"` or `uv sync --extra deepxiv`.
- **`astral-sh/setup-uv` in CI bumped to 8.1.0** — upstream GitHub Action
  version bump; no functional change for LENS.
- **`pytest` dev-dep bumped to `9.0.3`**.

### Documentation
- **README rewritten for end-user installation** — focuses on `pip` / `uv`
  install flow for users consuming LENS from PyPI, rather than the
  contributor-oriented workflow.
- **Backfilled 0.9.0 entry below** — was previously only documented in the
  GitHub release notes.

## 0.9.0 (2026-04-12)

### Added
- **`lens status`** — quick overview of the knowledge base: paper counts by
  extraction status, vocabulary breakdown by kind, matrix density, top
  parameters, taxonomy version, last event, and cheap lint checks.
- **`lens acquire semantic`** — fetch SPECTER2 embeddings from Semantic
  Scholar for papers with zero-vector or missing embeddings.
- **Monitor pipeline, 5 configurable stages** — acquire (arxiv) → enrich
  (OpenAlex + quality scores) → extract (LLM) → build (taxonomy + matrix) →
  ideate (gap analysis, optional LLM). Flags `--skip-enrich`, `--skip-build`.
  Config `monitor.ideate_llm` for LLM-enriched ideation.
- **Quality scoring** — `acquire/quality.py` computes 0-1 scores (citations +
  venue tier + recency). Auto-computed after seed acquisition and OpenAlex
  enrichment.
- **`--verbose / -v` flag on all commands** — `-v` = INFO, `-vv` = DEBUG.
- **API key validation** — `_require_llm_config()` checks for LLM API key
  (or gateway config) before commands that need it (`extract`, `analyze`,
  `explain`, `monitor`) and prints a clear setup message.

### Fixed
- **`lens explore paper`** displayed nothing for date (was reading a
  nonexistent `year` field).
- **Removed misleading `--interval` no-op flag from `monitor`**.

### Documentation
- README and CLAUDE.md updated with the new commands, flags, and pipeline.

## 0.8.0 (2026-04-12)

### Added
- **Paper search** — New top-level `lens search` command for finding papers
  via hybrid search (FTS5 keyword + sqlite-vec semantic) with Reciprocal Rank
  Fusion scoring.
- **Metadata filters** — `--author`, `--venue`, `--after`, `--before` flags
  for filtering by author name, venue, date range. Works standalone or combined
  with text search.
- **`papers_fts` FTS5 table** — Full-text index on paper titles and abstracts,
  created automatically and kept in sync via `add_papers()`.
- **Embedding fallback** — Search gracefully degrades to keyword-only when
  no embedding provider is configured.
- **Existing data migration** — `init_tables()` rebuilds the FTS index on
  startup, ensuring papers from older databases are searchable.

## 0.7.0 (2026-04-08)

### Added
- **DeepXiv integration** — New `lens acquire deepxiv` command for paper search
  and retrieval via [deepxiv-sdk](https://github.com/DeepXiv/deepxiv_sdk).
  Supports hybrid search (BM25 + vector), single paper fetch with rich metadata,
  date filtering, and category filtering.
- **`keywords` field** on papers — JSON list of keywords populated by DeepXiv's
  `brief()` API. Feeds into vocabulary and aids search.
- **`github_url` field** on papers — Link to associated code repository, populated
  by DeepXiv. Useful for reproducibility and code availability tracking.
- **`deepxiv` optional dependency** — Install with `uv sync --extra deepxiv`.
  When not installed, all existing functionality works unchanged.

### Changed
- **Schema migrations** — Two new column migrations (`keywords`, `github_url`)
  applied automatically on database upgrade via `init_tables()`.

## 0.6.0 (2026-04-05)

### Added
- **Event log** — unified `event_log` table records all mutations (ingest,
  extract, build, lint, fix) with timestamps and session IDs. Query with
  `lens log` CLI command (filters: `--kind`, `--since`, `--limit`, `--session`).
- **Knowledge base linter** — `lens lint` health-checks the knowledge base
  across 6 categories: orphan vocabulary, contradictions, weak evidence,
  missing embeddings, stale extractions, and near-duplicates.
- **Auto-fix mode** — `lens lint --fix` applies safe repairs: deletes orphan
  entries, generates missing embeddings, requeues stale extractions, and
  merges near-duplicate vocabulary entries (rewrites extraction references).
- **`EventLog` model** and `LintReport` model in `models.py`.
- **`log_event()` helper** in `knowledge/events.py` — called explicitly at
  each instrumentation site (no decorator magic).
- **Session ID threading** — each CLI invocation generates a session ID that
  groups all events from that run.

### Changed
- **Extraction pipeline** now emits `extract.extraction.completed` and
  `extract.extraction.failed` events.
- **Vocabulary pipeline** now emits `extract.vocabulary.created`,
  `extract.vocabulary.updated`, and `build.taxonomy.built` events.
- **Matrix builder** now emits `build.matrix.built` events.
- **Acquire commands** (seed, arxiv, file, openalex) now emit `ingest.*` events.
- **`extract_papers()`**, **`build_vocabulary()`**, **`build_matrix()`**, and
  **`record_version()`** accept optional `session_id` parameter.

## 0.5.0 (2026-03-29)

### Breaking Changes
- **Unified vocabulary replaces all taxonomy tables** — `architecture_slots`,
  `architecture_variants`, `architecture_variants_vec`, `agentic_patterns`,
  `agentic_patterns_vec` tables removed. Architecture data stays in
  `architecture_extractions` with canonical slot names. Agentic data stays
  in `agentic_extractions` with a `category` field.
- **HDBSCAN/KMeans removed** — No more clustering. All taxonomy building
  uses vocabulary-based guided extraction.
- **`hdbscan` dependency removed** from pyproject.toml.
- **`taxonomy` config section removed** — `target_arch_variants`,
  `target_agentic_patterns`, `min_cluster_size` no longer exist.

### Added
- **Architecture slot vocabulary** — 10 seed slots (Attention Mechanism,
  FFN, Positional Encoding, etc.) as `kind="arch_slot"` in vocabulary.
- **Agentic category vocabulary** — 6 seed categories (Reasoning, Planning,
  Tool Use, etc.) as `kind="agentic_category"` in vocabulary.
- **`category` field** on `agentic_extractions` — LLM assigns category
  during extraction using guided vocabulary.
- **`new_concepts` field** (JSON dict) on all extraction tables — maps each
  `NEW:` concept name to a one-line description. Replaces the old shared
  `new_concept_description` string field.
- **Hybrid search** — FTS5 keyword + sqlite-vec vector search combined via
  Reciprocal Rank Fusion (RRF) for concept resolution in `explain`.
- **LLM candidate selection** — `explain` presents top 3 hybrid search
  candidates to the LLM, which picks the best match for the user's query.
- **Kind-specific explain** — `explain` produces context-appropriate
  explanations for all 4 vocabulary kinds (tradeoff graph for parameters/
  principles, variant listing for arch slots, pattern listing for categories).
- **Schema migrations** — `_COLUMN_MIGRATIONS` in `store.py` adds missing
  columns to existing tables on upgrade via `ALTER TABLE`.
- **`json_repair`** dependency for robust parsing of malformed LLM JSON.

### Changed
- **`build_taxonomy` simplified** — single `build_vocabulary()` call replaces
  three separate builders (tradeoff + architecture + agentic).
- **Serve layer** — architecture/agentic queries use extraction tables directly
  instead of taxonomy tables. LLM-based slot/category identification replaces
  vector search.

### Removed
- `taxonomy/clusterer.py` (HDBSCAN/KMeans clustering)
- `taxonomy/labeler.py` (LLM cluster labeling)
- `ArchitectureSlot`, `ArchitectureVariant`, `AgenticPattern` models
- `hdbscan` dependency

## 0.4.0 (2026-03-29)

### Breaking Changes
- **Vocabulary replaces parameters/principles tables** — The `parameters`, `principles`, `parameters_vec`, and `principles_vec` tables are removed. All tradeoff concepts are now stored in a unified `vocabulary` table with text IDs (slugs). Existing databases are not compatible; run `lens vocab init` then re-extract.
- **Matrix cells use text IDs** — `improving_param_id`, `worsening_param_id`, and `principle_id` in `matrix_cells` changed from INTEGER to TEXT (vocabulary slugs).
- **API signatures changed** — `build_matrix()`, `get_ranked_matrix()`, serve layer functions, and ideation functions no longer take `taxonomy_version` parameter. `list_parameters()`/`list_principles()` no longer take `taxonomy_version`.
- **Config keys removed** — `taxonomy.target_parameters` and `taxonomy.target_principles` no longer exist (no clustering for tradeoffs).

### Added
- **Guided extraction** — The extraction prompt now includes a canonical vocabulary of parameters and principles. The LLM uses exact names from the vocabulary instead of free-text, eliminating the need for clustering to normalize tradeoff concepts.
- **Canonical vocabulary** — New `vocabulary` table with 12 seed parameters and 12 seed principles, each with descriptions and embeddings. Managed via `lens vocab init`, `lens vocab list`, `lens vocab show`.
- **NEW: concept auto-acceptance** — When the LLM encounters a concept not in the vocabulary during extraction, it prefixes with `NEW:` and provides a description. These are auto-accepted into the vocabulary with `source: "extracted"`.
- **Evidence & novelty scoring** — Each vocabulary entry tracks `paper_count`, `avg_confidence`, and `first_seen` date. Evidence strength and novelty are orthogonal signals for downstream consumers.
- **`new_concept_description` field** — Added to `tradeoff_extractions` for LLM-proposed concept descriptions.

### Changed
- **`build_taxonomy()` split into three functions** — `build_tradeoff_taxonomy()` (vocabulary-based, no clustering), `build_architecture_taxonomy()` (unchanged clustering), `build_agentic_taxonomy()` (unchanged clustering).
- **Matrix uses direct vocabulary lookup** — No more `raw_strings` mapping. Extraction values are canonical names, looked up directly in the vocabulary.
- **Serve layer queries vocabulary** — `explorer.py`, `analyzer.py`, `explainer.py` all query `vocabulary` table filtered by `kind` instead of separate `parameters`/`principles` tables.
- **Ideation uses vocabulary_vec** — Cross-pollination computes parameter similarity from `vocabulary_vec` embeddings.

### Removed
- `parameters` and `principles` tables (replaced by `vocabulary`)
- `parameters_vec` and `principles_vec` virtual tables (replaced by `vocabulary_vec`)
- `Parameter` and `Principle` Pydantic models (replaced by `VocabularyEntry`)
- HDBSCAN/KMeans clustering for tradeoff taxonomy (kept for architecture/agentic)
- `_build_string_to_id_map()` in matrix.py

## 0.3.0 (2026-03-28)

### Breaking Changes
- **SQLite replaces LanceDB** — Database migrated from LanceDB to SQLite + sqlite-vec. Existing `.lance` databases are not compatible; run `lens init --force` to create a new database.
- **Polars removed** — All analytics now use SQL queries and plain Python. Polars is no longer a dependency.
- **Config restructured** — Embedding config moved from `taxonomy.embedding_provider/model/dim` to dedicated `embeddings.provider/model/dimensions/api_base/api_key` section.

### Added
- **Architecture Catalog** — Property-based comparison of LLM architecture variants organized by slot (attention, positional encoding, FFN, etc.). Browse with `lens explore architecture`.
- **Agentic Pattern Catalog** — Patterns organized by emergent categories discovered from data (not a fixed enum). Browse with `lens explore agents`.
- **Architecture timeline** — Chronological view of variants by paper date via `lens explore evolution`.
- **Architecture/agentic analysis** — `lens analyze --type architecture` and `--type agentic` for vector search against variants and patterns.
- **Cloud embedding support** — Configurable embedding provider (`local` or `cloud`) with independent API base/key from LLM endpoint.
- **Gateway mode** — LLM backend works with any OpenAI-compatible endpoint via `llm.api_base` config. No litellm required.
- **Cosine distance** for all vector search (sqlite-vec `distance_metric=cosine`).
- **Parameterized SQL queries** everywhere — eliminates SQL injection risk (replaces manual `escape_sql_string`).
- **Dependabot** enabled for weekly dependency vulnerability scanning.

### Changed
- **litellm is now optional** — Install with `uv add lens[litellm]` for multi-provider routing. Core dependency is the lightweight `openai` SDK.
- **Models are Pydantic BaseModel** — No longer coupled to LanceDB's LanceModel. Validation only.
- **Auto-increment IDs** — Replaced fragile offset-based ID allocation with `MAX(id) + 1` pattern.
- **Pre-commit hooks** — Switched from `pre-commit` to `prek` (Rust-based, faster, no Python runtime needed).
- **ty type checker** — All false positives resolved properly (12 of 19 fixed at source, 7 genuinely unfixable from upstream).

### Fixed
- OpenAlex enrichment now persists data back to database (was silently a no-op).
- LLM client raises `ValueError` on null content instead of crashing callers.
- XML ParseError handled in arxiv parser (rate-limit pages no longer crash pipeline).
- `find_sparse_cells` now surfaces zero-evidence gaps (most interesting research gaps).
- Seed/semantic scholar retry on HTTP 429 (rate limit).
- PDF ingestion uses file modification time instead of hardcoded date.
- Narrowed exception handling from bare `Exception` to specific types.
- ArXiv API switched from HTTP to HTTPS.

### Removed
- `lancedb` dependency
- `polars` dependency
- `pandas` dependency
- `_TableWrapper`, `_DatabaseWrapper` wrapper classes
- `escape_sql_string` utility (replaced by parameterized queries)
- Offset-based ID allocation (`version * 100000 + offset`)

## 0.2.0 (2026-03-28)

### Added
- Cloud embedding provider support via litellm.
- Configurable `EMBEDDING_DIM` constant (was hardcoded 768).
- Gateway mode: `llm.api_base` config for OpenAI-compatible endpoints.
- litellm moved to optional dependency.

## 0.1.0 (2026-03-21)

### Added
- Initial implementation of contradiction matrix pipeline.
- Acquire pipeline: arxiv, OpenAlex, Semantic Scholar, seed papers, PDF ingestion.
- Extract pipeline: LLM-based tradeoff/architecture/agentic extraction.
- Taxonomy pipeline: HDBSCAN clustering + LLM labeling.
- Knowledge structures: contradiction matrix construction.
- Serve pipeline: analyze (tradeoff resolution), explain (concept education), explore (browsing).
- Monitor pipeline: acquire-extract-ideate cycle with gap analysis.
- CLI via Typer with all subcommands.
- 10 curated seed papers.
