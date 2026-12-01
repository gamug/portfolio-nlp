# portfolio-nlp

The financial-news NLP layer of the Portfolio Thesis, extracted from
[`portfolio-data-mining`](https://github.com/gamug/portfolio-data-mining). It reads the article text that repo
crawls (the SOURCE store, read-only) and writes its results to its own RESULTS store. There is no scraper here.

**Two pipelines live here, one replacing the other** (full detail: `docs/modules/news-nlp.md`):

- **The stepped pipeline (Work item 18; `.specify/memory/PLAN.md` D39, D40), the current approach.** It works on
  unique article bodies, decides what each body is about before anything reads it for a company, and runs one
  tracked, idempotent command per step (`cli/news_nlp_steps.py`).

  State on 2026-11-12:

  | Step | What it does | Model | Table | State |
  |---|---|---|---|---|
  | 1.1 scope | `single`, `multi`, `sector` or `out_of_scope` from the title and the first 800 characters | `gamug/deberta-v3-news-scope-nli` (pinned, public) | `body_scope` | built; ran on the corpus |
  | 1.2 cut | cuts a `multi` round-up into sub-news | the `units` extractor, reading `units5` (attribution checkpoint: private Hub copy `gamug/FinBERT-news-attribution@436ad700`; the pin is `config/attribution_model.json`) | `sub_news` | built and run: `units5-d3e2cbfa830e`, 161,574 sub-news of 30,305 bodies; `units5` is final (owner 2026-11-12); faithful 84.6% on all 143 marked pieces, below the 80% bar by its interval, 89.1% without the 15 pieces scoped wrongly (`docs/scope_training.md` §8.3) |
  | 2 summary | summarises a text over 2,000 characters, keeps a shorter one as it is | DeepSeek through an API by default (T-206; `--summariser local`: `sshleifer/distilbart-cnn-12-6`, pinned) | `news_summary`, `news_summary_call` | built; corpus run pending |
  | 3 companies | NER, universe tickers, the main company of each text | `gamug/sec-bert-finer-ord-ner` + `gamug/deberta-v3-company-relevance` (private, not pinned) | `news_company` | pending |
  | 4 sector | the GICS sector of a `sector` body, then its summary | to be chosen | | pending |
  | 6 sentiment | per text and main company | `gamug/FinBERT-company-sentiment` + relevance stack (private, not pinned) | `news_sentiment` | pending |
  | 7 category | per text and main company, the D15 taxonomy (`docs/category-taxonomy.md`) | the entailment fine-tune `category-entailment-single-12`, 12 labels, **pinned although the 80% bar is not met** (54.1% held-out; `docs/category_step.md`, `docs/category_training.md`) | `news_category` | built, provisional |
  | 8 snapshot | one row per (text, main company), or per `sector` text: publication date, title, text, category, sentiment; always idempotent (`--reset` rebuilds) | none (a join) | `news_snapshot` | built (T-195; `docs/snapshot_steps.md`); not run on the corpus |
  | 9 period summary | every 21 days from 2022-01-03 at 15:00 `BATCH_TIMEZONE`: counts per company and category (total, neutral, positive, negative; four weak categories counted as `other`), and per sector summed from the companies (no LLM) | none (counts) | `period_run`, `period_summary`, `period_item`, `sector`, `company_sector` | built (T-196; `docs/snapshot_steps.md`); not run on the corpus |

- **The v1 chain is removed from the code (T-220, PR B).** Its pipeline, API, CLI, evaluation stages and tests are gone; its tables (`article_sentiment`, `article_entities`, `article_category`, `article_summary`, `sector_summary`, and the legacy `eval_judgement`) were dropped from the working database on 2026-11-18 by `depurate_db` (`docs/db_depuration_plan.md`), after a verified backup, and `init_schema` no longer creates them. Recover the code from git history if it is ever needed.

The models of the stepped pipeline are measured on gold sets the owner tagged (`docs/gold_datasets.md`); LLMs only
label and evaluate, they never run inside the pipeline.

## Setup

```bash
uv sync
cp .env.example .env          # then set DATABASE_URL (+ SOURCE_DATABASE_URL to run the pipeline)
uv run pre-commit install --hook-type pre-commit --hook-type commit-msg --hook-type pre-push
uv run python -m setup            # download the HF models
```

Opening the repo in the provided **Dev Container** (`.devcontainer/`) also bind-mounts a shared
`thesis` data directory at `/workspaces/thesis`. Two pieces of configuration:

- `.env` (repo root, git-ignored; `cp .env.example .env`) is passed to the container with
  `docker run --env-file` (`runArgs` in `devcontainer.json`), so its variables are set in the dev shell
  without `export`. The file must exist before the container is created, and its values must be plain
  `KEY=value` (no quotes, no `export`). Paths in it use the in-container layout
  (`/workspaces/thesis/...`). Optionally set `HF_TOKEN` there: a read token avoids anonymous rate limits
  in `python -m setup`; a write-scope token is required by `scripts/publish_*.py`. After editing it, run
  **Dev Containers: Rebuild Container**.
- **`THESIS_HOST_DIR`** — host path of the shared `thesis` data directory, bind-mounted at
  `/workspaces/thesis`. The `mounts` entry is resolved on the host before the container exists
  (`${localEnv:THESIS_HOST_DIR}`), so it must be set in your **host environment** (shell profile or OS
  environment variables, read before VS Code launches) — `.env` cannot provide it. E.g.
  `export THESIS_HOST_DIR=/Users/you/thesis` or, on Windows, `setx THESIS_HOST_DIR D:\thesis`. This
  variable name is shared across the sibling `portfolio-*` repos that mount the same directory.

### Docker

One `Dockerfile`, two targets (the header of the file has the commands):

- **`dev`** is what the Dev Container builds (`.devcontainer/devcontainer.json`, `build.target`): Python 3.12,
  uv, git and gh. The repo is mounted, not copied; `scripts/init.sh` syncs the dependencies and installs the
  three pre-commit hook types.
- **`app`** is the pipeline API (`apps/pipeline_api.py`, port 8003, healthcheck on `/health`; no authentication: keep the port private) and the batch CLIs
  (`news_nlp_steps.py`) with the locked dependencies baked in. It never contains `.env`:
  pass it with `--env-file .env` (plain `KEY=value`, no quotes, no `export`), mount the thesis directory at
  `/workspaces/thesis` so `DATABASE_URL` / `SOURCE_DATABASE_URL` resolve, and mount a volume at `/models/hf`
  (`HF_HOME`) to keep the downloaded models. `--gpus=all` is optional: without it torch runs on CPU, so check
  with `python -c "import torch; print(torch.cuda.is_available())"`.
- Python and uv versions live in four places that must agree: `.python-version`, `requires-python`, the
  Dockerfile's `PYTHON_IMAGE` (pinned by digest; the build checks the minor version) and `UV_VERSION`.
  The `Docker` workflow builds both targets when one of those files changes.

## Developer setup

What a new partner needs to run the pipeline on their own machine, and how to check that it works.

### 1. System requirements

- **Python 3.12** (`.python-version`; `requires-python = ">=3.12,<3.13"`).
- **uv**, the package manager. `uv.lock` is committed; install with `uv sync --frozen` to get exactly the locked versions.
- **git**. The Dev Container also needs the GitHub CLI (`gh`), which the `dev` Docker target installs.
- **Git access to the repo**, and **the two SQLite databases** (below). They are not in git; get them from the owner.
- **Optional: an NVIDIA GPU with CUDA.** torch comes from the cu124 wheel index (`[tool.uv.sources]`). Without a GPU everything runs on CPU, only more slowly.
- **Disk and network.** The four Hugging Face models are downloaded once by `python -m setup`, and the SOURCE database is large (about 2.3 GB at the time of writing), so check the free space first.

### 2. The two databases

| Store | Variable | Needed for | Notes |
|---|---|---|---|
| RESULTS (read/write) | `DATABASE_URL` | every run | Unset defaults to `<repo>/data/nlp.db`. |
| SOURCE (read-only) | `SOURCE_DATABASE_URL` | the text steps: scope, cut, summary, companies, sentiment, category | Must have `articles.body_text` (the crawl DB, `urls.db`). Not needed for the snapshot and period steps or the serving endpoints. |

A text step with `SOURCE_DATABASE_URL` unset or without `body_text` fails fast (`require_source_text`) instead of running on empty input.

### 3. Environment variables

Put them in a `.env` file at the repo root (git-ignored), created from the template: `cp .env.example .env`. Rules:

- Plain `KEY=value`: no quotes, no `export`.
- Relative paths resolve against the **current directory**, not the repo root. Write absolute paths. The template's paths (`/workspaces/thesis/...`) are for the Dev Container; on a native machine, change them to your own paths.
- A variable already set in the shell wins over `.env`.
- Never commit `.env` or a real key. `.env.example` holds placeholders only.

| Variable | Required | Default | What it does |
|---|---|---|---|
| `DATABASE_URL` | recommended | `<repo>/data/nlp.db` | RESULTS store. |
| `SOURCE_DATABASE_URL` | for the text steps | none | SOURCE store (`urls.db`). |
| `LLM_API_KEY` | for the default summary step and the judge | empty | API key of the OpenAI-compatible endpoint. The summary step (step 2) calls DeepSeek by default. |
| `LLM_MODEL` | no | `deepseek-chat` | Model name for the summary and the judge. |
| `LLM_URL` | no | `https://api.deepseek.com` | Endpoint of the LLM. |
| `SUMMARY_LLM_API_KEY`, `SUMMARY_LLM_MODEL`, `SUMMARY_LLM_URL` | no | fall back to the `LLM_*` values | Separate summariser. A new `SUMMARY_LLM_*` value starts a new summary revision. |
| `HF_HOME` | no | the platform Hugging Face cache | Where `python -m setup` stores the models. |
| `HF_TOKEN` | no | none | Read token lifts anonymous download limits. A write token is needed only by `scripts/publish_*.py`. |
| `MLFLOW_TRACKING_URI` | no | `./mlruns` | Where eval runs are logged (`uv run mlflow ui` to browse). |
| `BATCH_TIMEZONE` | no | `America/New_York` | Time zone of the 15:00 cut of the period summary. |
| `PIPELINE_API_MAX_CALLS`, `PIPELINE_API_MAX_CONCURRENCY` | no | `5000`, `16` | Limits for the pipeline API. |

The LLM variables are for the summary step and the evaluation only. The models of the pipeline itself are local and never call an LLM (see the intro).

Dev Container only: `THESIS_HOST_DIR` is set in your **host** environment, not in `.env`, because the mount is resolved before the container exists (see "Setup" above).

### 4. Set up

**Option A: Dev Container (recommended).** Install Docker and the VS Code Dev Containers extension, then:

1. Set `THESIS_HOST_DIR` in your host environment to the folder that holds `nlp.db` and `urls.db`.
2. Create `.env` from `.env.example` **before** you open the container, and set the paths.
3. Open the repo and run **Dev Containers: Reopen in Container**. `scripts/init.sh` runs once: it does `uv sync --frozen --group dev`, installs the pre-commit hooks and installs the Claude Code CLI.
4. Run `uv run python -m setup` inside the container to download the models.

If you change `.env` later, run **Dev Containers: Rebuild Container**.

**Option B: native (Linux, macOS, or Windows with WSL2).**

```bash
git clone https://github.com/gamug/portfolio-nlp.git && cd portfolio-nlp
uv sync --frozen --group dev
cp .env.example .env                # then set absolute paths for DATABASE_URL and SOURCE_DATABASE_URL
uv run pre-commit install --hook-type pre-commit --hook-type commit-msg --hook-type pre-push
uv run python -m setup              # downloads the four models into HF_HOME
```

### 5. Check that it works

```bash
uv run pytest                                              # hermetic: no network, no GPU, no real databases
uv run python -c "import torch; print(torch.cuda.is_available())"   # False is fine on CPU
uv run cli/news_nlp_steps.py --step scope --status         # needs DATABASE_URL; prints the state of the step
```

If `pytest` passes, the code and its dependencies are fine. The last command shows whether the RESULTS database is reachable. A text step run without `SOURCE_DATABASE_URL` will stop with a clear error.

### 6. Common problems

- **The Dev Container does not see `.env`.** It must exist before the container is created. Create it, then rebuild.
- **`SOURCE_DATABASE_URL` error on a text step.** Set it to the `urls.db` path, absolute.
- **Model download is slow or rate-limited.** Set `HF_TOKEN` to a read token and run `python -m setup` again.
- **`torch` reports no CUDA.** That is expected on a machine without an NVIDIA GPU. The pipeline still runs on CPU.
- **A relative path points to the wrong file.** Relative paths resolve against the directory you run the command from. Use absolute paths.

## Run

```bash
# the stepped pipeline, one step per command (each takes --limit N and --status)
uv run cli/news_nlp_steps.py --step scope --limit 500
uv run cli/news_nlp_steps.py --step cut --limit 500                       # prints its reading and revision first
uv run cli/news_nlp_steps.py --step summary --items single                # single bodies
uv run cli/news_nlp_steps.py --step summary --cut-revision <cut revision> # sub-news of a named cut
uv run cli/news_nlp_steps.py --step cut --status

# the same steps, the whole pipeline and the stage models as a service (T-219, `docs/pipeline_api.md`)
uv run apps/pipeline_api.py            # FastAPI -> http://127.0.0.1:8003/docs
```

Every command that reads article text needs `SOURCE_DATABASE_URL` set to a database with `articles.body_text`
(`docs/db-topology.md`). The steps' run rules: `docs/scope_training.md` §8 (scope and cut), `docs/summary_step.md`, `docs/companies_step.md`.

## Test / lint

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy --config-file=.code_quality/mypy.ini
uv run pre-commit run --all-files
```

## Database

Two-tier (see `docs/db-topology.md`):

- **`DATABASE_URL`** — the RESULTS store: the stepped pipeline's tables (`body_scope`,
  `sub_news`, `news_summary`, `pipeline_step_state`, and the ones its pending steps will write) and a
  `body_text`-free `articles` subset. A filesystem path; unset defaults to `data/nlp.db` under the repo root.
  Working file: `D:\thesis\data\nlp.db`.
- **`SOURCE_DATABASE_URL`** — the read-only SOURCE store, which must have `articles.body_text` (the crawl DB
  `urls.db`). **Required** by everything that reads text: the steps, and the v1 sentiment / NER / category /
  `c_summary` stages; it is ATTACHed read-only and never written. Not needed for the serving and query endpoints or
  the v1 `sector_summary` stage.

A run reads text from SOURCE and writes results, plus a lean `articles` row per article it used, into RESULTS, so the
RESULTS store stays self-consistent with no separate migration step. The steps read every properly fetched article,
`ok` and `quarantined` (a quarantined pair is a verdict on the company tag, not on the article; PLAN D36); the v1
chain reads `ok` only. (The first results were backfilled once from `urls.db`; see
`docs/legacy/migration-2026-09-01.md`.)

**Upgrading:** the old single-knob recipe (`DATABASE_URL=urls.db` to run,
`DATABASE_URL=nlp.db` to serve) now errors on a run — set
`SOURCE_DATABASE_URL=…/urls.db` **and** `DATABASE_URL=…/nlp.db` instead. Serving
is unchanged. Full table in `docs/db-topology.md` ("Upgrading from the
single-`DATABASE_URL` setup").

## Documentation

`docs/modules/news-nlp.md` (the module), `docs/db-topology.md` (databases), `docs/scope_training.md`,
`docs/extractor_training.md`, `docs/summary_step.md`, `docs/companies_step.md`, `docs/sentiment_training.md` (the models of the steps),
`docs/gold_datasets.md` and `docs/labelling-spec-v2.md` (the owner's gold sets and tagging rules),
`docs/category-taxonomy.md` (the D15 labels), `docs/evaluation.md` (the LLM-as-judge evaluation of the v1 stages).
What is out of scope or deprecated is in `docs/legacy/`. The project's rules and plan are in `.specify/memory/`.
