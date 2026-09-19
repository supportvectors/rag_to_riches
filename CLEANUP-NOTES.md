# Day-1 cleanup — 2026-08-21

Fall-readiness pass on `rag_to_riches`. Nothing pedagogical was removed; the ladder (basic_rag → text_only_search → multimodal_search → Animals) is now named and ordered in the README.

## Edited

| File | Change |
|---|---|
| `README.md` | Four-rung ladder table at the top; run commands for each rung; note that large assets are downloaded, not cloned; learning path now says "ladder first, `animals.py` last"; stale closing line replaced. |
| `src/rag_to_riches/start_simply/basic_rag.py` | Commented as rung 1; index is now **persisted** under `storage/starter` and reloaded on later runs (the old comment said "make sure the index is persisted!" but it wasn't); two questions kept, the unanswerable one called out explicitly. |
| `src/rag_to_riches/search_basics/text_only_search.py` | `client.recreate_collection()` (deprecated in qdrant-client) → `collection_exists`/`delete_collection`/`create_collection`; teaching comments on the similarity matrix and a step 6 prompt to try an out-of-corpus query. |
| `docs/notebooks/examples/lesson-2.ipynb` | Was one markdown line + cells. Now a narrated four-step notebook: search → **inspect the context** → generate (structured fields shown) → **the probe** (a question the corpus cannot answer) → `score_threshold` knob → takeaways. Setup cells unchanged. **Not executed here** (needs the venv + API key); please run once before class. |
| `docs/start_simply/index.md` | Described a `BasicRAG` class that never existed; rewritten to describe the actual script. |
| `config.yaml` | `cohort: Fall 2026`; `paths.data` was a hard-coded `/Users/asifqamar/...` → `.` (repo root) with a comment. |
| `sample.env` | Hard-coded personal paths → `/path/to/rag_to_riches` placeholder with `${BOOTCAMP_ROOT_DIR}` reuse; copyright year. |
| `src/rag_to_riches/downloader/unsplash.py` | Hard-coded personal `data_dir` → `config["paths"]["data"]/data`. |
| `data/starter/README.md` | Was empty; now says what the PDF is for. |
| `.gitignore` | Adds `site/`, checkpoints, `*-backup.ipynb`, the 52 MB embeddings pickle, `data/photos/`, the zip, the 27 MB Greek PDF, `storage/`, coverage/cache residue, `.claude/settings.local.json`. |

## Untracked from git (files left on disk)

Run on your machine if not already done — these were **tracked** and are why the clone is slow:

```bash
git rm -r --cached site/ docs/notebooks/examples/.ipynb_checkpoints/ \
  docs/notebooks/examples/semantic-search-backup.ipynb \
  unsplash-25k-photos-embeddings.pkl data/Greek-World-3189.pdf .coverage
```

(`git rm --cached` only removes them from the index; nothing is deleted from disk.)

## Things I did NOT do — your call

1. **`.git` is 2.3 GB.** The large files above are in history, so untracking them does not shrink the clone. Two options: (a) `git filter-repo` to purge them from history and force-push (students re-clone); (b) start a fresh `rag_to_riches` repo from the current tree for the fall cohort and archive this one. (b) is simpler and safer.
2. **`docs/notebooks/examples/semantic-search.ipynb` is 70 MB** because its outputs embed the Unsplash image grids. The mkdocs site renders from stored outputs (`execute: false`), so stripping outputs would blank the docs. Left as is; consider re-running it with fewer/smaller images.
3. **`animals.py` is 1,430 lines.** The RAG core is ~150 of them. A `Animals` slimming (move rich display, stats and consistency checks to a helper module) would make rung 4 readable in one sitting, but it touches tests — skipped.
4. **`data/Greek-World-3189.pdf`** is not referenced anywhere in `src/` or the notebooks; it is now ignored and untracked, but still on disk. Delete if it is not needed.
5. **`Untitled.ipynb`, `relu.py`, `relu-resnet.py`** at the repo root look unrelated to the tutorial. Left in place.
6. `pyproject.toml` depends on `svlearn-bootcamp` for `ConfigurationMixin`; fine, but it is the one thing a student outside SupportVectors cannot `uv sync` without access. Worth a sentence in the README if the repo is ever public.
7. The `config.yaml` root is now `.`, which assumes you run from the repo root (all README commands do). If `ConfigurationMixin` resolves relative to `BOOTCAMP_ROOT_DIR` instead of cwd, set that in `.env` (the sample shows how).
