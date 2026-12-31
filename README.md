# Dataset Quality Auditor

A free, local dataset health auditor built with **FastAPI** and **React**. Upload a CSV to inspect missing values, class imbalance, duplicates, label noise, semantic conflicts, schema violations, outliers, and column profiles — plus preview safe cleanup steps without modifying your original file.

---

## What It Does

- **Tabular Audit** — missing values (blanks count as missing), class distribution, imbalance ratio, and **ID-aware duplicate detection** (unique ID columns are ignored only when ≥ 90% unique).
- **Text NLP Audit** — runs locally with `all-MiniLM-L6-v2` embeddings:
  - **Label noise**: out-of-fold logistic regression with a learnability guard for unlearnable labels.
  - **Semantic inconsistencies**: near-duplicate texts with conflicting labels.
  - **Spurious correlations**: chi-square tokens over-represented in each class (HTML stripped).
  - **Domain suitability** *(optional)*: compares dataset topics to your project intent.
  - Full Audit only (not used with a separate test CSV or split column): works without a text column by serializing row features (marked low confidence and excluded from the grade).
- **Text Duplicates & Train/Test Leakage** — separately reports exact, normalized, and embedding near-identical wording pairs (cosine ≥ 0.92). Supports an optional test CSV or split column under **Advanced**; keeps duplicate groups together in cross-validation folds.
- **Schema Validation & Outliers** — inferred patterns never trigger errors; confirmed JSON rules under **Advanced** report violations and warn (`column_not_found`) on missing non-required columns. Flags numeric and text-length 1.5xIQR outliers for review without altering rows.
- **Data Profiling** — read-only per-column stats (types, missing/distinct counts, top values, numeric quartiles/std/zeros/negatives/non-finite counts, text lengths).
- **Non-Destructive Fix Preview** — simulates trimming whitespace, dropping ID-aware duplicates, filling missing values (`median`/`mode`/`constant`), dropping missing rows, or dropping high-missing columns on a **copy**, with before/after counts and an optional separate `cleaned_preview.csv` download. The original upload is never modified.
- **Ask Your Dataset** — hybrid **Qdrant** vector + pure-Python **BM25** search reranked locally with `ms-marco-MiniLM-L-6-v2`, with a relevance cutoff (`MIN_RERANK_LOGIT = -5.5`, cosine fallback `0.25`) so off-topic queries don't return weak filler rows. Cleans `<br />` tags, hides duplicate results, and shortens long rows with **Show more**.
- **Clear, Minimal Dashboard** — finding-first score cards with consistent `rows checked` counts, short warnings only on affected cards, hidden empty/zero-count sections, collapsible review panels, CRITICAL train/test leakage issues, friendly HTTP `413` upload errors, and **real per-check SSE progress** during full audits.

---

## Quick Start

### Prerequisites
- Python 3.10+ (tested on 3.11 / 3.13)
- Node.js `^20.19.0` or `>=22.12.0`
- ~500 MB disk space for locally cached Hugging Face weights (`all-MiniLM-L6-v2`, plus `ms-marco-MiniLM-L-6-v2` on first search). For offline runs after caching, set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.

### 1. Start Backend
```powershell
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```
Runs at `http://localhost:8000` (API docs at `http://localhost:8000/docs`).

### 2. Start Frontend
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173/workspace` (landing page at `/`).

### 3. Run Tests & Lint
```powershell
python -m pytest backend\tests benchmarks -q
npm --prefix frontend run lint
npm --prefix frontend run build
```

> Pytest mocks the embedding model; run a live audit in the UI to verify real model behavior.

---

## Usage

1. **Upload** a `.csv` file (max **20 MiB** by default; configurable via `MAX_UPLOAD_SIZE_BYTES` and `UPLOAD_TTL_SECONDS`, default 24 hours idle retention).
2. **Choose a mode**: **Tabular Auditor**, **Text NLP Auditor**, or **Full Dataset Audit**. Label and text columns are auto-suggested from the first 1,000 rows.
3. *(Optional)* Enter **Project Intent** (describe your data *domain*, e.g. `"movie reviews"`), or open **Advanced** for confirmed schema rules JSON, a separate test CSV, or a train/test split column.
4. **Run** the audit. Full audits stream real per-check progress (`5% → 15% → 30% → 40–80% → 85/90% → 94% → 100%`).
5. **Review** the score ring, finding-first metric cards, issues (including any CRITICAL train/test leakage), collapsible schema/outlier/profile panels, non-destructive **Fix preview**, JSON report download, and **Ask your dataset** search.

---

## API Reference

All routes are prefixed with `/api`.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/upload` | Upload CSV, store in memory by UUID, return columns + inferred text/label |
| `POST` | `/audit` | Tabular audit (includes `schema_validation`, `outliers`, `profile`) |
| `POST` | `/audit/text` | Text NLP audit (includes `duplicate_analysis`, `train_test_leakage`, `check_confidence`) |
| `POST` | `/audit/full` | Combined full audit (`HealthScoreReport` JSON) |
| `POST` | `/audit/full/stream` | Full audit over Server-Sent Events (real per-check progress + final JSON report) |
| `POST` | `/audit/preview-fixes` | Read-only before/after preview of cleanup operations on a copy |
| `POST` | `/audit/preview-fixes/export` | Download a separate `cleaned_preview.csv` (original upload unchanged) |
| `POST` | `/chat` | Search indexed dataset rows (`matches: [{text, score, row_index}]`) |

---

## Scoring & Grades

`Overall = 100 − (missing + balance + duplicates + label noise + semantic penalties)`

| Dimension | Penalty Formula | Max Deduction |
|---|---|---|
| Missing values | `avg_missing% × 0.20` | 20 |
| Class balance | By imbalance ratio (≤1.5: 0, ≤3: 5, ≤5: 12, ≤10: 18, >10: 20) | 20 |
| Duplicates | `duplicate% × 0.15` | 15 |
| Label noise | `(100 − label_noise_score) × 0.25` | 25 |
| Semantic consistency | `(100 − semantic_score) × 0.20` | 20 |

| Score | Grade | Notes |
|---|---|---|
| ≥ 90 | A | Capped at C if any scored dimension ≤ 60 |
| ≥ 75 | B | Capped at C if any scored dimension ≤ 60 |
| ≥ 60 | C | Moderate issues |
| < 60 | D | Critical issues |
| — | `Incomplete` | Shown when a required check fails/skips or a requested optional check fails. Skipped optional checks (`domain_relevance`, `train_test_leakage`) do **not** mark the grade `Incomplete`. |

### Sampling Caps
- Semantic inconsistency pairs: **5,000 rows**
- Label noise detection & score: **2,000 rows**
- Semantic consistency score: **2,000 rows**
- Domain suitability: **50 rows**

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python, FastAPI, Uvicorn, Pydantic v2 |
| Data & ML | Pandas, NumPy, scikit-learn, Sentence-Transformers (`all-MiniLM-L6-v2`), CrossEncoder (`ms-marco-MiniLM-L-6-v2`) |
| Search | Qdrant (in-memory) |
| Frontend | React 19, Vite, Axios, Recharts |
| Streaming | Server-Sent Events (SSE) |

No paid APIs or hosted inference services are used.

---

## Project Structure

```text
dataset-quality-auditor/
├── README.md
├── backend/
│   ├── main.py                         # FastAPI app, CORS, lifespan warmup, cleanup task
│   ├── storage.py                      # In-memory UUID store, 20 MiB cap, TTL, leasing
│   ├── requirements.txt
│   ├── routers/
│   │   ├── tabular.py                  # /upload, /audit, /audit/preview-fixes, /export
│   │   ├── text.py                     # /audit/text
│   │   ├── full_audit.py               # /audit/full, /audit/full/stream
│   │   └── chat.py                     # /chat
│   ├── schemas/                        # Pydantic request/response models
│   ├── services/                       # Pure Python services (no FastAPI imports)
│   │   ├── tabular_service.py          # Tabular audit & ID-aware duplicates
│   │   ├── validation_service.py       # Confirmed schema rules, warnings & outliers
│   │   ├── profiling_service.py        # Read-only per-column profiling
│   │   ├── fix_preview_service.py      # Non-destructive cleanup preview & export
│   │   ├── text_service.py             # Embeddings, noise, consistency, leakage, domain
│   │   ├── confidence_service.py       # Per-check confidence metadata
│   │   ├── schema_service.py           # Upload column auto-detection
│   │   ├── scorer.py                   # Health score & grade calculation
│   │   ├── advisor.py                  # Prioritized issues & remediation plans
│   │   └── rag_service.py              # Hybrid Qdrant + BM25 search, reranking & cutoff
│   └── tests/                          # Unit & router tests (82 total with benchmarks/)
├── benchmarks/                         # Label-noise & performance benchmarks + reports
└── frontend/
    └── src/
        ├── App.jsx                     # Routes (/ and /workspace), upload/audit state
        ├── services/api.js             # Axios + SSE client
        └── components/
            ├── UploadBox.jsx
            ├── AuditForm.jsx           # Mode, columns, intent, closed Advanced section
            ├── DynamicLoader.jsx       # Real SSE progress bar
            ├── HealthDashboard.jsx     # Ring, finding-first cards, issues, download
            ├── ResultsPanel.jsx        # Tabular & text audit results
            ├── SchemaAndOutlierSummary.jsx
            ├── DuplicateAnalysisSummary.jsx
            ├── DataProfilePanel.jsx
            ├── FixPreviewPanel.jsx
            └── DatasetChat.jsx
```

---

## Known Limitations

- **Many-class label noise**: the 20-class benchmark (`twenty_newsgroups`) flagged 24.5% of clean rows at the `0.25` cutoff. Affected cards show a low-confidence warning at ≥ 10 classes.
- **No paraphrase duplicate detection**: embedding matches (cosine ≥ 0.92) detect near-identical wording, not paraphrases.
- **Local model downloads on cache miss**: `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2` run locally once cached, but fetch from Hugging Face Hub on first run unless `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` are set.
- **In-memory only**: uploaded CSVs and the Qdrant/BM25 index reset on server restart.
- **Local dev setup**: no auth/rate limiting; API URL (`localhost:8000`) and CORS ports (`5173`/`5174`) are hard-coded.
- **Scope**: CSV files and single-label classification only. Large text checks use stratified sampling (see caps above).
- **Domain suitability** compares topics, not tasks.
- **Chat indexing delay**: rows appear in search only after background embedding finishes.

---

## Future Work

- Dataset drift comparison between two datasets.
- Paraphrase-aware duplicate detection.
- Before/after health score preview in Fix Preview, plus one-click export of flagged rows.
- Multi-format support (Excel, JSONL) and persistent local audit history (SQLite).
