# WHO Epidemiological Column Type Annotator & Symptom Extraction Suite

An end-to-end semantic column type annotation (CTA) and multilingual clinical symptom extraction tool developed for World Health Organization (WHO) epidemiological outbreak line-lists and surveillance tables.

## Key Features

1. **RECA Ensemble with ArcheType-Gemini Hybrid Routing**
   - Uses a 5-member fine-tuned multilingual BERT (`bert-base-multilingual-uncased`) **KREL (RECA)** ensemble over 74 epidemiological semantic classes, enhanced with a table-level greedy soft-penalty heuristic (`default_penalty = 0.05`, `date_penalty = 0.10`).
   - Escalates ambiguous columns to **ArcheType-Gemini** (`src/hybrid_router.py`) based on three triggers:
     1. **Ensemble Disagreement**: Number of distinct answers across the 5 members $N_{\text{diff}} > \tau_{\text{ens}}$.
     2. **Low Confidence**: Maximum softmax probability $p_{\max} < \theta_{\text{conf}}$.
     3. **Weak Domain Classes**: 23 rare/hard epidemiological concepts (`Pathogen`, `Travel_history`, `Date_onset`, etc.).
   - Implements the full **ArcheType-Gemini Prompting Strategy** (`query_archetype_gemini_column` & `query_archetype_gemini_table`):
     - **Column-Wise Strategy** (`prompt_context_insert`): Deterministic rule check (`apply_archetype_basic_rules`), length-sorted label vocabulary, cross-column context samples (`For additional context, here are some entries from other columns in the table: ...`), parallelized column requests, Gemini `v1beta/interactions` API (`thinking_level` support) + exact-model `generateContent` fallback, substring containment matching (`ans_contains_gt` / `gt_contains_ans`), and multi-temperature resampling (`k in range(2, 4)`).
     - **Table-Wise Strategy** (`get_model_table_resp`): Single-shot table prompt marking escalated columns as `[TARGET]` and confident local columns as `[CONTEXT ONLY]`, returning a structured JSON mapping.
   - **Future-Proof Custom Gemini Model Selection**: Type any exact Google Gemini model ID (e.g. `gemini-4-argon`, `gemini-3.5-flash-lite`, `gemini-3.5-pro`, or any future model Google releases) directly in the Web GUI (**⚙ Routing Options → Gemini Model ID**), via `GEMINI_MODEL` in `.env`, or via `--llm-model` in the CLI. Requests are sent strictly to that exact model without silently swapping it out.
   - Includes both **Pareto-Optimal** ($\theta_{\text{conf}} = 0.50, \tau_{\text{ens}} = 2$) and **Max Macro F1** ($\theta_{\text{conf}} = 0.50, \tau_{\text{ens}} = 1$) presets found during cross-validation testing.

2. **Hardware-Friendly Random Forest Substitute**
   - For systems without a dedicated GPU or where full BERT ensembles cannot be run, the repository includes pre-trained **Pruned Random Forest Classifiers** (`checkpoints_rf/`, ~14.3 MB total; 10,004 features: Word TF-IDF + Character 2–4g TF-IDF + Character Ratio features, excluding noisy numerical/date summary statistics).
   - Partitions trees into 5 disjoint sub-forests to support the exact same hybrid routing architecture using its calibrated **Pareto-Optimal** ($\theta_{\text{conf}} = 0.30, \tau_{\text{ens}} = 2$) and **Max Macro F1** ($\theta_{\text{conf}} = 0.55, \tau_{\text{ens}} = 1$) presets, or runs 100% locally in milliseconds (`pure_rf`).

3. **Multilingual Symptom Extraction Pipeline**
   - Automatically detects when a column is named or predicted as `Symptoms`, marks it directly inside the table header as a non-invasive split suggestion, and shows a compact dismissible recommendation strip to jump to or preview it.
   - Combines a **Coded-Data Bypass** (for semicolon/pipe/underscore WHO & TESSy clinical codes), **M2M100-418M** multilingual translation, **HUMADEX/english_medical_ner** with a custom **BIOES full-word span merger**, **SpaCy lemmatization & severity filtering**, and **Fuzzy Clustering (>85% similarity)** to expand messy symptom notes into clean boolean `symptom: <name>` columns.
   - Interactive **in-table side-by-side preview** renders proposed `symptom: <name>` columns right next to the source `Symptoms` column with row-aligned `True`/`False` values, extraction mode badges, unmatched-row inspection, editable column names, and live custom symptom preview. Applying replaces the original `Symptoms` column **in-place** at its exact position in the table (or inserts right beside it when keeping the original).

4. **Clean, Professional Web GUI with Live Progress & Undo (`Ctrl + Z`)**
   - Zero-dependency Python HTTP backend (`app.py`) with asynchronous background jobs, live progress indicators, job cancellation, and a one-click Windows executable launcher (`WHO-CTA-Annotator.exe`).
   - Easy one-click prediction overrides, searchable dropdowns across all 73 WHO classes, top-4 model candidate probabilities, inline header editing, column removal, and full multi-step **Undo (`Ctrl + Z`) / Redo (`Ctrl + Y`)** history.

---

## Project Structure

```text
WHO-CTA-Annotator/
├── WHO-CTA-Annotator.exe       # One-click Windows launcher for the Web GUI
├── app.py                      # Web GUI server (http://127.0.0.1:8080)
├── annotate_cli.py             # Command-line batch CSV annotator
├── finetune.py                 # Continual fine-tuning script for RECA & RF on new WHO data
├── setup_models.py             # Downloads NLP/NER models & configures RECA checkpoints
├── build_exe.py                # Optional PyInstaller standalone offline bundle builder
├── .env.example                # Template for local `.env` (GOOGLE_API_KEY & GEMINI_MODEL)
├── requirements.txt            # Python dependencies
├── type_vocab.txt              # 74 WHO epidemiological semantic classes
├── checkpoints_rf/             # Bundled 5-fold Pruned Random Forest checkpoints (~14.3 MB)
├── checkpoints_reca/           # Place downloaded RECA .pkl checkpoints here (gitignored)
├── models/                     # Local HF models downloaded by setup_models.py (gitignored)
├── sample_data/                # Sample WHO datasets (cholera_sample.csv, hepatitis_sample.csv)
├── src/
│   ├── rf_features.py          # Pruned 10,004-dim RF feature extractors & optimal fold params
│   ├── reca_model.py           # KREL architecture & 5-member RECA ensemble inference
│   ├── hybrid_router.py        # Hybrid routing engine, ArcheType-Gemini API & soft-penalty
│   ├── symptom_pipeline.py     # Coded bypass + M2M100 + BIOES NER + SpaCy + Fuzzy clustering
│   └── launcher.cs             # C# source for WHO-CTA-Annotator.exe
├── templates/
│   └── index.html              # Web GUI frontend layout
└── static/
    ├── style.css               # Clean WHO-themed styling
    └── app.js                  # Interactive frontend controller & Ctrl+Z history
```

---

## Step-by-Step Setup & Quick Start

Everything in this repository is completely self-contained inside the `WHO-CTA-Annotator/` folder.

### Prerequisites
- **Python 3.9 – 3.11** (recommended).
  > **Why Python 3.9–3.11?** The bundled pre-trained Random Forest checkpoints (`checkpoints_rf/*.pkl`) were saved with `scikit-learn 1.0.2`, which requires `scikit-learn < 1.3.0` (`requirements.txt` pins this automatically). If you are on Python 3.12+ with a newer `scikit-learn`, you can still use RECA/Gemini directly or regenerate `checkpoints_rf/` for your version via `finetune.py --model rf --in-place`.
- Optional: An NVIDIA CUDA GPU for fast 5-member **RECA Ensemble** inference (without a GPU, the app automatically adapts to the bundled CPU Random Forest substitute).

### Step 1: Clone the Repository & Install Dependencies

```bash
git clone <YOUR_GITHUB_REPO_URL>
cd WHO-CTA-Annotator

# Create and activate a dedicated environment (Conda example):
conda create -n who-cta python=3.10 -y
conda activate who-cta

# Or using Python venv:
# python -m venv .venv
# .venv\Scripts\activate      # Windows
# source .venv/bin/activate   # Linux / macOS

# Install Python packages:
pip install -r requirements.txt
```

> **GPU users (optional):** If you have an NVIDIA GPU and want CUDA-accelerated RECA / NER inference, install the CUDA build of PyTorch matching your driver from [pytorch.org](https://pytorch.org/get-started/locally/).

### Step 2: Configure Your Gemini API Key & Model (Required for Hybrid Routing)

Pure local modes (`pure_rf`, `pure_reca`) work offline without an API key. For **Hybrid Routing** (`reca_pareto`, `reca_max_f1`, `rf_pareto`, `rf_max_f1`), create a local `.env` file from `.env.example` (`.env` is gitignored so your key is never committed):

```bash
# Windows PowerShell:
Copy-Item .env.example .env

# Linux / macOS:
cp .env.example .env
```

Open `.env` and add your Google AI Studio API key (obtain one at [aistudio.google.com/apikey](https://aistudio.google.com/apikey)):

```env
GOOGLE_API_KEY=your_google_gemini_api_key_here
GEMINI_MODEL=gemini-4-argon
```

Alternatively, you can:
- Export `GOOGLE_API_KEY` (and optionally `GEMINI_MODEL`) as shell environment variables, **or**
- Paste your API key and type **any exact Gemini model ID** directly in the Web GUI under **⚙ Routing Options → Gemini Model ID** (the model ID is saved in your browser so you can immediately switch to newly released Google Gemini models without editing code).

### Step 3: Download NLP Models & Optional RECA Checkpoints

The repository works **immediately out-of-the-box** for column annotation using the bundled Random Forest checkpoints in `checkpoints_rf/`.

#### A. Download Symptom Extraction & Base BERT Models
Run `setup_models.py` to download the SpaCy dictionary (`en_core_web_sm`), HuggingFace Medical NER (`HUMADEX/english_medical_ner`), multilingual translation model (`facebook/m2m100_418M`), and `bert-base-multilingual-uncased` into `./models/`:

```bash
python setup_models.py
```

*(Tip: Pass `--skip-translator` if you only annotate English tables and want to skip downloading the ~1.6 GB M2M100 model.)*

#### B. Download Fine-Tuned RECA Ensemble Checkpoints (`checkpoints_reca/`)
Because the 5 fine-tuned RECA (`KREL`) checkpoints are **~639 MB each** (~3.2 GB total), they are hosted on **Google Drive**:
1. Download the 5 ensemble checkpoint files from [Google Drive](https://drive.google.com/drive/folders/12CYEIKzl0hNPiYFFIqB9GqGcPFzCsJW1?usp=drive_link):
   - `semtab-RECA-finetune_dataFold_0_origFold_1.pkl`
   - `semtab-RECA-finetune_dataFold_0_origFold_2.pkl`
   - `semtab-RECA-finetune_dataFold_0_origFold_3.pkl`
   - `semtab-RECA-finetune_dataFold_0_origFold_4.pkl`
   - `semtab-RECA-finetune_dataFold_0_origFold_5.pkl`
2. Place them inside **`checkpoints_reca/`** (or download and extract them automatically via `python setup_models.py --gdrive-url "<YOUR_GOOGLE_DRIVE_LINK>"`).

### Step 4: Launch the Web GUI or CLI

#### Option A — One-Click Windows Launcher (`.exe`)
Double-click **`WHO-CTA-Annotator.exe`** in the project root folder. It automatically locates your Python / Conda environment (`.venv`, `venv`, `who-cta`, `RECA`, or system `python`), starts the server, and opens `http://127.0.0.1:8080` in your default browser.

#### Option B — Terminal (Windows / Linux / macOS)
```bash
python app.py
```

Once open:
- Upload any CSV file or click a bundled WHO outbreak sample (`cholera_sample.csv` or `hepatitis_sample.csv`).
- Choose between **RECA + ArcheType-Gemini Hybrid**, **RF Substitute + ArcheType-Gemini Hybrid**, **Pure RECA**, or **Pure Random Forest**.
- Open **⚙ Routing Options** to choose **Column-Wise** vs. **Table-Wise** prompting, type any exact **Gemini Model ID** (e.g. `gemini-4-argon`, `gemini-3.5-flash-lite`, or future models), select a **Thinking Level**, or supply a session API key.
- Click **⚡ Run Annotation**. Review or override any column prediction, click **Preview Split** on any marked `Symptoms` column to inspect and replace it in-place with boolean `symptom: <name>` columns, and press **`Ctrl + Z`** at any time to revert changes.

#### Option C — Command-Line Batch Annotator (`annotate_cli.py`)
```bash
python annotate_cli.py -i sample_data/cholera_sample.csv -o annotated.csv \
  --mode rf_pareto \
  --llm-model gemini-4-argon \
  --thinking-level medium \
  --expand-symptoms
```
Run `python annotate_cli.py --help` to see all options (`--prompt-strategy`, `--conf-threshold`, `--ensemble-tolerance`, `--api-key`, etc.).

---

## Continual Fine-Tuning on New WHO Data (`finetune.py`)

WHO employees can continually fine-tune the 5-member **RECA Ensemble** (and/or retrain the **Random Forest Substitute**) on newly collected outbreak tables directly using the existing fine-tuned WHO checkpoints in `checkpoints_reca/` — **the original 275-class SemTab pre-trained checkpoints are NOT required**.

> **Why continual fine-tuning on the existing WHO checkpoints is recommended:**
> The original SemTab checkpoints were trained on 275 general DBpedia classes, meaning their classification layers (`fcc_tar`, `fcc_rel`, `fcc_sub`) had to be discarded and randomly initialized when adapting to the 74 WHO classes. By starting from the 5 WHO-finetuned RECA checkpoints (`semtab-RECA-finetune_dataFold_0_origFold_1..5.pkl`) with a gentle learning rate (`--lr 5e-6`), the model preserves both its domain-adapted multilingual BERT representations and its warm-started 74-class epidemiological classification head.

### Supported Training Data Formats (`--train-data`)

`finetune.py` accepts **two convenient formats** (see examples in `sample_data/finetune_example/`):

#### Format A — Annotated WHO Table CSV(s) (Recommended / Zero-Prep)
Simply export your annotated table(s) from the **WHO-CTA-Annotator Web GUI** (either with **Renamed Headers** like `ID`, `Age`, `Date_onset`, `Symptoms`, or **Combined Headers** like `Patient_ID (ID)`, `Onset_Date (Date_onset)`) and place one or more `.csv` files in a folder:

| `Patient_ID (ID)` | `Patient_Age (Age)` | `Sex (Gender)` | `Onset_Date (Date_onset)` | `Clinical_Notes (Symptoms)` | `Vital_Status (Outcome)` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| WHO-2026-001 | 34 | Female | 2026-03-01 | watery diarrhea, vomiting | Alive |
| WHO-2026-002 | 12 | Male | 2026-03-02 | severe dehydration | Alive |

`finetune.py` automatically serializes each column into `<OriginalHeader> : <val_1> <val_2> ...` and maps the target class name to its ID (`0..73`) in `type_vocab.txt`.

#### Format B — Pre-Formatted Column-Level CSV
A single `.csv` file where each row is one serialized column with `label` (class name from `type_vocab.txt` or integer ID `0..73`) and `data` (`<OriginalHeader> : <cell values>`):

```csv
table_id,column_index,label,data
who_outbreak_1,0,ID,Patient_ID : WHO-2026-001 WHO-2026-002 WHO-2026-003
who_outbreak_1,1,Age,Patient_Age : 34 12 67 45 29 51 8 42
who_outbreak_1,2,Gender,Sex : Female Male Female Male
who_outbreak_1,3,Date_onset,Onset_Date : 2026-03-01 2026-03-02 2026-03-04
```

### Running `finetune.py`

```bash
# 1. Continually fine-tune the 5 RECA Ensemble checkpoints on a folder of annotated CSV tables:
python finetune.py --train-data ./sample_data/finetune_example --model reca --epochs 8 --lr 5e-6

# 2. Fine-tune and overwrite checkpoints_reca/ and checkpoints_rf/ in-place for immediate use in the GUI:
python finetune.py --train-data ./sample_data/finetune_example --model both --in-place
```
