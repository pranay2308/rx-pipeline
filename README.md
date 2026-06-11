# Rx Pipeline — Prescription Field Extraction (V1.5)

Extracts structured fields from US prescription images using **OCR + rules**, then
does two things with the result:

1. **Accuracy evaluation** — compares extracted fields against ground truth
   (development view; tells us how good the extractor is).
2. **Confidence scoring + routing** — estimates how trustworthy each document is
   *without* ground truth, and decides whether to **auto-process**, **flag for
   review**, or **reject** it (production view).

Everything is rules-based and transparent: every field-level result can be traced
to a specific regex or keyword anchor — no black box.

---

## Results (current)

Run on the 10-document synthetic set:

| Metric | Value |
|---|---|
| **Overall field accuracy** | **75.0%** (150 / 200 fields) |
| DOB extraction | 90% |
| Medication name | 80% |
| Written date | 70% |
| Routing | 8 flagged for review, 2 auto-rejected (degraded scans) |

The two rejected documents (rx_004, rx_007) are deliberately degraded fax scans —
the confidence layer flags them as untrustworthy with **no ground truth required**,
which is the intended production behaviour.

---

## Prerequisites

- **Python 3.10+**
- **Tesseract OCR** (system binary — `pytesseract` is only a wrapper around it):
  ```bash
  # macOS
  brew install tesseract
  # Debian / Ubuntu
  sudo apt-get install tesseract-ocr
  ```

## Setup

```bash
git clone git@github.com:pranay2308/rx-pipeline.git
cd rx-pipeline

python -m venv .venv && source .venv/bin/activate   # or: conda create -n rx-pipeline python=3.11
pip install -r requirements.txt
```

## Run the pipeline

```bash
python run_pipeline.py
```

This runs OCR → extraction → evaluation → confidence scoring across all images and
prints **two tables**: per-field accuracy, and per-document confidence + routing.
It also writes three output files (git-ignored, regenerated each run):

| File | Contents |
|---|---|
| `results.csv` | Per-document PASS/FAIL per field, plus a per-field accuracy row |
| `confidence_results.csv` | Per-document confidence + routing decision (production view) |
| `extracted_outputs.json` | Full extracted output per document (for debugging) |

Score a **single** document interactively (no ground truth needed):

```bash
python confidence.py        # scores rx_003 and prints the confidence + routing
```

> **Tip:** run it from the project root in your activated environment, and use an
> integrated terminal rather than an IDE "Run" button so you see the output.

---

## How it works

```
prescription.png
      │
      ▼
 extract.py        OCR (Tesseract) → split into patient / prescriber / script
      │            sections → pull fields with regex + keyword anchors
      ▼
 evaluate.py       compare extracted fields to ground-truth JSON  → accuracy
      │
 confidence.py     score each group from presence + format validity + OCR
      │            quality (NO ground truth) → routing decision
      ▼
 run_pipeline.py   orchestrates all of the above across every image,
                   prints the summary tables, writes the CSVs
```

| File | Role |
|---|---|
| `extract.py` | OCR + rule-based field extraction (the core) |
| `evaluate.py` | Field-by-field comparison against ground truth |
| `confidence.py` | Ground-truth-free confidence + routing logic |
| `run_pipeline.py` | Orchestrator / entry point — **run this** |
| `generate_prescriptions.py` | Regenerates the synthetic dataset |
| `smoke_test.py` | Quick sanity check |

**Accuracy vs. confidence — the key distinction:** accuracy needs ground truth and
is used during development; confidence needs no ground truth and is what runs in
production to decide how to handle each incoming document.

---

## Dataset

`data/` holds 10 synthetic US prescriptions with matching ground-truth labels:

```
data/
├── images/        rx_001.png … rx_010.png    synthetic prescription images
├── ground_truth/  rx_001.json … rx_010.json  exact field values per image
└── index.json                                summary of all 10 documents
```

Documents span three noise levels — **low** (minor blur/rotation), **medium**
(blur + fade + speckle), **heavy** (+ heavy speckle + "DEMO COPY" watermark). The
heavy ones (rx_004, rx_007) are intentionally hard.

Ground-truth schema (three groups, matching the agreed design):

```json
{
  "document_id": "rx_001",
  "is_prescription": true,
  "patient":    { "full_name", "dob", "phone", "address", "city_state_zip" },
  "prescriber": { "name", "clinic", "npi", "dea", "address", "city_state_zip", "phone", "fax" },
  "script":     { "medication_name", "strength", "quantity", "sig", "refills", "days_supply", "written_date", "daw" }
}
```

### Regenerating the dataset

The seed is fixed (`Faker.seed(42)`, `random.seed(42)`), so re-running reproduces
the same set. Change the seed for different content.

```bash
python generate_prescriptions.py
```

---

## What changed in V1.5

- **DOB extraction 50% → 90%** — anchor on the date value, not the `DOB:` label
  (OCR garbles the label to `Dos:` / `DOB.`).
- **Section splitting made robust** — the patient/script boundary no longer
  collapses when `Sig:` is mis-OCR'd; it falls back to other script anchors.
- **Written date 0% → 70%** — was being stranded in the patient block; now lands
  in the script block (side-effect of the boundary fix).
- **Medication name 30% → 80%** — strips the garbled leading ℞ symbol
  (`&`, `Py`, `Pe`) and trailing punctuation.
- **Confidence + routing integrated into `run_pipeline.py`** — every run now emits
  the production-facing confidence/routing table and `confidence_results.csv`.

---

## Known limitations (V2 backlog)

- **rx_004 / rx_007** — degraded at the pixel level (e.g. DOB OCR'd as `5/16/15`
  instead of `05/16/1955`); no parsing fix recovers them. Correctly auto-rejected.
- **AUTO_PROCESS threshold** — no document currently auto-processes because script
  confidence tops out just under the 0.70 bar. Open calibration question.
- This is **synthetic** data — no real PHI; NPIs/DEAs follow the format but are not
  real. Does not yet cover multi-Rx pages, multi-page docs, handwriting, or junk
  faxes. Those are V2.
