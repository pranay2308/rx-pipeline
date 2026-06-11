"""
run_pipeline.py
===============
Orchestrator: runs extract + evaluate across all prescription images,
aggregates the results, prints a summary, and saves details to results.csv.

This is the deliverable. Running this file produces the accuracy numbers
you would show Wyn. It does not introduce new logic — it ties together
extract.py and evaluate.py.

Usage:
    python run_pipeline.py

Outputs:
    - Terminal printout: Wyn-friendly summary table (per-field accuracy
      across all documents, plus per-group totals)
    - results.csv: detailed per-document, per-field results for anyone
      who wants to dig into specific failures
    - extracted_outputs.json: full extraction output for each document,
      useful for debugging individual cases

Why summary-first (Option 1):
    With 10 documents, per-document detail is 10 screenfuls of output.
    The summary table is what Wyn needs to see; details live in the CSV.
"""

import json
import time
from pathlib import Path

import pandas as pd

from extract import extract_fields
from evaluate import compare_document, FIELD_CONFIG
from confidence import score_document


# ---------------------------------------------------------------------------
# Configuration — paths to data
# ---------------------------------------------------------------------------

IMAGE_DIR        = Path('data/images')
GROUND_TRUTH_DIR = Path('data/ground_truth')
RESULTS_CSV      = Path('results.csv')
RESULTS_JSON     = Path('extracted_outputs.json')
CONFIDENCE_CSV   = Path('confidence_results.csv')


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline():
    """
    Run extract + evaluate across all prescription images.
    Returns a list of comparison dicts, one per document.
    """
    image_paths = sorted(IMAGE_DIR.glob('*.png'))
    if not image_paths:
        raise FileNotFoundError(f"No .png images found in {IMAGE_DIR}")

    print(f"\nFound {len(image_paths)} images in {IMAGE_DIR}")
    print(f"Running OCR + extraction + evaluation...\n")

    all_comparisons   = []
    all_extractions   = {}    # keep extracted outputs for debugging / inspection
    all_confidences   = []    # production-facing confidence + routing (no ground truth)
    start = time.time()

    for i, image_path in enumerate(image_paths, start=1):
        doc_id = image_path.stem
        truth_path = GROUND_TRUTH_DIR / f"{doc_id}.json"

        if not truth_path.exists():
            print(f"  [{i:>2}/{len(image_paths)}]  {doc_id} -- "
                  f"SKIPPED (no ground truth at {truth_path})")
            continue

        # Stage A: extract from image
        extracted = extract_fields(image_path)

        # Stage B: load ground truth
        with open(truth_path) as f:
            truth = json.load(f)

        # Stage C: compare against ground truth (accuracy — dev-facing)
        comparison = compare_document(extracted, truth)

        # Stage C2: confidence scoring (NO ground truth — production-facing)
        confidence = score_document(extracted, image_path=image_path)

        # Stage D: accumulate
        all_comparisons.append(comparison)
        all_confidences.append(confidence)
        # Drop raw_ocr_text from saved JSON — it's huge and we don't need it
        all_extractions[doc_id] = {k: v for k, v in extracted.items()
                                   if k != '_raw_ocr_text'}

        # One-line status per document
        acc = comparison['summary']['accuracy'] * 100
        print(f"  [{i:>2}/{len(image_paths)}]  {doc_id}  "
              f"accuracy = {acc:5.1f}%")

    elapsed = time.time() - start
    print(f"\nPipeline finished in {elapsed:.1f} seconds.")

    return all_comparisons, all_extractions, all_confidences


# ---------------------------------------------------------------------------
# Aggregation — turn per-document comparisons into per-field accuracy
# ---------------------------------------------------------------------------

def build_results_dataframe(comparisons):
    """
    Build a wide pandas DataFrame:
        rows    = documents
        columns = each field (group.field_name), values = 'PASS' / 'FAIL'

    The bottom row contains per-field accuracy across all documents.
    """
    rows = []
    for comparison in comparisons:
        row = {'document_id': comparison['document_id']}
        for group_name, group_results in comparison['groups'].items():
            for field_name, result in group_results.items():
                col = f"{group_name}.{field_name}"
                row[col] = 'PASS' if result['match'] else 'FAIL'
        rows.append(row)

    df = pd.DataFrame(rows)
    df = df.set_index('document_id')
    return df


def compute_per_field_accuracy(df):
    """
    Given the wide PASS/FAIL DataFrame, compute the percentage of PASS
    for each column. Returns a Series sorted by field order from FIELD_CONFIG.
    """
    accuracy = (df == 'PASS').sum() / len(df) * 100
    # Order columns by their position in FIELD_CONFIG for readable display
    ordered_cols = []
    for group_name, fields in FIELD_CONFIG.items():
        for field_name in fields:
            col = f"{group_name}.{field_name}"
            if col in accuracy.index:
                ordered_cols.append(col)
    return accuracy[ordered_cols]


def compute_per_group_accuracy(comparisons):
    """Average per-group accuracy across all documents."""
    totals = {'patient': [], 'prescriber': [], 'script': []}
    for comparison in comparisons:
        for group, acc in comparison['summary']['per_group_accuracy'].items():
            totals[group].append(acc)
    return {g: (sum(vals) / len(vals) * 100 if vals else 0.0)
            for g, vals in totals.items()}


# ---------------------------------------------------------------------------
# Summary printing — the Wyn-facing output
# ---------------------------------------------------------------------------

def print_summary(comparisons, per_field_accuracy, per_group_accuracy):
    """
    Print the summary table.

    Layout:
        - Overall accuracy headline
        - Per-group accuracy (patient / prescriber / script)
        - Per-field accuracy table (sorted by field, with PASS count / total)
        - Worst-performing fields highlighted
    """
    n_docs = len(comparisons)
    total_fields_per_doc = comparisons[0]['summary']['total_fields'] if comparisons else 0
    total_matches = sum(c['summary']['matched_fields'] for c in comparisons)
    total_fields  = sum(c['summary']['total_fields']   for c in comparisons)
    overall_acc   = (total_matches / total_fields * 100) if total_fields else 0.0

    print("\n" + "=" * 72)
    print("SUMMARY: V1 prescription extraction on synthetic data")
    print("=" * 72)
    print(f"Documents processed:    {n_docs}")
    print(f"Fields per document:    {total_fields_per_doc}")
    print(f"Total fields evaluated: {total_fields}")
    print(f"Overall accuracy:       {total_matches}/{total_fields} = {overall_acc:.1f}%")

    # -------- Per-group accuracy --------
    print("\n--- Accuracy by group ---")
    for group, acc in per_group_accuracy.items():
        bar = make_bar(acc, width=30)
        print(f"  {group:<12} {bar} {acc:5.1f}%")

    # -------- Per-field accuracy table --------
    print("\n--- Accuracy by field ---")
    print(f"  {'Field':<32} {'Accuracy':>10}   {'PASS / Total':>14}")
    print(f"  {'-'*32} {'-'*10}   {'-'*14}")
    for field, acc in per_field_accuracy.items():
        passes = int(round(acc / 100 * n_docs))
        bar = make_bar(acc, width=10)
        print(f"  {field:<32} {bar} {acc:5.1f}%   {passes:>3} / {n_docs}")

    # -------- Worst performers --------
    print("\n--- Lowest-scoring fields (focus areas for V1.5) ---")
    worst = per_field_accuracy.sort_values().head(5)
    for field, acc in worst.items():
        print(f"  {acc:5.1f}%   {field}")


def make_bar(percent, width=20, char='█'):
    """Tiny text bar chart for terminal display."""
    filled = int(round(percent / 100 * width))
    return '[' + char * filled + ' ' * (width - filled) + ']'


# ---------------------------------------------------------------------------
# Persistence — save results for later analysis
# ---------------------------------------------------------------------------

def save_results(df, per_field_accuracy, extractions):
    """
    Save per-document PASS/FAIL table + accuracy row to CSV.
    Save full extraction outputs to JSON for debugging.
    """
    # Add a final row with per-field accuracy (formatted as percentage string)
    accuracy_row = per_field_accuracy.round(1).astype(str) + '%'
    accuracy_row.name = 'ACCURACY'

    # Concat keeps the original PASS/FAIL strings and adds the accuracy row
    df_with_summary = pd.concat([df, accuracy_row.to_frame().T])
    df_with_summary.to_csv(RESULTS_CSV)
    print(f"\nSaved per-document results to: {RESULTS_CSV}")

    with open(RESULTS_JSON, 'w') as f:
        json.dump(extractions, f, indent=2, default=str)
    print(f"Saved extracted outputs to:    {RESULTS_JSON}")


# ---------------------------------------------------------------------------
# Confidence summary — the production-facing routing output (no ground truth)
# ---------------------------------------------------------------------------

def print_confidence_summary(confidences):
    """
    Print per-document confidence + routing. This is the production view: it
    uses no ground truth, only the model's own confidence signals, and shows
    how each document would be routed (auto-process / review / reject).
    """
    print("\n" + "=" * 72)
    print("CONFIDENCE & ROUTING (no ground truth — production view)")
    print("=" * 72)
    print(f"  {'Document':<10} {'patient':>8} {'presc':>8} {'script':>8}   Routing")
    print(f"  {'-'*10} {'-'*8} {'-'*8} {'-'*8}   {'-'*24}")

    routing_counts = {}
    for s in confidences:
        c = s['group_confidences']
        action = s['routing']['action']
        routing_counts[action] = routing_counts.get(action, 0) + 1
        flagged = s['routing']['flagged_groups']
        note = f"  ({', '.join(flagged)})" if flagged else ""
        print(f"  {s['document_id']:<10} {c['patient']:>8.2f} {c['prescriber']:>8.2f} "
              f"{c['script']:>8.2f}   {action}{note}")

    print("\n--- Routing totals ---")
    for action in ('AUTO_PROCESS', 'FLAG_FOR_REVIEW', 'REJECT_NOT_PRESCRIPTION'):
        n = routing_counts.get(action, 0)
        bar = make_bar(n / len(confidences) * 100, width=20) if confidences else ''
        print(f"  {action:<26} {bar} {n}/{len(confidences)}")


def save_confidence_results(confidences):
    """Save per-document confidence + routing to CSV for later analysis."""
    rows = []
    for s in confidences:
        c = s['group_confidences']
        rows.append({
            'document_id':        s['document_id'],
            'ocr_quality':        s['ocr_quality'],
            'patient_confidence': c['patient'],
            'prescriber_confidence': c['prescriber'],
            'script_confidence':  c['script'],
            'routing_action':     s['routing']['action'],
            'flagged_groups':     ', '.join(s['routing']['flagged_groups']),
        })
    pd.DataFrame(rows).set_index('document_id').to_csv(CONFIDENCE_CSV)
    print(f"Saved confidence + routing to: {CONFIDENCE_CSV}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    comparisons, extractions, confidences = run_pipeline()

    if not comparisons:
        print("\nNo documents were successfully processed. Check that "
              "data/images/ contains .png files and data/ground_truth/ "
              "contains matching .json files.")
        return

    df = build_results_dataframe(comparisons)
    per_field_accuracy = compute_per_field_accuracy(df)
    per_group_accuracy = compute_per_group_accuracy(comparisons)

    # Accuracy view (dev-facing — requires ground truth)
    print_summary(comparisons, per_field_accuracy, per_group_accuracy)
    save_results(df, per_field_accuracy, extractions)

    # Confidence + routing view (production-facing — no ground truth)
    print_confidence_summary(confidences)
    save_confidence_results(confidences)

    print("\n" + "=" * 72)
    print("Pipeline complete. To inspect details:")
    print(f"  - open {RESULTS_CSV} in Excel / Numbers / VS Code")
    print(f"  - load {RESULTS_JSON} to see full extracted output per document")
    print(f"  - open {CONFIDENCE_CSV} for per-document confidence + routing")
    print("=" * 72 + "\n")


if __name__ == '__main__':
    main()