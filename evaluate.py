"""
evaluate.py
===========
Compares one extraction result against one ground-truth JSON and reports,
field by field, whether the extraction was correct.

This is the V1 evaluator. It does not run OCR or extraction — it consumes
the OUTPUT of those steps. The result is a structured comparison that the
pipeline orchestrator can aggregate across all 10 documents to produce a
final accuracy table.

Matching strategy (Option B — normalized matching):
    - For text fields (names, addresses, sigs, medication names):
      strip whitespace, lowercase, remove punctuation, then compare
    - For format-anchored fields (NPI, DEA, phones, dates, integers):
      strict character-for-character match

Why two strategies:
    Text fields suffer from cosmetic OCR variations (missing commas,
    extra spaces) that don't change meaning. We forgive these.
    Format-anchored fields like NPI cannot be partially right — a
    wrong digit is a real error, not a formatting quirk.

Public API:
    compare_document(extracted, ground_truth) -> dict
"""

import re
import string


# ---------------------------------------------------------------------------
# Field configuration — declares how each field is compared and why
# ---------------------------------------------------------------------------
# 'strict'     → exact character match required
# 'normalized' → strip whitespace, lowercase, remove punctuation
#
# A field can appear in multiple groups; the dict below covers the schema
# we agreed on in extract.py.

FIELD_CONFIG = {
    'patient': {
        'full_name':      'normalized',
        'dob':            'strict',     # date format is strict
        'phone':          'strict',     # phone format is strict
        'address':        'normalized',
        'city_state_zip': 'normalized',
    },
    'prescriber': {
        'name':           'normalized',
        'clinic':         'normalized',
        'npi':            'strict',     # NPI must be exact — wrong digit = wrong prescriber
        'dea':            'strict',     # DEA must be exact
        'phone':          'strict',
        'fax':            'strict',
        'address':        'normalized',
        'city_state_zip': 'normalized',
    },
    'script': {
        'medication_name': 'normalized',
        'strength':        'normalized',
        'sig':             'normalized',
        'quantity':        'strict',    # quantity must be exact — 30 ≠ 38
        'refills':         'strict',
        'days_supply':     'strict',
        'written_date':    'strict',
    },
}


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def normalize_text(value):
    """
    Apply Option B normalization: strip, lowercase, collapse whitespace,
    remove punctuation. Returns '' if the input is None or empty.

    Examples:
        "3287 Katelyn Wall Apt. 226"  → "3287 katelyn wall apt 226"
        "Dr. Jeremy Johnson, NP"      → "dr jeremy johnson np"
        "South Patrickmouth, NC 33454" → "south patrickmouth nc 33454"
    """
    if value is None:
        return ''
    text = str(value).strip().lower()

    # Remove all punctuation characters (.,;:!?'"()[]/ etc.)
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Collapse any whitespace run (spaces, tabs, newlines) into a single space
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# ---------------------------------------------------------------------------
# Field-level comparison
# ---------------------------------------------------------------------------

def compare_field(extracted_value, truth_value, match_type):
    """
    Compare a single field. Returns a dict with the comparison details.

    Returns:
        {
            'extracted': what we got,
            'truth': what we expected,
            'match': True / False,
            'match_type': 'strict' or 'normalized',
            'reason': short string explaining the result
        }
    """
    # Both missing → trivially "match" (neither side has data)
    if extracted_value is None and truth_value is None:
        return {
            'extracted': None, 'truth': None, 'match': True,
            'match_type': match_type, 'reason': 'both null',
        }

    # One side missing → mismatch
    if extracted_value is None:
        return {
            'extracted': None, 'truth': truth_value, 'match': False,
            'match_type': match_type, 'reason': 'extraction returned null',
        }
    if truth_value is None:
        return {
            'extracted': extracted_value, 'truth': None, 'match': False,
            'match_type': match_type, 'reason': 'truth has null but extracted has value',
        }

    # Both present — apply the matching strategy
    if match_type == 'strict':
        match = str(extracted_value).strip() == str(truth_value).strip()
        reason = 'exact match' if match else 'characters differ'
    elif match_type == 'normalized':
        match = normalize_text(extracted_value) == normalize_text(truth_value)
        reason = 'normalized match' if match else 'normalized values differ'
    else:
        raise ValueError(f"Unknown match_type: {match_type}")

    return {
        'extracted': extracted_value,
        'truth':     truth_value,
        'match':     match,
        'match_type': match_type,
        'reason':    reason,
    }


# ---------------------------------------------------------------------------
# Document-level comparison
# ---------------------------------------------------------------------------

def compare_document(extracted, ground_truth):
    """
    Compare an extraction result against ground truth across all field groups.

    Args:
        extracted: dict produced by extract_fields()
        ground_truth: dict loaded from data/ground_truth/rx_NNN.json

    Returns:
        {
            'document_id': str,
            'groups': {
                'patient':    { field_name: comparison_dict, ... },
                'prescriber': { field_name: comparison_dict, ... },
                'script':     { field_name: comparison_dict, ... },
            },
            'summary': {
                'total_fields':    int,
                'matched_fields':  int,
                'accuracy':        float (0.0 to 1.0),
                'per_group_accuracy': {
                    'patient':    float,
                    'prescriber': float,
                    'script':     float,
                }
            }
        }
    """
    groups = {}
    total_fields = 0
    matched_fields = 0
    per_group_counts = {'patient': [0, 0], 'prescriber': [0, 0], 'script': [0, 0]}
    # per_group_counts[group] = [matched, total]

    for group_name, field_specs in FIELD_CONFIG.items():
        extracted_group = extracted.get(group_name, {}) or {}
        truth_group     = ground_truth.get(group_name, {}) or {}

        group_results = {}
        for field_name, match_type in field_specs.items():
            ext_val   = extracted_group.get(field_name)
            truth_val = truth_group.get(field_name)
            result = compare_field(ext_val, truth_val, match_type)
            group_results[field_name] = result

            total_fields += 1
            per_group_counts[group_name][1] += 1
            if result['match']:
                matched_fields += 1
                per_group_counts[group_name][0] += 1

        groups[group_name] = group_results

    per_group_accuracy = {
        group: (m / t if t > 0 else 0.0)
        for group, (m, t) in per_group_counts.items()
    }

    return {
        'document_id': extracted.get('document_id', 'unknown'),
        'groups': groups,
        'summary': {
            'total_fields':       total_fields,
            'matched_fields':     matched_fields,
            'accuracy':           matched_fields / total_fields if total_fields > 0 else 0.0,
            'per_group_accuracy': per_group_accuracy,
        }
    }


# ---------------------------------------------------------------------------
# Pretty-printing — used by the demo and by the pipeline
# ---------------------------------------------------------------------------

def print_comparison(comparison):
    """Human-readable printout of a single document's comparison."""
    doc_id  = comparison['document_id']
    summary = comparison['summary']

    print(f"\n{'='*70}")
    print(f"Document: {doc_id}")
    print(f"{'='*70}")
    print(f"Overall accuracy: {summary['matched_fields']}/{summary['total_fields']} "
          f"= {summary['accuracy']*100:.1f}%")

    for group_name, group_results in comparison['groups'].items():
        per_group_acc = summary['per_group_accuracy'][group_name] * 100
        print(f"\n  [{group_name.upper()}]  ({per_group_acc:.0f}%)")
        for field, result in group_results.items():
            status = '✓' if result['match'] else '✗'
            line = f"    {status} {field:<18}"
            if result['match']:
                if result['extracted'] is not None:
                    line += f" = {result['extracted']!r}"
                else:
                    line += " (both null — no value to extract)"
            else:
                line += f" extracted={result['extracted']!r}  truth={result['truth']!r}"
            print(line)


# ---------------------------------------------------------------------------
# Demo: python evaluate.py runs comparison on rx_003 and prints the result
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import json
    from pathlib import Path
    from extract import extract_fields

    image_dir = Path('data/images')
    truth_dir = Path('data/ground_truth')
    image_paths = sorted(image_dir.glob('*.png'))

    print(f"Evaluating {len(image_paths)} documents\n")

    for image_path in image_paths:
        truth_path = truth_dir / f"{image_path.stem}.json"
        if not truth_path.exists():
            print(f"  Skipping {image_path.stem} (no ground truth)")
            continue

        extracted = extract_fields(image_path)
        with open(truth_path) as f:
            truth = json.load(f)

        comparison = compare_document(extracted, truth)
        print_comparison(comparison)