"""
confidence.py
=============
Computes per-group confidence scores for an extracted prescription,
WITHOUT requiring ground truth. This is the production-facing scoring
that decides whether to auto-process, route for review, or reject.

This file is V1.5 of the pipeline and addresses Wyn's per-group
confidence requirement from the call.

Confidence vs. accuracy — important distinction:
    - accuracy (evaluate.py) requires ground truth, used during development
    - confidence (this file) does NOT require ground truth, used in production

A confidence score is the system's own estimate of how trustworthy each
extracted field is, based on signals available at inference time:
    1. Did we extract a value at all? (presence)
    2. Does the value match the expected format? (validity)
    3. How confident was Tesseract about the source OCR text? (OCR quality)

Calibration:
    Field weights below are calibrated against V1 empirical accuracy.
    Fields that proved 100% accurate (e.g., clinic) get high weight in
    the group score. Fields that proved 0% accurate (e.g., written_date)
    are excluded from the group score because they don't carry signal.

Public API:
    score_document(extracted, image_path=None) -> dict
"""

import re
from pathlib import Path

import pytesseract
from PIL import Image


# ---------------------------------------------------------------------------
# Calibrated field weights — derived from V1 measured accuracy
# ---------------------------------------------------------------------------
# Weight reflects how much we trust this field when it has a value:
#   1.0  = high confidence when extracted (V1 showed 80%+ accuracy)
#   0.5  = medium confidence when extracted (V1 showed 50-70%)
#   0.0  = ignore this field in group score (V1 showed it's broken)
#
# Comments on the right cite the V1 measured accuracy from results.csv

FIELD_WEIGHTS = {
    'patient': {
        'full_name':      1.0,   # 70% accurate — primary identifier
        'dob':            0.5,   # 50% accurate — important but flaky
        'phone':          0.7,   # 70% accurate
        'address':        0.7,   # 80% accurate
        'city_state_zip': 0.5,   # 60% accurate
    },
    'prescriber': {
        'name':           0.8,   # 60% accurate but central to identity
        'clinic':         1.0,   # 100% accurate — most reliable signal
        'npi':            1.0,   # 80% accurate — strict-format anchor
        'dea':            0.5,   # often absent (only controlled substances)
        'phone':          0.7,   # 70% accurate
        'fax':            0.7,   # 90% accurate
        'address':        0.5,   # 50% accurate
        'city_state_zip': 0.5,   # 50% accurate
    },
    'script': {
        'medication_line': 1.0,  # primary signal even though schema is broken
        'sig':             0.8,  # 60% accurate
        'quantity':        1.0,  # 80% accurate
        'refills':         0.8,  # 80% accurate
        'days_supply':     0.5,  # 80% accurate but often calculated, not literal
        'written_date':    0.0,  # 0% accurate — excluded from V1.5 scoring
    },
}


# ---------------------------------------------------------------------------
# Format validators — used as Signal 2 (does the value match expected shape?)
# ---------------------------------------------------------------------------
# Each validator returns 1.0 if the value matches its expected format,
# 0.5 if it has content but doesn't match (something is there but suspicious),
# 0.0 if the value is None or empty.

NPI_PATTERN    = re.compile(r'^[12]\d{9}$')
DEA_PATTERN    = re.compile(r'^[A-Z]{2}\d{7}$')
PHONE_PATTERN  = re.compile(r'^\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}$')
DATE_PATTERN   = re.compile(r'^\d{1,2}/\d{1,2}/\d{2,4}$')
INT_PATTERN    = re.compile(r'^\d+$')
CSZ_PATTERN    = re.compile(r'^[A-Za-z][A-Za-z\s\.\-]+,\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?$')


def validate_format(field_name, value):
    """
    Signal 2: format validity. Returns a confidence in [0.0, 1.0] based
    on whether the extracted value matches the expected shape.

    For free-form fields (names, addresses, sigs), we can't validate format,
    so we return a moderate baseline of 0.7 if the value is non-empty.
    """
    if value is None or str(value).strip() == '':
        return 0.0

    text = str(value).strip()

    # Strict-format fields — must match the pattern exactly
    strict_patterns = {
        'npi':            NPI_PATTERN,
        'dea':            DEA_PATTERN,
        'phone':          PHONE_PATTERN,
        'fax':            PHONE_PATTERN,
        'dob':            DATE_PATTERN,
        'written_date':   DATE_PATTERN,
        'quantity':       INT_PATTERN,
        'refills':        INT_PATTERN,
        'days_supply':    INT_PATTERN,
        'city_state_zip': CSZ_PATTERN,
    }

    if field_name in strict_patterns:
        return 1.0 if strict_patterns[field_name].match(text) else 0.3

    # Free-form fields — baseline confidence if present
    return 0.7


# ---------------------------------------------------------------------------
# OCR quality signal — used as Signal 3
# ---------------------------------------------------------------------------

def compute_ocr_confidence(image_path):
    """
    Signal 3: average OCR word-level confidence for the whole document.

    Tesseract's image_to_data returns per-word confidence scores from 0-100.
    We average across all valid words to get a document-level OCR quality score.

    Returns a float in [0.0, 1.0] (we divide by 100).

    If image_path is None, returns 0.7 as a neutral default.
    """
    if image_path is None:
        return 0.7

    image = Image.open(image_path)
    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)

    # Tesseract returns -1 for words it couldn't recognize. Filter those out.
    valid_confidences = [c for c in data['conf']
                         if isinstance(c, int) and c >= 0]

    if not valid_confidences:
        return 0.0

    avg = sum(valid_confidences) / len(valid_confidences) / 100.0
    return min(max(avg, 0.0), 1.0)


# ---------------------------------------------------------------------------
# Field-level confidence
# ---------------------------------------------------------------------------

def score_field(field_name, value, ocr_quality):
    """
    Combine the three signals into a single field-level confidence in [0, 1].

    Returns 0.0 immediately if the field is missing — no value, no confidence.
    Otherwise combines format validity (60%) and OCR quality (40%).
    """
    # Signal 1: presence
    if value is None or str(value).strip() == '':
        return 0.0

    # Signal 2: format validity
    format_conf = validate_format(field_name, value)

    # Combine signals 2 and 3
    return 0.6 * format_conf + 0.4 * ocr_quality


# ---------------------------------------------------------------------------
# Group-level and document-level confidence
# ---------------------------------------------------------------------------

def score_group(group_name, extracted_group, ocr_quality):
    """
    Weighted average of field confidences within a group.

    Fields with weight=0 (like written_date, which V1 showed is broken) are
    excluded from the group score — they would only add noise.

    Returns a tuple (group_confidence, per_field_breakdown).
    """
    weights = FIELD_WEIGHTS[group_name]

    weighted_sum = 0.0
    total_weight = 0.0
    breakdown = {}

    for field_name, weight in weights.items():
        if weight == 0.0:
            breakdown[field_name] = {'confidence': None, 'weight': 0.0,
                                     'note': 'excluded (V1 showed 0% accuracy)'}
            continue

        value = extracted_group.get(field_name)
        field_conf = score_field(field_name, value, ocr_quality)

        weighted_sum += field_conf * weight
        total_weight += weight
        breakdown[field_name] = {
            'confidence': round(field_conf, 3),
            'weight':     weight,
            'value':      value,
        }

    group_conf = weighted_sum / total_weight if total_weight > 0 else 0.0
    return group_conf, breakdown


# ---------------------------------------------------------------------------
# Routing — Wyn's rejection logic
# ---------------------------------------------------------------------------

def routing_decision(group_confidences, threshold_high=0.7, threshold_low=0.3):
    """
    Decide how to handle a document based on per-group confidences.

    Logic (matches Wyn's brief from the call):
        - All 3 groups >= threshold_high  → AUTO_PROCESS
        - 2+ groups below threshold_low   → REJECT (not a prescription)
        - Otherwise                       → FLAG for human review,
                                            naming which group(s) are uncertain
    """
    high_count = sum(1 for c in group_confidences.values() if c >= threshold_high)
    low_count  = sum(1 for c in group_confidences.values() if c <  threshold_low)
    uncertain_groups = [g for g, c in group_confidences.items()
                        if c < threshold_high]

    if high_count == 3:
        return {'action': 'AUTO_PROCESS', 'flagged_groups': []}

    if low_count >= 2:
        return {'action': 'REJECT_NOT_PRESCRIPTION', 'flagged_groups': uncertain_groups}

    return {'action': 'FLAG_FOR_REVIEW', 'flagged_groups': uncertain_groups}


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------

def score_document(extracted, image_path=None):
    """
    Score one extracted prescription. Does NOT require ground truth.

    Args:
        extracted:   dict from extract_fields() — the structured Rx output
        image_path:  optional Path to the source image (enables OCR quality
                     signal — recommended)

    Returns:
        {
            'document_id': str,
            'ocr_quality': float in [0, 1],
            'group_confidences': {
                'patient':    float in [0, 1],
                'prescriber': float in [0, 1],
                'script':     float in [0, 1],
            },
            'per_field_breakdown': { ... full field-level details ... },
            'routing': {
                'action':         'AUTO_PROCESS' | 'FLAG_FOR_REVIEW' | 'REJECT_NOT_PRESCRIPTION',
                'flagged_groups': list of group names needing review
            }
        }
    """
    ocr_quality = compute_ocr_confidence(image_path) if image_path else 0.7

    group_confidences = {}
    per_field_breakdown = {}

    for group_name in ['patient', 'prescriber', 'script']:
        group = extracted.get(group_name, {}) or {}
        group_conf, breakdown = score_group(group_name, group, ocr_quality)
        group_confidences[group_name] = round(group_conf, 3)
        per_field_breakdown[group_name] = breakdown

    routing = routing_decision(group_confidences)

    return {
        'document_id':         extracted.get('document_id', 'unknown'),
        'ocr_quality':         round(ocr_quality, 3),
        'group_confidences':   group_confidences,
        'per_field_breakdown': per_field_breakdown,
        'routing':             routing,
    }


# ---------------------------------------------------------------------------
# Pretty-print for the demo
# ---------------------------------------------------------------------------

def print_confidence(score):
    """Human-readable printout of a confidence score."""
    doc_id = score['document_id']
    routing = score['routing']
    confs = score['group_confidences']

    print("\n" + "=" * 70)
    print("Document: " + doc_id)
    print("=" * 70)
    print(f"OCR quality (document-wide):  {score['ocr_quality']:.3f}")
    print()
    print("Per-group confidence (no ground truth required):")
    for group, conf in confs.items():
        bar = make_bar(conf * 100, width=30)
        print(f"  {group:<12} {bar} {conf:.3f}")
    print()
    print(f"ROUTING DECISION: {routing['action']}")
    if routing['flagged_groups']:
        print(f"  Flagged groups: {', '.join(routing['flagged_groups'])}")
    print()


def make_bar(percent, width=20, char='█'):
    filled = int(round(percent / 100 * width))
    return '[' + char * filled + ' ' * (width - filled) + ']'


# ---------------------------------------------------------------------------
# Demo: python confidence.py runs scoring on rx_003 and prints the result
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    from extract import extract_fields

    image_dir = Path('data/images')
    image_paths = sorted(image_dir.glob('*.png'))

    print(f"Scoring confidence on {len(image_paths)} documents\n")

    for image_path in image_paths:
        extracted = extract_fields(image_path)
        score = score_document(extracted, image_path=image_path)
        print_confidence(score)