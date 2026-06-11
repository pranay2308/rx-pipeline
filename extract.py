"""
extract.py
==========
Extracts structured fields from a prescription image using OCR + rules.

This is the V1 extraction module. It takes a path to a prescription image
and returns a dict with three field groups: patient, prescriber, script.
The shape of the returned dict mirrors the ground-truth JSON schema so
that evaluation is a direct field-by-field comparison.

Strategy:
    1. Run Tesseract OCR on the image to get raw text
    2. Split the text into logical sections (prescriber / patient / script)
       based on header keywords and known anchors
    3. Within each section, extract specific fields using regex patterns,
       keyword-anchored lookups, and positional inference for free-form
       fields like addresses

This module exposes ONE main function: extract_fields(image_path).
Everything else is a helper.

Why rules instead of ML:
    For V1 we want a transparent baseline. Every field-level failure can
    be traced to a specific regex or anchor — no black box. Once we have
    accuracy numbers, we can decide where ML investment pays off.

CHANGES IN THIS VERSION:
    - Now extracts patient city_state_zip (the line after the address)
    - Now extracts prescriber address AND city_state_zip via positional
      inference (the lines between the prescriber name and the phone line)
"""

import re
from pathlib import Path

import pytesseract
from PIL import Image


# ---------------------------------------------------------------------------
# Regex patterns for fields that follow strict formats
# ---------------------------------------------------------------------------

NPI_RE   = re.compile(r'\b[12]\d{9}\b')                          # 10 digits, starts with 1 or 2
DEA_RE   = re.compile(r'\b[A-Z]{2}\d{7}\b')                      # 2 letters + 7 digits
PHONE_RE = re.compile(r'\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}')    # US phone
DATE_RE  = re.compile(r'\b\d{1,2}/\d{1,2}/\d{2,4}\b')            # MM/DD/YYYY
INT_RE   = re.compile(r'\b\d+\b')                                # any integer

# City, State, ZIP. Matches "South Patrickmouth, NC 33454" or "St. Louis, MO 63101-1234"
CITY_STATE_ZIP_RE = re.compile(r'[A-Za-z][A-Za-z\s\.\-]+,\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?')


# ---------------------------------------------------------------------------
# Step 1: OCR
# ---------------------------------------------------------------------------

def run_ocr(image_path):
    """Run Tesseract on a single image and return the raw extracted text."""
    image = Image.open(image_path)
    return pytesseract.image_to_string(image)


# ---------------------------------------------------------------------------
# Step 2: Section splitting
# ---------------------------------------------------------------------------

def split_sections(ocr_text):
    """
    Split raw OCR text into three sections based on header keywords.

    Lines before "PATIENT INFORMATION"  → prescriber letterhead
    Lines between "PATIENT INFORMATION" and 'Sig:' → patient
    Lines from medication-name onward → script
    """
    lines = [line.strip() for line in ocr_text.split('\n') if line.strip()]

    patient_start = _find_line_index(lines, ['PATIENT INFORMATION', 'PATIENT INFO', 'PATIENT'])

    # Find the patient/script boundary. 'Sig:' is the primary anchor: the
    # medication-name line sits directly above it, so we back up one line to keep
    # that line in the script block. In this template 'Date Written' sits just
    # above the medication line, so when it's present we extend the boundary up to
    # it — otherwise written_date gets stranded at the bottom of the patient block.
    sig_idx  = _find_line_index(lines, ['Sig:', 'Sig '])
    date_idx = _find_line_index(lines, ['Date Written'])

    if sig_idx > patient_start:
        script_start = sig_idx - 1
        if patient_start < date_idx < script_start:
            script_start = date_idx
    else:
        # 'Sig:' didn't survive OCR — fall back to any other script anchor so the
        # patient block isn't lost entirely. If none survive, let the patient
        # section run to the end rather than collapsing it to empty (which would
        # lose the whole patient block — name, dob, phone — not just the script).
        fallback = _find_line_index(lines, ['Disp:', 'Qty:', 'Refills:',
                                            'Dispense', 'Date Written'])
        script_start = fallback if fallback > patient_start else len(lines)

    prescriber_lines = lines[:patient_start] if patient_start >= 0 else lines
    patient_lines   = (lines[patient_start:script_start]
                       if patient_start >= 0 and script_start > patient_start
                       else [])
    script_lines    = lines[script_start:]

    return {
        'prescriber_block': '\n'.join(prescriber_lines),
        'patient_block':    '\n'.join(patient_lines),
        'script_block':     '\n'.join(script_lines),
    }


def _find_line_index(lines, keywords):
    """First line index containing any keyword (case-insensitive). -1 if not found."""
    for i, line in enumerate(lines):
        for kw in keywords:
            if kw.lower() in line.lower():
                return i
    return -1


# ---------------------------------------------------------------------------
# Step 3a: Prescriber extraction
# ---------------------------------------------------------------------------

def extract_prescriber(block):
    """
    Pull prescriber fields out of the prescriber-section text.

    The prescriber block has NO field labels — it's a letterhead. We rely
    on positional inference + format-based anchors:

        Line 0:  Clinic name              (first line)
        Line 1:  "Dr. Name, MD/DO/NP"     (starts with 'Dr.')
        Line 2:  Street address            (between name and phone)
        Line 3:  City, ST ZIP              (matches city/state/zip regex)
        Line 4:  "Phone: ... Fax: ..."
        Line 5:  "NPI: 1234567890"
        Line 6:  "DEA: AB1234567"          (optional)
    """
    fields = {}
    lines = [line for line in block.split('\n') if line.strip()]

    # --- Format-anchored fields (high confidence) ---
    npi_match = NPI_RE.search(block)
    fields['npi'] = npi_match.group(0) if npi_match else None

    dea_match = DEA_RE.search(block)
    fields['dea'] = dea_match.group(0) if dea_match else None

    phones = PHONE_RE.findall(block)
    fields['phone'] = phones[0] if len(phones) >= 1 else None
    fields['fax']   = phones[1] if len(phones) >= 2 else None

    # --- Clinic: first non-empty line ---
    fields['clinic'] = lines[0] if lines else None

    # --- Prescriber name: first line starting with 'Dr.' ---
    fields['name'] = None
    name_line_idx = None
    for i, line in enumerate(lines):
        if line.strip().lower().startswith('dr.'):
            fields['name'] = line.strip()
            name_line_idx = i
            break

    # --- Address: lines BETWEEN the prescriber name and the phone/NPI line ---
    fields['address']        = None
    fields['city_state_zip'] = None

    if name_line_idx is not None:
        # Find the first phone/NPI/fax line to bound the address region
        end_idx = len(lines)
        for i in range(name_line_idx + 1, len(lines)):
            lower = lines[i].lower()
            if 'phone:' in lower or 'npi:' in lower or 'fax:' in lower:
                end_idx = i
                break

        address_lines = lines[name_line_idx + 1:end_idx]

        if address_lines:
            # The line matching "City, ST ZIP" is the city_state_zip
            for line in address_lines:
                if CITY_STATE_ZIP_RE.search(line):
                    fields['city_state_zip'] = line.strip()
                    break

            # Everything else in the address region is the street address
            street_lines = [l for l in address_lines
                            if not CITY_STATE_ZIP_RE.search(l)]
            if street_lines:
                fields['address'] = ' '.join(street_lines).strip()

    return fields


# ---------------------------------------------------------------------------
# Step 3b: Patient extraction
# ---------------------------------------------------------------------------

def extract_patient(block):
    """
    Pull patient fields out of the patient-section text.

    The patient block has keyword labels:

        PATIENT INFORMATION
        Name: John Smith
        DOB: 05/03/1973           Phone: (327) 587-1291
        Address: 65423 Garcia Light
                 West Melanieview, AS 06196

    The address spans TWO lines — the 'Address:' line (with street) and the
    indented line below (with city/state/zip).
    """
    fields = {}
    lines = block.split('\n')

    fields['full_name'] = _value_after_keyword(block, ['Name:'])
    fields['phone']     = _first_match(PHONE_RE, _value_after_keyword(block, ['Phone:']) or '')

    # DOB: anchor on the date VALUE, not the 'DOB:' label. Tesseract frequently
    # misreads the label (e.g. 'DOB:' -> 'Dos:' or 'DOB.'), which made exact-label
    # lookup fail on ~half the documents even though the date itself OCR'd cleanly.
    # The patient block contains exactly one date (the phone matches PHONE_RE, not
    # DATE_RE), so we try the label first, then fall back to the first date present.
    labeled_dob = _first_match(DATE_RE, _value_after_keyword(block, ['DOB:']) or '')
    fields['dob'] = labeled_dob or _first_match(DATE_RE, block)

    # --- Address: two-line extraction ---
    fields['address']        = None
    fields['city_state_zip'] = None

    for i, line in enumerate(lines):
        if 'address:' in line.lower():
            # Street part: text after 'Address:' on the same line
            idx = line.lower().find('address:')
            street = line[idx + len('address:'):].strip()
            if street:
                fields['address'] = street

            # City/state/zip part: next non-empty line that matches the regex
            for j in range(i + 1, len(lines)):
                next_line = lines[j].strip()
                if not next_line:
                    continue
                if CITY_STATE_ZIP_RE.search(next_line):
                    fields['city_state_zip'] = next_line
                break

            break

    return fields


# ---------------------------------------------------------------------------
# Step 3c: Script extraction
# ---------------------------------------------------------------------------

def extract_script(block):
    """Pull script (medication) fields out of the script-section text."""
    fields = {}

    fields['sig']          = _value_after_keyword(block, ['Sig:'])
    fields['quantity']     = _first_match(INT_RE, _value_after_keyword(block, ['Disp:', 'Qty:']) or '')
    fields['refills']      = _first_match(INT_RE, _value_after_keyword(block, ['Refills:']) or '')
    fields['days_supply']  = _first_match(INT_RE, _value_after_keyword(block, ['Days Supply:']) or '')
    fields['written_date'] = _first_match(DATE_RE, _value_after_keyword(block, ['Date Written:']) or '')
    # Medication name + strength: extracted from the line just before 'Sig:'.
    # Format is "<name> <strength>" where strength starts at the first digit
    # (e.g. "Albuterol HFA 90mcg/actuation" -> name="Albuterol HFA", strength="90mcg/actuation").
    # Tesseract often misreads the leading ℞ symbol as garbage. It comes out as
    # a non-letter ('&') OR as a short 1-2 letter token ('Py', 'Pe', 'R') sitting
    # before the drug name. Strip either form: leading non-letters, or a leading
    # 1-2 char word followed by whitespace.
    fields['medication_name'] = None
    fields['strength'] = None
    lines = block.split('\n')
    for i, line in enumerate(lines):
        if 'sig:' in line.lower() and i > 0:
            med_line = lines[i-1].strip()
            med_line = re.sub(r'^(?:[^A-Za-z]+|[A-Za-z]{1,2}\s+)', '', med_line).strip()

            # Split at the first digit: everything before = name, from digit onward = strength
            match = re.search(r'\d', med_line)
            if match:
                split_at = match.start()
                # rstrip trailing punctuation OCR leaves on the name ('Gabapentin.')
                fields['medication_name'] = med_line[:split_at].strip().rstrip(' .,;:') or None
                fields['strength']        = med_line[split_at:].strip() or None
            else:
                # No digit found — treat the whole line as the medication name
                fields['medication_name'] = med_line.rstrip(' .,;:') or None

            break

    return fields


    # # Medication line: the line just before 'Sig:'.
    # # Tesseract often misreads ℞ as garbage, so we strip leading non-letters.
    # fields['medication_line'] = None
    # lines = block.split('\n')
    # for i, line in enumerate(lines):
    #     if 'sig:' in line.lower() and i > 0:
    #         med_line = lines[i-1].strip()
    #         med_line = re.sub(r'^[^A-Za-z]+', '', med_line).strip()
    #         fields['medication_line'] = med_line
    #         break

    # return fields
    
# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _value_after_keyword(text, keywords):
    """First line containing a keyword → return what comes after the keyword."""
    for line in text.split('\n'):
        for kw in keywords:
            if kw.lower() in line.lower():
                idx = line.lower().find(kw.lower())
                return line[idx + len(kw):].strip()
    return None


def _first_match(pattern, text):
    """First regex match in text, or None."""
    if not text:
        return None
    m = pattern.search(text)
    return m.group(0) if m else None


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def extract_fields(image_path):
    """
    Top-level extraction: image path → structured dict matching ground-truth schema.

    Returns:
        {
          'document_id':  str,
          'patient':      { full_name, dob, phone, address, city_state_zip },
          'prescriber':   { name, clinic, npi, dea, phone, fax,
                            address, city_state_zip },
          'script':       { medication_line, sig, quantity, refills,
                            days_supply, written_date }
        }
    """
    image_path = Path(image_path)

    raw_text = run_ocr(image_path)
    sections = split_sections(raw_text)

    return {
        'document_id':   image_path.stem,
        'patient':       extract_patient(sections['patient_block']),
        'prescriber':    extract_prescriber(sections['prescriber_block']),
        'script':        extract_script(sections['script_block']),
        '_raw_ocr_text': raw_text,
    }


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import json

    image_dir = Path('data/images')
    image_paths = sorted(image_dir.glob('*.png'))

    print(f"Extracting from {len(image_paths)} images in {image_dir}\n")

    for image_path in image_paths:
        print(f"\n{'=' * 60}")
        print(f"Document: {image_path.stem}")
        print(f"{'=' * 60}")
        result = extract_fields(image_path)
        # Drop the raw OCR text from display (too long and noisy)
        display = {k: v for k, v in result.items() if k != '_raw_ocr_text'}
        print(json.dumps(display, indent=2))