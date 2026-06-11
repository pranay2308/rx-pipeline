"""
Synthetic US Prescription Generator (V1 prototype)
---------------------------------------------------
Generates N synthetic US prescription images + matching ground-truth JSON files.

Design choices:
- US prescription format (NPI, DEA optional, US addresses, US phone format)
- Layout intentionally varied across documents (prescriber block top vs. letterhead)
- Noise: gaussian blur, rotation, faded background, watermark, scan-edge degradation
- Each image paired with a JSON file containing the *exact* fields rendered
- Ground truth is the source of truth for evaluation later

Outputs:
    data/images/rx_001.png ... rx_010.png
    data/ground_truth/rx_001.json ... rx_010.json
"""

import json
import os
import random
import string
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont
from faker import Faker

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

fake = Faker('en_US')
Faker.seed(42)
random.seed(42)

BASE_DIR = Path(__file__).parent / 'data'
IMG_DIR = BASE_DIR / 'images'
GT_DIR = BASE_DIR / 'ground_truth'
IMG_DIR.mkdir(parents=True, exist_ok=True)
GT_DIR.mkdir(parents=True, exist_ok=True)

# Fonts - try a few common system fonts, fall back to default
def get_font(size, bold=False):
    candidates = [
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf' if bold
            else '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf' if bold
            else '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Domain data
# ---------------------------------------------------------------------------

MEDICATIONS = [
    # (name, common strengths, common sigs)
    ('Lisinopril',     ['5mg', '10mg', '20mg', '40mg'],
        ['Take one tablet by mouth daily',
         'Take one tablet by mouth every morning']),
    ('Metformin',      ['500mg', '850mg', '1000mg'],
        ['Take one tablet by mouth twice daily with meals',
         'Take one tablet by mouth with breakfast and dinner']),
    ('Atorvastatin',   ['10mg', '20mg', '40mg', '80mg'],
        ['Take one tablet by mouth at bedtime',
         'Take one tablet by mouth daily in the evening']),
    ('Amoxicillin',    ['250mg', '500mg', '875mg'],
        ['Take one capsule by mouth three times daily for 10 days',
         'Take one capsule by mouth every 8 hours for 7 days']),
    ('Sertraline',     ['25mg', '50mg', '100mg'],
        ['Take one tablet by mouth daily',
         'Take one tablet by mouth every morning']),
    ('Levothyroxine',  ['25mcg', '50mcg', '75mcg', '100mcg'],
        ['Take one tablet by mouth daily on empty stomach 30 min before breakfast']),
    ('Omeprazole',     ['20mg', '40mg'],
        ['Take one capsule by mouth daily before breakfast']),
    ('Albuterol HFA',  ['90mcg/actuation'],
        ['Inhale 2 puffs by mouth every 4-6 hours as needed for shortness of breath']),
    ('Hydrochlorothiazide', ['12.5mg', '25mg'],
        ['Take one tablet by mouth daily in the morning']),
    ('Gabapentin',     ['100mg', '300mg', '600mg'],
        ['Take one capsule by mouth three times daily']),
]

CLINIC_TYPES = [
    'Family Medicine', 'Internal Medicine', 'Primary Care',
    'Cardiology Associates', 'Medical Group', 'Health Partners',
]

def generate_npi():
    """Type 1 NPI: 10 digits, starts with 1."""
    return '1' + ''.join(random.choices(string.digits, k=9))

def generate_dea():
    """DEA: 2 letters + 7 digits."""
    return ''.join(random.choices(string.ascii_uppercase, k=2)) + \
           ''.join(random.choices(string.digits, k=7))

def format_phone_us(raw=None):
    """US phone in (xxx) xxx-xxxx format."""
    if raw is None:
        area = random.randint(200, 989)
        exch = random.randint(200, 989)
        sub  = random.randint(0, 9999)
        return f"({area}) {exch:03d}-{sub:04d}"
    return raw

def random_date_within(days_back=60):
    d = datetime.now() - timedelta(days=random.randint(1, days_back))
    return d.strftime('%m/%d/%Y')

def random_dob():
    d = datetime.now() - timedelta(days=random.randint(365*5, 365*90))
    return d.strftime('%m/%d/%Y')


# ---------------------------------------------------------------------------
# Ground-truth record generation
# ---------------------------------------------------------------------------

def build_record(doc_id, controlled=False):
    """Build one ground-truth record."""
    med_name, strengths, sigs = random.choice(MEDICATIONS)
    strength = random.choice(strengths)
    sig      = random.choice(sigs)

    # Build prescriber
    first = fake.first_name()
    last  = fake.last_name()
    suffix = random.choice(['MD', 'MD', 'MD', 'DO', 'NP'])

    prescriber = {
        'name':    f"Dr. {first} {last}, {suffix}",
        'clinic':  f"{last} {random.choice(CLINIC_TYPES)}",
        'npi':     generate_npi(),
        'dea':     generate_dea() if controlled else None,
        'address': fake.street_address(),
        'city_state_zip': f"{fake.city()}, {fake.state_abbr()} {fake.zipcode()}",
        'phone':   format_phone_us(),
        'fax':     format_phone_us(),
    }

    # Build patient
    p_first = fake.first_name()
    p_last  = fake.last_name()
    patient = {
        'first_name': p_first,
        'last_name':  p_last,
        'full_name':  f"{p_first} {p_last}",
        'dob':        random_dob(),
        'phone':      format_phone_us(),
        'address':    fake.street_address(),
        'city_state_zip': f"{fake.city()}, {fake.state_abbr()} {fake.zipcode()}",
    }

    # Build script
    script = {
        'medication_name': med_name,
        'strength':        strength,
        'quantity':        str(random.choice([30, 60, 90, 14, 20])),
        'sig':             sig,
        'refills':         str(random.choice([0, 1, 2, 3, 5])),
        'days_supply':     str(random.choice([30, 60, 90])),
        'written_date':    random_date_within(),
        'daw':             random.random() < 0.2,  # 20% Dispense As Written
    }

    return {
        'document_id':    f"rx_{doc_id:03d}",
        'is_prescription': True,
        'patient':         patient,
        'prescriber':      prescriber,
        'script':          script,
        'meta': {
            'controlled_substance': controlled,
            'generated_at': datetime.now().isoformat(timespec='seconds'),
        },
    }


# ---------------------------------------------------------------------------
# Image rendering
# ---------------------------------------------------------------------------

def render_prescription(record, noise_level='low'):
    """
    Render record into a prescription image.
    noise_level: 'clean', 'low', 'medium', 'heavy'
    Returns a PIL Image.
    """
    W, H = 1000, 1300
    img = Image.new('RGB', (W, H), color='white')
    draw = ImageDraw.Draw(img)

    f_title = get_font(22, bold=True)
    f_head  = get_font(14, bold=True)
    f_body  = get_font(14)
    f_small = get_font(11)
    f_big   = get_font(28, bold=True)

    # ----- Prescriber letterhead -----
    p = record['prescriber']
    draw.text((40, 30),  p['clinic'],          font=f_title, fill='black')
    draw.text((40, 65),  p['name'],            font=f_body,  fill='black')
    draw.text((40, 90),  p['address'],         font=f_body,  fill='black')
    draw.text((40, 110), p['city_state_zip'],  font=f_body,  fill='black')
    draw.text((40, 130), f"Phone: {p['phone']}    Fax: {p['fax']}",
              font=f_body, fill='black')
    draw.text((40, 150), f"NPI: {p['npi']}",   font=f_body,  fill='black')
    if p['dea']:
        draw.text((300, 150), f"DEA: {p['dea']}", font=f_body, fill='black')

    # Horizontal divider
    draw.line((40, 185, W-40, 185), fill='black', width=2)

    # ----- Patient block -----
    pt = record['patient']
    draw.text((40, 210), "PATIENT INFORMATION", font=f_head, fill='black')
    draw.text((40, 240), f"Name: {pt['full_name']}",      font=f_body, fill='black')
    draw.text((40, 265), f"DOB: {pt['dob']}",             font=f_body, fill='black')
    draw.text((300, 265), f"Phone: {pt['phone']}",         font=f_body, fill='black')
    draw.text((40, 290), f"Address: {pt['address']}",     font=f_body, fill='black')
    draw.text((40, 315), f"         {pt['city_state_zip']}", font=f_body, fill='black')

    draw.line((40, 350, W-40, 350), fill='black', width=1)

    # ----- Date written -----
    s = record['script']
    draw.text((40, 370), f"Date Written: {s['written_date']}",
              font=f_body, fill='black')

    # ----- Big Rx symbol -----
    draw.text((40, 410), "℞", font=f_big, fill='black')

    # ----- Medication block -----
    draw.text((100, 415), f"{s['medication_name']} {s['strength']}",
              font=f_head, fill='black')
    draw.text((100, 445), f"Sig: {s['sig']}", font=f_body, fill='black')
    draw.text((100, 475), f"Disp: {s['quantity']}", font=f_body, fill='black')
    draw.text((300, 475), f"Refills: {s['refills']}", font=f_body, fill='black')
    draw.text((500, 475), f"Days Supply: {s['days_supply']}", font=f_body, fill='black')
    if s['daw']:
        draw.text((100, 505), "[X] DISPENSE AS WRITTEN", font=f_head, fill='black')
    else:
        draw.text((100, 505), "[ ] DISPENSE AS WRITTEN", font=f_body, fill='black')

    # ----- Signature -----
    draw.line((40, 700, 500, 700), fill='black', width=1)
    draw.text((40, 710), "Prescriber Signature",       font=f_small, fill='black')
    draw.line((550, 700, W-40, 700), fill='black', width=1)
    draw.text((550, 710), "Date",                       font=f_small, fill='black')

    # Faked handwriting style signature (just italic-ish lines)
    draw.text((60, 670), f"/s/ {p['name'].split(',')[0]}",
              font=f_body, fill=(40, 40, 90))

    # ----- Footer / form id -----
    draw.text((40, H-50), f"Form RX-{record['document_id'].upper()}     Page 1 of 1",
              font=f_small, fill=(80, 80, 80))

    # ----- Apply noise -----
    img = apply_noise(img, noise_level)
    return img


def apply_noise(img, level):
    """Apply noise / degradation matching fax/scan conditions."""
    if level == 'clean':
        return img

    # Light blur to simulate scan resolution
    blur_radius = {'low': 0.4, 'medium': 0.8, 'heavy': 1.4}[level]
    img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    # Slight rotation (skew)
    skew_range = {'low': 0.7, 'medium': 1.5, 'heavy': 2.5}[level]
    angle = random.uniform(-skew_range, skew_range)
    img = img.rotate(angle, fillcolor='white', resample=Image.BILINEAR)

    # Add background tint / faded look
    if level in ('medium', 'heavy'):
        overlay = Image.new('RGB', img.size, color=(245, 245, 230))
        img = Image.blend(img, overlay, alpha=0.15)

    # Add salt-and-pepper-ish speckle
    if level in ('medium', 'heavy'):
        pixels = img.load()
        density = 0.005 if level == 'medium' else 0.015
        n_pixels = int(img.size[0] * img.size[1] * density)
        for _ in range(n_pixels):
            x = random.randint(0, img.size[0] - 1)
            y = random.randint(0, img.size[1] - 1)
            grey = random.randint(80, 180)
            pixels[x, y] = (grey, grey, grey)

    # Faded watermark on heavy
    if level == 'heavy':
        wm = Image.new('RGBA', img.size, (255, 255, 255, 0))
        wd = ImageDraw.Draw(wm)
        f_wm = get_font(90, bold=True)
        wd.text((img.size[0]//2 - 250, img.size[1]//2 - 80),
                "DEMO COPY", font=f_wm, fill=(200, 200, 200, 80))
        img = Image.alpha_composite(img.convert('RGBA'), wm).convert('RGB')

    return img


# ---------------------------------------------------------------------------
# Main: generate 10 documents with mixed noise levels
# ---------------------------------------------------------------------------

def main(n=10):
    # Plan: 4 clean/low, 4 medium, 2 heavy; 2 of them controlled (with DEA)
    plan = (
        [('low', False)] * 3 +
        [('low', True)]  * 1 +     # 1 controlled-substance Rx with DEA
        [('medium', False)] * 3 +
        [('medium', True)] * 1 +   # 1 more controlled
        [('heavy', False)] * 2
    )
    random.shuffle(plan)

    summary = []
    for i, (noise, controlled) in enumerate(plan[:n], start=1):
        record = build_record(i, controlled=controlled)
        img = render_prescription(record, noise_level=noise)

        img_path = IMG_DIR / f"{record['document_id']}.png"
        gt_path  = GT_DIR  / f"{record['document_id']}.json"

        img.save(img_path)
        with open(gt_path, 'w') as f:
            json.dump(record, f, indent=2)

        summary.append({
            'id':         record['document_id'],
            'noise':      noise,
            'controlled': controlled,
            'medication': record['script']['medication_name'],
            'patient':    record['patient']['full_name'],
        })
        print(f"  {record['document_id']}  noise={noise:<7}  controlled={controlled}  "
              f"med={record['script']['medication_name']}")

    # Save a summary index
    with open(BASE_DIR / 'index.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nGenerated {n} prescriptions.")
    print(f"  Images: {IMG_DIR}")
    print(f"  Ground truth: {GT_DIR}")


if __name__ == '__main__':
    main(10)
