"""
Smoke test: run Tesseract OCR on one synthetic prescription.

Purpose: confirm the entire stack works end-to-end before we build the real pipeline.

If this script runs and prints recognizable text from rx_003.png, the environment
is fully working and we can move on to building the pipeline.

If this script errors or prints garbage, we debug now — while the surface area is small.
"""

from pathlib import Path
from PIL import Image
import pytesseract

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# We use rx_003 because it's the cleanest of the 10 (lowest noise).
# If Tesseract can't read this one, it can't read any of them.
IMAGE_PATH = Path('data/images/rx_003.png')


# ---------------------------------------------------------------------------
# Step 1: Confirm the image file exists where we expect
# ---------------------------------------------------------------------------

print("=" * 60)
print("SMOKE TEST: Tesseract OCR on synthetic prescription")
print("=" * 60)

if not IMAGE_PATH.exists():
    print(f"\n[ERROR] Image not found at: {IMAGE_PATH.absolute()}")
    print("Make sure your working directory is the project root.")
    exit(1)

print(f"\n[1/4] Image found: {IMAGE_PATH}")
print(f"      File size: {IMAGE_PATH.stat().st_size:,} bytes")


# ---------------------------------------------------------------------------
# Step 2: Open the image with Pillow
# ---------------------------------------------------------------------------

image = Image.open(IMAGE_PATH)
print(f"\n[2/4] Image opened successfully")
print(f"      Dimensions: {image.size[0]} x {image.size[1]} pixels")
print(f"      Mode: {image.mode}")


# ---------------------------------------------------------------------------
# Step 3: Run Tesseract OCR on the image
# ---------------------------------------------------------------------------

print(f"\n[3/4] Running Tesseract OCR...")
print(f"      (this may take a few seconds on first run)")

extracted_text = pytesseract.image_to_string(image)


# ---------------------------------------------------------------------------
# Step 4: Display what Tesseract extracted
# ---------------------------------------------------------------------------

print(f"\n[4/4] OCR complete. Extracted text below:")
print("-" * 60)
print(extracted_text)
print("-" * 60)


# ---------------------------------------------------------------------------
# Quick success check
# ---------------------------------------------------------------------------

# Tesseract should at least find the word "PATIENT" or the Rx symbol or some
# recognizable text. We do a loose check here — if NONE of these show up,
# something is wrong.

success_signals = ['PATIENT', 'NPI', 'Sig', 'Phone', 'Date']
hits = [signal for signal in success_signals if signal.lower() in extracted_text.lower()]

print(f"\nSanity check: found {len(hits)} of {len(success_signals)} expected signals.")
print(f"Signals found: {hits}")

if len(hits) >= 2:
    print("\n[SUCCESS] OCR is working. Environment is healthy.")
else:
    print("\n[WARNING] OCR returned text but didn't find expected fields.")
    print("This may mean the image is too noisy, or Tesseract needs preprocessing.")