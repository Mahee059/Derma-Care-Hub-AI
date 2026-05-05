"""
Convert folder-based skin disease dataset to the training format.

Expected input structure:
    IMG_CLASSES/
        3. Atopic Dermatitis - 1.25k/
            img1.jpg
            img2.jpg
        2. Melanoma 15.75k/
            img1.jpg
        ...

Output:
    data/images/   - All images copied with unique names
    data/labels.csv - Multi-label CSV (one-hot per class)

Usage:
    cd AI-Service
    python -m training.prepare_dataset
"""

import os
import csv
import shutil
from pathlib import Path

# ── Configuration ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_ROOT.parent / "IMG_CLASSES"
OUTPUT_IMAGES = PROJECT_ROOT / "data" / "images"
OUTPUT_CSV = PROJECT_ROOT / "data" / "labels.csv"

# Map folder names to clean short labels
CLASS_MAP = {
    "10. Warts Molluscum and other Viral Infections - 2103": "warts_viral",
    "2. Melanoma 15.75k": "melanoma",
    "3. Atopic Dermatitis - 1.25k": "atopic_dermatitis",
    "4. Basal Cell Carcinoma (BCC) 3323": "basal_cell_carcinoma",
    "5. Melanocytic Nevi (NV) - 7970": "melanocytic_nevi",
    "6. Benign Keratosis-like Lesions (BKL) 2624": "benign_keratosis",
    "7. Psoriasis pictures Lichen Planus and related diseases - 2k": "psoriasis",
    "8. Seborrheic Keratoses and other Benign Tumors - 1.8k": "seborrheic_keratoses",
    "9. Tinea Ringworm Candidiasis and other Fungal Infections - 1.7k": "fungal_infections",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def prepare():
    print(f"Source: {SOURCE_DIR}")
    print(f"Output: {OUTPUT_IMAGES}")

    if not SOURCE_DIR.exists():
        print(f"ERROR: Source directory not found: {SOURCE_DIR}")
        return

    # Create output dirs
    OUTPUT_IMAGES.mkdir(parents=True, exist_ok=True)

    # Get sorted class labels for consistent column order
    all_labels = sorted(CLASS_MAP.values())
    print(f"\nClasses ({len(all_labels)}): {all_labels}")

    rows = []
    counter = 0
    skipped = 0

    for folder_name, label in CLASS_MAP.items():
        folder_path = SOURCE_DIR / folder_name
        if not folder_path.exists():
            print(f"  WARNING: Folder not found: {folder_name}")
            continue

        # Get all image files (including subdirectories)
        image_files = [
            f for f in folder_path.rglob("*")
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        ]

        print(f"  {label}: {len(image_files)} images")

        for img_path in image_files:
            new_name = f"img_{counter:06d}{img_path.suffix.lower()}"
            dest = OUTPUT_IMAGES / new_name

            try:
                shutil.copy2(img_path, dest)
            except Exception as e:
                print(f"    Skip {img_path.name}: {e}")
                skipped += 1
                continue

            # One-hot encoding: 1 for this class, 0 for all others
            row = {"image": new_name}
            for lbl in all_labels:
                row[lbl] = 1 if lbl == label else 0
            rows.append(row)
            counter += 1

    # Write CSV
    fieldnames = ["image"] + all_labels
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDone! {counter} images prepared, {skipped} skipped")
    print(f"CSV: {OUTPUT_CSV}")
    print(f"Images: {OUTPUT_IMAGES}")


if __name__ == "__main__":
    prepare()
