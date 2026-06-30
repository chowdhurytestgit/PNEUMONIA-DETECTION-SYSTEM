import os
import shutil
import random
from pathlib import Path

# ==========================
# Configuration
# ==========================

RANDOM_SEED = 42

TRAIN_RATIO = 0.80
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SOURCE_DATASET = os.path.join(BASE_DIR, "chest_xray")

DESTINATION = os.path.join(BASE_DIR, "dataset")

CLASSES = [
    "NORMAL",
    "PNEUMONIA"
]

random.seed(RANDOM_SEED)

# ==========================
# Create folders
# ==========================

for split in ["train", "valid", "test"]:

    for cls in CLASSES:

        Path(
            os.path.join(
                DESTINATION,
                split,
                cls
            )
        ).mkdir(
            parents=True,
            exist_ok=True
        )

# ==========================
# Split Training Data
# ==========================

for cls in CLASSES:

    src = os.path.join(
        SOURCE_DATASET,
        "train",
        cls
    )

    images = [
        img for img in os.listdir(src)
        if img.lower().endswith(
            (".jpeg", ".jpg", ".png")
        )
    ]

    random.shuffle(images)

    split_index = int(
        len(images) * TRAIN_RATIO
    )

    train_images = images[:split_index]

    valid_images = images[split_index:]

    # -------------------------
    # Copy Train
    # -------------------------

    for img in train_images:

        shutil.copy2(

            os.path.join(src, img),

            os.path.join(
                DESTINATION,
                "train",
                cls,
                img
            )

        )

    # -------------------------
    # Copy Validation
    # -------------------------

    for img in valid_images:

        shutil.copy2(

            os.path.join(src, img),

            os.path.join(
                DESTINATION,
                "valid",
                cls,
                img
            )

        )

# ==========================
# Copy Test Set
# ==========================

for cls in CLASSES:

    src = os.path.join(
        SOURCE_DATASET,
        "test",
        cls
    )

    images = [
        img for img in os.listdir(src)
        if img.lower().endswith(
            (".jpeg", ".jpg", ".png")
        )
    ]

    for img in images:

        shutil.copy2(

            os.path.join(src, img),

            os.path.join(
                DESTINATION,
                "test",
                cls,
                img
            )

        )

print("=" * 50)
print("Dataset Created Successfully")
print("=" * 50)