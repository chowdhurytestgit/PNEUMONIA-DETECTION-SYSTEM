import os

# ==========================================================
# Directories
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")

TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VALID_DIR = os.path.join(DATASET_DIR, "valid")
TEST_DIR = os.path.join(DATASET_DIR, "test")

MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
LOG_DIR = os.path.join(BASE_DIR, "logs")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ==========================================================
# Dataset
# ==========================================================

IMG_SIZE = (224, 224)

INPUT_SHAPE = (224, 224, 3)

NUM_CLASSES = 2

BATCH_SIZE = 32

SEED = 42

# ==========================================================
# Training
# ==========================================================

EPOCHS_STAGE1 = 10

EPOCHS_STAGE2 = 10

LEARNING_RATE = 1e-4

FINE_TUNE_LR = 1e-5

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "best_model.keras"
)

# ===============================
# Fine-Tuning
# ===============================

FINE_TUNE_AT = 220      # Unfreeze approximately last 20-25 layers
FINE_TUNE_EPOCHS = 10

FINE_TUNE_LR = 1e-5