import os


# ============================================================
# Inställningar
# ============================================================

SEED = 42
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 6


# ============================================================
# Dataset
# ============================================================

SOURCE_DATASET_DIR = "./dataset"
CLEANED_DATASET_DIR = "./dataset_cleaned"

SOURCE_TRAIN_DIR = os.path.join(SOURCE_DATASET_DIR, "train")
SOURCE_VAL_DIR = os.path.join(SOURCE_DATASET_DIR, "val")
SOURCE_TEST_DIR = os.path.join(SOURCE_DATASET_DIR, "test")

TRAIN_DIR = os.path.join(CLEANED_DATASET_DIR, "train")
VAL_DIR = os.path.join(CLEANED_DATASET_DIR, "val")
TEST_DIR = os.path.join(CLEANED_DATASET_DIR, "test")

SOURCE_DATASET_SPLITS = {
    "Träning": SOURCE_TRAIN_DIR,
    "Validering": SOURCE_VAL_DIR,
    "Test": SOURCE_TEST_DIR,
}

CLEANED_DATASET_SPLITS = {
    "Träning": TRAIN_DIR,
    "Validering": VAL_DIR,
    "Test": TEST_DIR,
}

DATASET_SPLIT_NAMES = ("train", "val", "test")
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".gif")


# ============================================================
# Output-mappar
# ============================================================

OUTPUT_DIR = "./outputs"
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
MODEL_DIR = os.path.join(OUTPUT_DIR, "model")
EDA_DIR = os.path.join(OUTPUT_DIR, "eda")
EDA_BEFORE_DIR = os.path.join(EDA_DIR, "before_cleaning")
EDA_AFTER_DIR = os.path.join(EDA_DIR, "after_cleaning")

MODEL_PATH = os.path.join(MODEL_DIR, "mushroom_classifier.keras")
ACCURACY_PLOT_PATH = os.path.join(RESULTS_DIR, "training_accuracy.png")
LOSS_PLOT_PATH = os.path.join(RESULTS_DIR, "training_loss.png")
CONFUSION_MATRIX_PATH = os.path.join(RESULTS_DIR, "confusion_matrix.png")
TEST_RESULTS_PATH = os.path.join(RESULTS_DIR, "test_results.txt")
CLASSIFICATION_REPORT_PATH = os.path.join(
    RESULTS_DIR, "classification_report.txt"
)
ROC_CURVE_PATH = os.path.join(RESULTS_DIR, "roc_curve.png")
MISCLASSIFIED_IMAGES_PATH = os.path.join(
    RESULTS_DIR, "misclassified_images.png"
)
ADVANCED_RESULTS_PATH = os.path.join(
    RESULTS_DIR, "advanced_results.txt"
)

# ============================================================
# Klasser
# ============================================================

# Klassordning:
# 0 = edible
# 1 = poisonous
CLASS_NAMES = ["edible", "poisonous"]

# Gränsen mellan klasserna
PREDICTION_THRESHOLD = 0.5


# ============================================================
# Träningsinställningar
# ============================================================

# Fas 1: Träna endast klassificeringsdelen
HEAD_EPOCHS = 10
HEAD_LEARNING_RATE = 1e-3

# Fas 2: Fine-tuna de sista lagren i ResNet50V2
FINE_TUNE_EPOCHS = 40
FINE_TUNE_LAYERS = 30
FINE_TUNE_LEARNING_RATE = 1e-5


# ============================================================
# EDA-inställningar
# ============================================================

EXAMPLES_PER_CLASS = 5
