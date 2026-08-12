import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.applications import ResNet50V2
from tensorflow.keras.applications.resnet_v2 import preprocess_input
from tensorflow.keras.layers import (
    Input,
    Dense,
    GlobalAveragePooling2D,
    BatchNormalization,
    Dropout,
    RandomRotation,
    RandomZoom,
    RandomTranslation,
    RandomFlip,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


# ============================================================
# Inställningar
# ============================================================

SEED = 42
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 6

TRAIN_DIR = "./dataset/train"
VAL_DIR = "./dataset/val"
TEST_DIR = "./dataset/test"


# ============================================================
# Output-mappar
# ============================================================

OUTPUT_DIR = "./outputs"
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
MODEL_DIR = os.path.join(OUTPUT_DIR, "model")

MODEL_PATH = os.path.join(MODEL_DIR, "mushroom_classifier.keras")
ACCURACY_PLOT_PATH = os.path.join(RESULTS_DIR, "training_accuracy.png")
LOSS_PLOT_PATH = os.path.join(RESULTS_DIR, "training_loss.png")
CONFUSION_MATRIX_PATH = os.path.join(RESULTS_DIR, "confusion_matrix.png")
TEST_RESULTS_PATH = os.path.join(RESULTS_DIR, "test_results.txt")
CLASSIFICATION_REPORT_PATH = os.path.join(
    RESULTS_DIR, "classification_report.txt"
)

# Skapa mapparna om de inte redan finns
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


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

# För bättre reproducerbarhet
tf.keras.utils.set_random_seed(SEED)


# ============================================================
# Hjälpfunktion för att räkna bilder
# ============================================================

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".gif")


def count_images(directory):
    count = 0

    for root, _, files in os.walk(directory):
        for filename in files:
            if filename.lower().endswith(VALID_EXTENSIONS):
                count += 1

    return count


# ============================================================
# Läs in dataset
# ============================================================

print("\nLaddar dataset...")

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    labels="inferred",
    label_mode="binary",
    class_names=CLASS_NAMES,
    color_mode="rgb",
    batch_size=BATCH_SIZE,
    image_size=IMAGE_SIZE,
    shuffle=True,
    seed=SEED,
    pad_to_aspect_ratio=True,
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    labels="inferred",
    label_mode="binary",
    class_names=CLASS_NAMES,
    color_mode="rgb",
    batch_size=BATCH_SIZE,
    image_size=IMAGE_SIZE,
    shuffle=False,
    pad_to_aspect_ratio=True,
)

test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    labels="inferred",
    label_mode="binary",
    class_names=CLASS_NAMES,
    color_mode="rgb",
    batch_size=BATCH_SIZE,
    image_size=IMAGE_SIZE,
    shuffle=False,
    pad_to_aspect_ratio=True,
)


# ============================================================
# Information om datasetet
# ============================================================

train_count = count_images(TRAIN_DIR)
val_count = count_images(VAL_DIR)
test_count = count_images(TEST_DIR)

print(
    f"\nDataset\n"
    f"-------\n"
    f"Träningsbilder:    {train_count}\n"
    f"Valideringsbilder: {val_count}\n"
    f"Testbilder:        {test_count}\n"
    f"\nKlasser:\n"
    f"  0 = edible\n"
    f"  1 = poisonous"
)


# ============================================================
# Kontrollera klassfördelningen
# ============================================================

class_counts = {}

for class_index, class_name in enumerate(CLASS_NAMES):
    class_directory = os.path.join(TRAIN_DIR, class_name)
    class_count = count_images(class_directory)
    class_counts[class_index] = class_count

    print(f"Antal {class_name}: " f"{class_count}")

# Kontrollera att båda klasserna innehåller bilder
for class_index, count in class_counts.items():
    if count == 0:
        raise ValueError(
            f"Klass "
            f"'{CLASS_NAMES[class_index]}' "
            f"innehåller inga träningsbilder."
        )


# ============================================================
# Class weights
# ============================================================

# Skapa labels utifrån antal bilder i respektive klass.
train_labels = np.concatenate(
    [
        np.full(class_counts[class_index], class_index, dtype=np.int32)
        for class_index in range(len(CLASS_NAMES))
    ]
)

classes = np.arange(len(CLASS_NAMES))
class_weights = compute_class_weight(
    class_weight="balanced", classes=classes, y=train_labels
)
class_weight_dict = {
    int(class_id): float(weight)
    for class_id, weight in zip(classes, class_weights)
}

print("\nClass weights:")

for class_id, weight in class_weight_dict.items():
    print(f"  {CLASS_NAMES[class_id]}: " f"{weight:.4f}")


# ============================================================
# Optimera data-pipelinen
# ============================================================

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(AUTOTUNE)
validation_dataset = validation_dataset.prefetch(AUTOTUNE)
test_dataset = test_dataset.prefetch(AUTOTUNE)


# ============================================================
# Data augmentation
# ============================================================

# Augmentation används endast under träning.
# Validerings- och testbilder förändras inte.
data_augmentation = tf.keras.Sequential(
    [
        RandomRotation(factor=10 / 360, seed=SEED),
        RandomZoom(height_factor=0.1, width_factor=0.1, seed=SEED),
        RandomTranslation(height_factor=0.1, width_factor=0.1, seed=SEED),
        RandomFlip(mode="horizontal", seed=SEED),
    ],
    name="data_augmentation",
)


# ============================================================
# Ladda ResNet50V2
# ============================================================

print("\nLaddar ResNet50V2...")

base_model = ResNet50V2(
    weights="imagenet", include_top=False, input_shape=(*IMAGE_SIZE, 3)
)


# ============================================================
# Fas 1: Frys hela ResNet50V2
# ============================================================

base_model.trainable = False
print("ResNet50V2 laddad.")


# ============================================================
# Bygg modellen
# ============================================================

inputs = Input(shape=(*IMAGE_SIZE, 3), name="image")

# Data augmentation
x = data_augmentation(inputs)

# ResNet50V2:s preprocessing.
# Pixelvärden omvandlas till det intervall ResNet50V2 förväntar sig.
x = preprocess_input(x)

# training=False gör att BatchNormalization-lagren i ResNet fortsätter
# använda sin redan inlärda statistik.
x = base_model(x, training=False)


# ============================================================
# Klassificeringsdelen ("head")
# ============================================================

x = GlobalAveragePooling2D(name="global_average_pooling")(x)
x = Dense(128, activation="relu", name="classifier_dense")(x)
x = BatchNormalization(name="classifier_batch_norm")(x)
x = Dropout(0.2, name="classifier_dropout")(x)
output = Dense(1, activation="sigmoid", name="prediction")(x)

model = Model(inputs=inputs, outputs=output, name="mushroom_classifier")


# ============================================================
# FAS 1: Träna endast klassificeringsdelen
# ============================================================

print(
    "\n========================================\n"
    "FAS 1: Tränar klassificeringsdelen\n"
    "========================================"
)

model.compile(
    optimizer=Adam(learning_rate=HEAD_LEARNING_RATE),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

early_stop_head = EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
)

model.summary()

history_head = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=HEAD_EPOCHS,
    class_weight=class_weight_dict,
    callbacks=[early_stop_head],
)


# ============================================================
# FAS 2
# Fine-tuning
# ============================================================

print(
    "\n========================================\n"
    "FAS 2: Fine-tuning av ResNet50V2\n"
    "========================================"
)

# Tillåt att lager i ResNet kan tränas
base_model.trainable = True

# Frys först alla lager
for layer in base_model.layers:
    layer.trainable = False

# Aktivera de sista lagren för fine-tuning
for layer in base_model.layers[-FINE_TUNE_LAYERS:]:
    # BatchNormalization hålls fryst
    if isinstance(layer, BatchNormalization):
        layer.trainable = False
    else:
        layer.trainable = True

# Räkna hur många ResNet-lager som faktiskt tränas
trainable_base_layers = sum(layer.trainable for layer in base_model.layers)

print(
    f"\nResNet-lager som fine-tunas: "
    f"{trainable_base_layers} / "
    f"{len(base_model.layers)}"
)

# Modellen måste kompileras igen efter att trainable-inställningarna ändrats.
model.compile(
    optimizer=Adam(learning_rate=FINE_TUNE_LEARNING_RATE),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

early_stop_fine_tune = EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
)

history_fine_tune = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=FINE_TUNE_EPOCHS,
    class_weight=class_weight_dict,
    callbacks=[early_stop_fine_tune],
)


# ============================================================
# Utvärdera modellen på testdatasetet
# ============================================================

print(
    "\n========================================\n"
    "TESTRESULTAT\n"
    "========================================"
)

test_loss, test_accuracy = model.evaluate(test_dataset, verbose=0)

print(
    f"Test accuracy: {test_accuracy * 100:.2f}%\n"
    f"Test loss:     {test_loss:.4f}"
)


# ============================================================
# Spara testresultatet
# ============================================================

with open(TEST_RESULTS_PATH, "w", encoding="utf-8") as file:
    file.write(
        "TESTRESULTAT\n"
        "===========\n\n"
        f"Test accuracy: {test_accuracy * 100:.2f}%\n"
        f"Test loss: {test_loss:.4f}\n\n"
        "Klassificering:\n"
        f"output < {PREDICTION_THRESHOLD} = predicted edible\n"
        f"output >= {PREDICTION_THRESHOLD} = predicted poisonous\n"
    )

print(f"\nTestresultat sparade:\n" f"{TEST_RESULTS_PATH}")


# ============================================================
# Spara modellen
# ============================================================

model.save(MODEL_PATH)
print(f"\nModellen sparades:\n" f"{MODEL_PATH}")


# ============================================================
# Hur modellens output tolkas
# ============================================================

print("\nPrediktion:")
print(f"  output < {PREDICTION_THRESHOLD}  " f"= predicted edible")
print(f"  output >= {PREDICTION_THRESHOLD} " f"= predicted poisonous")


# ============================================================
# Kombinera träningshistoriken: Fas 1 + Fas 2
# ============================================================

train_accuracy = (
    history_head.history["accuracy"] + history_fine_tune.history["accuracy"]
)
validation_accuracy = (
    history_head.history["val_accuracy"]
    + history_fine_tune.history["val_accuracy"]
)
train_loss = history_head.history["loss"] + history_fine_tune.history["loss"]
validation_loss = (
    history_head.history["val_loss"] + history_fine_tune.history["val_loss"]
)

# Antal epochs som faktiskt kördes i fas 1
head_epochs_ran = len(history_head.history["accuracy"])

# Totalt antal epochs
total_epochs = len(train_accuracy)
epochs = range(1, total_epochs + 1)


# ============================================================
# Plot: Accuracy
# ============================================================

plt.figure(figsize=(10, 5))
plt.plot(epochs, train_accuracy, label="Träning")
plt.plot(epochs, validation_accuracy, label="Validering")

# Markera var fine-tuning började
plt.axvline(
    x=head_epochs_ran + 0.5, linestyle="--", label="Fine-tuning börjar"
)

plt.title("Accuracy under träningen")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

# Spara bilden
plt.savefig(ACCURACY_PLOT_PATH, dpi=300, bbox_inches="tight")
print(f"\nAccuracy-graf sparad:\n" f"{ACCURACY_PLOT_PATH}")

plt.show()
plt.close()


# ============================================================
# Plot: Loss
# ============================================================

plt.figure(figsize=(10, 5))
plt.plot(epochs, train_loss, label="Träning")
plt.plot(epochs, validation_loss, label="Validering")

# Markera var fine-tuning började
plt.axvline(
    x=head_epochs_ran + 0.5, linestyle="--", label="Fine-tuning börjar"
)

plt.title("Loss under träningen")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

# Spara bilden
plt.savefig(LOSS_PLOT_PATH, dpi=300, bbox_inches="tight")
print(f"\nLoss-graf sparad:\n" f"{LOSS_PLOT_PATH}")

plt.show()
plt.close()


# ============================================================
# Prediktioner på testdatasetet
# ============================================================

print("\n========================================")
print("KLASSIFICERINGSRAPPORT")
print("========================================")

# Modellen ger ett sigmoidvärde
# mellan 0 och 1 för varje bild.
predictions = model.predict(test_dataset, verbose=0)

# Exempel:
#
# [[0.03],
#  [0.91],
#  [0.42]]
#
# blir:
#
# [0.03, 0.91, 0.42]
prediction_scores = predictions.ravel()


# ============================================================
# Omvandla modellens output till klass
# ============================================================

# output < 0.5
# -> klass 0
# -> edible
#
# output >= 0.5
# -> klass 1
# -> poisonous
predicted_classes = (prediction_scores >= PREDICTION_THRESHOLD).astype(int)


# ============================================================
# Hämta verkliga klasser från testdatasetet
# ============================================================

true_classes = np.concatenate(
    [labels.numpy().ravel() for _, labels in test_dataset]
).astype(int)

# Kontrollera att antalet stämmer
if len(true_classes) != len(predicted_classes):
    raise ValueError(
        "Antalet verkliga klasser och " "prediktioner matchar inte."
    )

print(f"Testbilder: " f"{len(true_classes)}")


# ============================================================
# Classification report
# ============================================================

report = classification_report(
    true_classes,
    predicted_classes,
    labels=[0, 1],
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0,
)

print("\n")
print(report)


# ============================================================
# Spara classification report
# ============================================================

with open(CLASSIFICATION_REPORT_PATH, "w", encoding="utf-8") as file:
    file.write("CLASSIFICATION REPORT\n")
    file.write("=====================\n\n")
    file.write(report)

print(
    f"Classification report sparad:\n" f"{CLASSIFICATION_REPORT_PATH}"
)


# ============================================================
# Confusion matrix
# ============================================================

conf_matrix = confusion_matrix(true_classes, predicted_classes, labels=[0, 1])

print("\nConfusion matrix:")
print(conf_matrix)

display = ConfusionMatrixDisplay(
    confusion_matrix=conf_matrix, display_labels=CLASS_NAMES
)
display.plot(values_format="d")

plt.title("Confusion Matrix - Testdataset")
plt.tight_layout()

# Spara confusion matrix
plt.savefig(CONFUSION_MATRIX_PATH, dpi=300, bbox_inches="tight")
print(f"\nConfusion matrix sparad:\n" f"{CONFUSION_MATRIX_PATH}")

plt.show()
plt.close()


# ============================================================
# Sammanfattning
# ============================================================

print("\n========================================")
print("KLART")
print("========================================")

print("\nModell:")
print(f"  {MODEL_PATH}")

print("\nResultat:")
print(f"  {ACCURACY_PLOT_PATH}")
print(f"  {LOSS_PLOT_PATH}")
print(f"  {CONFUSION_MATRIX_PATH}")
print(f"  {TEST_RESULTS_PATH}")
print(f"  {CLASSIFICATION_REPORT_PATH}")
