import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score, roc_curve

from config import (
    IMAGE_SIZE,
    BATCH_SIZE,
    TEST_DIR,
    RESULTS_DIR,
    MODEL_PATH,
    ROC_CURVE_PATH,
    MISCLASSIFIED_IMAGES_PATH,
    ADVANCED_RESULTS_PATH,
    CLASS_NAMES,
    PREDICTION_THRESHOLD,
)


# Skapa output-mappen om den inte redan finns
os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# Hjälpfunktion för att läsa bilder
# ============================================================

def load_image(image_path):
    image = tf.io.read_file(image_path)
    image = tf.io.decode_image(
        image, channels=3, expand_animations=False
    )
    image = tf.image.resize_with_pad(
        image, IMAGE_SIZE[0], IMAGE_SIZE[1]
    )

    return image.numpy()


# ============================================================
# Läs in testdatasetet
# ============================================================

print("\nLaddar testdataset...")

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

test_image_paths = np.asarray(test_dataset.file_paths)
true_classes = np.concatenate(
    [labels.numpy().ravel() for _, labels in test_dataset]
).astype(int)


# ============================================================
# Ladda modellen och skapa prediktioner
# ============================================================

print("\nLaddar modellen...")

# compile=False räcker för inferens och undviker onödig kompilering.
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

print("Modellen laddad.")
print("\nSkapar prediktioner...")

prediction_scores = model.predict(
    test_dataset, verbose=0
).ravel()
predicted_classes = (
    prediction_scores >= PREDICTION_THRESHOLD
).astype(int)

if not (
    len(test_image_paths)
    == len(true_classes)
    == len(predicted_classes)
):
    raise ValueError(
        "Antalet bildsökvägar, verkliga klasser och "
        "prediktioner matchar inte."
    )


# ============================================================
# ROC-kurva och AUC
# ============================================================

if len(np.unique(true_classes)) < 2:
    raise ValueError(
        "ROC och AUC kräver att testdatasetet innehåller båda klasserna."
    )

auc_score = roc_auc_score(true_classes, prediction_scores)
false_positive_rate, true_positive_rate, _ = roc_curve(
    true_classes, prediction_scores
)

plt.figure(figsize=(7, 7))
plt.plot(
    false_positive_rate,
    true_positive_rate,
    linewidth=2,
    label=f"ROC-kurva (AUC = {auc_score:.4f})",
)
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Slumpmässig klassificering",
)
plt.title("ROC-kurva för testdatasetet")
plt.xlabel("Andel falskt positiva (FPR)")
plt.ylabel("Andel sant positiva (TPR)")
plt.xlim(0, 1)
plt.ylim(0, 1.01)
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(ROC_CURVE_PATH, dpi=300, bbox_inches="tight")
plt.close()

print(f"\nROC-kurva sparad:\n" f"{ROC_CURVE_PATH}")


# ============================================================
# Missklassificerade testbilder
# ============================================================

misclassified_indices = np.flatnonzero(
    true_classes != predicted_classes
)
misclassified_by_class = {
    class_index: misclassified_indices[
        true_classes[misclassified_indices] == class_index
    ]
    for class_index in range(len(CLASS_NAMES))
}

max_images_in_class = max(
    max(len(indices), 1)
    for indices in misclassified_by_class.values()
)
figure_width = max(10, max_images_in_class * 2.4)

figure, axes = plt.subplots(
    len(CLASS_NAMES),
    max_images_in_class,
    figsize=(figure_width, 6),
    squeeze=False,
)

for class_index, class_name in enumerate(CLASS_NAMES):
    class_indices = misclassified_by_class[class_index]

    for axis in axes[class_index]:
        axis.axis("off")

    if len(class_indices) == 0:
        axes[class_index, 0].text(
            0.5,
            0.5,
            "Inga missklassificeringar",
            ha="center",
            va="center",
        )

    for image_index, prediction_index in enumerate(class_indices):
        image_path = test_image_paths[prediction_index]
        predicted_class = predicted_classes[prediction_index]
        prediction_score = prediction_scores[prediction_index]

        axes[class_index, image_index].imshow(
            load_image(image_path).astype(np.uint8)
        )
        axes[class_index, image_index].set_title(
            f"Prediktion: {CLASS_NAMES[predicted_class]}\n"
            f"Poisonous: {prediction_score:.3f}",
            fontsize=9,
        )

    row_position = 1 - (
        class_index + 0.5
    ) / len(CLASS_NAMES)
    figure.text(
        0.015,
        row_position,
        f"Verklig klass:\n{class_name}",
        ha="left",
        va="center",
        fontsize=11,
    )

figure.suptitle("Missklassificerade testbilder", fontsize=16)
plt.tight_layout(rect=(0.08, 0, 1, 0.94))
plt.savefig(
    MISCLASSIFIED_IMAGES_PATH,
    dpi=300,
    bbox_inches="tight",
)
plt.close()

print(
    f"\nMissklassificerade bilder sparade:\n"
    f"{MISCLASSIFIED_IMAGES_PATH}"
)


# ============================================================
# Spara avancerade testresultat
# ============================================================

edible_as_poisonous = len(misclassified_by_class[0])
poisonous_as_edible = len(misclassified_by_class[1])

with open(ADVANCED_RESULTS_PATH, "w", encoding="utf-8") as file:
    file.write(
        "AVANCERADE TESTRESULTAT\n"
        "=======================\n\n"
        f"ROC AUC: {auc_score:.4f}\n\n"
        f"Missklassificerade bilder: {len(misclassified_indices)}\n"
        f"Edible som predicted poisonous: {edible_as_poisonous}\n"
        f"Poisonous som predicted edible: {poisonous_as_edible}\n"
    )

print(f"\nAvancerade resultat sparade:\n" f"{ADVANCED_RESULTS_PATH}")


# ============================================================
# Sammanfattning
# ============================================================

print("\n========================================")
print("AVANCERADE RESULTAT KLARA")
print("========================================")

print(f"\nROC AUC: {auc_score:.4f}")
print(f"Missklassificerade bilder: {len(misclassified_indices)}")

print("\nResultat:")
print(f"  {ROC_CURVE_PATH}")
print(f"  {MISCLASSIFIED_IMAGES_PATH}")
print(f"  {ADVANCED_RESULTS_PATH}")
