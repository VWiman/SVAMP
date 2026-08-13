import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from config import (
    SEED,
    IMAGE_SIZE,
    VALID_EXTENSIONS,
    EDA_BEFORE_DIR,
    EDA_AFTER_DIR,
    SOURCE_DATASET_SPLITS,
    CLEANED_DATASET_SPLITS,
    CLASS_NAMES,
    EXAMPLES_PER_CLASS,
)


# ============================================================
# Hjälpfunktioner
# ============================================================

def find_images(directory):
    image_paths = []

    for root, _, files in os.walk(directory):
        for filename in files:
            if filename.lower().endswith(VALID_EXTENSIONS):
                image_paths.append(os.path.join(root, filename))

    return sorted(image_paths)


def load_image(image_path):
    image = tf.io.read_file(image_path)
    image = tf.io.decode_image(
        image, channels=3, expand_animations=False
    )
    image = tf.image.resize_with_pad(
        image, IMAGE_SIZE[0], IMAGE_SIZE[1]
    )

    return image.numpy()


def calculate_pixel_mean(image_paths):
    pixel_sum = np.zeros((*IMAGE_SIZE, 3), dtype=np.float64)

    for image_path in image_paths:
        pixel_sum += load_image(image_path)

    return pixel_sum / len(image_paths)


def collect_dataset_images(dataset_splits):
    images_by_split = {
        split_name: {
            class_name: find_images(
                os.path.join(split_dir, class_name)
            )
            for class_name in CLASS_NAMES
        }
        for split_name, split_dir in dataset_splits.items()
    }

    for split_name, class_images in images_by_split.items():
        for class_name, image_paths in class_images.items():
            if not image_paths:
                raise ValueError(
                    f"Klass '{class_name}' i {split_name.lower()} "
                    f"innehåller inga bilder."
                )

    return images_by_split


# ============================================================
# Generera EDA
# ============================================================

def generate_eda(dataset_splits, output_dir, stage_label):
    os.makedirs(output_dir, exist_ok=True)

    example_images_path = os.path.join(
        output_dir, "example_images.png"
    )
    dataset_statistics_path = os.path.join(
        output_dir, "dataset_statistics.png"
    )
    pixel_means_path = os.path.join(
        output_dir, "class_pixel_means.png"
    )

    print(f"\nLäser dataset: {stage_label.lower()}...")

    images_by_split = collect_dataset_images(dataset_splits)

    # ========================================================
    # Exempelbilder från träningsdatasetet
    # ========================================================

    random_generator = np.random.default_rng(SEED)
    figure, axes = plt.subplots(
        len(CLASS_NAMES),
        EXAMPLES_PER_CLASS,
        figsize=(15, 6),
    )

    for class_index, class_name in enumerate(CLASS_NAMES):
        image_paths = images_by_split["Träning"][class_name]

        if len(image_paths) < EXAMPLES_PER_CLASS:
            raise ValueError(
                f"Klass '{class_name}' innehåller färre än "
                f"{EXAMPLES_PER_CLASS} träningsbilder."
            )

        example_paths = random_generator.choice(
            image_paths,
            size=EXAMPLES_PER_CLASS,
            replace=False,
        )

        for image_index, image_path in enumerate(example_paths):
            axes[class_index, image_index].imshow(
                load_image(image_path).astype(np.uint8)
            )
            axes[class_index, image_index].set_title(class_name)
            axes[class_index, image_index].axis("off")

    figure.suptitle(
        f"Exempelbilder från träningsdatasetet\n{stage_label}",
        fontsize=16,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.92))
    plt.savefig(example_images_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nExempelbilder sparade:\n" f"{example_images_path}")

    # ========================================================
    # Statistik för datasetet
    # ========================================================

    split_names = list(dataset_splits)
    split_positions = np.arange(len(split_names))
    bar_width = 0.35

    plt.figure(figsize=(10, 6))

    for class_index, class_name in enumerate(CLASS_NAMES):
        class_counts = [
            len(images_by_split[split_name][class_name])
            for split_name in split_names
        ]
        bar_positions = split_positions + (
            class_index - (len(CLASS_NAMES) - 1) / 2
        ) * bar_width
        bars = plt.bar(
            bar_positions,
            class_counts,
            width=bar_width,
            label=class_name,
        )
        plt.bar_label(bars, padding=3)

    plt.title(f"Klassfördelning i datasetet\n{stage_label}")
    plt.xlabel("Dataset")
    plt.ylabel("Antal bilder")
    plt.xticks(split_positions, split_names)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        dataset_statistics_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    print(
        f"\nDatasetstatistik sparad:\n"
        f"{dataset_statistics_path}"
    )

    # ========================================================
    # Pixelmedelvärde per klass
    # ========================================================

    figure, axes = plt.subplots(
        1, len(CLASS_NAMES), figsize=(10, 5)
    )

    for class_index, class_name in enumerate(CLASS_NAMES):
        mean_image = calculate_pixel_mean(
            images_by_split["Träning"][class_name]
        )

        axes[class_index].imshow(mean_image.astype(np.uint8))
        axes[class_index].set_title(class_name)
        axes[class_index].axis("off")

    figure.suptitle(
        f"Pixelmedelvärde per klass\n{stage_label}",
        fontsize=16,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.9))
    plt.savefig(pixel_means_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nPixelmedelvärden sparade:\n" f"{pixel_means_path}")

    # ========================================================
    # Sammanfattning
    # ========================================================

    print("\n========================================")
    print(f"EDA KLAR: {stage_label.upper()}")
    print("========================================")

    print(f"  {example_images_path}")
    print(f"  {dataset_statistics_path}")
    print(f"  {pixel_means_path}")

    return {
        "example_images": example_images_path,
        "dataset_statistics": dataset_statistics_path,
        "pixel_means": pixel_means_path,
    }


# ============================================================
# Fristående körning
# ============================================================

if __name__ == "__main__":
    generate_eda(
        SOURCE_DATASET_SPLITS,
        EDA_BEFORE_DIR,
        "Före datarensning",
    )

    cleaned_dataset_exists = all(
        os.path.isdir(split_dir)
        for split_dir in CLEANED_DATASET_SPLITS.values()
    )

    if cleaned_dataset_exists:
        generate_eda(
            CLEANED_DATASET_SPLITS,
            EDA_AFTER_DIR,
            "Efter datarensning",
        )
    else:
        print(
            "\nEDA efter datarensning hoppades över eftersom "
            "dataset_cleaned saknas."
        )
