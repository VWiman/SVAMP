import hashlib
import os
import random
import shutil
import tempfile

from config import (
    SEED,
    SOURCE_DATASET_DIR,
    CLEANED_DATASET_DIR,
    DATASET_SPLIT_NAMES,
    VALID_EXTENSIONS,
    CLASS_NAMES,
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


def calculate_file_hash(file_path):
    file_hash = hashlib.sha256()

    with open(file_path, "rb") as file:
        for file_chunk in iter(lambda: file.read(1024 * 1024), b""):
            file_hash.update(file_chunk)

    return file_hash.hexdigest()


def collect_image_groups(dataset_dir):
    image_groups = {}

    for split_name in DATASET_SPLIT_NAMES:
        for class_name in CLASS_NAMES:
            class_directory = os.path.join(
                dataset_dir, split_name, class_name
            )

            if not os.path.isdir(class_directory):
                raise FileNotFoundError(
                    f"Datasetmappen saknas: {class_directory}"
                )

            for image_path in find_images(class_directory):
                image_hash = calculate_file_hash(image_path)
                image_groups.setdefault(image_hash, []).append(
                    {
                        "path": image_path,
                        "class_name": class_name,
                    }
                )

    return image_groups


def split_unique_images(unique_images_by_class):
    random_generator = random.Random(SEED)
    split_images = {
        split_name: {class_name: [] for class_name in CLASS_NAMES}
        for split_name in DATASET_SPLIT_NAMES
    }

    for class_name in CLASS_NAMES:
        class_images = sorted(
            unique_images_by_class[class_name],
            key=lambda image: image["path"],
        )
        random_generator.shuffle(class_images)

        validation_count = int(len(class_images) * 0.1 + 0.5)
        test_count = int(len(class_images) * 0.1 + 0.5)
        train_count = len(class_images) - validation_count - test_count

        train_end = train_count
        validation_end = train_end + validation_count

        split_images["train"][class_name] = class_images[:train_end]
        split_images["val"][class_name] = class_images[
            train_end:validation_end
        ]
        split_images["test"][class_name] = class_images[validation_end:]

    return split_images


def copy_cleaned_dataset(split_images, target_dir):
    for split_name in DATASET_SPLIT_NAMES:
        for class_name in CLASS_NAMES:
            class_directory = os.path.join(
                target_dir, split_name, class_name
            )
            os.makedirs(class_directory, exist_ok=True)

            for image in split_images[split_name][class_name]:
                destination_path = os.path.join(
                    class_directory,
                    os.path.basename(image["path"]),
                )

                if os.path.exists(destination_path):
                    raise ValueError(
                        f"Filnamnskollision i det rensade datasetet: "
                        f"{destination_path}"
                    )

                shutil.copy2(image["path"], destination_path)


def validate_cleaned_dataset(target_dir, split_images):
    expected_counts = {
        (split_name, class_name): len(
            split_images[split_name][class_name]
        )
        for split_name in DATASET_SPLIT_NAMES
        for class_name in CLASS_NAMES
    }
    found_hashes = set()

    for split_name in DATASET_SPLIT_NAMES:
        for class_name in CLASS_NAMES:
            class_directory = os.path.join(
                target_dir, split_name, class_name
            )
            image_paths = find_images(class_directory)
            expected_count = expected_counts[(split_name, class_name)]

            if len(image_paths) != expected_count:
                raise ValueError(
                    f"Fel antal bilder i {class_directory}: "
                    f"{len(image_paths)} i stället för {expected_count}."
                )

            if not image_paths:
                raise ValueError(
                    f"Datasetmappen innehåller inga bilder: "
                    f"{class_directory}"
                )

            for image_path in image_paths:
                image_hash = calculate_file_hash(image_path)

                if image_hash in found_hashes:
                    raise ValueError(
                        "Det rensade datasetet innehåller fortfarande "
                        "dubletter."
                    )

                found_hashes.add(image_hash)

    expected_total = sum(expected_counts.values())

    if len(found_hashes) != expected_total:
        raise ValueError(
            "Antalet unika bilder i det rensade datasetet "
            "matchar inte det förväntade antalet."
        )

    return expected_counts


def replace_cleaned_dataset(temporary_dir, target_dir):
    target_path = os.path.abspath(target_dir)
    backup_path = f"{target_path}_backup"

    if os.path.exists(backup_path):
        shutil.rmtree(backup_path)

    if os.path.exists(target_path):
        os.replace(target_path, backup_path)

    try:
        os.replace(temporary_dir, target_path)
    except Exception:
        if os.path.exists(backup_path):
            os.replace(backup_path, target_path)
        raise
    else:
        if os.path.exists(backup_path):
            shutil.rmtree(backup_path)


# ============================================================
# Skapa ett globalt deduplicerat dataset
# ============================================================

def prepare_clean_dataset(
    source_dir=SOURCE_DATASET_DIR,
    target_dir=CLEANED_DATASET_DIR,
):
    if os.path.abspath(source_dir) == os.path.abspath(target_dir):
        raise ValueError(
            "Originaldatasetet och det rensade datasetet "
            "måste ha olika sökvägar."
        )

    print(
        "\n========================================\n"
        "DATARENSNING\n"
        "========================================"
    )
    print("\nSöker efter identiska bilder...")

    image_groups = collect_image_groups(source_dir)
    total_images = sum(len(group) for group in image_groups.values())
    duplicate_files = total_images - len(image_groups)

    conflicting_groups = {
        image_hash: group
        for image_hash, group in image_groups.items()
        if len({image["class_name"] for image in group}) > 1
    }

    unique_images_by_class = {
        class_name: [] for class_name in CLASS_NAMES
    }

    for image_hash, group in sorted(image_groups.items()):
        if image_hash in conflicting_groups:
            continue

        representative = min(group, key=lambda image: image["path"])
        unique_images_by_class[representative["class_name"]].append(
            representative
        )

    split_images = split_unique_images(unique_images_by_class)
    target_parent = os.path.dirname(os.path.abspath(target_dir))
    temporary_dir = tempfile.mkdtemp(
        prefix=".dataset_cleaned_",
        dir=target_parent,
    )

    try:
        copy_cleaned_dataset(split_images, temporary_dir)
        final_counts = validate_cleaned_dataset(
            temporary_dir, split_images
        )
        replace_cleaned_dataset(temporary_dir, target_dir)
        temporary_dir = None
    finally:
        if temporary_dir and os.path.exists(temporary_dir):
            shutil.rmtree(temporary_dir)

    conflicting_files = sum(
        len(group) for group in conflicting_groups.values()
    )
    cleaned_total = sum(final_counts.values())

    print(
        f"\nDatarensning\n"
        f"------------\n"
        f"Bilder före rensning:       {total_images}\n"
        f"Extra dubblettfiler:         {duplicate_files}\n"
        f"Etikettkonflikter:           {len(conflicting_groups)}\n"
        f"Filer i etikettkonflikter:   {conflicting_files}\n"
        f"Bilder efter rensning:       {cleaned_total}"
    )

    print("\nNy klassfördelning:")

    for split_name in DATASET_SPLIT_NAMES:
        split_total = sum(
            final_counts[(split_name, class_name)]
            for class_name in CLASS_NAMES
        )
        print(f"  {split_name}: {split_total}")

        for class_name in CLASS_NAMES:
            print(
                f"    {class_name}: "
                f"{final_counts[(split_name, class_name)]}"
            )

    print(f"\nRensat dataset sparat:\n" f"{target_dir}")

    return final_counts


if __name__ == "__main__":
    prepare_clean_dataset()
