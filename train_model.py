import json
import shutil
from pathlib import Path

import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data" / "PlantVillage"
NESTED_DATA_ROOT = DATA_ROOT / "PlantVillage"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "crop_disease_model.keras"
CLASSES_PATH = MODEL_DIR / "class_names.json"

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 123
EPOCHS = 8
VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


def is_valid_image(path: Path) -> bool:
    if path.suffix.lower() not in VALID_IMAGE_EXTENSIONS or not path.is_file():
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def prepare_clean_dataset(source_dir: Path) -> Path:
    clean_dir = source_dir.parent / f"{source_dir.name}_clean"
    if clean_dir.exists():
        return clean_dir

    clean_dir.mkdir(parents=True, exist_ok=True)
    for class_dir in source_dir.iterdir():
        if not class_dir.is_dir():
            continue
        target_dir = clean_dir / class_dir.name
        target_dir.mkdir(parents=True, exist_ok=True)
        for image_path in class_dir.iterdir():
            if image_path.is_file() and is_valid_image(image_path):
                shutil.copy2(image_path, target_dir / image_path.name)

    if not any(child.is_dir() and any(grandchild.is_file() for grandchild in child.iterdir()) for child in clean_dir.iterdir()):
        return source_dir
    return clean_dir


def resolve_data_dir():
    candidate_dirs = [NESTED_DATA_ROOT, DATA_ROOT]
    for candidate in candidate_dirs:
        if not candidate.exists():
            continue
        class_dirs = [child for child in candidate.iterdir() if child.is_dir()]
        if any(
            any(file.suffix.lower() in VALID_IMAGE_EXTENSIONS for file in child.iterdir())
            for child in class_dirs
        ):
            return candidate
    raise FileNotFoundError(
        f"Dataset folder not found: {DATA_ROOT}\n"
        "Read README.md and place the class folders inside data/PlantVillage/."
    )


def main():
    DATA_DIR = prepare_clean_dataset(resolve_data_dir())

    print(f"Using dataset directory: {DATA_DIR}")
    print("Loading images. The first run may take some time...")
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
    )

    class_names = train_ds.class_names
    print(f"Found {len(class_names)} classes:")
    print("\n".join(class_names))

    # Save the exact class order so the app interprets predictions correctly.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(CLASSES_PATH, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=autotune)
    val_ds = val_ds.prefetch(buffer_size=autotune)

    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.10),
    ], name="data_augmentation")

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=IMG_SIZE + (3,), name="leaf_image")
    x = data_augmentation(inputs)
    # Input pixels are 0..255; this layer performs MobileNetV2 preprocessing.
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_PATH, monitor="val_accuracy", save_best_only=True
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        ),
    ]

    print("Training started. CPU training may take a while.")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    # Save final model as well (checkpoint is the best validation model).
    model.save(MODEL_PATH)
    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Class names saved to: {CLASSES_PATH}")
    print(f"Final training accuracy: {history.history['accuracy'][-1]:.3f}")
    print(f"Final validation accuracy: {history.history['val_accuracy'][-1]:.3f}")
    print("Note: validation accuracy is not the same as real-world field accuracy.")

if __name__ == "__main__":
    main()