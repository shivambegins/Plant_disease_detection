import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import numpy as np

# -----------------------------
# CONFIG
# -----------------------------
DATASET_PATH = r"C:\Users\itssh\Desktop\NEW_PROJECT\combined_dataset"
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 4   # fine-tuning: thode hi epochs, but more useful

print("TensorFlow version:", tf.__version__)

# -----------------------------
# DATA GENERATORS (same as before, but a bit milder aug)
# -----------------------------
datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2,
    rotation_range=15,
    zoom_range=0.15,
    width_shift_range=0.05,
    height_shift_range=0.05,
    horizontal_flip=True,
)

train_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True,
)

val_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False,
)

num_classes = train_data.num_classes
print("Number of classes:", num_classes)

# -----------------------------
# LOAD PHASE-1 MODEL
# -----------------------------
print("\nLoading base model from efficientnet_model.keras ...")
model = tf.keras.models.load_model("efficientnet_model.keras")
model.summary()

# -----------------------------
# UNFREEZE UPPER PART OF EFFICIENTNET
# -----------------------------
print("\nSetting trainable layers for fine-tuning ...")

for layer in model.layers:
    # Unfreeze higher-level EfficientNet blocks + top layers
    if layer.name.startswith(("block5", "block6", "block7", "top")) \
       or layer.name in ["global_average_pooling2d", "dropout", "dense"]:
        layer.trainable = True
    else:
        layer.trainable = False

# Check how many layers are now trainable
trainable_count = np.sum([int(layer.trainable) for layer in model.layers])
print(f"Trainable layers after unfreezing: {trainable_count}/{len(model.layers)}")

# -----------------------------
# RE-COMPILE WITH SMALL LR
# -----------------------------
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

# -----------------------------
# CALLBACKS
# -----------------------------
checkpoint = ModelCheckpoint(
    "efficientnet_finetuned.keras",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1,
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True,
    verbose=1,
)

# -----------------------------
# FINE-TUNE
# -----------------------------
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=[checkpoint, early_stop],
)

print("\nFine-tuning completed. Best model saved as efficientnet_finetuned.keras")
