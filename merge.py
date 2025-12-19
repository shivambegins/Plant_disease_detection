import os
import shutil

SOURCE = "cleaned_dataset"            # Your cleaned dataset folder
TARGET = "merged_dataset_30"          # New merged dataset
os.makedirs(TARGET, exist_ok=True)

# -----------------------------
# MASTER MERGE MAPPING
# -----------------------------
MERGE_MAP = {
    # APPLE
    "Apple_scab": [
        "Apple_Scab_Leaf", "Apple___Apple_scab"
    ],
    "Apple_black_rot": [
        "Apple___Black_rot", "grape_leaf_black_rot"  # rare grape misc moved to rot
    ],
    "Apple_rust": [
        "Apple___Cedar_apple_rust", "Apple_rust_leaf"
    ],
    "Apple_healthy": [
        "Apple___healthy", "Apple_leaf"
    ],
    "Apple_misc": [
        "Apple_leaf", "Apple_rust_leaf"
    ],

    # CORN
    "Corn_gray_leaf_spot": [
        "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
        "Corn_Gray_leaf_spot"
    ],
    "Corn_common_rust": [
        "Corn_(maize)___Common_rust_", "Corn_rust_leaf"
    ],
    "Corn_leaf_blight": [
        "Corn_(maize)___Northern_Leaf_Blight", "Corn_leaf_blight"
    ],
    "Corn_healthy": [
        "Corn_(maize)___healthy"
    ],

    # GRAPE
    "Grape_black_rot": [
        "Grape___Black_rot"
    ],
    "Grape_esca": [
        "Grape___Esca_(Black_Measles)"
    ],
    "Grape_leaf_blight": [
        "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "grape_leaf"
    ],
    "Grape_healthy": [
        "Grape___healthy"
    ],

    # ORANGE
    "Orange_greening": [
        "Orange___Haunglongbing_(Citrus_greening)"
    ],

    # PEACH
    "Peach_bacterial_spot": [
        "Peach___Bacterial_spot"
    ],
    "Peach_healthy": [
        "Peach___healthy"
    ],
    "Peach_leaf": [
        "Peach_leaf"
    ],

    # PEPPER
    "Pepper_bacterial_spot": [
        "Pepper,_bell___Bacterial_spot", "Bell_pepper_leaf_spot"
    ],
    "Pepper_healthy": [
        "Pepper,_bell___healthy"
    ],
    "Pepper_leaf": [
        "Bell_pepper_leaf"
    ],

    # POTATO
    "Potato_early_blight": [
        "Potato___Early_blight", "Potato_leaf_early_blight"
    ],
    "Potato_late_blight": [
        "Potato___Late_blight", "Potato_leaf_late_blight"
    ],
    "Potato_healthy": [
        "Potato___healthy"
    ],
    "Potato_leaf": [
        "Potato_leaf_early_blight", "Potato_leaf_late_blight"
    ],

    # STRAWBERRY
    "Strawberry_leaf_scorch": [
        "Strawberry___Leaf_scorch"
    ],
    "Strawberry_healthy": [
        "Strawberry___healthy"
    ],
    "Strawberry_leaf": [
        "Strawberry_leaf"
    ],

    # TOMATO
    "Tomato_bacterial_spot": [
        "Tomato___Bacterial_spot", "Tomato_leaf_bacterial_spot"
    ],
    "Tomato_early_blight": [
        "Tomato___Early_blight", "Tomato_Early_blight_leaf"
    ],
    "Tomato_late_blight": [
        "Tomato_leaf_late_blight"
    ],
    "Tomato_mosaic_virus": [
        "Tomato___Tomato_mosaic_virus", "Tomato_leaf_mosaic_virus"
    ],
    "Tomato_yellow_leaf_curl": [
        "Tomato_leaf_yellow_virus"
    ],
    "Tomato_healthy": [
        "Tomato___healthy", "Tomato_leaf"
    ],

    # OTHER
    "Soybean_healthy": [
        "Soybean___healthy", "Soyabean_leaf"
    ],
    "Raspberry_healthy": [
        "Raspberry___healthy", "Raspberry_leaf"
    ]
}

print("\n📌 Starting MERGE PROCESS...\n")

# -----------------------------
# COPY IMAGES TO MERGED FOLDERS
# -----------------------------
for merged_name, original_list in MERGE_MAP.items():

    merged_path = os.path.join(TARGET, merged_name)
    os.makedirs(merged_path, exist_ok=True)

    for orig_class in original_list:
        source_path = os.path.join(SOURCE, orig_class)

        if not os.path.exists(source_path):
            print(f"⚠ Missing: {orig_class}")
            continue

        for img in os.listdir(source_path):
            src = os.path.join(source_path, img)
            dst = os.path.join(merged_path, img)
            shutil.copy(src, dst)

    print(f"✔ {merged_name} merged successfully.")

print("\n🎉 MERGE COMPLETED!")
print(f"Final dataset saved at: {TARGET}")
