# Dataset Directory (`data/raw/`)

Place labeled crop leaf image folders inside `data/raw/` before running training.

## Expected Directory Structure

```text
data/raw/
├── Tomato___healthy/
├── Tomato___Early_blight/
├── Tomato___Late_blight/
├── Potato___healthy/
├── Potato___Early_blight/
├── Potato___Late_blight/
├── Wheat___healthy/
├── Wheat___Leaf_rust/
├── Cotton___healthy/
└── Cotton___Bacterial_blight/
```

## Sources
1. **PlantVillage Dataset** (Tomato, Potato, and other crops):
   - Available from Kaggle (`PlantVillage Dataset`) or TensorFlow Datasets (`plant_village`).
2. **Wheat & Cotton Leaf Disease Datasets**:
   - Download public Wheat Rust / Cotton Leaf Disease datasets (Kaggle/Mendeley) and rename class folders to `Wheat___<Disease>` and `Cotton___<Disease>`.
