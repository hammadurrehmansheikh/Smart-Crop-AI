# Smart Crop AI – Crop Disease & Pest Detection System

**Intelligent Crop Health Monitoring & Disease Detection**

Smart Crop AI is an end-to-end Artificial Intelligence web application built with Python, TensorFlow/Keras (MobileNetV2 transfer learning & Custom CNN), OpenCV, SQLAlchemy, Plotly, and Streamlit. It empowers farmers and agronomists to analyze crop leaf photographs, inspect disease diagnostics with confidence scores, and access practical organic and chemical treatment recommendations in both **English** and **Urdu (اردو with RTL support)**.

---

## 1. Problem Statement

Crop diseases and pest infestations cause severe yield losses for small- and medium-scale farmers every growing season. Many farmers lack rapid access to plant pathologists or laboratory testing and often rely on guesswork when applying pesticides—leading to crop damage, wasted input costs, and environmental harm. Furthermore, agricultural advisory tools rarely provide localized Urdu explanations alongside modern visual diagnostics.

## 2. Project Objectives

1. **Automated Leaf Disease Detection:** Build a deep learning image classification pipeline using MobileNetV2 transfer learning and custom CNNs to identify crop leaf diseases from uploaded JPG/PNG images.
2. **Transparent & Honest AI Behavior:** Never fabricate predictions or hardcode accuracy metrics; clearly report when the model is untrained and compute real evaluation metrics from held-out test data.
3. **Bilingual Accessibility (English & Urdu):** Deliver the entire interface, disease knowledge base, prevention steps, and treatment guidance in both English and readable Urdu with right-to-left (RTL) layout support.
4. **Structured Data & Persistence:** Store farmer profiles, disease knowledge entries, and scan logs using SQLAlchemy ORM on SQLite with seamless upgradeability to MySQL.
5. **Extensible Multi-Crop & IoT Architecture:** Support Tomato, Potato, Wheat, and Cotton initially while allowing new crops and optional Arduino IoT sensors (Soil Moisture, HC-SR04 Ultrasonic) to be integrated cleanly.

---

## 3. Key Features

- **Home Dashboard:** Real-time KPIs (total scans, healthy vs. infected counts, healthy rate), interactive Plotly analytics (donut chart, top diseases bar chart, crop breakdown, daily scan timeline), and recent scan logs.
- **AI Disease Detection:** Upload `.jpg`, `.jpeg`, or `.png` leaf photos with strict validation, view predicted crop, disease, confidence %, health status badge, top-3 predictions, and bilingual treatment recommendations. Includes a one-click **Clear / New Scan** reset.
- **Supported Crops:** Registry-driven support for **Tomato**, **Potato**, **Wheat**, and **Cotton** with clear extensibility instructions.
- **Disease Information Center:** Searchable, filterable bilingual knowledge base covering symptoms, causes, prevention, organic treatment, chemical treatment guidance, and mandatory agricultural safety notices.
- **Scan History:** Persistent scan logs with Scan ID, stored image preview, crop, predicted disease, confidence, timestamp, privacy-masked farmer details, and record deletion.
- **Farmer Profile:** Validated registration and profile management (name, phone/email contact, region, preferred language), privacy-masked shared views, and per-farmer activity summaries.
- **Settings & Diagnostics:** Language toggle (English / Urdu), AI model readiness inspection, database connectivity/row counts, and optional Arduino IoT bridge status.

---

## 4. Technologies Used

| Layer | Technology |
| :--- | :--- |
| Programming Language | Python |
| Deep Learning | TensorFlow / Keras (MobileNetV2 Transfer Learning & Custom CNN) |
| Computer Vision | OpenCV, Pillow, NumPy |
| Preprocessing Persistence | Joblib (for class mappings & preprocessing config; neural network saved as `.keras`) |
| Web Frontend | Streamlit with custom agricultural CSS & Urdu RTL styling |
| Data Visualization | Plotly, Matplotlib |
| Backend & ORM | Modular Python + SQLAlchemy ORM |
| Database | SQLite (default) / MySQL-ready via environment variables |
| Testing | Pytest |
| Optional Hardware | Arduino Serial Bridge (`pyserial`) for Soil Moisture & HC-SR04 sensors |

---

## 5. System Architecture

```text
Smart_Crop_AI/
├── app.py                     # Main Streamlit entry point & sidebar navigation
├── config.py                  # Central paths, DB URL resolver, crop registry
├── requirements.txt           # Python dependencies
├── .streamlit/config.toml     # Custom theme & sidebar configuration
├── assets/
│   └── style.css              # Green/white theme & Urdu RTL typography
├── database/
│   ├── models.py              # SQLAlchemy ORM tables: farmers, diseases, scan_logs
│   ├── db.py                  # Engine, session transactions, CRUD & analytics
│   └── seed.py                # Bilingual English/Urdu disease knowledge base
├── ai/
│   ├── preprocessing.py       # Validation, OpenCV resize, normalization, 80/10/10 split
│   ├── train.py               # MobileNetV2 & Custom CNN training + .keras saving
│   ├── evaluate.py            # Test accuracy, confusion matrix, classification report
│   └── predict.py             # Lazy-loading inference & top-3 predictions
├── pages/
│   ├── dashboard.py           # Home Dashboard
│   ├── detection.py           # AI Disease Detection
│   ├── supported_crops.py     # Supported Crops
│   ├── disease_center.py      # Disease Information Center
│   ├── history.py             # Scan History
│   ├── farmer_profile.py      # Farmer Profile
│   └── settings.py            # Settings & Diagnostics
├── iot/
│   └── arduino_sensors.py     # Optional Soil Moisture & HC-SR04 sensor parser
├── utils/
│   ├── helpers.py             # Safe file storage, label parsing, formatting
│   ├── translations.py        # English / Urdu UI dictionary
│   ├── ui_components.py       # Reusable KPI cards, banners, safety notices
│   └── validators.py          # Image integrity checks, input validation, contact masking
├── data/                      # Dataset instructions & raw class folders
├── models/                    # Trained .keras models & joblib preprocessing artifacts
├── uploads/                   # Validated uploaded leaf images
├── reports/                   # Training curves, confusion matrix & classification reports
└── tests/                     # Automated pytest suite
```

---

## 6. Installation & Running on Windows Using VS Code

### Prerequisites
- Windows 10/11
- Python 3.10 – 3.14
- Visual Studio Code (with the **Python** extension installed)

### Step-by-Step Setup in VS Code
1. **Open the Project Folder:**
   - Launch VS Code -> `File` -> `Open Folder...` -> select `Smart_Crop_AI`.
2. **Open Integrated Terminal:**
   - Press ``Ctrl + ` `` (or `Terminal` -> `New Terminal` -> PowerShell).
3. **Create & Activate a Virtual Environment (Recommended):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.)*
4. **Install Dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
5. **Run Automated Tests:**
   ```powershell
   pytest -v
   ```
6. **Launch the Web Application:**
   ```powershell
   streamlit run app.py
   ```
   Your browser will open automatically at `http://localhost:8501`.

> **Note:** The dashboard, disease knowledge center, farmer profiles, scan history, settings, and bilingual English/Urdu interface all work immediately even before a trained AI model is installed. The AI Disease Detection page clearly displays the training status until a `.keras` model is trained.

---

## 7. Dataset Setup

Smart Crop AI uses the **PlantVillage dataset** as its primary source for Tomato and Potato classes, alongside compatible folder-structured datasets for Wheat and Cotton leaf diseases.

1. Download the **PlantVillage** dataset (e.g., from Kaggle or TensorFlow Datasets).
2. *(Optional)* Download public **Wheat Leaf Disease / Rust** and **Cotton Leaf Disease** datasets and name their class folders consistently.
3. Place the class directories inside `Smart_Crop_AI/data/raw/`:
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

---

## 8. Model Training & Evaluation

Run commands from inside the `Smart_Crop_AI` directory:

### Train with MobileNetV2 Transfer Learning (Recommended)
```powershell
python -m ai.train --data-dir data/raw --arch mobilenetv2 --epochs 15 --fine-tune-epochs 5
```

### Or Train with Custom CNN Architecture
```powershell
python -m ai.train --data-dir data/raw --arch cnn --epochs 20
```

Training automatically performs:
- 80% training / 10% validation / 10% testing stratified split
- Image resizing (`224x224`), normalization, and training-only data augmentation
- Saving the best model in native Keras format (`models/smart_crop_mobilenetv2.keras`)
- Saving compatible preprocessing artifacts (`models/preprocessing_artifacts.joblib`)
- Saving training accuracy/loss curves (`reports/training_history.png`)

### Evaluate on Held-Out Test Split
```powershell
python -m ai.evaluate --data-dir data/raw
```
Outputs verified test accuracy, `reports/confusion_matrix.png`, and `reports/classification_report.txt`.

---

## 9. Upgrading from SQLite to MySQL (Optional)

By default, the app uses local SQLite (`smart_crop_ai.db`). To switch to MySQL without changing application code:
1. Install `pymysql` (`pip install pymysql`).
2. Set environment variables before launching Streamlit:
   ```powershell
   $env:SMART_CROP_MYSQL_HOST="localhost"
   $env:SMART_CROP_MYSQL_PORT="3306"
   $env:SMART_CROP_MYSQL_USER="your_user"
   $env:SMART_CROP_MYSQL_PASSWORD="your_password"
   $env:SMART_CROP_MYSQL_DATABASE="smart_crop_ai"
   streamlit run app.py
   ```

---

## 10. Screenshots

*Capture screenshots after launching `streamlit run app.py` and place them in `docs/screenshots/`:*
- `01_home_dashboard.png` – Home Dashboard & Plotly Analytics
- `02_ai_disease_detection.png` – Leaf Upload, Inference & Bilingual Recommendations
- `03_disease_center_urdu.png` – Disease Information Center (English & Urdu RTL)
- `04_scan_history_and_profile.png` – Scan History & Farmer Profile Management

---

## 11. Future Improvements

- Live Arduino field telemetry dashboard integrating soil moisture and HC-SR04 canopy height sensors (`iot/arduino_sensors.py`).
- Grad-CAM heatmap overlays highlighting diseased leaf regions during inference.
- PDF diagnostic report export in English and Urdu for farmer field records.
- Offline TensorFlow Lite (`.tflite`) model export for mobile deployment.
