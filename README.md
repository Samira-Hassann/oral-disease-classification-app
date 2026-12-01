# 🦷 Oral Disease Classification — FastAPI + Docker

Deep-learning API that classifies oral images into **6 conditions** using a fine-tuned **EfficientNetB3**, served with **FastAPI** and packaged with **Docker**.

> ⚠️ **Disclaimer:** This project is for educational and research purposes only. It is **not** a medical device and must not be used for diagnosis. Always consult a qualified dentist or physician.

## 📓 Training Notebook

The full pipeline (data cleaning, EDA, training and evaluation of 4 models) is in the notebook:

👉 **[Open the notebook](https://www.kaggle.com/code/samoura/oral-diseases-classification)**

## 🧠 Model

Download the trained model (`EfficientNetB3_best.keras`):

👉 **[Google Drive link](https://drive.google.com/file/d/1PMZpiT6D1Pk0a-Em4ZlCkWGe_dT6pMz5/view?usp=sharing)**

The API downloads it automatically on first start using `1PMZpiT6D1Pk0a-Em4ZlCkWGe_dT6pMz5`.

**Classes:** `Calculus`, `Caries`, `Gingivitis`, `Mouth Ulcer`, `Tooth Discoloration`, `hypodontia`

## 🔬 What was done in the notebook

1. **Dataset:** [Oral Diseases (Kaggle)](https://www.kaggle.com/datasets/salmansajid05/oral-diseases) — 13,862 images initially. Excluded the YOLO-annotated folder and merged `Data caries` into `Caries` → 6 classes, 12,320 images.
2. **EDA:** class distribution, sample inspection, image sizes, aspect ratio, brightness, contrast, and blur analysis; corrupted-image check (0 found); RGB/RGBA modes.
3. **Duplicate & label-conflict removal:**
   - MD5 hash: removed 1,256 same-class duplicates and 800 rows with conflicting labels across classes.
   - Perceptual hash (pHash): removed 353 more near-duplicates and 4 conflicting rows.
   - Final clean dataset: **9,907 images**.
4. **Split (stratified):** Train 7,132 / Val 793 / Test 1,982. Balanced `class_weight` used to handle class imbalance (Calculus is the minority).
5. **Models trained & compared:** Custom CNN, EfficientNetB3, ConvNeXtTiny, MobileNetV3Large.

### Results (test set)

| Model | Test Acc | Macro Precision | Macro Recall | Macro F1 | CPU Latency (ms) | Size (MB) |
|---|---|---|---|---|---|---|
| Custom CNN | 0.9717 | 0.9671 | 0.9489 | 0.9575 | 942.73 | 81.62 |
| **EfficientNetB3 (deployed)** | **0.9813** | **0.9744** | **0.9695** | **0.9719** | 755.61 | 200.09 |
| ConvNeXtTiny | 0.9778 | 0.9684 | 0.9580 | 0.9626 | 2804.96 | 364.63 |
| MobileNetV3Large | 0.9687 | 0.9589 | 0.9403 | 0.9482 | 230.46 | 40.84 |

EfficientNetB3 was chosen for deployment because it has the best accuracy and macro-F1, with reasonable CPU latency.

## 🗂️ Project Structure

```
.
├── app/
│   ├── __init__.py
│   ├── main.py            # FastAPI app & endpoints
│   └── model_loader.py    # Model download (Drive) + loading
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── test_api.py
├── .env.example
└── README.md
```

## 🚀 Run with Docker

1. **Clone**
   ```bash
   git clone https://github.com/YOUR_USERNAME/oral-disease-api.git
   cd oral-disease-api
   ```
2. **Set your Drive file ID**
   ```bash
   cp .env.example .env
   # edit .env  ->  MODEL_DRIVE_ID=<your file id>
   ```
   > The Drive file must be shared as **"Anyone with the link – Viewer"**.
3. **Build & run**
   ```bash
   docker compose up --build
   ```
4. Open the interactive docs: **http://localhost:8000/docs**

Or without compose:
```bash
docker build -t oral-disease-api .
docker run -p 8000:8000 -e MODEL_DRIVE_ID=<your file id> oral-disease-api
```

## 💻 Run locally (without Docker)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export MODEL_DRIVE_ID=<1PMZpiT6D1Pk0a-Em4ZlCkWGe_dT6pMz5>
uvicorn app.main:app --reload
```

## 📡 API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API info and class list |
| GET | `/health` | Health check |
| POST | `/predict` | Upload an image, get the predicted class |

**Example:**
```bash
curl -X POST "http://localhost:8000/predict" -F "file=@sample.jpg"
```

**Response:**
```json
{
  "predicted_class": "Caries",
  "confidence": 0.9731,
  "low_confidence": false,
  "probabilities": {
    "Calculus": 0.0012,
    "Caries": 0.9731,
    "Gingivitis": 0.0087,
    "Mouth Ulcer": 0.0041,
    "Tooth Discoloration": 0.0102,
    "hypodontia": 0.0027
  },
  "inference_time_ms": 612.4,
  "disclaimer": "Educational use only. Not a medical diagnosis."
}
```

## ⚙️ Notes

- Input: 224×224 RGB. Images are converted to RGB (handles RGBA), resized, and passed as 0–255 floats (EfficientNet's preprocessing is built into the model).
- Max upload size: 10 MB. Supported: JPEG, PNG, BMP, WebP.
- Runs on CPU (`tensorflow-cpu`). First start takes longer because the model is downloaded.

## 📄 License

MIT (or your preferred license).
