# 🦷 OralCare AI: Oral Disease Classification (FastAPI + Docker)

A web app and REST API that classifies oral photos into **6 conditions** using a fine-tuned **EfficientNetB3**. Built with **FastAPI**, packaged with **Docker**, and served with a clean browser UI.
## Demo

> 🎬 **Demo video goes here.**
![Demo](assets/demo.mp4)
---

## Screenshot
![App screenshot](docs/oral-disease-classification-app-demo.mp4)

> ⚠️ **Disclaimer:** This project is for educational and research purposes only. It is **not** a medical device and does not provide a medical diagnosis. Always consult a qualified dentist or physician.

## 🔗 Links

| Resource | Link |
|---|---|
| 📓 Training notebook (Kaggle) | [oral-diseases-classification](https://www.kaggle.com/code/samoura/oral-diseases-classification) |
| 🧠 Trained model (Google Drive) | [EfficientNetB3_best.keras](https://drive.google.com/file/d/1PMZpiT6D1Pk0a-Em4ZlCkWGe_dT6pMz5/view?usp=sharing) |
| 🗂️ Dataset (Kaggle) | [Oral Diseases](https://www.kaggle.com/datasets/salmansajid05/oral-diseases) |

## ✨ Features

- Upload a photo (click or drag and drop) and get the predicted condition with a confidence score
- Probability for every class, plus a short explanation of the detected condition
- Low-confidence warning when the model is unsure
- REST API with automatic Swagger docs at `/docs`
- One-command Docker deployment (the model downloads itself on first start)

**Classes:** Calculus, Caries (cavity), Gingivitis, Mouth Ulcer, Tooth Discoloration, Hypodontia

## 🔬 What was done in the notebook

1. **Dataset:** 13,862 images initially. Excluded the YOLO-annotated folder and merged `Data caries` into `Caries`, leaving 6 classes and 12,320 images.
2. **EDA:** class distribution, sample inspection, image size, aspect ratio, brightness, contrast and blur analysis, corrupted-image check (0 found), and RGB/RGBA modes.
3. **Duplicate and label-conflict removal:**
   - MD5 hash: removed 1,256 same-class duplicates and 800 rows whose identical images carried different labels.
   - Perceptual hash (pHash): removed 353 more near-duplicates and 4 conflicting rows.
   - Final clean dataset: **9,907 images** (about 20% of the original data was duplicated or mislabeled).
4. **Stratified split:** Train 7,132, Validation 793, Test 1,982. Balanced `class_weight` was used because Calculus is the minority class.
5. **Four models trained and compared:** Custom CNN, EfficientNetB3, ConvNeXtTiny and MobileNetV3Large.

### Results (test set)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | CPU latency (ms) | Size (MB) |
|---|---|---|---|---|---|---|
| Custom CNN | 0.9717 | 0.9671 | 0.9489 | 0.9575 | 942.73 | 81.62 |
| **EfficientNetB3 (deployed)** | **0.9813** | **0.9744** | **0.9695** | **0.9719** | 755.61 | 200.09 |
| ConvNeXtTiny | 0.9778 | 0.9684 | 0.9580 | 0.9626 | 2804.96 | 364.63 |
| MobileNetV3Large | 0.9687 | 0.9589 | 0.9403 | 0.9482 | 230.46 | 40.84 |

EfficientNetB3 was deployed for the best accuracy and macro-F1. MobileNetV3Large is the better choice if CPU speed matters more than the last point of accuracy.

## 🗂️ Project structure

```
.
├── app/
│   ├── __init__.py
│   ├── main.py            # FastAPI app and endpoints
│   ├── model_loader.py    # Model download (Drive) and loading
│   └── static/
│       └── index.html     # Web UI
├── docs/
│   ├── app.png
│   └── oral-disease-classification-app-demo.mp4
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── .dockerignore
├── .gitignore
└── README.md
```

## 🚀 Run with Docker

```bash
git clone https://github.com/Samira-Hassann/oral-disease-classification-app.git
cd oral-disease-classification-app
docker compose up --build
```

Open **http://localhost:8000**. The first start downloads the model (about 200 MB) from Google Drive, then it is cached in a Docker volume.

To use your own model, copy `.env.example` to `.env` and set `MODEL_DRIVE_ID` to your Drive file ID. The Drive file must be shared as "Anyone with the link".

Without compose:
```bash
docker build -t oral-disease-api .
docker run -p 8000:8000 oral-disease-api
```

## 💻 Run locally (without Docker)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

To use a model file you already have, set `MODEL_PATH` to its location before starting (for example `export MODEL_PATH=/path/to/EfficientNetB3_best.keras`; on Windows PowerShell: `$env:MODEL_PATH = "D:\path\EfficientNetB3_best.keras"`).

## 📡 API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Web UI |
| GET | `/api` | API info and class list |
| GET | `/health` | Health check |
| POST | `/predict` | Upload an image, get the predicted class |
| GET | `/docs` | Interactive Swagger docs |

```bash
curl -X POST "http://localhost:8000/predict" -F "file=@sample.jpg"
```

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

- Input is 224×224 RGB. Images are converted to RGB, resized, and passed as 0–255 floats (EfficientNet's preprocessing is part of the model).
- Max upload size is 10 MB. Supported formats: JPEG, PNG, BMP, WebP.
- Runs on CPU with `tensorflow-cpu`.

## 👩‍💻 Author

**Samira Hassan**: [GitHub](https://github.com/Samira-Hassann)
