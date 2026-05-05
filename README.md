# AI Skin Analysis Microservice

## Setup

```bash
cd AI-Service
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # Linux/Mac
pip install -r requirements.txt
```

## Run

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## Folder Structure

```
AI-Service/
├── app/
│   ├── main.py              # FastAPI entrypoint
│   ├── config.py            # Settings
│   ├── model/
│   │   ├── architecture.py  # EfficientNet multi-label model
│   │   ├── inference.py     # Inference pipeline
│   │   └── gradcam.py       # Grad-CAM explainability
│   ├── preprocessing/
│   │   ├── face_detector.py # Face detection & cropping
│   │   └── transforms.py    # Image transforms
│   ├── routes/
│   │   └── analyze.py       # /analyze endpoint
│   └── utils/
│       └── helpers.py        # Shared utilities
├── training/
│   ├── train.py             # Training loop
│   ├── dataset.py           # Custom dataset class
│   └── evaluate.py          # Evaluation metrics
├── models/                  # Saved model weights
├── data/                    # Training data
│   ├── images/
│   └── labels.csv
├── requirements.txt
├── Dockerfile
└── README.md
```

## Training

Place images in `data/images/` and create `data/labels.csv`:

```csv
image,acne,pigmentation,dryness,wrinkles
img001.jpg,1,0,1,0
img002.jpg,0,1,0,1
```

Then run:

```bash
python -m training.train
```

## API

### POST /analyze

Upload an image for skin analysis.

**Request:** `multipart/form-data` with `file` field

**Response:**

```json
{
  "scores": {
    "acne": 0.82,
    "pigmentation": 0.15,
    "dryness": 0.67,
    "wrinkles": 0.03
  },
  "detected": {
    "acne": true,
    "pigmentation": false,
    "dryness": true,
    "wrinkles": false
  },
  "heatmap": "base64-encoded-image"
}
```
