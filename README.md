# 🥚 Egg Hunt

**Detecting and classifying intestinal parasite eggs in microscopy images.**

Egg Hunt takes a microscope photo of a stool sample, finds every parasite egg in it and tells you which species each one is likely to be. It was built in two weeks as the final project of the Le Wagon Data Science & AI bootcamp in Tokyo (batch #2359, 2026).

Diagnosing parasitic infections still mostly comes down to a trained person looking through a microscope and counting eggs by eye. It's slow and it takes expertise that many clinics don't have. Egg Hunt is a proof of concept showing that a two-stage computer vision pipeline can do a first pass automatically.

**Developed by:** Caroline Cameron · Alberto Sticher

---

## How it works

```
 microscope image
        │
        ▼
┌──────────────────┐     one crop per egg     ┌────────────────────────┐
│  YOLO detector   │ ───────────────────────▶ │  ConvNeXt classifier   │
│  (api_yolo)      │                          │  (api_class)           │
│  finds the eggs  │                          │  top-k species + conf. │
└──────────────────┘                          └────────────────────────┘
        │                                                │
        └──────────────▶  Streamlit frontend  ◀──────────┘
                     (egg_hunt_frontend repo)
```

1. **Detection:** a YOLO model (Ultralytics) locates each egg in the full image and returns bounding boxes, crops, a species guess and an annotated image.
2. **Classification:** each crop goes to a Keras classifier fine-tuned from ConvNeXt, which returns the top-k most likely species with confidence scores.
3. **Frontend:** a Streamlit app ([egg_hunt_frontend](https://github.com/carrocameron/egg_hunt_frontend)) chains the two APIs and shows the results. The classifier's prediction is the main result; YOLO's own species guess is shown next to it for comparison.

### The 11 classes

*Ascaris lumbricoides* · *Capillaria philippinensis* · *Enterobius vermicularis* · *Fasciolopsis buski* · Hookworm · *Hymenolepis diminuta* · *Hymenolepis nana* · *Opisthorchis viverrini* · *Paragonimus* spp. · *Taenia* spp. · *Trichuris trichiura*

### Data

We trained on the Chula-ParasiteEgg-11 dataset: microscopy images of the 11 species above, with COCO-style JSON annotations (bounding box + category per egg) and a train/test split. The data is not included in this repo. Put it in `raw_data/` like this:

```
raw_data/
├── train/   (images + labels JSON)
└── test/
    ├── test_data/
    └── test_labels.json
```

For the classifier, each egg is cropped from its bounding box with a 20% margin, randomly jittered and resized to 224×224. The crops are cached in `raw_data/crops_224_m20%_j100%.npz` so they only get built once. For YOLO, `src/egg_hunt/yolo_data.py` converts the annotations into YOLO label files with images resized to a 1024 px long side.

---

## Repository structure

```
egg_hunt/
├── api_class/fast.py        FastAPI service for the classifier
├── api_yolo/fast.py         FastAPI service for the YOLO detector
├── models_class/            trained Keras classifier (.keras)
├── models_yolo/             trained YOLO weights (.pt)
├── src/egg_hunt/
│   ├── config.py            image size, margins, class names, paths
│   ├── preprocessing.py     loading labels, cropping eggs, building arrays
│   ├── image_utils.py       shared image loading / cropping helpers
│   ├── model.py             classifier architecture
│   ├── predict.py           load model + top-k prediction
│   └── yolo_data.py         export the dataset in YOLO format
├── notebooks/               exploration, preprocessing, model training, YOLO tests
├── Dockerfile.classifier    image for the classifier API
├── Dockerfile.yolo          image for the YOLO API
├── Makefile                 run, build and deploy shortcuts
└── pyproject.toml           dependencies (managed with uv)
```

The APIs automatically load the most recently modified model in `models_class/` and `models_yolo/`, so you can swap in a new model by dropping the file into the folder.

---

## Getting started

### Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- Docker (only for building images)
- Google Cloud SDK (only for deploying)

### Install

```bash
git clone git@github.com:carrocameron/egg_hunt.git
cd egg_hunt
uv sync
```

The dependencies are split into groups so that each Docker image installs only what it needs: `classifier` (TensorFlow/Keras), `yolo` (PyTorch/Ultralytics) and `dev` (Jupyter, ipdb).

### Run the APIs locally

```bash
make run-api-class   # classifier → http://localhost:8080
make run-api-yolo    # YOLO       → http://localhost:8081
```

Interactive docs are at `/docs` on each service.

### Quick test from the command line

```bash
uv run python -m egg_hunt.predict
```

This picks a random egg from the test set, classifies it and prints the true label next to the top-3 predictions.

---

## API reference

### YOLO detector: `POST /predict`

Upload a full microscopy image as multipart field `img`.

```bash
curl -X POST http://localhost:8081/predict -F "img=@sample.jpg"
```

```json
{
  "annotated_image": "<base64 PNG>",
  "detections": [
    {
      "bbox": [x1, y1, x2, y2],
      "crop_image": "<base64 PNG>",
      "species": "Ascaris lumbricoides",
      "confidence": 0.94
    }
  ]
}
```

The response is streamed in chunks, which allows large images with many detections.

### Classifier: `POST /predict?top_k=3`

Upload a cropped egg image as multipart field `img`.

```bash
curl -X POST "http://localhost:8080/predict?top_k=3" -F "img=@egg_crop.png"
```

```json
[
  {
    "image": "<base64 PNG of the preprocessed 224×224 input>",
    "predictions": [
      {"species": "Ascaris lumbricoides", "confidence": 0.91},
      {"species": "Trichuris trichiura",  "confidence": 0.05},
      {"species": "Hookworm egg",         "confidence": 0.02}
    ]
  }
]
```

---

## Docker & deployment

Both services are deployed separately on Google Cloud Run. Create a `.env` file in the project root:

```bash
DOCKER_IMAGE_NAME_CLASS=...
DOCKER_IMAGE_NAME_YOLO=...
DOCKER_IMAGE_TAG=...
GCP_PROJECT_ID=...
GCP_REGION=...
GCP_REPOSITORY=...        # Artifact Registry repository
GCP_SERVICE_CLASS=...
GCP_SERVICE_YOLO=...
```

| Task | Classifier | YOLO |
|---|---|---|
| Build locally | `make docker-build-local-class` | `make docker-build-local-yolo` |
| Run locally | `make docker-run-class` (port 8080) | `make docker-run-yolo` (port 8081) |
| Build for Cloud Run (amd64) | `make docker-build-cloud-class` | `make docker-build-cloud-yolo` |
| Push to Artifact Registry | `make docker-push-class` | `make docker-push-yolo` |
| Deploy to Cloud Run | `make docker-deploy-class` | `make docker-deploy-yolo` |
| **All three in one go** | `make docker-update-class` | `make docker-update-yolo` |

The YOLO image installs CPU-only PyTorch to stay small.

---

## Limitations

This is a two-week bootcamp project and **not a medical device**. The models were trained on a single public dataset and have not been validated on images from other microscopes, stains or labs. Any real diagnosis needs a qualified professional.

## Acknowledgements

Thanks to the Le Wagon Tokyo teachers and TAs, and to the creators of the Chula-ParasiteEgg-11 dataset.
