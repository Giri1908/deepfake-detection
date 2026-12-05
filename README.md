# Deepfake Detection

A Python application for analyzing face images and videos for signs of manipulation. It includes a Flask web interface, an optional FastAPI video endpoint, and PyTorch training and evaluation scripts.

## Features

- Analyze an uploaded image or video through the Flask interface.
- Review analysis history and generated reports/visualizations.
- Run video prediction through the optional FastAPI endpoint.
- Train and evaluate the image and video models with the included scripts.

The video classifier uses an Xception backbone with a BiLSTM and attention for frame sequences. Image analysis uses a separate ResNet18-based classifier. The application loads the included `deepfake_model.pth` and `image_model.pth` checkpoints from the repository root.

## Requirements

- Python 3.10 or newer is recommended.
- Install the packages in `requirements.txt`.
- PyTorch can use CUDA when a compatible installation and GPU are available; CPU inference is also supported by the web application's detectors.

## Setup

From the repository root, create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install the project requirements:

```bash
python -m pip install -r requirements.txt
```

## Run the web application

Start the Flask interface from the repository root:

```bash
python src/app.py
```

Open [http://localhost:5000](http://localhost:5000). The home page opens the video analysis workspace; use the navigation to switch to image analysis and history.

## Run the FastAPI endpoint

In a separate terminal, start the API from the repository root:

```bash
python -m uvicorn src.api:app --reload
```

The API root is `http://localhost:8000/`. Submit a video file as multipart form data under the `file` field to `POST /predict`. Interactive API documentation is available at `http://localhost:8000/docs`.

## Train and evaluate models

Training requires datasets arranged in the expected folder structure. The scripts use paths relative to the repository root (the image training script currently contains a machine-specific absolute path that may need changing).

Video training expects frames under `data/frames`, organized into class folders. The dataset loader uses each class folder name as its label:

```text
data/frames/
├── fake/
│   └── video_name/frame_001.jpg
└── real/
    └── video_name/frame_001.jpg
```

Image training expects class folders under `image_dataset`:

```text
image_dataset/
├── fake/
│   └── image.jpg
└── real/
    └── image.jpg
```

Run the training scripts from the repository root:

```bash
python src/train.py
python src/train_image.py
```

Evaluate available image and video checkpoints and datasets with:

```bash
python src/evaluate.py --help
```

The dataset files themselves may require separate downloads and are not bundled as part of this setup guide. Follow the source dataset terms when obtaining or using them.

## Repository layout

```text
src/                 Flask app, FastAPI API, models, inference, and training scripts
src/templates/       Flask pages
src/static/          Web assets and generated uploads/reports
data/frames/         Video training frames
image_dataset/       Image training data
deepfake_model.pth   Video model checkpoint
image_model.pth      Image model checkpoint
requirements.txt     Python dependencies
```

## Notes

- Run commands from the repository root so checkpoint and dataset paths resolve correctly.
- Uploaded files, reports, and analysis history are written to local project directories.
- Model predictions are estimates and should not be treated as definitive proof that media is authentic or manipulated.
