# AI-Based Real-Time Deepfake Detection

## Models Used

- CNN (Spatial Feature Extraction)
- LSTM (Temporal Feature Learning)

## Dataset

- DFDC
- FaceForensics++
- Celeb-DF

## Technologies

Python
PyTorch
FastAPI
Gradio

## How to Run

Install dependencies:

pip install -r requirements.txt

Train model:

python src/train.py

Run API:

uvicorn src.api:app --reload

Run UI:

python src/app.py