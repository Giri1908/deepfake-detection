from fastapi import FastAPI, UploadFile, File
import shutil
import os
import cv2

from src.infer import predict_video

app = FastAPI()

UPLOAD_FOLDER = "uploads"
FRAMES_FOLDER = "temp_frames"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(FRAMES_FOLDER, exist_ok=True)


@app.get("/")
def home():
    return {
        "message": "Deepfake Detection API Running"
    }


def extract_frames(video_path, output_folder):

    cap = cv2.VideoCapture(video_path)

    count = 0

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame_path = os.path.join(
            output_folder,
            f"frame_{count}.jpg"
        )

        cv2.imwrite(frame_path, frame)

        count += 1

    cap.release()


@app.post("/predict")
async def predict_api(file: UploadFile = File(...)):

    # Save uploaded file
    file_path = os.path.join(
        UPLOAD_FOLDER,
        file.filename
    )

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(
            file.file,
            buffer
        )

    # Clear old frames
    for f in os.listdir(FRAMES_FOLDER):
        os.remove(
            os.path.join(
                FRAMES_FOLDER,
                f
            )
        )

    # Extract frames from uploaded video
    extract_frames(
        file_path,
        FRAMES_FOLDER
    )

    # Run prediction
    label, confidence = predict_video(
        FRAMES_FOLDER
    )

    return {

        "prediction": label,

        "confidence":
        round(
            confidence * 100,
            2
        )

    }