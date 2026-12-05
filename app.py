from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    send_file,
    redirect,
    url_for,
)
from PIL import Image
import numpy as np
import os
import uuid
import json
from datetime import datetime, timezone
from pathlib import Path
from video_detection import detect_video, generate_video_report
from image_detection import analyse_image


app = Flask(__name__)


# -----------------------------------
# Folders
# -----------------------------------

UPLOAD_FOLDER = os.path.join(app.static_folder, "uploads")

REPORT_FOLDER = os.path.join(app.static_folder, "reports")
HISTORY_FILE = Path(app.instance_path) / "analysis_history.json"

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)

os.makedirs(
    REPORT_FOLDER,
    exist_ok=True
)
Path(app.instance_path).mkdir(parents=True, exist_ok=True)


def _read_history():
    if not HISTORY_FILE.exists():
        return []
    try:
        return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []


def _record_analysis(media_type, original_name, result):
    history = _read_history()
    history.insert(0, {
        "id": uuid.uuid4().hex,
        "media_type": media_type,
        "filename": original_name or f"{media_type}_upload",
        "prediction": result["prediction"],
        "confidence": round(float(result["confidence"]), 2),
        "timestamp": datetime.now(timezone.utc).astimezone().strftime("%d %b %Y, %I:%M %p"),
        "report": result.get("report", ""),
        "preview": result.get("original") or result.get("suspicious") or result.get("heatmap", ""),
        "risk_level": result.get("risk_level", "Low"),
    })
    HISTORY_FILE.write_text(json.dumps(history[:100], indent=2), encoding="utf-8")


# -----------------------------------
# HOME PAGE
# -----------------------------------

@app.route("/")

def home():
    # The video workspace is the application's default experience.
    return redirect(url_for("video_page"))


# -----------------------------------
# VIDEO PAGE
# -----------------------------------

@app.route("/video")

def video_page():

    return render_template(
        "video.html"
    )


# -----------------------------------
# IMAGE PAGE
# -----------------------------------

@app.route("/image")

def image_page():

    return render_template(
        "image.html"
    )


@app.route("/history")
def history_page():
    return render_template("activity.html", page_title="Upload History", page_description="Every completed image and video analysis.", entries=_read_history(), mode="history")


@app.route("/api/history")
def history_api():
    return jsonify(_read_history())


@app.route("/api/history", methods=["DELETE"])
def clear_history_api():
    """Remove stored analysis-history records without deleting uploaded media."""
    try:
        HISTORY_FILE.write_text("[]", encoding="utf-8")
    except OSError as error:
        return jsonify({"error": f"Unable to clear history: {error}"}), 500
    return jsonify({"message": "Analysis history cleared"})


@app.route("/api/history/<entry_id>", methods=["DELETE"])
def delete_history_entry_api(entry_id):
    """Remove one analysis record without deleting its report or media."""
    history = _read_history()
    remaining = [entry for entry in history if entry.get("id") != entry_id]
    if len(remaining) == len(history):
        return jsonify({"error": "History record not found"}), 404
    try:
        HISTORY_FILE.write_text(json.dumps(remaining, indent=2), encoding="utf-8")
    except OSError as error:
        return jsonify({"error": f"Unable to delete history record: {error}"}), 500
    return jsonify({"message": "History record deleted"})

# -----------------------------------
# VIDEO DETECTION
# -----------------------------------

@app.route(
    "/detect_video",
    methods=["POST"]
)

def detect_video_route():

    if "video" not in request.files:

        return jsonify(
            {
                "error":"No Video Uploaded"
            }
        )


    file = request.files["video"]


    filename = (
        str(uuid.uuid4())
        +
        ".mp4"
    )


    filepath = os.path.join(
        UPLOAD_FOLDER,
        filename
    )


    file.save(filepath)


    try:

        result = detect_video(
            filepath
        )


        prediction = result[0]

        confidence = result[1]

        primary = result[2]

        risks = result[3]

        heatmap = result[4]

        suspicious = result[5]

        graph = result[6]

        report = result[7]


        payload = {
            "prediction": prediction, "confidence": confidence, "primary": primary,
            "risks": risks, "heatmap": heatmap, "suspicious": suspicious,
            "graph": graph, "report": report,
        }
        _record_analysis("Video", file.filename, payload)
        return jsonify(payload)


    except Exception as e:

        return jsonify(
            {
                "error":str(e)
            }
        )


# -----------------------------------
# IMAGE DETECTION
# -----------------------------------

@app.route("/detect_image", methods=["POST"])
def detect_image_route():

    if "image" not in request.files:

        return jsonify({
            "error":"No image uploaded"
        })


    file=request.files["image"]


    image=Image.open(file).convert("RGB")

    image=np.array(image)


    payload = analyse_image(image)
    _record_analysis("Image", file.filename, payload)
    return jsonify(payload)


# -----------------------------------
# REPORT DOWNLOAD
# -----------------------------------

@app.route(
    "/download/<filename>"
)

def download_report(filename):

    path = os.path.join(
        REPORT_FOLDER,
        filename
    )


    details_path = Path(path).with_suffix(".json")
    if details_path.is_file() and not Path(path).is_file():
        try:
            generate_video_report(Path(path))
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
            return jsonify({"error": f"Unable to generate report: {error}"}), 500

    return send_file(
        path,
        as_attachment=True
    )


# -----------------------------------
# MAIN
# -----------------------------------

if __name__ == "__main__":

    app.run(

        debug=True,

        host="0.0.0.0",

        port=5000

    )
