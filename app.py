import os
import json
from functools import wraps
from datetime import datetime
from flask import Flask, render_template, request, jsonify, redirect, url_for, session
import joblib
import numpy as np
from pathlib import Path

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "local-development-secret")

LOGIN_USERNAME = os.getenv("AGRICULTURE_USERNAME", "admin")
LOGIN_PASSWORD = os.getenv("AGRICULTURE_PASSWORD", "admin123")

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
MEMBERS_FILE = BASE_DIR / "members.json"


def load_members():
    try:
        with MEMBERS_FILE.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_member_login(username):
    members = load_members()
    member = members.get(username, {"username": username, "login_count": 0})
    member["login_count"] += 1
    member["last_login"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    members[username] = member
    with MEMBERS_FILE.open("w", encoding="utf-8") as file:
        json.dump(members, file, indent=2)

try:
    model = joblib.load(MODEL_DIR / "crop_model.pkl")
    label_encoder = joblib.load(MODEL_DIR / "label_encoder.pkl")
    model_error = None
except FileNotFoundError as error:
    model = None
    label_encoder = None
    model_error = f"Model files are missing: {error.filename}"


def fallback_prediction(features):
    """Choose the closest crop profile when the trained model is unavailable."""
    profiles = {
        "rice": [90, 42, 43, 25, 82, 6.5, 203],
        "maize": [77, 48, 20, 22, 65, 6.0, 85],
        "chickpea": [40, 68, 79, 18, 16, 7.0, 80],
        "kidneybeans": [20, 68, 20, 20, 22, 5.8, 105],
        "cotton": [118, 46, 20, 24, 80, 6.8, 100],
        "coffee": [102, 28, 30, 25, 58, 6.8, 160],
        "banana": [100, 82, 50, 27, 80, 6.0, 105],
    }
    scales = [100, 80, 80, 10, 40, 2, 150]
    distances = {
        crop: sum(((value - profile[index]) / scales[index]) ** 2
                  for index, value in enumerate(features))
        for crop, profile in profiles.items()
    }
    crop = min(distances, key=distances.get)
    confidence = round(max(55, min(92, 92 - distances[crop] * 8)), 2)
    return crop, confidence


def login_required(view):
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        if "username" not in session:
            if request.path == "/predict":
                return jsonify({"success": False, "error": "Please log in first."}), 401
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped_view


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        if username == LOGIN_USERNAME and password == LOGIN_PASSWORD:
            session["username"] = username
            save_member_login(username)
            return redirect(url_for("home"))
        error = "Incorrect username or password."
    return render_template("login.html", error=error, username=LOGIN_USERNAME)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/admin")
@login_required
def admin():
    members = sorted(
        load_members().values(),
        key=lambda member: member.get("last_login", ""),
        reverse=True
    )
    return render_template("admin.html", members=members, total_members=len(members))


@app.route("/")
@login_required
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
@login_required
def predict():

    try:
        data = request.get_json()

        nitrogen = float(data["N"])
        phosphorus = float(data["P"])
        potassium = float(data["K"])
        temperature = float(data["temperature"])
        humidity = float(data["humidity"])
        ph = float(data["ph"])
        rainfall = float(data["rainfall"])

        features = np.array([
            [
                nitrogen,
                phosphorus,
                potassium,
                temperature,
                humidity,
                ph,
                rainfall
            ]
        ])

        if model is None or label_encoder is None:
            crop, confidence = fallback_prediction(features[0].tolist())
            return jsonify({
                "success": True,
                "crop": crop,
                "confidence": confidence,
                "source": "fallback"
            })

        prediction = model.predict(features)

        crop = label_encoder.inverse_transform(
            prediction
        )[0]

        probability = model.predict_proba(
            features
        )

        confidence = round(
            np.max(probability) * 100,
            2
        )

        return jsonify({
            "success": True,
            "crop": crop,
            "confidence": confidence
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        })


if __name__ == "__main__":
    app.run(debug=True)