import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from datetime import datetime, timedelta
from collections import defaultdict

app = FastAPI(title="Click Fraud Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model path: env var takes precedence (set in Docker), fallback to ../click_fraud_model.pkl
_here = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    os.path.join(_here, "..", "click_fraud_model.pkl"),
)
if not os.path.exists(MODEL_PATH):
    raise RuntimeError(
        f"Model not found at '{MODEL_PATH}'. "
        "Run 'python main.py' in ml-01/ first, or set MODEL_PATH env var."
    )
model = joblib.load(MODEL_PATH)

# Determine expected feature order from the trained model
if hasattr(model, "feature_names_in_"):
    EXPECTED_COLS = list(model.feature_names_in_)
else:
    EXPECTED_COLS = [
        "ip", "app", "channel", "device", "os",
        "ip_repetitions", "time_between_clicks",
        "click_velocity_1m", "click_velocity_5m",
        "ip_app_count", "ip_channel_count",
        "ip_unique_apps", "ip_unique_channels",
        "device_fingerprint_id", "hour", "minute",
    ]

# In-memory click history keyed by session_id
click_history: dict[str, list] = defaultdict(list)


class ClickEvent(BaseModel):
    session_id: str
    ad_id: int       # used as 'app'
    channel: int
    device: int
    os: int
    timestamp: str   # ISO 8601


def compute_features(session_id: str, event: ClickEvent) -> dict:
    history = click_history[session_id]
    ts_str = event.timestamp.replace("Z", "+00:00")
    ts = datetime.fromisoformat(ts_str).replace(tzinfo=None)

    # Derive a stable numeric 'ip' from the session id
    ip_num = abs(hash(session_id)) % 99999 + 1

    ip_repetitions = len(history)

    if history:
        time_between_clicks = (ts - history[-1]["timestamp"]).total_seconds()
    else:
        time_between_clicks = 999999.0

    one_min_ago  = ts - timedelta(minutes=1)
    five_min_ago = ts - timedelta(minutes=5)

    click_velocity_1m = sum(1 for h in history if h["timestamp"] > one_min_ago) + 1
    click_velocity_5m = sum(1 for h in history if h["timestamp"] > five_min_ago) + 1

    ip_app_count     = sum(1 for h in history if h["ad_id"]   == event.ad_id)
    ip_channel_count = sum(1 for h in history if h["channel"] == event.channel)

    seen_apps     = {h["ad_id"]   for h in history}
    seen_channels = {h["channel"] for h in history}
    ip_unique_apps     = len(seen_apps)     + (1 if event.ad_id   not in seen_apps     else 0)
    ip_unique_channels = len(seen_channels) + (1 if event.channel not in seen_channels else 0)

    fingerprint = f"{event.device}_{event.os}_{event.ad_id}"
    device_fingerprint_id = abs(hash(fingerprint)) % 99999

    # Store this click
    history.append({"timestamp": ts, "ad_id": event.ad_id, "channel": event.channel})

    return {
        "ip": ip_num,
        "app": event.ad_id,
        "channel": event.channel,
        "device": event.device,
        "os": event.os,
        "ip_repetitions": ip_repetitions,
        "time_between_clicks": time_between_clicks,
        "click_velocity_1m": float(click_velocity_1m),
        "click_velocity_5m": float(click_velocity_5m),
        "ip_app_count": ip_app_count,
        "ip_channel_count": ip_channel_count,
        "ip_unique_apps": ip_unique_apps,
        "ip_unique_channels": ip_unique_channels,
        "device_fingerprint_id": device_fingerprint_id,
        "hour": ts.hour,
        "minute": ts.minute,
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/click")
def process_click(event: ClickEvent):
    features = compute_features(event.session_id, event)
    df = pd.DataFrame([features])

    # Align columns to what the model expects
    for col in EXPECTED_COLS:
        if col not in df.columns:
            df[col] = 0
    df = df[EXPECTED_COLS]

    prob = float(model.predict_proba(df)[0][1])
    is_fraud = prob >= 0.5

    return {
        "fraud": is_fraud,
        "probability": round(prob, 4),
        "features": {
            "ip":                   features["ip"],
            "app":                  features["app"],
            "channel":              features["channel"],
            "device":               features["device"],
            "os":                   features["os"],
            "ip_repetitions":       features["ip_repetitions"],
            "time_between_clicks":  round(features["time_between_clicks"], 2),
            "click_velocity_1m":    features["click_velocity_1m"],
            "click_velocity_5m":    features["click_velocity_5m"],
            "ip_app_count":         features["ip_app_count"],
            "ip_channel_count":     features["ip_channel_count"],
            "ip_unique_apps":       features["ip_unique_apps"],
            "ip_unique_channels":   features["ip_unique_channels"],
            "device_fingerprint_id": features["device_fingerprint_id"],
            "hour":                 features["hour"],
            "minute":               features["minute"],
        },
    }


@app.delete("/session/{session_id}")
def reset_session(session_id: str):
    click_history.pop(session_id, None)
    return {"cleared": True}
