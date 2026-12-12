import argparse
from contextlib import redirect_stdout
from datetime import date, datetime, time, timedelta
import json
from pathlib import Path
import pickle
import sys
from zoneinfo import ZoneInfo

from google.auth.transport.requests import Request
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
import joblib
import pandas as pd
from scipy.sparse import hstack


ROOT = Path(__file__).resolve().parents[1]
SCOPES = ["https://www.googleapis.com/auth/calendar.readonly"]
CREDENTIALS_PATH = ROOT / "googleAPI" / "credentials.json"
TOKEN_PATH = ROOT / "googleAPI" / "token.pickle"
OUTPUT_CSV = ROOT / "output" / "calendar_events_today.csv"
MODEL_DIR = ROOT / "pickle"
FALLBACK_JSON_PATH = ROOT / "data" / "fallback_events.json"
EVENT_COLUMNS = ["summary", "location", "start_date_time", "end_date_time", "duration", "morning"]


def local_midnight(day, timezone):
    midnight = datetime.combine(day, time.min)
    if timezone is None:
        return midnight.astimezone()
    return midnight.replace(tzinfo=timezone)


def event_time(value, timezone):
    if "dateTime" not in value:
        return date.fromisoformat(value["date"])
    timestamp = datetime.fromisoformat(value["dateTime"])
    if timestamp.tzinfo is None and value.get("timeZone"):
        timestamp = timestamp.replace(tzinfo=ZoneInfo(value["timeZone"]))
    return timestamp.astimezone(timezone)


def process_events(raw_events, timezone):
    rows = []
    for event in raw_events:
        try:
            start = event_time(event["start"], timezone)
            end = event_time(event["end"], timezone)
            duration = (pd.Timestamp(end) - pd.Timestamp(start)).total_seconds() / 60
        except (KeyError, ValueError, TypeError, OverflowError):
            continue

        location = event.get("location") or "online"
        rows.append({
            "summary": event.get("summary", ""),
            "location": int("online" not in str(location).lower()),
            "start_date_time": start,
            "end_date_time": end,
            "duration": duration,
            "morning": int(not isinstance(start, datetime) or start.hour < 12),
        })
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def load_fallback_df():
    with FALLBACK_JSON_PATH.open(encoding="utf-8") as source:
        return pd.DataFrame(json.load(source), columns=EVENT_COLUMNS)


def calendar_service():
    creds = None
    if TOKEN_PATH.exists():
        with TOKEN_PATH.open("rb") as token:
            creds = pickle.load(token)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS_PATH), SCOPES)
            creds = flow.run_local_server(port=0, timeout_seconds=120)
        with TOKEN_PATH.open("wb") as token:
            pickle.dump(creds, token)
    return build("calendar", "v3", credentials=creds)


def fetch_calendar(timezone):
    today = datetime.now(timezone).date()
    resource = calendar_service().events()
    request = resource.list(
        calendarId="primary",
        timeMin=local_midnight(today, timezone).isoformat(),
        timeMax=local_midnight(today + timedelta(days=1), timezone).isoformat(),
        maxResults=100,
        singleEvents=True,
        orderBy="startTime",
    )
    events = []
    while request is not None:
        response = request.execute()
        events.extend(response.get("items", []))
        request = resource.list_next(request, response)
    return process_events(events, timezone)


def predict_events(events):
    if events.empty:
        return events.assign(predicted_stress_level=pd.Series(dtype=int))

    model = joblib.load(MODEL_DIR / "rf_model.p")
    vectorizer = joblib.load(MODEL_DIR / "vectorizer_summary.p")
    scaler = joblib.load(MODEL_DIR / "scaler.p")
    summary_features = vectorizer.transform(events["summary"].fillna(""))
    numeric_features = scaler.transform(events[["location", "duration", "morning"]])
    return events.assign(predicted_stress_level=model.predict(hstack([summary_features, numeric_features])))


def main():
    parser = argparse.ArgumentParser(description="Predict stress scores for calendar events.")
    parser.add_argument("--mode", choices=["auto", "live", "demo"], default="auto")
    parser.add_argument("--timezone", help="IANA timezone for today's live calendar window")
    parser.add_argument("--stdout", action="store_true", help="Write CSV to stdout")
    args = parser.parse_args()
    timezone = ZoneInfo(args.timezone) if args.timezone else None

    # Google sign-in can print instructions. Keep stdout reserved for CSV.
    with redirect_stdout(sys.stderr):
        source = "Fallback JSON"
        if args.mode == "demo":
            events = load_fallback_df()
        else:
            try:
                events = fetch_calendar(timezone)
                source = "Google Calendar API"
            except Exception as error:
                if args.mode == "live":
                    parser.exit(1, f"Google Calendar refresh failed: {error}\n")
                print(f"Google Calendar unavailable: {error}. Using sample events.")
                events = load_fallback_df()
        predictions = predict_events(events)

    if args.stdout:
        predictions.to_csv(sys.stdout, index=False)
    else:
        OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(OUTPUT_CSV, index=False)
        print(f"Source: {source}")
        print(f"Events processed: {len(predictions)}")
        print(f"Total Stress Score: {predictions['predicted_stress_level'].sum()}")


if __name__ == "__main__":
    main()
