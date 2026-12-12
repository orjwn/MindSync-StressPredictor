from datetime import datetime
from io import StringIO
from pathlib import Path
import subprocess
import sys

import pandas as pd
import streamlit as st


BACKEND_SCRIPT = Path(__file__).resolve().parents[1] / "googleAPI" / "fetch_predict.py"
GOOGLE_CREDENTIALS = BACKEND_SCRIPT.with_name("credentials.json")
GOOGLE_TOKEN = BACKEND_SCRIPT.with_name("token.pickle")
GOOGLE_SETUP_GUIDE = "https://developers.google.com/workspace/calendar/api/quickstart/python"
STYLESHEET = Path(__file__).with_name("dashboard.css")


def classify_score(score):
    if score <= 1:
        return "Calm", "Your schedule looks light. Leave some room for focused work or a break."
    if score <= 4:
        return "Mild", "Leave a little space between events for breaks."
    if score <= 7:
        return "Moderate", "Look for a gap to step away or stretch."
    if score <= 10:
        return "High", "Look for a longer break between your most demanding events."
    return "Very high", "Consider moving a flexible event to make room for a longer break."


def load_predictions(mode, timezone_name=None):
    command = [sys.executable, "-X", "utf8", str(BACKEND_SCRIPT), "--mode", mode, "--stdout"]
    if timezone_name:
        command.extend(["--timezone", timezone_name])
    result = subprocess.run(command, capture_output=True, encoding="utf-8", check=True)
    return pd.read_csv(StringIO(result.stdout), dtype={"summary": "string"})


@st.cache_data
def load_demo_predictions():
    return load_predictions("demo")


def format_event_time(value, include_date):
    if pd.isna(value):
        return "—"
    timestamp = datetime.fromisoformat(value)
    if len(value) == 10:
        return timestamp.strftime("%d %b") + " · All day"
    clock = timestamp.strftime("%I:%M %p").lstrip("0")
    if include_date:
        return timestamp.strftime("%d %b") + " · " + clock
    return clock


def show_schedule(events, demo):
    st.subheader("Sample events" if demo else "Today’s events")
    if events.empty:
        st.info("No events are scheduled for this calendar.")
        return

    display = events.sort_values("start_date_time", kind="stable").assign(
        summary=lambda rows: rows["summary"].fillna("").str.strip().replace("", "Untitled event"),
        start_date_time=lambda rows: rows["start_date_time"].map(
            lambda value: format_event_time(value, demo)
        ),
        end_date_time=lambda rows: rows["end_date_time"].map(
            lambda value: format_event_time(value, demo)
        ),
    )
    st.dataframe(
        display[["summary", "predicted_stress_level", "start_date_time", "end_date_time", "duration"]],
        hide_index=True,
        use_container_width=True,
        column_config={
            "summary": st.column_config.TextColumn("Event", width=200),
            "start_date_time": st.column_config.TextColumn("Starts", width=112),
            "end_date_time": st.column_config.TextColumn("Ends", width=112),
            "duration": st.column_config.NumberColumn("Minutes", format="%.0f", width=78),
            "predicted_stress_level": st.column_config.ProgressColumn(
                "Estimated impact", min_value=0, max_value=5, format="%d / 5", width=128
            ),
        },
    )


def show_overview(events):
    st.subheader("Schedule overview")
    total_score = int(events["predicted_stress_level"].sum())
    level, suggestion = classify_score(total_score)
    minutes = round(events["duration"].sum())
    hours, remainder = divmod(minutes, 60)
    duration = f"{hours}h {remainder:02d}m" if hours else f"{remainder} min"

    load_card, event_card, time_card = st.columns(3)
    load_card.metric(
        "Estimated load", f"{total_score} · {level}", border=True,
        help="Sum of the estimated impact scores for individual events.",
    )
    event_card.metric("Calendar events", len(events), border=True)
    time_card.metric(
        "Scheduled time", duration, border=True,
        help="Sum of event durations. Overlapping events are counted separately.",
    )
    if not events.empty:
        st.info(suggestion)


st.set_page_config(page_title="MindSync Dashboard", page_icon="🧠", layout="wide")
st.html(STYLESHEET)
st.html("""
<header class="mindsync-hero">
    <div class="mindsync-hero__content">
        <h1>MindSync</h1>
        <p>See where your schedule is busiest and which events contribute most.</p>
    </div>
</header>
""")

source, action = st.columns([3, 2], vertical_alignment="bottom")
mode = source.radio("Calendar source", ["Demo mode", "Google Calendar"], horizontal=True)

demo = mode == "Demo mode"
if demo:
    st.caption("You’re viewing sample calendar events.")
    try:
        df = load_demo_predictions()
    except subprocess.CalledProcessError:
        st.error("Could not load the demo. Check that the sample events and trained model are available.")
        st.stop()
else:
    timezone = st.context.timezone
    st.caption(f"Today’s events · {timezone or 'Local timezone'}")
    if not (GOOGLE_CREDENTIALS.is_file() or GOOGLE_TOKEN.is_file()):
        with st.container(border=True):
            st.subheader("Set up Google Calendar")
            st.markdown("Save your Google OAuth Desktop app JSON as `googleAPI/credentials.json`.")
            st.link_button("Open setup guide", GOOGLE_SETUP_GUIDE)
        st.stop()

    if action.button("Refresh Calendar", type="primary", icon=":material/sync:"):
        st.session_state.pop("live_predictions", None)
        try:
            with st.spinner("Fetching Google Calendar events. Complete Google sign-in if prompted."):
                st.session_state.live_predictions = load_predictions("live", timezone)
        except subprocess.CalledProcessError:
            st.error("Could not refresh Google Calendar. Check your credentials and connection, then try again.")
            st.stop()

    if "live_predictions" not in st.session_state:
        with st.container(border=True):
            st.subheader("Load your calendar")
            st.write("Select **Refresh Calendar** to fetch today’s events. Google may ask you to sign in.")
        st.stop()
    df = st.session_state.live_predictions

show_overview(df)
show_schedule(df, demo)
