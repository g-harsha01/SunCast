import calendar
import os
from datetime import date

from openai import OpenAI, OpenAIError
import plotly.graph_objects as go
import requests
import streamlit as st

from sun_assistant import (
    DEFAULT_MODEL,
    GROQ_BASE_URL,
    log_provider_failure,
    log_unexpected_failure,
    process_user_message,
)
from sun_services import geocode_location, get_sun_data, get_sun_range_data, month_bounds
from sun_data import day_lengths, format_interval, format_time, timeline_segments


st.set_page_config(page_title="SunCast", page_icon="☀️", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: radial-gradient(ellipse at top, #132641 0%, #091426 52%, #07101d 100%); }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(28,48,76,.96), rgba(17,32,54,.96));
        border: 1px solid rgba(133,168,207,.22); border-radius: 14px;
        padding: 18px 20px; min-height: 112px;
    }
    [data-testid="stMetricLabel"] { color: #b9cbe0; }
    [data-testid="stMetricValue"] { color: #fff5df; }
    h1, h2, h3 { color: #f1f6fd; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("☀️ SunCast")
st.caption("Your sunrise, sunset and daylight intelligence assistant")


def make_timeline_figure(data):
    segments = timeline_segments(data)
    figure = go.Figure()
    for segment in segments:
        duration = segment["end"] - segment["start"]
        figure.add_trace(
            go.Bar(
                x=[duration],
                y=[""],
                base=[segment["start"]],
                orientation="h",
                marker_color=segment["color"],
                name=segment["phase"],
                legendgroup=segment["phase"],
                showlegend=segment["phase"] not in [
                    trace.name for trace in figure.data
                ],
                hovertemplate=f"{segment['phase']}<br>%{{x:.0f}} min<extra></extra>",
            )
        )
    total_minutes = max((segment["end"] for segment in segments), default=1440)
    tick_step = 240
    ticks = list(range(0, int(total_minutes) + 1, tick_step))
    figure.update_layout(
        barmode="overlay",
        height=190,
        margin=dict(l=12, r=12, t=20, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(10,20,36,.7)",
        font=dict(color="#dce7f4"),
        xaxis=dict(
            title="Local time",
            range=[0, total_minutes],
            tickmode="array",
            tickvals=ticks,
            ticktext=[f"{value // 60:02d}:00" for value in ticks],
            gridcolor="rgba(174,198,224,.12)",
        ),
        yaxis=dict(showticklabels=False, fixedrange=True),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return figure


def make_daylight_figure(data):
    daylight, total = day_lengths(data)
    if daylight is None or total is None:
        return None
    darkness = max(0, total - daylight)
    figure = go.Figure(
        go.Pie(
            labels=["Daylight", "Darkness"],
            values=[daylight, darkness],
            hole=0.68,
            sort=False,
            marker=dict(colors=["#f4bd62", "#26395d"]),
            textinfo="label+percent",
            hovertemplate="%{label}: %{value:.0f} seconds<extra></extra>",
        )
    )
    figure.update_layout(
        height=300,
        margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#dce7f4"),
        showlegend=False,
        annotations=[
            dict(
                text=f"{daylight / 3600:.1f}h<br>daylight",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=17, color="#fff5df"),
            )
        ],
    )
    return figure


def make_comparison_figure(days):
    days = sorted(days, key=lambda item: item.get("date", ""))
    x_values = []
    y_values = []
    for item in days:
        x_values.append(item.get("date"))
        length = item.get("day_length")
        y_values.append(length / 3600 if isinstance(length, (int, float)) else None)
    figure = go.Figure(
        go.Scatter(
            x=x_values,
            y=y_values,
            mode="lines+markers",
            connectgaps=False,
            line=dict(color="#f4bd62", width=3),
            marker=dict(color="#fff0c9", size=6),
            hovertemplate="%{x|%b %d}<br>%{y:.2f} hours<extra></extra>",
        )
    )
    figure.update_layout(
        height=350,
        margin=dict(l=12, r=12, t=15, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(10,20,36,.7)",
        font=dict(color="#dce7f4"),
        xaxis=dict(title="Date", gridcolor="rgba(174,198,224,.12)"),
        yaxis=dict(title="Daylight (hours)", gridcolor="rgba(174,198,224,.12)"),
    )
    return figure


st.subheader("Explore the Sun")
with st.form("sun_form"):
    col1, col2 = st.columns([2, 1])
    with col1:
        location_query = st.text_input(
            "City or location", placeholder="e.g. Hyderabad, India"
        )
    with col2:
        selected_date = st.date_input("Select date", value=date.today())
    submitted = st.form_submit_button("Get Sun Information", type="primary")

if submitted:
    if not location_query.strip():
        st.error("Enter a city or location to search.")
    else:
        try:
            with st.spinner("Finding location and fetching astronomical data..."):
                selected_location = geocode_location(location_query.strip())
                if selected_location is None:
                    st.error("No matching location found. Try a more specific search.")
                else:
                    selected_data = get_sun_data(
                        selected_location["latitude"],
                        selected_location["longitude"],
                        selected_date,
                    )
                    st.session_state["sun_location"] = selected_location
                    st.session_state["sun_data"] = selected_data
                    st.session_state["sun_selected_date"] = selected_date
                    st.session_state.pop("sun_comparison", None)
                    st.session_state["comparison_month"] = selected_date.month
                    st.session_state["comparison_year"] = selected_date.year
        except requests.Timeout:
            st.error("The location or sun data service timed out. Please try again.")
        except requests.RequestException as error:
            st.error(f"Could not reach an API service: {error}")
        except (KeyError, TypeError, ValueError) as error:
            st.error(f"Could not process the response: {error}")


if "sun_data" in st.session_state and "sun_location" in st.session_state:
    data = st.session_state["sun_data"]
    location = st.session_state["sun_location"]
    selected_date = st.session_state["sun_selected_date"]
    tzid = data.get("tzid", "UTC")
    st.divider()
    st.header(f"📍 {location['display_name']}")
    st.caption(
        f"{selected_date:%A, %B %d, %Y} · {tzid} · "
        f"{location['latitude']:.5f}, {location['longitude']:.5f}"
    )

    daylight, _ = day_lengths(data)
    daylight_label = (
        f"{daylight // 3600}h {(daylight % 3600) // 60}m"
        if daylight is not None
        else "Not available"
    )
    st.subheader("Day at a glance")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("🌅 Sunrise", format_time(data.get("sunrise"), tzid))
    col2.metric("🌇 Sunset", format_time(data.get("sunset"), tzid))
    col3.metric("☀️ Total daylight", daylight_label)
    col4.metric("Solar noon", format_time(data.get("solar_noon"), tzid))

    st.subheader("Golden hour and blue hour")
    golden = data.get("golden_hour") or {}
    blue = data.get("blue_hour") or {}
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Morning golden hour", format_interval(golden.get("morning"), tzid))
    col2.metric("Evening golden hour", format_interval(golden.get("evening"), tzid))
    col3.metric("Morning blue hour", format_interval(blue.get("morning"), tzid))
    col4.metric("Evening blue hour", format_interval(blue.get("evening"), tzid))

    st.subheader("Sun timeline")
    st.caption("Nighttime, twilight phases and daylight follow the location’s local clock.")
    st.plotly_chart(make_timeline_figure(data), use_container_width=True)

    st.subheader("Daylight balance")
    daylight_col, info_col = st.columns([1, 1.4])
    with daylight_col:
        daylight_figure = make_daylight_figure(data)
        if daylight_figure is None:
            st.info("Daylight proportion is unavailable for this date.")
        else:
            st.plotly_chart(daylight_figure, use_container_width=True)
    with info_col:
        status = data.get("sun_status")
        if status == "midnight_sun":
            st.info("Midnight sun: the API reports continuous daylight for this date.")
        elif status == "polar_night":
            st.info("Polar night: the API reports no sunrise for this date.")
        elif data.get("sunrise") is None or data.get("sunset") is None:
            st.info("One or more horizon events do not occur on this date.")
        else:
            st.markdown("The ring compares daylight with the remaining local day.")

    st.subheader("Daylight through the month")
    selected_month = st.session_state.get("comparison_month", selected_date.month)
    selected_year = st.session_state.get("comparison_year", selected_date.year)
    with st.form("comparison_form"):
        month_col, year_col, button_col = st.columns([2, 1, 1])
        with month_col:
            compare_month = st.selectbox(
                "Month",
                options=list(range(1, 13)),
                index=selected_month - 1,
                format_func=lambda value: calendar.month_name[value],
            )
        with year_col:
            compare_year = st.number_input(
                "Year", min_value=1900, max_value=2100, value=selected_year, step=1
            )
        with button_col:
            st.write("")
            compare_submitted = st.form_submit_button("Load month")

    if compare_submitted:
        first_day, last_day = month_bounds(int(compare_year), int(compare_month))
        try:
            with st.spinner("Loading the month in one API request..."):
                comparison = get_sun_range_data(
                    location["latitude"], location["longitude"], first_day, last_day
                )
            st.session_state["sun_comparison"] = comparison
            st.session_state["comparison_month"] = int(compare_month)
            st.session_state["comparison_year"] = int(compare_year)
        except requests.Timeout:
            st.error("The monthly comparison request timed out. Please try again.")
        except requests.RequestException as error:
            st.error(f"Could not load the monthly comparison: {error}")
        except (KeyError, TypeError, ValueError) as error:
            st.error(f"Could not process the monthly comparison: {error}")

    comparison = st.session_state.get("sun_comparison")
    if comparison:
        st.plotly_chart(
            make_comparison_figure(comparison.get("days", [])),
            use_container_width=True,
        )
    else:
        st.caption("Choose a month and select Load month to compare its daily daylight values.")

    st.caption(
        "Location search by OpenStreetMap Nominatim · "
        "Sun data by [Sunrise-Sunset.org](https://sunrise-sunset.org)"
    )


def groq_configuration():
    environment_key = os.getenv("GROQ_API_KEY", "").strip()
    try:
        secret_key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
        configured_model = str(st.secrets.get("GROQ_MODEL", "")).strip()
    except Exception:
        secret_key = ""
        configured_model = ""
    api_key = environment_key or secret_key
    if not api_key or api_key.lower().startswith(("replace-with-", "your-api-key")):
        api_key = None
    model = os.getenv("GROQ_MODEL", "").strip() or configured_model or DEFAULT_MODEL
    return api_key, model


st.divider()
st.subheader("✦ SunCast AI Assistant")
st.caption("Ask about the sky, today’s solar timings, or how daylight changes.")

if "ai_messages" not in st.session_state:
    st.session_state["ai_messages"] = []

for chat_message in st.session_state["ai_messages"]:
    with st.chat_message(chat_message["role"]):
        st.markdown(chat_message["content"])

prompt = st.chat_input("Ask SunCast a question")
if prompt:
    st.session_state["ai_messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    api_key, model_name = groq_configuration()
    if not api_key:
        setup_message = (
            "SunCast AI is not configured yet. Add your key to "
            "`.streamlit/secrets.toml` as `GROQ_API_KEY = \"...\"` "
            "or set the `GROQ_API_KEY` environment variable, then restart the app."
        )
        st.session_state["ai_messages"].append(
            {"role": "assistant", "content": setup_message}
        )
        with st.chat_message("assistant"):
            st.error(setup_message)
    else:
        dashboard_context = None
        if "sun_location" in st.session_state and "sun_selected_date" in st.session_state:
            dashboard_data = st.session_state.get("sun_data", {})
            dashboard_context = {
                "location": st.session_state["sun_location"].get("display_name"),
                "date": st.session_state["sun_selected_date"].isoformat(),
                "timezone": dashboard_data.get("tzid", "UTC"),
            }
        with st.chat_message("assistant"):
            with st.status("Thinking...", expanded=True) as tool_status:
                def show_tool_activity(tool_name):
                    readable_name = tool_name.replace("_", " ")
                    tool_status.update(
                        label=f"Retrieving {readable_name}...", state="running"
                    )

                try:
                    client = OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)
                    answer = process_user_message(
                        client,
                        st.session_state["ai_messages"][-24:],
                        dashboard_context=dashboard_context,
                        model=model_name,
                        on_tool_activity=show_tool_activity,
                    )
                    tool_status.update(label="Answer ready", state="complete", expanded=False)
                    st.markdown(answer)
                    st.session_state["ai_messages"].append(
                        {"role": "assistant", "content": answer}
                    )
                except OpenAIError as error:
                    tool_status.update(label="Request could not be completed", state="error")
                    safe_message = log_provider_failure(error, api_key)
                    st.session_state["ai_messages"].append(
                        {"role": "assistant", "content": safe_message}
                    )
                    st.error(safe_message)
                except Exception as error:
                    tool_status.update(label="Request could not be completed", state="error")
                    log_unexpected_failure(error, api_key)
                    safe_message = (
                        "SunCast AI encountered an unexpected server error. "
                        "Check the application logs for details."
                    )
                    st.session_state["ai_messages"].append(
                        {"role": "assistant", "content": safe_message}
                    )
                    st.error(safe_message)
