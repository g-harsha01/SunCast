"""Cached external-service helpers shared by the dashboard and AI tools."""

import calendar
import threading
import time
from datetime import date

import requests
import streamlit as st


SUN_API_URL = "https://api.sunrise-sunset.org/v2"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
# Replace/add a maintained contact address when one is available for deployment.
NOMINATIM_HEADERS = {"User-Agent": "SunCast/1.0 (Streamlit location search)"}
_geocode_lock = threading.Lock()
_last_geocode_request = 0.0


def month_bounds(year, month):
    return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])


@st.cache_data(ttl=3600, show_spinner=False)
def geocode_location(query):
    """Resolve a free-form worldwide place query using Nominatim."""
    global _last_geocode_request
    with _geocode_lock:
        wait = 1.0 - (time.monotonic() - _last_geocode_request)
        if wait > 0:
            time.sleep(wait)
        response = requests.get(
            NOMINATIM_URL,
            params={"q": query, "format": "jsonv2", "limit": 1},
            headers=NOMINATIM_HEADERS,
            timeout=10,
        )
        _last_geocode_request = time.monotonic()
    response.raise_for_status()
    results = response.json()
    if not results:
        return None
    place = results[0]
    return {
        "latitude": float(place["lat"]),
        "longitude": float(place["lon"]),
        "display_name": place["display_name"],
    }


@st.cache_data(ttl=86400, show_spinner=False)
def get_sun_data(lat, lng, selected_date):
    response = requests.get(
        SUN_API_URL,
        params={"lat": lat, "lng": lng, "date": selected_date.isoformat()},
        timeout=15,
    )
    response.raise_for_status()
    data = response.json()
    if "error" in data:
        raise ValueError(data.get("message", data["error"]))
    return data


@st.cache_data(ttl=86400, show_spinner=False)
def get_sun_range_data(lat, lng, start_date, end_date):
    """Fetch a date range in one API call; explicit dates are stable."""
    response = requests.get(
        SUN_API_URL,
        params={
            "lat": lat,
            "lng": lng,
            "date_start": start_date.isoformat(),
            "date_end": end_date.isoformat(),
        },
        timeout=20,
    )
    response.raise_for_status()
    data = response.json()
    if "error" in data:
        raise ValueError(data.get("message", data["error"]))
    return data
