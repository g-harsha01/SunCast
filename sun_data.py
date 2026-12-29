"""Small, testable helpers for Sunrise-Sunset API v2 data."""

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def get_zone(timezone_name):
    try:
        return ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, TypeError):
        return timezone.utc


def parse_event(value, timezone_name="UTC"):
    """Parse an API ISO timestamp and always return an aware datetime."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=get_zone(timezone_name))
    return parsed


def format_time(value, timezone_name="UTC"):
    parsed = parse_event(value, timezone_name)
    return parsed.strftime("%I:%M %p").lstrip("0") if parsed else "Not available"


def format_interval(interval, timezone_name="UTC"):
    """Format an API {begin, end} interval, tolerating missing endpoints."""
    if not isinstance(interval, dict):
        return "Not available"
    begin = format_time(interval.get("begin"), timezone_name)
    end = format_time(interval.get("end"), timezone_name)
    if begin == "Not available" and end == "Not available":
        return "Not available"
    if begin == "Not available":
        return f"Until {end}"
    if end == "Not available":
        return f"From {begin}"
    return f"{begin} – {end}"


def day_lengths(data):
    """Return daylight seconds and local civil-day seconds, or None values."""
    zone = get_zone(data.get("tzid"))
    try:
        local_date = date.fromisoformat(data["date"])
    except (KeyError, TypeError, ValueError):
        return None, None

    start = datetime.combine(local_date, time.min, tzinfo=zone)
    end = datetime.combine(local_date + timedelta(days=1), time.min, tzinfo=zone)
    total = int((end.astimezone(timezone.utc) - start.astimezone(timezone.utc)).total_seconds())
    status = data.get("sun_status")
    if status == "midnight_sun":
        return total, total
    if status == "polar_night":
        return 0, total

    daylight = data.get("day_length")
    if isinstance(daylight, bool) or not isinstance(daylight, (int, float)):
        return None, total
    return max(0, min(int(daylight), total)), total


def timeline_segments(data):
    """Build contiguous local-day timeline segments from API event boundaries."""
    zone = get_zone(data.get("tzid"))
    try:
        local_date = date.fromisoformat(data["date"])
    except (KeyError, TypeError, ValueError):
        return []
    start = datetime.combine(local_date, time.min, tzinfo=zone)
    end = datetime.combine(local_date + timedelta(days=1), time.min, tzinfo=zone)
    start_utc = start.astimezone(timezone.utc)
    total_minutes = (end.astimezone(timezone.utc) - start_utc).total_seconds() / 60

    status = data.get("sun_status")
    if status == "midnight_sun":
        transitions = []
        initial = "Daylight"
    elif status == "polar_night":
        transitions = []
        initial = "Night"
    else:
        initial = "Night"
        event_targets = [
            ("astronomical_twilight_begin", "Astronomical twilight"),
            ("nautical_twilight_begin", "Nautical twilight"),
            ("civil_twilight_begin", "Civil twilight"),
            ("sunrise", "Daylight"),
            ("sunset", "Civil twilight"),
            ("civil_twilight_end", "Nautical twilight"),
            ("nautical_twilight_end", "Astronomical twilight"),
            ("astronomical_twilight_end", "Night"),
        ]
        transitions = []
        for key, target in event_targets:
            event = parse_event(data.get(key), data.get("tzid", "UTC"))
            if event is None:
                continue
            event_utc = event.astimezone(timezone.utc)
            elapsed = (event_utc - start_utc).total_seconds() / 60
            if 0 < elapsed < total_minutes:
                transitions.append((elapsed, target))
        transitions.sort(key=lambda item: item[0])

    colors = {
        "Night": "#101a36",
        "Astronomical twilight": "#303467",
        "Nautical twilight": "#455a91",
        "Civil twilight": "#ef9564",
        "Daylight": "#f5c66b",
    }
    segments = []
    cursor = 0.0
    phase = initial
    for point, next_phase in transitions:
        if point > cursor:
            segments.append({"phase": phase, "start": cursor, "end": point, "color": colors[phase]})
        cursor = point
        phase = next_phase
    if total_minutes > cursor:
        segments.append({"phase": phase, "start": cursor, "end": total_minutes, "color": colors[phase]})
    return segments
