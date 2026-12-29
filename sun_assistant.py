"""Groq Chat Completions orchestration and SunCast domain tools."""

import json
import logging
import re
from datetime import date
from statistics import mean

import requests

from sun_services import geocode_location, get_sun_data, get_sun_range_data, month_bounds


DEFAULT_MODEL = "openai/gpt-oss-20b"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
MAX_TOOL_ROUNDS = 5
logger = logging.getLogger("suncast.groq")

TOOL_SCHEMAS = [
    {
        "type": "function",
        "name": "get_sun_information",
        "description": "Retrieve the actual sunrise, sunset, solar noon, daylight, golden-hour and blue-hour data for a location and date.",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City or place name, preferably with region/country."},
                "date": {"type": "string", "description": "Local calendar date in YYYY-MM-DD format."},
            },
            "required": ["location", "date"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "compare_daylight",
        "description": "Retrieve and compare actual daylight duration at one location on two dates.",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City or place name, preferably with region/country."},
                "date1": {"type": "string", "description": "First local calendar date in YYYY-MM-DD format."},
                "date2": {"type": "string", "description": "Second local calendar date in YYYY-MM-DD format."},
            },
            "required": ["location", "date1", "date2"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "get_monthly_daylight",
        "description": "Retrieve daily daylight values for every available date in a calendar month at a location.",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City or place name, preferably with region/country."},
                "year": {"type": "integer", "description": "Calendar year, from 1 through 9999."},
                "month": {"type": "integer", "description": "Calendar month, from 1 through 12."},
            },
            "required": ["location", "year", "month"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "get_golden_hour",
        "description": "Retrieve the actual morning and evening golden-hour intervals at a location and date.",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City or place name, preferably with region/country."},
                "date": {"type": "string", "description": "Local calendar date in YYYY-MM-DD format."},
            },
            "required": ["location", "date"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]

# Groq's Chat Completions API uses the OpenAI-compatible nested function shape.
# The local validation and JSON schemas above remain authoritative.
TOOLS = [
    {
        "type": "function",
        "function": {
            key: value for key, value in schema.items() if key != "strict"
        },
    }
    for schema in TOOL_SCHEMAS
]
TOOL_NAMES = {schema["name"] for schema in TOOL_SCHEMAS}
_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SOLAR_DATA_TERM = re.compile(
    r"\b(?:sunrise|sunset|solar noon|daylight|golden hour|blue hour|twilight)\b",
    re.IGNORECASE,
)
_TIMING_INTENT = re.compile(
    r"\b(?:when|what time|how long|how much|how many hours|hours of daylight|duration|"
    r"compare|comparison|versus|vs\.?|today|tomorrow|yesterday|tonight|date|month|"
    r"show|get|find|tell me|give me)\b",
    re.IGNORECASE,
)
_GENERAL_EXPLANATION = re.compile(
    r"\b(?:what causes|what is|what are|why does|why is|explain|define|meaning of)\b",
    re.IGNORECASE,
)


def request_needs_solar_data(messages, dashboard_context=None):
    """Conservative guard for questions that need retrieved solar timings."""
    latest_user = next(
        (message.get("content", "") for message in reversed(messages) if message.get("role") == "user"),
        "",
    )
    text = str(latest_user)
    if _SOLAR_DATA_TERM.search(text):
        if _GENERAL_EXPLANATION.search(text) and not _TIMING_INTENT.search(text):
            return False
        return bool(_TIMING_INTENT.search(text))
    if re.search(r"\b(?:tomorrow|today|yesterday|next day)\b", text, re.I):
        previous_text = " ".join(
            str(message.get("content", "")) for message in messages[:-1]
        )
        return bool(_SOLAR_DATA_TERM.search(previous_text))
    return False

SYSTEM_INSTRUCTIONS = """You are SunCast's concise astronomy assistant.
Use your general astronomy knowledge for conceptual questions. For factual
sunrise, sunset, solar noon, daylight-duration, golden-hour, blue-hour,
date-specific or date-comparison questions, call the appropriate SunCast tool
before stating any retrieved value. Never estimate or invent event times.
Treat tool results as the source of truth and say when an event/value is
unavailable. Include the returned local timezone when presenting times.
Ask a brief clarification when a location or date cannot be determined.
When the user says 'here', 'this location', or leaves the location unstated,
use the CURRENT DASHBOARD SELECTION below, if present. This selection is the
dashboard's current location/date and overrides any older location/date in the
conversation unless the user explicitly asks for another place or date. A
follow-up like 'tomorrow' means one calendar day after the current dashboard
date (or the latest explicit date if there is no dashboard selection). If no
location is available from the current selection or conversation, ask for it.
Do not imply a prior conversational location is the current dashboard selection.
Clearly distinguish retrieved data from general astronomy explanations."""


class ToolArgumentError(ValueError):
    """Raised when model-supplied arguments do not match a tool contract."""


def _redact_sensitive_text(value, api_key=None):
    text = str(value or "")
    if api_key:
        text = text.replace(api_key, "<redacted>")
    text = re.sub(r"(?i)\bsk-(?:proj|live|svc)?[-_A-Za-z0-9]{12,}\b", "<redacted>", text)
    text = re.sub(
        r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s'\",}]+",
        r"\1<redacted>",
        text,
    )
    return text


def _error_metadata(error):
    body = getattr(error, "body", None)
    body_error = body.get("error", body) if isinstance(body, dict) else {}
    if not isinstance(body_error, dict):
        body_error = {}
    return {
        "status_code": getattr(error, "status_code", None),
        "code": getattr(error, "code", None) or body_error.get("code"),
        "param": getattr(error, "param", None) or body_error.get("param"),
        "request_id": getattr(error, "request_id", None),
    }


def safe_provider_error_message(error):
    """Map SDK/network errors to actionable but non-sensitive chat text."""
    metadata = _error_metadata(error)
    status = metadata["status_code"]
    code = str(metadata["code"] or "").lower()
    error_type = type(error).__name__.lower()

    if status == 401:
        return "Groq rejected the API key. Check the configured key and restart SunCast."
    if status == 403:
        return "The Groq account or key does not have permission to use this API. Check its project access."
    if status == 400:
        return "Groq rejected this request. The server log has the request details for troubleshooting."
    if status == 404:
        return "The configured Groq model was not found or is unavailable to this account. Check GROQ_MODEL and model access."
    if status == 429 and any(
        marker in code
        for marker in ("insufficient_quota", "credit_balance_exhausted", "billing_hard_limit", "usage_limit")
    ):
        return "The Groq API account has no available credits or has reached its usage limit. Review your Groq usage, then try again."
    if status == 429:
        return "The Groq API rate limit was reached. Wait a moment and try again."
    if isinstance(status, int) and 500 <= status <= 599:
        return "The Groq service is temporarily unavailable. Please try again shortly."
    if "timeout" in error_type:
        return "The Groq request timed out. Please try again."
    if "connection" in error_type or "network" in error_type:
        return "SunCast could not connect to Groq. Check the server's network connection and try again."
    return "SunCast AI could not complete that request. Check the server log for details and try again."


def log_provider_failure(error, api_key=None):
    """Log structured API diagnostics and a traceback, without key/header data."""
    metadata = _error_metadata(error)
    message = _redact_sensitive_text(str(error), api_key)
    safe_error = RuntimeError(message)
    logger.error(
        "Groq request failed type=%s status_code=%s code=%s param=%s request_id=%s message=%s",
        type(error).__name__,
        metadata["status_code"],
        metadata["code"],
        metadata["param"],
        metadata["request_id"],
        message,
        exc_info=(type(error), safe_error, error.__traceback__),
    )
    return safe_provider_error_message(error)


def log_unexpected_failure(error, api_key=None):
    """Log a non-SDK failure without exposing credential material."""
    message = _redact_sensitive_text(str(error), api_key)
    safe_error = RuntimeError(message)
    logger.error(
        "Unexpected SunCast Groq failure type=%s message=%s",
        type(error).__name__,
        message,
        exc_info=(type(error), safe_error, error.__traceback__),
    )


def validate_tool_arguments(name, arguments):
    if name not in TOOL_NAMES:
        raise ToolArgumentError("Unknown tool.")
    if not isinstance(arguments, dict):
        raise ToolArgumentError("Tool arguments must be an object.")

    fields = {
        "get_sun_information": {"location", "date"},
        "compare_daylight": {"location", "date1", "date2"},
        "get_monthly_daylight": {"location", "year", "month"},
        "get_golden_hour": {"location", "date"},
    }[name]
    if set(arguments) != fields:
        raise ToolArgumentError("Tool arguments do not match the required fields.")

    location = arguments.get("location")
    if not isinstance(location, str) or not location.strip() or len(location) > 200:
        raise ToolArgumentError("Provide a valid location up to 200 characters.")
    cleaned = {"location": location.strip()}
    for field in fields - {"location"}:
        value = arguments[field]
        if field in {"date", "date1", "date2"}:
            if not isinstance(value, str) or not _DATE_PATTERN.fullmatch(value):
                raise ToolArgumentError(f"{field} must use YYYY-MM-DD format.")
            try:
                date.fromisoformat(value)
            except ValueError as error:
                raise ToolArgumentError(f"{field} is not a valid calendar date.") from error
            cleaned[field] = value
        else:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ToolArgumentError(f"{field} must be an integer.")
            if field == "year" and not 1 <= value <= 9999:
                raise ToolArgumentError("year must be from 1 through 9999.")
            if field == "month" and not 1 <= value <= 12:
                raise ToolArgumentError("month must be from 1 through 12.")
            cleaned[field] = value
    return cleaned


def _duration(seconds):
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        return None
    total_minutes = max(0, int(seconds)) // 60
    return f"{total_minutes // 60}h {total_minutes % 60}m"


def _daily_result(location, requested_date):
    place = geocode_location(location)
    if place is None:
        return None, {"ok": False, "error": "No matching location was found. Try adding a region or country."}
    data = get_sun_data(
        place["latitude"], place["longitude"], date.fromisoformat(requested_date)
    )
    return place, data


def _daily_fields(place, data):
    return {
        "location": place["display_name"],
        "date": data.get("date"),
        "timezone": data.get("tzid"),
        "sun_status": data.get("sun_status"),
        "sunrise": data.get("sunrise"),
        "sunset": data.get("sunset"),
        "solar_noon": data.get("solar_noon"),
        "daylight_seconds": data.get("day_length"),
        "daylight_duration": _duration(data.get("day_length")),
        "golden_hour": data.get("golden_hour"),
        "blue_hour": data.get("blue_hour"),
    }


def execute_tool(name, arguments):
    """Validate and execute a model-requested tool; return safe JSON data."""
    try:
        args = validate_tool_arguments(name, arguments)
        if name in {"get_sun_information", "get_golden_hour"}:
            place, data = _daily_result(args["location"], args["date"])
            if place is None:
                return data
            if name == "get_golden_hour":
                return {
                    "ok": True,
                    "location": place["display_name"],
                    "date": data.get("date"),
                    "timezone": data.get("tzid"),
                    "golden_hour": data.get("golden_hour"),
                }
            return {"ok": True, **_daily_fields(place, data)}

        place = geocode_location(args["location"])
        if place is None:
            return {"ok": False, "error": "No matching location was found. Try adding a region or country."}
        if name == "compare_daylight":
            first = get_sun_data(
                place["latitude"], place["longitude"], date.fromisoformat(args["date1"])
            )
            second = get_sun_data(
                place["latitude"], place["longitude"], date.fromisoformat(args["date2"])
            )
            first_length = first.get("day_length")
            second_length = second.get("day_length")
            valid = all(
                isinstance(value, (int, float)) and not isinstance(value, bool)
                for value in (first_length, second_length)
            )
            difference = int(second_length - first_length) if valid else None
            return {
                "ok": True,
                "location": place["display_name"],
                "timezone": first.get("tzid") or second.get("tzid"),
                "date1": {"date": first.get("date"), "daylight_seconds": first_length, "duration": _duration(first_length)},
                "date2": {"date": second.get("date"), "daylight_seconds": second_length, "duration": _duration(second_length)},
                "difference_date2_minus_date1_seconds": difference,
                "difference_date2_minus_date1": _duration(abs(difference)) if difference is not None else None,
                "date2_has_more_daylight": difference > 0 if difference is not None else None,
            }

        first_day, last_day = month_bounds(args["year"], args["month"])
        response = get_sun_range_data(
            place["latitude"], place["longitude"], first_day, last_day
        )
        days = response.get("days", [])
        values = [
            int(item["day_length"])
            for item in days
            if isinstance(item.get("day_length"), (int, float))
            and not isinstance(item.get("day_length"), bool)
        ]
        return {
            "ok": True,
            "location": place["display_name"],
            "year": args["year"],
            "month": args["month"],
            "timezone": response.get("tzid"),
            "available_day_count": len(days),
            "daily_values": [
                {
                    "date": item.get("date"),
                    "daylight_seconds": item.get("day_length"),
                    "daylight_duration": _duration(item.get("day_length")),
                    "sun_status": item.get("sun_status"),
                }
                for item in days
            ],
            "summary": {
                "average_daylight_seconds": round(mean(values)) if values else None,
                "average_daylight_duration": _duration(mean(values)) if values else None,
                "shortest_daylight_seconds": min(values) if values else None,
                "longest_daylight_seconds": max(values) if values else None,
            },
        }
    except ToolArgumentError as error:
        return {"ok": False, "error": str(error)}
    except requests.Timeout:
        return {"ok": False, "error": "The astronomy service timed out. Please try again."}
    except requests.RequestException:
        return {"ok": False, "error": "An astronomy service is temporarily unavailable."}
    except (KeyError, TypeError, ValueError, OverflowError):
        return {"ok": False, "error": "The astronomy service returned data that could not be processed."}


def _item_value(item, key, default=None):
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _chat_content(message):
    content = _item_value(message, "content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        chunks = [
            str(_item_value(part, "text", ""))
            for part in content
            if _item_value(part, "type") in {"text", "output_text"}
        ]
        return "\n".join(chunk for chunk in chunks if chunk).strip()
    return ""


def _dump_chat_message(message):
    if isinstance(message, dict):
        return message
    if hasattr(message, "model_dump"):
        return message.model_dump(exclude_none=True)
    dumped = {"role": _item_value(message, "role", "assistant")}
    content = _item_value(message, "content")
    if content is not None:
        dumped["content"] = content
    calls = _item_value(message, "tool_calls")
    if calls:
        dumped["tool_calls"] = [
            call.model_dump(exclude_none=True) if hasattr(call, "model_dump") else call
            for call in calls
        ]
    return dumped


def process_user_message(
    client,
    messages,
    dashboard_context=None,
    model=DEFAULT_MODEL,
    on_tool_activity=None,
    max_tool_rounds=MAX_TOOL_ROUNDS,
):
    """Run a Chat Completions turn and service local tool calls until final text."""
    if dashboard_context:
        context = (
            f"CURRENT DASHBOARD SELECTION: location={dashboard_context.get('location')}; "
            f"date={dashboard_context.get('date')}; timezone={dashboard_context.get('timezone')}."
        )
    else:
        context = "CURRENT DASHBOARD SELECTION: none."
    chat_messages = [
        {"role": "system", "content": f"{SYSTEM_INSTRUCTIONS}\n\n{context}"},
        *messages,
    ]
    needs_data = request_needs_solar_data(messages, dashboard_context)
    used_tool = False
    tool_failure = False

    for tool_round in range(max_tool_rounds + 1):
        completion = client.chat.completions.create(
            model=model,
            messages=chat_messages,
            tools=TOOLS,
            tool_choice="auto",
        )
        choices = _item_value(completion, "choices", []) or []
        if not choices:
            return "Groq returned an empty response. Please try again."
        assistant_message = _item_value(choices[0], "message")
        calls = _item_value(assistant_message, "tool_calls", []) or []
        if not calls:
            if needs_data and not used_tool:
                return (
                    "I need a verified SunCast lookup before reporting solar timings. "
                    "Please clarify the location and date, or try your question again."
                )
            if needs_data and tool_failure:
                return (
                    "I couldn't retrieve verified solar data for that request. "
                    "Please check the location and date, then try again."
                )
            text = _chat_content(assistant_message)
            return text or "I couldn't form a response. Please try asking again."
        if tool_round >= max_tool_rounds:
            return "I reached the astronomy lookup limit for this turn. Please narrow the request and try again."

        chat_messages.append(_dump_chat_message(assistant_message))
        for call in calls:
            call_id = _item_value(call, "id", "")
            function = _item_value(call, "function", {}) or {}
            name = _item_value(function, "name", "")
            if on_tool_activity:
                on_tool_activity(name)
            try:
                if name not in TOOL_NAMES:
                    result = {"ok": False, "error": "The requested tool is not available."}
                else:
                    arguments = json.loads(_item_value(function, "arguments", "{}"))
                    validated = validate_tool_arguments(name, arguments)
                    result = execute_tool(name, validated)
            except (json.JSONDecodeError, TypeError):
                result = {"ok": False, "error": "The tool arguments were not valid JSON."}
            except ToolArgumentError as error:
                result = {"ok": False, "error": str(error)}
            used_tool = True
            if isinstance(result, dict) and result.get("ok") is False:
                tool_failure = True
            chat_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": name,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )
    return "I couldn't complete the astronomy lookup. Please try again."
