# SunCast

SunCast displays sunrise, sunset, daylight duration, solar noon, golden-hour and
blue-hour times, plus interactive views of the local sun timeline and daylight
changes through a selected month.

## Run locally

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

## Groq API key setup

Create a Groq API key in your Groq console, then place it in the local
`.streamlit/secrets.toml` file:

```toml
GROQ_API_KEY = "your-groq-api-key-here"
GROQ_MODEL = "openai/gpt-oss-20b"
```

Alternatively, set `GROQ_API_KEY` and optionally `GROQ_MODEL` in the server's
environment. SunCast checks environment variables first, then Streamlit
secrets. `.streamlit/secrets.toml` and `.env` are ignored by Git; never commit
either file. The default model is `openai/gpt-oss-20b`.

## SunCast AI Assistant

The chat uses the official OpenAI Python SDK as an HTTP client for Groq's
OpenAI-compatible Chat Completions API. The model can choose from four
JSON-schema function tools. SunCast runs each requested function locally,
returns the structured result with the matching `tool_call_id`, and lets the
model write a concise answer. Repeated tool calls are supported with a
five-round limit.
The assistant receives the dashboard's currently selected location, date and
timezone as context, so short follow-ups such as “What about tomorrow?” use the
current selection unless you name another place or date.

Example questions:

- “When is sunrise and sunset in Kyoto tomorrow?”
- “How much daylight does the current location have next Friday?”
- “Compare daylight here on June 1 and June 21.”
- “Show me the daily daylight duration for October in Reykjavík.”
- “What causes blue hour?”

Use **City or location** to search worldwide, then select a date and choose
**Get Sun Information**. SunCast resolves the place with OpenStreetMap's public
Nominatim search API and passes the returned latitude and longitude to the
Sunrise-Sunset API v2. Results include the resolved display name and coordinates.

Nominatim requests use a descriptive `SunCast/1.0` User-Agent, are limited to
one uncached request per second per running app process, and successful lookups
are cached for one hour to avoid repeat requests. No API key is needed. Please
keep this usage within the [Nominatim usage policy](https://operations.osmfoundation.org/policies/nominatim/),
especially if deploying the app for many users.

## Dependencies

- Streamlit: application UI
- Requests: Nominatim and Sunrise-Sunset HTTP calls
- Plotly: interactive timeline and daylight charts
- OpenAI Python SDK: Groq-compatible Chat Completions HTTP client
- Groq: hosted chat completions and tool calls

Location search depends on Nominatim's public service and internet access. The
best match is selected when a search returns multiple places; adding a country
or region to the query can make the result more precise.

Sunrise-Sunset API v2 returns local ISO-8601 event timestamps, twilight phases,
golden/blue-hour intervals, and nullable events for unusual polar conditions.
Monthly comparison requests fetch a whole calendar month in one API request and
cache the result for one day. Timeline and daylight calculations use the returned
timezone, including local daylight-saving transitions.
