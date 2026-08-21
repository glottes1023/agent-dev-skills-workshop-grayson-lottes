import os

import requests
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm

GOOGLE_CLOUD_PROJECT = "qwiklabs-gcp-00-35788dc045a0"
GOOGLE_CLOUD_LOCATION = "us"
GOOGLE_MAPS_API_KEY = "AIzaSyA6Z5e_5ppgEgqoIyJfbDvMM596T1Cyac4"

# "gemini" (default, via Vertex AI) or "claude" (via LiteLLM, routed to
# Claude on Vertex AI Model Garden).
MODEL_PROVIDER = "gemini"
GEMINI_MODEL = "gemini-3.6-flash"
CLAUDE_MODEL_ID = "vertex_ai/claude-sonnet-4-5@20250929"
CLAUDE_VERTEX_LOCATION = "global"

os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "TRUE"
os.environ["GOOGLE_CLOUD_PROJECT"] = GOOGLE_CLOUD_PROJECT
os.environ["GOOGLE_CLOUD_LOCATION"] = GOOGLE_CLOUD_LOCATION


def _get_model():
    if MODEL_PROVIDER == "claude":
        return LiteLlm(
            model=CLAUDE_MODEL_ID,
            vertex_project=GOOGLE_CLOUD_PROJECT,
            vertex_location=CLAUDE_VERTEX_LOCATION,
        )
    return GEMINI_MODEL


def get_lat_lon(city: str, state: str) -> dict:
    """Look up the lat/lon of a US city using the Google Maps Geocoding API.

    Args:
        city: The city name, e.g. "Seattle".
        state: The two-letter US state abbreviation, e.g. "WA".

    Returns:
        A dict with status "success" and latitude/longitude, or status "error"
        and an error_message.
    """
    try:
        resp = requests.get(
            "https://maps.googleapis.com/maps/api/geocode/json",
            params={
                "address": f"{city}, {state}, USA",
                "key": GOOGLE_MAPS_API_KEY,
            },
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()

        if data.get("status") != "OK" or not data.get("results"):
            return {
                "status": "error",
                "error_message": f"No location found for {city}, {state} "
                f"(Google status: {data.get('status')}).",
            }

        result = data["results"][0]
        location = result["geometry"]["location"]
        return {
            "status": "success",
            "latitude": location["lat"],
            "longitude": location["lng"],
            "matched_address": result["formatted_address"],
        }
    except requests.RequestException as e:
        return {"status": "error", "error_message": str(e)}


def get_weather(latitude: float, longitude: float) -> dict:
    """Get the current weather forecast for a US location from the NWS.

    Args:
        latitude: Latitude of the location.
        longitude: Longitude of the location.

    Returns:
        A dict with status "success" and a list of forecast periods, or status
        "error" and an error_message.
    """
    headers = {"User-Agent": "adk-weather-agent-challenge-lab-1"}

    try:
        points_resp = requests.get(
            f"https://api.weather.gov/points/{latitude},{longitude}",
            headers=headers,
            timeout=10,
        )
        points_resp.raise_for_status()
        forecast_url = points_resp.json()["properties"]["forecast"]

        forecast_resp = requests.get(forecast_url, headers=headers, timeout=10)
        forecast_resp.raise_for_status()
        periods = forecast_resp.json()["properties"]["periods"]

        return {
            "status": "success",
            "forecast": [
                {
                    "name": period["name"],
                    "temperature": (
                        f"{period['temperature']}°{period['temperatureUnit']}"
                    ),
                    "shortForecast": period["shortForecast"],
                    "windSpeed": period["windSpeed"],
                    "windDirection": period["windDirection"],
                }
                for period in periods[:4]
            ],
        }
    except requests.RequestException as e:
        return {"status": "error", "error_message": str(e)}
    except (KeyError, IndexError) as e:
        return {
            "status": "error",
            "error_message": f"Unexpected NWS response format: {e}",
        }


root_agent = Agent(
    name="weather_agent",
    model=_get_model(),
    description="""Provides real-time weather updates for cities in the
    United States.""",
    instruction="""You are a helpful weather assistant. When the user asks
    about the weather in a US city, first call get_lat_lon with the city
    and state to find its coordinates, then call get_weather with those
    coordinates to fetch the current forecast from the National Weather
    Service. Summarize the forecast in a friendly, concise way. If a tool
    returns status 'error', tell the user what went wrong.""",
    tools=[get_lat_lon, get_weather],
)
