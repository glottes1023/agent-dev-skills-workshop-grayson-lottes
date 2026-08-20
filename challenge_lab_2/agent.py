import logging
import os

import requests
from google import genai
from google.adk.agents import Agent
from google.adk.models import LlmResponse
from google.adk.models.lite_llm import LiteLlm
from google.cloud import modelarmor_v1
from google.genai import types as genai_types

GOOGLE_CLOUD_PROJECT = "qwiklabs-gcp-00-35788dc045a0"
GOOGLE_CLOUD_LOCATION = "us"
GOOGLE_MAPS_API_KEY = "AIzaSyA6Z5e_5ppgEgqoIyJfbDvMM596T1Cyac4"

# "gemini" (default, via Vertex AI) or "claude" (via LiteLLM, routed to
# Claude on Vertex AI Model Garden).
MODEL_PROVIDER = "gemini"
GEMINI_MODEL = "gemini-3.6-flash"
CLAUDE_MODEL_ID = "vertex_ai/claude-sonnet-4-5@20250929"
CLAUDE_VERTEX_LOCATION = "global"

CITY_CLASSIFIER_MODEL = "gemini-3.5-flash-lite"
MODEL_ARMOR_LOCATION = "us"
MODEL_ARMOR_TEMPLATE = (
    f"projects/{GOOGLE_CLOUD_PROJECT}/locations/{MODEL_ARMOR_LOCATION}"
    "/templates/weather-agent-safety"
)

NON_US_CITY_MESSAGE = (
    "Sorry, I can only help with weather for cities in the United States."
)
UNSAFE_REQUEST_MESSAGE = (
    "Sorry, I can't help with that request as it doesn't meet our safety "
    "guidelines."
)

os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "TRUE"
os.environ["GOOGLE_CLOUD_PROJECT"] = GOOGLE_CLOUD_PROJECT
os.environ["GOOGLE_CLOUD_LOCATION"] = GOOGLE_CLOUD_LOCATION

logger = logging.getLogger(__name__)


def _get_model():
    if MODEL_PROVIDER == "claude":
        return LiteLlm(
            model=CLAUDE_MODEL_ID,
            vertex_project=GOOGLE_CLOUD_PROJECT,
            vertex_location=CLAUDE_VERTEX_LOCATION,
        )
    return GEMINI_MODEL


def _text_response(text: str) -> LlmResponse:
    return LlmResponse(
        content=genai_types.Content(
            role="model", parts=[genai_types.Part(text=text)]
        )
    )


def _get_latest_user_text(llm_request) -> str | None:
    """Return the newest user-authored text, or None for a tool-result turn.

    before_model_callback fires on every model call in a turn, including
    the follow-up call made after tool results come back. Those follow-up
    calls carry function_response parts, not fresh user text, so they are
    skipped to avoid re-running the checks (and paying for another
    classifier call) twice per user turn.
    """
    if not llm_request.contents:
        return None
    last_content = llm_request.contents[-1]
    if last_content.role != "user" or not last_content.parts:
        return None
    texts = [part.text for part in last_content.parts if part.text]
    return " ".join(texts) if texts else None


def _log_user_request(callback_context, user_text: str) -> None:
    logger.info(
        "User request [invocation=%s, user=%s]: %s",
        callback_context.invocation_id,
        callback_context.user_id,
        user_text,
    )


def _check_us_city(user_text: str) -> LlmResponse | None:
    client = genai.Client(
        vertexai=True,
        project=GOOGLE_CLOUD_PROJECT,
        location=GOOGLE_CLOUD_LOCATION,
    )
    response = client.models.generate_content(
        model=CITY_CLASSIFIER_MODEL,
        contents=(
            "You screen requests for a US-only weather assistant. Does "
            "the following user message ask about a location that is a "
            'city in the United States? Reply with exactly one word: '
            '"YES" or "NO". If the message does not mention any '
            'location at all, reply "YES".\n\n'
            f"User message: {user_text}"
        ),
    )
    answer = (response.text or "").strip().upper()
    logger.info("US-city classifier verdict for %r: %s", user_text, answer)
    if answer.startswith("NO"):
        logger.warning("Blocked non-US-city request: %r", user_text)
        return _text_response(NON_US_CITY_MESSAGE)
    return None


def _check_request_safety(user_text: str) -> LlmResponse | None:
    client = modelarmor_v1.ModelArmorClient(
        client_options={
            "api_endpoint": (
                f"modelarmor.{MODEL_ARMOR_LOCATION}.rep.googleapis.com"
            )
        }
    )
    response = client.sanitize_user_prompt(
        request=modelarmor_v1.SanitizeUserPromptRequest(
            name=MODEL_ARMOR_TEMPLATE,
            user_prompt_data=modelarmor_v1.DataItem(text=user_text),
        )
    )
    match_state = response.sanitization_result.filter_match_state
    logger.info("Model Armor verdict for %r: %s", user_text, match_state)
    if match_state == modelarmor_v1.FilterMatchState.MATCH_FOUND:
        logger.warning(
            "Model Armor blocked request %r: %s",
            user_text,
            response.sanitization_result.filter_results,
        )
        return _text_response(UNSAFE_REQUEST_MESSAGE)
    return None


def chained_before_model_callback(
    callback_context, llm_request
) -> LlmResponse | None:
    """Log the request, then gate it on safety and US-city scope.

    Safety is checked before the (paid) city classifier call so an
    unsafe request is rejected without spending an extra model call.
    """
    user_text = _get_latest_user_text(llm_request)
    if not user_text:
        return None

    _log_user_request(callback_context, user_text)

    safety_response = _check_request_safety(user_text)
    if safety_response is not None:
        return safety_response

    return _check_us_city(user_text)


def log_model_response(callback_context, llm_response) -> None:
    if not llm_response.content or not llm_response.content.parts:
        logger.info(
            "Model response [invocation=%s]: <empty>",
            callback_context.invocation_id,
        )
        return

    parts_summary = []
    for part in llm_response.content.parts:
        if part.text:
            parts_summary.append(part.text)
        elif part.function_call:
            parts_summary.append(
                f"<tool_call {part.function_call.name}"
                f"({part.function_call.args})>"
            )

    logger.info(
        "Model response [invocation=%s]: %s",
        callback_context.invocation_id,
        " ".join(parts_summary),
    )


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
    before_model_callback=chained_before_model_callback,
    after_model_callback=log_model_response,
)
