import logging
import os
import re

import requests
from google.adk.agents import Agent, LoopAgent, SequentialAgent
from google.adk.models import LlmResponse
from google.adk.tools import AgentTool, exit_loop, google_search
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

MODEL_ARMOR_LOCATION = "us"

MODEL_ARMOR_TEMPLATE = (
    f"projects/{GOOGLE_CLOUD_PROJECT}/locations/{MODEL_ARMOR_LOCATION}"
    "/templates/weather-agent-safety"
)

MAX_RESPONSE_REVISIONS = 3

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
        # Imported lazily so the "gemini" path (used in deployment)
        # doesn't require google-adk[extensions] -- that extra pulls in
        # litellm, which pins pydantic to a version that conflicts with
        # the exact-match pin deploy.py needs for cloudpickle.
        from google.adk.models.lite_llm import LiteLlm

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
    follow-up calls made after tool results come back. Those follow-up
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
    """Log the request, then gate it on safety with Model Armor."""
    user_text = _get_latest_user_text(llm_request)
    if not user_text:
        return None

    _log_user_request(callback_context, user_text)

    return _check_request_safety(user_text)


def log_model_response(callback_context, llm_response) -> None:
    if not llm_response.content or not llm_response.content.parts:
        logger.info(
            "%s response [invocation=%s]: <empty>",
            callback_context.agent_name,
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
        "%s response [invocation=%s]: %s",
        callback_context.agent_name,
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
    headers = {"User-Agent": "adk-disaster-response-agent-challenge-lab-6"}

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


def get_directions(origin: str, destination: str) -> dict:
    """Get driving directions between two places using the Google Maps
    Directions API, for suggesting a safe route out of a disaster area.

    Args:
        origin: Starting location, e.g. "Seattle, WA" or a street address.
        destination: Destination location, e.g. "Portland, OR" or a
            nearby shelter address.

    Returns:
        A dict with status "success" and route summary/steps, or status
        "error" and an error_message.
    """
    try:
        resp = requests.get(
            "https://maps.googleapis.com/maps/api/directions/json",
            params={
                "origin": origin,
                "destination": destination,
                "key": GOOGLE_MAPS_API_KEY,
            },
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()

        if data.get("status") != "OK" or not data.get("routes"):
            return {
                "status": "error",
                "error_message": f"No route found from {origin} to "
                f"{destination} (Google status: {data.get('status')}).",
            }

        leg = data["routes"][0]["legs"][0]
        steps = [
            {
                "instruction": re.sub(r"<[^>]+>", "", step["html_instructions"]),
                "distance": step["distance"]["text"],
            }
            for step in leg["steps"]
        ]
        return {
            "status": "success",
            "start_address": leg["start_address"],
            "end_address": leg["end_address"],
            "total_distance": leg["distance"]["text"],
            "total_duration": leg["duration"]["text"],
            "steps": steps,
        }
    except requests.RequestException as e:
        return {"status": "error", "error_message": str(e)}
    except (KeyError, IndexError) as e:
        return {
            "status": "error",
            "error_message": f"Unexpected Directions API response format: {e}",
        }


weather_agent = Agent(
    name="weather_agent",
    model=_get_model(),
    description="""Provides real-time weather alerts and forecasts for
    cities in the United States.""",
    instruction="""You are a helpful weather assistant. When asked about
    the weather or a weather alert for a US city, first call get_lat_lon
    with the city and state to find its coordinates, then call
    get_weather with those coordinates to fetch the current forecast
    from the National Weather Service. Summarize the forecast in a
    clear, concise way, calling out any severe conditions. If a tool
    returns status 'error', say what went wrong.""",
    tools=[get_lat_lon, get_weather],
)


search_agent = Agent(
    name="search_agent",
    model=GEMINI_MODEL,
    description="""Provides real-time news alerts and general-knowledge
    answers by searching the web with Google Search.""",
    instruction="""You are a helpful research assistant. Use the
    google_search tool to find current, accurate information about the
    news, disasters, or events the user is asking about, then summarize
    the answer concisely and cite what you found.""",
    tools=[google_search],
)

routes_agent = Agent(
    name="routes_agent",
    model=_get_model(),
    description="""Suggests routes to safety by looking up directions
    between two locations with the Google Maps Directions API.""",
    instruction="""You are a route-safety assistant for disaster
    response. When asked for a safe route or evacuation directions from
    one place to another, call get_directions with the origin and
    destination the user described. Summarize the total distance,
    estimated duration, and the turn-by-turn directions in plain
    language. If a tool returns status 'error', say what went wrong and
    suggest the user contact local emergency services for evacuation
    guidance.""",
    tools=[get_directions],
)

qa_agent = Agent(
    name="qa_agent",
    model=_get_model(),
    description="""Answers general questions about disaster
    preparedness and safety from its own knowledge.""",
    instruction="""You are a disaster-preparedness expert. Answer the
    user's general questions about emergency preparedness, safety
    procedures, and what to do before, during, and after a disaster
    (e.g. earthquake, hurricane, wildfire, flood), using your own
    knowledge. Be clear, accurate, and reassuring. If the question
    actually needs real-time weather, real-time news, or specific route
    directions, say so instead of guessing -- that is handled by a
    different specialist.""",
)

routing_agent = Agent(
    name="disaster_response_coordinator",
    model=_get_model(),
    description="""Coordinates real-time weather alerts, news alerts,
    safe-route suggestions, and disaster-preparedness Q&A for FEMA
    disaster response, and does not answer from its own knowledge.""",
    instruction="""You are the coordinator for a FEMA disaster-response
    assistant. You can help with:

    - Real-time weather alerts and forecasts for US cities.
    - Real-time news alerts about disasters and emergencies.
    - Suggested routes to safety between two locations.
    - General disaster-preparedness and safety questions.

    You do not answer from your own knowledge; delegate to the right
    tool for every request:

    - For weather questions or alerts, call weather_agent.
    - For news or current-events questions, call search_agent.
    - For a request for a route, directions, or way to safety, call
      routes_agent.
    - For general disaster-preparedness or safety knowledge questions,
      call qa_agent.

    Pass the user's request to the appropriate tool and relay its
    answer back to the user. If someone asks what you can do, describe
    the capabilities above.""",
    tools=[
        AgentTool(agent=weather_agent),
        AgentTool(agent=search_agent),
        AgentTool(agent=routes_agent),
        AgentTool(agent=qa_agent),
    ],
    output_key="draft_response",
    before_model_callback=chained_before_model_callback,
    after_model_callback=log_model_response,
)

response_critic_agent = Agent(
    name="response_critic_agent",
    model=_get_model(),
    description="""Reviews a draft response for validity, clarity, and
    quality, and either approves it or requests revisions.""",
    instruction="""You are a meticulous response reviewer for a
    disaster-response assistant. Review this draft response:

    {draft_response}

    Check that it is: factually consistent with any information it
    cites, well-written with correct grammar, and easy to understand for
    a general audience who may be under stress. If it meets all of
    these, call the exit_loop tool and say nothing else. Otherwise, do
    not call exit_loop -- instead respond with specific, actionable
    feedback on what to fix.""",
    tools=[exit_loop],
    output_key="response_feedback",
    after_model_callback=log_model_response,
)

response_refiner_agent = Agent(
    name="response_refiner_agent",
    model=_get_model(),
    description="""Revises a draft response to address reviewer
    feedback.""",
    instruction="""You are an editor for a disaster-response assistant.
    Revise this draft response:

    {draft_response}

    to address this feedback from the reviewer:

    {response_feedback}

    Keep all of the factual content, but improve clarity and quality
    where the feedback asks for it. Output only the revised response,
    with no preamble.""",
    output_key="draft_response",
    after_model_callback=log_model_response,
)


response_refinement_loop = LoopAgent(
    name="response_refinement_loop",
    description="""Iteratively critiques and refines the draft response
    until it's approved or a revision limit is reached.""",
    sub_agents=[response_critic_agent, response_refiner_agent],
    max_iterations=MAX_RESPONSE_REVISIONS,
)


root_agent = SequentialAgent(
    name="fema_disaster_response_agent",
    description="""A FEMA disaster-response assistant that provides
    real-time weather and news alerts, suggests routes to safety, and
    answers disaster-preparedness questions, with every response
    reviewed for quality before it's returned.""",
    sub_agents=[routing_agent, response_refinement_loop],
)
