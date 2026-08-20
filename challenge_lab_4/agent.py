import os

import requests
from google.adk.agents import Agent, LoopAgent, ParallelAgent, SequentialAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.tools import AgentTool, exit_loop, google_search

GOOGLE_CLOUD_PROJECT = "qwiklabs-gcp-00-35788dc045a0"
GOOGLE_CLOUD_LOCATION = "us"
GOOGLE_MAPS_API_KEY = "AIzaSyA6Z5e_5ppgEgqoIyJfbDvMM596T1Cyac4"

# "gemini" (default, via Vertex AI) or "claude" (via LiteLLM, routed to
# Claude on Vertex AI Model Garden).
MODEL_PROVIDER = "gemini"
GEMINI_MODEL = "gemini-3.6-flash"
CLAUDE_MODEL_ID = "vertex_ai/claude-sonnet-4-5@20250929"
CLAUDE_VERTEX_LOCATION = "global"

MAX_PACKING_LIST_REVISIONS = 3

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


weather_agent = Agent(
    name="weather_agent",
    model=_get_model(),
    description="""Provides real-time weather updates for cities in the
    United States.""",
    instruction="""You are a helpful weather assistant. When asked about
    the weather in a US city, first call get_lat_lon with the city and
    state to find its coordinates, then call get_weather with those
    coordinates to fetch the current forecast from the National Weather
    Service. Summarize the forecast in a friendly, concise way. If a tool
    returns status 'error', say what went wrong.""",
    tools=[get_lat_lon, get_weather],
    output_key="weather_forecast",
)

# The built-in google_search tool only works with Gemini models, so this
# agent always uses Gemini regardless of MODEL_PROVIDER.
search_agent = Agent(
    name="search_agent",
    model=GEMINI_MODEL,
    description="""Answers general-knowledge questions, including finding
    things to do in a city, by searching the web with Google Search.""",
    instruction="""You are a helpful research assistant. Use the
    google_search tool to find current, accurate information for the
    request, then summarize the answer concisely.""",
    tools=[google_search],
    output_key="search_result",
)

# Runs the forecast lookup and the activity search concurrently, since
# neither depends on the other's result.
gather_info_agent = ParallelAgent(
    name="gather_info_agent",
    description="""Concurrently gathers the weather forecast and local
    activity ideas for a trip.""",
    sub_agents=[weather_agent, search_agent],
)

packing_list_generator_agent = Agent(
    name="packing_list_generator_agent",
    model=_get_model(),
    description="""Drafts a packing list for a trip based on the weather
    forecast and planned activities.""",
    instruction="""You are a packing list assistant. Draft a packing list
    for the user's trip based on:

    Weather forecast:
    {weather_forecast}

    Local activities / points of interest:
    {search_result}

    Group items by category (clothing, gear, essentials).

    Reviewer feedback from a previous draft, if any: {packing_list_feedback?}

    If feedback is present above, revise your previous packing list to
    address it. Otherwise produce a fresh packing list. Output only the
    packing list, with no preamble.""",
    output_key="packing_list",
)

packing_list_critic_agent = Agent(
    name="packing_list_critic_agent",
    model=_get_model(),
    description="""Reviews the draft packing list against the weather
    forecast and either approves it or requests revisions.""",
    instruction="""You are a meticulous packing list reviewer. Compare
    this packing list:

    {packing_list}

    against this weather forecast:

    {weather_forecast}

    If the packing list adequately covers the forecasted temperature
    range, precipitation, and wind, call the exit_loop tool and say
    nothing else. Otherwise, do not call exit_loop — instead respond
    with specific, actionable feedback on what to add or change.""",
    tools=[exit_loop],
    output_key="packing_list_feedback",
)

# Alternates generator and critic until the critic approves (exit_loop)
# or the revision cap is hit.
packing_list_refinement_loop = LoopAgent(
    name="packing_list_refinement_loop",
    description="""Iteratively drafts and reviews the packing list until
    it's approved or a revision limit is reached.""",
    sub_agents=[packing_list_generator_agent, packing_list_critic_agent],
    max_iterations=MAX_PACKING_LIST_REVISIONS,
)

# Gathers info before refining the packing list, since the packing list
# depends on the forecast and activities being available first.
trip_planner_pipeline = SequentialAgent(
    name="trip_planner_pipeline",
    description="""Plans a trip end-to-end: gathers the weather forecast
    and local activities for a US city, then drafts and refines a packing
    list tailored to both.""",
    sub_agents=[gather_info_agent, packing_list_refinement_loop],
)

root_agent = Agent(
    name="coordinator_agent",
    model=_get_model(),
    description="""Routes user requests to the right specialist agent or
    workflow.""",
    instruction="""You are a coordinator that answers user requests by
    delegating to specialist tools; you do not answer from your own
    knowledge.

    - For a one-off question about the current weather or forecast in a
      US city, call the weather_agent tool.
    - For a one-off general-knowledge or current-events question, call
      the search_agent tool.
    - For a request to plan a trip (packing list, what to bring, trip
      prep) for a US city, call the trip_planner_pipeline tool, which
      gathers the forecast and local activities and drafts a reviewed
      packing list.

    Pass the user's request to the appropriate tool and relay its answer
    back to the user.

    If the user asks a one off question that doesn't pertain to anything
    above, feel free to answer to the best of your ability.""",
    tools=[
        AgentTool(agent=weather_agent),
        AgentTool(agent=search_agent),
        AgentTool(agent=trip_planner_pipeline),
    ],
)
