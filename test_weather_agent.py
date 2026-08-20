import asyncio

import pytest
from google.adk.runners import InMemoryRunner
from google.genai import types

from challenge_lab_1.agent import root_agent

APP_NAME = "weather_agent_test"
USER_ID = "test_user"

CITIES = [
    ("Washington", "DC"),
    ("Seattle", "WA"),
    ("Chicago", "IL"),
    ("Miami", "FL"),
    ("Denver", "CO"),
]


async def _run_agent(city: str, state: str):
    runner = InMemoryRunner(agent=root_agent, app_name=APP_NAME)
    session = await runner.session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID
    )
    message = types.Content(
        role="user",
        parts=[types.Part(text=f"What's the weather in {city}, {state}?")],
    )

    tool_responses = {}
    final_text = ""
    async for event in runner.run_async(
        user_id=USER_ID, session_id=session.id, new_message=message
    ):
        for func_response in event.get_function_responses():
            tool_responses[func_response.name] = func_response.response
        if event.is_final_response() and event.content:
            final_text = "".join(
                part.text or "" for part in event.content.parts or []
            )

    return tool_responses, final_text


@pytest.mark.parametrize("city,state", CITIES)
def test_weather_agent_returns_forecast(city, state):
    tool_responses, final_text = asyncio.run(_run_agent(city, state))

    assert (
        "get_lat_lon" in tool_responses
    ), f"get_lat_lon was never called for {city}, {state}"
    assert tool_responses["get_lat_lon"]["status"] == "success", (
        f"get_lat_lon failed for {city}, {state}: "
        f"{tool_responses['get_lat_lon']}"
    )

    assert (
        "get_weather" in tool_responses
    ), f"get_weather was never called for {city}, {state}"
    assert tool_responses["get_weather"]["status"] == "success", (
        f"get_weather failed for {city}, {state}: "
        f"{tool_responses['get_weather']}"
    )

    assert (
        final_text.strip()
    ), f"Agent returned no final response text for {city}, {state}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
