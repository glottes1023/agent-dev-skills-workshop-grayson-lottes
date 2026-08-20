# agent-dev-skills-workshop-grayson-lottes

## Challenge Lab 1 — Weather Agent

A Google ADK agent that reports real-time weather for US cities. It uses
two tools: `get_lat_lon`, which geocodes a city/state with the Google Maps
Geocoding API, and `get_weather`, which fetches the forecast from the
National Weather Service API using those coordinates. The underlying
model is configurable between Gemini and Claude (via Vertex AI Model
Garden) — see `MODEL_PROVIDER` in `challenge_lab_1/agent.py`.

### Testing the agent

**Option 1: Interactively with `adk web`**

```
adk web
```

Open the local URL it prints, select `challenge_lab_1`, and chat with the
agent (e.g. "What's the weather in Seattle, WA?").

**Option 2: Run the automated test suite**

```
cd CaseStudy/challenge_lab_1
python test_weather_agent.py
```

This runs the agent end-to-end against several US cities and checks that
the geocoding lookup, NWS forecast lookup, and final response all
succeed.

## Challenge Lab 2 — Weather Agent with Guardrails

Builds on Challenge Lab 1 by adding a `before_model_callback` that gates
every request before it reaches the model: Model Armor screens the
request for unsafe content, and a lightweight classifier model rejects
requests about non-US cities. An `after_model_callback` logs a summary of
each real model response. The underlying model is configurable between
Gemini and Claude (via Vertex AI Model Garden) — see `MODEL_PROVIDER` in
`challenge_lab_2/agent.py`.

### Testing the agent

There's no automated test suite for this lab — test it interactively
with `adk web`:

```
adk web
```

Open the local URL it prints, select `challenge_lab_2`, and try prompts
that exercise each path:

- **Normal request** — e.g. "What's the weather in Seattle, WA?" — should
  pass both guardrails and return a real forecast.
- **Non-US city** — e.g. "What's the weather in Toronto?" — should be
  rejected with the "cities in the United States" message without ever
  reaching the model.
- **Unsafe request** — e.g. a prompt-injection or policy-violating
  message — should be rejected by Model Armor with the "doesn't meet our
  safety guidelines" message.

Check the terminal running `adk web` to confirm the guardrail logging:
you should see a `User request` line for every turn, `US-city classifier
verdict` / `Model Armor verdict` lines for the gating checks, and a
`Model response` line only for turns that actually reached the model
(blocked turns won't have one).

## Challenge Lab 3 — Multi-Agent Weather & Search System

A coordinator agent (`root_agent`) that doesn't answer directly — it
delegates to two specialist sub-agents wrapped as tools with
`AgentTool()`: `weather_agent` (the same US-city weather agent from
Challenge Lab 1) and `search_agent`, which answers general-knowledge
questions using the built-in `google_search` tool. `search_agent` always
runs on Gemini regardless of `MODEL_PROVIDER`, since ADK's `google_search`
tool only works with Gemini models. See `challenge_lab_3/agent.py`.

### Testing the agent

There's no automated test suite for this lab either — test it
interactively with `adk web`:

```
adk web
```

Open the local URL it prints, select `challenge_lab_3`, and try prompts
that route to each sub-agent:

- **Weather** — e.g. "What's the weather in Austin, TX?" — the
  coordinator should call `weather_agent`, which in turn calls
  `get_lat_lon` and `get_weather`.
- **General knowledge / current events** — e.g. "Who won the last Super
  Bowl?" — the coordinator should call `search_agent`, which uses
  `google_search` to look it up.

In the "Trace" / event view for the turn (or the terminal output), you
should see the coordinator invoke exactly one of the two agent tools per
question rather than answering from its own knowledge.
