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

## Challenge Lab 4 — Trip Planner Workflow Agent

Extends Challenge Lab 3's coordinator pattern with a workflow agent for
a multi-step task: planning a trip. `trip_planner_pipeline` is a
`SequentialAgent` with two stages:

1. `gather_info_agent`, a `ParallelAgent` that runs `weather_agent` and
   `search_agent` concurrently (forecast lookup and activity search
   don't depend on each other) and writes their results to session
   state (`weather_forecast`, `search_result`).
2. `packing_list_refinement_loop`, a `LoopAgent` (max 3 iterations) that
   alternates a generator agent (drafts/revises a packing list from the
   state above) and a critic agent, which either calls the `exit_loop`
   tool once the list adequately covers the forecast, or writes feedback
   back to state for the next revision.

`root_agent` (`coordinator_agent`) ties it together with three
`AgentTool`s: `weather_agent` and `search_agent` for quick one-off
questions (same as Lab 3), plus `trip_planner_pipeline` for full
trip-planning requests. See `challenge_lab_4/agent.py`.

### Testing the agent

There's no automated test suite for this lab either — test it
interactively with `adk web`:

```
adk web
```

Open the local URL it prints, select `challenge_lab_4`, and try prompts
that route to each path:

- **One-off weather / search** — e.g. "What's the weather in Denver,
  CO?" or "Who won the last Super Bowl?" — should behave like Lab 3,
  answered directly via a single agent tool call.
- **Trip planning** — e.g. "I'm going to Denver, CO for 3 days of
  hiking — help me pack" — the coordinator should call
  `trip_planner_pipeline`.

For the trip-planning case, check the "Trace" / event view (or terminal
output) to see the full workflow: `weather_agent` and `search_agent`
running in parallel first, then the generator/critic loop alternating —
look for `packing_list_generator_agent` producing a draft, followed by
`packing_list_critic_agent` either requesting a revision or calling
`exit_loop` to approve it and end the loop.

## Challenge Lab 5 — Deployed Search Agent

A minimal, single-agent version of Challenge Lab 3's `search_agent` —
answers general-knowledge questions with the built-in `google_search`
tool — deployed to Vertex AI Agent Engine instead of run locally. See
`challenge_lab_5/agent.py` for the agent definition and
`challenge_lab_5/deploy.py` for the deployment script.

### Deploying

```
cd challenge_lab_5
python deploy.py
```

This wraps `root_agent` in an `AdkApp`, runs one local test query, then
calls `client.agent_engines.create(...)` to deploy it to Agent Engine in
`us-central1`, and finally re-runs the same test query against the
deployed instance. The `requirements` in `deploy.py` are pinned to match
the local `google-adk` / `google-cloud-aiplatform` / `pydantic` /
`cloudpickle` versions exactly — a version mismatch between the local
and deployed environments breaks deserialization of the agent object.

Deploying requires a Cloud Storage staging bucket (`STAGING_BUCKET` in
`deploy.py`); create it once with:

```
gcloud storage buckets create gs://<PROJECT_ID>-agent-engine-staging --location=us-central1
```

![Agent Engine Playground showing the deployed search agent answering a
question about an upcoming UFC event](challenge_lab_5/playground-screenshot.png)

## Challenge Lab 6 — FEMA Disaster Response Agent (Final Project)

A proof-of-concept disaster-response assistant, built for a FEMA
stakeholder ask: real-time weather and news alerts, suggested routes to
safety, logged interactions, input validation that refuses off-mission
requests, and response quality review. See `challenge_lab_6/agent.py`.

`root_agent` is a `SequentialAgent` with two stages, so every response
(not just one workflow path) passes through the quality gate:

1. `disaster_response_coordinator` — the entry point. Describes its own
   capabilities and delegates to four specialist `AgentTool`s:
   `weather_agent` (reused from Challenge Lab 1), `search_agent` (web
   search, framed for disaster/news alerts), `routes_agent` (a new
   `get_directions` tool against the Google Maps Directions API for
   safe-route suggestions), and `qa_agent` (a tool-less agent for
   general disaster-preparedness questions). Its `before_model_callback`
   logs every user turn, then runs Model Armor for unsafe content
   (reusing the Challenge Lab 2 template). Its `after_model_callback`
   logs the response.
2. `response_refinement_loop` — a `LoopAgent` (max 3 iterations) that
   alternates `response_critic_agent` (reviews the draft for accuracy,
   clarity, and grammar; calls `exit_loop` once it's good, otherwise
   writes feedback) and `response_refiner_agent` (revises the draft to
   address that feedback). The critic runs first each iteration so an
   already-good draft is approved without an unnecessary rewrite.

### Testing the agent

There's no automated test suite for this lab either — test it
interactively with `adk web`:

```
adk web
```

Open the local URL it prints, select `challenge_lab_6`, and try prompts
that route to each specialist:

- **Weather alert** — e.g. "What's the weather in Miami, FL?"
- **News alert** — e.g. "What's the latest news on the wildfire near Los
  Angeles?"
- **Route to safety** — e.g. "What's a safe route from Tampa, FL to
  Atlanta, GA?"
- **Preparedness Q&A** — e.g. "What should be in an emergency kit?"
- **Combined request** — e.g. "There's a hurricane approaching Tampa,
  FL. What's the current weather there, and what's a safe route to
  Atlanta, GA?" — should call both `weather_agent` and `routes_agent`
  in the same turn and merge both into one response.

Check the terminal for the callback logging: a `User request` line for
every turn, a `Model Armor verdict` line for the input-validation gate,
a `disaster_response_coordinator response` line for the initial draft,
and `response_critic_agent response` / `response_refiner_agent
response` lines for each pass of the quality loop. On a normal request
the critic typically approves the first draft (calls `exit_loop`
immediately, no refiner line); the refiner only shows up when the
critic requests a revision.

### Deploying

Same pattern as Challenge Lab 5 — `challenge_lab_6/deploy.py` wraps
`root_agent` in an `AdkApp` and deploys it to Agent Engine with
requirements pinned to the local environment:

```
cd challenge_lab_6
python deploy.py
```

Requires the same Cloud Storage staging bucket as Challenge Lab 5 (see
that lab's Deploying section) — `gs://<PROJECT_ID>-agent-engine-staging`.


![Agent Engine Playground showing the deployed disaster response agent
answering a combined weather-and-route question](challenge_lab_6/playground-screenshot-1.png)

![Agent Engine Playground showing the deployed disaster response agent
answering a second test prompt](challenge_lab_6/playground-screenshot-2.png)
