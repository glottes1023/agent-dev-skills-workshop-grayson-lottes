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

### Testing manually in the Agent Engine Playground

1. In the Cloud Console, search for "agent engine" (or open the
   **Agent Platform** product directly), then click **Deployments** under
   the **Scale** section in the left nav.
2. Click the deployed agent (display name **"Google Search Agent"**).
3. Open the **Playground** tab.
4. Type a question that needs a web search, e.g. "when is the next UFC
   fight and who is on the card?", and send it.

The agent should call `google_search` and return a grounded, current
answer, the same as it does locally via `adk web`. The **Sessions**,
**Trace**, and **Logs** panels on the same page let you inspect the
underlying tool calls and model events for that turn.

![Agent Engine Playground showing the deployed search agent answering a
question about an upcoming UFC event](challenge_lab_5/playground-screenshot.png)
