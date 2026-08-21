"""Deploys the FEMA disaster-response agent (challenge_lab_6/agent.py) to
Agent Engine.

Usage:
    python deploy.py
"""

import asyncio

import vertexai
from vertexai import agent_engines, types

from agent import GOOGLE_CLOUD_PROJECT, root_agent

# Region the Agent Engine resource itself lives in.
AGENT_ENGINE_LOCATION = "us-central1"
# Region the deployed agent's model calls are routed to.
MODEL_LOCATION = "global"
STAGING_BUCKET = f"gs://{GOOGLE_CLOUD_PROJECT}-agent-engine-staging"
USER_ID = "challenge-lab-6-user"
TEST_MESSAGE = "What can you help me with?"

client = vertexai.Client(project=GOOGLE_CLOUD_PROJECT, location=AGENT_ENGINE_LOCATION)
app = agent_engines.AdkApp(agent=root_agent)


async def _stream(agent, message: str) -> None:
    async for event in agent.async_stream_query(user_id=USER_ID, message=message):
        print(event)


def main() -> None:
    print("Testing locally...")
    asyncio.run(_stream(app, TEST_MESSAGE))

    print("Deploying to Agent Engine...")
    remote_agent = client.agent_engines.create(
        agent=app,
        config={
            # Pinned to match the local environment exactly -- the
            # deployed instance unpickles objects created by this local
            # ADK/pydantic, and a version mismatch breaks deserialization.
            "requirements": [
                "google-adk==1.32.0",
                "google-cloud-aiplatform[agent_engines,adk]==1.149.0",
                "pydantic==2.13.3",
                "cloudpickle==3.1.2",
                "google-cloud-modelarmor==0.7.1",
                "requests",
            ],
            # agent.py defines the tools and callbacks (get_lat_lon,
            # chained_before_model_callback, etc.) that root_agent
            # references, so cloudpickle serializes them by reference to
            # the local "agent" module rather than embedding their code.
            # Without bundling the file, the remote instance crashes on
            # startup with "ModuleNotFoundError: No module named 'agent'".
            "extra_packages": ["agent.py"],
            "staging_bucket": STAGING_BUCKET,
            "env_vars": {"GOOGLE_CLOUD_LOCATION": MODEL_LOCATION},
            # AGENT_IDENTITY (the newer per-resource federated identity)
            # can't easily be granted IAM roles yet -- its principal
            # format isn't accepted by `gcloud projects
            # add-iam-policy-binding`. SERVICE_ACCOUNT uses an ordinary
            # service account that can be granted Model Armor access.
            "identity_type": types.IdentityType.SERVICE_ACCOUNT,
            "display_name": "FEMA Disaster Response Agent",
            "description": (
                "Provides real-time weather and news alerts, suggests "
                "routes to safety, and answers disaster-preparedness "
                "questions, with input validation and response review."
            ),
        },
    )
    print(f"Deployed: {remote_agent.api_resource.name}")

    print("Testing remote agent...")
    asyncio.run(_stream(remote_agent, TEST_MESSAGE))


if __name__ == "__main__":
    main()
