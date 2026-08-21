"""Deploys the search_agent (challenge_lab_5/agent.py) to Agent Engine.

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
USER_ID = "challenge-lab-5-user"
TEST_MESSAGE = "Who won the last Super Bowl?"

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
            "requirements": [
                "google-adk==1.32.0",
                "google-cloud-aiplatform[agent_engines,adk]==1.149.0",
                "pydantic==2.13.3",
                "cloudpickle==3.1.2",
            ],
            "staging_bucket": STAGING_BUCKET,
            "env_vars": {"GOOGLE_CLOUD_LOCATION": MODEL_LOCATION},
            "identity_type": types.IdentityType.AGENT_IDENTITY,
            "display_name": "Google Search Agent",
            "description": "This agent can search Google and return answers.",
        },
    )
    print(f"Deployed: {remote_agent.api_resource.name}")

    print("Testing remote agent...")
    asyncio.run(_stream(remote_agent, TEST_MESSAGE))


if __name__ == "__main__":
    main()
