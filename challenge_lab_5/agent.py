import os

from google.adk.agents import Agent
from google.adk.tools import google_search

GOOGLE_CLOUD_PROJECT = "qwiklabs-gcp-00-35788dc045a0"
GOOGLE_CLOUD_LOCATION = "us"

# The built-in google_search tool only works with Gemini models.
GEMINI_MODEL = "gemini-3.6-flash"

os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "TRUE"
os.environ["GOOGLE_CLOUD_PROJECT"] = GOOGLE_CLOUD_PROJECT
os.environ["GOOGLE_CLOUD_LOCATION"] = GOOGLE_CLOUD_LOCATION

root_agent = Agent(
    name="search_agent",
    model=GEMINI_MODEL,
    description="""Answers general-knowledge questions by searching the
    web with Google Search.""",
    instruction="""You are a helpful research assistant. Use the
    google_search tool to find current, accurate information for the
    user's question, then summarize the answer concisely and cite what
    you found.""",
    tools=[google_search],
)
