"""Step 3 — Tools.  One thin wrapper around Tavily."""

from langchain_tavily import TavilySearch


search_tool = TavilySearch(
    max_results=5,
    topic="general",
    include_answer=True,
    include_raw_content=False,
    search_depth="advanced",
)
