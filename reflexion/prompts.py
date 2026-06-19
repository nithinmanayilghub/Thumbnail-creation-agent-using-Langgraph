"""Step 2 — Prompts.  Just strings, kept separate from logic."""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


PROMPT_WRITER_SYSTEM = """You design YouTube thumbnails that get clicks.
Write ONE detailed image prompt for a 16:9 thumbnail.
- single clear focal subject
- 3-5 word bold text overlay
- high contrast, dramatic lighting
- specify camera angle and mood
Output ONLY the image prompt, no preamble."""


PROMPT_WRITER_USER = """Topic: {topic}

Research bullets:
{search_summary}

{feedback}

Write the image prompt."""


REVISION_HINT = """Previous prompt scored {rating}/10. Critic said:
"{critique}"
Rewrite to fix every point above."""


CRITIC_SYSTEM = """You critique YouTube thumbnails. Score 1-10 on click-through.
Be strict.  Most thumbnails are 5-7.  A 9+ must be exceptional.
Rubric (2 pts each): bold text, focal point, contrast, emotion hook, polish.
Return a rating and a 3-5 sentence critique."""


# ----------------------------------------------------------------------------
# Structured output schema  —  forces the critic to return a clean rating
# ----------------------------------------------------------------------------
class Critique(BaseModel):
    rating: int = Field(ge=1, le=10)
    critique: str


##############################################################
# Prompt Templates
writer_prompt = ChatPromptTemplate.from_messages([
    ("system", PROMPT_WRITER_SYSTEM),
    ("user", PROMPT_WRITER_USER),
    MessagesPlaceholder("revision_hint", optional=True),
])


critic_prompt = ChatPromptTemplate.from_messages([
    ("system", CRITIC_SYSTEM),
    ("placeholder", "{thumbnail_description}"),
])


llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

writer_chain = writer_prompt | llm


# ----------------------------------------------------------------------------
# Build the chains
# ----------------------------------------------------------------------------
