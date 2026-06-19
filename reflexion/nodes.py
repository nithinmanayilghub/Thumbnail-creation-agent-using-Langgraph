from pathlib import Path
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langchain_tavily import TavilySearch
from state import ThumbnailState
from tools import search_tool
from prompts import writer_chain, critic_chain, CRITIC_SYSTEM, Critique, REVISION_HINT
from openai import OpenAI
from pathlib import Path
import base64
import shutil


client = OpenAI()


def node_web_search(state: ThumbnailState) -> ThumbnailState:
    # 1. Run the web search — Tavily returns a dict; we want the "results" list.
    results = search_tool.invoke({"query": state["topic"]})
    
    bullets = []
    if isinstance(results, dict) and "results" in results:
        for r in results["results"]:
            title = r.get("title", "")
            content = r.get("content", "")
            bullets.append(f"- {title}: {content}")
    search_summary = "\n".join(bullets)
    
    import re
    slug = re.sub(r'[^a-zA-Z0-9_-]', '_', state["topic"]).strip('_')
    run_dir = f"outputs/{slug}"
    
    return {
        "topic": state["topic"],
        "search_summary": search_summary,
        "run_dir": run_dir,
        "history": [
            {
                "step": "web_search",
                "search_summary": search_summary,
            }
        ],
    }


def node_prompt_writer(state: ThumbnailState) -> ThumbnailState:
    """Generate (or revise) the prompt from the current conversation."""
    ### TAKE INPUT OF THE TOPIC AND SEARCH SUMMARY
    ### PASS TOPIC AND SEARCH SUMMARY TO THE PROMPT WRITER USER in prompts.py
    ### CALL THE PROMPT WRITER
    ### SAVE THE PROMPT WRITER OUTPUT TO THE STATE
    topic = state["topic"]
    search_summary = state["search_summary"]
     # 2. Prepare variables to PASS to the prompt writer (including feedback/revision_hint)
    feedback = ""
    revision_hint = []
    if state.get("rating", 0) > 0:
        feedback = f"Previous rating: {state['rating']}/10. Critique: {state['critique']}"
        revision_hint = [
            HumanMessage(
                content=REVISION_HINT.format(
                    rating=state["rating"], critique=state["critique"]
                )
            )
        ]
    # 3. CALL THE PROMPT WRITER
    response = writer_chain.invoke({
        "topic": topic,
        "search_summary": search_summary,
        "feedback": feedback,
        "revision_hint": revision_hint,
    })
    # 4. SAVE THE PROMPT WRITER OUTPUT TO THE STATE
    draft = response.content if hasattr(response, "content") else str(response)
    return {"current_prompt": draft}

# fake_state = {
#     "topic": "I Survived 100 Days in a Desert Island Challenge",
#     "search_summary": "- Successful thumbnails use bright sandy beaches and blue water.\n- Including a cartoon calendar or counter (e.g. 'Day 100') boosts click rates.\n- A close-up of a shocked human face creates an emotional hook.",
#     "rating": 0,
#     "critique": ""
# }

# print(node_prompt_writer(fake_state))

def node_generator(state: ThumbnailState) -> ThumbnailState:
    """Call DALL·E with the current prompt, save the image, and return its path."""
    # call DALLE WITH THE CURRENT PROMPT
    response = client.images.generate(
    model="gpt-image-2",
    prompt=state["current_prompt"],
    size="1024x1024",
    n=1,
)
    # save the image
    image_b64 = response.data[0].b64_json
     # 2. Set up the directory and version name
    run_dir = Path(state["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)  # makes the folder if it doesn't exist
    iteration = state.get("iteration", 0) + 1  # increment iteration
    image_file = run_dir / f"thumbnail_v{iteration}.png"

    # 3. Decode base64 and write the bytes to the file
    with open(image_file, "wb") as f:
        f.write(base64.b64decode(image_b64))
    return {
        "image_path": str(image_file),
        "iteration": iteration,
    }
# fake_generator_state = {'current_prompt': 
# 'A close-up of a shocked young man with wide eyes and an open mouth, set against a bright sandy beach and vibrant blue water in the background. The lighting is high contrast, casting dramatic shadows that enhance his facial expression. Overlay bold text at the top saying "100 DAYS SURVIVED!" and include a cartoon-style calendar in the corner showing \'Day 100.\' The camera angle is slightly below eye level, creating an intense and immersive mood.',
# 'run_dir':'outputs/test_run',
# 'iteration':0
# }

# print(node_generator(fake_generator_state))

def node_critic(state: ThumbnailState) -> ThumbnailState:
    """
    Vision LLM rates the image.

    Reads:
        image_path
        topic
        current_prompt
        iteration

    Writes:
        rating
        critique
        history
    """
    with open(state["image_path"], "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode("utf-8")

    # ----------------------------------------------------------------
    # CRITIC PROMPT
    # ----------------------------------------------------------------
    messages = [
        {"role": "system", "content": CRITIC_SYSTEM},
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": f"""
Topic: {state['topic']}
Review this thumbnail.
""",
                },
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                },
            ],
        },
    ]

    # ----------------------------------------------------------------
    # OPENAI VISION API CALL
    # ----------------------------------------------------------------
    response = client.beta.chat.completions.parse(
        model="gpt-4.1",
        response_format=Critique,
        messages=messages,
    )

    result = response.choices[0].message.parsed

    return {
        "rating": result.rating,
        "critique": result.critique,
        "history": [
            {
                "iteration": state["iteration"],
                "prompt": state["current_prompt"],
                "image_path": state["image_path"],
                "rating": result.rating,
                "critique": result.critique,
            }
        ],
    }

# fake_critic_state = {
#     "image_path": "outputs/test_run/thumbnail_v1.png",  # Using the image generated earlier
#     "topic": "I Survived 100 Days in a Desert Island Challenge",
#     "current_prompt": "A bright YouTube thumbnail showing a tropical desert island with a shocked young man face.",
#     "iteration": 1
# }

# # Run the critic and print the feedback response
# print(node_critic(fake_critic_state))


def node_saver(state: ThumbnailState) -> ThumbnailState:
    """
    Pick highest-rated image and save:

    outputs/
        final.png
        report.md
    """
    run_dir = Path(state["run_dir"])
    history = state["history"]
    # -----------------------------
    # Find best iteration
    # -----------------------------
    iterations = [x for x in history if "rating" in x]
    best = max(iterations, key=lambda x: x["rating"])
    best_image = Path(best["image_path"])
    final_image = run_dir / "final.png"
    shutil.copy2(best_image, final_image)
    # -----------------------------
    # Build report
    # -----------------------------
    report_path = run_dir / "report.md"
    lines = []
    lines.append("# Thumbnail Optimization Report\n")
    lines.append(f"Topic: {state['topic']}\n")
    lines.append(f"Best Rating: {best['rating']}/10\n")
    lines.append(f"Winning Iteration: {best['iteration']}\n")
    lines.append("---\n")
    for item in iterations:
        lines.append(f"## Iteration {item['iteration']}\n")
        lines.append(f"### Rating\n{item['rating']}/10\n")
        lines.append("### Prompt\n")
        lines.append(item["prompt"] + "\n")
        lines.append("### Critique\n")
        lines.append(item["critique"] + "\n")
        lines.append("---\n")
    with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
    return {"final_report": str(report_path)}

# fake_saver_state = {
#     "topic": "I Survived 100 Days in a Desert Island Challenge",
#     "run_dir": "outputs/test_run",
#     "history": [
#         {
#             "step": "web_search",
#             "search_summary": "Tavily summary text..."
#         },
#         {
#             "iteration": 1,
#             "prompt": "A prompt design...",
#             "image_path": "outputs/test_run/thumbnail_v1.png",  # Ensure this file exists
#             "rating": 7,
#             "critique": "Looks good but need more contrast."
#         },
#         {
#             "iteration": 2,
#             "prompt": "A better prompt design...",
#             "image_path": "outputs/test_run/thumbnail_v1.png",  # We can reuse the same image for testing
#             "rating": 9,
#             "critique": "Excellent work!"
#         }
#     ]
# }

# print(node_saver(fake_saver_state))

def should_continue(state: ThumbnailState) -> Literal["prompt_writer", "saver"]:
    # 1. Stop if we hit the target rating
    if (
        state["rating"] >= state["target_rating"]
        or state["iteration"] >= state["max_iterations"]
    ):
        return "saver"
    # 2. Otherwise, loop back for another rewrite + generation
    return "prompt_writer"
