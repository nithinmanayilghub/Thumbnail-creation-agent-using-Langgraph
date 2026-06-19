# YouTube Thumbnail Designer (Reflexion Agent)

## Overview

This project implements a **Reflexion-based AI Agent** using **LangGraph** to autonomously generate and iteratively improve YouTube thumbnails.

Given a video topic, the agent:

1. Performs web research to gather hooks and visual inspiration.
2. Generates a thumbnail prompt.
3. Creates a thumbnail using an image generation model (e.g., DALL·E 3).
4. Evaluates the thumbnail using a Vision LLM.
5. Refines the prompt based on structured feedback.
6. Repeats the process until a target quality score is achieved or a maximum iteration limit is reached.
7. Saves the highest-rated thumbnail and a complete evaluation report.

---

## Architecture

The workflow is implemented as a **LangGraph state machine** with five nodes and a conditional loop.

### Nodes

| Node              | Description                                                                                |
| ----------------- | ------------------------------------------------------------------------------------------ |
| **web_search**    | Performs a one-time Tavily search and stores a topic summary.                              |
| **prompt_writer** | Generates or refines the image-generation prompt using search results and critic feedback. |
| **generator**     | Creates a thumbnail image and increments the iteration count.                              |
| **critic**        | Evaluates the generated thumbnail and returns a structured score and critique.             |
| **saver**         | Selects the best thumbnail and generates the final report.                                 |

### Conditional Edge

**should_continue**

Routes execution based on:

* `rating >= target_rating`
* `iteration >= max_iterations`

If neither condition is met, the workflow loops back to `prompt_writer` for another refinement cycle.

---

## State Schema

The graph state is implemented using a **TypedDict** (or Pydantic model) and includes:

```python
class ThumbnailState(TypedDict):
    topic: str
    search_summary: str
    prompt: str
    image_path: str
    rating: int
    critique: str
    iteration: int
    target_rating: int
    max_iterations: int
    history: Annotated[list, operator.add]
    output_dir: str
```

The `history` field must use an append reducer to preserve all iterations.

---

## Output Structure

```text
outputs/
└── <timestamp>_<topic>/
    ├── iter_1.png
    ├── iter_2.png
    ├── ...
    ├── final.png
    └── report.md
```

### report.md

The report records every iteration, including:

* Prompt used
* Critic score
* Critique
* Iteration number

---

## Project Structure

```text
your_agent/
├── __init__.py
├── state.py
├── prompts.py
├── tools.py
├── nodes.py
├── graph.py
├── main.py
├── make_diagram.py
├── outputs/
└── graph.png
```

---

## Requirements

### Environment Variables

```env
OPENAI_API_KEY=sk-...
TAVILY_API_KEY=tvly-...
```

### Installation

```bash
uv sync
```

or

```bash
pip install -e .
```

Python 3.11+ is required.

---

## Usage

### Generate a Thumbnail

```bash
python -m your_agent.main "Why Python is the Best Language for AI"
```

### Run with Streaming Updates

```bash
python -m your_agent.main "Why Python is the Best Language for AI" --stream
```

### Generate Graph Diagram

```bash
python -m your_agent.make_diagram
```

This produces:

```text
graph.png
```

using:

```python
graph.get_graph().draw_mermaid_png()
```

---

## Key Requirements

* Built with `StateGraph`, `START`, and `END`
* Compiled using `graph.compile()`
* Minimum five registered nodes
* At least one conditional edge for iterative refinement
* Structured critic output using Pydantic
* Append-only iteration history
* Automatic termination based on score or iteration limit
* Generation of:

  * Iteration images (`iter_N.png`)
  * Best thumbnail (`final.png`)
  * Evaluation report (`report.md`)
  * Graph visualization (`graph.png`)

---

## Objective

The goal of this project is to demonstrate how **LangGraph** can be used to build a self-improving AI system that combines generation, evaluation, and feedback-driven refinement within a structured graph workflow.
