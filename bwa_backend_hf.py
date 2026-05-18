from __future__ import annotations

import json
import operator
import os
import re
from datetime import date, timedelta
from pathlib import Path
from typing import TypedDict, List, Optional, Literal, Annotated

from pydantic import BaseModel, Field
from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

load_dotenv()

# ============================================================
# HuggingFace Free-Tier Blog Writer
#
# Replaces:
#   - ChatOpenAI (GPT-4.1-mini)  →  HuggingFace InferenceClient
#   - Tavily search              →  disabled (no free tier)
#   - Gemini image generation    →  disabled (no free tier)
#
# Requirements:
#   pip install huggingface_hub langgraph pydantic python-dotenv
#
# .env:
#   HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx   (free at huggingface.co/settings/tokens)
#
# Model used: mistralai/Mistral-7B-Instruct-v0.3  (free HF Inference API)
# You can swap HF_MODEL below for any other free chat model.
# ============================================================

HF_MODEL = os.getenv("HF_MODEL", "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN = os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN", "")

# -----------------------------
# Thin LLM wrapper around HF InferenceClient
# -----------------------------
from huggingface_hub import InferenceClient

_client = InferenceClient(token=HF_TOKEN or None)


def _hf_chat(system: str, user: str, max_new_tokens: int = 2048) -> str:
    """
    Call the HuggingFace free Inference API with a system+user prompt.
    Returns the assistant text.
    """
    messages = [
        {"role": "system", "content": system},
        {"role": "user",   "content": user},
    ]
    response = _client.chat_completion(
        model=HF_MODEL,
        messages=messages,
        max_tokens=max_new_tokens,
        temperature=0.4,
    )
    return response.choices[0].message.content.strip()


def _hf_structured(system: str, user: str, model_cls, max_new_tokens: int = 2048):
    """
    Ask the LLM to return JSON matching `model_cls` (a Pydantic model).
    Retries once on parse failure.
    """
    schema_hint = f"\n\nReturn ONLY valid JSON matching this schema (no markdown fences):\n{json.dumps(model_cls.model_json_schema(), indent=2)}"
    full_system = system + schema_hint

    for attempt in range(2):
        raw = _hf_chat(full_system, user, max_new_tokens=max_new_tokens)
        # strip accidental markdown fences
        clean = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.IGNORECASE)
        clean = re.sub(r"\s*```$", "", clean.strip())
        try:
            return model_cls.model_validate_json(clean)
        except Exception:
            if attempt == 0:
                # second try: ask it to fix itself
                user = f"Your previous output was not valid JSON. Output ONLY the JSON object.\n\nPrevious attempt:\n{raw}"
            else:
                raise ValueError(f"Could not parse LLM output as {model_cls.__name__}:\n{raw}")


# -----------------------------
# 1) Schemas  (unchanged from original)
# -----------------------------
class Task(BaseModel):
    id: int
    title: str
    goal: str = Field(..., description="One sentence describing what the reader should do/understand.")
    bullets: List[str] = Field(..., min_length=3, max_length=6)
    target_words: int = Field(..., description="Target words (120–550).")
    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False


class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"] = "explainer"
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]


class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None
    snippet: Optional[str] = None
    source: Optional[str] = None


class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    reason: str
    queries: List[str] = Field(default_factory=list)
    max_results_per_query: int = Field(5)


class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(default_factory=list)


class ImageSpec(BaseModel):
    placeholder: str
    filename: str
    alt: str
    caption: str
    prompt: str
    size: Literal["1024x1024", "1024x1536", "1536x1024"] = "1024x1024"
    quality: Literal["low", "medium", "high"] = "medium"


class GlobalImagePlan(BaseModel):
    md_with_placeholders: str
    images: List[ImageSpec] = Field(default_factory=list)


class State(TypedDict):
    topic: str
    mode: str
    needs_research: bool
    queries: List[str]
    evidence: List[EvidenceItem]
    plan: Optional[Plan]
    as_of: str
    recency_days: int
    sections: Annotated[List[tuple[int, str]], operator.add]
    merged_md: str
    md_with_placeholders: str
    image_specs: List[dict]
    final: str


# -----------------------------
# 2) Router
# -----------------------------
ROUTER_SYSTEM = """You are a routing module for a technical blog planner.

Decide whether web research is needed BEFORE planning.

Modes:
- closed_book (needs_research=false): evergreen concepts.
- hybrid (needs_research=true): evergreen + needs up-to-date examples/tools/models.
- open_book (needs_research=true): volatile weekly/news/"latest"/pricing/policy.

Note: Research (web search) is DISABLED in this build.
If the topic clearly requires up-to-date news, set needs_research=true and mode=open_book,
but the system will skip actual web fetching and proceed with general knowledge only.

If needs_research=true, output 3–6 representative queries anyway (used for logging).
"""


def router_node(state: State) -> dict:
    user = f"Topic: {state['topic']}\nAs-of date: {state['as_of']}"
    decision = _hf_structured(ROUTER_SYSTEM, user, RouterDecision)

    recency_days = {"open_book": 7, "hybrid": 45, "closed_book": 3650}.get(decision.mode, 3650)

    return {
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": decision.queries,
        "recency_days": recency_days,
    }


def route_next(state: State) -> str:
    # Research is disabled — always go straight to orchestrator.
    # (We still honour the flag for logging / future use.)
    return "orchestrator"


# -----------------------------
# 3) Research — DISABLED (no free Tavily tier)
# -----------------------------
def research_node(state: State) -> dict:
    """
    Web research is disabled on the HuggingFace free tier.
    Returns an empty evidence list so the rest of the pipeline is unaffected.
    """
    print("[research_node] Skipped — web search disabled on HF free tier.")
    return {"evidence": []}


# -----------------------------
# 4) Orchestrator
# -----------------------------
ORCH_SYSTEM = """You are a senior technical writer and developer advocate.
Produce a highly actionable outline for a technical blog post.

Requirements:
- 5–9 tasks, each with goal + 3–6 bullets + target_words (120-550).
- Tags are flexible; do not force a fixed taxonomy.

Grounding:
- closed_book: evergreen, no evidence dependence.
- hybrid: use evidence for up-to-date examples (evidence may be empty; do your best).
- open_book: weekly/news roundup — set blog_kind="news_roundup".

Output must match the Plan schema exactly.
"""


def orchestrator_node(state: State) -> dict:
    mode = state.get("mode", "closed_book")
    evidence = state.get("evidence", [])
    forced_kind = "news_roundup" if mode == "open_book" else None

    user = (
        f"Topic: {state['topic']}\n"
        f"Mode: {mode}\n"
        f"As-of: {state['as_of']} (recency_days={state['recency_days']})\n"
        f"{'Force blog_kind=news_roundup\n' if forced_kind else ''}"
        f"Evidence (may be empty):\n{[e.model_dump() for e in evidence][:8]}"
    )

    plan = _hf_structured(ORCH_SYSTEM, user, Plan, max_new_tokens=3000)
    if forced_kind:
        plan.blog_kind = "news_roundup"

    return {"plan": plan}


# -----------------------------
# 5) Fanout
# -----------------------------
def fanout(state: State):
    assert state["plan"] is not None
    return [
        Send(
            "worker",
            {
                "task": task.model_dump(),
                "topic": state["topic"],
                "mode": state["mode"],
                "as_of": state["as_of"],
                "recency_days": state["recency_days"],
                "plan": state["plan"].model_dump(),
                "evidence": [e.model_dump() for e in state.get("evidence", [])],
            },
        )
        for task in state["plan"].tasks
    ]


# -----------------------------
# 6) Worker
# -----------------------------
WORKER_SYSTEM = """You are a senior technical writer and developer advocate.
Write ONE section of a technical blog post in Markdown.

Constraints:
- Cover ALL bullets in order.
- Target words ±15%.
- Output only section markdown starting with "## <Section Title>".

Scope guard:
- If blog_kind=="news_roundup", focus on events + implications (no tutorials).

Code:
- If requires_code==true, include at least one minimal snippet.
"""


def worker_node(payload: dict) -> dict:
    task = Task(**payload["task"])
    plan = Plan(**payload["plan"])
    evidence = [EvidenceItem(**e) for e in payload.get("evidence", [])]

    bullets_text = "\n- " + "\n- ".join(task.bullets)
    evidence_text = "\n".join(
        f"- {e.title} | {e.url} | {e.published_at or 'date:unknown'}"
        for e in evidence[:10]
    ) or "(none)"

    user = (
        f"Blog title: {plan.blog_title}\n"
        f"Audience: {plan.audience}\n"
        f"Tone: {plan.tone}\n"
        f"Blog kind: {plan.blog_kind}\n"
        f"Topic: {payload['topic']}\n"
        f"Mode: {payload.get('mode')}\n"
        f"As-of: {payload.get('as_of')}\n\n"
        f"Section title: {task.title}\n"
        f"Goal: {task.goal}\n"
        f"Target words: {task.target_words}\n"
        f"requires_code: {task.requires_code}\n"
        f"Bullets:{bullets_text}\n\n"
        f"Evidence (cite URLs if present):\n{evidence_text}\n"
    )

    section_md = _hf_chat(WORKER_SYSTEM, user, max_new_tokens=1200)
    return {"sections": [(task.id, section_md.strip())]}


# -----------------------------
# 7) Reducer subgraph
#    merge_content -> decide_images -> generate_and_place_images
# -----------------------------
def merge_content(state: State) -> dict:
    plan = state["plan"]
    if plan is None:
        raise ValueError("merge_content called without plan.")
    ordered = [md for _, md in sorted(state["sections"], key=lambda x: x[0])]
    body = "\n\n".join(ordered).strip()
    merged_md = f"# {plan.blog_title}\n\n{body}\n"
    return {"merged_md": merged_md}


DECIDE_IMAGES_SYSTEM = """You are an expert technical editor.
Decide if images/diagrams are needed for THIS blog.

Rules:
- Max 2 image placeholders total.
- Each must materially improve understanding (diagram/flow/visual).
- Insert placeholders exactly: [[IMAGE_1]], [[IMAGE_2]].
- If no images needed: md_with_placeholders must equal input and images=[].
- NOTE: Image generation is DISABLED. Propose placeholders only for documentation purposes.

Return strictly the GlobalImagePlan JSON schema.
"""


def decide_images(state: State) -> dict:
    merged_md = state["merged_md"]
    plan = state["plan"]
    assert plan is not None

    user = (
        f"Blog kind: {plan.blog_kind}\n"
        f"Topic: {state['topic']}\n\n"
        f"{merged_md}"
    )

    try:
        image_plan = _hf_structured(DECIDE_IMAGES_SYSTEM, user, GlobalImagePlan, max_new_tokens=1500)
    except Exception:
        # Fallback: no images
        image_plan = GlobalImagePlan(md_with_placeholders=merged_md, images=[])

    return {
        "md_with_placeholders": image_plan.md_with_placeholders,
        "image_specs": [img.model_dump() for img in image_plan.images],
    }


def _safe_slug(title: str) -> str:
    s = title.strip().lower()
    s = re.sub(r"[^a-z0-9 _-]+", "", s)
    s = re.sub(r"\s+", "_", s).strip("_")
    return s or "blog"


def generate_and_place_images(state: State) -> dict:
    """
    Image generation is DISABLED on the HF free tier.
    Placeholders are replaced with a descriptive blockquote instead.
    """
    plan = state["plan"]
    assert plan is not None

    md = state.get("md_with_placeholders") or state["merged_md"]
    image_specs = state.get("image_specs", []) or []

    for spec in image_specs:
        placeholder = spec["placeholder"]
        fallback_block = (
            f"> **[Image placeholder — generation disabled on HF free tier]**\n>\n"
            f"> **Caption:** {spec.get('caption', '')}\n>\n"
            f"> **Alt:** {spec.get('alt', '')}\n>\n"
            f"> **Suggested prompt:** {spec.get('prompt', '')}\n"
        )
        md = md.replace(placeholder, fallback_block)

    filename = f"{_safe_slug(plan.blog_title)}.md"
    Path(filename).write_text(md, encoding="utf-8")
    return {"final": md}


# Build reducer subgraph
reducer_graph = StateGraph(State)
reducer_graph.add_node("merge_content", merge_content)
reducer_graph.add_node("decide_images", decide_images)
reducer_graph.add_node("generate_and_place_images", generate_and_place_images)
reducer_graph.add_edge(START, "merge_content")
reducer_graph.add_edge("merge_content", "decide_images")
reducer_graph.add_edge("decide_images", "generate_and_place_images")
reducer_graph.add_edge("generate_and_place_images", END)
reducer_subgraph = reducer_graph.compile()

# -----------------------------
# 8) Main graph
# -----------------------------
g = StateGraph(State)
g.add_node("router", router_node)
g.add_node("research", research_node)       # stub — always skipped
g.add_node("orchestrator", orchestrator_node)
g.add_node("worker", worker_node)
g.add_node("reducer", reducer_subgraph)

g.add_edge(START, "router")
g.add_conditional_edges(
    "router", route_next,
    {"research": "research", "orchestrator": "orchestrator"}
)
g.add_edge("research", "orchestrator")
g.add_conditional_edges("orchestrator", fanout, ["worker"])
g.add_edge("worker", "reducer")
g.add_edge("reducer", END)

app = g.compile()
