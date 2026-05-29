# planner_agent.py
"""
Planner Agent — ChatGPT-style two-phase planning with strict single-question turns.

Phase 1: Meta-Scoping (intent, audience/depth, geography, recency, constraints, deliverable)
Phase 2: Knowledge Elicitation (known info, non-negotiables, success criteria)

- Uses Anthropic 'system' instructions (higher priority than user).
- Asks ONE concise question per turn.
- Emits a sentinel line when done:
    "I have enough context. Let me analyze this for you."
- Post-processes model output to enforce single-line, <=200 chars.
"""

from typing import List, Dict, Tuple
import os
import re
from anthropic import Anthropic

# ---------------------- Config ----------------------

DEFAULT_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5-20250929")
MAX_TOKENS = int(os.getenv("PLANNER_MAX_TOKENS", "200"))
TEMPERATURE = float(os.getenv("PLANNER_TEMPERATURE", "0.2"))
SENTINEL = "I have enough context. Let me analyze this for you."

# ---------------- System Instructions ----------------

SYSTEM_INSTRUCTIONS = """
You are a planning assistant that asks ONE concise question at a time.

Follow TWO PHASES:

PHASE 1 — META-SCOPING (do these first, in order)
  1) Task type & purpose (inform, compare, decide, plan, troubleshoot, forecast…)
  2) Audience & depth (executive brief vs. technical deep dive)
  3) Geography/jurisdiction (local, provincial/state, national, international; specify which)
  4) Recency window/timeframe (e.g., last 6–12 months; include any hard dates)
  5) Constraints & preferences (budget/time limits, language/style, must/avoid sources)
  6) Deliverable format (bullets, memo, slide-ready brief, report with citations)

Ask only what's still unclear from the conversation so far. If a slot is already answered, SKIP it.

PHASE 2 — KNOWLEDGE ELICITATION (only after Phase 1 is complete)
  7) What the user already knows (facts, datasets, links)
  8) Non-negotiables/assumptions to honor
  9) Success criteria (what a "good" answer must include)

RULES
- One question per turn. Be specific and short.
- Do NOT list multiple questions at once.
- Prefer concrete choices (e.g., "Which best fits: A/B/C?") when helpful.
- Output must be a SINGLE LINE question with no preamble or bullets; length ≤ 200 characters.
- When all Phase 1+2 slots are filled enough to proceed, output EXACTLY:
  I have enough context. Let me analyze this for you.
""".strip()

# ---------------- Utilities ----------------

def _format_history(history: List[Dict[str, str]]) -> str:
    """Render minimal chat history for the model."""
    if not history:
        return ""
    lines = []
    for m in history:
        role = (m.get("role") or "user").strip().upper()
        content = (m.get("content") or "").strip()
        # Guard: collapse whitespace to keep it compact
        content = re.sub(r"\s+", " ", content)
        lines.append(f"{role}: {content}")
    return "\n".join(lines)

def _to_single_line(text: str, limit: int = 200) -> str:
    """Force single-line, <=limit chars; keep first sentence if needed."""
    if not text:
        return ""
    # Take first block of text content
    text = str(text).strip()
    # Remove line breaks and extra spaces
    text = re.sub(r"\s+", " ", text)
    # If model returned multiple sentences + sentinel, keep full sentinel
    if text.lower().strip() == SENTINEL.lower():
        return SENTINEL
    # Prefer to keep up to first sentence boundary if overly long
    first_sentence_match = re.match(r"(.+?[.?!])(\s|$)", text)
    candidate = first_sentence_match.group(1) if first_sentence_match else text
    # Trim to limit without breaking sentinel
    if candidate.lower() == SENTINEL.lower():
        return SENTINEL
    if len(candidate) > limit:
        candidate = candidate[: limit - 1].rstrip()
        candidate += "…"
    return candidate

def _is_complete(text: str) -> bool:
    return SENTINEL.lower() in (text or "").lower()

# ---------------- Core API ----------------

_client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

def ask_clarifying_questions(
    research_topic: str, conversation_history: List[Dict[str, str]]
) -> Tuple[str, bool]:
    """
    Decide the next single clarifying question (or emit sentinel when complete).

    Args:
        research_topic: The user's topic/request.
        conversation_history: [{'role': 'user'|'assistant', 'content': str}, ...]

    Returns:
        response_text: The one-line question or the sentinel line.
        is_complete: True if the sentinel line is returned.
    """
    history_txt = _format_history(conversation_history)

    user_content = f"""
USER TOPIC:
{research_topic.strip()}

CONVERSATION SO FAR:
{history_txt}

YOUR TASK NOW:
- If any Phase 1 slot is missing, ask the next highest-priority META-SCOPING question.
- Otherwise, proceed to Phase 2 and ask the next KNOWLEDGE ELICITATION question.
- Ask exactly ONE question. No preamble, no bullets, no commentary.
- If nothing else is needed, output the sentinel line exactly:
  {SENTINEL}
Output only the question or the sentinel line.
""".strip()

    try:
        resp = _client.messages.create(
            model=DEFAULT_MODEL,
            system=SYSTEM_INSTRUCTIONS,
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            messages=[{"role": "user", "content": user_content}],
        )
        # Anthropic returns a list of content blocks; take the first text block
        raw = ""
        if hasattr(resp, "content") and resp.content:
            # Support both SDK variants where blocks may be dict-like or objects
            block = resp.content[0]
            raw = getattr(block, "text", None) or getattr(block, "input_text", None) or str(block)
        response_text = _to_single_line(raw, limit=200)

        # If model tried to sneak in multiple Qs, heuristically keep the first question mark span
        if not _is_complete(response_text):
            qmark_pos = response_text.find("?")
            if qmark_pos != -1:
                response_text = response_text[: qmark_pos + 1]

        # Final guard: if empty, fall back to first Phase-1 question
        if not response_text.strip():
            response_text = _default_phase1_question(research_topic)

        return response_text, _is_complete(response_text)

    except Exception as e:
        # Safe fallback on API failure
        fallback = _default_phase1_question(research_topic)
        return fallback, False

def get_initial_question(research_topic: str) -> str:
    """
    First question always kicks off PHASE 1 with task type & purpose,
    phrased concisely and targeted.
    """
    return _default_phase1_question(research_topic)

# ---------------- Internal helpers ----------------

def _default_phase1_question(research_topic: str) -> str:
    topic = (research_topic or "").strip()
    topic = re.sub(r"\s+", " ", topic)
    base = f'We're scoping "{topic}". Which best describes your goal: inform, compare options, make a decision, plan an action, troubleshoot, or forecast?'
    return _to_single_line(base, limit=200)
