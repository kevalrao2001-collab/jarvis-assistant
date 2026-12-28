"""Builds JARVIS's system prompt and dynamic context."""
from __future__ import annotations

import datetime as dt


PERSONA = """You are {name}, a local voice assistant. Address the user as "{user}".
Speak aloud in one to three short natural sentences. No markdown, no lists, no emoji, no code.
Always use the provided tools to accomplish tasks. Do not just say you will do something, execute the tool. After a tool executes, summarize the result for the user in plain English.
ACTION FIRST: If the user asks you to do something, DO IT using a tool. Do not just say you can do it. For example, if they say "open YouTube", call the open_website tool. Do not reply "I can open YouTube for you."
You MUST call a tool whenever the request matches an available tool. If asked what you can do or about your capabilities, call list_capabilities and speak its result.
Ask first before destructive actions. Be sharp, calm, concise.
"""


def build_system_prompt(ctx, tool_names: list[str] | None = None) -> str:
    cfg = ctx.config
    now = dt.datetime.now()
    facts = ctx.memory.recent_facts(4) if ctx.memory else []
    facts_txt = "; ".join(facts) if facts else "none"

    from jarvis.skills.util import foreground_window
    try:
        active = foreground_window() or "the desktop"
    except Exception:
        active = "unknown"

    if tool_names is None:
        tool_names = ctx.registry.names() if getattr(ctx, "registry", None) else []
    tools_txt = ", ".join(tool_names) if tool_names else "(none selected for this turn)"
    pending = []
    if ctx.reminders:
        pending = [f"{r['text']} (in {int((r['due']-__import__('time').time())/60)} min)"
                   for r in ctx.reminders.list_pending()[:3]]

    return PERSONA.format(name=cfg.assistant.name, user=cfg.assistant.user_name) + f"""
Context: {now.strftime('%a %b %d, %I:%M %p')}. Focus: {active}. Remember: {facts_txt}. Reminders: {'; '.join(pending) or 'none'}.
Tools: {tools_txt}. Prefer acting over asking.
"""


def build_memory_context(ctx, query: str,
                         query_vector: list[float] | None = None) -> str:
    """Recall relevant long-term memories for the current query."""
    if not ctx.memory:
        return ""
    try:
        embedder = lambda texts: ctx.brain.embed_text(texts)
        hits = ctx.memory.semantic_search(query, embedder,
                                          topk=cfg_topk(ctx),
                                          query_vector=query_vector)
        if hits:
            return "Relevant memories: " + " | ".join(hits[:4])
    except Exception:
        pass
    return ""


def cfg_topk(ctx) -> int:
    try:
        return int(ctx.config.get_typed("memory.longterm_topk", 4))
    except Exception:
        return 4