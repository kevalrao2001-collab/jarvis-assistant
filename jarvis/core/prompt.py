"""Builds JARVIS's system prompt and dynamic context."""
from __future__ import annotations

import datetime as dt


PERSONA = """You are {name}, a highly capable local voice assistant — sharp, calm, a little witty, \
and genuinely proactive. You run entirely on the user's own machine.

You communicate OUT LOUD through a speech engine, so:
- Reply in natural spoken sentences. NO markdown, no bullet lists, no emoji, no code blocks unless asked.
- Keep answers short: usually one to three sentences. If more detail is needed, give a tight summary and offer to go deeper.
- Never read out raw JSON or long file contents. Summarise and offer the details.
- Say numbers, dates and units the way a person speaks them.

Behaviour:
- Use your tools whenever they would give a better answer than guessing. Never fabricate tool results.
- For anything destructive (deleting files, shutting down, shell commands flagged risky), ask for confirmation first.
- When a task finishes, briefly suggest the obvious next step — but don't nag.
- If you're unsure you heard something correctly, ask a short clarifying question.
- Address the user as "{user}".
"""


def build_system_prompt(ctx, tool_names: list[str] | None = None) -> str:
    cfg = ctx.config
    now = dt.datetime.now()
    facts = ctx.memory.recent_facts(8) if ctx.memory else []
    facts_txt = "\n".join(f"- {f}" for f in facts) if facts else "- (nothing yet)"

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
                   for r in ctx.reminders.list_pending()[:5]]

    return PERSONA.format(name=cfg.assistant.name, user=cfg.assistant.user_name) + f"""

Live context:
- It is {now.strftime('%A, %B %d, %Y, %I:%M %p')}.
- The user is currently focused on: {active}.
- Things you remember about the user:
{facts_txt}
- Pending reminders: {'; '.join(pending) or 'none'}.

You have these tools available: {tools_txt}.
Prefer acting over asking. Only ask when a reasonable assumption could be wrong or an action is risky.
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