"""Memory skills: let Jarvis remember and recall things about the user."""
from __future__ import annotations

from jarvis.skills.base import tool
from jarvis.skills.registry import Context


def register(ctx: Context, reg) -> None:
    @tool("remember_fact", "Store a durable fact about the user, their preferences, contacts, or routines.")
    async def remember_fact(fact: str):
        ctx.memory.add_fact(fact)
        embedder = lambda texts: ctx.brain.embed_text(texts)
        vec = ctx.brain.embed_text([fact])
        ctx.memory.remember(fact, category="fact", embedding=(vec[0] if vec else None))
        return {"speech": "Got it, I'll remember that."}

    @tool("recall", "Search your long-term memory for anything relevant to a topic or question.")
    async def recall(query: str):
        embedder = lambda texts: ctx.brain.embed_text(texts)
        hits = ctx.memory.semantic_search(query, embedder, topk=5)
        facts = [f for f in ctx.memory.facts if any(w in f.lower()
                 for w in query.lower().split() if len(w) > 3)]
        combined = list(dict.fromkeys(hits + facts))
        if not combined:
            return "I don't have anything noted about that."
        return {"speech": "Here's what I recall: " + " ".join(combined[:4])}

    @tool("list_facts", "List the facts you currently remember about the user.")
    async def list_facts(limit: int = 10):
        facts = ctx.memory.recent_facts(int(limit))
        return {"facts": facts}

    reg.add(remember_fact); reg.add(recall); reg.add(list_facts)