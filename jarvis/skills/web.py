"""Web skills: search, fetch pages, Wikipedia, open in browser."""
from __future__ import annotations

import html
import re
import urllib.parse

import requests

from jarvis.skills import util
from jarvis.skills.base import tool
from jarvis.skills.registry import Context

UA = {"User-Agent": "Mozilla/5.0 (Jarvis/1.0; local assistant)"}


def register(ctx: Context, reg) -> None:
    @tool("web_search", "Search the web and return the top result summaries. Use for current facts, news, 'how to', 'who is', etc.")
    async def web_search(query: str, max_results: int = 4):
        results = _ddgs_search(query, int(max_results))
        if results:
            body = " ".join(r["body"] for r in results if r.get("body"))
            titles = "; ".join(r["title"] for r in results[:3])
            speech = body[:600] if body else f"Top results: {titles}"
            return {"speech": speech, "results": results}
        instant = _ddg_instant(query)
        if instant:
            return {"speech": instant[0], "results": [{"title": s} for s in instant]}
        return "I couldn't find anything for that."

    @tool("fetch_url", "Download and read the readable text of a web page.")
    async def fetch_url(url: str, max_chars: int = 3000):
        if not url.startswith("http"):
            url = "https://" + url
        try:
            r = requests.get(url, headers=UA, timeout=20)
            r.raise_for_status()
        except requests.RequestException as exc:
            return f"Couldn't fetch {url}: {exc}"
        text = _html_to_text(r.text)
        return {"url": url, "text": text[: int(max_chars)]}

    @tool("wikipedia_summary", "Get a short encyclopedia summary about a person, place or thing.")
    async def wikipedia_summary(topic: str, sentences: int = 3):
        try:
            r = requests.get("https://en.wikipedia.org/api/rest_v1/page/summary/" +
                             urllib.parse.quote(topic), headers=UA, timeout=15)
            data = r.json()
            extract = data.get("extract", "")
            return {"speech": extract or f"No summary found for {topic}."}
        except requests.RequestException as exc:
            return f"Wikipedia unavailable: {exc}"

    @tool("open_website", "Open a website in the default browser.")
    async def open_website(url: str):
        if not url.startswith("http"):
            url = "https://" + url
        util.open_with_default(url)
        return {"speech": f"Opening {url}."}

    @tool("youtube_search", "Open YouTube search results for a query in the browser.")
    async def youtube_search(query: str, play_first: bool = False):
        url = "https://www.youtube.com/results?search_query=" + urllib.parse.quote(query)
        if play_first:
            url = "https://www.youtube.com/results?search_query=" + urllib.parse.quote(query)
        util.open_with_default(url)
        return {"speech": f"Opening YouTube for {query}."}

    reg.add(web_search); reg.add(fetch_url); reg.add(wikipedia_summary)
    reg.add(open_website); reg.add(youtube_search)


class _Dummy:
    pass


def _ddgs_search(query: str, max_results: int) -> list[dict]:
    try:
        from ddgs import DDGS
        out = []
        for backend in ("duckduckgo", "google", "brave", "bing"):
            try:
                with DDGS() as d:
                    res = list(d.text(query, max_results=max_results, backend=backend))
                if res:
                    out = res
                    break
            except Exception:
                continue
        return [{"title": r.get("title", ""), "url": r.get("href", ""),
                 "body": r.get("body", "")} for r in out]
    except ImportError:
        return []


def _ddg_instant(query: str) -> list[str]:
    try:
        r = requests.get("https://api.duckduckgo.com/",
                         params={"q": query, "format": "json", "no_html": 1},
                         headers=UA, timeout=12)
        data = r.json()
        out = []
        if data.get("Answer"):
            out.append(re.sub("<[^>]+>", "", data["Answer"]))
        if data.get("AbstractText"):
            out.append(data["AbstractText"])
        for topic in data.get("RelatedTopics", [])[:3]:
            if isinstance(topic, dict) and topic.get("Text"):
                out.append(topic["Text"])
        return out
    except (requests.RequestException, ValueError):
        return []


def _ddg_html(query: str, max_results: int) -> list[dict]:
    try:
        r = requests.post("https://html.duckduckgo.com/html/", data={"q": query},
                          headers=UA, timeout=15)
        r.raise_for_status()
    except requests.RequestException:
        return []
    links = re.findall(r'<a[^>]+class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', r.text, re.S)
    results = []
    for href, title in links[:max_results]:
        title = html.unescape(re.sub("<[^>]+>", "", title)).strip()
        if href.startswith("//"):
            href = "https:" + href
        elif href.startswith("/"):
            href = "https://duckduckgo.com" + href
        results.append({"title": title, "url": href})
    return results


def _html_to_text(page: str) -> str:
    page = re.sub(r"(?is)<script.*?</script>", " ", page)
    page = re.sub(r"(?is)<style.*?</style>", " ", page)
    page = re.sub(r"(?is)<head.*?</head>", " ", page)
    text = re.sub(r"(?s)<[^>]+>", " ", page)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()