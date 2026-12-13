#!/usr/bin/env python3
"""Fetch Exa news briefing and push to Home Assistant REST API."""
import html
import random
import re
from pathlib import Path
import sys
from datetime import datetime, timezone, date, timedelta

import requests

from exa_py import Exa

HA_URL = "http://10.27.81.207:8123"
HA_TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiIzZDMyMzcxZWVhNGM0NDg3ODlhMjZjYmQ5YmYwMTFkZCIsImlhdCI6MTc3NjExODgxMCwiZXhwIjoyMDkxNDc4ODEwfQ.ZKVSGYGQDXRxp3ans4LWGEeNd4kakdACOJaR3B0LkdY"
WIKI_HEADERS = {"User-Agent": "FairbanksMorningBriefing/1.0 (local personal TTS pipeline)"}

def fetch_briefing() -> dict | None:
    exa=Exa("2a346e12-05d4-48b3-8193-d2ae8fc32b60")

    result = exa.search(
        """Return up to 9 news stories broken down as follows. 
Prioritize local news over national, and national over global. 
Prioritize stories with significant impact or importance, and avoid filler or minor-interest items. 
If a major global event is dominating the news cycle, include only the single most factual, update-oriented result for it.

Alaska / Fairbanks News
  - 0 to 3 stories
  - Include only stories with meaningful impact or significance.
  - Do not include filler, crime blotter items, routine accidents, or minor local-interest stories.
  - It is preferable to return 1 or 2 Alaska stories than to fill the section with lower-significance items.

US News
  - 1 to 3 stories

Global News
  - 1 to 3 stories

Additional Significant News
  - Fill remaining slots with the most important distinct developments regardless of category.
""",
        category = "news",
        num_results = 9,
        output_schema = {
            "description": "Schema for a collection of news stories separated into categories",
            "type": "object",
            "required": ["global_stories","us_stories","local_stories"],
            "properties": {
                "global_stories": {
                    "type": "array",
                    "description": "List of global news stories",
                    "items": {
                        "type": "object",
                        "required": ["headline", "summary"],
                        "properties": {
                            "headline": {
                                "type": "string",
                                "description": "The main headline of the news story"
                            },
                            "summary": {
                                "type": "string",
                                "description":     "A concise, information-dense summary, normally 2–3 sentences. "
    "Include all important facts, context, names, numbers, developments, "
    "and consequences needed to understand the story. "
    "Use an additional sentence when necessary to avoid omitting significant information."
                            }
                        }
                    }
                },
                "us_stories": {
                    "type": "array",
                    "description": "List of US news stories",
                    "items": {
                        "type": "object",
                        "required": ["headline", "summary"],
                        "properties": {
                            "headline": {
                                "type": "string",
                                "description": "The main headline of the news story"
                            },
                            "summary": {
                                "type": "string",
                                "description":     "A concise, information-dense summary, normally 2–3 sentences. "
    "Include all important facts, context, names, numbers, developments, "
    "and consequences needed to understand the story. "
    "Use an additional sentence when necessary to avoid omitting significant information."
                            }
                        }
                    }
                },
                "local_stories": {
                    "type": "array",
                    "description": "List of local news stories",
                    "items": {
                        "type": "object",
                        "required": ["headline", "summary"],
                        "properties": {
                            "headline": {
                                "type": "string",
                                "description": "The main headline of the local news story"
                            },
                            "summary": {
                                "type": "string",
                                "description":     "A concise, information-dense summary, normally 2–3 sentences. "
    "Include all important facts, context, names, numbers, developments, "
    "and consequences needed to understand the story. "
    "Use an additional sentence when necessary to avoid omitting significant information."
                            }
                        }
                    }
                }
            }
        },
        start_published_date = (datetime.now(tz=timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%S.000Z"),
        system_prompt = "- do not include news from minor, niche, or unreliable sources.\n- DO NOT INCLUDE advice columns, Opinion pieces, repetitive punditry, sensationalist reaction pieces, investor class-actions, or marketing fluff.\n- If a major global event is dominating the\nnews cycle, include only the single most factual, update-oriented result for it.\n- Prioritize major operational milestones, scientific breakthroughs, and significant geopolitical actions. \n- Span different categories (e.g., Space, Science, International Affairs, Tech).\n- If an article primarily discusses events that occurred previously, include it only if it contains substantial new information. ",
        type = "deep",
        contents = {
            "max_age_hours": 24
        }
    )

    if result:
        result = result.output.content
        result['fetched_at'] = datetime.now(timezone.utc).isoformat()

    return result

def get_tdih_options():
    url = f"https://byabbe.se/on-this-day/{ date.today().month }/{ date.today().day }/events.json"
    resp = requests.get(url)
    if resp.status_code != 200:
        return ""
    events = resp.json().get("events", [])
    sample = random.sample(events, min(10, len(events)))
    lines = [f"- {e['year']}: {e['description']}" for e in sample]
    header = f"Historical events on {date.today().strftime('%B %d')}:"
    return header + "\n" + "\n".join(lines)    
    
    
def get_dyk_options() -> str:
    """Fetch Wikipedia's current Did You Know hooks with brief article context."""
    try:
        resp = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "parse",
                "page": "Template:Did_you_know",
                "prop": "text",
                "format": "json",
                "formatversion": 2,
            },
            headers=WIKI_HEADERS,
            timeout=10,
        )
        resp.raise_for_status()
        raw_html = resp.json().get("parse", {}).get("text", "")
    except Exception as e:
        print(f"Failed to fetch Wikipedia DYK: {e}", file=sys.stderr)
        return ""

    hooks: list[tuple[str, list[str]]] = []
    for ul in re.findall(r"<ul>(.*?)</ul>", raw_html, re.S):
        parsed: list[tuple[str, list[str]]] = []
        for li in re.findall(r"<li>(.*?)</li>", ul, re.S):
            text = html.unescape(re.sub(r"<[^>]+>", "", li))
            text = re.sub(r"\s*\([^)]*(?:pictured|illustrated)[^)]*\)", "", text, flags=re.I)
            text = re.sub(r"\s+", " ", text).strip()
            if text.startswith("... that") or text.startswith("… that"):
                titles = [
                    html.unescape(t)
                    for t in re.findall(r'<b>.*?title="([^"]+)".*?</b>', li, re.S)
                ]
                parsed.append((text, titles))
        if parsed:
            hooks = parsed
            break

    if not hooks:
        return ""

    # Batch-fetch concise 2-sentence extracts for the bolded Wikipedia articles
    all_titles: list[str] = []
    for _, titles in hooks:
        for t in titles:
            if t not in all_titles:
                all_titles.append(t)

    extracts: dict[str, str] = {}
    if all_titles:
        try:
            ext_resp = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "prop": "extracts",
                    "exintro": 1,
                    "explaintext": 1,
                    "exsentences": 2,
                    "redirects": 1,
                    "titles": "|".join(all_titles[:20]),
                    "format": "json",
                    "formatversion": 2,
                },
                headers=WIKI_HEADERS,
                timeout=10,
            )
            ext_resp.raise_for_status()
            query_data = ext_resp.json().get("query", {})
            norm = {n["from"]: n["to"] for n in query_data.get("normalized", [])}
            redir = {r["from"]: r["to"] for r in query_data.get("redirects", [])}
            pages = {
                p["title"]: re.sub(r"\s+", " ", p.get("extract", "")).strip()
                for p in query_data.get("pages", [])
                if p.get("extract")
            }
            for t in all_titles:
                resolved = redir.get(norm.get(t, t), norm.get(t, t))
                if resolved in pages:
                    extracts[t] = pages[resolved]
        except Exception as e:
            print(f"Failed to fetch Wikipedia DYK context: {e}", file=sys.stderr)

    lines = ["Fun fact options (Wikipedia Did You Know):"]
    for text, titles in hooks:
        lines.append(f"- {text}")
        for t in titles:
            if extracts.get(t):
                lines.append(f"  Context: {extracts[t]}")
    return "\n".join(lines)


def pick_word_of_the_day() -> str:
    """Deterministically pick a non-repeating daily word from word_of_the_day.txt."""
    words = [
        w.strip()
        for w in (Path(__file__).parent / "word_of_the_day.txt").read_text().splitlines()
        if w.strip()
    ]
    ordinal = date.today().toordinal()
    cycle, idx = divmod(ordinal, len(words))
    rng = random.Random(cycle)
    rng.shuffle(words)
    return words[idx]


def build_llm_cache(stories: str) -> bool:
    word_of_the_day = pick_word_of_the_day()
    dyk = get_dyk_options()
    tdih = get_tdih_options()

    sections = [
        f"Today is: {datetime.now().strftime('%A, %B %d, %Y')} (make sure to mention the day of the week)",
        stories.strip(),
        f"Word of the day: {word_of_the_day}",
    ]
    if dyk:
        sections.append(dyk)
    if tdih:
        sections.append(tdih)
    prompt = "\n\n".join(s for s in sections if s) + "\n"
    
    print("Updating LLM with cached prompt:")
    print(prompt)
    try:
        resp = requests.post(
            "http://localhost:11434/generate/cache_news",
            json={
                'news': prompt,
            },
            timeout = 10
        )
        resp.raise_for_status()
        return True
    except Exception as e:
        print(f"Failed to update LLM cache with news: {e}")
        return False
    
def format_result(result: dict) -> tuple[str, int]:
    """
    Format a news search result dict into a compact plain-text string
    suitable for passing to an LLM.

    Returns a tuple of (formatted_text, total_stories) with local, US,
    and global stories ordered to match broadcast delivery.
    """
    local_stories = result.get("local_stories", [])
    us_stories = result.get("us_stories", [])
    global_stories = result.get("global_stories", [])

    lines: list[str] = []

    total_stories = len(local_stories) + len(us_stories) + len(global_stories)

    def _render_stories(stories: list[dict]) -> list[str]:
        out = []
        for i, story in enumerate(stories, 1):
            headline = story.get("headline", "").strip()
            summary = story.get("summary", "").strip()
            out.append(f"{i}. {headline}")
            if summary:
                out.append(f"   {summary}")
        return out

    if local_stories:
        lines.append("## Local")
        lines.extend(_render_stories(local_stories))

    if us_stories:
        if lines:
            lines.append("")
        lines.append("## US")
        lines.extend(_render_stories(us_stories))

    if global_stories:
        if lines:
            lines.append("")
        lines.append("## Global")
        lines.extend(_render_stories(global_stories))

    return "\n".join(lines), total_stories


def main():
    result = fetch_briefing()
    if result:
        text_result, total_stories=format_result(result)
        if build_llm_cache(text_result):
            print(f"LLM Cache built with {total_stories}")
    else:
        print("Failed — HA sensor unchanged", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
