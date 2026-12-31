import json
import os
from datetime import datetime, timezone
from google import genai

API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY secret is missing or empty.")

client = genai.Client(api_key=API_KEY)

MODELS_TO_TRY = [
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-3.5-flash-lite",
]

tool_logs = []


def log_tool(stage: str, tool: str, payload: dict, status: str, summary: str):
    tool_logs.append({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "tool": tool,
        "payload": payload,
        "status": status,
        "summary": summary,
    })


def web_search(stage: str, query: str, max_results: int = 4):
    results = []
    try:
        from ddgs import DDGS
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append({
                    "title": r.get("title", ""),
                    "url": r.get("href", ""),
                    "snippet": r.get("body", ""),
                })
        log_tool(stage, "ddgs_search", {"query": query}, "ok", f"{len(results)} sources")
    except Exception as e:
        log_tool(stage, "ddgs_search", {"query": query}, "fallback", str(e))
    return results


def ask_llm(stage: str, prompt: str) -> str:
    last_err = None
    for model in MODELS_TO_TRY:
        try:
            resp = client.models.generate_content(model=model, contents=prompt)
            text = (resp.text or "").strip()
            if text:
                log_tool(
                    stage,
                    "gemini_generate",
                    {"model": model, "prompt_chars": len(prompt)},
                    "ok",
                    f"{len(text)} chars",
                )
                return text
        except Exception as e:
            last_err = e
            log_tool(
                stage,
                "gemini_generate",
                {"model": model, "prompt_chars": len(prompt)},
                "retry",
                str(e),
            )
    raise RuntimeError(f"All Gemini models failed in {stage}: {last_err}")


def run_pipeline(brand: str, niche: str):
    os.makedirs("outputs", exist_ok=True)

    # 1. Planner
    plan = ask_llm(
        "planner",
        f"Create a weekly content plan for '{brand}' ({niche}): "
        f"1 blog topic, 3 social post angles, 1 newsletter theme, and 3 search queries."
    )

    # 2. Researcher
    queries = [
        f"{niche} trends 2026",
        f"{brand} {niche} customer pain points",
        f"{niche} statistics report",
    ]
    sources = []
    for q in queries:
        sources.extend(web_search("researcher", q, max_results=4))

    research_brief = ask_llm(
        "researcher",
        "Summarize verified findings with exact URLs from these results. "
        "If search results are empty, explicitly say 'NO_LIVE_SOURCES'.\n"
        + json.dumps(sources[:10], indent=2)
    )

    # 3. Writer
    content_pack = ask_llm(
        "writer",
        f"Using ONLY the research below, create a weekly content pack for {brand}:\n"
        f"1) Blog draft (include [URL] citations)\n"
        f"2) 3 social posts\n"
        f"3) Newsletter\n\nPlan:\n{plan}\n\nResearch:\n{research_brief}"
    )

    # 4. Reviewer
    reviewer_report = ask_llm(
        "reviewer",
        "Act as a strict reviewer. List EVERY claim, statistic, or quote in the draft "
        "that lacks a source URL or is not backed by the research brief. "
        "Format as a Markdown table: Claim | Issue | Fix.\n\n"
        f"Research:\n{research_brief}\n\nDraft:\n{content_pack}"
    )

    with open("outputs/content_pack.md", "w", encoding="utf-8") as f:
        f.write(f"# Weekly Content Pack — {brand}\n\n## Plan\n{plan}\n\n## Content\n{content_pack}\n")

    with open("outputs/reviewer_report.md", "w", encoding="utf-8") as f:
        f.write(f"# Reviewer Catches — {brand}\n\n{reviewer_report}\n")

    with open("outputs/tool_calls.json", "w", encoding="utf-8") as f:
        json.dump(tool_logs, f, indent=2)

    with open("outputs/run_status.txt", "w", encoding="utf-8") as f:
        f.write(f"SUCCESS at {datetime.now(timezone.utc).isoformat()} | logs={len(tool_logs)}\n")


if __name__ == "__main__":
    run_pipeline(brand="Wakefit", niche="ergonomic sleep and home comfort")
