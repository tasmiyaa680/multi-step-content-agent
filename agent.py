import json
import os
from datetime import datetime, timezone
from ddgs import DDGS
from google import genai

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = "gemini-3.5-flash-lite"

tool_logs = []

def log_tool(stage: str, tool: str, payload: dict, result_summary: str):
    tool_logs.append({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "tool": tool,
        "payload": payload,
        "result_summary": result_summary,
    })

def web_search(stage: str, query: str, max_results: int = 5):
    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            results.append({
                "title": r.get("title", ""),
                "url": r.get("href", ""),
                "snippet": r.get("body", ""),
            })
    log_tool(stage, "ddgs_search", {"query": query, "max_results": max_results}, f"{len(results)} sources")
    return results

def ask_llm(stage: str, prompt: str) -> str:
    resp = client.models.generate_content(model=MODEL, contents=prompt)
    text = resp.text or ""
    log_tool(stage, "gemini_generate", {"model": MODEL, "prompt_chars": len(prompt)}, f"{len(text)} chars")
    return text

def run_pipeline(brand: str, niche: str):
    # 1. Planner
    plan = ask_llm(
        "planner",
        f"Create a weekly content plan for brand '{brand}' ({niche}): "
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
        f"Summarize verified findings with exact URLs from these results:\n{json.dumps(sources[:10], indent=2)}"
    )

    # 3. Writer
    content_pack = ask_llm(
        "writer",
        f"Using ONLY the research below, write a weekly content pack for {brand}:\n"
        f"1) Blog draft (with [URL] citations)\n"
        f"2) 3 social posts\n"
        f"3) Newsletter\n\nPlan:\n{plan}\n\nResearch:\n{research_brief}"
    )

    # 4. Reviewer (strict unsourced-claim catcher)
    reviewer_report = ask_llm(
        "reviewer",
        f"Act as a strict fact-checking reviewer. List EVERY factual claim, statistic, or quote "
        f"in the draft below that lacks a source URL or isn't backed by the research brief. "
        f"Output a table: Claim | Issue | Required Fix.\n\nResearch:\n{research_brief}\n\nDraft:\n{content_pack}"
    )

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/content_pack.md", "w", encoding="utf-8") as f:
        f.write(content_pack)
    with open("outputs/reviewer_report.md", "w", encoding="utf-8") as f:
        f.write(reviewer_report)
    with open("outputs/tool_calls.json", "w", encoding="utf-8") as f:
        json.dump(tool_logs, f, indent=2)

if __name__ == "__main__":
    run_pipeline(brand="Wakefit", niche="ergonomic sleep and home comfort")
