"""Jev router (TypeSafe, OpenRouter-оор) - асуулгыг 7 SLM-ийн нэг рүү чиглүүлнэ.
Шаардлага: OPENROUTER_API_KEY орчны хувьсагч.
Туршилт:  python 07_jev_router.py "Python-оор fibonacci функц бич"
"""
import json, os, sys, time, urllib.request

URL = "https://openrouter.ai/api/alpha/decisions"
MODEL = os.environ.get("JEV_MODEL", "~typesafe/jev-latest")
DEFAULT_CAT = "general"  # Jev хариулахаас татгалзвал (refusal) - том загвар руу биш, ерөнхий SLM руу

CRITERIA = {
    "general": "General knowledge questions: facts, definitions, explanations of how or why something works.",
    "code": "Writing, fixing, explaining or reviewing program code in any programming language, including SQL.",
    "math": "Math problems, equations, calculations, proofs and step-by-step logical reasoning.",
    "tools": "Requests that need calling an external tool, API or function, e.g. weather, email, calendar, search, currency conversion.",
    "docs": "Working with an existing document or long text: summarizing, extracting key points or action items, official letters and reports.",
    "struct": "Producing machine-readable structured output such as JSON, YAML, CSV, XML or data that follows a schema.",
    "write": "Creative or free-form writing: essays, stories, poems, product descriptions, personal letters.",
}

def route(query: str):
    """Буцаах: (ангилал, итгэл, үнэ_USD, хугацаа_сек)"""
    body = {
        "model": MODEL,
        "state": query,
        "questions": {"category": {
            "type": "choice",
            "instructions": "Which specialist small language model should answer this user query? The query may be in Mongolian or English.",
            "criteria": CRITERIA,
        }},
    }
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST", headers={
        "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY'].strip()}",
        "Content-Type": "application/json",
    })
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.load(r)
    dt = time.time() - t0
    cost = float(d.get("usage", {}).get("cost", 0) or 0)
    a = d.get("answers", {}).get("category", {})
    if a.get("type") != "choice" or a.get("choice") not in CRITERIA:
        return DEFAULT_CAT, 0.0, cost, dt
    return a["choice"], float(a.get("confidence", 0) or 0), cost, dt

if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Python-оор fibonacci функц бич"
    cat, conf, cost, dt = route(q)
    print(f"{q!r} -> {cat} (итгэл {conf:.2f}, ${cost:.6f}, {dt:.2f} с)")
