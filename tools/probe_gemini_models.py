"""Probe which Gemini models answer right now (2026-12-13, after repeated 503 "high demand" on gemini-3.6-flash).

Step 1 lists the models of the API key that support generateContent (a list call, no generation quota).
Step 2 sends ONE tiny request ("Reply with one word: OK") to each model named on the command line,
with no hidden retry (D27): exactly 1 request per model, counted on that model's own daily quota.

    python tools/probe_gemini_models.py                       # list only, 0 requests
    python tools/probe_gemini_models.py gemini-3.6-flash      # 1 request
    python tools/probe_gemini_models.py gemini-3.6-flash <other model> ...

Nothing is written to the repo; the key is read from .env and never printed.
"""
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "mapping"))
load_dotenv(ROOT / ".env")

from analyze import make_llm  # noqa: E402  (ChatGoogleGenerativeAI, max_retries=0, no hidden retry)


def list_models():
    from google.ai import generativelanguage as glm      # dependency of langchain-google-genai
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        sys.exit("No GOOGLE_API_KEY / GEMINI_API_KEY in .env")
    client = glm.ModelServiceClient(client_options={"api_key": key}, transport="rest")
    names = [m.name.replace("models/", "") for m in client.list_models(request=glm.ListModelsRequest(page_size=1000))
             if "generateContent" in m.supported_generation_methods]
    return sorted(n for n in names if n.startswith("gemini"))


def probe(model):
    t = time.time()
    try:
        out = make_llm("gemini", model).invoke("Reply with one word: OK").content
        return f"OK    {time.time() - t:5.1f}s  {str(out).strip()[:40]}"
    except Exception as e:  # report and go on with the next model
        return f"FAIL  {time.time() - t:5.1f}s  {type(e).__name__}: {str(e)[:160]}"


if __name__ == "__main__":
    try:
        models = list_models()
        print(f"Models with generateContent ({len(models)}):")
        for m in models:
            print("  ", m)
    except Exception as e:
        print(f"(could not list models: {type(e).__name__}: {str(e)[:160]})")
    for m in sys.argv[1:]:
        print(f"{m:32s} {probe(m)}")
