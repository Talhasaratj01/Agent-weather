import time

import pandas as pd
from groq import Groq

from src.config import GROQ_API_KEY, LLM_MODELS


def ask(agent, prompt, parse, **options):
    """Try each model in turn. Returns (parsed result or None, one log record per attempt)."""
    calls = []
    for model in LLM_MODELS:
        call = {
            "time": pd.Timestamp.now("UTC").tz_localize(None),
            "agent": agent,
            "model": model,
            "prompt": prompt,
            "response": "",
            "status": "success",
            "error": "",
        }
        started = time.perf_counter()
        try:
            completion = Groq(api_key=GROQ_API_KEY, timeout=30, max_retries=1).chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}], temperature=0.3, **options
            )
            call["response"] = completion.choices[0].message.content or ""
            result = parse(call["response"])
            if not result:
                raise ValueError("empty response")
        except Exception as error:
            call.update(status="failed", error=f"{type(error).__name__}: {error}")
        call["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        calls.append(call)
        if call["status"] == "success":
            return result, calls
    return None, calls
