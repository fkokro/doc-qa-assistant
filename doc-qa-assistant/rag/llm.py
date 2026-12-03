"""Thin wrapper around the LLM so the rest of the code doesn't care which provider we use."""
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

_client = None


def generate(prompt: str, system: str = "", temperature: float = 0.2) -> str:
    global _client
    if _client is None:
        key = os.getenv("GEMINI_API_KEY")
        if not key or key == "paste-your-key-here":
            raise SystemExit("Set GEMINI_API_KEY in .env (free key: https://aistudio.google.com/apikey)")
        _client = genai.Client(api_key=key)
    response = _client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=system or None,
                                           temperature=temperature),
    )
    return (response.text or "").strip()
