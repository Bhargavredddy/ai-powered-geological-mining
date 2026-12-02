"""Unified multi-provider LLM client (Gemini, Groq, OpenAI) with env + UI key support."""

import os
from typing import Optional, Tuple
from dotenv import load_dotenv
import requests

load_dotenv()


def resolve_api_key_and_provider(explicit_key: Optional[str] = None) -> Tuple[Optional[str], Optional[str]]:
    """Resolve API key from UI input or environment variables and infer provider."""
    if explicit_key and explicit_key.strip():
        key = explicit_key.strip()
        if key.startswith("AIza"):
            return key, "gemini"
        if key.startswith("gsk_"):
            return key, "groq"
        if key.startswith("sk-"):
            return key, "openai"
        return key, "gemini"

    for env_name, provider in [
        ("GEMINI_API_KEY", "gemini"),
        ("GOOGLE_API_KEY", "gemini"),
        ("GROQ_API_KEY", "groq"),
        ("OPENAI_API_KEY", "openai"),
    ]:
        val = os.getenv(env_name, "").strip()
        if val:
            return val, provider

    return None, None


def is_llm_configured() -> dict:
    """Return whether an environment LLM key is configured (without exposing the secret)."""
    key, provider = resolve_api_key_and_provider(None)
    return {"configured": bool(key), "provider": provider or "none"}


def call_llm(
    prompt: str,
    explicit_key: Optional[str] = None,
    system_instruction: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Call Gemini, Groq, or OpenAI API with grounded prompt.
    Returns (response_text, provider_label) on success, or (None, error_message) on failure.
    """
    key, provider = resolve_api_key_and_provider(explicit_key)
    if not key:
        return None, "No API key configured"

    sys_msg = system_instruction or (
        "You are an Adaptive AI Geological & Mining Copilot for CMPDI / Coal India Limited. "
        "Adapt directly to the user's exact words and question style. "
        "Base all numbers strictly on the provided CSV data and computed analytics."
    )

    if provider == "gemini":
        full_prompt = f"{sys_msg}\n\n{prompt}"
        for model in ("gemini-2.5-flash", "gemini-2.0-flash"):
            try:
                resp = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}",
                    json={
                        "contents": [{"parts": [{"text": full_prompt}]}],
                        "generationConfig": {"temperature": 0.25, "maxOutputTokens": 700},
                    },
                    timeout=15,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    text = data["candidates"][0]["content"]["parts"][0]["text"]
                    return text.strip(), f"Gemini ({model}) + Adaptive CSV RAG"
            except Exception as exc:
                last_err = str(exc)
        return None, f"Gemini API error"

    if provider == "groq":
        try:
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.25,
                    "max_tokens": 700,
                },
                timeout=15,
            )
            if resp.status_code == 200:
                text = resp.json()["choices"][0]["message"]["content"]
                return text.strip(), "Groq (Llama-3.3-70B) + Adaptive CSV RAG"
            return None, f"Groq HTTP {resp.status_code}"
        except Exception as exc:
            return None, str(exc)

    if provider == "openai":
        try:
            resp = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={
                    "model": "gpt-4o-mini",
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.25,
                    "max_tokens": 700,
                },
                timeout=15,
            )
            if resp.status_code == 200:
                text = resp.json()["choices"][0]["message"]["content"]
                return text.strip(), "OpenAI (gpt-4o-mini) + Adaptive CSV RAG"
            return None, f"OpenAI HTTP {resp.status_code}"
        except Exception as exc:
            return None, str(exc)

    return None, "Unsupported provider"
