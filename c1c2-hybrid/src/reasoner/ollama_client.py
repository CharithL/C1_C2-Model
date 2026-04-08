"""
Minimal Ollama client for Gemma 4 (or any local model).
All LLM calls in the hybrid architecture flow through this single interface.
"""

import requests
import json


class GemmaReasoner:
    def __init__(self, model: str = "gemma4:latest",
                 base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url
        self.call_count = 0

    def reason(self, system_prompt: str, user_prompt: str,
               temperature: float = 0.3, max_tokens: int = 500) -> str:
        """
        Single LLM call. Returns raw text response.
        Low temperature (0.3) for reasoning, higher for hypothesis generation.
        """
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": user_prompt,
                    "system": system_prompt,
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens,
                    },
                },
                timeout=120,
            )
            self.call_count += 1
            return response.json().get("response", "")
        except requests.exceptions.RequestException as e:
            return f"[OLLAMA ERROR: {e}]"

    def reason_json(self, system_prompt: str, user_prompt: str, **kwargs) -> dict:
        """
        LLM call that expects JSON response.
        Strips markdown code fences if present, returns parsed dict
        or {'raw': ..., 'parse_error': True} on failure.
        """
        raw = self.reason(
            system_prompt,
            user_prompt + "\n\nRespond ONLY with valid JSON.",
            **kwargs,
        )
        try:
            cleaned = raw.strip()
            # Strip ```json ... ``` or ``` ... ``` fences
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1]
                cleaned = cleaned.rsplit("```", 1)[0]
            return json.loads(cleaned)
        except (json.JSONDecodeError, IndexError):
            return {"raw": raw, "parse_error": True}

    def is_available(self) -> bool:
        """Quick health check — does Ollama respond?"""
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return r.status_code == 200
        except requests.exceptions.RequestException:
            return False
