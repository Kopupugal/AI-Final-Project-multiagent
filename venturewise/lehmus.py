"""Minimal client for Lehmus's OpenAI-style Responses endpoint."""

import json
import os
from pathlib import Path
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class LehmusError(RuntimeError):
    """Raised when the Lehmus request or response cannot be used."""


def load_local_env(path: str | Path = ".env") -> None:
    """Load simple KEY=VALUE entries without overriding exported variables."""
    env_path = Path(path)
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class LehmusClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        endpoint: str | None = None,
        timeout: float = 90,
    ) -> None:
        load_local_env()
        self.api_key = api_key or os.getenv("LEHMUS_API_KEY", "")
        self.model = model or os.getenv("LEHMUS_MODEL", "jwwqblcgkizlhxjjbkcp")
        self.endpoint = endpoint or os.getenv(
            "LEHMUS_ENDPOINT", "https://api.lehmus-ai.oulu.fi/v1/responses"
        )
        self.timeout = timeout
        if not self.api_key or self.api_key == "replace_with_your_key":
            raise LehmusError(
                "Set LEHMUS_API_KEY in your environment or local .env before using Lehmus."
            )

    def generate_text(self, prompt: str) -> str:
        payload = json.dumps({
            "model": self.model,
            "input": [{"role": "user", "content": prompt}],
        }).encode("utf-8")
        request = Request(
            self.endpoint,
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            raise LehmusError(f"Lehmus returned HTTP {exc.code}.") from exc
        except (URLError, TimeoutError) as exc:
            raise LehmusError("Could not reach Lehmus; check network/VPN and endpoint.") from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LehmusError("Lehmus returned an invalid JSON response.") from exc

        text = body.get("output_text")
        if isinstance(text, str) and text.strip():
            return text.strip()
        chunks = []
        for item in body.get("output", []):
            for content in item.get("content", []):
                if content.get("type") in ("output_text", "text"):
                    chunks.append(content.get("text", ""))
        result = "\n".join(chunk for chunk in chunks if chunk).strip()
        if not result:
            raise LehmusError("Lehmus response did not contain text output.")
        return result

    def generate_json(self, prompt: str) -> dict[str, Any]:
        text = self.generate_text(
            prompt + "\n\nReturn only one valid JSON object, without markdown fences."
        )
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if not match:
                raise LehmusError("Lehmus output was not a JSON object.")
            try:
                parsed = json.loads(match.group(0))
            except json.JSONDecodeError as exc:
                raise LehmusError("Lehmus output contained malformed JSON.") from exc
        if not isinstance(parsed, dict):
            raise LehmusError("Lehmus output must be a JSON object.")
        return parsed