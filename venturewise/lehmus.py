"""Minimal client for Lehmus's OpenAI-style Responses endpoint."""

import json
import os
from pathlib import Path
import re
import inspect
import time
from collections.abc import Callable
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
        timeout: float = 180,
    ) -> None:
        load_local_env()
        self.api_key = api_key or os.getenv("LEHMUS_API_KEY", "")
        self.model = model or os.getenv("LEHMUS_MODEL", "jwwqblcgkizlhxjjbkcp")
        self.endpoint = endpoint or os.getenv(
            "LEHMUS_ENDPOINT", "https://api.lehmus-ai.oulu.fi/v1/responses"
        )
        self.timeout = timeout
        self.reset_usage()
        if not self.api_key or self.api_key == "replace_with_your_key":
            raise LehmusError(
                "Set LEHMUS_API_KEY in your environment or local .env before using Lehmus."
            )
    def reset_usage(self) -> None:
        self.total_usage = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "response_count": 0,
            "responses_without_usage": 0,
        }

    def _record_usage(self, response: dict) -> None:
        self.total_usage["response_count"] += 1

        usage = response.get("usage")

        keys = (
            "input_tokens",
            "output_tokens",
            "total_tokens",
        )

        if not isinstance(usage, dict) or any(
            usage.get(key) is None for key in keys
        ):
            self.total_usage["responses_without_usage"] += 1
            return

        for key in keys:
            self.total_usage[key] += usage[key]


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

        self._record_usage(body)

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
    
    def _send_request(self, payload: dict) -> dict:
        request = Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
                self._record_usage(body)
                return body

        except HTTPError as exc:
            raise LehmusError(f"Lehmus HTTP error: {exc.code}") from exc

        except TimeoutError as exc:
            raise LehmusError(
                f"Lehmus response timed out after {self.timeout} seconds."
            ) from exc

        except URLError as exc:
            raise LehmusError("Could not connect to Lehmus.") from exc

        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LehmusError("Invalid response from Lehmus.") from exc


    def run_with_tools(
        self,
        prompt: str,
        tools: list[dict],
        handlers: dict[str, Callable],
        max_rounds: int = 5,
    ) -> dict:

        if max_rounds < 1:
            raise ValueError("max_rounds must be at least 1.")

        history = [{"role": "user", "content": prompt}]
        tool_log = []
        usage = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        }

        start_time = time.perf_counter()
        allowed_tools = {tool["name"] for tool in tools}

        for step in range(max_rounds + 1):
            payload = {
                "model": self.model,
                "input": history,
                "tools": tools,
                "tool_choice": "auto" if step < max_rounds else "none",
            }

            response = self._send_request(payload)

            if response.get("error") or response.get("status") in (
                "failed", "incomplete", "cancelled"
            ):
                raise LehmusError("Lehmus did not complete the response.")

            for key in usage:
                usage[key] += (response.get("usage") or {}).get(key, 0) or 0

            output = response.get("output", [])
            calls = [
                item for item in output
                if item.get("type") == "function_call"
            ]

            # If no tool is requested, the agent has finished.
            if not calls:
                parts = []

                for item in output:
                    for content in item.get("content", []):
                        if content.get("type") in ("output_text", "text"):
                            parts.append(content.get("text", ""))

                text = response.get("output_text") or "\n".join(parts)

                if not text.strip():
                    raise LehmusError("No final response from Lehmus.")

                return {
                    "text": text.strip(),
                    "tool_calls": tool_log,
                    "usage": usage,
                    "rounds": step + 1,
                    "latency_seconds": round(
                        time.perf_counter() - start_time, 3
                    ),
                }

            if step == max_rounds:
                raise LehmusError("Maximum tool rounds reached.")

            history.extend(output)

            # Execute the tools requested by the model.
            for call in calls:
                name = call["name"]
                arguments = None
                tool_start = time.perf_counter()

                try:
                    if name not in allowed_tools or name not in handlers:
                        raise ValueError(f"Unknown tool: {name}")

                    arguments = json.loads(call["arguments"])

                    if not isinstance(arguments, dict):
                        raise ValueError("Expected a dictionary of arguments.")

                    result = handlers[name](**arguments)
                    json.dumps(result, allow_nan=False)
                    status = "success"

                except Exception as exc:
                    result = {"error": str(exc)}
                    status = "error"

                tool_log.append({
                    "tool": name,
                    "arguments": arguments,
                    "result": result,
                    "status": status,
                    "round": step + 1,
                    "latency_seconds": round(
                        time.perf_counter() - tool_start, 3
                    ),
                })

                # Send the actual tool result back to the model.
                history.append({
                    "type": "function_call_output",
                    "call_id": call["call_id"],
                    "output": json.dumps(result),
                })

        raise LehmusError("Tool execution did not finish.")
