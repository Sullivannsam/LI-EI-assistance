"""Image understanding: describe camera snapshots or webcam frames.

Uses the same brain backend by default (Anthropic Claude or local Ollama
with a vision model such as llava).
"""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING

import requests

if TYPE_CHECKING:
    from .config import Config


class VisionError(RuntimeError):
    pass


class Vision:
    def __init__(self, cfg: "Config") -> None:
        self.cfg = cfg
        backend = str(cfg.get("vision.backend", "auto"))
        self.backend = (
            str(cfg.get("brain.backend", "anthropic")) if backend == "auto" else backend
        ).lower()

    @staticmethod
    def to_jpeg_data_uri(image_bytes: bytes) -> str:
        return base64.b64encode(image_bytes).decode("utf-8")

    def describe(
        self,
        image_bytes: bytes,
        question: str = "Describe what you see. Be brief and factual.",
    ) -> str:
        if self.backend == "anthropic":
            return self._anthropic(image_bytes, question)
        if self.backend == "ollama":
            return self._ollama(image_bytes, question)
        raise VisionError(f"Unknown vision backend: {self.backend}")

    # ---------- backends ----------

    def _anthropic(self, image_bytes: bytes, question: str) -> str:
        import anthropic

        api_key = self.cfg.require_env("ANTHROPIC_API_KEY")
        model = str(
            self.cfg.get("vision.anthropic_model", "claude-3-5-sonnet-20241022")
        )
        client = anthropic.Anthropic(api_key=api_key)
        message = client.messages.create(
            model=model,
            max_tokens=int(self.cfg.get("vision.max_tokens", 512)),
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": self.to_jpeg_data_uri(image_bytes),
                            },
                        },
                        {"type": "text", "text": question},
                    ],
                }
            ],
        )
        return "".join(
            block.text for block in message.content if getattr(block, "type", "") == "text"
        ).strip()

    def _ollama(self, image_bytes: bytes, question: str) -> str:
        host = str(self.cfg.get("brain.ollama.host", "http://127.0.0.1:11434")).rstrip("/")
        model = str(self.cfg.get("vision.ollama_model", "llava:latest"))
        response = requests.post(
            f"{host}/api/chat",
            json={
                "model": model,
                "stream": False,
                "messages": [
                    {
                        "role": "user",
                        "content": question,
                        "images": [self.to_jpeg_data_uri(image_bytes)],
                    }
                ],
            },
            timeout=180,
        )
        response.raise_for_status()
        return str(response.json().get("message", {}).get("content", "")).strip()
