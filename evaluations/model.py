import asyncio
import json
import threading
import time
import os
import re
from typing import Type
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from deepeval.models import DeepEvalBaseLLM, GeminiModel

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    raise ValueError("Missing GROQ_API_KEY in .env or environment")


def _parse_schema(raw_text: str, schema: Type[BaseModel]) -> BaseModel:
    cleaned = raw_text.strip()
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(1)
    return schema.model_validate_json(cleaned)


class GroqJudgeModel(DeepEvalBaseLLM):
    def __init__(
        self,
        model_name: str = "openai/gpt-oss-120b",
        temperature: float = 0.0,
        max_retries: int = 3,
    ):
        self._model_name = model_name
        self._chat_model = ChatGroq(
            model=model_name,
            api_key=groq_api_key,
            temperature=temperature,
            max_retries=max_retries,
        )
        super().__init__(model_name=model_name)

    def load_model(self) -> ChatGroq:
        return self._chat_model

    def get_model_name(self) -> str:
        return f"groq:{self._model_name}"

    def generate(self, prompt: str, schema: Type[BaseModel] | None = None):
        if schema is not None:
            try:
                return self._chat_model.with_structured_output(schema).invoke(prompt)
            except Exception:
                json_prompt = (
                    f"{prompt}\n\nRespond ONLY with valid JSON matching this schema:\n"
                    f"{json.dumps(schema.model_json_schema())}"
                )
                content = self._chat_model.invoke(json_prompt).content
                return _parse_schema(str(content), schema)
        return self._chat_model.invoke(prompt).content

    async def a_generate(self, prompt: str, schema: Type[BaseModel] | None = None):
        if schema is not None:
            try:
                return await self._chat_model.with_structured_output(schema).ainvoke(prompt)
            except Exception:
                json_prompt = (
                    f"{prompt}\n\nRespond ONLY with valid JSON matching this schema:\n"
                    f"{json.dumps(schema.model_json_schema())}"
                )
                res = await self._chat_model.ainvoke(json_prompt)
                return _parse_schema(str(res.content), schema)
        res = await self._chat_model.ainvoke(prompt)
        return res.content


# Groq judge kept for reference: every Groq free-tier model is capped at 8k tokens/min,
# and a TaskCompletion judge prompt (with the full agent trace) is ~12k tokens, so it 413s.
# eval_model = GroqJudgeModel(model_name="openai/gpt-oss-120b")


class RateLimitedGeminiModel(GeminiModel):
    """GeminiModel that spaces out judge calls to respect a requests-per-minute cap."""

    def __init__(self, *args, requests_per_minute: int, **kwargs):
        super().__init__(*args, **kwargs)
        self._interval = 60.0 / requests_per_minute
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def _reserve_wait(self) -> float:
        # Reserve the next free time slot and return how long to wait for it.
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self._interval
            return slot - now

    def generate(self, *args, **kwargs):
        time.sleep(self._reserve_wait())
        return super().generate(*args, **kwargs)

    async def a_generate(self, *args, **kwargs):
        await asyncio.sleep(self._reserve_wait())
        return await super().a_generate(*args, **kwargs)


# Free tier for gemini-3.5-flash-lite is 15 requests/min; stay a bit under it.
# google-genai defaults to API v1, which rejects JSON mode, so force v1beta.
eval_model = RateLimitedGeminiModel(
    model="gemini-3.5-flash-lite",
    temperature=0,
    requests_per_minute=12,
    http_options={"api_version": "v1beta"},
)

