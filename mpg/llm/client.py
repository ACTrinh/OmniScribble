from __future__ import annotations

import json
import mimetypes
import time
from pathlib import Path
from typing import Type, TypeVar

from pydantic import BaseModel, ValidationError

from ..config import MPGConfig
from .cache import ResponseCache

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

T = TypeVar("T", bound=BaseModel)

class GeminiClient:

    def __init__(self, cfg: MPGConfig, cache: ResponseCache):
        self.cfg = cfg
        self.cache = cache
        self._client = None

    def _ensure(self):
        if self._client is None:
            if genai is None:
                raise RuntimeError("google-genai is not installed")
            self._client = genai.Client()
        return self._client

    def _image_part(self, image_path: str | Path | None):
        if image_path is None:
            return None
        data = Path(image_path).read_bytes()
        mime = mimetypes.guess_type(str(image_path))[0] or "image/png"
        return types.Part.from_bytes(data=data, mime_type=mime)

    def structured(
        self,
        stage: str,
        system: str,
        user: str,
        schema: Type[T],
        *,
        image_path: str | Path | None = None,
        temperature: float = 0.2,
        seed: int | None = None,
        fallback: T | None = None,
    ) -> T | None:

        key = ResponseCache.key(
            model=self.cfg.model, stage=stage, system=system, user=user,
            schema=schema.__name__, image=str(image_path or ""),
            temperature=temperature, seed=seed,
        )
        raw = self.cache.get(stage, key)
        if raw is None:
            if self.cfg.use_mock:
                return fallback
            raw = self._call(system, user, schema, image_path, temperature, seed)
            if raw is None:
                return fallback
            self.cache.put(stage, key, raw, meta={"temperature": temperature, "seed": seed})

        try:
            return schema.model_validate_json(raw)
        except ValidationError as exc:
            print(f"[MPG][WARNING] {stage}: response failed {schema.__name__} validation: {exc}")
            return fallback

    def text(
        self,
        stage: str,
        system: str,
        user: str,
        *,
        image_path: str | Path | None = None,
        temperature: float = 0.0,
        seed: int | None = None,
        fallback: str = "",
    ) -> str:

        key = ResponseCache.key(
            model=self.cfg.model, stage=stage, system=system, user=user,
            image=str(image_path or ""), temperature=temperature, seed=seed,
        )
        raw = self.cache.get(stage, key)
        if raw is None:
            if self.cfg.use_mock:
                return fallback
            raw = self._call(system, user, None, image_path, temperature, seed)
            if raw is None:
                return fallback
            self.cache.put(stage, key, raw)
        return raw

    def _call(self, system, user, schema, image_path, temperature, seed, retries=3):
        try:
            client = self._ensure()
        except Exception as exc:
            print(f"[MPG][WARNING] Gemini unavailable ({type(exc).__name__}): {str(exc)[:120]}")
            return None
        config_kw = dict(
            system_instruction=system or None,
            temperature=temperature,
            max_output_tokens=self.cfg.max_output_tokens,
        )
        if seed is not None:
            config_kw["seed"] = seed
        if schema is not None:
            config_kw["response_mime_type"] = "application/json"
            config_kw["response_schema"] = schema

        parts = [p for p in (self._image_part(image_path), user) if p is not None]

        for attempt in range(retries):
            try:
                resp = client.models.generate_content(
                    model=self.cfg.model,
                    contents=parts,
                    config=types.GenerateContentConfig(**config_kw),
                )
                return resp.text
            except Exception as exc:
                msg = str(exc)
                transient = any(s in msg for s in ("503", "429", "500", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
                if attempt == retries - 1 or not transient:
                    print(f"[MPG][WARNING] Gemini call failed ({type(exc).__name__}): {msg[:160]}")
                    return None
                time.sleep(2.0 * (attempt + 1))
        return None
