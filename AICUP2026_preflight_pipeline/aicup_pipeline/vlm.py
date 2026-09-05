from __future__ import annotations

import base64
import json
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import requests


class VLMClient(ABC):
    """Minimal adapter used by quality-gate and root-cause agents."""

    @abstractmethod
    def classify_for_quality(
        self,
        image_path: str | Path,
        allowed_types: list[str],
        heuristic_score: float,
        roi_path: str | Path | None = None,
        expected_type: str | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def explain_root_cause(
        self,
        image_path: str | Path,
        defect_type: str,
        bbox_xyxy: list[int],
        knowledge: list[dict[str, Any]],
        fallback: dict[str, Any],
    ) -> dict[str, Any]:
        return fallback


class MockVLMClient(VLMClient):
    """Deterministic stand-in for end-to-end orchestration tests."""

    def __init__(self, expected_lookup: dict[str, str] | None = None) -> None:
        self.expected_lookup = expected_lookup or {}

    def classify_for_quality(
        self,
        image_path: str | Path,
        allowed_types: list[str],
        heuristic_score: float,
        roi_path: str | Path | None = None,
        expected_type: str | None = None,
    ) -> dict[str, Any]:
        image_key = str(Path(image_path).resolve())
        expected = expected_type or self.expected_lookup.get(image_key)
        predicted = expected if expected in allowed_types and heuristic_score >= 0.42 else "unknown"
        confidence = max(0.05, min(0.99, 0.35 + 0.65 * heuristic_score))
        return {
            "predicted_type": predicted,
            "confidence": round(confidence, 4),
            "visual_evidence": "mock-vlm uses the generator manifest only for interface testing",
            "quality_ok": predicted != "unknown" and confidence >= 0.55,
            "backend": "mock",
        }


class OpenAICompatibleVLMClient(VLMClient):
    """Adapter for a local OpenAI-compatible multimodal endpoint.

    The client performs a one-time ``GET /v1/models`` probe before the first
    chat request. This catches the two most common local-serving problems early:

    1. no server is listening at the configured host/port; and
    2. the configured model name does not match the server's actual model ID.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        timeout_seconds: int = 120,
        temperature: float = 0.0,
        max_tokens: int = 600,
        auto_detect_model: bool = True,
        connect_timeout_seconds: int = 10,
        request_retries: int = 2,
        disable_thinking: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.auto_detect_model = auto_detect_model
        self.connect_timeout_seconds = connect_timeout_seconds
        self.request_retries = max(0, request_retries)
        self.disable_thinking = disable_thinking
        self._resolved_model: str | None = None
        self._session = requests.Session()

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _timeout(self) -> tuple[int, int]:
        return (self.connect_timeout_seconds, self.timeout_seconds)

    @staticmethod
    def _image_data_url(path: str | Path) -> str:
        image_path = Path(path)
        if not image_path.is_file():
            raise FileNotFoundError(f"VLM image does not exist: {image_path}")
        suffix = image_path.suffix.lower()
        mime = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
        }.get(suffix, "application/octet-stream")
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        stripped = text.strip()
        if stripped.startswith("```"):
            stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
            stripped = re.sub(r"\s*```$", "", stripped)
        try:
            payload = json.loads(stripped)
            if isinstance(payload, dict):
                return payload
        except json.JSONDecodeError:
            pass
        match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
        if not match:
            raise ValueError(f"VLM response did not contain JSON: {text[:300]}")
        payload = json.loads(match.group(0))
        if not isinstance(payload, dict):
            raise TypeError("VLM JSON response must be an object")
        return payload

    def _connection_error(self, exc: Exception) -> RuntimeError:
        return RuntimeError(
            "Cannot connect to the OpenAI-compatible VLM server at "
            f"{self.base_url!r}. The pipeline is an HTTP client and does not "
            "load Qwen by itself. Start the inference server or correct the "
            "host/port in the YAML. Common defaults are vLLM=8000 and "
            "llama.cpp=8080. Original error: "
            f"{exc}"
        )

    def _server_model_ids(self) -> list[str]:
        endpoint = f"{self.base_url}/models"
        try:
            response = self._session.get(
                endpoint,
                headers=self._headers(),
                timeout=(self.connect_timeout_seconds, min(30, self.timeout_seconds)),
            )
        except requests.ConnectionError as exc:
            raise self._connection_error(exc) from exc
        except requests.Timeout as exc:
            raise RuntimeError(f"Timed out probing VLM model list at {endpoint}: {exc}") from exc

        if not response.ok:
            raise RuntimeError(
                f"VLM model-list probe failed: HTTP {response.status_code} at {endpoint}: "
                f"{response.text[:1000]}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise RuntimeError(
                f"VLM model-list endpoint returned non-JSON at {endpoint}: {response.text[:500]}"
            ) from exc

        data = payload.get("data", []) if isinstance(payload, dict) else []
        model_ids = [str(item.get("id")) for item in data if isinstance(item, dict) and item.get("id")]
        if not model_ids:
            raise RuntimeError(f"No model IDs were returned by {endpoint}: {payload!r}")
        return model_ids

    def _resolve_model(self) -> str:
        if self._resolved_model is not None:
            return self._resolved_model

        model_ids = self._server_model_ids()
        if self.model in model_ids:
            self._resolved_model = self.model
            return self._resolved_model

        if self.auto_detect_model and len(model_ids) == 1:
            self._resolved_model = model_ids[0]
            print(
                "[vlm] configured model ID does not match the server; "
                f"using advertised ID: {self._resolved_model}"
            )
            return self._resolved_model

        raise RuntimeError(
            f"Configured VLM model {self.model!r} is not advertised by {self.base_url}/models. "
            f"Available IDs: {model_ids}. Set the YAML model to an exact ID, enable "
            "auto_detect_model when only one model is served, or launch the server with "
            "a matching alias/served-model-name."
        )

    def _post_chat(self, body: dict[str, Any]) -> dict[str, Any]:
        endpoint = f"{self.base_url}/chat/completions"
        last_error: Exception | None = None

        for attempt in range(self.request_retries + 1):
            try:
                response = self._session.post(
                    endpoint,
                    headers=self._headers(),
                    json=body,
                    timeout=self._timeout(),
                )
            except requests.ConnectionError as exc:
                last_error = self._connection_error(exc)
            except requests.Timeout as exc:
                last_error = RuntimeError(
                    f"VLM request timed out after {self.timeout_seconds}s at {endpoint}: {exc}"
                )
            else:
                if response.ok:
                    try:
                        payload = response.json()
                    except ValueError as exc:
                        raise RuntimeError(
                            f"VLM endpoint returned non-JSON: {response.text[:1000]}"
                        ) from exc
                    if not isinstance(payload, dict):
                        raise RuntimeError(f"Unexpected VLM response type: {type(payload).__name__}")
                    return payload

                message = response.text[:2000]
                try:
                    error_payload = response.json()
                    message = str(error_payload.get("error", {}).get("message", message))
                except ValueError:
                    pass

                error = RuntimeError(
                    f"VLM chat request failed: HTTP {response.status_code} at {endpoint}: {message}"
                )
                if response.status_code < 500 or attempt >= self.request_retries:
                    raise error
                last_error = error

            if attempt < self.request_retries:
                time.sleep(2**attempt)

        assert last_error is not None
        raise last_error

    def _chat(
        self,
        image_path: str | Path,
        prompt: str,
        extra_image_paths: list[str | Path] | None = None,
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": self._image_data_url(image_path)}}
        ]
        for extra_path in extra_image_paths or []:
            content.append({"type": "image_url", "image_url": {"url": self._image_data_url(extra_path)}})
        content.append({"type": "text", "text": prompt})
        body: dict[str, Any] = {
            "model": self._resolve_model(),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {
                    "role": "system",
                    "content": "Return exactly one valid JSON object and no Markdown fences.",
                },
                {
                    "role": "user",
                    "content": content,
                },
            ],
        }
        if self.disable_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}

        payload = self._post_chat(body)
        try:
            text = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected VLM response schema: {payload!r}") from exc
        if isinstance(text, list):
            text = "".join(
                str(part.get("text", "")) if isinstance(part, dict) else str(part)
                for part in text
            )
        return self._extract_json(str(text))

    def classify_for_quality(
        self,
        image_path: str | Path,
        allowed_types: list[str],
        heuristic_score: float,
        roi_path: str | Path | None = None,
        expected_type: str | None = None,
    ) -> dict[str, Any]:
        image_note = (
            "你會收到兩張影像：第一張是完整 EL-like panel，第二張是瑕疵 ROI 的放大裁切。"
            "請以第二張判斷 morphology，以第一張判斷位置與整體脈絡。"
            if roi_path is not None
            else "你會收到一張完整 EL-like panel。"
        )
        target_note = (
            f"生成器目標類別是 {expected_type}。這只是待驗證假設；不要因為看到目標名稱就自動接受。"
            if expected_type
            else ""
        )
        prompt = f"""
你是太陽能板瑕疵資料品質檢核 Agent。{image_note}
{target_note}
允許類別：{allowed_types}
請先判斷 ROI/影像中是否存在可辨識異常，再獨立分類；若不確定就回 unknown。
請只輸出 JSON：
{{
  "predicted_type": "允許類別之一或 unknown",
  "confidence": 0.0,
  "visual_evidence": "可直接從影像觀察到的證據",
  "quality_ok": true
}}
quality_ok 只有在瑕疵可辨識、位置合理、且沒有明顯生成破綻時才可為 true。
不要因為瑕疵在全圖很小就直接拒絕；小瑕疵請優先依放大 ROI 判讀。
""".strip()
        extras = [roi_path] if roi_path is not None else None
        result = self._chat(image_path, prompt, extra_image_paths=extras)
        result["backend"] = "openai_compatible"
        result["heuristic_score"] = heuristic_score
        return result

    def explain_root_cause(
        self,
        image_path: str | Path,
        defect_type: str,
        bbox_xyxy: list[int],
        knowledge: list[dict[str, Any]],
        fallback: dict[str, Any],
    ) -> dict[str, Any]:
        prompt = f"""
你是太陽能板失效分析 Agent。候選瑕疵類別為 {defect_type}，候選 bbox 為 {bbox_xyxy}。
以下是檢索到的知識條目：
{json.dumps(knowledge, ensure_ascii=False, indent=2)}
請以影像可見證據與知識條目為依據，只輸出 JSON：
{{
  "type": "{defect_type}",
  "bbox": {bbox_xyxy},
  "severity": "minor|moderate|severe",
  "confidence": 0.0,
  "visual_evidence": "可觀察證據",
  "root_cause": {{
    "primary": "主因",
    "alternatives": ["替代假設"],
    "reasoning": "證據到結論的精簡可稽核說明",
    "knowledge_refs": ["條目 id"]
  }},
  "abstain": false
}}
若證據不足，將 abstain 設為 true 並降低 confidence；不要補造不存在的證據。
""".strip()
        try:
            return self._chat(image_path, prompt)
        except Exception:
            # A serving outage should not destroy the entire preflight run.
            fallback = dict(fallback)
            fallback["vlm_fallback_used"] = True
            return fallback


def build_vlm_client(config: dict[str, Any], expected_lookup: dict[str, str] | None = None) -> VLMClient:
    mode = str(config.get("mode", "mock")).lower()
    if mode == "mock":
        return MockVLMClient(expected_lookup=expected_lookup)
    if mode in {"openai", "openai_compatible", "local_qwen"}:
        return OpenAICompatibleVLMClient(
            base_url=str(config.get("base_url", "http://127.0.0.1:8000/v1")),
            model=str(config.get("model", "Qwen/Qwen3-VL-30B-A3B-Instruct")),
            api_key=str(config.get("api_key", "EMPTY")),
            timeout_seconds=int(config.get("timeout_seconds", 120)),
            temperature=float(config.get("temperature", 0.0)),
            max_tokens=int(config.get("max_tokens", 600)),
            auto_detect_model=bool(config.get("auto_detect_model", True)),
            connect_timeout_seconds=int(config.get("connect_timeout_seconds", 10)),
            request_retries=int(config.get("request_retries", 2)),
            disable_thinking=bool(config.get("disable_thinking", False)),
        )
    raise ValueError(f"Unsupported VLM mode: {mode}")
