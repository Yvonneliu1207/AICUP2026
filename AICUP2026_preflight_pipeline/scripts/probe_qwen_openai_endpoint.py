#!/usr/bin/env python3
"""Probe a local OpenAI-compatible Qwen3-VL endpoint before running the pipeline."""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from typing import Any

import requests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="auto", help="Exact model ID, or 'auto'.")
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--disable-thinking", action="store_true")
    return parser.parse_args()


def headers(api_key: str) -> dict[str, str]:
    result = {"Content-Type": "application/json"}
    if api_key:
        result["Authorization"] = f"Bearer {api_key}"
    return result


def image_data_url(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(path.suffix.lower(), "application/octet-stream")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def choose_image(explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit
    candidates = sorted(Path("runs").glob("**/02_generate_synthetic/images/*.png"))
    return candidates[0] if candidates else None


def error_message(response: requests.Response) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict):
            return str(payload.get("error", {}).get("message", payload))
    except ValueError:
        pass
    return response.text[:2000]


def main() -> int:
    args = parse_args()
    base_url = args.base_url.rstrip("/")
    session = requests.Session()
    request_headers = headers(args.api_key)

    print(f"[probe] base_url: {base_url}")
    try:
        model_response = session.get(
            f"{base_url}/models",
            headers=request_headers,
            timeout=(10, 30),
        )
    except requests.ConnectionError as exc:
        print(f"[FAIL] No server is listening at {base_url}: {exc}", file=sys.stderr)
        print("       llama.cpp usually uses 8080; vLLM usually uses 8000.", file=sys.stderr)
        return 2
    except requests.Timeout as exc:
        print(f"[FAIL] GET /models timed out: {exc}", file=sys.stderr)
        return 2

    if not model_response.ok:
        print(
            f"[FAIL] GET /models -> HTTP {model_response.status_code}: "
            f"{error_message(model_response)}",
            file=sys.stderr,
        )
        return 3

    try:
        model_payload: dict[str, Any] = model_response.json()
        model_ids = [
            str(item["id"])
            for item in model_payload.get("data", [])
            if isinstance(item, dict) and item.get("id")
        ]
    except (ValueError, TypeError, KeyError) as exc:
        print(f"[FAIL] Invalid /models response: {exc}: {model_response.text[:1000]}", file=sys.stderr)
        return 3

    if not model_ids:
        print(f"[FAIL] Server returned no model IDs: {model_payload!r}", file=sys.stderr)
        return 3

    print("[ok] advertised model IDs:")
    for model_id in model_ids:
        print(f"     - {model_id}")

    if args.model == "auto":
        if len(model_ids) != 1:
            print("[FAIL] --model auto requires exactly one advertised model.", file=sys.stderr)
            return 4
        model = model_ids[0]
    elif args.model in model_ids:
        model = args.model
    else:
        print(
            f"[FAIL] Requested model {args.model!r} is not advertised. "
            f"Use one of: {model_ids}",
            file=sys.stderr,
        )
        return 4

    image = choose_image(args.image)
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "Return exactly this JSON object after inspecting the image when present: "
                '{"status":"ok","vision_input_received":true}'
            ),
        }
    ]
    if image is not None:
        print(f"[probe] image: {image}")
        content.append({"type": "image_url", "image_url": {"url": image_data_url(image)}})
    else:
        print("[probe] no image found; sending a text-only health request")
        content[0]["text"] = 'Return exactly this JSON object: {"status":"ok"}'

    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Return valid JSON only."},
            {"role": "user", "content": content},
        ],
        "temperature": 0.0,
        "max_tokens": 128,
    }
    if args.disable_thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}

    print(f"[probe] POST {base_url}/chat/completions with model={model!r}")
    try:
        response = session.post(
            f"{base_url}/chat/completions",
            headers=request_headers,
            json=body,
            timeout=(10, args.timeout),
        )
    except requests.ConnectionError as exc:
        print(f"[FAIL] Connection lost during chat request: {exc}", file=sys.stderr)
        return 5
    except requests.Timeout as exc:
        print(f"[FAIL] Chat request timed out after {args.timeout}s: {exc}", file=sys.stderr)
        return 5

    if not response.ok:
        print(
            f"[FAIL] POST /chat/completions -> HTTP {response.status_code}: "
            f"{error_message(response)}",
            file=sys.stderr,
        )
        return 6

    try:
        payload = response.json()
        text = payload["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        print(f"[FAIL] Unexpected chat response: {exc}: {response.text[:2000]}", file=sys.stderr)
        return 7

    print("[ok] endpoint accepted the request")
    print(f"[response] {text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
