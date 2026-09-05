from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from aicup_pipeline.vlm import OpenAICompatibleVLMClient


PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


class _Handler(BaseHTTPRequestHandler):
    captured_body = None

    def log_message(self, format, *args):  # noqa: A003
        return

    def do_GET(self):  # noqa: N802
        if self.path != "/v1/models":
            self.send_error(404)
            return
        payload = {"object": "list", "data": [{"id": "server-advertised-model"}]}
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        type(self).captured_body = json.loads(self.rfile.read(length).decode("utf-8"))
        content = json.dumps(
            {
                "predicted_type": "micro_crack",
                "confidence": 0.91,
                "visual_evidence": "test",
                "quality_ok": True,
            }
        )
        payload = {"choices": [{"message": {"content": content}}]}
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_model_auto_detection_and_multimodal_payload(tmp_path: Path):
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        image_path = tmp_path / "image.png"
        image_path.write_bytes(PNG_1X1)
        client = OpenAICompatibleVLMClient(
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            model="configured-name-does-not-match",
            auto_detect_model=True,
            request_retries=0,
            timeout_seconds=5,
        )
        roi_path = tmp_path / "roi.png"
        roi_path.write_bytes(PNG_1X1)
        result = client.classify_for_quality(
            image_path=image_path,
            roi_path=roi_path,
            expected_type="micro_crack",
            allowed_types=["micro_crack"],
            heuristic_score=0.8,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert result["predicted_type"] == "micro_crack"
    assert result["backend"] == "openai_compatible"
    assert _Handler.captured_body["model"] == "server-advertised-model"
    user_content = _Handler.captured_body["messages"][1]["content"]
    assert user_content[0]["type"] == "image_url"
    assert user_content[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert user_content[1]["type"] == "image_url"
    assert user_content[2]["type"] == "text"
    assert "生成器目標類別是 micro_crack" in user_content[2]["text"]
