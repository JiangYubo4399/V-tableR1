"""Minimal HTTP service for a sigmoid regression VLM critic checkpoint."""

from __future__ import annotations

import argparse
import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO

import torch
from PIL import Image
from transformers import AutoModelForSequenceClassification, AutoProcessor


def decode_image(data_uri: str) -> Image.Image:
    if not data_uri.startswith("data:") or ";base64," not in data_uri:
        raise ValueError("image must be a base64 data URI")
    encoded = data_uri.split(",", 1)[1]
    return Image.open(BytesIO(base64.b64decode(encoded))).convert("RGB")


class Critic:
    def __init__(self, model_path: str, trust_remote_code: bool, output_is_probability: bool):
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            trust_remote_code=trust_remote_code,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            num_labels=1,
        ).eval()
        self.output_is_probability = output_is_probability
        self.lock = threading.Lock()

    @torch.inference_mode()
    def score(self, payload: dict) -> float:
        image = decode_image(payload["image"])
        text = (
            f"{payload.get('system_prompt', '')}\n\n"
            f"Question or statement:\n{payload['question']}\n\n"
            f"Anchored trajectory:\n{payload['trajectory']}"
        )
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": image}, {"type": "text", "text": text}],
            }
        ]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[prompt], images=[image], padding=True, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
        with self.lock:
            output = self.model(**inputs)
        raw_score = output.logits.float().reshape(-1)[0]
        score = raw_score if self.output_is_probability else torch.sigmoid(raw_score)
        return float(score.clamp(0, 1).item())


def make_handler(critic: Critic):
    class Handler(BaseHTTPRequestHandler):
        def _json(self, status: int, value: dict) -> None:
            body = json.dumps(value).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._json(200, {"status": "ok"})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/score":
                self._json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length))
                self._json(200, {"process_score": critic.score(payload)})
            except Exception as error:
                self._json(400, {"error": str(error)})

        def log_message(self, format, *args):
            return

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output-is-probability", action="store_true")
    args = parser.parse_args()
    critic = Critic(args.model, args.trust_remote_code, args.output_is_probability)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(critic))
    print(f"V-tableR1 critic listening on http://{args.host}:{args.port}/score")
    server.serve_forever()


if __name__ == "__main__":
    main()
