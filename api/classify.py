from collections import Counter
from http.server import BaseHTTPRequestHandler
import json
import math
import os
import re

CACHED_PARAMS = None
WORD_RE = re.compile(r"(?u)\b\w\w+\b")


def get_params():
    global CACHED_PARAMS
    if CACHED_PARAMS is None:
        file_path = os.path.join(os.path.dirname(__file__), "spam_params.json")
        with open(file_path, "r", encoding="utf-8") as f:
            CACHED_PARAMS = json.load(f)
    return CACHED_PARAMS


def run_inference(message: str):
    params = get_params()
    vocab = params["vocab"]
    idf_weights = params["idf_weights"]
    coefficients = params["coefficients"]
    bias = params["bias"]

    word_counts = Counter(WORD_RE.findall(message.lower()))
    vector = {}
    for word, freq in word_counts.items():
        index = vocab.get(word)
        if index is not None:
            vector[index] = freq * idf_weights[index]

    l2_norm = math.sqrt(sum(val * val for val in vector.values()))
    logit = bias
    if l2_norm > 0:
        for index, val in vector.items():
            logit += coefficients[index] * (val / l2_norm)

    spam_prob = 1.0 / (1.0 + math.exp(-max(min(logit, 500), -500)))
    is_spam = spam_prob >= 0.5
    label = "SPAM" if is_spam else "HAM"
    confidence = round((spam_prob if is_spam else 1.0 - spam_prob) * 100, 2)

    return {
        "label": label,
        "spam_flag": is_spam,
        "confidence": confidence,
        "spam_prob": round(spam_prob * 100, 2),
        "char_count": len(message),
    }


class handler(BaseHTTPRequestHandler):
    def respond(self, code, data):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode("utf-8"))

    def do_OPTIONS(self):
        self.respond(200, {"status": "ok"})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw) if raw else {}

            msg = (payload.get("message") or payload.get("text") or "").strip()
            if not msg:
                self.respond(400, {"error": "Message field cannot be empty."})
                return

            output = run_inference(msg)
            self.respond(200, output)
        except Exception as err:
            self.respond(500, {"error": f"Server error: {str(err)}"})