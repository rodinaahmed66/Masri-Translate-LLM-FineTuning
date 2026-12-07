"""Load test for the translate and speak endpoints.

Run from the repo root:

  locust -f loadtest/locustfile.py --host http://localhost:8000

Headless:

  locust -f loadtest/locustfile.py --host http://localhost:8000 \
    --headless -u 10 -r 2 -t 3m --csv results/u10

Environment:
  API_KEY      optional API key (sent as x-api-key)
  DATA_DIR     optional folder with test_en2ar.json / test_ar2en.json
"""

import json
import os
import random

from locust import HttpUser, between, task

API_KEY = os.getenv("API_KEY", "")
HEADERS = {"x-api-key": API_KEY} if API_KEY else {}
DATA_DIR = os.getenv("DATA_DIR", "data")

EN2AR_FALLBACK = [
    "Where is the nearest pharmacy?",
    "I will call you tomorrow morning.",
    "Can you help me find the train station?",
]
AR2EN_FALLBACK = [
    "ازيك عامل ايه النهاردة؟",
    "انا رايح الشغل بكرة الصبح.",
    "فين اقرب صيدلية من هنا؟",
]
SPEAK_FALLBACK = AR2EN_FALLBACK


def load_samples(filename: str, direction: str) -> list[dict]:
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        return []

    with open(path, encoding="utf-8") as f:
        rows = json.load(f)[:500]

    return [{"text": row["input"], "direction": direction} for row in rows]


EN2AR = load_samples("test_en2ar.json", "en2ar") or [
    {"text": text, "direction": "en2ar"} for text in EN2AR_FALLBACK
]
AR2EN = load_samples("test_ar2en.json", "ar2en") or [
    {"text": text, "direction": "ar2en"} for text in AR2EN_FALLBACK
]
SPEAK = [{"text": text} for text in SPEAK_FALLBACK]


class TranslationUser(HttpUser):
    wait_time = between(0.5, 2)

    def post_json(self, path: str, payload: dict, name: str):
        self.client.post(path, json=payload, headers=HEADERS, name=name)

    @task(4)
    def translate_en2ar(self):
        self.post_json("/translate", random.choice(EN2AR), "/translate [en2ar]")

    @task(4)
    def translate_ar2en(self):
        self.post_json("/translate", random.choice(AR2EN), "/translate [ar2en]")

    @task(2)
    def speak(self):
        self.post_json("/speak", random.choice(SPEAK), "/speak")
