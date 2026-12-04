"""Load test for the gateway.

Local:   locust -f locust/locustfile.py --host http://localhost:8000
Headless: locust -f locust/locustfile.py --host http://localhost:8000 \
          --headless -u 10 -r 2 -t 3m --csv results/u10
Env: DATA_DIR (default "data"), API_KEY, ENABLE_TTS=1 to include /translate-speak.
"""

import json
import os
import random

from locust import HttpUser, between, task

DATA_DIR = os.getenv("DATA_DIR", "data")
HEADERS = {"x-api-key": os.getenv("API_KEY", "")}
ENABLE_TTS = os.getenv("ENABLE_TTS", "0") == "1"

FALLBACK = [
    {"input": "Where is the nearest pharmacy?", "direction": "en2ar"},
    {"input": "I will call you tomorrow morning.", "direction": "en2ar"},
    {"input": "ازيك عامل ايه النهاردة؟", "direction": "ar2en"},
]


def load(name, direction):
    path = os.path.join(DATA_DIR, name)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [
            {"input": r["input"], "direction": direction} for r in json.load(f)[:500]
        ]


EN2AR = load("test_en2ar.json", "en2ar") or [
    r for r in FALLBACK if r["direction"] == "en2ar"
]
AR2EN = load("test_ar2en.json", "ar2en") or [
    r for r in FALLBACK if r["direction"] == "ar2en"
]


class TranslateUser(HttpUser):
    wait_time = between(0.5, 2)

    def _post(self, path, sample, name):
        self.client.post(
            path,
            json={"text": sample["input"], "direction": sample["direction"]},
            headers=HEADERS,
            name=name,
        )

    @task(3)
    def en2ar(self):
        self._post("/translate", random.choice(EN2AR), "/translate [en2ar]")

    @task(3)
    def ar2en(self):
        self._post("/translate", random.choice(AR2EN), "/translate [ar2en]")

    @task(1)
    def speak(self):
        if ENABLE_TTS:
            self._post("/translate-speak", random.choice(EN2AR), "/translate-speak")
