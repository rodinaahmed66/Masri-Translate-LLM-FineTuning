import json
import re
import time

from deepeval.models import DeepEvalBaseLLM
from openai import OpenAI, RateLimitError

from configs import get_settings

THINK = re.compile(r"<think>.*?</think>", re.S)
JSON_BLOCK = re.compile(r"\{.*\}", re.S)


class GroqJudge(DeepEvalBaseLLM):
    def __init__(self, model=None):
        s = get_settings()
        self.model = model or s.JUDGE_MODEL
        self.client = OpenAI(api_key=s.GROQ_API_KEY, base_url=s.GROQ_BASE_URL)

    def get_model_name(self):
        return self.model

    def load_model(self):
        return self.client

    @staticmethod
    def construct_prompt(role: str, prompt: str):
        return {"role": role, "content": prompt}

    def generate(self, prompt, schema=None):
        s = get_settings()
        last = None
        for attempt in range(s.MAX_RETRIES):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[self.construct_prompt("user", prompt)],
                    temperature=s.JUDGE_TEMPERATURE
                    if attempt == 0
                    else 0.3,  # at 0 a retry gives the same reply
                    max_tokens=s.JUDGE_MAX_TOKENS,
                )
                if (
                    not response
                    or not response.choices
                    or not response.choices[0].message
                ):
                    raise RuntimeError("empty response from judge model")
                if response.choices[0].finish_reason == "length":
                    raise RuntimeError(
                        "reply cut off by max_tokens: raise JUDGE_MAX_TOKENS"
                    )
                text = THINK.sub("", response.choices[0].message.content or "").strip()
                if schema is None:
                    return text
                found = JSON_BLOCK.search(
                    text
                )  # DeepEval wants a typed object (score + reason)
                return schema(**json.loads(found.group() if found else text))
            except RateLimitError as e:
                last = e
                msg = str(e)
                if "per day" in msg.lower() or "TPD" in msg or "RPD" in msg:
                    # a daily quota does not come back in seconds: stop instead of waiting
                    raise RuntimeError(
                        f"Groq DAILY limit reached. Wait for the reset or use another model. {msg[:300]}"
                    )
                try:
                    wait = float(e.response.headers.get("retry-after", 30)) + 2
                except Exception:
                    wait = 30
                print(f"  rate limit, waiting {wait:.0f}s: {msg[:300]}")
                time.sleep(min(wait, 120))
            except Exception as e:
                last = e
                print(
                    f"  judge retry {attempt + 1}/{s.MAX_RETRIES}: {type(e).__name__}: {str(e)[:300]}"
                )
                time.sleep(min(5 * (attempt + 1), 15))
        raise RuntimeError(
            f"judge failed after {s.MAX_RETRIES} tries: {type(last).__name__}: {last}"
        )

    async def a_generate(self, prompt, schema=None):
        return self.generate(prompt, schema)
