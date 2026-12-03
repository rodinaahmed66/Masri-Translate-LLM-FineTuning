from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Iterator, Sequence

from serving.backends.base import PromptTooLongError, StreamChunk
from serving.config import ServeSettings
from serving.schemas import Usage

logger = logging.getLogger(__name__)


class _EventStoppingCriteria:
    """Stop generation when the client disconnects or the server shuts down."""

    def __init__(self, event: threading.Event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        del input_ids, scores, kwargs
        return self.event.is_set()


class HFTranslator:
    """Transformers backend for a merged causal-LM translation checkpoint."""

    def __init__(self, settings: ServeSettings):
        self.settings = settings
        self._model = None
        self._tokenizer = None
        self._loaded = False
        self._load_lock = threading.Lock()
        self._generate_lock = threading.Lock()
        self._device = "cpu"
        self._dtype = "float32"

    @property
    def name(self) -> str:
        return self.settings.MODEL_ID

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def device(self) -> str:
        return self._device

    @property
    def dtype(self) -> str:
        return self._dtype

    def load(self) -> None:
        if self._loaded:
            return

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "The HF backend needs torch and transformers. "
                'Install them with: pip install -e ".[ml]"'
            ) from exc

        with self._load_lock:
            if self._loaded:
                return

            revision = self.settings.MODEL_REVISION or None
            token = self.settings.HF_TOKEN or None
            tokenizer_id = self.settings.TOKENIZER_ID or self.settings.MODEL_ID

            logger.info(
                "loading tokenizer model=%s revision=%s", tokenizer_id, revision
            )
            self._tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_id,
                revision=revision,
                token=token,
                trust_remote_code=self.settings.TRUST_REMOTE_CODE,
            )

            device = self._resolve_device(torch)
            dtype = self._resolve_dtype(torch, device)
            model_kwargs = {
                "revision": revision,
                "token": token,
                "trust_remote_code": self.settings.TRUST_REMOTE_CODE,
                "torch_dtype": dtype,
            }
            if device.startswith("cuda"):
                model_kwargs["device_map"] = "auto"

            logger.info(
                "loading model model=%s revision=%s device=%s dtype=%s",
                self.settings.MODEL_ID,
                revision,
                device,
                dtype,
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self.settings.MODEL_ID, **model_kwargs
            )

            if self.settings.ADAPTER_ID:
                from peft import PeftModel

                logger.info("loading adapter adapter=%s", self.settings.ADAPTER_ID)
                self._model = PeftModel.from_pretrained(
                    self._model,
                    self.settings.ADAPTER_ID,
                    token=token,
                )

            if not device.startswith("cuda"):
                self._model.to(device)
            self._model.eval()

            if self._tokenizer.pad_token_id is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token

            self._device = str(getattr(self._model, "device", device))
            self._dtype = str(next(self._model.parameters()).dtype).replace(
                "torch.", ""
            )
            self._loaded = True
            logger.info(
                "model loaded model=%s device=%s dtype=%s",
                self.settings.MODEL_ID,
                self._device,
                self._dtype,
            )

    def warmup(self) -> None:
        if not self._loaded:
            return
        try:
            list(
                self.stream(
                    [
                        {
                            "role": "user",
                            "content": (
                                "Translate the following English text into "
                                "Egyptian Arabic\n\nhello"
                            ),
                        }
                    ],
                    max_new_tokens=4,
                    temperature=0.0,
                )
            )
        except Exception:
            logger.exception("model warmup failed; serving continues")

    def close(self) -> None:
        self._loaded = False
        self._model = None
        self._tokenizer = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def stream(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[StreamChunk]:
        if not self._loaded:
            self.load()

        with self._generate_lock:
            yield from self._stream_locked(
                messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                cancel_event=cancel_event,
            )

    def _stream_locked(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        cancel_event: threading.Event | None,
    ) -> Iterator[StreamChunk]:
        import torch
        from transformers import StoppingCriteriaList, TextIteratorStreamer

        assert self._tokenizer is not None
        assert self._model is not None

        prompt = self._format_prompt(messages)
        inputs = self._tokenizer(prompt, return_tensors="pt")
        prompt_tokens = int(inputs.input_ids.shape[1])

        available = self.settings.MAX_CONTEXT_TOKENS - prompt_tokens
        if available <= 0:
            raise PromptTooLongError(
                f"prompt is {prompt_tokens} tokens; "
                f"the context limit is {self.settings.MAX_CONTEXT_TOKENS}"
            )
        max_new_tokens = min(max_new_tokens, available)

        model_device = getattr(self._model, "device", self._device)
        inputs = {key: value.to(model_device) for key, value in inputs.items()}

        cancel_event = cancel_event or threading.Event()
        streamer = TextIteratorStreamer(
            self._tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            timeout=1.0,
        )

        generation_kwargs = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "repetition_penalty": 1.05,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
            "stopping_criteria": StoppingCriteriaList(
                [_EventStoppingCriteria(cancel_event)]
            ),
        }
        if temperature > 0:
            generation_kwargs["temperature"] = temperature
            generation_kwargs["top_p"] = 0.95

        holder: dict[str, object] = {}

        def run_generation() -> None:
            try:
                with torch.inference_mode():
                    holder["outputs"] = self._model.generate(**generation_kwargs)
            except Exception as exc:  # pragma: no cover - exercised on real GPU
                holder["error"] = exc
            finally:
                streamer.end()

        thread = threading.Thread(target=run_generation, daemon=True)
        start = time.perf_counter()
        first: float | None = None
        last: float | None = None
        parts: list[str] = []

        thread.start()
        try:
            while True:
                if cancel_event.is_set():
                    break
                try:
                    text = next(streamer)
                except StopIteration:
                    break
                except queue.Empty:
                    if not thread.is_alive():
                        break
                    continue
                if not text:
                    continue
                now = time.perf_counter()
                if first is None:
                    first = now
                last = now
                parts.append(text)
                yield StreamChunk(text=text)
        finally:
            cancel_event.set()
            # Keep the generation lock until the worker really stops. Releasing
            # it early would allow two generate() calls on the same model.
            thread.join()

        error = holder.get("error")
        if isinstance(error, Exception):
            raise error

        outputs = holder.get("outputs")
        if outputs is not None:
            completion_tokens = max(0, int(outputs.sequences.shape[1]) - prompt_tokens)
        else:
            completion_tokens = len(
                self._tokenizer.encode("".join(parts), add_special_tokens=False)
            )

        total_ms = (time.perf_counter() - start) * 1000
        ttft_ms = (first - start) * 1000 if first is not None else None
        tpot_ms = 0.0
        if first is not None and last is not None and completion_tokens > 1:
            tpot_ms = (last - first) * 1000 / (completion_tokens - 1)
        tokens_per_second = None
        if first is not None and last is not None and last > first:
            tokens_per_second = completion_tokens / (last - first)

        yield StreamChunk(
            done=True,
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                ttft_ms=ttft_ms,
                tpot_ms=tpot_ms,
                tokens_per_second=tokens_per_second,
                total_ms=total_ms,
            ),
        )

    def _format_prompt(self, messages: Sequence[dict[str, str]]) -> str:
        assert self._tokenizer is not None
        if getattr(self._tokenizer, "chat_template", None):
            return self._tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=True,
            )
        return (
            "\n\n".join(
                f"{message['role']}: {message['content']}" for message in messages
            )
            + "\n\nassistant:"
        )

    def _resolve_device(self, torch) -> str:
        requested = self.settings.DEVICE.lower()
        if requested == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if requested.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "DEVICE=cuda was requested but CUDA is not available. "
                "Set DEVICE=auto for local development."
            )
        return requested

    def _resolve_dtype(self, torch, device: str):
        requested = self.settings.DTYPE
        if requested != "auto":
            return getattr(torch, requested)
        if device.startswith("cuda"):
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
            return torch.float16
        return torch.float32
