"""Hugging Face Transformers–based generation (seq2seq or causal)."""

from __future__ import annotations

from qrag.generation.base import BaseGenerator
from qrag.prompting.prompt_builder import PromptBuilder


class HuggingFaceGenerator(BaseGenerator):
    """Run a HF model via ``transformers.pipeline`` (task from config)."""

    def __init__(
        self,
        model_name: str,
        *,
        task: str = "text2text-generation",
        max_new_tokens: int = 256,
        device: int | str | None = None,
        prompt_builder: PromptBuilder | None = None,
    ) -> None:
        self.model_name = model_name
        self.task = task
        self.max_new_tokens = int(max_new_tokens)
        self._device = device
        self._prompt_builder = prompt_builder or PromptBuilder()
        self._pipe = None

    def _lazy_pipe(self):
        if self._pipe is not None:
            return self._pipe
        try:
            import torch
            from transformers import pipeline
        except ImportError as e:
            raise RuntimeError(
                "transformers/torch required for HuggingFaceGenerator"
            ) from e

        dev = self._device
        if dev is None:
            dev = 0 if torch.cuda.is_available() else -1
        self._pipe = pipeline(self.task, model=self.model_name, device=dev)
        return self._pipe

    def generate(self, query: str, contexts: list[str]) -> str:
        prompt = self._prompt_builder.build(query, contexts)
        pipe = self._lazy_pipe()
        tok = pipe.tokenizer
        eos = getattr(tok, "eos_token_id", None)
        pad = getattr(tok, "pad_token_id", None) or eos

        t = str(self.task).lower()
        if "text2text" in t:
            out = pipe(
                prompt,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        else:
            out = pipe(
                prompt,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=pad,
            )
        if not out:
            return ""
        text = out[0].get("generated_text", "")
        if not isinstance(text, str):
            return ""
        if "text2text" not in t and prompt in text:
            text = text.split(prompt, 1)[-1].strip()
        return text.strip()
