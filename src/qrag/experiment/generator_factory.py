"""Construct LLM backends from config."""

from __future__ import annotations

from qrag.config import GenerationConfig
from qrag.generation.base import BaseGenerator
from qrag.generation.hf_generator import HuggingFaceGenerator
from qrag.generation.ollama_generator import OllamaGenerator
from qrag.prompting.prompt_builder import PromptBuilder


def build_prompt_builder(gen: GenerationConfig) -> PromptBuilder:
    return PromptBuilder(
        system_instruction=gen.system_instruction,
        answer_instruction=gen.answer_instruction,
    )


def build_generator(gen: GenerationConfig, prompt_builder: PromptBuilder) -> BaseGenerator:
    backend = str(gen.backend).lower().strip()
    if backend in {"huggingface", "hf", "transformers"}:
        return HuggingFaceGenerator(
            gen.hf_model,
            task=gen.hf_task,
            max_new_tokens=gen.max_new_tokens,
            device=gen.hf_device,
            prompt_builder=prompt_builder,
        )
    if backend in {"ollama", "local_ollama"}:
        return OllamaGenerator(
            gen.ollama_model,
            base_url=gen.ollama_base_url,
            timeout_s=gen.ollama_timeout_s,
            retries=gen.ollama_retries,
            retry_backoff_s=gen.ollama_retry_backoff_s,
            prompt_builder=prompt_builder,
        )
    raise ValueError(
        f"generation.backend must be 'huggingface' or 'ollama'; got {gen.backend!r}"
    )
