"""Assemble system instruction, passages, question, and answer instruction."""

from __future__ import annotations


class PromptBuilder:
    """Format retrieved chunks and the question into a single model prompt."""

    def __init__(
        self,
        *,
        system_instruction: str | None = None,
        answer_instruction: str | None = None,
        context_header: str = "Passages:",
        question_header: str = "Question:",
    ) -> None:
        self.system_instruction = (
            system_instruction
            or "You are a careful assistant. Answer using only the provided passages. "
            "If the answer is not contained in them, say you do not know."
        )
        self.answer_instruction = (
            answer_instruction or "Write a short, direct answer. Do not repeat the passages."
        )
        self.context_header = context_header
        self.question_header = question_header

    def build(self, query: str, contexts: list[str]) -> str:
        """Build one prompt string: system, numbered contexts, question, answer line."""

        q = query.strip()
        blocks: list[str] = [self.system_instruction.strip(), ""]

        lines: list[str] = []
        for i, c in enumerate(contexts):
            t = c.strip()
            if t:
                lines.append(f"[{i + 1}] {t}")
        ctx_block = "\n".join(lines) if lines else "(no passages retrieved)"
        blocks.append(self.context_header)
        blocks.append(ctx_block)
        blocks.append("")
        blocks.append(self.question_header)
        blocks.append(q)
        blocks.append("")
        blocks.append(self.answer_instruction.strip())
        blocks.append("Answer:")
        return "\n".join(blocks).strip()
