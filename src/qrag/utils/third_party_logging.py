"""Quiet noisy third-party logs unless ``QRAG_VERBOSE_HF_LOAD`` is set."""

from __future__ import annotations

import logging
import os
import threading

_lock = threading.Lock()
_applied = False


class _DropLoadReportFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return ("LOAD REPORT" not in msg) and ("embeddings.position_ids" not in msg)


def configure_third_party_loggers() -> None:
    """Lower verbosity for Hugging Face Transformers weight *LOAD REPORT* (expected key mismatches on ST checkpoints).

    Idempotent. Set ``QRAG_VERBOSE_HF_LOAD=1`` to restore default reporting.
    Does not affect HF Hub auth: use ``HF_TOKEN`` or ``huggingface-cli login`` for that.
    """

    global _applied
    with _lock:
        if _applied:
            return
        _applied = True
        if os.environ.get("QRAG_VERBOSE_HF_LOAD", "").strip().lower() in ("1", "true", "yes"):
            return
        lr = logging.getLogger("transformers.utils.loading_report")
        lr.setLevel(logging.ERROR)
        lr.propagate = False
        lr.disabled = True
        logging.getLogger("transformers").addFilter(_DropLoadReportFilter())
