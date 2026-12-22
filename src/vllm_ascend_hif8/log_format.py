"""Remove logging clock prefixes without changing messages or benchmark values."""

import re

_CLOCK = r"\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?"
_DATE = r"(?:\d{4}-)?\d{2}-\d{2}"
_LEVEL = r"(?:DEBUG|INFO|WARNING|WARN|ERROR|CRITICAL|FATAL)"
_PREFIX = r"(?P<prefix>(?:\x1b\[[0-9;]*m|\([^\n)]+\)\s*|\[rank\d+\]:\s*)*)"
_VLLM = re.compile(rf"(?m)^{_PREFIX}(?P<level>{_LEVEL})\s+{_DATE}[ T]{_CLOCK}\s+")
_PYTHON = re.compile(rf"(?m)^{_PREFIX}\[?{_DATE}[ T]{_CLOCK}\]?\s*(?:-\s*)?(?=\[?{_LEVEL}\b)")
_TORCH = re.compile(rf"(?m)^{_PREFIX}(?P<level>[IWEF])\d{{4}}\s+{_CLOCK}\s+")
_ASCEND = re.compile(rf"(?m)^(?P<level>\[{_LEVEL}\])\s+{_DATE}-{_CLOCK}\s+")
_INTERLEAVED = re.compile(rf"(?P<worker>\(Worker[^\n)]+\)\s+)(?P<level>{_LEVEL})\s+{_DATE}[ T]{_CLOCK}\s+")


def without_log_timestamps(text: str) -> str:
    text = _VLLM.sub(r"\g<prefix>\g<level> ", text)
    text = _PYTHON.sub(r"\g<prefix>", text)
    text = _TORCH.sub(r"\g<prefix>\g<level> ", text)
    text = _ASCEND.sub(r"\g<level> ", text)
    return _INTERLEAVED.sub(r"\g<worker>\g<level> ", text)
