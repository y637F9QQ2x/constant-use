"""The exceptions of the core.

Everything the core raises on purpose is a :class:`ConstantUseError`, except
``TypeError`` and ``ValueError`` for wrong arguments of a public function.
"""

from __future__ import annotations

__all__ = ("AnalysisCancelled", "ConstantUseError", "LimitError", "ParseError")


class ConstantUseError(Exception):
    """Base class of every error the core raises on purpose."""


class ParseError(ConstantUseError):
    """Bytes or analysis data that cannot be read (out of bounds, malformed, the wrong type)."""


class LimitError(ConstantUseError):
    """A work or size cap was reached inside a parser."""


class AnalysisCancelled(ConstantUseError):
    """The caller asked to stop (the background task was cancelled)."""
