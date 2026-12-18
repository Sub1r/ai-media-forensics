"""Core forensic analysis engine package with lazy analyzer import for fast startup."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from engine.schemas import ForensicReport, ForensicVisuals, QualityAudit, SignalResult

if TYPE_CHECKING:
    from engine.analyzer import analyze_frame

__all__ = [
    "ForensicReport",
    "ForensicVisuals",
    "QualityAudit",
    "SignalResult",
    "analyze_frame",
]


def __getattr__(name: str) -> Any:
    if name == "analyze_frame":
        from engine.analyzer import analyze_frame

        return analyze_frame
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
