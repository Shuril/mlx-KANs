"""Pytest configuration for cross-platform (Metal + CPU-only) test execution."""

from __future__ import annotations

import mlx.core as mx
import pytest

_HAS_METAL = mx.metal.is_available()

_METAL_UNAVAILABLE_MARKERS = (
    "[metal_kernel] No Metal back-end.",
    "Metal support not compiled on this platform",
    "Metal GPU unavailable",
    "Metal not available",
)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """On non-Metal platforms, skip tests that fail solely due to missing Metal support."""
    outcome = yield
    if _HAS_METAL:
        return
    report = outcome.get_result()
    if report.when in ("setup", "call") and report.failed and call.excinfo is not None:
        exc = call.excinfo.value
        if isinstance(exc, RuntimeError):
            msg = str(exc)
            if any(marker in msg for marker in _METAL_UNAVAILABLE_MARKERS):
                fspath, lineno, _ = item.reportinfo()
                report.outcome = "skipped"
                if hasattr(report, "wasxfail"):
                    delattr(report, "wasxfail")
                report.longrepr = (
                    str(fspath),
                    (lineno + 1) if lineno is not None else 1,
                    f"Skipped: Metal backend unavailable ({msg})",
                )
