"""src.figures — the certified display helpers (Phase 1e section 3.2).

Section 3.2 says "figures are made only through helpers in src/figures/". The
implementation is the single self-contained file src/plot_helpers.py, because
that file is also copied flat into the sandbox run directory next to
analysis_helpers.py (generated code calls "import plot_helpers" and cannot
import src.*). This package re-exports it so in-repo code can use the same
namespace::

    from src.figures import forest_plot, calibration_plot
    # or
    from src.figures import plot_helpers

Adding a figure kind means adding it to src/plot_helpers.py and to its __all__,
never calling matplotlib directly from the analysis code.
"""
from __future__ import annotations

try:  # normal repository import
    from src import plot_helpers as plot_helpers
    from src.plot_helpers import *  # noqa: F401,F403
except ImportError:  # pragma: no cover - flat import when the file is copied alone
    import plot_helpers as plot_helpers  # type: ignore[no-redef]

__all__ = list(getattr(plot_helpers, "__all__", []))
