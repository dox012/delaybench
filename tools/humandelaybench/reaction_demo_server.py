"""Standalone human reaction speed demo (browser microphone / keyboard).

Serves tools/reaction_demo.html on http://127.0.0.1:8768/ (stdlib only).
"""

from __future__ import annotations

import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from simple_page_server import run_cli  # noqa: E402


def main() -> int:
    return run_cli(
        "Human reaction speed test (beep -> Space key or voice onset).",
        page=TOOLS / "reaction_demo.html",
        default_port=8768,
        label="Reaction demo",
    )


if __name__ == "__main__":
    raise SystemExit(main())
