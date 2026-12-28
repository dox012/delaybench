"""Standalone human TTS latency demo (you read prompts aloud like a TTS engine).

Serves tools/human_tts_demo.html on http://127.0.0.1:8769/ (stdlib only) and
exposes the Chinese TTS probe sentences from probes/tts.toml at /api/texts.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from simple_page_server import run_cli  # noqa: E402

TTS_MANIFEST = ROOT / "probes" / "tts.toml"


def load_texts() -> dict:
    with TTS_MANIFEST.open("rb") as fh:
        data = tomllib.load(fh)
    texts = [
        {
            "id": p.get("id", ""),
            "category": p.get("category", ""),
            "language": p.get("language", "zh"),
            "text": p["text"],
        }
        for p in data.get("probe", [])
        if p.get("text")
    ]
    return {"source": "probes/tts.toml", "texts": texts}


def main() -> int:
    return run_cli(
        "Human TTS latency test: text appears -> you read it aloud; measures TTFA/total/RTF.",
        page=TOOLS / "human_tts_demo.html",
        default_port=8769,
        json_routes={"/api/texts": load_texts},
        label="Human TTS demo",
    )


if __name__ == "__main__":
    raise SystemExit(main())
