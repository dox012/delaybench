"""Standalone human dialog response latency demo (turn-taking gap).

Serves tools/humandelaybench/human_dialog_demo.html on http://127.0.0.1:8771/
(stdlib only), the prompt list at /api/prompts (from probes/asr.toml) and the
prompt WAVs at /audio/asr/<name>. Timing is measured in the browser with the
microphone; no server-side inference is required.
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

ASR_MANIFEST = ROOT / "probes" / "asr.toml"
ASR_AUDIO_DIR = ROOT / "probes" / "audio" / "asr"


def load_prompts() -> dict:
    with ASR_MANIFEST.open("rb") as fh:
        data = tomllib.load(fh)
    defaults = data.get("defaults", {})
    prompts = []
    for p in data.get("probe", []):
        audio = p.get("audio")
        if not audio or not p.get("expected"):
            continue
        if not (ASR_AUDIO_DIR / Path(audio).name).is_file():
            continue
        prompts.append(
            {
                "id": p.get("id", ""),
                "category": p.get("category", ""),
                "language": p.get("language", defaults.get("language", "zh")),
                "prompt": p["expected"],
                "audio_url": "/audio/asr/" + Path(audio).name,
            }
        )
    return {"source": "probes/asr.toml", "prompts": prompts}


def serve_audio(path: str) -> tuple[bytes, str] | None:
    name = path.rsplit("/", 1)[-1]
    if not name or not name.lower().endswith(".wav"):
        return None
    target = (ASR_AUDIO_DIR / Path(name).name).resolve()
    try:
        target.relative_to(ASR_AUDIO_DIR.resolve())
    except ValueError:
        return None
    if not target.is_file():
        return None
    return target.read_bytes(), "audio/wav"


def main() -> int:
    return run_cli(
        "Human dialog response latency test: a prompt plays, the user replies aloud; "
        "measures the turn-taking gap from prompt end to response onset.",
        page=TOOLS / "human_dialog_demo.html",
        default_port=8771,
        json_routes={"/api/prompts": load_prompts},
        binary_routes={"/audio/asr/": serve_audio},
        label="Human dialog demo",
    )


if __name__ == "__main__":
    raise SystemExit(main())
