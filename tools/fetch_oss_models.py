"""Download the open-source model files listed in tools/oss_models.toml.

Files are fetched from the HuggingFace mirror (https://hf-mirror.com) using
parallel HTTP Range requests, resumed from existing files, and checked against
file sizes (and sha256 when listed in the manifest).

Usage:
  python tools/fetch_oss_models.py                 # download everything missing
  python tools/fetch_oss_models.py --only id1,id2  # subset by model id
  python tools/fetch_oss_models.py --list          # list models / missing bytes
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import threading
import time
import tomllib
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tools/oss_models.toml"
OFFLINE_MANIFEST = ROOT / "tools/oss_offline_models.toml"
MIRROR = os.environ.get("HF_MIRROR", "https://hf-mirror.com").rstrip("/")
CHUNK = 2 * 1024 * 1024
RETRIES = 10


def load_models(manifest: Path | None = None) -> list[dict]:
    paths = [manifest] if manifest is not None else [MANIFEST, OFFLINE_MANIFEST]
    out: list[dict] = []
    for path in paths:
        if path.exists():
            with path.open("rb") as fh:
                out.extend(tomllib.load(fh).get("model", []))
    return out


def url_for(repo: str, path: str) -> str:
    return f"{MIRROR}/{repo}/resolve/main/{path}"


def download_chunk(url: str, dest: Path, lo: int, hi: int) -> None:
    want = hi - lo + 1
    if dest.exists() and dest.stat().st_size == want:
        return
    last_err: Exception | None = None
    for attempt in range(RETRIES):
        try:
            req = urllib.request.Request(
                url, headers={"Range": f"bytes={lo}-{hi}", "User-Agent": "curl/8"}
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) != want:
                raise IOError(f"short read {len(data)}/{want}")
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, dest)
            return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(min(20, 2 + attempt * 2))
    raise RuntimeError(f"chunk {lo}-{hi} failed for {url}: {last_err}")


def download_file(url: str, dest: Path, size: int, sha256: str, threads: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size:
        if not sha256 or _sha256(dest) == sha256:
            return
        dest.unlink()
    if size <= 8 * 1024 * 1024:
        last_err: Exception | None = None
        for attempt in range(RETRIES):
            try:
                with urllib.request.urlopen(url, timeout=60) as resp:
                    data = resp.read()
                if len(data) != size:
                    raise IOError(f"short read {len(data)}/{size}")
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                tmp.write_bytes(data)
                os.replace(tmp, dest)
                return
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(min(20, 2 + attempt * 2))
        raise RuntimeError(f"download failed for {url}: {last_err}")

    parts = dest.parent / (dest.name + ".parts")
    parts.mkdir(parents=True, exist_ok=True)
    ranges = [(i, min(i + CHUNK, size) - 1) for i in range(0, size, CHUNK)]
    with ThreadPoolExecutor(max_workers=threads) as pool:
        futs = []
        for idx, (lo, hi) in enumerate(ranges):
            futs.append(
                pool.submit(download_chunk, url, parts / f"{idx:06d}.part", lo, hi)
            )
        for fut in futs:
            fut.result()

    tmp = dest.with_suffix(dest.suffix + ".join")
    digest = hashlib.sha256()
    with tmp.open("wb") as out:
        for idx in range(len(ranges)):
            with (parts / f"{idx:06d}.part").open("rb") as f:
                while True:
                    block = f.read(8 * 1024 * 1024)
                    if not block:
                        break
                    out.write(block)
                    digest.update(block)
    got = tmp.stat().st_size
    if got != size:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"size mismatch for {dest}: {got} != {size}")
    if sha256 and digest.hexdigest() != sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"sha256 mismatch for {dest}")
    os.replace(tmp, dest)
    shutil.rmtree(parts, ignore_errors=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def missing_files(model: dict) -> list[tuple[str, str, Path, int, str]]:
    repo = model.get("repo")
    files = model.get("files", {})
    shas = model.get("sha256", {})
    base = ROOT / model["dir"]
    out = []
    for local, repo_path in files.items():
        dest = base / local
        if repo is None:
            continue
        out.append((local, repo_path, dest, 0, shas.get(local, "")))
    return out


def fetch_model(model: dict, threads: int) -> None:
    repo = model.get("repo")
    files = model.get("files", {})
    if not repo or not files:
        return
    shas = model.get("sha256", {})
    base = ROOT / model["dir"]
    for local, repo_path in files.items():
        dest = base / local
        # Expected size comes from HuggingFace LFS/regular file metadata.
        expected = expected_sizes(repo, repo_path)
        if dest.exists() and dest.stat().st_size == expected:
            if not shas.get(local) or _sha256(dest) == shas[local]:
                continue
        print(f"[{model['id']}] downloading {local} ({expected/1e6:.1f} MB)", flush=True)
        t0 = time.time()
        download_file(url_for(repo, repo_path), dest, expected, shas.get(local, ""), threads)
        print(
            f"[{model['id']}] done {local} in {time.time()-t0:.0f}s",
            flush=True,
        )


_size_cache: dict[tuple[str, str], int] = {}
_repo_trees: dict[str, list[dict]] = {}


def expected_sizes(repo: str, repo_path: str) -> int:
    if repo not in _repo_trees:
        api = f"{MIRROR}/api/models/{repo}/tree/main?recursive=true"
        with urllib.request.urlopen(api, timeout=30) as resp:
            _repo_trees[repo] = __import__("json").load(resp)
    for row in _repo_trees[repo]:
        if row.get("path") == repo_path and row.get("type") == "file":
            return int(row.get("size", 0))
    raise FileNotFoundError(f"{repo_path} not found in {repo}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="comma-separated model ids")
    ap.add_argument("--threads", type=int, default=16, help="range-request threads per file")
    ap.add_argument("--file-workers", type=int, default=3, help="files downloaded concurrently")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    models = load_models()
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        models = [m for m in models if m["id"] in wanted]

    if args.list:
        for m in models:
            repo = m.get("repo")
            files = m.get("files", {})
            if not repo or not files:
                print(f"{m['id']}: local only")
                continue
            total = 0
            missing = 0
            for local, repo_path in files.items():
                size = expected_sizes(repo, repo_path)
                total += size
                dest = ROOT / m["dir"] / local
                if not (dest.exists() and dest.stat().st_size == size):
                    missing += size
            print(
                f"{m['id']}: {len(files)} files, {total/1e6:.1f} MB total, "
                f"{missing/1e6:.1f} MB missing"
            )
        return 0

    # Queue downloads file-by-file across models, up to file_workers files at once.
    jobs: list[tuple[dict, str, str, Path, int, str]] = []
    for m in models:
        repo = m.get("repo")
        if not repo:
            continue
        base = ROOT / m["dir"]
        shas = m.get("sha256", {})
        for local, repo_path in m.get("files", {}).items():
            dest = base / local
            size = expected_sizes(repo, repo_path)
            if dest.exists() and dest.stat().st_size == size:
                if not shas.get(local) or _sha256(dest) == shas[local]:
                    continue
            jobs.append((m, repo, repo_path, dest, size, shas.get(local, "")))

    if not jobs:
        print("all files present", flush=True)
        return 0

    t_start = time.time()
    print(f"{len(jobs)} file(s) to download, {sum(j[4] for j in jobs)/1e6:.0f} MB", flush=True)

    def run(job):
        m, repo, repo_path, dest, size, sha = job
        print(f"[{m['id']}] downloading {dest.name} ({size/1e6:.1f} MB)", flush=True)
        t0 = time.time()
        download_file(url_for(repo, repo_path), dest, size, sha, args.threads)
        print(f"[{m['id']}] done {dest.name} in {time.time()-t0:.0f}s", flush=True)

    with ThreadPoolExecutor(max_workers=args.file_workers) as pool:
        for fut in [pool.submit(run, j) for j in jobs]:
            fut.result()
    print(f"all downloads finished in {time.time()-t_start:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
