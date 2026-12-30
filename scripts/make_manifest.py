#!/usr/bin/env python3
"""Generate or verify deterministic SHA-256 manifest.json for all tracked repo files."""
import hashlib
import json
import os
import sys

if not __debug__ or os.environ.get("PYTHONOPTIMIZE", ""):
    sys.stderr.write("ERROR: Optimized Python (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

EXCLUDE_PREFIXES = (".git/", "trace/private", "__pycache__/")
EXCLUDE_FILES = {"manifest.json"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect(repo):
    out = {}
    for root, dirs, files in os.walk(repo):
        dirs[:] = sorted(d for d in dirs if d not in (".git", "__pycache__"))
        for fn in sorted(files):
            if fn.endswith((".pyc", ".pyo")):
                raise RuntimeError(f"Forbidden bytecode file: {fn}")
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, repo).replace(os.sep, "/")
            if rel in EXCLUDE_FILES or any(rel.startswith(p) for p in EXCLUDE_PREFIXES):
                continue
            out[rel] = sha256_file(full)
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, ".."))
    mode = sys.argv[1] if len(sys.argv) > 1 else "verify"
    files = collect(repo)
    man_path = os.path.join(repo, "manifest.json")
    if mode == "write":
        with open(man_path, "w") as fp:
            json.dump({"schema": "pc-manifest/1", "n_files": len(files), "files": files}, fp, indent=2)
        print(f"MANIFEST_WROTE {len(files)} files")
    elif mode == "verify":
        with open(man_path) as fp:
            man = json.load(fp)
        assert man["files"] == files, (
            f"Manifest mismatch! Extra={set(files)-set(man['files'])}, Missing={set(man['files'])-set(files)}, "
            f"Changed={[k for k in files if k in man['files'] and files[k] != man['files'][k]]}"
        )
        print(f"MANIFEST_VERIFIED {len(files)} files")
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main()
