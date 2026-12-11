"""Build the tested SageAttention3 revision without changing PyTorch headers.

CUDA 13.3's host compilation rejects a dependent difference_type in the
PyTorch 2.11 header. A local include overlay uses its equivalent ptrdiff_t.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

REVISION = "eed55afe8c3213a2e32a7d6aec150fd79d6e49f5"
CUTLASS_REVISION = "4c307811cae344367ea98073ae871383bc20cc75"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="SageAttention checkout at the tested revision")
    args = parser.parse_args()
    source = Path(args.source).resolve()
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Expected SageAttention revision {REVISION}, got {revision}")
    project = source / "sageattention3_blackwell"
    cutlass = project / "csrc/cutlass"
    if not cutlass.exists():
        cutlass.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", str(cutlass)], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(cutlass),
                "fetch",
                "--depth",
                "1",
                "https://github.com/NVIDIA/cutlass.git",
                CUTLASS_REVISION,
            ],
            check=True,
        )
        subprocess.run(["git", "-C", str(cutlass), "checkout", "--detach", "FETCH_HEAD"], check=True)
    cutlass_revision = subprocess.check_output(["git", "-C", str(cutlass), "rev-parse", "HEAD"], text=True).strip()
    if cutlass_revision != CUTLASS_REVISION:
        raise ValueError(f"Expected CUTLASS revision {CUTLASS_REVISION}, got {cutlass_revision}")
    header = Path(torch.__file__).parent / "include/ATen/core/List_inl.h"
    original = header.read_text()
    needle = "typename decltype(impl_->list)::difference_type"
    manifest = dict(
        sageattention_revision=revision,
        torch=torch.__version__,
        header_sha256=hashlib.sha256(original.encode()).hexdigest(),
    )
    if needle in original:
        overlay = project / "compat_include/ATen/core/List_inl.h"
        overlay.parent.mkdir(parents=True, exist_ok=True)
        overlay.write_text(original.replace(needle, "std::ptrdiff_t"))
        setup = project / "setup.py"
        text = setup.read_text()
        anchor = "include_dirs = [\n"
        if 'repo_dir / "compat_include"' not in text:
            if text.count(anchor) != 1:
                raise ValueError("Unexpected upstream build script; cannot insert the local include overlay")
            setup.write_text(text.replace(anchor, anchor + '        repo_dir / "compat_include",\n'))
        manifest["header_overlay_replacements"] = original.count(needle)
    env = dict(os.environ)
    env.setdefault("MAX_JOBS", "2")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", str(project)], env=env, check=True
    )
    manifest["cutlass_revision"] = cutlass_revision
    (project / "h3-build.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
