# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Resolve model folders: a local path, ``hf://<owner>/<repo>/<subfolder>`` or ``<owner>/<repo>`` (whole repo)."""

import os


def resolve_dir(path: str, allow_patterns=None) -> str:
    path = os.path.expanduser(path)
    if os.path.isdir(path):
        return path
    from huggingface_hub import snapshot_download

    subfolder = ""
    if path.startswith("hf://"):
        owner, repo, *rest = path[len("hf://") :].split("/")
        repo_id, subfolder = f"{owner}/{repo}", "/".join(rest)
    else:
        repo_id = path
    patterns = allow_patterns or ([f"{subfolder}/*"] if subfolder else None)
    root = snapshot_download(repo_id, allow_patterns=patterns)
    return os.path.join(root, subfolder) if subfolder else root
