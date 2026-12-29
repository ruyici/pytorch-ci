#!/usr/bin/env python3
"""Optionally post GitHub commit statuses back to the target PyTorch repository."""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable


VALID_STATES = frozenset({"pending", "success", "failure", "error"})
StatusPoster = Callable[[str, dict[str, str], str], None]


def post_github_status(url: str, body: dict[str, str], token: str) -> None:
    payload = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "ruyici-pytorch-ci",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        response.read()


def report_status(
    *,
    token: str,
    target_repo: str,
    head_sha: str,
    state: str,
    description: str,
    target_url: str,
    context: str,
    poster: StatusPoster = post_github_status,
) -> bool:
    if not token.strip():
        print("Skipping commit status update: RUYIAI_STATUS_TOKEN is not configured")
        return False
    if state not in VALID_STATES:
        raise ValueError(f"invalid commit status state: {state}")
    if "/" not in target_repo or len(head_sha) != 40:
        raise ValueError("valid target_repo and 40-char head_sha are required")

    owner, repo = target_repo.split("/", 1)
    url = (
        f"https://api.github.com/repos/{urllib.parse.quote(owner)}/"
        f"{urllib.parse.quote(repo)}/statuses/{urllib.parse.quote(head_sha)}"
    )
    body = {
        "state": state,
        "context": context[:100],
        "description": description.replace("\n", " ").strip()[:140],
    }
    if target_url.strip():
        body["target_url"] = target_url.strip()

    poster(url, body, token.strip())
    print(f"Posted commit status '{state}' to {target_repo}@{head_sha[:12]}")
    return True


def main() -> int:
    token = os.environ.get("STATUS_TOKEN", "").strip()
    if not token:
        print("Skipping commit status update: STATUS_TOKEN is not configured")
        return 0

    target_repo = os.environ.get("TARGET_REPO", "RuyiAI-Stack/pytorch").strip()
    head_sha = os.environ.get("HEAD_SHA", "").strip()
    state = os.environ.get("STATUS_STATE", "").strip()
    test_suite = os.environ.get("TEST_SUITE", "core").strip()
    description = os.environ.get("STATUS_DESCRIPTION", "").strip() or f"RISC-V CI ({test_suite}): {state}"
    target_url = os.environ.get("STATUS_TARGET_URL", "").strip()
    context = os.environ.get("STATUS_CONTEXT", "").strip() or f"ruyici / riscv64 ({test_suite})"

    try:
        report_status(
            token=token,
            target_repo=target_repo,
            head_sha=head_sha,
            state=state,
            description=description,
            target_url=target_url,
            context=context,
        )
    except (OSError, urllib.error.URLError, ValueError) as error:
        print(f"::warning::Failed to post commit status to {target_repo}: {error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
