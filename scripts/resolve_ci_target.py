#!/usr/bin/env python3
"""Validate and resolve RuyiAI-Stack/pytorch CI targets for PR, push, and manual runs."""

from __future__ import annotations

import json
import os
import re
import secrets
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable


TARGET_REPO = "RuyiAI-Stack/pytorch"
DEFAULT_PUSH_BRANCHES = ("riscv",)
POSITIVE_INT_RE = re.compile(r"^[1-9][0-9]*$")
SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
SHORT_OR_FULL_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
BRANCH_REF_PREFIX = "refs/heads/"
BUILD_FLAG_RE = re.compile(r"^(USE_|BUILD_|CMAKE_|TORCH_)[A-Z0-9_]*=.*$")
BUILD_FLAG_SPLIT_RE = re.compile(
    r"[\r\n]+|,(?=\s*(?:USE_|BUILD_|CMAKE_|TORCH_)[A-Z0-9_]*=)"
)
EXTRA_TEST_RE = re.compile(r"^[A-Za-z0-9_./-]+$")
TEST_ENV_RE = re.compile(r"^[A-Z][A-Z0-9_]*=.*$")
TEST_ENV_SPLIT_RE = re.compile(r"[\r\n]+|,(?=\s*[A-Z][A-Z0-9_]*=)")
SENSITIVE_NAME_RE = re.compile(
    r"(TOKEN|PASSWORD|SECRET|CREDENTIAL|PRIVATE_KEY|ACCESS_KEY)"
)
FORBIDDEN_TEST_ENV_NAMES = frozenset(
    {"BASH_ENV", "ENV", "LD_PRELOAD", "LD_AUDIT", "PROMPT_COMMAND"}
)
SKIP_CI_MARKERS = ("[skip ci]", "[ci skip]", "[no ci]", "[skip-ci]")
FORCE_CI_TITLE_MARKERS = ("[run ci]", "[run-ci]", "[ci]", "[riscv-ci]")
FORCE_CI_LABELS = frozenset({"run-ci", "ci", "riscv-ci", "ciflow/riscv64"})
PR_TRIGGER_ACTIONS = frozenset(
    {"opened", "synchronize", "reopened", "ready_for_review"}
)
DOCS_ONLY_EXTENSIONS = frozenset(
    {".md", ".rst", ".png", ".svg", ".jpg", ".jpeg", ".gif", ".pdf"}
)
DOCS_ONLY_BASENAMES = frozenset(
    {"LICENSE", "NOTICE", "CODEOWNERS", ".gitignore", ".mailmap", ".editorconfig"}
)
MAX_DELIVERY_ID_LENGTH = 200
MAX_SHARDS = 64

GitHubFetcher = Callable[[str], Any]


def parse_push_branches(raw: str | None) -> set[str]:
    if raw is None or not raw.strip():
        return set(DEFAULT_PUSH_BRANCHES)
    branches = {item.strip() for item in raw.split(",") if item.strip()}
    return branches or set(DEFAULT_PUSH_BRANCHES)


def validate_target_repository(repo_field: object) -> str:
    if isinstance(repo_field, str):
        name = repo_field.strip()
    elif isinstance(repo_field, dict):
        full_name = repo_field.get("full_name")
        if not isinstance(full_name, str):
            raise ValueError("repository.full_name must be a string")
        name = full_name.strip()
    else:
        raise ValueError("event repository must be RuyiAI-Stack/pytorch")

    if name.lower() != TARGET_REPO.lower():
        raise ValueError(f"event repository must be {TARGET_REPO} (got {name!r})")
    return TARGET_REPO


def validate_sha(value: object, field_name: str, *, allow_null: bool = False) -> str:
    if not isinstance(value, str) or SHA_RE.fullmatch(value.strip()) is None:
        raise ValueError(f"{field_name} must be a full 40-character commit SHA")
    normalized = value.strip().lower()
    if not allow_null and normalized == "0" * 40:
        raise ValueError(f"{field_name} must not be the null SHA")
    return normalized


def validate_short_or_full_sha(value: object, field_name: str) -> str:
    if (
        not isinstance(value, str)
        or SHORT_OR_FULL_SHA_RE.fullmatch(value.strip()) is None
    ):
        raise ValueError(f"{field_name} must be a 7-40 character hex commit SHA")
    normalized = value.strip().lower()
    if set(normalized) == {"0"}:
        raise ValueError(f"{field_name} must not be an all-zero SHA")
    return normalized


def validate_positive_int(
    value: object, field_name: str, *, max_value: int | None = None
) -> str:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a positive integer")
    text = str(value).strip() if isinstance(value, (int, str)) else ""
    if POSITIVE_INT_RE.fullmatch(text) is None:
        raise ValueError(f"{field_name} must be a positive integer")
    if max_value is not None and int(text) > max_value:
        raise ValueError(f"{field_name} must be at most {max_value}")
    return text


def validate_test_suite(value: object) -> str:
    if not isinstance(value, str) or value.strip() not in ("core", "full"):
        raise ValueError("test_suite must be 'core' or 'full'")
    return value.strip()


def parse_build_flags(raw: object) -> tuple[str, list[str]]:
    if raw is None or raw == "":
        return "", []
    if not isinstance(raw, str):
        raise ValueError("pytorch_build_flags must be a string")
    assignments: list[str] = []
    names: list[str] = []
    for item in BUILD_FLAG_SPLIT_RE.split(raw):
        assignment = item.strip()
        if not assignment:
            continue
        if any(ord(ch) < 32 for ch in assignment):
            raise ValueError("invalid control character in PyTorch build flag")
        if BUILD_FLAG_RE.fullmatch(assignment) is None:
            raise ValueError("invalid PyTorch build flag assignment")
        name = assignment.split("=", 1)[0]
        if SENSITIVE_NAME_RE.search(name):
            raise ValueError(f"sensitive build flag names are not allowed: {name}")
        assignments.append(assignment)
        names.append(name)
    return "\n".join(assignments), names


def parse_extra_tests(raw: object) -> tuple[str, list[str]]:
    if raw is None or raw == "":
        return "", []
    if not isinstance(raw, str):
        raise ValueError("pytorch_extra_tests must be a string")
    tests: list[str] = []
    for item in re.split(r"[\r\n,\s]+", raw):
        test_name = item.strip()
        if not test_name:
            continue
        if (
            test_name.startswith("-")
            or EXTRA_TEST_RE.fullmatch(test_name) is None
            or ".." in Path(test_name).parts
        ):
            raise ValueError(f"invalid extra test name: {test_name}")
        tests.append(test_name)
    return "\n".join(tests), tests


def parse_test_env(raw: object) -> tuple[str, list[str]]:
    if raw is None or raw == "":
        return "", []
    if not isinstance(raw, str):
        raise ValueError("pytorch_test_env must be a string")
    assignments: list[str] = []
    names: list[str] = []
    for item in TEST_ENV_SPLIT_RE.split(raw):
        assignment = item.strip()
        if not assignment:
            continue
        if any(ord(ch) < 32 for ch in assignment):
            raise ValueError("invalid control character in test environment assignment")
        if TEST_ENV_RE.fullmatch(assignment) is None:
            bad_name = assignment.split("=", 1)[0]
            raise ValueError(f"invalid test environment assignment: {bad_name}")
        name = assignment.split("=", 1)[0]
        if SENSITIVE_NAME_RE.search(name):
            raise ValueError(
                f"sensitive test environment names are not allowed: {name}"
            )
        if name in FORBIDDEN_TEST_ENV_NAMES:
            raise ValueError(
                f"forbidden test environment variable is not allowed: {name}"
            )
        assignments.append(assignment)
        names.append(name)
    return "\n".join(assignments), names


def is_docs_only_path(filename: str) -> bool:
    normalized = filename.strip().lstrip("/")
    if not normalized:
        return False
    basename = Path(normalized).name
    if basename in DOCS_ONLY_BASENAMES or basename.startswith("LICENSE."):
        return True
    suffix = Path(normalized).suffix.lower()
    return suffix in DOCS_ONLY_EXTENSIONS


def is_docs_only_file_list(files_payload: object) -> bool:
    if not isinstance(files_payload, list) or not (0 < len(files_payload) < 100):
        return False
    for entry in files_payload:
        if not isinstance(entry, dict):
            return False
        filename = entry.get("filename")
        if not isinstance(filename, str) or not is_docs_only_path(filename):
            return False
        previous = entry.get("previous_filename")
        if isinstance(previous, str) and not is_docs_only_path(previous):
            return False
    return True


def extract_label_names(labels: object) -> set[str]:
    names: set[str] = set()
    if not isinstance(labels, list):
        return names
    for item in labels:
        if isinstance(item, str) and item.strip():
            names.add(item.strip().lower())
        elif isinstance(item, dict):
            label_name = item.get("name")
            if isinstance(label_name, str) and label_name.strip():
                names.add(label_name.strip().lower())
    return names


def has_skip_ci_marker(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in SKIP_CI_MARKERS)


def has_force_ci_marker(text: str, labels: set[str] | None = None) -> bool:
    lowered = text.lower()
    if any(marker in lowered for marker in FORCE_CI_TITLE_MARKERS):
        return True
    return bool((labels or set()) & FORCE_CI_LABELS)


def sanitize_single_line(text: object, max_length: int = 200) -> str:
    if not isinstance(text, str):
        return ""
    cleaned = re.sub(r"[\r\n\t]+", " ", text).strip()
    return cleaned[:max_length]


def build_concurrency_key(
    *, pr_number: str, head_sha: str, test_suite: str, branch: str = ""
) -> str:
    repo_slug = "RuyiAI-Stack-pytorch"
    if pr_number != "0":
        return f"{repo_slug}-pr-{pr_number}-{test_suite}"
    if branch:
        branch_slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", branch)
        return f"{repo_slug}-branch-{branch_slug}-{test_suite}"
    return f"{repo_slug}-sha-{head_sha[:12]}-{test_suite}"


def github_api_get_json(
    path: str, token: str | None = None, retries: int = 4, retry_delay: float = 2.0
) -> Any:
    url = f"https://api.github.com{path}"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "ruyici-pytorch-ci",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    last_error: Exception | None = None
    for attempt in range(retries):
        request = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            if error.code in (400, 401, 404, 422):
                raise ValueError(
                    f"GitHub API {path} failed with HTTP {error.code}"
                ) from error
            last_error = error
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as error:
            last_error = error
        if attempt + 1 < retries:
            time.sleep(retry_delay * (attempt + 1))
    raise ValueError(f"GitHub API request failed for {path}: {last_error}")


def fetch_pr_details(pr_number: str, fetcher: GitHubFetcher) -> dict[str, Any]:
    owner, repo = TARGET_REPO.split("/", 1)
    encoded_path = (
        f"/repos/{urllib.parse.quote(owner)}/{urllib.parse.quote(repo)}"
        f"/pulls/{urllib.parse.quote(pr_number)}"
    )
    pr_data = fetcher(encoded_path)
    if not isinstance(pr_data, dict):
        raise ValueError("GitHub PR API response must be a JSON object")
    base = pr_data.get("base")
    head = pr_data.get("head")
    if not isinstance(base, dict) or not isinstance(head, dict):
        raise ValueError("GitHub PR API response is missing base/head objects")
    return pr_data


def fetch_commit_details(sha_or_prefix: str, fetcher: GitHubFetcher) -> dict[str, Any]:
    owner, repo = TARGET_REPO.split("/", 1)
    encoded_path = (
        f"/repos/{urllib.parse.quote(owner)}/{urllib.parse.quote(repo)}"
        f"/commits/{urllib.parse.quote(sha_or_prefix)}"
    )
    commit_data = fetcher(encoded_path)
    if not isinstance(commit_data, dict):
        raise ValueError("GitHub commit API response must be a JSON object")
    validate_sha(commit_data.get("sha"), "resolved commit.sha")
    return commit_data


def extract_first_parent_sha(commit_obj: dict[str, Any]) -> str | None:
    parents = commit_obj.get("parents")
    if (
        isinstance(parents, list)
        and parents
        and isinstance(parents[0], dict)
        and parents[0].get("sha")
    ):
        return validate_sha(parents[0]["sha"], "parent commit sha")
    return None


def resolve_manual_target(
    params: dict[str, Any],
    *,
    fetcher: GitHubFetcher,
) -> dict[str, str]:
    raw_pr = params.get("pr_number")
    pr_text = str(raw_pr).strip() if raw_pr is not None else ""
    raw_base_sha = (params.get("base_sha") or "").strip()
    raw_head_sha = (params.get("head_sha") or "").strip()

    total_shards = validate_positive_int(
        params.get("total_shards") or "4", "total_shards", max_value=MAX_SHARDS
    )
    test_suite = validate_test_suite(params.get("test_suite") or "core")
    build_flags, flag_names = parse_build_flags(params.get("pytorch_build_flags"))
    extra_tests, test_names = parse_extra_tests(params.get("pytorch_extra_tests"))
    test_env, env_names = parse_test_env(params.get("pytorch_test_env"))

    target_url = ""
    target_title = ""
    if pr_text and pr_text != "0":
        pr_number = validate_positive_int(pr_text, "pr_number")
        expected_prefix = (
            validate_short_or_full_sha(raw_head_sha, "head_sha")
            if raw_head_sha
            else ""
        )

        pr_data = fetch_pr_details(pr_number, fetcher)
        api_base_sha = validate_sha(pr_data["base"].get("sha"), "PR base.sha")
        api_head_sha = validate_sha(pr_data["head"].get("sha"), "PR head.sha")
        if expected_prefix and not api_head_sha.startswith(expected_prefix):
            raise ValueError(
                f"PR #{pr_number} head moved from {expected_prefix[:12]} to {api_head_sha[:12]}"
            )

        if raw_base_sha:
            base_prefix = validate_short_or_full_sha(raw_base_sha, "base_sha")
            base_commit = fetch_commit_details(base_prefix, fetcher)
            base_sha = validate_sha(base_commit["sha"], "base_sha")
        else:
            base_sha = api_base_sha
        head_sha = api_head_sha
        if base_sha == head_sha:
            raise ValueError("base_sha and head_sha must be different commits")

        target_url = sanitize_single_line(
            pr_data.get("html_url")
            or f"https://github.com/{TARGET_REPO}/pull/{pr_number}"
        )
        target_title = sanitize_single_line(pr_data.get("title"))
    else:
        if not raw_head_sha:
            raise ValueError(
                "must provide pr_number, or head_sha (with optional base_sha)"
            )
        pr_number = "0"
        head_prefix = validate_short_or_full_sha(raw_head_sha, "head_sha")
        head_commit = fetch_commit_details(head_prefix, fetcher)
        head_sha = validate_sha(head_commit["sha"], "head_sha")

        if raw_base_sha:
            base_prefix = validate_short_or_full_sha(raw_base_sha, "base_sha")
            base_commit = fetch_commit_details(base_prefix, fetcher)
            base_sha = validate_sha(base_commit["sha"], "base_sha")
            if base_sha == head_sha:
                raise ValueError("base_sha and head_sha must be different commits")
        else:
            parent_sha = extract_first_parent_sha(head_commit)
            if parent_sha is None:
                raise ValueError(
                    f"commit {head_sha[:12]} has no parent; provide base_sha explicitly"
                )
            base_sha = parent_sha

        commit_meta = head_commit.get("commit")
        raw_msg = (
            commit_meta.get("message", "")
            if isinstance(commit_meta, dict)
            and isinstance(commit_meta.get("message"), str)
            else ""
        )
        target_title = sanitize_single_line(raw_msg.splitlines()[0] if raw_msg else "")
        target_url = sanitize_single_line(
            head_commit.get("html_url")
            or f"https://github.com/{TARGET_REPO}/commit/{head_sha}"
        )

    return {
        "run_ci": "true",
        "reason": "manual workflow_dispatch",
        "target_repo": TARGET_REPO,
        "pr_number": pr_number,
        "branch": "",
        "base_sha": base_sha,
        "head_sha": head_sha,
        "total_shards": total_shards,
        "test_suite": test_suite,
        "concurrency_key": build_concurrency_key(
            pr_number=pr_number, head_sha=head_sha, test_suite=test_suite
        ),
        "build_flags": build_flags,
        "extra_tests": extra_tests,
        "test_env": test_env,
        "build_flag_names": ",".join(flag_names),
        "extra_test_names": ",".join(test_names),
        "test_env_names": ",".join(env_names),
        "pr_url": target_url,
        "pr_title": target_title,
    }


def resolve_pull_request_dispatch(
    payload: dict[str, Any],
    *,
    fetcher: GitHubFetcher,
    skip_draft_prs: bool = True,
    skip_docs_only: bool = True,
) -> dict[str, str]:
    validate_target_repository(payload.get("repository"))

    action = payload.get("action")
    if not isinstance(action, str) or not action.strip():
        raise ValueError("pull_request payload action must be a non-empty string")
    action = action.strip()
    if action not in PR_TRIGGER_ACTIONS:
        return {"run_ci": "false", "reason": f"ignored pull_request action: {action}"}

    pr_obj = payload.get("pull_request")
    if not isinstance(pr_obj, dict):
        raise ValueError("pull_request payload must include pull_request object")

    pr_number = validate_positive_int(pr_obj.get("number"), "pull_request.number")
    state = pr_obj.get("state")
    if isinstance(state, str) and state.lower() != "open":
        return {
            "run_ci": "false",
            "reason": f"PR #{pr_number} is not open (state={state})",
        }

    head_obj = pr_obj.get("head")
    if not isinstance(head_obj, dict):
        raise ValueError("pull_request.head must be an object")
    expected_head_sha = validate_sha(head_obj.get("sha"), "pull_request.head.sha")

    event_title = sanitize_single_line(pr_obj.get("title"))
    event_labels = extract_label_names(pr_obj.get("labels"))
    if has_skip_ci_marker(event_title):
        return {
            "run_ci": "false",
            "reason": f"skip-ci directive in PR #{pr_number} title",
        }
    force_ci = has_force_ci_marker(event_title, event_labels)
    if pr_obj.get("draft") is True and skip_draft_prs and not force_ci:
        return {
            "run_ci": "false",
            "reason": f"PR #{pr_number} is a draft",
        }

    live_pr = fetch_pr_details(pr_number, fetcher)
    live_state = live_pr.get("state")
    if isinstance(live_state, str) and live_state.lower() != "open":
        return {
            "run_ci": "false",
            "reason": f"PR #{pr_number} closed after dispatch",
        }

    live_title = sanitize_single_line(live_pr.get("title")) or event_title
    live_labels = extract_label_names(live_pr.get("labels")) | event_labels
    if has_skip_ci_marker(live_title):
        return {
            "run_ci": "false",
            "reason": f"skip-ci directive in PR #{pr_number} title",
        }
    force_ci = has_force_ci_marker(live_title, live_labels)
    if live_pr.get("draft") is True and skip_draft_prs and not force_ci:
        return {
            "run_ci": "false",
            "reason": f"PR #{pr_number} is a draft",
        }

    live_base_sha = validate_sha(live_pr["base"].get("sha"), "PR base.sha")
    live_head_sha = validate_sha(live_pr["head"].get("sha"), "PR head.sha")
    if live_head_sha != expected_head_sha:
        return {
            "run_ci": "false",
            "reason": (
                f"stale dispatch for PR #{pr_number}: "
                f"head moved from {expected_head_sha[:12]} to {live_head_sha[:12]}"
            ),
        }

    if skip_docs_only and not force_ci:
        owner, repo = TARGET_REPO.split("/", 1)
        files_path = (
            f"/repos/{urllib.parse.quote(owner)}/{urllib.parse.quote(repo)}"
            f"/pulls/{urllib.parse.quote(pr_number)}/files?per_page=100"
        )
        files_payload = fetcher(files_path)
        if is_docs_only_file_list(files_payload):
            return {
                "run_ci": "false",
                "reason": f"PR #{pr_number} modifies documentation files only",
            }

    pr_url = sanitize_single_line(
        live_pr.get("html_url")
        or f"https://github.com/{TARGET_REPO}/pull/{pr_number}"
    )
    return {
        "run_ci": "true",
        "reason": f"PR #{pr_number} ({action})",
        "target_repo": TARGET_REPO,
        "pr_number": pr_number,
        "branch": "",
        "base_sha": live_base_sha,
        "head_sha": live_head_sha,
        "total_shards": "4",
        "test_suite": "core",
        "concurrency_key": build_concurrency_key(
            pr_number=pr_number, head_sha=live_head_sha, test_suite="core"
        ),
        "build_flags": "",
        "extra_tests": "",
        "test_env": "",
        "build_flag_names": "",
        "extra_test_names": "",
        "test_env_names": "",
        "pr_url": pr_url,
        "pr_title": live_title,
    }


def resolve_push_dispatch(
    payload: dict[str, Any],
    *,
    fetcher: GitHubFetcher,
    push_branches: set[str],
    skip_docs_only: bool = True,
) -> dict[str, str]:
    validate_target_repository(payload.get("repository"))

    deleted = payload.get("deleted", False)
    if not isinstance(deleted, bool):
        raise ValueError("push deleted field must be a boolean")
    if deleted:
        return {"run_ci": "false", "reason": "deleted ref push"}

    forced = payload.get("forced", False)
    if not isinstance(forced, bool):
        raise ValueError("push forced field must be a boolean")

    ref = payload.get("ref")
    if not isinstance(ref, str) or not ref.strip():
        raise ValueError("push ref must be a non-empty string")
    ref = ref.strip()
    if not ref.startswith(BRANCH_REF_PREFIX):
        return {"run_ci": "false", "reason": f"non-branch push ref: {ref}"}

    branch = ref[len(BRANCH_REF_PREFIX) :]
    if not branch:
        raise ValueError("push branch name must not be empty")
    if "*" not in push_branches and branch not in push_branches:
        return {"run_ci": "false", "reason": f"ignored push branch: {branch}"}

    head_sha = validate_sha(payload.get("after"), "push after")
    raw_before = payload.get("before")
    before_sha = (
        validate_sha(raw_before, "push before", allow_null=True)
        if raw_before is not None and raw_before != ""
        else "0" * 40
    )

    head_commit_obj = payload.get("head_commit")
    event_message = (
        head_commit_obj.get("message", "")
        if isinstance(head_commit_obj, dict)
        and isinstance(head_commit_obj.get("message"), str)
        else ""
    )
    if has_skip_ci_marker(event_message):
        return {
            "run_ci": "false",
            "reason": f"skip-ci directive in push commit {head_sha[:12]}",
        }

    owner, repo = TARGET_REPO.split("/", 1)
    branch_path = (
        f"/repos/{urllib.parse.quote(owner)}/{urllib.parse.quote(repo)}"
        f"/branches/{urllib.parse.quote(branch, safe='/')}"
    )
    branch_data = fetcher(branch_path)
    if not isinstance(branch_data, dict) or not isinstance(
        branch_data.get("commit"), dict
    ):
        raise ValueError("GitHub branch API response is missing commit object")

    commit_obj = branch_data["commit"]
    live_branch_sha = validate_sha(commit_obj.get("sha"), "branch commit.sha")
    if live_branch_sha != head_sha:
        return {
            "run_ci": "false",
            "reason": (
                f"stale push on {branch}: "
                f"branch head moved from {head_sha[:12]} to {live_branch_sha[:12]}"
            ),
        }

    commit_meta = commit_obj.get("commit")
    live_message = (
        commit_meta.get("message", "")
        if isinstance(commit_meta, dict)
        and isinstance(commit_meta.get("message"), str)
        else event_message
    )
    if has_skip_ci_marker(live_message):
        return {
            "run_ci": "false",
            "reason": f"skip-ci directive in push commit {head_sha[:12]}",
        }

    # On force-push or new branch creation (null before), before_sha may be
    # unreachable from the branch ref, so use head_sha's first parent instead.
    parent_sha = extract_first_parent_sha(commit_obj)
    if not forced and before_sha != "0" * 40 and before_sha != head_sha:
        base_sha = before_sha
    elif parent_sha is not None:
        base_sha = parent_sha
    else:
        base_sha = head_sha

    force_ci = has_force_ci_marker(live_message)
    if skip_docs_only and not force_ci and base_sha != head_sha:
        compare_path = (
            f"/repos/{urllib.parse.quote(owner)}/{urllib.parse.quote(repo)}"
            f"/compare/{urllib.parse.quote(base_sha)}...{urllib.parse.quote(head_sha)}"
        )
        try:
            compare_data = fetcher(compare_path)
        except ValueError:
            compare_data = None
        if isinstance(compare_data, dict) and is_docs_only_file_list(
            compare_data.get("files")
        ):
            return {
                "run_ci": "false",
                "reason": f"push {head_sha[:12]} on {branch} modifies documentation files only",
            }

    commit_subject = sanitize_single_line(
        live_message.splitlines()[0] if live_message else ""
    )
    commit_url = sanitize_single_line(
        commit_obj.get("html_url")
        or f"https://github.com/{TARGET_REPO}/commit/{head_sha}"
    )
    return {
        "run_ci": "true",
        "reason": f"push ({branch} @ {head_sha[:12]})",
        "target_repo": TARGET_REPO,
        "pr_number": "0",
        "branch": branch,
        "base_sha": base_sha,
        "head_sha": head_sha,
        "total_shards": "4",
        "test_suite": "core",
        "concurrency_key": build_concurrency_key(
            pr_number="0", head_sha=head_sha, test_suite="core", branch=branch
        ),
        "build_flags": "",
        "extra_tests": "",
        "test_env": "",
        "build_flag_names": "",
        "extra_test_names": "",
        "test_env_names": "",
        "pr_url": commit_url,
        "pr_title": commit_subject,
    }


def resolve_repository_dispatch(
    event: object,
    dispatch_action: str | None,
    *,
    fetcher: GitHubFetcher,
    push_branches: set[str] | None = None,
    skip_draft_prs: bool = True,
    skip_docs_only: bool = True,
) -> dict[str, str]:
    if not isinstance(event, dict):
        raise ValueError("event must be a JSON object")
    client_payload = event.get("client_payload")
    if not isinstance(client_payload, dict):
        raise ValueError("client_payload must be an object")

    if "delivery_id" in client_payload and client_payload["delivery_id"] is not None:
        delivery_id = client_payload["delivery_id"]
        if (
            not isinstance(delivery_id, str)
            or not delivery_id.strip()
            or len(delivery_id) > MAX_DELIVERY_ID_LENGTH
        ):
            raise ValueError(
                "delivery_id must be a non-empty string of at most 200 characters"
            )

    action = (dispatch_action or event.get("action") or "").strip()
    envelope_event_type = client_payload.get("event_type")
    if envelope_event_type is not None:
        if not isinstance(envelope_event_type, str) or not envelope_event_type.strip():
            raise ValueError("client_payload.event_type must be a non-empty string")
        if action and action != envelope_event_type:
            raise ValueError("repository_dispatch action does not match event_type")
        action = envelope_event_type

    inner_payload = client_payload.get("payload")
    if action == "pull_request":
        if isinstance(inner_payload, dict) and "pull_request" in inner_payload:
            pr_payload = inner_payload
        elif "pull_request" in client_payload:
            pr_payload = client_payload
        else:
            raise ValueError("pull_request dispatch is missing pull_request payload")
        return resolve_pull_request_dispatch(
            pr_payload,
            fetcher=fetcher,
            skip_draft_prs=skip_draft_prs,
            skip_docs_only=skip_docs_only,
        )

    if action == "push":
        if isinstance(inner_payload, dict) and "ref" in inner_payload:
            push_payload = inner_payload
        elif "ref" in client_payload:
            push_payload = client_payload
        else:
            raise ValueError("push dispatch is missing push payload")
        return resolve_push_dispatch(
            push_payload,
            fetcher=fetcher,
            push_branches=push_branches
            if push_branches is not None
            else set(DEFAULT_PUSH_BRANCHES),
            skip_docs_only=skip_docs_only,
        )

    raise ValueError(
        f"unsupported repository_dispatch action '{action}' "
        "(expected 'pull_request' or 'push')"
    )


def verify_queued_target_freshness(
    *,
    event_name: str,
    pr_number: str,
    branch: str,
    expected_head_sha: str,
    fetcher: GitHubFetcher,
    skip_draft_prs: bool = True,
) -> dict[str, str]:
    """Re-verify an automatic PR/branch target after waiting in the runner queue."""
    if event_name != "repository_dispatch":
        return {"fresh": "true", "reason": "manual workflow_dispatch"}

    expected_sha = validate_sha(expected_head_sha, "expected_head_sha")
    if pr_number and pr_number != "0":
        live_pr = fetch_pr_details(pr_number, fetcher)
        live_state = str(live_pr.get("state", "")).lower()
        if live_state != "open":
            return {
                "fresh": "false",
                "reason": f"PR #{pr_number} was closed while waiting in runner queue",
            }
        live_head = validate_sha(live_pr["head"].get("sha"), "PR head.sha")
        if live_head != expected_sha:
            return {
                "fresh": "false",
                "reason": (
                    f"PR #{pr_number} head moved from {expected_sha[:12]} "
                    f"to {live_head[:12]} while queued"
                ),
            }
        live_title = sanitize_single_line(live_pr.get("title"))
        live_labels = extract_label_names(live_pr.get("labels"))
        if has_skip_ci_marker(live_title):
            return {
                "fresh": "false",
                "reason": f"PR #{pr_number} added skip-ci directive while queued",
            }
        if (
            live_pr.get("draft") is True
            and skip_draft_prs
            and not has_force_ci_marker(live_title, live_labels)
        ):
            return {
                "fresh": "false",
                "reason": f"PR #{pr_number} was converted to draft while queued",
            }
        return {"fresh": "true", "reason": f"PR #{pr_number} head is still current"}

    if branch:
        owner, repo = TARGET_REPO.split("/", 1)
        branch_path = (
            f"/repos/{urllib.parse.quote(owner)}/{urllib.parse.quote(repo)}"
            f"/branches/{urllib.parse.quote(branch, safe='/')}"
        )
        branch_data = fetcher(branch_path)
        if not isinstance(branch_data, dict) or not isinstance(
            branch_data.get("commit"), dict
        ):
            raise ValueError("GitHub branch API response is missing commit object")
        live_branch_sha = validate_sha(
            branch_data["commit"].get("sha"), "branch commit.sha"
        )
        if live_branch_sha != expected_sha:
            return {
                "fresh": "false",
                "reason": (
                    f"branch {branch} moved from {expected_sha[:12]} "
                    f"to {live_branch_sha[:12]} while queued"
                ),
            }
        return {"fresh": "true", "reason": f"branch {branch} head is still current"}

    return {"fresh": "true", "reason": "direct commit target"}


def write_outputs(path: Path, outputs: dict[str, str]) -> None:
    with path.open("a", encoding="utf-8") as output_file:
        for name, value in outputs.items():
            normalized = value.replace("\r\n", "\n").replace("\r", "\n")
            if "\n" not in normalized:
                output_file.write(f"{name}={normalized}\n")
            else:
                delimiter = f"ghadelim_{secrets.token_hex(16)}"
                while delimiter in normalized:
                    delimiter = f"ghadelim_{secrets.token_hex(16)}"
                output_file.write(f"{name}<<{delimiter}\n{normalized}\n{delimiter}\n")


def format_prepare_summary(outputs: dict[str, str]) -> str:
    if outputs.get("run_ci") != "true":
        return (
            "### PyTorch RISC-V CI Skipped\n\n"
            f"- **Reason**: `{outputs.get('reason', 'not applicable')}`\n"
        )

    target_repo = outputs["target_repo"]
    pr_number = outputs["pr_number"]
    pr_url = outputs.get("pr_url", "")
    pr_title = outputs.get("pr_title", "")
    if pr_number != "0":
        target_label = f"[#{pr_number}]({pr_url})" if pr_url else f"#{pr_number}"
        if pr_title:
            target_label = f"{target_label} — {pr_title}"
    else:
        short_head = outputs["head_sha"][:12]
        target_label = f"[`{short_head}`]({pr_url})" if pr_url else f"`{short_head}`"
        if pr_title:
            target_label = f"{target_label} — {pr_title}"

    flag_names = outputs.get("build_flag_names") or "defaults"
    extra_tests = outputs.get("extra_test_names") or "none"
    env_names = outputs.get("test_env_names") or "defaults"

    lines = [
        "### PyTorch RISC-V CI Target Resolved",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| **Repository** | `{target_repo}` |",
        f"| **Target** | {target_label} |",
        f"| **Base SHA** | `{outputs['base_sha']}` |",
        f"| **Head SHA** | `{outputs['head_sha']}` |",
        f"| **Test Suite** | `{outputs['test_suite']}` ({outputs['total_shards']} core shards) |",
        f"| **Build Flags** | `{flag_names}` |",
        f"| **Extra Tests** | `{extra_tests}` |",
        f"| **Test Env Vars** | `{env_names}` |",
        f"| **Trigger** | `{outputs.get('reason', '')}` |",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv
    token = os.environ.get("GH_TOKEN", "").strip() or None
    fetcher: GitHubFetcher = lambda path: github_api_get_json(path, token=token)
    skip_drafts = os.environ.get("SKIP_DRAFT_PRS", "true").strip().lower() != "false"

    if len(args) >= 2 and args[1] == "--verify-fresh":
        if len(args) > 3:
            print(f"usage: {args[0]} --verify-fresh [GITHUB_OUTPUT]", file=sys.stderr)
            return 2
        try:
            freshness = verify_queued_target_freshness(
                event_name=os.environ.get("EVENT_NAME", "").strip(),
                pr_number=os.environ.get("PR_NUMBER", "0").strip(),
                branch=os.environ.get("BRANCH_NAME", "").strip(),
                expected_head_sha=os.environ.get("HEAD_SHA", "").strip(),
                fetcher=fetcher,
                skip_draft_prs=skip_drafts,
            )
        except (OSError, ValueError) as error:
            # On transient GitHub API error after already passing prepare, proceed
            # rather than aborting a valid queued job.
            print(
                f"::warning::Queue freshness check could not query GitHub API ({error}); proceeding"
            )
            freshness = {"fresh": "true", "reason": "GitHub API check skipped on warning"}

        output_arg = args[2] if len(args) == 3 else os.environ.get("GITHUB_OUTPUT", "")
        if output_arg:
            write_outputs(Path(output_arg), freshness)
        else:
            print(json.dumps(freshness, sort_keys=True))

        if freshness["fresh"] != "true":
            print(f"Skipping queued Jenkins execution: {freshness['reason']}")
            summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
            if summary_path:
                with Path(summary_path).open("a", encoding="utf-8") as summary_file:
                    summary_file.write(
                        "### PyTorch RISC-V CI Skipped After Queue Wait\n\n"
                        f"- **Reason**: `{freshness['reason']}`\n"
                    )
        return 0

    if len(args) > 2:
        print(f"usage: {args[0]} [GITHUB_OUTPUT]", file=sys.stderr)
        return 2

    event_name = os.environ.get("EVENT_NAME", "").strip()
    try:
        push_branches = parse_push_branches(os.environ.get("PUSH_BRANCHES"))
        skip_docs = os.environ.get("SKIP_DOCS_ONLY", "true").strip().lower() != "false"

        if event_name == "workflow_dispatch":
            params = {
                "pr_number": os.environ.get("INPUT_PR_NUMBER"),
                "base_sha": os.environ.get("INPUT_BASE_SHA"),
                "head_sha": os.environ.get("INPUT_HEAD_SHA"),
                "total_shards": os.environ.get("INPUT_TOTAL_SHARDS") or "4",
                "test_suite": os.environ.get("INPUT_TEST_SUITE") or "core",
                "pytorch_build_flags": os.environ.get("INPUT_BUILD_FLAGS") or "",
                "pytorch_extra_tests": os.environ.get("INPUT_EXTRA_TESTS") or "",
                "pytorch_test_env": os.environ.get("INPUT_TEST_ENV") or "",
            }
            outputs = resolve_manual_target(
                params,
                fetcher=fetcher,
            )
        elif event_name == "repository_dispatch":
            event_path = os.environ.get("GITHUB_EVENT_PATH", "").strip()
            if not event_path:
                raise ValueError("GITHUB_EVENT_PATH is required for repository_dispatch")
            with Path(event_path).open(encoding="utf-8") as event_file:
                event_data = json.load(event_file)
            outputs = resolve_repository_dispatch(
                event_data,
                os.environ.get("DISPATCH_ACTION"),
                fetcher=fetcher,
                push_branches=push_branches,
                skip_draft_prs=skip_drafts,
                skip_docs_only=skip_docs,
            )
        else:
            raise ValueError(f"unsupported EVENT_NAME: {event_name!r}")

        if outputs.get("run_ci") == "true":
            print(
                f"Resolved CI target: repo={outputs['target_repo']} "
                f"pr={outputs['pr_number']} base={outputs['base_sha'][:12]} "
                f"head={outputs['head_sha'][:12]} suite={outputs['test_suite']} "
                f"shards={outputs['total_shards']}"
            )
            print(
                f"PyTorch build flags: {outputs.get('build_flag_names') or 'defaults'}"
            )
            if outputs.get("extra_test_names"):
                print(f"PyTorch extra tests: {outputs['extra_test_names']}")
            if outputs.get("test_env_names"):
                print(f"PyTorch test environment: {outputs['test_env_names']}")
        else:
            print(f"CI skipped: {outputs.get('reason')}")

        output_arg = args[1] if len(args) == 2 else os.environ.get("GITHUB_OUTPUT", "")
        if output_arg:
            write_outputs(Path(output_arg), outputs)
        else:
            print(json.dumps(outputs, sort_keys=True))

        summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
        if summary_path:
            with Path(summary_path).open("a", encoding="utf-8") as summary_file:
                summary_file.write(format_prepare_summary(outputs) + "\n")
    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(f"::error::Invalid CI trigger or parameters: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
