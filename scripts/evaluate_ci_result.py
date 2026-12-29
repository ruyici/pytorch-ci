#!/usr/bin/env python3
"""Parse Jenkins CI logs, validate PyTorch test statistics, and write step summaries."""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
CI_STAT_URL_RE = re.compile(r"https://[^\s\"'<>]+/pytorch-ci-stat\.json")
CORE_STAT_URL_RE = re.compile(r"https://[^\s\"'<>]+/pytorch-core-ci-stat\.json")
JENKINS_JOB_URL_RE = re.compile(r"https://[^\s\"'<>]+/job/[^\s\"'<>]+")

JsonDownloader = Callable[[str], dict[str, Any]]


@dataclass(frozen=True)
class LogUrls:
    ci_stat_url: str
    core_stat_url: str
    result_base_url: str
    jenkins_job_url: str


@dataclass(frozen=True)
class EvaluationResult:
    succeeded: bool
    passed: int
    skipped: int
    failed_tests: list[str]
    core_failed_tests: list[str]
    reason: str
    urls: LogUrls


def clean_log_text(raw_log: str) -> str:
    return ANSI_ESCAPE_RE.sub("", raw_log).replace("\r\n", "\n").replace("\r", "\n")


def extract_urls_from_log(raw_log: str) -> LogUrls:
    cleaned = clean_log_text(raw_log)
    ci_matches = CI_STAT_URL_RE.findall(cleaned)
    core_matches = CORE_STAT_URL_RE.findall(cleaned)
    job_matches = JENKINS_JOB_URL_RE.findall(cleaned)

    ci_stat_url = ci_matches[-1] if ci_matches else ""
    core_stat_url = core_matches[-1] if core_matches else ""

    if ci_stat_url and not core_stat_url:
        base_dir = ci_stat_url.rsplit("/", 1)[0]
        core_stat_url = f"{base_dir}/pytorch-core-ci-stat.json"
    elif core_stat_url and not ci_stat_url:
        base_dir = core_stat_url.rsplit("/", 1)[0]
        ci_stat_url = f"{base_dir}/pytorch-ci-stat.json"

    result_base_url = ci_stat_url.rsplit("/", 1)[0] if ci_stat_url else ""
    jenkins_job_url = job_matches[-1] if job_matches else ""
    return LogUrls(
        ci_stat_url=ci_stat_url,
        core_stat_url=core_stat_url,
        result_base_url=result_base_url,
        jenkins_job_url=jenkins_job_url,
    )


def download_json(
    url: str, retries: int = 5, retry_delay: float = 3.0
) -> dict[str, Any]:
    headers = {"Accept": "application/json", "User-Agent": "ruyici-pytorch-ci"}
    last_error: Exception | None = None
    for attempt in range(retries):
        request = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = json.loads(response.read().decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError(f"JSON from {url} is not an object")
                return data
        except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError) as err:
            last_error = err
            if attempt + 1 < retries:
                time.sleep(retry_delay * (attempt + 1))
    raise ValueError(f"failed to download {url}: {last_error}")


def normalize_failed_list(raw_failed: object) -> list[str]:
    if raw_failed is None:
        return []
    if not isinstance(raw_failed, list):
        raise ValueError("stat JSON 'failed' field must be a list or null")
    items: list[str] = []
    for entry in raw_failed:
        if isinstance(entry, str):
            items.append(entry)
        elif isinstance(entry, dict):
            label = (
                entry.get("name")
                or entry.get("test")
                or entry.get("suite")
                or json.dumps(entry, sort_keys=True)
            )
            items.append(str(label))
        else:
            items.append(str(entry))
    return items


def parse_non_negative_int(value: object, field_name: str) -> int:
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{field_name} must be an integer")
    parsed = int(str(value).strip())
    if parsed < 0:
        raise ValueError(f"{field_name} must be non-negative")
    return parsed


def evaluate_stats(
    ci_stat: dict[str, Any], core_stat: dict[str, Any], urls: LogUrls
) -> EvaluationResult:
    summary = ci_stat.get("summary") or {}
    if not isinstance(summary, dict):
        raise ValueError("ci-stat.json 'summary' field must be an object")

    passed = parse_non_negative_int(summary.get("PASSED", 0), "summary.PASSED")
    skipped = parse_non_negative_int(summary.get("SKIPPED", 0), "summary.SKIPPED")
    failed_tests = normalize_failed_list(ci_stat.get("failed"))
    core_failed_tests = normalize_failed_list(core_stat.get("failed"))

    if passed == 0:
        reason = "CI recorded zero passing tests"
        succeeded = False
    elif core_failed_tests:
        reason = f"{len(core_failed_tests)} core test(s) failed"
        succeeded = False
    elif failed_tests:
        reason = f"{len(failed_tests)} test(s) failed"
        succeeded = False
    else:
        reason = f"{passed} test(s) passed, 0 failed"
        succeeded = True

    return EvaluationResult(
        succeeded=succeeded,
        passed=passed,
        skipped=skipped,
        failed_tests=failed_tests,
        core_failed_tests=core_failed_tests,
        reason=reason,
        urls=urls,
    )


def format_early_failure_summary(
    raw_log: str, jenkins_rc: int, urls: LogUrls, meta: dict[str, str]
) -> str:
    cleaned = clean_log_text(raw_log)
    tail_lines = "\n".join(cleaned.strip().splitlines()[-50:])
    lines = [
        "### PyTorch RISC-V CI Failed (Build / Jenkins Execution)",
        "",
        f"- **Repository**: `{meta.get('target_repo', 'RuyiAI-Stack/pytorch')}`",
        f"- **PR / Target**: `{meta.get('pr_number', '0')}` (`{meta.get('head_sha', '')[:12]}`)",
        f"- **Jenkins Exit Code**: `{jenkins_rc}`",
        "- **Cause**: Jenkins did not publish `pytorch-ci-stat.json` result URLs.",
    ]
    if urls.jenkins_job_url:
        lines.append(f"- **Jenkins Job**: {urls.jenkins_job_url}")
    if tail_lines:
        lines.extend(
            [
                "",
                "<details><summary>Last 50 lines of Jenkins output</summary>",
                "",
                "```text",
                tail_lines,
                "```",
                "",
                "</details>",
            ]
        )
    return "\n".join(lines) + "\n"


def format_result_summary(result: EvaluationResult, meta: dict[str, str]) -> str:
    heading = (
        "### PyTorch RISC-V CI Passed"
        if result.succeeded
        else "### PyTorch RISC-V CI Failed"
    )
    pr_number = meta.get("pr_number", "0")
    target_repo = meta.get("target_repo", "RuyiAI-Stack/pytorch")
    pr_display = (
        f"[#{pr_number}](https://github.com/{target_repo}/pull/{pr_number})"
        if pr_number and pr_number != "0"
        else "Direct commit run"
    )

    lines = [
        heading,
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| **Repository** | `{target_repo}` |",
        f"| **PR / Target** | {pr_display} |",
        f"| **Commits** | `{meta.get('base_sha', '')[:12]}...{meta.get('head_sha', '')[:12]}` |",
        f"| **Test Suite** | `{meta.get('test_suite', 'core')}` |",
        f"| **Passed** | `{result.passed}` |",
        f"| **Failed (All)** | `{len(result.failed_tests)}` |",
        f"| **Failed (Core)** | `{len(result.core_failed_tests)}` |",
        f"| **Skipped** | `{result.skipped}` |",
        f"| **Status** | {result.reason} |",
        "",
        "#### Artifact & Report Links",
        f"- [Full CI Statistics (`pytorch-ci-stat.json`)]({result.urls.ci_stat_url})",
        f"- [Core CI Statistics (`pytorch-core-ci-stat.json`)]({result.urls.core_stat_url})",
    ]
    if result.urls.result_base_url:
        lines.append(f"- [Jenkins Result Directory]({result.urls.result_base_url})")
    if result.urls.jenkins_job_url:
        lines.append(f"- [Jenkins Build URL]({result.urls.jenkins_job_url})")

    combined_failures = list(
        dict.fromkeys([*result.core_failed_tests, *result.failed_tests])
    )
    if combined_failures:
        lines.extend(
            [
                "",
                f"<details open><summary>Failed Tests ({len(combined_failures)})</summary>",
                "",
            ]
        )
        for item in combined_failures[:100]:
            lines.append(f"- `{item}`")
        if len(combined_failures) > 100:
            lines.append(f"- ... and {len(combined_failures) - 100} more")
        lines.extend(["", "</details>"])

    return "\n".join(lines) + "\n"


def write_github_outputs(path: Path, values: dict[str, str]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for key, val in values.items():
            clean_val = val.replace("\r", " ").replace("\n", " ").strip()
            handle.write(f"{key}={clean_val}\n")


def run_evaluation(
    log_path: Path,
    *,
    jenkins_rc: int,
    ci_stat_out: Path,
    core_stat_out: Path,
    meta: dict[str, str],
    downloader: JsonDownloader = download_json,
    github_output: Path | None = None,
    step_summary: Path | None = None,
) -> EvaluationResult:
    raw_log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    urls = extract_urls_from_log(raw_log)

    if not urls.ci_stat_url or not urls.core_stat_url:
        if step_summary is not None:
            with step_summary.open("a", encoding="utf-8") as handle:
                handle.write(
                    format_early_failure_summary(raw_log, jenkins_rc, urls, meta)
                )
        if github_output is not None:
            write_github_outputs(
                github_output,
                {
                    "ci_status": "failure",
                    "status_description": f"Jenkins build failed (rc={jenkins_rc})",
                },
            )
        raise ValueError(
            f"Jenkins did not publish result URLs (jenkins-run-crcr.sh rc={jenkins_rc})"
        )

    ci_stat = downloader(urls.ci_stat_url)
    core_stat = downloader(urls.core_stat_url)
    ci_stat_out.write_text(json.dumps(ci_stat, indent=2) + "\n", encoding="utf-8")
    core_stat_out.write_text(json.dumps(core_stat, indent=2) + "\n", encoding="utf-8")

    result = evaluate_stats(ci_stat, core_stat, urls)

    if github_output is not None:
        write_github_outputs(
            github_output,
            {
                "ci_stat_url": urls.ci_stat_url,
                "core_stat_url": urls.core_stat_url,
                "result_base_url": urls.result_base_url,
                "ci_status": "success" if result.succeeded else "failure",
                "status_description": result.reason[:140],
            },
        )
    if step_summary is not None:
        with step_summary.open("a", encoding="utf-8") as handle:
            handle.write(format_result_summary(result, meta))

    return result


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv
    if len(args) not in (2, 3):
        print(f"usage: {args[0]} JENKINS_LOG [JENKINS_RC]", file=sys.stderr)
        return 2

    log_path = Path(args[1])
    jenkins_rc = int(args[2]) if len(args) == 3 else int(os.environ.get("JENKINS_RC", "0"))
    meta = {
        "target_repo": os.environ.get("TARGET_REPO", "RuyiAI-Stack/pytorch"),
        "pr_number": os.environ.get("PR_NUMBER", "0"),
        "base_sha": os.environ.get("BASE_SHA", ""),
        "head_sha": os.environ.get("HEAD_SHA", ""),
        "test_suite": os.environ.get("TEST_SUITE", "core"),
    }
    output_env = os.environ.get("GITHUB_OUTPUT", "").strip()
    summary_env = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()

    try:
        result = run_evaluation(
            log_path,
            jenkins_rc=jenkins_rc,
            ci_stat_out=Path(os.environ.get("CI_STAT_OUT", "ci-stat.json")),
            core_stat_out=Path(os.environ.get("CORE_STAT_OUT", "core-stat.json")),
            meta=meta,
            github_output=Path(output_env) if output_env else None,
            step_summary=Path(summary_env) if summary_env else None,
        )
    except (OSError, ValueError) as error:
        print(f"::error::{error}", file=sys.stderr)
        return 1

    if not result.succeeded:
        print(
            f"::error::CI failed ({result.reason}): "
            f"passed={result.passed} failed={len(result.failed_tests)} "
            f"core_failed={len(result.core_failed_tests)}",
            file=sys.stderr,
        )
        for test_name in [*result.core_failed_tests, *result.failed_tests][:20]:
            print(f"::error::Failed test: {test_name}", file=sys.stderr)
        return 1

    print(f"CI succeeded: {result.passed} tests passed and no tests failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
