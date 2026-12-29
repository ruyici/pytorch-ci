#!/usr/bin/env python3

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluate_ci_result import (
    extract_urls_from_log,
    main as evaluate_main,
    run_evaluation,
)
from report_commit_status import report_status


CI_URL = "https://community-ci.openruyi.cn/artifacts/run-42/pytorch-ci-stat.json"
CORE_URL = "https://community-ci.openruyi.cn/artifacts/run-42/pytorch-core-ci-stat.json"
JOB_URL = "https://community-ci.openruyi.cn/ruyici/job/PytorchCi/42/"


class EvaluateCiResultTest(unittest.TestCase):
    def test_extract_urls_handles_ansi_and_derives_sibling_url(self):
        raw_log = (
            f"\x1b[32mStarting job {JOB_URL}\x1b[0m\r\n"
            f"Published stats: {CI_URL}\r\n"
        )
        urls = extract_urls_from_log(raw_log)
        self.assertEqual(urls.ci_stat_url, CI_URL)
        self.assertEqual(urls.core_stat_url, CORE_URL)
        self.assertEqual(
            urls.result_base_url, "https://community-ci.openruyi.cn/artifacts/run-42"
        )
        self.assertEqual(urls.jenkins_job_url, JOB_URL)

    def test_successful_evaluation_writes_outputs_files_and_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            log_path = tmp / "jenkins.log"
            log_path.write_text(
                f"Job: {JOB_URL}\n{CI_URL}\n{CORE_URL}\n", encoding="utf-8"
            )
            output_path = tmp / "github_output"
            summary_path = tmp / "summary.md"

            def fake_downloader(url: str):
                if url == CI_URL:
                    return {"summary": {"PASSED": 320, "SKIPPED": 12}, "failed": []}
                if url == CORE_URL:
                    return {"summary": {"PASSED": 120}, "failed": []}
                raise AssertionError(url)

            result = run_evaluation(
                log_path,
                jenkins_rc=0,
                ci_stat_out=tmp / "ci-stat.json",
                core_stat_out=tmp / "core-stat.json",
                meta={
                    "target_repo": "RuyiAI-Stack/pytorch",
                    "pr_number": "58",
                    "base_sha": "1" * 40,
                    "head_sha": "a" * 40,
                    "test_suite": "core",
                },
                downloader=fake_downloader,
                github_output=output_path,
                step_summary=summary_path,
            )
            self.assertTrue(result.succeeded)
            self.assertEqual(result.passed, 320)
            self.assertTrue((tmp / "ci-stat.json").exists())
            self.assertTrue((tmp / "core-stat.json").exists())
            self.assertIn(
                "ci_status=success", output_path.read_text(encoding="utf-8")
            )
            self.assertIn(
                "PyTorch RISC-V CI Passed", summary_path.read_text(encoding="utf-8")
            )

    def test_failed_tests_and_zero_passed_fail_evaluation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            log_path = tmp / "jenkins.log"
            log_path.write_text(f"{CI_URL}\n{CORE_URL}\n", encoding="utf-8")
            summary_path = tmp / "summary.md"

            def failing_downloader(url: str):
                if url == CI_URL:
                    return {
                        "summary": {"PASSED": 100},
                        "failed": ["test_nn", {"name": "test_ops_riscv"}],
                    }
                return {"summary": {"PASSED": 50}, "failed": ["test_nn"]}

            result = run_evaluation(
                log_path,
                jenkins_rc=1,
                ci_stat_out=tmp / "ci-stat.json",
                core_stat_out=tmp / "core-stat.json",
                meta={"target_repo": "RuyiAI-Stack/pytorch", "pr_number": "58"},
                downloader=failing_downloader,
                step_summary=summary_path,
            )
            self.assertFalse(result.succeeded)
            self.assertEqual(result.failed_tests, ["test_nn", "test_ops_riscv"])
            summary_md = summary_path.read_text(encoding="utf-8")
            self.assertIn("PyTorch RISC-V CI Failed", summary_md)
            self.assertIn("test_ops_riscv", summary_md)

    def test_missing_stat_urls_writes_early_failure_summary_and_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            log_path = tmp / "jenkins.log"
            log_path.write_text(
                f"Started {JOB_URL}\nCMake Error: build failed\n", encoding="utf-8"
            )
            summary_path = tmp / "summary.md"
            output_path = tmp / "github_output"
            with patch.dict(
                os.environ,
                {
                    "GITHUB_STEP_SUMMARY": str(summary_path),
                    "GITHUB_OUTPUT": str(output_path),
                },
                clear=False,
            ):
                rc = evaluate_main(["evaluate_ci_result.py", str(log_path), "2"])
            self.assertEqual(rc, 1)
            self.assertIn(
                "Build / Jenkins Execution", summary_path.read_text(encoding="utf-8")
            )
            self.assertIn(
                "ci_status=failure", output_path.read_text(encoding="utf-8")
            )

    def test_report_commit_status_skips_without_token_and_posts_with_token(self):
        calls: list[tuple[str, dict[str, str], str]] = []

        def fake_poster(url: str, body: dict[str, str], token: str) -> None:
            calls.append((url, body, token))

        self.assertFalse(
            report_status(
                token="",
                target_repo="RuyiAI-Stack/pytorch",
                head_sha="a" * 40,
                state="pending",
                description="Running",
                target_url="https://github.com/ruyici/pytorch-ci/actions/runs/1",
                context="ruyici / riscv64 (core)",
                poster=fake_poster,
            )
        )
        self.assertEqual(calls, [])

        self.assertTrue(
            report_status(
                token="ghs_test",
                target_repo="RuyiAI-Stack/pytorch",
                head_sha="a" * 40,
                state="success",
                description="320 passed",
                target_url="https://github.com/ruyici/pytorch-ci/actions/runs/1",
                context="ruyici / riscv64 (core)",
                poster=fake_poster,
            )
        )
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0][0].endswith("/repos/RuyiAI-Stack/pytorch/statuses/" + "a" * 40))
        self.assertEqual(calls[0][1]["state"], "success")


if __name__ == "__main__":
    unittest.main()
