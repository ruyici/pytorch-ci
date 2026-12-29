#!/usr/bin/env python3

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from resolve_ci_target import (
    TARGET_REPO,
    format_prepare_summary,
    is_docs_only_file_list,
    main,
    parse_build_flags,
    parse_extra_tests,
    parse_push_branches,
    parse_test_env,
    resolve_manual_target,
    resolve_repository_dispatch,
    verify_queued_target_freshness,
    write_outputs,
)


BASE_SHA = "1" * 40
HEAD_SHA = "a" * 40
OTHER_SHA = "b" * 40
OLD_FORCED_BEFORE_SHA = "c" * 40


def make_fetcher(
    *,
    pr_number: int = 58,
    state: str = "open",
    draft: bool = False,
    title: str = "Add RVV kernel optimization",
    labels: list[dict[str, str]] | None = None,
    base_sha: str = BASE_SHA,
    head_sha: str = HEAD_SHA,
    branch: str = "riscv",
    branch_sha: str | None = None,
    commit_message: str = "Add VecRVV CPU vectorization ISA support",
    files: list[str] | None = None,
):
    file_entries = [
        {"filename": name}
        for name in (
            files
            if files is not None
            else ["aten/src/ATen/native/cpu/Reduce.cpp"]
        )
    ]
    pr_data = {
        "number": pr_number,
        "state": state,
        "draft": draft,
        "title": title,
        "labels": labels or [],
        "html_url": f"https://github.com/{TARGET_REPO}/pull/{pr_number}",
        "base": {"sha": base_sha, "ref": "riscv"},
        "head": {"sha": head_sha, "ref": "rvv-opt"},
    }
    live_branch_head = branch_sha or head_sha
    branch_data = {
        "name": branch,
        "commit": {
            "sha": live_branch_head,
            "html_url": f"https://github.com/{TARGET_REPO}/commit/{live_branch_head}",
            "commit": {"message": commit_message},
            "parents": [{"sha": base_sha}],
        },
    }
    compare_data = {"files": file_entries}
    known_commits = {
        head_sha: {
            "sha": head_sha,
            "html_url": f"https://github.com/{TARGET_REPO}/commit/{head_sha}",
            "commit": {"message": commit_message},
            "parents": [{"sha": base_sha}],
        },
        base_sha: {
            "sha": base_sha,
            "html_url": f"https://github.com/{TARGET_REPO}/commit/{base_sha}",
            "commit": {"message": "Parent commit"},
            "parents": [{"sha": "2" * 40}],
        },
    }

    def fetcher(path: str, **_kwargs: object):
        if path == f"/repos/RuyiAI-Stack/pytorch/pulls/{pr_number}":
            return pr_data
        if path == f"/repos/RuyiAI-Stack/pytorch/pulls/{pr_number}/files?per_page=100":
            return file_entries
        if path == f"/repos/RuyiAI-Stack/pytorch/branches/{branch}":
            return branch_data
        if path.startswith("/repos/RuyiAI-Stack/pytorch/commits/"):
            prefix = path.rsplit("/", 1)[1].lower()
            for full_sha, obj in known_commits.items():
                if full_sha.startswith(prefix):
                    return obj
            raise ValueError(f"GitHub API {path} failed with HTTP 422")
        if path.startswith("/repos/RuyiAI-Stack/pytorch/compare/"):
            return compare_data
        raise AssertionError(f"unexpected GitHub API path: {path}")

    return fetcher


def pr_dispatch_event(
    *,
    wrapped: bool = True,
    action: str = "synchronize",
    repo: str = TARGET_REPO,
    pr_number: int = 58,
    state: str = "open",
    draft: bool = False,
    title: str = "Add RVV kernel optimization",
    labels: list[dict[str, str]] | None = None,
    head_sha: str = HEAD_SHA,
):
    pr_payload = {
        "action": action,
        "repository": {"full_name": repo},
        "pull_request": {
            "number": pr_number,
            "state": state,
            "draft": draft,
            "title": title,
            "labels": labels or [],
            "base": {"sha": BASE_SHA, "ref": "riscv"},
            "head": {"sha": head_sha, "ref": "rvv-opt"},
        },
    }
    if wrapped:
        return {
            "action": "pull_request",
            "client_payload": {
                "event_type": "pull_request",
                "delivery_id": "delivery-123",
                "payload": pr_payload,
            },
        }
    return {"action": "pull_request", "client_payload": pr_payload}


def push_dispatch_event(
    *,
    wrapped: bool = True,
    repo: str = TARGET_REPO,
    ref: str = "refs/heads/riscv",
    before: str = BASE_SHA,
    after: str = HEAD_SHA,
    deleted: bool = False,
    forced: bool = False,
    message: str = "Add VecRVV CPU vectorization ISA support",
):
    push_payload = {
        "repository": {"full_name": repo},
        "ref": ref,
        "before": before,
        "after": after,
        "deleted": deleted,
        "forced": forced,
        "head_commit": {"message": message},
    }
    if wrapped:
        return {
            "action": "push",
            "client_payload": {
                "event_type": "push",
                "delivery_id": "delivery-push-1",
                "payload": push_payload,
            },
        }
    return {"action": "push", "client_payload": push_payload}


class ResolveCiTargetTest(unittest.TestCase):
    def test_pull_request_dispatch_wrapped_and_direct_formats(self):
        for wrapped in (True, False):
            with self.subTest(wrapped=wrapped):
                result = resolve_repository_dispatch(
                    pr_dispatch_event(wrapped=wrapped),
                    "pull_request",
                    fetcher=make_fetcher(),
                )
                self.assertEqual(result["run_ci"], "true")
                self.assertEqual(result["target_repo"], TARGET_REPO)
                self.assertEqual(result["pr_number"], "58")
                self.assertEqual(result["branch"], "")
                self.assertEqual(result["base_sha"], BASE_SHA)
                self.assertEqual(result["head_sha"], HEAD_SHA)
                self.assertEqual(
                    result["concurrency_key"], "RuyiAI-Stack-pytorch-pr-58-core"
                )

    def test_push_dispatch_wrapped_and_direct_formats(self):
        for wrapped in (True, False):
            with self.subTest(wrapped=wrapped):
                result = resolve_repository_dispatch(
                    push_dispatch_event(wrapped=wrapped),
                    "push",
                    fetcher=make_fetcher(),
                )
                self.assertEqual(result["run_ci"], "true")
                self.assertEqual(result["target_repo"], TARGET_REPO)
                self.assertEqual(result["pr_number"], "0")
                self.assertEqual(result["branch"], "riscv")
                self.assertEqual(result["base_sha"], BASE_SHA)
                self.assertEqual(result["head_sha"], HEAD_SHA)
                self.assertEqual(
                    result["concurrency_key"],
                    "RuyiAI-Stack-pytorch-branch-riscv-core",
                )

    def test_push_null_before_or_forced_push_uses_parent_sha(self):
        null_before = resolve_repository_dispatch(
            push_dispatch_event(before="0" * 40),
            "push",
            fetcher=make_fetcher(),
        )
        self.assertEqual(null_before["run_ci"], "true")
        self.assertEqual(null_before["base_sha"], BASE_SHA)

        forced_push = resolve_repository_dispatch(
            push_dispatch_event(before=OLD_FORCED_BEFORE_SHA, forced=True),
            "push",
            fetcher=make_fetcher(),
        )
        self.assertEqual(forced_push["run_ci"], "true")
        self.assertEqual(forced_push["base_sha"], BASE_SHA)
        self.assertEqual(forced_push["head_sha"], HEAD_SHA)

    def test_push_filters_deleted_tags_other_branches_stale_and_docs(self):
        deleted = resolve_repository_dispatch(
            push_dispatch_event(deleted=True, after="0" * 40),
            "push",
            fetcher=make_fetcher(),
        )
        self.assertEqual(deleted["run_ci"], "false")

        tag_push = resolve_repository_dispatch(
            push_dispatch_event(ref="refs/tags/ciflow/riscv64/123"),
            "push",
            fetcher=make_fetcher(),
        )
        self.assertEqual(tag_push["run_ci"], "false")

        feature_branch = resolve_repository_dispatch(
            push_dispatch_event(ref="refs/heads/feature-x"),
            "push",
            fetcher=make_fetcher(),
            push_branches=parse_push_branches("riscv"),
        )
        self.assertEqual(feature_branch["run_ci"], "false")
        self.assertIn("ignored push branch", feature_branch["reason"])

        stale_push = resolve_repository_dispatch(
            push_dispatch_event(after=HEAD_SHA),
            "push",
            fetcher=make_fetcher(branch_sha=OTHER_SHA),
        )
        self.assertEqual(stale_push["run_ci"], "false")
        self.assertIn("stale push", stale_push["reason"])

        docs_push = resolve_repository_dispatch(
            push_dispatch_event(),
            "push",
            fetcher=make_fetcher(files=["README.md"]),
        )
        self.assertEqual(docs_push["run_ci"], "false")
        self.assertIn("documentation", docs_push["reason"])

    def test_non_ruyiai_stack_repository_is_strictly_rejected(self):
        for other_repo in ("pytorch/pytorch", "XYenChi/pytorch", "ruyici/pytorch-ci"):
            with self.subTest(other_repo=other_repo):
                with self.assertRaisesRegex(
                    ValueError, "event repository must be RuyiAI-Stack/pytorch"
                ):
                    resolve_repository_dispatch(
                        pr_dispatch_event(repo=other_repo),
                        "pull_request",
                        fetcher=make_fetcher(),
                    )
                with self.assertRaisesRegex(
                    ValueError, "event repository must be RuyiAI-Stack/pytorch"
                ):
                    resolve_repository_dispatch(
                        push_dispatch_event(repo=other_repo),
                        "push",
                        fetcher=make_fetcher(),
                    )

    def test_pull_request_actions_opened_reopened_ready_for_review_run(self):
        for action in ("opened", "synchronize", "reopened", "ready_for_review"):
            with self.subTest(action=action):
                result = resolve_repository_dispatch(
                    pr_dispatch_event(action=action),
                    "pull_request",
                    fetcher=make_fetcher(),
                )
                self.assertEqual(result["run_ci"], "true")

    def test_non_trigger_pull_request_actions_are_skipped(self):
        for action in ("closed", "labeled", "edited", "converted_to_draft"):
            with self.subTest(action=action):
                result = resolve_repository_dispatch(
                    pr_dispatch_event(action=action),
                    "pull_request",
                    fetcher=make_fetcher(),
                )
                self.assertEqual(result["run_ci"], "false")
                self.assertIn("ignored pull_request action", result["reason"])

    def test_draft_pr_is_skipped_unless_forced(self):
        skipped = resolve_repository_dispatch(
            pr_dispatch_event(draft=True),
            "pull_request",
            fetcher=make_fetcher(draft=True),
        )
        self.assertEqual(skipped["run_ci"], "false")
        self.assertIn("draft", skipped["reason"])

        forced_by_title = resolve_repository_dispatch(
            pr_dispatch_event(draft=True, title="[run-ci] Test draft RVV PR"),
            "pull_request",
            fetcher=make_fetcher(draft=True, title="[run-ci] Test draft RVV PR"),
        )
        self.assertEqual(forced_by_title["run_ci"], "true")

        forced_by_label = resolve_repository_dispatch(
            pr_dispatch_event(draft=True, labels=[{"name": "run-ci"}]),
            "pull_request",
            fetcher=make_fetcher(draft=True, labels=[{"name": "run-ci"}]),
        )
        self.assertEqual(forced_by_label["run_ci"], "true")

    def test_skip_ci_marker_skips_pr_and_push(self):
        pr_res = resolve_repository_dispatch(
            pr_dispatch_event(title="[skip ci] Update comments"),
            "pull_request",
            fetcher=make_fetcher(title="[skip ci] Update comments"),
        )
        self.assertEqual(pr_res["run_ci"], "false")
        self.assertIn("skip-ci", pr_res["reason"])

        push_res = resolve_repository_dispatch(
            push_dispatch_event(message="Chore [skip ci]"),
            "push",
            fetcher=make_fetcher(commit_message="Chore [skip ci]"),
        )
        self.assertEqual(push_res["run_ci"], "false")
        self.assertIn("skip-ci", push_res["reason"])

    def test_docs_only_pr_is_skipped_automatically(self):
        self.assertTrue(
            is_docs_only_file_list(
                [{"filename": "README.md"}, {"filename": "docs/rvv.rst"}]
            )
        )
        self.assertFalse(
            is_docs_only_file_list(
                [{"filename": "README.md"}, {"filename": "torch/__init__.py"}]
            )
        )
        result = resolve_repository_dispatch(
            pr_dispatch_event(),
            "pull_request",
            fetcher=make_fetcher(files=["README.md", "docs/riscv.md"]),
        )
        self.assertEqual(result["run_ci"], "false")
        self.assertIn("documentation", result["reason"])

    def test_stale_pr_head_skips_cleanly_on_pr_dispatch(self):
        result = resolve_repository_dispatch(
            pr_dispatch_event(head_sha=HEAD_SHA),
            "pull_request",
            fetcher=make_fetcher(head_sha=OTHER_SHA),
        )
        self.assertEqual(result["run_ci"], "false")
        self.assertIn("stale dispatch", result["reason"])

    def test_manual_target_supports_pr_short_sha_auto_parent_and_rejects_bad_commits(self):
        by_pr = resolve_manual_target(
            {
                "pr_number": "58",
                "head_sha": HEAD_SHA[:8],
                "total_shards": "6",
                "test_suite": "full",
                "pytorch_build_flags": "USE_TORQ_TILE=1, BUILD_TEST=0",
                "pytorch_extra_tests": "test_torq_tile, test_nn",
                "pytorch_test_env": "OPENBLAS_CORETYPE=RISCV64_GENERIC,TORCH_TORQ_TILE=1",
            },
            fetcher=make_fetcher(),
        )
        self.assertEqual(by_pr["run_ci"], "true")
        self.assertEqual(by_pr["pr_number"], "58")
        self.assertEqual(by_pr["head_sha"], HEAD_SHA)
        self.assertEqual(by_pr["build_flags"], "USE_TORQ_TILE=1\nBUILD_TEST=0")

        # Single abbreviated head_sha auto-resolves full head_sha and parent base_sha
        by_head_only = resolve_manual_target(
            {"head_sha": HEAD_SHA[:10]},
            fetcher=make_fetcher(),
        )
        self.assertEqual(by_head_only["pr_number"], "0")
        self.assertEqual(by_head_only["base_sha"], BASE_SHA)
        self.assertEqual(by_head_only["head_sha"], HEAD_SHA)
        self.assertEqual(
            by_head_only["pr_title"], "Add VecRVV CPU vectorization ISA support"
        )

        # Unknown commit not in RuyiAI-Stack/pytorch fails fast
        with self.assertRaisesRegex(ValueError, "HTTP 422"):
            resolve_manual_target(
                {"head_sha": "f" * 40},
                fetcher=make_fetcher(),
            )

        # Identical base_sha and head_sha is rejected
        with self.assertRaisesRegex(ValueError, "must be different commits"):
            resolve_manual_target(
                {"base_sha": HEAD_SHA, "head_sha": HEAD_SHA},
                fetcher=make_fetcher(),
            )

    def test_queue_freshness_recheck_catches_closed_moved_draft_and_branch_updates(self):
        # Current PR remains fresh
        ok_pr = verify_queued_target_freshness(
            event_name="repository_dispatch",
            pr_number="58",
            branch="",
            expected_head_sha=HEAD_SHA,
            fetcher=make_fetcher(),
        )
        self.assertEqual(ok_pr["fresh"], "true")

        # PR closed while queued
        closed_pr = verify_queued_target_freshness(
            event_name="repository_dispatch",
            pr_number="58",
            branch="",
            expected_head_sha=HEAD_SHA,
            fetcher=make_fetcher(state="closed"),
        )
        self.assertEqual(closed_pr["fresh"], "false")
        self.assertIn("closed", closed_pr["reason"])

        # PR head moved while queued
        moved_pr = verify_queued_target_freshness(
            event_name="repository_dispatch",
            pr_number="58",
            branch="",
            expected_head_sha=HEAD_SHA,
            fetcher=make_fetcher(head_sha=OTHER_SHA),
        )
        self.assertEqual(moved_pr["fresh"], "false")
        self.assertIn("head moved", moved_pr["reason"])

        # PR converted to draft while queued
        draft_pr = verify_queued_target_freshness(
            event_name="repository_dispatch",
            pr_number="58",
            branch="",
            expected_head_sha=HEAD_SHA,
            fetcher=make_fetcher(draft=True),
        )
        self.assertEqual(draft_pr["fresh"], "false")
        self.assertIn("draft", draft_pr["reason"])

        # Branch riscv moved while queued
        moved_branch = verify_queued_target_freshness(
            event_name="repository_dispatch",
            pr_number="0",
            branch="riscv",
            expected_head_sha=HEAD_SHA,
            fetcher=make_fetcher(branch_sha=OTHER_SHA),
        )
        self.assertEqual(moved_branch["fresh"], "false")
        self.assertIn("branch riscv moved", moved_branch["reason"])

        # Manual workflow_dispatch always runs even if branch moved
        manual = verify_queued_target_freshness(
            event_name="workflow_dispatch",
            pr_number="0",
            branch="",
            expected_head_sha=HEAD_SHA,
            fetcher=make_fetcher(branch_sha=OTHER_SHA),
        )
        self.assertEqual(manual["fresh"], "true")

    def test_parameter_parsers_preserve_internal_commas_and_reject_unsafe_values(self):
        flags, names = parse_build_flags(
            "CMAKE_EXE_LINKER_FLAGS=-Wl,-rpath,/opt/riscv,USE_OPENMP=1"
        )
        self.assertEqual(
            flags, "CMAKE_EXE_LINKER_FLAGS=-Wl,-rpath,/opt/riscv\nUSE_OPENMP=1"
        )
        self.assertEqual(names, ["CMAKE_EXE_LINKER_FLAGS", "USE_OPENMP"])

        env_val, env_names = parse_test_env("CUSTOM_LIST=a,b,c,OPENBLAS_NUM_THREADS=4")
        self.assertEqual(env_val, "CUSTOM_LIST=a,b,c\nOPENBLAS_NUM_THREADS=4")
        self.assertEqual(env_names, ["CUSTOM_LIST", "OPENBLAS_NUM_THREADS"])

        for bad_flag in ("BAD_PREFIX=1", "TORCH_SECRET_KEY=1", "USE_X=1\x00"):
            with self.subTest(bad_flag=bad_flag), self.assertRaises(ValueError):
                parse_build_flags(bad_flag)

        for bad_test in ("-k", "../escape", "bad;rm"):
            with self.subTest(bad_test=bad_test), self.assertRaises(ValueError):
                parse_extra_tests(bad_test)

        for bad_env in ("lowercase=1", "API_TOKEN=1", "LD_PRELOAD=/tmp/x.so"):
            with self.subTest(bad_env=bad_env), self.assertRaises(ValueError):
                parse_test_env(bad_env)

    def test_write_outputs_and_cli_execution_including_verify_fresh(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "github_output"
            summary_path = Path(tmpdir) / "summary.md"
            event_path = Path(tmpdir) / "event.json"
            event_path.write_text(
                json.dumps(push_dispatch_event()), encoding="utf-8"
            )

            write_outputs(out_path, {"simple": "ok", "multi": "A=1\nB=2"})
            raw_out = out_path.read_text(encoding="utf-8")
            self.assertIn("simple=ok\n", raw_out)
            self.assertIn("multi<<ghadelim_", raw_out)
            self.assertIn("\nA=1\nB=2\nghadelim_", raw_out)

            cli_out_path = Path(tmpdir) / "cli_output"
            env = {
                "EVENT_NAME": "repository_dispatch",
                "DISPATCH_ACTION": "push",
                "GITHUB_EVENT_PATH": str(event_path),
                "GITHUB_STEP_SUMMARY": str(summary_path),
            }
            with (
                patch.dict(os.environ, env, clear=False),
                patch(
                    "resolve_ci_target.github_api_get_json",
                    side_effect=make_fetcher(),
                ),
            ):
                rc = main(["resolve_ci_target.py", str(cli_out_path)])
            self.assertEqual(rc, 0)
            self.assertIn("run_ci=true", cli_out_path.read_text(encoding="utf-8"))
            self.assertIn(
                "PyTorch RISC-V CI Target Resolved",
                summary_path.read_text(encoding="utf-8"),
            )

            fresh_out_path = Path(tmpdir) / "fresh_output"
            stale_env = {
                "EVENT_NAME": "repository_dispatch",
                "PR_NUMBER": "58",
                "BRANCH_NAME": "",
                "HEAD_SHA": HEAD_SHA,
                "GITHUB_STEP_SUMMARY": str(summary_path),
            }
            with (
                patch.dict(os.environ, stale_env, clear=False),
                patch(
                    "resolve_ci_target.github_api_get_json",
                    side_effect=make_fetcher(state="closed"),
                ),
            ):
                rc = main(
                    ["resolve_ci_target.py", "--verify-fresh", str(fresh_out_path)]
                )
            self.assertEqual(rc, 0)
            self.assertIn("fresh=false", fresh_out_path.read_text(encoding="utf-8"))
            self.assertIn(
                "Skipped After Queue Wait",
                summary_path.read_text(encoding="utf-8"),
            )
            self.assertIn(
                "Skipped",
                format_prepare_summary({"run_ci": "false", "reason": "draft"}),
            )


if __name__ == "__main__":
    unittest.main()
