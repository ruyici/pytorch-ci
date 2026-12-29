# RuyiCI PyTorch RISC-V CI

This repository hosts the GitHub Actions control plane for running RuyiCI PyTorch builds and hardware tests on RISC-V (`riscv64`), exclusively serving [`RuyiAI-Stack/pytorch`](https://github.com/RuyiAI-Stack/pytorch) Pull Requests and branch `push` events via RuyiCI Jenkins.

## Architecture & Optimizations

`PyTorch RISC-V CI` (`.github/workflows/ci-riscv64.yml`) runs only for `RuyiAI-Stack/pytorch` events as a two-stage pipeline:

1. **`resolve-ci-target` (`ubuntu-24.04` hosted runner)**:
   - **Zero-cost job pre-filter (`jobs.prepare.if`)**: Dispatches from any repository other than `RuyiAI-Stack/pytorch`, non-trigger PR actions (`closed`, `labeled`, `edited`, etc.), deleted refs, tag pushes, and unmonitored branch pushes skip immediately without provisioning a runner.
   - Validates inputs and resolves live PR or branch metadata from `RuyiAI-Stack/pytorch` before touching the self-hosted `riscv64` environment or `JENKINS_API_TOKEN`.
   - Supports both **`pull_request`** (`opened`, `synchronize`, `reopened`, `ready_for_review`) and **`push`** (`refs/heads/riscv` by default, configurable via `PUSH_BRANCHES`).
   - Skips **Draft PRs** automatically (until marked `ready_for_review`, unless `[run-ci]` / `[ci]` is in the PR title or the `run-ci` label is applied).
   - Skips **`[skip ci]`** PRs/commits, **documentation-only** changes (`*.md`, `*.rst`, `LICENSE`, etc.), and **stale dispatches** whose PR or branch head has already moved to a newer commit.
2. **`pytorch-riscv64-jenkins-ci` (`[self-hosted, linux, amd64]`, `environment: riscv64`)**:
   - Uses PR- or branch-scoped concurrency (`cancel-in-progress: true`) so pushing a new commit cancels superseded builds on the same PR or branch without allowing skipped runs to cancel active builds.
   - Streams `/home/jenkins/scripts/jenkins-run-crcr.sh`, validates `pytorch-ci-stat.json` and `pytorch-core-ci-stat.json`, publishes a detailed Markdown summary to `$GITHUB_STEP_SUMMARY`, archives logs/stat JSONs as workflow artifacts, and optionally posts commit statuses back to `RuyiAI-Stack/pytorch`.

`CI Self-Test` (`.github/workflows/self-test.yml`) runs automatically on PRs and pushes to `ruyici/pytorch-ci` itself to execute Python unit tests and validate workflow YAML and embedded shell blocks.

## Enabling PR and Push Triggers from `RuyiAI-Stack/pytorch`

1. Create a fine-grained Personal Access Token (or GitHub App token) with **Contents: Read and write** permission scoped only to `ruyici/pytorch-ci`, and save it in `RuyiAI-Stack/pytorch` repository secrets as `RUYICI_DISPATCH_TOKEN`.
2. Copy [`examples/ruyiai-stack-pytorch-dispatch.yml`](examples/ruyiai-stack-pytorch-dispatch.yml) into `RuyiAI-Stack/pytorch` at `.github/workflows/dispatch-ruyici-riscv64.yml`.
   - Alternatively, any webhook relay forwarding `RuyiAI-Stack/pytorch` `pull_request` and `push` events via `POST /repos/ruyici/pytorch-ci/dispatches` is supported out of the box (both `{event_type, delivery_id, payload}` envelope and direct GitHub webhook payload formats). Events from any other repository are ignored.
3. *(Optional)* To report `pending` / `success` / `failure` commit statuses back onto `RuyiAI-Stack/pytorch` PR and branch commits, configure `RUYIAI_STATUS_TOKEN` (with **Commit statuses: Read and write** on `RuyiAI-Stack/pytorch`) in `ruyici/pytorch-ci` secrets.

## Manual Runs (`workflow_dispatch`)

You can manually trigger **PyTorch RISC-V CI** for `RuyiAI-Stack/pytorch` from the Actions tab using either:

- **`pr_number`**: A `RuyiAI-Stack/pytorch` PR number (with optional 7–40 character `head_sha` expected check or `base_sha` override), or
- **Direct Commit SHA**: Leave `pr_number` empty and specify `head_sha` (7–40 hex characters) present in `RuyiAI-Stack/pytorch`. `base_sha` is verified against `RuyiAI-Stack/pytorch` if provided, or automatically resolved from `head_sha`'s first parent commit when omitted.

### Build Flags, Extra Tests, and Test Environment

All three optional configuration inputs support **both comma-separated entries** (convenient for GitHub's single-line web UI) and **newline-separated entries** (via CLI/API):

- `pytorch_build_flags`: Only names starting with `USE_`, `BUILD_`, `CMAKE_`, or `TORCH_` are accepted (internal commas inside flag values such as `-Wl,-rpath,/opt/lib` are preserved).
  ```text
  USE_TORQ_TILE=1,BUILD_TEST=0
  ```
- `pytorch_extra_tests`: Additional test names (comma, whitespace, or newline separated).
  ```text
  test_torq_tile
  ```
- `pytorch_test_env`: Uppercase environment assignments (`NAME=VALUE`).
  ```text
  OPENBLAS_CORETYPE=RISCV64_GENERIC,PYTORCH_TEST_WITH_TORQ_TILE=1,TORCH_TORQ_TILE=1
  ```

The workflow logs only validated variable names and never prints secret values or the runner environment.

## Repository Configuration Reference

| Type | Name | Default | Description |
| --- | --- | --- | --- |
| Secret | `JENKINS_API_TOKEN` | *(required)* | Jenkins API token in the `riscv64` environment |
| Secret | `RUYIAI_STATUS_TOKEN` | *(optional)* | Token with `statuses: write` on `RuyiAI-Stack/pytorch` to post commit statuses |
| Secret | `RUYIAI_GITHUB_TOKEN` | *(optional)* | Optional read token for GitHub API queries (falls back to `github.token`) |
| Variable | `PUSH_BRANCHES` | `riscv` | Comma-separated `RuyiAI-Stack/pytorch` branches that trigger CI on `push` (use `*` for all branches) |
| Variable | `SKIP_DRAFT_PRS` | `true` | Set to `false` to run automatic CI on draft PRs without `[run-ci]` |
| Variable | `SKIP_DOCS_ONLY` | `true` | Set to `false` to run automatic CI on documentation-only PRs and pushes |

## Local Testing

Run the unit tests locally without network or Jenkins access:

```bash
python3 -m unittest discover -s scripts -p 'test_*.py' -v
```
