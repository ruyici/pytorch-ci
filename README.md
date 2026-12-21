# PyTorch CRCR Integration

This repository provides the GitHub-side integration for running RuyiCI PyTorch CI tests on upstream PyTorch Pull Requests through CRCR (Cross-Repository CI Relay).

It connects GitHub events to the existing RuyiCI Jenkins infrastructure, allowing upstream PyTorch Pull Requests to trigger builds and tests on RISC-V hardware.

The official CRCR receiver listens only for `push` dispatches and pre-filters
events at the GitHub Actions job level before provisioning a runner. At L1 it
starts the existing Jenkins-backed workflow only for non-deleted
`refs/tags/ciflow/riscv64/<PR number>` pushes. It uses four core-test shards and
does not accept build flags, extra tests, or test environment values from the
dispatch payload. Unrelated push events are skipped without starting a runner.

The manual workflow accepts `pytorch_build_flags` as newline-separated build
environment assignments. Only
names beginning with `USE_`, `BUILD_`, `CMAKE_`, or `TORCH_` are accepted. For
example:

```text
USE_TORQ_TILE=1
BUILD_TEST=0
```

The workflow prints only these validated assignments. It never prints the full
environment, which contains the Jenkins API token.

Additional tests can be supplied manually with `pytorch_extra_tests`, using one
entry per line. The GitHub manual input for `pytorch_test_env` is a single-line
field, so enter multiple assignments separated by commas. Commas are not
supported inside manual-input values. For torq-tile, use:

```text
pytorch_extra_tests:
test_torq_tile

pytorch_test_env:
OPENBLAS_CORETYPE=RISCV64_GENERIC,PYTORCH_TEST_WITH_TORQ_TILE=1,TORCH_TORQ_TILE=1
```

The CRCR payload validator can be tested without network or Jenkins access:

```bash
python3 -m unittest discover -s scripts -p 'test_*.py' -v
```
