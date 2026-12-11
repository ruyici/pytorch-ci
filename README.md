# PyTorch CRCR Integration

This repository provides the GitHub-side integration for running RuyiCI PyTorch CI tests on upstream PyTorch Pull Requests through CRCR (Cross-Repository CI Relay).

It connects GitHub events to the existing RuyiCI Jenkins infrastructure, allowing upstream PyTorch Pull Requests to trigger builds and tests on RISC-V hardware.

The manual workflow and `repository_dispatch` payload accept
`pytorch_build_flags` as newline-separated build environment assignments. Only
names beginning with `USE_`, `BUILD_`, `CMAKE_`, or `TORCH_` are accepted. For
example:

```text
USE_TORQ_TILE=1
BUILD_TEST=0
```

The workflow prints only these validated assignments. It never prints the full
environment, which contains the Jenkins API token.

Additional tests and their runtime environment can be supplied with
`pytorch_extra_tests` and `pytorch_test_env`. The manual workflow uses a
single-line field, so enter comma-separated assignments there; commas cannot
be included in manual-input values. A `repository_dispatch` payload continues
to use newline-separated assignments and preserves commas in values. For
torq-tile, use:

```text
pytorch_extra_tests:
test_torq_tile

pytorch_test_env:
OPENBLAS_CORETYPE=RISCV64_GENERIC,PYTORCH_TEST_WITH_TORQ_TILE=1,TORCH_TORQ_TILE=1
```
