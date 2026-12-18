#!/usr/bin/env python3

import json
import re
import sys
from pathlib import Path


TAG_RE = re.compile(r"^refs/tags/ciflow/riscv64/([1-9][0-9]*)$")
SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
MAX_DELIVERY_ID_LENGTH = 200


def validate(event: object, dispatch_action: str | None = None) -> dict[str, str]:
    if not isinstance(event, dict):
        raise ValueError("event must be a JSON object")
    client_payload = event.get("client_payload")
    if not isinstance(client_payload, dict):
        raise ValueError("client_payload must be an object")

    delivery_id = client_payload.get("delivery_id")
    if (
        not isinstance(delivery_id, str)
        or not delivery_id.strip()
        or len(delivery_id) > MAX_DELIVERY_ID_LENGTH
    ):
        raise ValueError("delivery_id must be a non-empty string of at most 200 characters")

    payload = client_payload.get("payload")
    if not isinstance(payload, dict):
        raise ValueError("payload must be an object")
    repository = payload.get("repository")
    if not isinstance(repository, dict) or repository.get("full_name") != "pytorch/pytorch":
        raise ValueError("event repository must be pytorch/pytorch")

    event_type = client_payload.get("event_type")
    if dispatch_action is not None and dispatch_action != event_type:
        raise ValueError("repository dispatch action does not match event_type")
    if event_type == "pull_request":
        return {"run_ci": "false", "reason": "pull_request events are not run at L1"}
    if event_type != "push":
        raise ValueError("event_type must be push or pull_request")

    deleted = payload.get("deleted")
    if not isinstance(deleted, bool):
        raise ValueError("push deleted must be a boolean")
    if deleted:
        return {"run_ci": "false", "reason": "deleted push"}

    ref = payload.get("ref")
    if not isinstance(ref, str):
        raise ValueError("push ref must be a string")
    match = TAG_RE.fullmatch(ref)
    if match is None:
        if ref.startswith("refs/tags/ciflow/riscv64/"):
            raise ValueError("malformed ciflow/riscv64 tag")
        return {"run_ci": "false", "reason": "unrelated push ref"}

    head_sha = payload.get("after")
    if not isinstance(head_sha, str) or SHA_RE.fullmatch(head_sha) is None:
        raise ValueError("push after must be a full commit SHA")
    if head_sha == "0" * 40:
        raise ValueError("push after must not be the null SHA")

    return {
        "run_ci": "true",
        "reason": "ciflow/riscv64 tag",
        "pr_number": match.group(1),
        "head_sha": head_sha.lower(),
    }


def write_outputs(path: Path, outputs: dict[str, str]) -> None:
    with path.open("a", encoding="utf-8") as output_file:
        for name, value in outputs.items():
            if "\n" in value or "\r" in value:
                raise ValueError("workflow outputs must be single-line values")
            output_file.write(f"{name}={value}\n")


def main() -> int:
    if len(sys.argv) not in (2, 3, 4):
        print(
            f"usage: {sys.argv[0]} EVENT_JSON [GITHUB_OUTPUT] [DISPATCH_ACTION]",
            file=sys.stderr,
        )
        return 2
    try:
        with Path(sys.argv[1]).open(encoding="utf-8") as event_file:
            outputs = validate(
                json.load(event_file), sys.argv[3] if len(sys.argv) == 4 else None
            )
        if len(sys.argv) == 3:
            write_outputs(Path(sys.argv[2]), outputs)
        else:
            print(json.dumps(outputs, sort_keys=True))
    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(f"ERROR: invalid CRCR event: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
