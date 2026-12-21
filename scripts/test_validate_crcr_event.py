#!/usr/bin/env python3

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from validate_crcr_event import main, validate


SHA = "a" * 40


def event(event_type="push", **payload_overrides):
    payload = {
        "repository": {"full_name": "pytorch/pytorch"},
        "ref": "refs/tags/ciflow/riscv64/193334",
        "after": SHA,
        "deleted": False,
    }
    payload.update(payload_overrides)
    return {
        "client_payload": {
            "event_type": event_type,
            "delivery_id": "delivery-1",
            "payload": payload,
        }
    }


class ValidateCrcrEventTest(unittest.TestCase):
    def test_cli_writes_outputs_when_dispatch_action_is_provided(self):
        with tempfile.TemporaryDirectory() as directory:
            event_path = Path(directory) / "event.json"
            output_path = Path(directory) / "output"
            event_path.write_text(json.dumps(event()), encoding="utf-8")
            with patch.object(
                sys,
                "argv",
                ["validate_crcr_event.py", str(event_path), str(output_path), "push"],
            ):
                self.assertEqual(main(), 0)
            self.assertEqual(
                output_path.read_text(encoding="utf-8").splitlines(),
                [
                    "run_ci=true",
                    "reason=ciflow/riscv64 tag",
                    "pr_number=193334",
                    f"head_sha={SHA}",
                ],
            )

    def test_valid_riscv64_tag(self):
        self.assertEqual(
            validate(event()),
            {
                "run_ci": "true",
                "reason": "ciflow/riscv64 tag",
                "pr_number": "193334",
                "head_sha": SHA,
            },
        )

    def test_unrelated_push_is_ignored(self):
        result = validate(event(ref="refs/tags/ciflow/cuda/193334"))
        self.assertEqual(result["run_ci"], "false")

    def test_deleted_push_is_ignored(self):
        result = validate(event(deleted=True, after="0" * 40))
        self.assertEqual(result["run_ci"], "false")

    def test_non_push_event_types_are_rejected(self):
        for event_type in ("pull_request", "release", "", None, 42):
            with self.subTest(event_type=event_type), self.assertRaisesRegex(
                ValueError, "event_type must be push"
            ):
                validate(event(event_type))

    def test_dispatch_action_must_match_event_type(self):
        with self.assertRaisesRegex(ValueError, "action"):
            validate(event(), "pull_request")
        self.assertEqual(validate(event(), "push")["run_ci"], "true")

    def test_wrong_repository_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "repository"):
            validate(event(repository={"full_name": "example/pytorch"}))

    def test_missing_delivery_id_is_rejected(self):
        value = event()
        del value["client_payload"]["delivery_id"]
        with self.assertRaisesRegex(ValueError, "delivery_id"):
            validate(value)

    def test_invalid_delivery_ids_are_rejected(self):
        for delivery_id in ("", "   ", 42, "x" * 201):
            value = event()
            value["client_payload"]["delivery_id"] = delivery_id
            with self.subTest(delivery_id=delivery_id), self.assertRaisesRegex(
                ValueError, "delivery_id"
            ):
                validate(value)

    def test_invalid_deleted_type_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "boolean"):
            validate(event(deleted="false"))

    def test_invalid_sha_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "full commit SHA"):
            validate(event(after="not-a-sha"))

    def test_null_sha_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "null SHA"):
            validate(event(after="0" * 40))

    def test_malformed_riscv64_tags_are_rejected(self):
        for ref in (
            "refs/tags/ciflow/riscv64/",
            "refs/tags/ciflow/riscv64/0",
            "refs/tags/ciflow/riscv64/01",
            "refs/tags/ciflow/riscv64/-1",
            "refs/tags/ciflow/riscv64/193334/extra",
            "refs/tags/ciflow/riscv64/$(id)",
            "refs/tags/ciflow/riscv64/193334\nrun_ci=true",
            "refs/tags/ciflow/riscv64/`id`",
        ):
            with self.subTest(ref=ref), self.assertRaisesRegex(ValueError, "malformed"):
                validate(event(ref=ref))


if __name__ == "__main__":
    unittest.main()
