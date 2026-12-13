"""CPU checks for validation-only pairing admission and snapshot inventory."""
import ast
from dataclasses import dataclass, fields, is_dataclass
import json
from pathlib import Path
import tempfile
from typing import Any
import unittest


def load_helpers():
    source = Path(__file__).with_name("paired_worker.py")
    tree = ast.parse(source.read_text(), filename=str(source))
    names = {"read_control", "select_step", "iter_named_tensors", "storage_groups", "iter_metadata_tensors"}
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    scope = {"Path": Path, "Any": Any, "json": json, "CONTROL": Path("unused"),
             "fields": fields, "is_dataclass": is_dataclass}
    exec(compile(tree, str(source), "exec"), scope)
    return scope


HELPERS = load_helpers()


class Storage:
    def __init__(self, pointer, size):
        self.pointer, self.size = pointer, size

    def data_ptr(self):
        return self.pointer

    def nbytes(self):
        return self.size


class Tensor:
    device = "npu:0"

    def __init__(self, storage):
        self.storage = storage

    def untyped_storage(self):
        return self.storage


class AdmissionTests(unittest.TestCase):
    def info(self):
        return {"batch": 4, "lengths": [1025, 1025, 1024, 1024],
                "has_prefill": True, "domain": "generic_1m", "dummy": False, "profile": False}

    def test_control_must_explicitly_arm_pair(self):
        select = HELPERS["select_step"]
        self.assertFalse(select({}, self.info()))
        self.assertFalse(select({"mode": "disabled"}, self.info()))
        self.assertTrue(select({"mode": "pair", "batch": 4}, self.info()))

    def test_prompt_tail_selector_matches_actual_live_lengths(self):
        control = {"mode": "pair", "batch": 4, "seq_len": 1024, "has_prefill": True}
        select = HELPERS["select_step"]
        self.assertTrue(select(control, self.info()))
        self.assertFalse(select(dict(control, seq_len=1023), self.info()))
        self.assertFalse(select(dict(control, has_prefill=False), self.info()))
        self.assertFalse(select(dict(control, batch=8), self.info()))

    def test_dummy_profile_unknown_or_wrong_domain_do_not_pair(self):
        select = HELPERS["select_step"]
        control = {"mode": "pair"}
        self.assertFalse(select(control, dict(self.info(), dummy=True)))
        self.assertFalse(select(control, dict(self.info(), profile=True)))
        self.assertFalse(select(control, dict(self.info(), lengths=[0, 1, 1, 1])))
        self.assertFalse(select(dict(control, domain="short_32k"), self.info()))

    def test_read_missing_disabled_and_invalid_modes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "control.json")
            self.assertEqual(HELPERS["read_control"](path), {"mode": "disabled"})
            path.write_text('{"mode":"pair","batch":4}')
            self.assertEqual(HELPERS["read_control"](path)["batch"], 4)
            path.write_text('{"mode":"benchmark"}')
            with self.assertRaisesRegex(ValueError, "mode"):
                HELPERS["read_control"](path)


class SnapshotInventoryTests(unittest.TestCase):
    def test_offset_views_share_one_complete_backing_snapshot(self):
        backing = Storage(100, 4096)
        groups = HELPERS["storage_groups"]([
            ("key", Tensor(backing)), ("value-offset-view", Tensor(backing)),
            ("state", Tensor(Storage(200, 1024))),
        ])
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]["bytes"], 4096)
        self.assertEqual(groups[0]["names"], ["key", "value-offset-view"])
        self.assertEqual(sum(group["bytes"] for group in groups), 5120)

    def test_metadata_includes_dynamic_fields_but_not_arbitrary_owners(self):
        @dataclass
        class Metadata:
            lengths: Any
            owner: Any

        class Owner:
            pass

        owner = Owner()
        owner.weight = Tensor(Storage(800, 1000000))
        metadata = Metadata(Tensor(Storage(100, 16)), owner)
        metadata.extra = {"schedule": Tensor(Storage(200, 4096))}
        found = list(HELPERS["iter_metadata_tensors"]({"layer": metadata}, "metadata", Tensor))
        self.assertEqual([name for name, _ in found], ["metadata.layer.lengths", "metadata.layer.extra.schedule"])


if __name__ == "__main__":
    unittest.main()
