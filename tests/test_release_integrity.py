"""Release integrity check: syntax validation, configuration schema, and cleanliness audit."""

from __future__ import annotations

import json
from pathlib import Path
import re
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[1]

DISALLOWED_PATTERNS = {
    "hardcoded_user_path": re.compile(r"(/Users/[A-Za-z0-9_.-]+|/home/[A-Za-z0-9_.-]+|/opt/[A-Za-z0-9_.-]+)"),
    "email_address": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "non_doc_private_ipv4": re.compile(r"\b(192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.\d+\.\d+)\b"),
}


class ReleaseIntegrityTest(unittest.TestCase):
    def test_all_python_json_toml_files_parse(self) -> None:
        py_count = 0
        for path in sorted(ROOT.rglob("*")):
            if ".git" in path.parts or "__pycache__" in path.parts or not path.is_file():
                continue
            if path.suffix == ".py":
                compile(path.read_bytes(), str(path.relative_to(ROOT)), "exec")
                py_count += 1
            elif path.suffix == ".json":
                json.loads(path.read_text())
            elif path.suffix == ".toml":
                tomllib.loads(path.read_text())
        self.assertGreater(py_count, 20)

    def test_libero_tasks_config_valid(self) -> None:
        cfg = json.loads((ROOT / "simulation/configs/libero_tasks.json").read_text())
        self.assertGreater(cfg["horizon_steps"], 0)
        self.assertGreater(cfg["control_hz"], 0)
        self.assertGreater(len(cfg["tasks"]), 0)
        for task in cfg["tasks"]:
            self.assertIn("id", task)
            self.assertIn("suite", task)
            self.assertIn("task_index", task)
            self.assertGreater(task["test_starts"], 0)

    def test_no_hardcoded_local_paths_emails_or_private_ips(self) -> None:
        this_file = Path(__file__).resolve()
        violations: list[str] = []
        for path in sorted(ROOT.rglob("*")):
            if ".git" in path.parts or "__pycache__" in path.parts or not path.is_file():
                continue
            if path.resolve() == this_file:
                continue
            if path.suffix not in {".py", ".json", ".toml", ".md", ".csv", ".txt", ".yaml", ".yml", ""}:
                continue
            text = path.read_text(errors="ignore")
            rel = str(path.relative_to(ROOT))
            for label, pattern in DISALLOWED_PATTERNS.items():
                match = pattern.search(text)
                if match:
                    violations.append(f"{rel}: matched {label} ({match.group(0)!r})")
        self.assertEqual(violations, [], msg="\n".join(violations))


if __name__ == "__main__":
    unittest.main()
