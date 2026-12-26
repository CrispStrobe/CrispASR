"""Workflows that run on PRs and on main stop their PR run when the PR closes (docs/contributing.md)."""
import unittest
from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github/workflows"
NEVER_ON_PRS = "github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'"


def problems(workflow: dict) -> list[str]:
    on = workflow.get(True)  # YAML 1.1 reads the key `on` as a boolean
    if not isinstance(on, dict) or "pull_request" not in on or "main" not in ((on.get("push") or {}).get("branches") or []):
        return []
    found = []
    if "closed" not in ((on["pull_request"] or {}).get("types") or []):
        found.append("pull_request.types lacks closed")
    group = str((workflow.get("concurrency") or {}).get("group", ""))
    if "github.event.pull_request.number || github.ref" not in group:
        found.append("concurrency.group must start from the PR number: github.ref of a merged PR is main")
    for name, job in workflow["jobs"].items():
        condition = str(job.get("if", ""))
        if "github.event.action != 'closed'" not in condition and condition != NEVER_ON_PRS:
            found.append(f"job {name} would run when the PR closes")
    return found


class WorkflowTriggers(unittest.TestCase):
    def test_closed_prs_stop(self):
        checked = 0
        for path in sorted(WORKFLOWS.glob("*.yml")):
            workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
            with self.subTest(path.name):
                self.assertEqual(problems(workflow), [])
            checked += 1
        self.assertGreater(checked, 20)

    def test_new_tests_start_only_general_ci(self):
        # Every new test edits tests/CMakeLists.txt. A workflow for one target keeps that
        # target in a .cmake file of its own and names that file instead.
        for path in sorted(WORKFLOWS.glob("*.yml")):
            on = yaml.safe_load(path.read_text(encoding="utf-8")).get(True)
            for event in ("push", "pull_request"):
                paths = ((on.get(event) or {}).get("paths") or []) if isinstance(on, dict) else []
                with self.subTest(path.name, event=event):
                    self.assertNotIn("tests/CMakeLists.txt", paths)

    def test_finds_problems(self):
        on = {"push": {"branches": ["main"]}, "pull_request": {"types": ["opened"]}}
        bad = {True: on, "concurrency": {"group": "x-${{ github.ref }}"}, "jobs": {"a": {}}}
        self.assertEqual(len(problems(bad)), 3)
        self.assertEqual(problems({True: {"pull_request": None}, "jobs": {"a": {}}}), [])


if __name__ == "__main__":
    unittest.main()
