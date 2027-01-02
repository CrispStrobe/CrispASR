"""Synthetic ballots test validation only. They are never submitted as listener evidence."""
import unittest

from score_listening import audit, CASES


def fixture(code="example", convention="attic"):
    cases = {}
    votes = []
    for i, (kind, key) in enumerate(sorted(CASES), 1):
        roles = ["headroom", "reader"] + ([] if kind == "phrases" else ["human"])
        if i % 2:
            roles.reverse()
        cases[str(i)] = dict(profile=kind, id=key, order=roles)
        votes.append([dict(heard=True, clarity=5 if r == "reader" else 3, fit=4, issue="none") for r in roles])
    packet = "a" * 64
    return (dict(packet=packet, cases=cases),
            dict(packet=packet, code=code, votes=votes, tradition=convention, training=["phrases"]))


class ListeningTests(unittest.TestCase):
    def test_no_reviews_is_blocked(self):
        key, _ = fixture()
        result = audit(key, [])
        self.assertEqual(result["release"], "blocked")
        self.assertEqual(result["submitted_reviews"], 0)
        self.assertEqual(result["groups"], [])

    def test_order_and_tradition_are_respected(self):
        key, first = fixture()
        _, other = fixture("second", "koine")
        result = audit(key, [first, other])
        self.assertEqual(result["release"], "blocked")
        groups = {(g["profile"], g["role"]): g for g in result["groups"]}
        for kind in ("phrases/attic", "phrases/koine"):
            row = groups[(kind, "reader")]
            self.assertEqual((row["clips"], row["clarity_median"], row["assessed_fit"]), (8, 5, 8))
        self.assertIsNone(groups[("attic", "human")]["fit_median"])
        self.assertEqual(groups[("modern", "human")]["clips"], 8)

    def test_duplicate_and_invalid_submissions(self):
        key, form = fixture()
        with self.assertRaises(ValueError):
            audit(key, [form, form])
        for bad in (dict(packet="b" * 64), dict(votes=[]), dict(tradition="unsure")):
            with self.assertRaises(ValueError):
                audit(key, [dict(form, **bad)])
        for field, value in (("clarity", True), ("fit", 0), ("heard", False), ("issue", "unknown")):
            key, form = fixture()
            form["votes"][0][0][field] = value
            with self.assertRaises(ValueError):
                audit(key, [form])

    def test_missing_control(self):
        key, form = fixture()
        key["cases"]["1"]["order"].remove("human")
        with self.assertRaises(ValueError):
            audit(key, [form])
