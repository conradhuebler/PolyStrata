"""Run with PYTHONPATH=terminal:terminal/tools and requests installed."""

import unittest
from unittest.mock import Mock

import requests
from serve.decision import Choice

from ax_planner import AXPlanner, Screen, Target, resolve


def reply(options, choice="t1", score=0.96):
    probabilities = {k: (1 - score) / (len(options) - 1) for k in options}
    probabilities[choice] = score
    return {
        "model": "local",
        "usage": {"completion_tokens": 0},
        "answers": {"next": {"choice": choice, "confidence": score, "probabilities": probabilities}},
    }


class TestAX(unittest.TestCase):
    def setUp(self):
        self.targets = (
            Target("ax-57", "button", "Chat", 20, 20),
            Target("ax-19", "field", "Find", 80, 90),
        )
        self.screen = Screen("app/42/3", "test", self.targets)
        self.http = Mock()
        self.client = AXPlanner("http://127.0.0.1:18427/v1", "local", None, self.http)
        self.response = self.http.post.return_value
        self.response.status_code = 200
        self.data = reply(self.screen.options())
        self.response.json.return_value = self.data
        self.version = self.screen.version

    def pick(self):
        return self.client.select(self.screen, "find", lambda: self.version)

    def test_wire_contract_and_remapping(self):
        data = self.screen.request("local", "find", raw=True)
        query = Choice(data)
        self.assertEqual(list(query.labels), list("ABCD"))
        self.assertEqual(query.field, "goal")
        self.assertEqual(data["state"], {"app": "test", "goal": "find"})
        self.assertEqual(query.names[1], "t1")
        self.assertIn("Find", self.screen.options()["t1"])
        self.assertNotIn("ax-19", str(data))
        self.assertEqual(self.pick().uid, "ax-19")
        kwargs = self.http.post.call_args.kwargs
        self.assertFalse(kwargs["allow_redirects"])
        self.assertFalse(self.http.trust_env)
        self.assertTrue(self.http.post.call_args.args[0].endswith("/v1/classifier"))

    def test_prefill(self):
        self.response.json.return_value = {"model": "local", "prepared": True}
        self.assertTrue(self.client.prepare(self.screen))
        before = self.http.post.call_args.kwargs["json"]
        after = self.screen.request("local", "find")
        self.assertTrue(Choice(before).prepare)
        self.assertEqual(before["questions"], after["questions"])
        self.assertEqual(before["state"], dict(after["state"], goal=""))

    def test_version_changes_before_or_during_score(self):
        self.version = "another"
        self.assertEqual(self.pick().kind, "stale")
        self.http.post.assert_not_called()
        get_version = Mock(side_effect=[self.screen.version, "app/42/4"])
        self.assertEqual(self.client.select(self.screen, "find", get_version).kind, "stale")

    def test_fail_closed(self):
        for data in [
            None,
            {},
            dict(self.data, model="other"),
            dict(self.data, usage={"completion_tokens": 1}),
            reply(self.screen.options(), "t1", 0.70),
            reply(self.screen.options(), "t2", 1),
            reply(self.screen.options(), "t1", float("nan")),
        ]:
            self.response.json.return_value = data
            self.assertEqual(self.pick().kind, "plan")
        self.response.status_code = 503
        self.assertEqual(self.pick().kind, "plan")
        self.http.post.side_effect = requests.Timeout()
        self.assertIsNone(self.pick().uid)
        self.assertFalse(self.client.prepare(self.screen))

    def test_reserved_actions_and_malformed_distribution(self):
        for label in ("wait", "plan"):
            self.response.json.return_value = reply(self.screen.options(), label)
            self.assertEqual(self.pick().kind, label)
            self.assertIsNone(self.pick().uid)
        self.data["answers"]["next"]["probabilities"]["wait"] = 0.99
        self.assertIsNone(resolve(self.screen, self.version, "local", self.data).uid)

    def test_candidate_limits(self):
        targets = tuple(Target(str(i), "button", "ok", i, i) for i in range(15))
        q = Choice(Screen("x", "app", targets[:14]).request("local", "go"))
        self.assertEqual(len(q.names), 16)
        for bad in [(), targets, (targets[0], targets[0]), (Target("a", "b", "c", -1, 1),)]:
            with self.assertRaises(ValueError):
                Screen("x", "app", bad)

    def test_duplicate_descriptions_are_not_actionable(self):
        same = Screen("v", "app", (self.targets[1], Target("ax-20", "field", "Find", 2, 3)))
        result = resolve(same, "v", "local", reply(same.options(), score=1))
        self.assertEqual(result.kind, "plan")
        self.assertIsNone(result.uid)

    def test_change_goal_preserves_prefix_and_target_reorder_changes_it(self):
        x = self.screen.request("local", "Search")
        y = self.screen.request("local", "Search mail")
        swapped = Screen("v", "test", self.targets[::-1]).request("local", "Search")
        self.assertEqual(x["questions"], y["questions"])
        self.assertNotEqual(x["questions"], swapped["questions"])

    def test_local_result_consumes_version_and_score(self):
        self.response.json.return_value = reply(self.screen.options(), "t0", score=0.5)
        self.assertIsNone(self.pick().uid)
        self.response.json.return_value = reply(self.screen.options(), "t0", score=0.97)
        pick = self.pick()
        self.assertEqual(pick.uid, "ax-57")
        self.assertEqual(pick.version, self.screen.version)

    def test_loopback_only(self):
        for url in ("http://192.0.2.1", "http://name@localhost", "http://localhost/?a=1"):
            with self.assertRaises(ValueError):
                AXPlanner(url, "local", None)


if __name__ == "__main__":
    unittest.main()
