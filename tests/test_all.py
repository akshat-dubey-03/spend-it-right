"""Run with: python -m unittest discover tests"""
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fixture import trending_rows  # noqa: E402
from spendit import copilot, data, evaluate, features, llm, planner, server  # noqa: E402
from spendit.catalog import build_catalog  # noqa: E402

GOAL = "We are launching a sunscreen for college students and we have ₹10 lakh"


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        path = os.path.join(cls.tmp.name, "rows.csv")
        trending_rows().to_csv(path, index=False)
        cls.posts, _ = data.load(path)
        cls.table = features.build(cls.posts)
        cls.report, cls.model, cls.as_of = evaluate.run(cls.posts, cls.table)
        cls.catalog = build_catalog(cls.posts, cls.model, cls.as_of)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def ask(self, state, text):
        return copilot.handle(self.catalog, state, text)


class DataTests(Base):
    def test_creator_names_are_replaced(self):
        self.assertTrue(self.posts["creator"].str.fullmatch(r"C\d{3}").all())
        self.assertNotIn("Invented channel", json.dumps(self.catalog))

    def test_future_posts_do_not_change_features(self):
        creator = self.table["creator"].iloc[0]
        row = self.table[self.table["creator"] == creator].iloc[0]
        extra = self.posts[self.posts["creator"] == creator].iloc[[-1]].copy()
        extra["post_id"], extra["views"] = "future", 10**9
        extra["published_at"] = extra["published_at"] + pd.Timedelta(days=400)
        extra["known_at"] = extra["known_at"] + pd.Timedelta(days=400)
        again = features.build(pd.concat([self.posts, extra], ignore_index=True))
        same = again[(again["creator"] == creator) & (again["published_at"] == row["published_at"])].iloc[0]
        for name in features.FEATURES + ["y", "baseline_recent_mean"]:
            if name != "category_code":
                self.assertAlmostEqual(float(same[name]), float(row[name]), msg=name)

    def test_training_rows_were_known_before_the_next_period(self):
        train, calibration, test, t1, t2 = evaluate.time_split(self.table)
        self.assertLess(train["known_at"].max(), t1)
        self.assertLess(calibration["known_at"].max(), t2)
        self.assertGreaterEqual(test["published_at"].min(), t2)

    def test_range_is_ordered(self):
        low, mid, high = self.model.predict(self.table)
        self.assertTrue((low <= mid).all() and (mid <= high).all())


class UnderstandingTests(unittest.TestCase):
    def test_money(self):
        cases = {"we have ₹10 lakh": 1_000_000, "cut to ₹6,00,000": 600_000, "budget 2.5 lakhs": 250_000,
                 "rs. 50k only": 50_000, "1 crore": 10_000_000, "why not C012?": None, "2 posts": None}
        for text, value in cases.items():
            self.assertEqual(copilot.parse_money(text), value, text)

    def test_intents(self):
        self.assertEqual(copilot.intent("Why not C012?", True), "why_not")
        self.assertEqual(copilot.intent("Cut the budget to ₹6,00,000", True), "budget")
        self.assertEqual(copilot.intent("Drop C004", True), "exclude")
        self.assertEqual(copilot.intent("include C004", True), "include")
        self.assertEqual(copilot.intent("play it safer", True), "safe")
        self.assertEqual(copilot.intent("Approve this plan", True), "approve")

    def test_reworded_text_with_a_new_number_is_rejected(self):
        real_chat, real_available = llm.chat, llm.available
        try:
            llm.available = lambda: True
            llm.chat = lambda *a, **k: "Spend 500 and expect 999999 views."
            self.assertEqual(llm.reword("Spend 500."), "Spend 500.")
            llm.chat = lambda *a, **k: "You would spend 500."
            self.assertEqual(llm.reword("Spend 500."), "You would spend 500.")
        finally:
            llm.chat, llm.available = real_chat, real_available


class FollowUpTests(Base):
    def test_model_reading_is_checked_against_the_managers_words(self):
        state = self.ask({}, GOAL)["state"]
        real = llm.follow_up
        try:
            llm.follow_up = lambda text: "safe"
            self.assertEqual(self.ask(state, "I am nervous about this")["state"]["brief"]["mode"], "safe")
            llm.follow_up = lambda text: "budget"  # no amount was typed
            self.assertEqual(self.ask(state, "money is tight")["state"]["brief"]["budget"], 1_000_000)
        finally:
            llm.follow_up = real
        self.assertNotIn("approve", llm.FOLLOW_UPS)


class PlanTests(Base):
    def test_budget_and_caps(self):
        plan = self.ask({}, GOAL)["plan"]
        self.assertTrue(plan["lines"])
        self.assertLessEqual(plan["spend"], 1_000_000)
        self.assertLessEqual(len(plan["lines"]), planner.MAX_CREATORS)
        for line in plan["lines"]:
            self.assertLessEqual(line["spend"], planner.CAP_SHARE * 1_000_000)
            self.assertNotEqual(line["category"], "News & Politics")

    def test_cut_budget(self):
        first = self.ask({}, GOAL)
        second = self.ask(first["state"], "Cut the budget to ₹6,00,000")
        self.assertEqual(second["plan"]["budget"], 600_000)
        self.assertLessEqual(second["plan"]["spend"], 600_000)
        self.assertTrue(second["changes"])

    def test_drop_and_why_not(self):
        first = self.ask({}, GOAL)
        cid = first["plan"]["lines"][0]["id"]
        second = self.ask(first["state"], f"Drop {cid}")
        self.assertNotIn(cid, [l["id"] for l in second["plan"]["lines"]])
        self.assertIn("left out", self.ask(second["state"], f"Why not {cid}?")["reply"])

    def test_plan_follows_the_predictions(self):
        brief = self.ask({}, GOAL)["state"]["brief"]
        before = planner.make_plan(self.catalog, brief)
        changed = json.loads(json.dumps(self.catalog))
        top = before["lines"][0]["id"]
        for c in changed["creators"]:
            if c["id"] == top:
                c["predictions"] = {k: {**v, "low": 1, "mid": 1, "high": 1} for k, v in c["predictions"].items()}
        self.assertNotIn(top, [l["id"] for l in planner.make_plan(changed, brief)["lines"]])

    def test_flagged_creator_gets_only_a_test_spend(self):
        changed = json.loads(json.dumps(self.catalog))
        for c in changed["creators"]:
            c["flags"] = ["invented flag"]
        plan = planner.make_plan(changed, {"budget": 1_000_000, "categories": [], "mode": "balanced"})
        self.assertLessEqual(plan["spend"], 2 * planner.TEST_SHARE * 1_000_000)
        for line in plan["lines"]:
            self.assertEqual(line["posts"], 1)

    def test_missing_budget_is_asked_for(self):
        first = self.ask({}, "We are launching a sunscreen for college students")
        self.assertIsNone(first["plan"])
        self.assertIsNotNone(self.ask(first["state"], "₹5 lakh")["plan"])


class ServerTests(Base):
    def test_round_trip_and_bad_input(self):
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(self.catalog))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{httpd.server_port}"

        def post(path, body):
            request = urllib.request.Request(url + path, data=body, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request) as response:
                    return response.status, json.load(response)
            except urllib.error.HTTPError as error:
                return error.code, json.load(error)

        try:
            status, reply = post("/api/message", json.dumps({"state": {}, "text": GOAL}).encode())
            self.assertEqual(status, 200)
            self.assertTrue(reply["plan"]["lines"])
            status, check = post("/api/reality", json.dumps({"state": reply["state"]}).encode())
            self.assertEqual(status, 200)
            self.assertEqual(len(check["rows"]), len(reply["plan"]["lines"]))
            self.assertEqual(post("/api/message", b"not json")[0], 400)
            self.assertEqual(post("/api/message", b"[1,2]")[0], 400)
            with self.assertRaises(urllib.error.HTTPError):
                urllib.request.urlopen(url + "/../README.md")
        finally:
            httpd.shutdown()
            httpd.server_close()


class LanguageModelAdapterTests(unittest.TestCase):
    """Talks to a stand-in server on this machine, not to a real model."""

    def test_request_and_reply_format(self):
        seen = {}

        class Stub(BaseHTTPRequestHandler):
            def do_POST(self):
                seen["path"] = self.path
                seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                reply = {"choices": [{"message": {"content": '{"categories": ["Comedy", "Made up"], "avoid": []}'}}]}
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(reply).encode())

            def log_message(self, *args):
                pass

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        env = {"LLM_BASE_URL": f"http://127.0.0.1:{httpd.server_port}/v1", "LLM_API_KEY": "test", "LLM_MODEL": "stub",
               "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            self.assertEqual(llm.understand("a goal", ["Comedy"]), {"categories": ["Comedy"], "avoid": []})
            self.assertEqual(seen["path"], "/v1/chat/completions")
            self.assertEqual(seen["body"]["model"], "stub")
        finally:
            for key, value in old.items():
                os.environ.pop(key, None) if value is None else os.environ.__setitem__(key, value)
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
