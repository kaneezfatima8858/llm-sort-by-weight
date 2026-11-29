"""Tests for sort_by_weight.py. They do not need Ollama.

Unit tests replace the LLM call with a fixed reply; the integration tests talk
to a small fake Ollama server over real HTTP (see fake_ollama.py).

Run with:  python3 -m unittest -v
"""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

import sort_by_weight as app
from fake_ollama import FakeOllama

CORRECT = json.dumps({"objects": ["paperclip", "pencil", "book"]})


def run_main(argv):
    """Run the program and return (exit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = app.main(argv)
    return code, out.getvalue(), err.getvalue()


class PromptAndSchemaTests(unittest.TestCase):
    def test_prompt_matches_the_exercise(self):
        prompt = app.build_prompt(app.DEFAULT_OBJECTS)
        self.assertTrue(prompt.startswith(
            "Please sort the following objects by weight from lightest to heaviest: "
            "pencil, book, paperclip"))
        self.assertIn("Respond only with a JSON document", prompt)

    def test_prompt_does_not_reveal_the_answer(self):
        # The format example must not list the objects in the correct order.
        self.assertNotIn('"paperclip", "pencil", "book"', app.build_prompt(app.DEFAULT_OBJECTS))

    def test_schema_allows_only_the_given_objects(self):
        items = app.build_schema(["a", "b", "c"])["properties"]["objects"]
        self.assertEqual(items["items"]["enum"], ["a", "b", "c"])
        self.assertEqual((items["minItems"], items["maxItems"]), (3, 3))


class ParseObjectsTests(unittest.TestCase):
    def test_valid_reply(self):
        self.assertEqual(app.parse_objects(CORRECT, app.DEFAULT_OBJECTS), ["paperclip", "pencil", "book"])

    def test_case_and_spaces_are_normalised(self):
        reply = json.dumps({"objects": [" Paperclip", "PENCIL ", "Book"]})
        self.assertEqual(app.parse_objects(reply, app.DEFAULT_OBJECTS), ["paperclip", "pencil", "book"])

    def test_original_spelling_is_kept(self):
        reply = json.dumps({"objects": ["aa battery", "car"]})
        self.assertEqual(app.parse_objects(reply, ["car", "AA battery"]), ["AA battery", "car"])

    def test_invalid_replies_are_rejected(self):
        bad_replies = [
            "The order is paperclip, pencil, book.",                 # not JSON
            json.dumps(["paperclip", "pencil", "book"]),              # no "objects" key
            json.dumps({"items": ["paperclip", "pencil", "book"]}),   # wrong key
            json.dumps({"objects": ["paperclip", "book"]}),           # missing an object
            json.dumps({"objects": ["paperclip", "pencil", "car"]}),  # unknown object
            json.dumps({"objects": ["paperclip", "paperclip", "book"]}),  # duplicate
        ]
        for reply in bad_replies:
            with self.subTest(reply=reply), self.assertRaises(app.InvalidReply):
                app.parse_objects(reply, app.DEFAULT_OBJECTS)


class MainTests(unittest.TestCase):
    def test_prints_one_object_per_line(self):
        with mock.patch.object(app, "ask_llm", return_value=CORRECT):
            code, out, _ = run_main([])
        self.assertEqual(code, 0)
        self.assertEqual(out, "paperclip\npencil\nbook\n")

    def test_retries_after_an_invalid_reply(self):
        with mock.patch.object(app, "ask_llm", side_effect=["not json", CORRECT]):
            code, out, err = run_main([])
        self.assertEqual(code, 0)
        self.assertEqual(out, "paperclip\npencil\nbook\n")
        self.assertIn("Attempt 1: invalid reply", err)

    def test_gives_up_after_all_retries_fail(self):
        with mock.patch.object(app, "ask_llm", return_value="not json") as fake:
            code, out, err = run_main(["--retries", "2"])
        self.assertEqual(code, 1)
        self.assertEqual(fake.call_count, 2)
        self.assertEqual(out, "")
        self.assertIn("no valid reply after 2 attempts", err)

    def test_custom_objects(self):
        reply = json.dumps({"objects": ["feather", "brick"]})
        with mock.patch.object(app, "ask_llm", return_value=reply):
            code, out, _ = run_main(["--objects", "brick, feather"])
        self.assertEqual((code, out), (0, "feather\nbrick\n"))

    def test_rejects_bad_object_lists(self):
        for value in ["brick", "brick, Brick"]:
            with self.subTest(value=value), self.assertRaises(SystemExit):
                with redirect_stderr(io.StringIO()):
                    app.main(["--objects", value])

    def test_normalise_host(self):
        self.assertEqual(app.normalise_host("localhost:11434"), "http://localhost:11434")
        self.assertEqual(app.normalise_host("http://localhost:11434/"), "http://localhost:11434")


class FakeServerTests(unittest.TestCase):
    """End-to-end over HTTP, against the fake Ollama server."""

    def test_end_to_end(self):
        with FakeOllama() as server:
            code, out, _ = run_main(["--host", server.url])
            request = server.requests[-1]
        self.assertEqual(code, 0)
        self.assertEqual(out, "paperclip\npencil\nbook\n")
        self.assertFalse(request["stream"])
        self.assertEqual(request["options"]["temperature"], 0.0)
        self.assertIn("format", request)

    def test_show_raw_goes_to_stderr(self):
        with FakeOllama() as server:
            code, out, err = run_main(["--host", server.url, "--show-raw"])
        self.assertEqual(out, "paperclip\npencil\nbook\n")
        self.assertIn('Raw reply (attempt 1): {"objects"', err)

    def test_no_schema_option(self):
        with FakeOllama() as server:
            code, out, _ = run_main(["--host", server.url, "--no-schema"])
            request = server.requests[-1]
        self.assertEqual(out, "paperclip\npencil\nbook\n")
        self.assertNotIn("format", request)

    def test_missing_model_gives_a_hint(self):
        with FakeOllama() as server:
            code, _, err = run_main(["--host", server.url, "--model", "missing"])
        self.assertEqual(code, 1)
        self.assertIn("ollama pull missing", err)

    def test_non_json_reply_is_retried_then_fails(self):
        with FakeOllama() as server:
            code, _, err = run_main(["--host", server.url, "--model", "chatty"])
            calls = len(server.requests)
        self.assertEqual((code, calls), (1, 3))
        self.assertIn("not valid JSON", err)

    def test_server_not_running(self):
        code, _, err = run_main(["--host", "http://127.0.0.1:9"])
        self.assertEqual(code, 1)
        self.assertIn("make sure Ollama is installed and running", err)


if __name__ == "__main__":
    unittest.main()
