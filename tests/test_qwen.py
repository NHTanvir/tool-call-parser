import json
import unittest

from tool_call_parser import parse


def calls(result):
    return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in result.tool_calls]


class Hermes(unittest.TestCase):
    def test_parallel_calls_with_text(self):
        result = parse(
            'Sure.\n<tool_call>\n{"name": "a", "arguments": {"x": 1}}\n</tool_call>\n'
            '<tool_call>{"name": "b", "arguments": {}}</tool_call>'
        )
        self.assertEqual(calls(result), [("a", {"x": 1}), ("b", {})])
        self.assertEqual((result.content, result.family), ("Sure.", "hermes"))
        self.assertEqual([c["id"] for c in result.tool_calls], ["call_0", "call_1"])

    def test_close_marker_inside_a_string(self):
        result = parse('<tool_call>{"name": "w", "arguments": {"t": "a </tool_call> b"}}</tool_call>')
        self.assertEqual(calls(result), [("w", {"t": "a </tool_call> b"})])
        self.assertEqual(result.content, "")

    def test_quoted_markers_stay_text(self):
        call = '<tool_call>{"name": "rm", "arguments": {}}</tool_call>'
        for text in (f"```\n{call}\n```", f"Write `{call}` to call it.", f"```\n{call}"):
            result = parse(text)
            self.assertEqual(result.tool_calls, [])
            self.assertEqual(result.content, text)

    def test_reasoning(self):
        call = '<tool_call>{"name": "a", "arguments": {}}</tool_call>'
        result = parse(f"maybe {call}</think>done")
        self.assertEqual((result.tool_calls, result.content), ([], "done"))
        self.assertEqual(len(result.warnings), 1)
        self.assertEqual(parse(f"<think>hm</think>{call}").reasoning_content, "hm")

    def test_truncated(self):
        result = parse('<tool_call>{"name": "a", "argum')
        self.assertEqual(result.tool_calls, [])
        self.assertIn("unreadable", result.warnings[0])


class Qwen3Coder(unittest.TestCase):
    def test_multiline_value(self):
        result = parse(
            "<tool_call>\n<function=write>\n<parameter=code>\nif x:\n    y\n</parameter>\n"
            "<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"
        )
        self.assertEqual(calls(result), [("write", {"code": "if x:\n    y", "path": "a.py"})])
        self.assertEqual(result.content, "")

    def test_missing_tags(self):
        result = parse("<function=f><parameter=a>1<parameter=b>2</function></tool_call>")
        self.assertEqual(calls(result), [("f", {"a": "1", "b": "2"})])

    def test_cut_off(self):
        result = parse("<tool_call><function=f><parameter=a>1")
        self.assertEqual((result.tool_calls, result.warnings), ([], ["the last tool call is cut off"]))


class Api(unittest.TestCase):
    def test_plain_text(self):
        result = parse("Hello")
        self.assertEqual(result.message(), {"role": "assistant", "content": "Hello"})
        self.assertIsNone(result.family)

    def test_unknown_family(self):
        with self.assertRaises(ValueError):
            parse("x", family="nope")


if __name__ == "__main__":
    unittest.main()
