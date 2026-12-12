import json
import unittest

from tool_call_parser import FAMILIES, parse


def calls(result):
    return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in result.tool_calls]


class Mistral(unittest.TestCase):
    def test_named_calls(self):
        result = parse('Ok[TOOL_CALLS]a[ARGS]{"x": "[ARGS]"}b[ARGS]{}</s>')
        self.assertEqual(calls(result), [("a", {"x": "[ARGS]"}), ("b", {})])
        self.assertEqual((result.content, result.family), ("Ok", "mistral"))

    def test_list_form(self):
        result = parse('[TOOL_CALLS] [{"name": "a", "arguments": {"x": 1}}]')
        self.assertEqual(calls(result), [("a", {"x": 1})])

    def test_cut_off(self):
        self.assertEqual(len(parse('[TOOL_CALLS]a[ARGS]{"x": ').warnings), 1)


class Llama(unittest.TestCase):
    def test_plain_json(self):
        text = '{"name": "a", "parameters": {"x": 1}}; {"name": "b", "parameters": {}}<|eom_id|>'
        self.assertEqual(calls(parse(text, "llama3_json")), [("a", {"x": 1}), ("b", {})])
        self.assertEqual(calls(parse("<|python_tag|>" + text)), [("a", {"x": 1}), ("b", {})])

    def test_json_answer_is_not_a_call(self):
        for text in ('{"name": "Ada", "age": 36}', 'Use {"name": "a", "parameters": {}}'):
            result = parse(text, "llama3_json")
            self.assertEqual((result.tool_calls, result.content), ([], text))


class Gemma(unittest.TestCase):
    def test_values(self):
        result = parse(
            '<|channel>thought\nhm<channel|><|tool_call>call:f{city:<|"|>Paris, {FR}<|"|>,days:2,'
            'ok:true,tags:[<|"|>a<|"|>,1.5],geo:{lat:-3}}<tool_call|>'
        )
        expected = {"city": "Paris, {FR}", "days": 2, "ok": True, "tags": ["a", 1.5], "geo": {"lat": -3}}
        self.assertEqual(calls(result), [("f", expected)])
        self.assertEqual((result.content, result.reasoning_content), ("", "hm"))

    def test_broken(self):
        for text in ('<|tool_call>call:f{a:<|"|>x', "<|tool_call>call:f{a:1", "<|tool_call>f", "<|tool_call>call:f{,}"):
            result = parse(text)
            self.assertEqual((result.tool_calls, len(result.warnings)), ([], 1), text)

    def test_empty_arguments(self):
        self.assertEqual(calls(parse("<|tool_call>call:f{}<tool_call|>")), [("f", {})])


class Harmony(unittest.TestCase):
    def test_channels(self):
        result = parse(
            "<|channel|>analysis<|message|>think<|end|>"
            '<|start|>assistant<|channel|>commentary to=functions.f <|constrain|>json<|message|>{"a": 1}<|call|>'
        )
        self.assertEqual(calls(result), [("f", {"a": 1})])
        self.assertEqual(result.reasoning_content, "think")
        self.assertEqual(parse("<|channel|>final<|message|>Hi<|return|>").content, "Hi")

    def test_recipient_before_the_channel(self):
        result = parse("<|start|>assistant to=functions.f<|channel|>commentary json<|message|>{}<|call|>")
        self.assertEqual(calls(result), [("f", {})])

    def test_cut_off(self):
        result = parse('<|channel|>commentary to=functions.f<|message|>{"a": ')
        self.assertEqual((result.tool_calls, len(result.warnings)), ([], 1))


class Every(unittest.TestCase):
    def test_no_family_crashes_on_odd_text(self):
        for name, family in FAMILIES.items():
            for text in ("", family.MARKER, family.MARKER * 3 + "{[", "plain", family.MARKER + "\n```"):
                self.assertEqual(parse(text, name).tool_calls, [], (name, text))


if __name__ == "__main__":
    unittest.main()
