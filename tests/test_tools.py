import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from tool_call_parser import parse
from tool_call_parser.cli import main

PROPERTIES = {
    "n": {"type": "integer"},
    "ok": {"type": "boolean"},
    "zip": {"type": "string"},
    "tags": {"type": ["array", "null"]},
}
TOOLS = [{"type": "function", "function": {
    "name": "f", "parameters": {"type": "object", "properties": PROPERTIES, "required": ["n"]}}}]


def text(**values):
    return "<function=f>" + "".join(f"<parameter={k}>{v}</parameter>" for k, v in values.items()) + "</function>"


class Tools(unittest.TestCase):
    def arguments(self, **values):
        return json.loads(parse(text(**values), tools=TOOLS).tool_calls[0]["function"]["arguments"])

    def test_types_follow_the_schema(self):
        self.assertEqual(
            self.arguments(n="3", ok="True", zip="01234", tags='["a"]', other="5"),
            {"n": 3, "ok": True, "zip": "01234", "tags": ["a"], "other": "5"},
        )

    def test_values_that_do_not_fit_are_kept(self):
        self.assertEqual(self.arguments(n="many", ok="1", tags="null"), {"n": "many", "ok": "1", "tags": None})

    def test_unknown_tool_and_missing_argument(self):
        result = parse("<function=rm></function>" + text(zip="1"), tools=TOOLS)
        self.assertEqual([c["function"]["name"] for c in result.tool_calls], ["f"])
        self.assertEqual(result.warnings, ["ignored a call to unknown tool 'rm'", "'f' is missing n"])


class Cli(unittest.TestCase):
    def test_files_and_exit_codes(self):
        with tempfile.TemporaryDirectory() as folder:
            raw, tools = Path(folder, "raw.txt"), Path(folder, "tools.json")
            raw.write_text(text(n="1"))
            tools.write_text(json.dumps(TOOLS))
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main([str(raw), "--tools", str(tools)]), 0)
                message = json.loads(out.getvalue())
                self.assertEqual(message["tool_calls"][0]["function"]["arguments"], '{"n": 1}')
                self.assertEqual(main([str(raw), "--tools", str(raw)]), 2)
                raw.write_text("<tool_call>{")
                self.assertEqual(main([str(raw)]), 1)


if __name__ == "__main__":
    unittest.main()
