import os
import sys
import unittest
from pathlib import Path

from serve.models import dialect_for
from serve.models.muse_glimmer import MARKS, MuseGlimmerParser
from serve.service_core import ServiceCore
from serve.util.text import Detokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))


TOOLS = [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"}, "options": {"type": "object"}}}}}]


def run(text, width, tools=TOOLS, controls=True):
    parser = MuseGlimmerParser(tools=tools)
    if controls:
        for token, mark in MARKS.items():
            text = text.replace(token, mark)
    events = []
    for i in range(0, len(text), width):
        events.extend(parser.feed(text[i:i + width]))
    events.extend(parser.finish())
    return events


class MuseGlimmerDialectTest(unittest.TestCase):
    def test_real_control_token_ids_when_available(self):
        root = os.environ.get("BASALT_MUSE_TOKENIZER")
        if not root:
            self.skipTest("set BASALT_MUSE_TOKENIZER to extracted tokenizer directory")
        from serve.server import tokenizer_of
        files = {p.name: p.read_bytes() for p in Path(root).iterdir() if p.is_file()}
        service = object.__new__(ServiceCore)
        service._tok, service._marks, service._literals = tokenizer_of(files), None, None
        service.dialect = dialect_for("muse-glimmer")
        for token, mark in MARKS.items():
            token_id = service.tok.encode(token, parse_special=True)
            self.assertEqual(len(token_id), 1)
            self.assertEqual(Detokenizer(service.tok, service.marks).push(token_id[0]), mark)
        raw = ' to=self<|message|>private<|eom|>'
        detok = Detokenizer(service.tok, service.marks)
        plain = "".join(detok.push(t) for t in service.tok.encode(raw, parse_special=False))
        parser = MuseGlimmerParser(tools=TOOLS)
        self.assertFalse(parser.feed(plain) + parser.finish())

    def test_channels_across_chunk_boundaries(self):
        text = " to=self<|message|>private<|eom|><|start|>assistant to=user<|message|>Hello<|eot|>"
        for width in (1, 2, 7, len(text)):
            events = run(text, width)
            self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "private")
            self.assertEqual("".join(e.text for e in events if e.kind == "content"), "Hello")

    def test_atem_call_and_schema_types(self):
        text = (' to=weather<|message|><atem:function_calls><atem:invoke name="weather">'
                '<atem:parameter name="city">A & B</atem:parameter>'
                '<atem:parameter name="days">3</atem:parameter>'
                '<atem:parameter name="options">{"x":true}</atem:parameter>'
                '</atem:invoke></atem:function_calls><|eom|>')
        for width in (1, 3, 20, len(text)):
            calls = [e.call for e in run(text, width) if e.kind == "tool_call"]
            self.assertEqual([(c.name, c.arguments) for c in calls],
                             [("weather", {"city": "A & B", "days": 3, "options": {"x": True}})])

    def test_unknown_or_truncated_calls_are_not_executed(self):
        texts = [' to=evil<|message|><atem:function_calls/><|eom|>',
                 ' to=weather<|message|><atem:function_calls><atem:invoke name="weather">']
        for text in texts:
            self.assertFalse([e for e in run(text, 1) if e.kind == "tool_call"])

    def test_complete_call_followed_by_end_of_generation(self):
        text = (' to=weather<|message|><atem:function_calls><atem:invoke name="weather">'
                '<atem:parameter name="city">Madrid</atem:parameter>'
                '</atem:invoke></atem:function_calls>')
        calls = [e.call for e in run(text, 1) if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls], [("weather", {"city": "Madrid"})])

    def test_recognizes_only_control_ids(self):
        text = " to=self<|message|>private<|eom|>"
        self.assertFalse([e for e in run(text, 1, controls=False) if e.kind in ("content", "reasoning")])

    def test_dialect_registered(self):
        dialect = dialect_for("muse-glimmer")
        self.assertEqual(dialect.name, "muse-glimmer")
        self.assertEqual(dialect.forced_opening(None), " to=")
        self.assertEqual(dialect.forced_opening("weather"), " to=weather<|message|>")


if __name__ == "__main__":
    unittest.main()
