import unittest

from serve.models import dialect_for
from serve.models.nemochonk import NemoChonkParser, MARKS
from serve.service_core import ServiceCore


TOOLS = [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}]


def run(text, width, tools=TOOLS, controls=True):
    parser = NemoChonkParser(tools=tools)
    if controls:
        for token, mark in MARKS.items():
            text = text.replace(token, mark)
    events = []
    for i in range(0, len(text), width):
        events.extend(parser.feed(text[i:i + width]))
    events.extend(parser.finish())
    return events


class NemoChonkDialectTest(unittest.TestCase):
    def test_control_marks_are_dialect_specific(self):
        class FakeTokenizer:
            control_tokens = list(MARKS)

            def encode(self, text, parse_special=False):
                return [self.control_tokens.index(text)] if parse_special else [100, 101]

        service = object.__new__(ServiceCore)
        service._tok, service._marks, service._literals = FakeTokenizer(), None, None
        service.dialect = dialect_for("nemochonk")
        self.assertEqual(service.marks, {i: MARKS[t] for i, t in enumerate(MARKS)})

    def test_reasoning_and_answer_survive_chunk_boundaries(self):
        text = "[THINK]private plan[/THINK]Hello."
        for width in (1, 2, 5, len(text)):
            events = run(text, width)
            self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "private plan")
            self.assertEqual("".join(e.text for e in events if e.kind == "content"), "Hello.")

    def test_tool_call_survives_chunk_boundaries(self):
        text = '[TOOL_CALLS]weather[ARGS]{"city":"Madrid"}'
        for width in (1, 2, 7, len(text)):
            calls = [e.call for e in run(text, width) if e.kind == "tool_call"]
            self.assertEqual([(c.name, c.arguments) for c in calls], [("weather", {"city": "Madrid"})])

    def test_truncated_or_unknown_calls_are_not_executed(self):
        for text in ('[TOOL_CALLS]', '[TOOL_CALLS]weather[ARGS]{"city":', '[TOOL_CALLS]evil[ARGS]{}'):
            events = run(text, 1)
            self.assertFalse([e for e in events if e.kind == "tool_call"])
            self.assertEqual("".join(e.text for e in events if e.kind == "content"), text)

    def test_multiple_calls_and_no_tools(self):
        text = '[TOOL_CALLS]weather[ARGS]{"city":"A"}[TOOL_CALLS]weather[ARGS]{"city":"B"}'
        calls = [e.call for e in run(text, 1) if e.kind == "tool_call"]
        self.assertEqual([c.arguments for c in calls], [{"city": "A"}, {"city": "B"}])
        self.assertEqual("".join(e.text for e in run(text, 1, tools=None)), text)

    def test_control_text_is_not_a_control_token(self):
        text = '[TOOL_CALLS]weather[ARGS]{"city":"Madrid"}'
        events = run(text, 1, controls=False)
        self.assertFalse([e for e in events if e.kind == "tool_call"])
        self.assertEqual("".join(e.text for e in events if e.kind == "content"), text)

    def test_unclosed_reasoning_never_leaks_into_answer(self):
        events = run("[THINK]private", 1)
        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "private")
        self.assertFalse([e for e in events if e.kind == "content"])

    def test_effort_mapping_does_not_claim_thinking_can_be_disabled(self):
        dialect = dialect_for("nemochonk")
        self.assertEqual(dialect.effort_level("medium"), "high")
        self.assertEqual(dialect.effort_level("xhigh"), "max")
        self.assertNotIn("none", dialect.supported_efforts())
        with self.assertRaises(ValueError):
            dialect.template_kwargs({"enable_thinking": False})


if __name__ == "__main__":
    unittest.main()
