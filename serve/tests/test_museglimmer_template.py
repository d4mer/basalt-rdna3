"""Muse Glimmer's render against transformers' apply_chat_template: the date line, fixed or the day's, and the schema of a
JSON response format."""
from __future__ import annotations

import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from serve.models import Dialect
from serve.models.museglimmer import MuseGlimmer

TEMPLATE = (Path(__file__).resolve().parent / "fixtures" / "museglimmer_chat_template.jinja").read_text(encoding="utf-8")
# transformers' apply_chat_template(messages, add_generation_prompt=True, current_date="2026-01-02")
HF = '<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: 2026-01-02.\n\nReasoning strength: 512.\n\nUse the appropriate recipient for each message:\n\n- "self": private reasoning and tool planning.\n- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user\'s reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: "self", "commentary", "user".<|eot|><|start|>user<|message|>hi<|eot|><|start|>assistant'


class DateLine(unittest.TestCase):
    def render(self, **kwargs):
        return MuseGlimmer().template(TEMPLATE).render([{"role": "user", "content": "hi"}], **kwargs)

    def test_openai_date_is_per_request_and_independent_of_effort(self):
        d = MuseGlimmer()
        template = d.template(TEMPLATE)

        def render(**options):
            req = {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": options}
            messages, tools, kwargs = d.openai_to_messages(req)
            return template.render(messages, tools=tools, **d.template_kwargs(kwargs))

        with patch("serve.models.museglimmer.datetime") as clock:
            clock.now.return_value = datetime(2026, 1, 2)
            self.assertEqual(render(), HF)
            clock.now.return_value = datetime(2026, 1, 3)
            self.assertEqual(render(current_date="2026-01-02", reasoning_effort="high"),
                             HF.replace("strength: 512", "strength: 256"))
            for options in ({}, {"current_date": None}):
                self.assertEqual(render(**options), HF.replace("2026-01-02", "2026-01-03"))

    def test_only_glimmer_reads_the_date_and_only_as_a_date(self):
        for value in ("2026-02-29", "20260102", "2026-01-02\nother", "", True, 1, [], {}):
            req = {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"current_date": value}}
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "current_date"):
                    MuseGlimmer().openai_to_messages(req)
                self.assertNotIn("current_date", Dialect().openai_to_messages(req)[2])

    def test_a_named_date_renders_as_transformers_does(self):
        self.assertEqual(self.render(current_date="2026-01-02"), HF)

    def test_without_one_the_day_is_written(self):
        self.assertEqual(self.render(), HF.replace("2026-01-02", datetime.now().strftime("%Y-%m-%d")))


class ToolResults(unittest.TestCase):
    """The server orders a turn's tool results by their calls and strips the ids before the template sees them; the
    renderer must still name each result (the template raises on a nameless one). Regression: a muse-glimmer GGUF
    served through the plain template refused every standard OpenAI tool-result turn."""

    REQ = {"messages": [
        {"role": "user", "content": "weather in Madrid?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Madrid\"}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": 22}"}],
        "tools": [{"type": "function", "function": {"name": "get_weather",
                                                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]}

    def test_standard_tool_result_turn_names_its_call(self):
        from serve import frontend
        messages, tools, kwargs = frontend.openai_to_messages(dict(self.REQ))
        text = MuseGlimmer().template(TEMPLATE).render(messages, tools=tools, add_generation_prompt=True, **kwargs)
        self.assertIn('<tool_output name="get_weather">', text)
        self.assertNotIn('<tool_output name="tool">', text)      # named after its call, not the fallback

    def test_hyphenated_gguf_architecture_gets_this_dialect(self):
        from serve.models import dialect_for
        self.assertIs(type(dialect_for("muse-glimmer")), MuseGlimmer)
        self.assertIs(type(dialect_for("museglimmer")), MuseGlimmer)


class JsonFormat(unittest.TestCase):
    SCHEMA = {"type": "object", "properties": {"z": {"type": "string", "description": "upper case, é <b>"}, "a": {"type": "integer"}},
              "required": ["z", "a"], "additionalProperties": False}
    # what transformers' apply_chat_template(..., response_format={"type": "json_schema", "json_schema": {...}}) adds
    LINE = ("In your final response to the user's latest message the output must adhere to the following json schema: "
            '{"type": "object", "properties": {"z": {"type": "string", "description": "upper case, é <b>"}, "a": {"type": "integer"}}, '
            '"required": ["z", "a"], "additionalProperties": false}')

    def test_the_system_message_states_the_schema(self):
        d, user = MuseGlimmer(), [{"role": "user", "content": "hi"}]
        named = {"type": "json_schema", "json_schema": {"name": "w", "schema": self.SCHEMA}}
        for effort, strength in ((None, "512"), ("low", "8")):
            kw = d.template_kwargs({"current_date": "2026-01-02", **({"reasoning_effort": effort} if effort else {}), **d.format_kwargs(named)})
            want = HF.replace("Reasoning strength: 512.", f"{self.LINE}\n\nReasoning strength: {strength}.")
            self.assertEqual(d.template(TEMPLATE).render(user, **kw), want)
        for other in (None, {"type": "text"}, {"type": "json_object"}):      # the template has words for a schema alone
            self.assertEqual(d.format_kwargs(other), {})


if __name__ == "__main__":
    unittest.main()
