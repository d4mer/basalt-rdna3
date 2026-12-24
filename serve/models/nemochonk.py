"""Streaming parser for NemoChonk's reasoning and tool-call markers."""
from __future__ import annotations

import json

from serve import frontend
from serve.frontend import Event, ToolCall, hold_back
from serve.models import Dialect


MARKS = {s: chr(0xF4000 + i) for i, s in enumerate(("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"))}
THINK, END_THINK, CALL, ARGS = (MARKS[x] for x in ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"))


def as_text(value):
    if isinstance(value, str):
        for token, mark in MARKS.items():
            value = value.replace(mark, token)
        return value
    if isinstance(value, list):
        return [as_text(x) for x in value]
    if isinstance(value, dict):
        return {as_text(k): as_text(v) for k, v in value.items()}
    return value


class NemoChonkParser:
    def __init__(self, thinking=True, tools=None, stream_tools=True):
        self.state = "content"
        self.buf = ""
        self.names = set()
        for tool in tools or []:
            if isinstance(tool, dict):
                fn = tool.get("function", tool)
                if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                    self.names.add(fn["name"])

    def feed(self, text, *, final=False):
        self.buf += text
        out = []
        while self.buf:
            if self.state == "call":
                at = self.buf.find(ARGS)
                if at < 0:
                    break
                name = self.buf[:at].strip()
                raw = self.buf[at + len(ARGS):]
                try:
                    args, end = json.JSONDecoder().raw_decode(raw.lstrip())
                except ValueError:
                    break
                consumed = len(raw) - len(raw.lstrip()) + end
                original = self.buf[:at + len(ARGS) + consumed]
                self.buf = self.buf[at + len(ARGS) + consumed:]
                self.state = "content"
                if name in self.names and isinstance(args, dict):
                    out.append(Event("tool_call", call=ToolCall(name=name, arguments=as_text(args))))
                else:
                    out.append(Event("content", as_text(CALL + original)))
                continue
            markers = (END_THINK,) if self.state == "reasoning" else ((THINK, CALL) if self.names else (THINK,))
            positions = [(self.buf.find(mark), mark) for mark in markers if self.buf.find(mark) >= 0]
            if positions:
                at, mark = min(positions)
                if at:
                    out.append(Event(self.state, as_text(self.buf[:at])))
                self.buf = self.buf[at + len(mark):]
                self.state = "content" if mark == END_THINK else "reasoning" if mark == THINK else "call"
                continue
            keep = 0 if final else hold_back(self.buf, markers)
            if len(self.buf) > keep:
                out.append(Event(self.state, as_text(self.buf[:len(self.buf) - keep])))
                self.buf = self.buf[len(self.buf) - keep:]
            break
        if final and self.state == "call":
            out.append(Event("content", as_text(CALL + self.buf)))
            self.buf = ""
            self.state = "content"
        return out

    def finish(self):
        return self.feed("", final=True)


class _NemoChatTemplate(frontend.ChatTemplate):
    """Serve hands templates bare tool objects; NemoChonk's published template reads the OpenAI shape
    (`tool.function`), so the offered tools go back into their wrapper at this dialect's boundary only."""

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        if tools:
            tools = [t if isinstance(t, dict) and "function" in t else {"type": "function", "function": t}
                     for t in tools]
        return super().render(messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)


class NemoChonk(Dialect):
    name = "nemochonk"
    stop_texts = ("</s>",)
    marked_controls = tuple(MARKS)
    def control_mark(self, tag):
        return MARKS[tag]

    thinks_in_blocks = True
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def supported_efforts(self):
        return ["max", "high", "low"]

    def effort_level(self, level):
        mapped = {"low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}
        if not isinstance(level, str) or level not in mapped:
            raise ValueError("NemoChonk supports low, high and max reasoning effort")
        return mapped[level]

    def template_kwargs(self, kwargs):
        out = dict(kwargs)
        if out.pop("enable_thinking", None) is False:
            raise ValueError("NemoChonk does not support disabling reasoning")
        out.pop("preserve_reasoning", None)
        return out

    def template(self, source):
        return _NemoChatTemplate(source)

    def parser(self, thinking, tools, stream_tools=True):
        return NemoChonkParser(thinking, tools, stream_tools)

    def literal_tags(self, controls):
        tags = {**frontend.literal_tags(controls), **MARKS}
        return dict(sorted(tags.items(), key=lambda item: -len(item[0])))

    def forced_opening(self, name):
        return "[TOOL_CALLS]" + (name + "[ARGS]" if name else "")
