"""Muse Glimmer recipient channels and ATEM tool calls."""
from __future__ import annotations

import html
import json
import re

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect


MARKS = {s: chr(0xF4100 + i) for i, s in enumerate(("<|start|>", "<|message|>", "<|eom|>", "<|eot|>"))}
START, MESSAGE, EOM, EOT = (MARKS[x] for x in ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>"))
WRAPPER = re.compile(r'^\s*<atem:function_calls>\s*<atem:invoke name="([^\"]+)">(.*?)</atem:invoke>\s*</atem:function_calls>\s*$', re.S)
PARAM = re.compile(r'\s*<atem:parameter name="([^\"]+)">')
PARAM_END = "</atem:parameter>"


def as_text(text):
    for token, mark in MARKS.items():
        text = text.replace(mark, token)
    return text


def atem_call(body, recipient, schemas):
    match = WRAPPER.fullmatch(body)
    if not match or html.unescape(match.group(1)) != recipient or recipient not in schemas:
        return None
    contents, props, result, pos = match.group(2), schemas[recipient], {}, 0
    while pos < len(contents):
        if not contents[pos:].strip():
            break
        param = PARAM.match(contents, pos)
        if not param:
            return None
        name = html.unescape(param.group(1))
        end = contents.find(PARAM_END, param.end())
        if end < 0 or name in result:
            return None
        value = as_text(contents[param.end():end])
        spec = props.get(name, {})
        kind = spec.get("type") if isinstance(spec, dict) else None
        if kind in ("integer", "number", "boolean", "object", "array", "null"):
            try:
                value = json.loads(value)
            except ValueError:
                return None
            valid = {"integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
                     "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
                     "boolean": lambda v: isinstance(v, bool), "object": lambda v: isinstance(v, dict),
                     "array": lambda v: isinstance(v, list), "null": lambda v: v is None}
            if not valid[kind](value):
                return None
        result[name] = value
        pos = end + len(PARAM_END)
    return ToolCall(name=recipient, arguments=result)


class MuseGlimmerParser:
    def __init__(self, thinking=True, tools=None, stream_tools=True):
        self.state, self.buf, self.recipient = "header", "", ""
        self.schemas = {}
        for tool in tools or []:
            fn = tool.get("function", tool) if isinstance(tool, dict) else None
            if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                params = fn.get("parameters") or {}
                self.schemas[fn["name"]] = params.get("properties", {}) if isinstance(params, dict) else {}

    def feed(self, text, *, final=False):
        self.buf += text
        out = []
        while self.buf:
            if self.state == "between":
                prefix = START + "assistant"
                if prefix.startswith(self.buf):
                    break
                if not self.buf.startswith(prefix):
                    self.buf = ""
                    break
                self.buf, self.state = self.buf[len(prefix):], "header"
                continue
            if self.state == "header":
                at = self.buf.find(MESSAGE)
                if at < 0:
                    break
                header, self.buf = self.buf[:at], self.buf[at + len(MESSAGE):]
                match = re.fullmatch(r"\s*to=([^\s]+)\s*", header)
                self.recipient = match.group(1) if match else ""
                self.state = ("reasoning" if self.recipient == "self" else "content"
                              if self.recipient in ("user", "commentary") else "call"
                              if self.recipient in self.schemas else "discard")
                continue
            if self.state == "finished":
                self.buf = ""
                break
            ends = [(self.buf.find(mark), mark) for mark in (EOM, EOT) if self.buf.find(mark) >= 0]
            if not ends:
                if self.state in ("content", "reasoning"):
                    out.append(Event(self.state, as_text(self.buf)))
                    self.buf = ""
                break
            at, mark = min(ends)
            body, self.buf = self.buf[:at], self.buf[at + len(mark):]
            if self.state in ("content", "reasoning") and body:
                out.append(Event(self.state, as_text(body)))
            elif self.state == "call":
                call = atem_call(body, self.recipient, self.schemas)
                if call:
                    out.append(Event("tool_call", call=call))
            self.state = "finished" if mark == EOT else "between"
        if final and self.state in ("content", "reasoning") and self.buf:
            out.append(Event(self.state, as_text(self.buf)))
            self.buf = ""
        elif final and self.state == "call":
            call = atem_call(self.buf, self.recipient, self.schemas)
            if call:
                out.append(Event("tool_call", call=call))
            self.buf = ""
        return out

    def finish(self):
        return self.feed("", final=True)


class MuseGlimmer(Dialect):
    name = "muse-glimmer"
    stop_texts = ("<|eot|>", "<|end_of_text|>")
    marked_controls = tuple(MARKS)
    thinks_in_blocks = True
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def supported_efforts(self):
        return ["xhigh", "high", "medium", "low"]

    def effort_level(self, level):
        if level == "max":
            return "xhigh"
        if level not in ("xhigh", "high", "medium", "low"):
            raise ValueError("Muse Glimmer supports low, medium, high and xhigh reasoning effort")
        return level

    def template_kwargs(self, kwargs):
        out = dict(kwargs)
        if out.pop("enable_thinking", None) is False:
            raise ValueError("Muse Glimmer does not support disabling reasoning")
        out.pop("preserve_reasoning", None)
        return out

    def template(self, source):
        return frontend.ChatTemplate(source)

    def parser(self, thinking, tools, stream_tools=True):
        return MuseGlimmerParser(thinking, tools, stream_tools)

    def literal_tags(self, controls):
        tags = {**frontend.literal_tags(controls), **MARKS}
        return dict(sorted(tags.items(), key=lambda item: -len(item[0])))

    def forced_opening(self, name):
        return " to=" + (name + "<|message|>" if name else "")
