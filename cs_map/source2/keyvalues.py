# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 ed3n
"""Text KeyValues (KV1), e.g. ``resource/overviews/<map>.txt``.

Returns nested dicts. Repeated keys keep the last value. Comments
(``//``) and platform conditionals (``[$WIN32]``) are skipped.
"""

import re

_TOKEN = re.compile(r'\s*(?:(//[^\n]*)|"((?:[^"\\]|\\.)*)"|(\{)|(\})|(\[[^\]]*\])|([^\s"{}]+))', re.S)


class KeyValuesError(ValueError):
    pass


def _tokens(text):
    pos = 0
    n = len(text)
    while pos < n:
        m = _TOKEN.match(text, pos)
        if not m:
            if text[pos:].strip():
                raise KeyValuesError(f"unexpected text at {pos}")
            return
        pos = m.end()
        comment, quoted, ob, cb, cond, bare = m.groups()
        if comment is not None or cond is not None:
            continue
        if ob:
            yield "{", None
        elif cb:
            yield "}", None
        elif quoted is not None:
            yield "s", quoted.replace('\\"', '"').replace("\\n", "\n")
        elif bare is not None:
            yield "s", bare


def parse(text):
    if isinstance(text, (bytes, bytearray)):
        text = decode(text)
    root = {}
    stack = [root]
    key = None
    for kind, value in _tokens(text):
        if kind == "s":
            if key is None:
                key = value
            else:
                stack[-1][key] = value
                key = None
        elif kind == "{":
            if key is None:
                raise KeyValuesError("block without a key")
            child = {}
            stack[-1][key] = child
            stack.append(child)
            key = None
        else:
            if len(stack) == 1:
                raise KeyValuesError("unbalanced '}'")
            stack.pop()
            key = None
    if len(stack) != 1:
        raise KeyValuesError("missing '}'")
    return root


def decode(data):
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16")
    if data[:3] == b"\xef\xbb\xbf":
        data = data[3:]
    return data.decode("utf-8", "replace")
