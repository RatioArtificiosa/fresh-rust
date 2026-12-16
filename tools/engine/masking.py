"""Mask Rust comments, strings, and char literals while preserving offsets."""

from __future__ import annotations

import re

RAW_STRING_START_RE = re.compile(r'(?P<prefix>[bc]?)r(?P<hashes>#*)"')


def _scan_normal_string(code: str, quote_index: int) -> int:
    """Return the index just past the closing quote of a normal string."""
    index = quote_index + 1
    length = len(code)
    while index < length:
        char = code[index]
        if char == "\\":
            index += 2
            continue
        if char == '"':
            return index + 1
        index += 1
    return length


def _scan_char_literal(code: str, quote_index: int) -> int:
    """Return the index just past a char literal, or quote_index + 1 if none."""
    length = len(code)
    index = quote_index + 1
    if index >= length:
        return quote_index + 1
    if code[index] == "\\":
        index += 2
        while index < length and code[index] not in "'\n":
            index += 1
        if index < length and code[index] == "'":
            index += 1
        return index
    if index + 1 < length and code[index + 1] == "'":
        return index + 2
    return quote_index + 1


def mask_non_code(code: str) -> tuple[str, list[tuple[int, int]]]:
    """Mask comments, strings, and chars with spaces; return string spans.

    Offsets are preserved so regex matches on the masked text map directly to
    the original source. The returned spans cover full string literal tokens
    (including any prefix and quotes) for the string-literal operator.
    """
    chars = list(code)
    length = len(code)
    strings: list[tuple[int, int]] = []

    def mask(start: int, end: int) -> None:
        for index in range(start, min(end, length)):
            if chars[index] != "\n":
                chars[index] = " "

    index = 0
    while index < length:
        if code.startswith("//", index):
            end = code.find("\n", index)
            end = length if end == -1 else end
            mask(index, end)
            index = end
            continue
        if code.startswith("/*", index):
            depth = 1
            end = index + 2
            while end < length and depth:
                if code.startswith("/*", end):
                    depth += 1
                    end += 2
                elif code.startswith("*/", end):
                    depth -= 1
                    end += 2
                else:
                    end += 1
            mask(index, end)
            index = end
            continue
        if code[index] in "rbc":
            previous_ok = index == 0 or not (
                code[index - 1].isalnum() or code[index - 1] == "_"
            )
            if previous_ok:
                match = RAW_STRING_START_RE.match(code, index)
                if match is not None:
                    end_marker = '"' + match.group("hashes")
                    end = code.find(end_marker, match.end())
                    end = length if end == -1 else end + len(end_marker)
                    strings.append((index, end))
                    mask(index, end)
                    index = end
                    continue
                if (
                    code[index] in "bc"
                    and index + 1 < length
                    and code[index + 1] == '"'
                ):
                    end = _scan_normal_string(code, index + 1)
                    strings.append((index, end))
                    mask(index, end)
                    index = end
                    continue
        if code[index] == '"':
            end = _scan_normal_string(code, index)
            strings.append((index, end))
            mask(index, end)
            index = end
            continue
        if code[index] == "'":
            next_char = code[index + 1] if index + 1 < length else ""
            if next_char and (next_char.isalpha() or next_char == "_"):
                # A lifetime such as 'a stays code; a char literal like 'a' is masked.
                if index + 2 < length and code[index + 2] == "'":
                    mask(index, index + 3)
                    index += 3
                else:
                    index += 1
                continue
            end = _scan_char_literal(code, index)
            if end > index + 1:
                mask(index, end)
                index = end
            else:
                index += 1
            continue
        if (
            code[index] == "b"
            and index + 1 < length
            and code[index + 1] == "'"
            and (
                index == 0 or not (code[index - 1].isalnum() or code[index - 1] == "_")
            )
        ):
            end = _scan_char_literal(code, index + 1)
            if end > index + 2:
                mask(index, end)
                index = end
            else:
                index += 1
            continue
        index += 1
    return "".join(chars), strings
