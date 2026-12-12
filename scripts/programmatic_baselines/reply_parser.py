"""Parse only the final assistant content sent to the AE-4 Python executor."""
import re
from typing import NamedTuple

from spatial_agent.llm.response_schema import LLMResponse, LLMResponseValidator


_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})([^\r\n]*)(?:\r?\n|\Z)", re.MULTILINE)
_THINK = re.compile(r"<(/?)think\s*>", re.IGNORECASE)
_HEADER = re.compile(r"\*\*(Purpose|Reasoning|Next[ _]Goal|Code):?\*\*", re.IGNORECASE)
_PYTHON = {"", "py", "python", "python3"}


class Fence(NamedTuple):
    start: int
    end: int
    language: str
    code: str | None


def _fences(text):
    blocks = []
    opening = None
    for marker in _FENCE.finditer(text):
        if opening is None:
            opening = marker
        elif (marker[1][0] == opening[1][0] and len(marker[1]) >= len(opening[1])
              and not marker[2].strip()):
            blocks.append(Fence(opening.start(), marker.end(), opening[2].strip().lower(),
                                text[opening.end():marker.start()]))
            opening = None
    if opening is not None:
        blocks.append(Fence(opening.start(), len(text), opening[2].strip().lower(), None))
    return blocks


def _final_text(raw):
    # Some servers put a thinking preamble in message.content. Preserve tag
    # literals inside code. A dangling opening tag hides the remaining text.
    if not _THINK.search(raw):
        return raw
    blocks = _fences(raw)
    pieces, last, depth = [], 0, 0
    for tag in _THINK.finditer(raw):
        if any(b.start <= tag.start() < b.end for b in blocks):
            continue
        if tag[1]:
            if depth:
                depth -= 1
            else:
                pieces.clear()  # Orphan closing tag ends a thinking preamble.
        else:
            if depth == 0:
                pieces.append(raw[last:tag.start()])
            depth += 1
        last = tag.end()
    if depth == 0:
        pieces.append(raw[last:])
    return "".join(pieces)


def parse_program_reply(raw):
    body = _final_text(raw)
    if not body.strip():
        raise ValueError("No final assistant content to parse.")
    try:
        official = LLMResponseValidator.validate(body)
    except ValueError:
        official = None

    blocks = _fences(body)
    headers = [(m.start(), m[1].lower()) for m in _HEADER.finditer(body)
               if not any(b.start <= m.start() < b.end for b in blocks)]
    if not any(name == "code" for _, name in headers):
        official = None
    candidates = []
    for block in blocks:
        section = next((name for pos, name in reversed(headers) if pos < block.start), None)
        # The official Code field has priority over examples in other fields.
        if official is not None:
            if section == "code":
                candidates.append(block)
        elif section != "reasoning" and block.language in _PYTHON:
            candidates.append(block)

    if official is not None:
        if sum(name == "code" for _, name in headers) > 1:
            raise ValueError("Multiple Code sections in the final reply.")
        if not candidates:
            return official, "official"  # Official unfenced Code field.
    if len(candidates) != 1:
        raise ValueError("Expected one unambiguous Python code block in the final reply.")
    block = candidates[0]
    if block.language not in _PYTHON or block.code is None or not block.code.strip():
        raise ValueError("Expected a complete, nonempty Python code block.")
    if official is not None:
        official.code = block.code
        return official, "official"
    if not block.language:
        # An unlabelled block must be recognizable as Python. A labelled
        # Python block goes to the existing executor, including syntax errors.
        try:
            compile(block.code, "<unlabelled reply>", "exec")
        except (SyntaxError, ValueError, OverflowError) as exc:
            raise ValueError("Unlabelled block could not be identified as Python.") from exc
    return LLMResponse("", "", "", block.code, body), "single_python_block"
