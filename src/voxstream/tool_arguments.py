from __future__ import annotations

_HARD_BOUNDARIES = frozenset("。！？!?；;")
_SOFT_BOUNDARIES = frozenset("，,、：:")
_SIMPLE_ESCAPES = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}


class StreamingToolArguments:
    """Extract flat JSON fields and release TTS segments as text arrives.

    Soft punctuation may release the first segment early to hide TTS startup
    latency behind the remaining LLM stream. Once the first segment is out,
    shorter sentences are coalesced up to the segment budget so commas do not
    create a separate TTS request and extra inter-segment silence.
    """

    def __init__(
        self,
        *,
        min_segment_chars: int = 12,
        min_soft_chars: int = 12,
        max_segment_chars: int = 120,
    ) -> None:
        if min_segment_chars < 1:
            raise ValueError("min_segment_chars must be positive")
        if min_soft_chars < 1:
            raise ValueError("min_soft_chars must be positive")
        if max_segment_chars < min_segment_chars:
            raise ValueError("max_segment_chars must be >= min_segment_chars")

        self.min_segment_chars = min_segment_chars
        self.min_soft_chars = min_soft_chars
        self.max_segment_chars = max_segment_chars
        self.fields: dict[str, str] = {}
        self.text = ""
        self.segments: list[str] = []
        self.duplicate_keys = False
        self._state = "seek_object"
        self._current_key = ""
        self._current_value: list[str] = []
        self._escape_mode: str | None = None
        self._unicode_digits = ""
        self._pending_high_surrogate: int | None = None
        self._segment: list[str] = []
        self._last_hard_break: int | None = None
        self._last_soft_break: int | None = None
        self._released_segments = 0

    def feed(self, fragment: str) -> None:
        for char in fragment:
            self._feed_char(char)

    def finish(self) -> None:
        self._flush_segment(force=True)

    def drain_segments(self) -> list[str]:
        segments = self.segments
        self.segments = []
        return segments

    def _feed_char(self, char: str) -> None:
        if self._state == "seek_object":
            if char.isspace():
                return
            if char != "{":
                raise ValueError("Tool arguments must start with a JSON object")
            self._state = "seek_key"
            return

        if self._state == "seek_key":
            if char.isspace():
                return
            if char == "}":
                self._state = "done"
                return
            if char != '"':
                raise ValueError("Expected a JSON string key")
            self._current_key = ""
            self._state = "in_key"
            return

        if self._state == "in_key":
            if self._escape_mode is None and char == '"':
                self._state = "seek_colon"
                return
            decoded = self._decode_string_char(char)
            if decoded is not None:
                self._current_key += decoded
            return

        if self._state == "seek_colon":
            if char.isspace():
                return
            if char != ":":
                raise ValueError("Expected ':' after JSON key")
            self._state = "seek_value"
            return

        if self._state == "seek_value":
            if char.isspace():
                return
            if char != '"':
                raise ValueError("Tool argument values must be strings")
            self._current_value = []
            self._state = "in_value"
            return

        if self._state == "in_value":
            if self._escape_mode is None and char == '"':
                value = "".join(self._current_value)
                if self._current_key in self.fields:
                    self.duplicate_keys = True
                self.fields[self._current_key] = value
                if self._current_key == "text":
                    self._flush_segment(force=True)
                self._state = "after_value"
                return
            decoded = self._decode_string_char(char)
            if decoded is not None:
                self._consume_value_char(decoded)
            return

        if self._state == "after_value":
            if char.isspace():
                return
            if char == ",":
                self._state = "seek_key"
                return
            if char == "}":
                self._state = "done"
                return
            raise ValueError("Expected ',' or '}' after JSON value")

        if self._state == "done" and not char.isspace():
            raise ValueError("Unexpected data after JSON object")

    def _consume_value_char(self, char: str) -> None:
        self._current_value.append(char)
        if self._current_key != "text":
            return
        self.text += char
        self._segment.append(char)
        if char in _HARD_BOUNDARIES:
            self._last_hard_break = len(self._segment)
        elif char in _SOFT_BOUNDARIES:
            self._last_soft_break = len(self._segment)

        stripped_length = len("".join(self._segment).strip())
        if self._released_segments == 0:
            if (
                char in _HARD_BOUNDARIES
                and stripped_length >= self.min_segment_chars
            ):
                self._flush_segment(force=True)
                return
            if (
                char in _SOFT_BOUNDARIES
                and stripped_length
                >= max(self.min_segment_chars, self.min_soft_chars)
            ):
                self._flush_segment(force=True)
                return
        else:
            followup_min_chars = max(
                self.min_segment_chars,
                self.max_segment_chars // 2,
            )
            if (
                char in _HARD_BOUNDARIES
                and stripped_length >= followup_min_chars
            ):
                self._flush_segment(force=True)
                return

        if stripped_length >= self.max_segment_chars:
            self._flush_at_boundary()

    def _flush_segment(self, *, force: bool) -> None:
        if not force:
            return
        segment = "".join(self._segment).strip()
        self._segment = []
        self._last_hard_break = None
        self._last_soft_break = None
        self._append_segment(segment)

    def _flush_at_boundary(self) -> None:
        break_index = self._last_hard_break
        if break_index is None:
            break_index = self._last_soft_break
        if break_index is None or len("".join(self._segment[:break_index]).strip()) < (
            self.min_segment_chars
        ):
            self._flush_segment(force=True)
            return

        head = "".join(self._segment[:break_index]).strip()
        tail = self._segment[break_index:]
        self._segment = tail
        self._append_segment(head)
        self._last_hard_break = None
        self._last_soft_break = None
        for index, char in enumerate(tail, start=1):
            if char in _HARD_BOUNDARIES:
                self._last_hard_break = index
            elif char in _SOFT_BOUNDARIES:
                self._last_soft_break = index

    def _append_segment(self, segment: str) -> None:
        if not segment:
            return
        self.segments.append(segment)
        self._released_segments += 1

    def _decode_string_char(self, char: str) -> str | None:
        if self._escape_mode is None:
            if char == "\\":
                self._escape_mode = ""
                return None
            return self._decode_surrogate_code_point(ord(char))

        if self._escape_mode == "":
            if char == "u":
                self._escape_mode = "u"
                self._unicode_digits = ""
                return None
            simple = _SIMPLE_ESCAPES.get(char)
            if simple is None:
                raise ValueError(f"Unsupported JSON escape: \\{char}")
            self._escape_mode = None
            return self._decode_surrogate_code_point(ord(simple))

        if self._escape_mode == "u":
            self._unicode_digits += char
            if len(self._unicode_digits) < 4:
                return None
            if len(self._unicode_digits) == 4:
                try:
                    code_point = int(self._unicode_digits, 16)
                except ValueError as exc:
                    raise ValueError("Invalid JSON unicode escape") from exc
                self._unicode_digits = ""
                self._escape_mode = None
                return self._decode_surrogate_code_point(code_point)
            raise ValueError("Invalid JSON unicode escape")

        raise RuntimeError(f"Unknown JSON escape state: {self._escape_mode}")

    def _decode_surrogate_code_point(self, code_point: int) -> str | None:
        if 0xD800 <= code_point <= 0xDBFF:
            self._pending_high_surrogate = code_point
            return None
        if 0xDC00 <= code_point <= 0xDFFF and self._pending_high_surrogate is not None:
            high = self._pending_high_surrogate
            self._pending_high_surrogate = None
            combined = 0x10000 + ((high - 0xD800) << 10) + (code_point - 0xDC00)
            return chr(combined)
        self._pending_high_surrogate = None
        return chr(code_point)
