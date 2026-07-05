"""Business validation of raw OCR output into a normalised meter reading."""

import re
from dataclasses import dataclass

from loguru import logger

# A clean reading is a run of digits, optionally with one decimal separator.
_READING_PATTERN = re.compile(r"^\d+(?:\.\d+)?$")
# Candidate numeric tokens embedded in noisy OCR text.
_TOKEN_PATTERN = re.compile(r"\d+(?:[.,]\d+)?")


@dataclass(frozen=True)
class ValidatedReading:
    """Outcome of validating a raw OCR string."""

    is_valid: bool
    reading: str | None


class ReadingValidator:
    """Normalises and validates raw OCR text as a water-meter reading.

    Two paths:
      1. If the whole (normalised) text is already a clean number in range —
         the expected case once YOLO has cropped to just the digits — accept it.
      2. Otherwise fall back to extracting numeric tokens and picking a single
         unambiguous candidate. If the best is ambiguous (two equally long
         numbers) the reading is rejected rather than guessed.
    """

    def __init__(self, min_digits: int = 3, max_digits: int = 10) -> None:
        self._min_digits = min_digits
        self._max_digits = max_digits

    def validate(self, raw_text: str) -> ValidatedReading:
        """Normalise ``raw_text`` and check it forms a plausible reading."""

        normalised = self._normalise(raw_text)
        if self._in_range(normalised):
            return ValidatedReading(is_valid=True, reading=normalised)

        candidate = self._best_token(raw_text)
        if candidate is not None:
            return ValidatedReading(is_valid=True, reading=candidate)

        logger.debug("Rejected reading from {!r}", raw_text)
        return ValidatedReading(is_valid=False, reading=None)

    # --- helpers --------------------------------------------------------

    def _in_range(self, text: str) -> bool:
        """True if ``text`` is a clean number with an allowed digit count."""

        if not _READING_PATTERN.match(text):
            return False
        digits = sum(ch.isdigit() for ch in text)
        return self._min_digits <= digits <= self._max_digits

    def _best_token(self, raw_text: str) -> str | None:
        """Pick the single most likely reading token, or None if ambiguous.

        Extracts every numeric token, keeps those with an in-range digit
        count, and returns the one with the most digits. If the two longest
        valid tokens have the same digit count but different values, the
        result is ambiguous and rejected.
        """

        valid: list[tuple[int, str]] = []
        for match in _TOKEN_PATTERN.findall(raw_text):
            token = self._normalise(match)
            if self._in_range(token):
                valid.append((sum(ch.isdigit() for ch in token), token))

        if not valid:
            return None

        valid.sort(key=lambda item: item[0], reverse=True)
        if len(valid) >= 2 and valid[0][0] == valid[1][0] and valid[0][1] != valid[1][1]:
            logger.debug("Ambiguous reading tokens: {}", [t for _, t in valid[:3]])
            return None
        return valid[0][1]

    @staticmethod
    def _normalise(raw_text: str) -> str:
        """Strip whitespace and normalise decimal/thousands separators."""

        text = raw_text.strip().replace(" ", "").replace(",", ".")
        if text.count(".") > 1:
            head, _, tail = text.rpartition(".")
            text = head.replace(".", "") + "." + tail
        return text
