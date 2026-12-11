"""A compiler's 8-bit output must not fail a stage (run 20261031_203534).

That run WROTE paper.pdf -- 900,895 bytes -- and then aborted with "WRITING
failed: 'utf-8' codec can't decode byte 0xbb". The bytes came from pdflatex
itself, read back through subprocess with strict decoding.
"""
from __future__ import annotations

import sys

from src.sandbox import run_captured


def _emit(raw: bytes) -> str:
    return "import sys; sys.stdout.buffer.write(bytes([" + ",".join(str(b) for b in raw) + "]))"


class TestNonUtf8Output:
    def test_invalid_bytes_are_replaced_not_raised(self) -> None:
        result = run_captured([sys.executable, "-c", _emit([0x6F, 0x6B, 0xBB])], None, 30)
        assert result["returncode"] == 0
        assert result["stdout"].startswith("ok")

    def test_the_replacement_character_marks_the_bad_byte(self) -> None:
        result = run_captured([sys.executable, "-c", _emit([0xBB])], None, 30)
        assert "\ufffd" in result["stdout"]

    def test_clean_utf8_is_unchanged(self) -> None:
        result = run_captured([sys.executable, "-c", "print('plain ascii')"], None, 30)
        assert "plain ascii" in result["stdout"]

    def test_a_missing_command_is_reported_not_raised(self) -> None:
        result = run_captured(["definitely-not-a-real-command-xyz"], None, 30)
        assert result["returncode"] == -1
        assert "not found" in result["stderr"]

    def test_a_timeout_is_reported_not_raised(self) -> None:
        result = run_captured([sys.executable, "-c", "import time; time.sleep(5)"], None, 1)
        assert result["returncode"] == -2
        assert "Timed out" in result["stderr"]

    def test_output_is_truncated_to_the_tail(self) -> None:
        result = run_captured(
            [sys.executable, "-c", "print('x' * 5000)"], None, 30
        )
        assert len(result["stdout"]) <= 2000
