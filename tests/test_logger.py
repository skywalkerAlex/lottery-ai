import os
import tempfile
import pytest

from lottery_ai.utils.logger import LottoLogger
from joker_ai.utils.logger import JokerLogger


class TestLottoLogger:
    def test_info_prints(self, capsys):
        LottoLogger.info("test message")
        captured = capsys.readouterr()
        assert "INFO" in captured.out
        assert "test message" in captured.out

    def test_success_prints(self, capsys):
        LottoLogger.success("ok")
        captured = capsys.readouterr()
        assert "SUCCESS" in captured.out

    def test_warn_prints(self, capsys):
        LottoLogger.warn("caution")
        captured = capsys.readouterr()
        assert "WARN" in captured.out

    def test_error_prints(self, capsys):
        LottoLogger.error("fail")
        captured = capsys.readouterr()
        assert "ERROR" in captured.out

    def test_section_prints(self, capsys):
        LottoLogger.section("HEADER")
        captured = capsys.readouterr()
        assert "HEADER" in captured.out
        assert "=" in captured.out

    def test_silent_mode_suppresses(self, capsys):
        LottoLogger.SILENT = True
        try:
            LottoLogger.silent("info", "should not appear")
            captured = capsys.readouterr()
            assert captured.out == ""
        finally:
            LottoLogger.SILENT = False

    def test_silent_mode_passes_through(self, capsys):
        LottoLogger.SILENT = False
        LottoLogger.silent("info", "visible")
        captured = capsys.readouterr()
        assert "visible" in captured.out

    def test_file_logging(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            path = f.name

        try:
            LottoLogger.open_file(path)
            LottoLogger.info("file test")
            LottoLogger.close_file()

            with open(path, 'r') as f:
                content = f.read()
            assert "file test" in content
            assert "\033" not in content  # ANSI codes stripped
        finally:
            os.unlink(path)

    def test_strip_ansi(self):
        text = "\033[94mHello\033[0m"
        clean = LottoLogger._strip_ansi(text)
        assert clean == "Hello"

    def test_separator(self, capsys):
        LottoLogger.separator("-", 20)
        captured = capsys.readouterr()
        assert "-" * 20 in captured.out

    def test_table(self, capsys):
        LottoLogger.table("row data")
        captured = capsys.readouterr()
        assert "row data" in captured.out

    def test_result(self, capsys):
        LottoLogger.result("winner")
        captured = capsys.readouterr()
        assert "winner" in captured.out


class TestJokerLogger:
    def test_info_prints(self, capsys):
        JokerLogger.info("joker test")
        captured = capsys.readouterr()
        assert "INFO" in captured.out
        assert "joker test" in captured.out

    def test_silent_mode(self, capsys):
        JokerLogger.SILENT = True
        try:
            JokerLogger.silent("info", "hidden")
            captured = capsys.readouterr()
            assert captured.out == ""
        finally:
            JokerLogger.SILENT = False

    def test_file_logging(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            path = f.name

        try:
            JokerLogger.open_file(path)
            JokerLogger.info("joker file test")
            JokerLogger.close_file()

            with open(path, 'r') as f:
                content = f.read()
            assert "joker file test" in content
        finally:
            os.unlink(path)
