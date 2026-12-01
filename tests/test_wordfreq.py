"""Tests for the wordfreq package: counting, formatting, and the CLI."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from wordfreq.cli import count_words, format_table, main

ROOT = Path(__file__).resolve().parent.parent


def _write_sample(tmp_path: Path, text: str) -> Path:
    sample = tmp_path / "sample.txt"
    sample.write_text(text, encoding="utf-8")
    return sample


def _run_module(*args: str, stdin: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "wordfreq", *args],
        input=stdin,
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )


# --- count_words -----------------------------------------------------------


def test_count_words_basic_ranking() -> None:
    text = "Apple banana apple, cherry! Banana apple."
    assert count_words(text) == [("apple", 3), ("banana", 2), ("cherry", 1)]


def test_count_words_breaks_ties_alphabetically() -> None:
    # "pear" appears first in the text, so insertion order would rank it first.
    assert count_words("pear apple pear apple kiwi fig") == [
        ("apple", 2),
        ("pear", 2),
        ("fig", 1),
        ("kiwi", 1),
    ]


def test_count_words_is_independent_of_input_order() -> None:
    assert count_words("alpha beta gamma") == count_words("gamma beta alpha")


def test_count_words_lowercases_by_default() -> None:
    assert count_words("Hello HELLO hello") == [("hello", 3)]


def test_count_words_preserves_case_when_ignore_case_is_false() -> None:
    assert count_words("Apple apple APPLE apple", ignore_case=False) == [
        ("apple", 2),
        ("APPLE", 1),
        ("Apple", 1),
    ]


def test_count_words_tokenizes_ascii_alphanumerics_only() -> None:
    assert count_words("don't re-use café 42") == [
        ("42", 1),
        ("caf", 1),
        ("don", 1),
        ("re", 1),
        ("t", 1),
        ("use", 1),
    ]


def test_count_words_filters_by_min_len() -> None:
    assert count_words("a an the at be", min_len=2) == [
        ("an", 1),
        ("at", 1),
        ("be", 1),
        ("the", 1),
    ]


def test_count_words_top_limits_rows() -> None:
    assert count_words("a a b b c", top=1) == [("a", 2)]
    assert count_words("a a b", top=0) == []


def test_count_words_rejects_min_len_below_one() -> None:
    with pytest.raises(ValueError, match=r"^min_len must be >= 1$"):
        count_words("text", min_len=0)


def test_count_words_rejects_negative_top() -> None:
    with pytest.raises(ValueError, match=r"^top must be >= 0$"):
        count_words("text", top=-1)


# --- format_table ----------------------------------------------------------


def test_format_table_tsv() -> None:
    assert format_table([("apple", 3), ("banana", 2)]) == "apple\t3\nbanana\t2"


def test_format_table_empty_returns_empty_string() -> None:
    assert format_table([]) == ""


# --- CLI: main -------------------------------------------------------------


def test_cli_top_and_min_len(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("to be or not to be that is the question", encoding="utf-8")
    rc = main([str(sample), "--min-len", "3", "--top", "2"])
    assert rc == 0
    out = capsys.readouterr().out
    assert out.strip().splitlines() == ["not\t1", "question\t1"]


def test_cli_top_breaks_ties_alphabetically(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sample = _write_sample(tmp_path, "zebra mango mango zebra apple")
    assert main([str(sample), "--top", "2"]) == 0
    assert capsys.readouterr().out == "mango\t2\nzebra\t2\n"


def test_cli_case_sensitive_preserves_token_case(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sample = _write_sample(tmp_path, "Apple apple APPLE apple")
    assert main([str(sample), "--case-sensitive"]) == 0
    assert capsys.readouterr().out == "apple\t2\nAPPLE\t1\nApple\t1\n"


def test_cli_lowercases_without_case_sensitive_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sample = _write_sample(tmp_path, "Apple apple APPLE apple")
    assert main([str(sample)]) == 0
    assert capsys.readouterr().out == "apple\t4\n"


def test_main_reads_stdin_by_default(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # TextIOWrapper exposes a .buffer, so this exercises the byte-decoding path.
    stdin = io.TextIOWrapper(io.BytesIO(b"red blue red\n"), encoding="utf-8")
    monkeypatch.setattr(sys, "stdin", stdin)
    assert main([]) == 0
    assert capsys.readouterr().out == "red\t2\nblue\t1\n"


def test_main_reads_stdin_when_path_is_dash(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # StringIO has no .buffer, so this exercises the plain text fallback.
    monkeypatch.setattr(sys, "stdin", io.StringIO("Red red\n"))
    assert main(["-"]) == 0
    assert capsys.readouterr().out == "red\t2\n"


def test_cli_tsv_output_ends_with_single_newline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sample = _write_sample(tmp_path, "apple banana apple")
    assert main([str(sample)]) == 0
    assert capsys.readouterr().out == "apple\t2\nbanana\t1\n"


def test_cli_empty_tsv_prints_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sample = _write_sample(tmp_path, "!!  --  ")
    assert main([str(sample)]) == 0
    assert capsys.readouterr().out == ""


def test_cli_json_output_is_array_with_trailing_newline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sample = _write_sample(tmp_path, "apple banana apple")
    assert main([str(sample), "--json"]) == 0
    out = capsys.readouterr().out
    assert out == ('[{"word": "apple", "count": 2}, {"word": "banana", "count": 1}]\n')
    assert json.loads(out) == [
        {"word": "apple", "count": 2},
        {"word": "banana", "count": 1},
    ]


def test_cli_json_empty_result_prints_empty_array(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sample = _write_sample(tmp_path, "one two")
    assert main([str(sample), "--top", "0", "--json"]) == 0
    assert capsys.readouterr().out == "[]\n"


def test_cli_top_zero_succeeds_with_no_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sample = _write_sample(tmp_path, "one two")
    assert main([str(sample), "--top", "0"]) == 0
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--min-len", "0"],
        ["--top", "-1"],
        ["--min-len", "abc"],
        ["--bogus"],
    ],
)
def test_cli_rejects_invalid_arguments_with_exit_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    extra_args: list[str],
) -> None:
    sample = _write_sample(tmp_path, "one two")
    assert main([str(sample), *extra_args]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err != ""


def test_cli_missing_file_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "missing.txt"
    assert main([str(missing)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "cannot read" in captured.err


# --- python -m wordfreq ----------------------------------------------------


def test_python_m_wordfreq_reads_stdin_by_default() -> None:
    result = _run_module("--top", "2", stdin="b a b c\n")
    assert result.returncode == 0
    assert result.stdout == "b\t2\na\t1\n"


def test_python_m_wordfreq_json_output() -> None:
    result = _run_module("--json", stdin="hi hi\n")
    assert result.returncode == 0
    assert result.stdout == '[{"word": "hi", "count": 2}]\n'


def test_python_m_wordfreq_missing_file_exits_2(tmp_path: Path) -> None:
    result = _run_module(str(tmp_path / "missing.txt"))
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr != ""
