from io import BytesIO, StringIO, TextIOWrapper
from types import SimpleNamespace
import sys

import pytest

from tokentax import cli


@pytest.fixture
def inputs(monkeypatch):
    texts = []

    def encode(text):
        texts.append(text)
        return list(text)

    def get_tokenizer(name):
        assert name == cli.resolve("gpt-4o")
        return SimpleNamespace(encode=encode)

    monkeypatch.setattr(cli.tokenizers, "get", get_tokenizer)
    return texts


def test_literal_input_and_comparison(inputs):
    cli.main(["வணக்கம்", "--vs", "hello", "-t", "gpt-4o"])
    assert inputs == ["வணக்கம்", "hello"]


def test_utf8_file_input_and_comparison(tmp_path, inputs):
    text = "வணக்கம்\r\n"
    translation = "héllo\n"
    primary = tmp_path / "original text.txt"
    baseline = tmp_path / "translation.txt"
    primary.write_bytes(text.encode("utf-8"))
    baseline.write_bytes(translation.encode("utf-8"))

    cli.main(["-f", str(primary), "--vs-file", str(baseline), "-t", "gpt-4o"])

    assert inputs == [text, translation]


def test_files_ignore_only_the_leading_utf8_bom(tmp_path, inputs):
    original = tmp_path / "original.txt"
    baseline = tmp_path / "comparison.txt"
    original.write_bytes("\ufeffhé\ufeffllo\r\n".encode())
    baseline.write_bytes("\ufeffhello".encode())

    cli.main(["--file", str(original), "--vs-file", str(baseline), "-t", "gpt-4o"])

    assert inputs == ["hé\ufeffllo\r\n", "hello"]


@pytest.mark.parametrize("text_only", [False, True])
def test_stdin_ignores_only_one_leading_bom(monkeypatch, inputs, text_only):
    text = "\ufeff\ufeffhello"
    stdin = StringIO(text) if text_only else TextIOWrapper(BytesIO(text.encode()))
    monkeypatch.setattr(cli.sys, "stdin", stdin)
    cli.main(["-", "-t", "gpt-4o"])
    assert inputs == ["\ufeffhello"]


def test_stdin_is_utf8_even_with_a_different_locale(monkeypatch, inputs):
    text = "ନମସ୍କାର\r\n"
    with TextIOWrapper(BytesIO(text.encode("utf-8")), encoding="cp1252") as stdin:
        monkeypatch.setattr(cli.sys, "stdin", stdin)
        cli.main(["-", "-t", "gpt-4o"])
    assert inputs == [text]


@pytest.mark.parametrize("comparison", ["నమస్కారం\r\n", ""])
def test_comparison_stdin_is_utf8(monkeypatch, inputs, comparison):
    with TextIOWrapper(BytesIO(comparison.encode("utf-8")), encoding="cp1252") as stdin:
        monkeypatch.setattr(cli.sys, "stdin", stdin)
        cli.main(["hello", "--vs", "-", "-t", "gpt-4o"])
    assert inputs == ["hello", comparison]


def test_file_with_comparison_stdin(tmp_path, monkeypatch, inputs):
    primary = tmp_path / "original.txt"
    primary.write_bytes("hello\r\n".encode("utf-8"))
    with TextIOWrapper(BytesIO(b"comparison"), encoding="utf-8") as stdin:
        monkeypatch.setattr(cli.sys, "stdin", stdin)
        cli.main(["--file", str(primary), "--vs", "-", "-t", "gpt-4o"])
    assert inputs == ["hello\r\n", "comparison"]


def test_primary_stdin_with_comparison_file(tmp_path, monkeypatch, inputs):
    baseline = tmp_path / "comparison.txt"
    baseline.write_bytes(b"comparison\r\n")
    with TextIOWrapper(BytesIO(b"primary"), encoding="utf-8") as stdin:
        monkeypatch.setattr(cli.sys, "stdin", stdin)
        cli.main(["-", "--vs-file", str(baseline), "-t", "gpt-4o"])
    assert inputs == ["primary", "comparison\r\n"]


def test_both_inputs_cannot_use_stdin(monkeypatch, inputs, capsys):
    def unexpected_read():
        pytest.fail("stdin must not be read when both inputs request it")

    stream = SimpleNamespace(read=unexpected_read)
    monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(buffer=stream, read=unexpected_read))
    with pytest.raises(SystemExit) as error:
        cli.main(["-", "--vs", "-", "-t", "gpt-4o"])
    captured = capsys.readouterr()
    assert error.value.code == 2
    assert "both" in captured.err and "stdin" in captured.err
    assert captured.out == ""
    assert inputs == []


@pytest.mark.parametrize("args", [["-"], ["hello", "--vs", "-"]])
def test_invalid_utf8_stdin_reports_the_source(monkeypatch, inputs, capsys, args):
    with TextIOWrapper(BytesIO(b"\xff"), encoding="cp1252") as stdin:
        monkeypatch.setattr(cli.sys, "stdin", stdin)
        with pytest.raises(SystemExit) as error:
            cli.main([*args, "-t", "gpt-4o"])
    captured = capsys.readouterr()
    assert error.value.code == 2
    assert "could not read stdin as UTF-8" in captured.err
    assert captured.out == ""
    assert inputs == []


def test_comparison_stdin_help(capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["--help"])
    assert error.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "--vs VS" in help_text
    assert "another language (e.g. English) to get the tax, or '-' to read UTF-8 from stdin" in help_text


@pytest.mark.parametrize(
    "args",
    [
        ["literal", "--file", "original.txt"],
        ["literal", "--vs", "hello", "--vs-file", "translation.txt"],
    ],
)
def test_conflicting_input_sources(args, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


def test_invalid_utf8_file_reports_the_source(tmp_path, capsys):
    bad_file = tmp_path / "invalid.txt"
    bad_file.write_bytes(b"\xff")
    with pytest.raises(SystemExit) as error:
        cli.main(["-f", str(bad_file)])
    assert error.value.code == 2
    assert f"could not read {bad_file} as UTF-8" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("args", "columns", "values"),
    [
        ([], ["tokens"], ["4"]),
        (["--vs", "ab"], ["tokens", "vs", "tax"], ["4", "2", "2.00x"]),
        (["--vs", ""], ["tokens", "vs", "tax"], ["4", "0", "-"]),
    ],
)
def test_table_output(inputs, capsys, args, columns, values):
    cli.main(["abcd", "-t", "gpt-4o", *args])
    header, row = capsys.readouterr().out.splitlines()
    assert header.split() == ["tokenizer", *columns]
    assert row.split() == [*cli.resolve("gpt-4o").split(), *values]



def test_bench_help_does_not_start_benchmark(monkeypatch, capsys):
    def unexpected_bench(_parser):
        pytest.fail("bench --help must not start the benchmark")

    monkeypatch.setattr(cli, "_bench", unexpected_bench)
    with pytest.raises(SystemExit) as error:
        cli.main(["bench", "--help"])

    assert error.value.code == 0
    assert "usage: tokentax bench" in capsys.readouterr().out.lower()


def test_bench_rejects_unknown_options(monkeypatch, capsys):
    def unexpected_bench(_parser):
        pytest.fail("invalid bench options must not start the benchmark")

    monkeypatch.setattr(cli, "_bench", unexpected_bench)
    with pytest.raises(SystemExit) as error:
        cli.main(["bench", "--unknown-option"])

    assert error.value.code == 2
    assert "unrecognized arguments: --unknown-option" in capsys.readouterr().err


@pytest.mark.parametrize("dependency", ["matplotlib", "pandas"])
def test_bench_reports_missing_optional_dependencies(monkeypatch, capsys, dependency):
    package = sys.modules["tokentax"]
    monkeypatch.delitem(sys.modules, "tokentax.plots", raising=False)
    monkeypatch.delattr(package, "plots", raising=False)
    monkeypatch.setitem(sys.modules, dependency, None)

    with pytest.raises(SystemExit) as error:
        cli.main(["bench"])

    captured = capsys.readouterr()
    assert error.value.code == 2
    assert "benchmark dependencies are missing" in captured.err
    assert "trailtax[bench]" in captured.err
