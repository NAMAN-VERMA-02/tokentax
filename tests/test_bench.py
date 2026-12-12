from pathlib import Path

import pytest

from tokentax import cli, data, measure, plots, tokenizers


ARTIFACTS = (
    "results/results.csv",
    "results/heatmap.png",
    "results/by_tokenizer.png",
    "docs/results.json",
    "docs/sample.json",
)


@pytest.fixture
def benchmark(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(data, "LANGUAGES", {"English": "en", "Hindi": "hi"})
    monkeypatch.setattr(
        data, "load", lambda code: ["one two" if code == "en" else "one two three"] * 30
    )
    monkeypatch.setattr(tokenizers, "TOKENIZERS", {"Working": None, "Offline": None})

    def get(name):
        if name == "Offline":
            raise OSError("fixture: cannot load tokenizer")
        return tokenizers.Tokenizer(name, 100, str.split)

    monkeypatch.setattr(tokenizers, "get", get)
    for name in ARTIFACTS:
        path = Path(name)
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"previous successful run")
    return tmp_path


def test_bench_does_not_replace_artifacts_on_tokenizer_failure(benchmark):
    with pytest.raises(SystemExit, match="Offline.*cannot load tokenizer"):
        cli.main(["bench"])

    assert all(Path(name).read_bytes() == b"previous successful run" for name in ARTIFACTS)
    assert not list(benchmark.glob(".tokentax-bench-*"))


def test_measure_keeps_previous_csv_if_every_tokenizer_is_unavailable(benchmark):
    path = Path("results/results.csv")
    with pytest.raises(RuntimeError, match="no tokenizers"):
        measure.run(path, tokenizer_names=["Offline"])
    assert path.read_bytes() == b"previous successful run"


def test_bench_does_not_replace_artifacts_on_late_export_failure(benchmark, monkeypatch):
    monkeypatch.setattr(tokenizers, "TOKENIZERS", {"Working": None})

    def fail_export(*args, **kwargs):
        raise OSError("fixture: failed to write sample")

    monkeypatch.setattr(plots, "export_sample", fail_export)
    with pytest.raises(SystemExit, match="failed to write sample"):
        cli.main(["bench"])

    assert all(Path(name).read_bytes() == b"previous successful run" for name in ARTIFACTS)
    assert not list(benchmark.glob(".tokentax-bench-*"))


def test_bench_publishes_every_artifact_on_success(benchmark, monkeypatch):
    monkeypatch.setattr(tokenizers, "TOKENIZERS", {"Working": None})
    cli.main(["bench"])

    assert all(Path(name).read_bytes() != b"previous successful run" for name in ARTIFACTS)
    assert Path("results/results.csv").read_text(encoding="utf-8").count("Working") == 2
    assert not list(benchmark.glob(".tokentax-bench-*"))
