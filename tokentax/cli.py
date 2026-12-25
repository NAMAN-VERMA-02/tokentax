"""tokentax "मेरा नाम नमन है" --vs "my name is naman"
tokentax "some text" -t gpt-4o,sarvam
tokentax bench          # rerun the full FLORES study + charts
"""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from . import tokenizers

BENCH_INSTALL_COMMAND = (
    'python -m pip install "trailtax[bench] @ git+https://github.com/NAMAN-VERMA-02/tokentax"'
)


def resolve(query: str) -> str:
    """Exact name, or a unique case-insensitive substring of one ("sarvam" -> "Sarvam-1")."""
    if query in tokenizers.TOKENIZERS:
        return query
    hits = [n for n in tokenizers.TOKENIZERS if query.lower() in n.lower()]
    if len(hits) != 1:
        raise SystemExit(f"'{query}' matches {hits or 'nothing'}; known: {', '.join(tokenizers.TOKENIZERS)}")
    return hits[0]


def count(text: str, vs: str | None, names: list[str]) -> list[tuple[str, int, int | None]]:
    out = []
    for name in names:
        tok = tokenizers.get(name)
        out.append((name, len(tok.encode(text)), len(tok.encode(vs)) if vs is not None else None))
    return out


def read_file(path: Path, parser: argparse.ArgumentParser) -> str:
    try:
        # Keep line endings intact because they can affect token counts.
        with path.open(encoding="utf-8-sig", newline="") as source:
            return source.read()
    except (OSError, UnicodeError) as exc:
        parser.error(f"could not read {path} as UTF-8: {exc}")


def read_stdin(parser: argparse.ArgumentParser) -> str:
    try:
        # Decode piped bytes independently of the terminal's locale.
        stream = getattr(sys.stdin, "buffer", None)
        if stream is None:
            return sys.stdin.read().removeprefix("\ufeff")
        return stream.read().decode("utf-8-sig")
    except (OSError, UnicodeError) as exc:
        parser.error(f"could not read stdin as UTF-8: {exc}")


def _bench(parser: argparse.ArgumentParser) -> None:
    try:
        from . import measure, plots
    except ModuleNotFoundError as exc:
        if exc.name in {"matplotlib", "numpy", "pandas"}:
            parser.error(
                "benchmark dependencies are missing; install them with: "
                f"{BENCH_INSTALL_COMMAND}"
            )
        raise

    csv = Path("results/results.csv")
    artifacts = (
        csv,
        csv.with_name("heatmap.png"),
        csv.with_name("by_tokenizer.png"),
        Path("docs/results.json"),
        Path("docs/sample.json"),
    )
    try:
        # Stage on the destination filesystem, and publish only after generation succeeds.
        with TemporaryDirectory(prefix=".tokentax-bench-", dir=".") as staging:
            stage = Path(staging)
            measure.run(stage / csv, strict=True)
            plots.main(stage / csv, docs_dir=stage / "docs")
            if not all((stage / artifact).is_file() for artifact in artifacts):
                raise RuntimeError("one or more benchmark artifacts are missing")
            for parent in {artifact.parent for artifact in artifacts}:
                parent.mkdir(exist_ok=True)
            for artifact in artifacts:
                (stage / artifact).replace(artifact)
    except (OSError, RuntimeError) as exc:
        raise SystemExit(f"benchmark failed: {exc}") from None

    print(f"wrote {csv}, charts in {csv.parent}/, and JSON files in docs/")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["bench"]:
        bench_parser = argparse.ArgumentParser(
            prog="tokentax bench",
            description="Rerun the full FLORES-200 study and redraw its charts.",
            epilog=f"Install benchmark dependencies with: {BENCH_INSTALL_COMMAND}",
        )
        bench_parser.parse_args(argv[1:])
        _bench(bench_parser)
        return

    p = argparse.ArgumentParser(prog="tokentax", description="Count tokens for your text across LLM tokenizers.")
    original = p.add_mutually_exclusive_group(required=True)
    original.add_argument("text", nargs="?", help="literal text, or '-' to read UTF-8 from stdin")
    original.add_argument("-f", "--file", type=Path, help="read the text from a UTF-8 file")
    comparison = p.add_mutually_exclusive_group()
    comparison.add_argument("--vs", help="the same text in another language (e.g. English) to get the tax, or '-' to read UTF-8 from stdin")
    comparison.add_argument("--vs-file", type=Path, help="read the comparison text from a UTF-8 file")
    p.add_argument("--json", action="store_true", help="print token counts as JSON")
    p.add_argument("-t", "--tokenizers", help="comma-separated names or fragments (default: all)")
    a = p.parse_args(argv)
    if a.text == "-" and a.vs == "-":
        p.error("both text and --vs cannot read from stdin")
    names = [resolve(q.strip()) for q in a.tokenizers.split(",")] if a.tokenizers else list(tokenizers.TOKENIZERS)

    text = a.text
    if a.file is not None:
        text = read_file(a.file, p)
    elif text == "-":
        text = read_stdin(p)
    vs = read_file(a.vs_file, p) if a.vs_file is not None else a.vs
    if a.vs == "-":
        vs = read_stdin(p)

    rows = count(text, vs, names)
    if a.json:
        print(json.dumps([
            {"tokenizer": name, "tokens": n, "vs_tokens": m, "tax": n / m if m else None}
            for name, n, m in rows
        ]))
        return

    width = max(map(len, names))
    print(f"{'tokenizer':<{width}}  tokens" + ("  vs   tax" if vs is not None else ""))
    for name, n, m in rows:
        line = f"{name:<{width}}  {n:>6}"
        if m is not None:
            line += f"  {m:>4}  {n / m:.2f}x" if m else f"  {m:>4}     -"
        print(line)


if __name__ == "__main__":
    main()
