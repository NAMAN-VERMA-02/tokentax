# Troubleshooting

This page covers the problems people most often hit when installing tokentax, measuring their own text or rerunning the benchmark. For the method and the headline findings, see the [README](../README.md).

## The `tokentax` command is not found

Install from the repository, then check that the environment where you installed it is the one your shell is using:

```bash
pip install git+https://github.com/NAMAN-VERMA-02/tokentax
tokentax --help
```

If you use a virtual environment, activate it before running the command. If `pip` and `python` point at different environments, install with `python -m pip install ...` so that the package and the interpreter match.

## My result does not match the table

Check these first:

- The published numbers come from the FLORES-200 `devtest` split, with 1012 sentences per language. A single sentence can differ a lot from the language average.
- The tax is relative to English with the same tokenizer. Comparing a Hindi count from one tokenizer with an English count from another gives a meaningless ratio.
- Script matters. The README notes cases where the same language is measured in two scripts, and where Hinglish chat text is not like for like with FLORES news sentences. See the [Hinglish study](hinglish-study.md) before comparing those numbers.
- Check the `[UNK]` rate. A tokenizer can look cheap because it drops text as unknown tokens. tokentax tracks the `[UNK]` rate for every cell and flags those cells, and a language is excluded from the shared language chart if any tokenizer has a missing result or more than 5 percent `[UNK]` tokens for it.

## A language or tokenizer is missing from a chart

That is usually deliberate. The average tax chart uses the shared language set, so a language is left out of every bar when one tokenizer has no result for it or too many `[UNK]` tokens. The heatmap still shows those cells. Check `results/results.csv` for the underlying row before reporting a missing value as a bug.

## Rerunning the benchmark gives different numbers

Use `tokentax bench` as documented in the README and compare against `results/results.csv`. Small differences can come from a different tokenizer version, a different dataset split or a changed language list. Include your Python version, the tokentax commit, the exact command and the rows that differ when you report it. Every tax in the published table has a 95 percent bootstrap interval, so a difference inside that interval is not by itself a contradiction.

## Text encoding looks wrong in the terminal

Save the input as UTF-8 and check that your terminal is using a UTF-8 locale. Quote the text argument so that the shell does not split it, and use the `--vs` option for the English reference text as shown in the README example.

## Still stuck

Open an issue with your operating system, Python version, tokentax version or commit, the exact command, a small input text, the output you got and the output you expected. Remove private text before posting.
