import pandas as pd

from tokentax.plots import bars, common_indic_mean


def frame(*rows):
    return pd.DataFrame(rows, columns=["tokenizer", "language", "tax", "unk_rate"])


def test_ranking_uses_the_same_languages_for_each_tokenizer():
    df = frame(
        ("A", "Hindi", 2.0, 0.05),
        ("A", "Odia", 3.0, 0.0),
        ("B", "Hindi", 2.2, 0.0),
        ("B", "Odia", 0.8, 0.86),
    )

    means, count = common_indic_mean(df)

    assert count == 1
    assert list(means.items()) == [("A", 2.0), ("B", 2.2)]


def test_missing_or_unknown_cells_exclude_the_language_for_all():
    df = frame(
        ("A", "Hindi", 1.0, 0.0),
        ("B", "Hindi", 2.0, 0.0),
        ("A", "Tamil", 3.0, 0.0),  # B has no row
        ("A", "Odia", 2.0, 0.0),
        ("B", "Odia", 0.5, float("nan")),  # missing loss measurement
        ("A", "French", 1.0, 0.0),
        ("B", "French", 2.0, 0.0),
    )

    means, count = common_indic_mean(df)

    assert count == 1
    assert means.to_dict() == {"A": 1.0, "B": 2.0}


def test_no_common_language_does_not_publish_a_ranking(tmp_path):
    df = frame(
        ("A", "Hindi", 1.0, 0.0),
        ("B", "Hindi", 2.0, 0.0),
        ("C", "English", 1.0, 0.0),  # C has no Indic rows at all
    )

    means, count = common_indic_mean(df)
    assert count == 0
    assert means.empty
    out = tmp_path / "bars.png"
    bars(df, out)
    assert out.read_bytes().startswith(b"\x89PNG")
