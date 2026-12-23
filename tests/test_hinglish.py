import csv
from pathlib import Path

from tokentax import hinglish, tokenizers


def test_only_a_final_short_a_is_dropped():
    # ITRANS: "A" is the long vowel, which people do type.
    assert hinglish.drop_final_schwa("aba ghara jAnA hai") == "ab ghar jAnA hai"
    assert hinglish.drop_final_schwa("na ka, merA nAma.") == "na ka, merA nAm."


def test_pairs_lose_blanks_and_repeats_only():
    pairs = [("hi", "namaste"), (" hi ", "namaste"), ("", "x"), ("ok", " "), ("hi", "hello ji")]
    assert hinglish.clean_pairs(pairs) == [("hi", "namaste"), ("hi", "hello ji")]


def test_committed_results_cover_every_tokenizer():
    path = Path(__file__).parent.parent / "results" / "hinglish.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert {r["tokenizer"] for r in rows} == set(tokenizers.TOKENIZERS) and len(rows) == 4 * len(tokenizers.TOKENIZERS)
    assert all(float(r["ci_low"]) <= float(r["tax"]) <= float(r["ci_high"]) for r in rows)
