"""Check of finding 6 on Hinglish typed by people. The plan is in docs/hinglish-study.md.

    python -m tokentax.hinglish           # writes results/hinglish.csv; needs pandas and pyarrow
"""

import csv
import hashlib
import re
import sys
import urllib.request
from pathlib import Path

from . import data, measure, tokenizers

REVISION = "19796c6fb32020154cb2745d48704fa73e29b17d"
URL = f"https://huggingface.co/datasets/festvox/cmu_hinglish_dog/resolve/{REVISION}/data/"
SPLITS = ("train", "validation", "test")

# A word-final short "a" after a consonant, in a word that has another vowel: "aba", "ghara", not "na".
_FINAL_SCHWA = re.compile(r"(?<=[aeiouAEIOU])([^\W\daeiouAEIOU_]+)a\b")


def drop_final_schwa(itrans: str) -> str:
    """"aba ghara" -> "ab ghar". Runs before lowercasing, while ITRANS still writes the long vowel as "A"."""
    return _FINAL_SCHWA.sub(r"\1", itrans)


def romanize_like_typed(text: str) -> str:
    from indic_transliteration import sanscript

    return drop_final_schwa(sanscript.transliterate(text, sanscript.DEVANAGARI, sanscript.ITRANS)).lower()


def clean_pairs(pairs) -> list[tuple[str, str]]:
    """(English, Hinglish) without empty sides and exact repeats, in order."""
    stripped = ((en.strip(), hi.strip()) for en, hi in pairs)
    return list(dict.fromkeys(p for p in stripped if all(p)))


def load_typed() -> tuple[list[tuple[str, str]], str]:
    """The typed pairs, and a hash of the files they came from."""
    import pandas as pd

    folder = data.CACHE / f"cmu_hinglish_dog-{REVISION[:8]}"
    folder.mkdir(parents=True, exist_ok=True)
    pairs, digest = [], hashlib.sha256()
    for split in SPLITS:
        path = folder / f"{split}.parquet"
        if not path.exists():
            part = path.with_suffix(".part")
            urllib.request.urlretrieve(f"{URL}{split}-00000-of-00001.parquet", part)
            part.rename(path)
        digest.update(path.read_bytes())
        pairs += [(t["en"], t["hi_en"]) for t in pd.read_parquet(path)["translation"]]
    return clean_pairs(pairs), digest.hexdigest()


def run(out: Path) -> list[dict]:
    typed, digest = load_typed()
    english, hindi = data.load("eng_Latn"), data.load("hin_Deva")
    texts = {
        "typed by people (chat)": ([hi for _, hi in typed], [en for en, _ in typed]),
        "machine, final a dropped (FLORES)": ([romanize_like_typed(s) for s in hindi], english),
        "machine, as in finding 6 (FLORES)": ([data.romanize_hindi(s) for s in hindi], english),
        "Devanagari (FLORES)": (hindi, english),
    }
    print(f"{len(typed)} typed pairs, sha256 {digest[:16]}", file=sys.stderr)
    rows = []
    for name in tokenizers.TOKENIZERS:
        tok = tokenizers.get(name)
        for text, (hinglish, base) in texts.items():
            counts, base_counts = (measure.token_counts(tok.encode, t) for t in (hinglish, base))
            lo, hi = measure.bootstrap_ci(counts, base_counts)
            rows.append({
                "tokenizer": name,
                "text": text,
                "pairs": len(counts),
                "tax": round(measure.tax(counts, base_counts), 4),
                "ci_low": round(lo, 4),
                "ci_high": round(hi, 4),
            })
        print(f"done {name}", file=sys.stderr)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    run(Path("results/hinglish.csv"))
