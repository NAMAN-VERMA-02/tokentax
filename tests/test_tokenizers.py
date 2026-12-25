import json

import tokenizers as hf

from tokentax import tokenizers

CLS = {"SpecialToken": {"id": "[CLS]", "type_id": 0}}
TINY = {
    "version": "1.0",
    "added_tokens": [],
    "pre_tokenizer": {"type": "Whitespace"},
    "post_processor": {
        "type": "TemplateProcessing",
        "single": [CLS, {"Sequence": {"id": "A", "type_id": 0}}],
        "pair": [CLS, {"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 0}}],
        "special_tokens": {"[CLS]": {"id": "[CLS]", "ids": [1], "tokens": ["[CLS]"]}},
    },
    "model": {"type": "WordLevel", "vocab": {"[UNK]": 0, "[CLS]": 1, "hello": 2, "world": 3}, "unk_token": "[UNK]"},
}


def test_get_works_with_the_installed_tokenizers_library(monkeypatch):
    """Only the download is replaced: a new version of the library without our methods has to fail here."""
    real = hf.Tokenizer

    class Local:
        @staticmethod
        def from_pretrained(ident):
            return real.from_str(json.dumps(TINY))

    monkeypatch.setattr(hf, "Tokenizer", Local)
    monkeypatch.setitem(tokenizers.TOKENIZERS, "tiny", ("hf", "local/tiny"))
    tokenizers.get.cache_clear()
    tiny = tokenizers.get("tiny")
    tokenizers.get.cache_clear()

    assert tiny.vocab_size == 4
    assert tiny.unk_id == 0
    assert tiny.encode("hello world") == [2, 3]  # without [CLS]
    assert tiny.encode("hello नमस्ते") == [2, 0]
