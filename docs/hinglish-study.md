# Does human-typed Hinglish cost what finding 6 says?

Written and committed before the numbers below were computed.

## Why
Finding 6 in the README says romanized Hindi costs about 2× English on every tokenizer (1.88 to
2.30), and more than Devanagari on GPT-4o. Its text is machine output: FLORES Hindi, transliterated
with ITRANS, which writes "aba" where people type "ab". On 2026-12-08 AIM Research published 1.36×
for GPT-4o on Hinglish typed by people, below its Devanagari figure of 1.57×. So the finding may
describe the transliterator and not Hinglish. I had read their numbers before writing this, so this
is a check of a known result with separate code, not a blind prediction.

## Data
* **Typed by people:** `festvox/cmu_hinglish_dog` (CMU Document Grounded Conversations, English and
  Hinglish pairs; CC BY-SA 3.0), revision `19796c6fb32020154cb2745d48704fa73e29b17d`, all three splits. Exact duplicate pairs and pairs
  with an empty side are dropped. Nothing else is filtered.
* **Control:** the same FLORES sentences as finding 6, with one rule added: a word-final short "a"
  is dropped when at least one vowel comes before it. Same meaning and genre as the current row, so a
  change here comes from spelling alone.

## Measure
Tax = tokens(Hinglish) / tokens(English) over the whole set, 95% bootstrap interval over pairs
(1000 draws, seed 0), for the ten tokenizers in the table.

## Decisions, fixed now
1. If the upper end of GPT-4o's interval on typed Hinglish is below 1.5585 (the lower end of its
   Devanagari interval), the claim that Hinglish costs more than Devanagari on GPT-4o is withdrawn.
2. If fewer than half of the tokenizers land inside 1.88 to 2.30, "about 2× on every tokenizer" is
   withdrawn.
3. Otherwise the finding stays and this check is reported next to it.

## What this cannot show
The two texts differ in genre: FLORES is news and travel writing, this is chat about films with many
English words in it. A lower tax can come from that mix as well as from spelling. Typed Hinglish and
Devanagari are never compared on the same sentences here. Lines of one conversation are treated as
independent, so the intervals are somewhat too narrow.

---

# Results (2026-12-23)

Run once with `python -m tokentax.hinglish` at the plan above. 9,325 typed pairs after cleaning.
Raw: [results/hinglish.csv](../results/hinglish.csv).

| Tokenizer | Typed by people | Machine, final a dropped | Machine, as in finding 6 | Devanagari |
|---|---|---|---|---|
| GPT-4 (cl100k) | 1.46 [1.45, 1.47] | 2.00 [1.98, 2.02] | 2.13 [2.10, 2.15] | 4.76 [4.70, 4.81] |
| GPT-4o (o200k) | 1.36 [1.35, 1.37] | 1.82 [1.80, 1.84] | 1.91 [1.89, 1.93] | 1.57 [1.56, 1.59] |
| Llama 3 | 1.45 [1.44, 1.46] | 1.97 [1.95, 1.99] | 2.09 [2.07, 2.11] | 2.52 [2.49, 2.55] |
| Gemma 2 | 1.31 [1.30, 1.32] | 1.83 [1.81, 1.85] | 1.93 [1.91, 1.95] | 1.86 [1.84, 1.88] |
| Qwen 2.5 | 1.46 [1.45, 1.47] | 1.99 [1.96, 2.01] | 2.10 [2.08, 2.13] | 4.42 [4.36, 4.47] |
| DeepSeek-V3 | 1.44 [1.44, 1.45] | 1.98 [1.96, 2.00] | 2.09 [2.07, 2.11] | 2.80 [2.76, 2.82] |
| Mistral Nemo | 1.41 [1.40, 1.42] | 1.90 [1.88, 1.92] | 2.01 [1.99, 2.03] | 1.80 [1.78, 1.82] |
| Phi-4 | 1.46 [1.45, 1.47] | 2.00 [1.98, 2.02] | 2.13 [2.10, 2.15] | 4.76 [4.70, 4.81] |
| Sarvam-1 | 1.66 [1.65, 1.67] | 2.17 [2.15, 2.20] | 2.30 [2.27, 2.32] | 1.14 [1.13, 1.16] |
| mBERT | 1.38 [1.38, 1.39] | 1.83 [1.81, 1.85] | 1.88 [1.86, 1.90] | 1.76 [1.74, 1.78] |

**Decision 1: withdrawn.** GPT-4o's interval on typed Hinglish ends at 1.367, below 1.5585.

**Decision 2: withdrawn.** 0 of 10 tokenizers land inside 1.88 to 2.30. The range is 1.31 to 1.66.

**The control.** Dropping the final "a" on the same FLORES sentences lowers GPT-4o from 1.91 to 1.82,
still above its Devanagari figure. So spelling is a small part of the gap. The rest comes from what
the text is: chat, short sentences and many English words. For formal Hindi written in Latin letters,
Devanagari may well stay cheaper on GPT-4o. This study cannot settle that.

**Not independently labelled or reviewed.** The GPT-4o figure matches AIM Research's 1.36×, which used
the same source with its own cleaning (9,448 pairs).
