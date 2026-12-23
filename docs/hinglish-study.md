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
