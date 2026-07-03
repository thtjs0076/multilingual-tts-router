# Multilingual TTS Front-End Language Router

I built this as an extension of a language ID model I originally wrote for UC Berkeley's CS188. The original just answered one question — given a word, what language is it? This version wraps that same model into a full TTS pipeline: it takes a sentence, figures out the language of each token, picks an Azure voice, and outputs SSML.

**Token accuracy: 82.8% on a 500-word held-out test set across 5 languages. The confidence-based fallback kicks in on about 1 in 3 inputs.**

---

## Results

### Token-Level Accuracy (held-out test set, n=500)

| Language | Accuracy |
|----------|----------|
| Finnish  | 94.0%    |
| Spanish  | 92.0%    |
| English  | 80.0%    |
| Polish   | 76.0%    |
| Dutch    | 72.0%    |
| **Overall** | **82.8%** |

- Dev accuracy: 85.0%
- Mean token confidence: 73.1%
- Fallback threshold: 0.60 — about 33% of sentence inputs trigger it

> These numbers are from a 500-word held-out test set (100 words per language) and are best read as a directional baseline rather than a precise benchmark. The per-language gaps are consistent enough to indicate real differences in difficulty, but the absolute values carry uncertainty at this sample size.

**Why is English lower than Finnish and Spanish?**
Finnish and Spanish have distinctive character patterns that rarely overlap with other languages in the training set. English is full of short, common tokens — `"a"`, `"to"`, `"in"`, `"is"` — that appear in multiple languages and carry almost no language-specific signal at the character level. Dutch sits lowest for the same reason, compounded by orthographic overlap with English and German.

### Routing Examples

**Clean case — high confidence, correct routing:**
```
"buenos días, bienvenido"
→ Spanish (conf: 0.93) → es-ES-ElviraNeural   [no fallback]
```

**Fallback case — low confidence prevents wrong voice:**
```
"thuis in mijn project"   (Dutch)
→ tokens voted: English, Finnish, Dutch, English
→ majority: English (conf: 0.44) → below threshold
→ fallback: en-US-AvaMultilingualNeural   [wrong voice avoided]
```

The second example shows what the fallback is actually for. The text is Dutch, but the model majority-voted English because `"thuis"` and `"project"` both pattern-matched to English characters. Without the fallback, the pipeline would have confidently routed Dutch text to an English voice. Low confidence caught it and sent it to the multilingual fallback voice instead.

---

## How It Works

```text
raw text
   → normalization and tokenization
   → per-token language prediction (char-RNN, 5 languages)
   → sentence-level aggregation (majority vote + mean confidence)
   → voice routing (threshold: 0.60)
   → SSML with per-token <lang> tags
```

For something like `"Hola team, review this today"`, each token gets its own language prediction. The routing layer then looks at the overall picture to pick a primary voice, and the SSML layer wraps any cross-language tokens in `<lang>` tags so the TTS engine handles pronunciation correctly.

---

## Project Structure

```text
src/
  data/          # dataset loading and character encoding
  models/        # character-level RNN (hidden: 256, vocab: 47 chars)
  training/      # training loop and checkpoint saving
  inference/     # word- and token-level prediction
  routing/       # language-to-locale and voice selection
  ssml/          # SSML generation
  pipeline/      # end-to-end and batch runners
  utils/         # loss, label maps, and preprocessing
artifacts/
  checkpoints/   # trained model weights
examples/
  sample_inputs.txt
  outputs/       # saved JSON results
```

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Training

```bash
python3 -m src.training.train_langid
```

Trains the character-level RNN and saves the best checkpoint (by dev accuracy) to `artifacts/checkpoints/char_rnn_langid.pt`.

## Running the Pipeline

```bash
python3 -m src.pipeline.run_pipeline --text "Hola team, review this today"
```

Prints a JSON with the sentence prediction, confidence score, selected locale and voice, per-token probabilities, fallback flag, and SSML.

```bash
python3 -m src.pipeline.run_examples
```

Runs all prepared examples and saves the results to `examples/outputs/`.

---

## Why I Made Certain Choices

**Token-level instead of sentence-level ID**
If you classify the whole sentence at once, you lose all the mixed-language signal. The goal wasn't just to identify the language—it was to preserve pronunciation quality in multilingual TTS.\
By predicting each token separately, I can wrap only the foreign-language words with `<lang>` tags in SSML. That allows the TTS engine to pronounce those words correctly while keeping a single, natural-sounding voice for the rest of the sentence.

For example, one voice can naturally read `"mi proyecto is done"` without switching voices mid-sentence.

**Confidence-based fallback**
Words like `"a"`, `"mi"`, and `"to"` exist in multiple languages. When the model is uncertain, it's usually right to be uncertain — forcing a prediction in those cases just increases the chance of the wrong accent. The fallback at 0.60 means roughly 1 in 3 inputs goes to a safe multilingual voice instead of a potentially wrong language-specific one. The `"thuis in mijn project"` example above shows this working as intended.

**Majority vote for sentence aggregation**
It's easy to audit. You can look at any output and immediately see which tokens voted for which language and why the sentence-level call went the way it did.

---

## Limitations & What's Next

V1 covers 5 languages (English, Spanish, Finnish, Dutch, Polish). The main known weaknesses:

- Dutch and Polish accuracy (72–76%) reflects character-level overlap with other languages on short tokens
- Sentence confidence is an average of token confidences — not calibrated, so the 0.60 threshold is a reasonable rule of thumb rather than a statistically grounded cutoff

For V2, the main things I want to add:
- Korean + Korean-English code-switching, which is the actual use case I had in mind from the start
- Proper confidence calibration (Platt scaling or temperature scaling)
- Sentence-level routing evaluation on real speech data, not just token accuracy
- A head-to-head comparison with XLM-R on the same test set, so I know whether the added complexity is actually worth it

---

## What I Took Away From This

The thing that surprised me most was how different "model accuracy" and "usable system" turned out to be. 82.8% token accuracy sounds reasonable, but it doesn't tell you much about whether the routing decisions are actually good — because sentence aggregation, the fallback logic, and SSML formatting all introduce their own failure modes on top of whatever the model gets wrong. Building the full pipeline end-to-end was what made those gaps visible.
