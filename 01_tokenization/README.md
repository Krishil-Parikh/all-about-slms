# Module 01 · Tokenization

This module builds a byte-level BPE tokenizer from first principles, then ships it as a tested, versioned file. Everything is written from scratch in pure Python and NumPy, with no tokenizer libraries.

Before starting, it helps to have done [Module 00](../00_introduction/), especially [`02_tokenization.ipynb`](../00_introduction/02_tokenization.ipynb), which introduces word-level BPE on a toy corpus.

## Lessons

| # | Notebook | What you build |
|:-:|:--|:--|
| 00 | [Tokenizer fundamentals](00_tokenizer_fundamentals.ipynb) | Unicode code points and graphemes, a UTF-8 encoder and decoder written from the bit rules, normalization forms, character, word and byte tokenizers behind one interface, the round-trip contract, compression metrics, the multilingual "tokenization tax", GPT-2-style pre-tokenization, safe special tokens, and what vocabulary size costs a small model |
| 01 | [Byte Pair Encoding](01_byte_pair_encoding.ipynb) | Byte-level BPE training, encoding and decoding, a proof that encoding replays training, property tests on random Unicode, tokens that are not valid UTF-8 and streaming decode, pre-tokenized training, a 20× faster trainer (incremental counts + lazy heap) verified to learn identical merges, compression vs vocabulary size, and an encoding cache |
| 02 | [Train your own tokenizer](02_train_your_own_tokenizer.ipynb) | An `SLMTokenizer` class with requirements, special tokens (safe by default), a 7-test suite, evaluation against baselines on held-out and out-of-domain text, under-trained token detection, grouped vs split digits, save/load as JSON with a tamper-detecting fingerprint, and a `uint16` token stream ready for training |
| 03 | Vocabulary experiments | *Coming next* |

## Data

These notebooks need no downloads. They train on text that is already in this repository:

- **training:** the markdown (and, in notebook 02, the code cells) of the Module 00 notebooks
- **held-out:** `intro-to-slms.md`, and in notebook 02 also the Module 01 notebooks 00 and 01

Because the corpus is the course itself, the results are fully reproducible. Note that if you edit those notebooks, the learned merges will change slightly.

## Output

Notebook 02 writes `tokenizer/slm_tokenizer.json`: a 2,048-token byte-level BPE tokenizer with split digits and four special tokens (`<|endoftext|>`, `<|pad|>`, `<|user|>`, `<|assistant|>`). The file stores its format version, the pre-tokenization pattern, the ordered merges, the special-token IDs and a SHA-256 fingerprint. `SLMTokenizer.load` refuses a file whose fingerprint does not match.

## Setup

These notebooks use the same environment as Module 00 (NumPy, Pandas, Matplotlib):

```bash
pip install -r 00_introduction/requirements.txt
jupyter lab
```

Every notebook runs in a few seconds on a laptop CPU.

## Folder contents

```text
01_tokenization/
├── 00_tokenizer_fundamentals.ipynb
├── 01_byte_pair_encoding.ipynb
├── 02_train_your_own_tokenizer.ipynb
├── tokenizer/
│   └── slm_tokenizer.json      # written by 02
└── README.md
```
