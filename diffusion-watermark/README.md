# Minimal example: a noise watermark for continuous diffusion language models

The method from `paper.pdf` in two short files.

- `watermark.py`: the method. Keyed noise (a few lines), a plain test, and an edit-tolerant alignment test.
- `example.py`: generates one watermarked and one unwatermarked text with ELF-B and runs both tests.

## How it works

1. **Embed.** Draw the initial noise as `|g| * signs(key)`. For a fresh random key this is exactly Gaussian noise, so
   one watermarked text has the same distribution as an ordinary model sample. The sampler is not changed.
2. **Detect.** Encode the published text with the model's text encoder (T5-small for ELF) and correlate it with
   `signs(key)`. The diffusion model is not needed.
3. **Allow for edits.** Retokenization, insertions and deletions move text tokens away from their canvas positions. The
   alignment test sums the evidence over all alignments with a hidden Markov model.

## Run

Needs Python 3.10 to 3.12 and [uv](https://docs.astral.sh/uv/). Weights are downloaded on first use. A GPU is optional.

```bash
git clone -b pytorch_elf https://github.com/lillian039/ELF.git ../ELF
uv run example.py
```

Output for `--seed 0` (256 tokens):

```
text                              key                plain Z   p (bound)  alignment  p (1000 keys)
watermarked                       generation-0001      12.88     1.0e-36       49.4          0.001
watermarked, 10% words deleted    generation-0001       3.21     5.9e-03       25.2          0.001
watermarked                       some-other-key        2.27     7.7e-02        1.0          0.181
not watermarked                   generation-0001       0.10     1.0e+00       -0.7          0.326
```

`p (bound)` is the Hoeffding bound for the plain test. `p (1000 keys)` compares the key with 999 random keys, so 0.001 is
the smallest value it can take. The reference keys are random, so that column varies slightly between runs.

## Using it with your own model

```python
from watermark import watermarked_noise, plain_test, alignment_test

noise = watermarked_noise(key, length, dim)     # use as the sampler's initial Gaussian noise
h = embeddings_of(published_text)               # (tokens, dim), in the space the model denoises into
z, p = plain_test(h, key, length)
score, p = alignment_test(h, key, length)
```

It should work when the output depends on the initial noise and the clean latents point in the direction of that noise.
For LangFlow and Nemotron-Labs-Sigma-3B, `h` is a lookup in the token embedding table.

## Expected accuracy and limits

ELF-B with the ODE sampler, 256 tokens, 256 watermarked and 256 unwatermarked texts, AUC / TPR at 1% FPR:

| Text | Plain | Alignment (this folder) |
|---|---|---|
| Unedited | 0.961 / 0.82 | 0.989 / 0.90 |
| 10% of words deleted | 0.786 / 0.16 | 0.968 / 0.77 |
| 10% of words inserted | 0.849 / 0.20 | 0.979 / 0.78 |
| Paraphrased (Qwen2.5-1.5B) | 0.683 / 0.18 | 0.797 / 0.08 |

The word edits are a separate random draw from those in the paper, so the rows for 10% edits differ from the paper's. The
plain test varies most: over ten other draws its AUC after insertions was between 0.79 and 0.84.

- Detection is not perfect at 256 tokens, and paraphrased texts of this length are mostly missed at a low false positive
  rate. Longer texts are easier.
- The paper's detector also fits a model of ELF's tokenization drift. It is slightly better on unedited and lightly edited
  texts and clearly better on paraphrases (0.857 / 0.28 on the same texts).
- Rewriting that changes both the wording and the order mostly defeats detection. On 1024-token texts, the paper's detector finds
  72% of paraphrases that keep the order of the content, and 5% once their sentences are also shuffled (1% FPR).
- **Never reuse a key.** Texts that share a key can be linked without knowing it. The p-values above
  hold only for one key chosen in advance.
- **Searching many keys costs detection power.** With a fresh key per text, the detector has to search all issued keys
  unless it knows which one to test. This is the main practical limit of the method, above all for edited texts (see below).
- The p-values bound false positives. They do not show who wrote a text, and forgery attacks have not been studied.
- The key expansion (SHA-256 seeding a Philox generator) is for research. Use a cryptographic PRF in production.

Share of watermarked texts detected at 1% FPR by the number of issued keys (paper's detector, ELF-B with the default SDE
sampler, 256 tokens):

| Text | Known key | 1,000 keys | 100,000 keys |
|---|---|---|---|
| Unedited | 0.95 | 0.86 | 0.79 |
| 10% of words deleted | 0.87 | 0.52 | 0.36 |
| 10% of words inserted | 0.85 | 0.46 | 0.21 |
| Paraphrased | 0.24 | 0.04 | 0.00 |

## Citation

```bibtex
@misc{staniek2026distortionfree,
  title        = {Distortion-Free Watermarks for Diffusion Language Models},
  author       = {Staniek, Michael},
  year         = {2026},
  note         = {Not peer reviewed},
  keywords     = {watermarking, diffusion language models, flow matching, text generation}
}
```
