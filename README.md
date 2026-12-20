# Weekend papers

Small research projects I did for fun, mostly to find out how far agentic research with AI gets. Each folder has a paper
and, where useful, a minimal code example.

Nothing here is peer reviewed. AI agents did a substantial part of the work, so read it with the suspicion you would give
any paper found on GitHub.

## Projects

### [diffusion-watermark](diffusion-watermark/): Distortion-Free Watermarks for Diffusion Language Models

Continuous diffusion language models turn random noise into text. If a secret key decides the signs of that noise, the
published text still carries a trace of the key. Anyone with the key can find it using only a small text encoder, without
running the diffusion model. With a fresh random key, each text has the same distribution as ordinary model output.

- **What works:** on 256-token texts from ELF-B, the detector separates watermarked from unwatermarked text with 0.995 AUC,
  and it still finds 87% of texts after 10% of the words are deleted (at 1% false positives, default sampler).
- **What does not:** paraphrasing removes most of the signal in texts this short. Every text needs its own key, and
  searching 100,000 keys lowers the 87% to 36%.
- **In the folder:** the paper and a two-file example that generates and detects a watermarked text.
