"""Keyed initial-noise watermark for continuous diffusion language models.

    embed :  noise = |g| * signs(key)      exactly N(0, I) for a fresh random key; the sampler is unchanged
    detect:  correlate the text's embeddings with signs(key); no diffusion model, no inversion
"""
import hashlib
import math

import numpy as np
import torch


def key_signs(key: str, length: int, dim: int) -> torch.Tensor:
    """(length, dim) pseudorandom +-1 pattern. Use a cryptographic PRF in a real deployment."""
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
    bits = np.random.Generator(np.random.Philox(seed)).integers(0, 2, size=(length, dim))
    return torch.from_numpy(bits * 2 - 1).float()


def watermarked_noise(key: str, length: int, dim: int, generator=None) -> torch.Tensor:
    """Initial noise for one generation. Use a fresh key every time: texts that share a key can be linked."""
    return torch.randn(length, dim, generator=generator).abs() * key_signs(key, length, dim)


def plain_test(h: torch.Tensor, key: str, length: int):
    """h: (n, dim) embeddings of the n text tokens. Returns (Z, p); p = exp(-Z^2 / 2) is a valid bound for any text
    written without the key (Hoeffding). Powerful only while text positions still match canvas positions."""
    signs = key_signs(key, length, h.shape[1])[: len(h)]
    z = float((h * signs).sum() / h.norm())
    return z, math.exp(-z * z / 2) if z > 0 else 1.0


def alignment_score(h: torch.Tensor, signs: torch.Tensor, rho=0.4, edit=0.05, jump=0.01) -> torch.Tensor:
    """Log-likelihood ratio summed over all alignments of text tokens to canvas rows (forward algorithm).
    signs: (keys, length, dim). The hidden state is the canvas row of the current token. From one token to the next it
    advances by 1, by 1 + d after an edit (|d| <= 3), or jumps anywhere."""
    x = torch.einsum("nd,kld->nkl", h, signs) / h.shape[1]  # correlation of every token with every key row
    x = x / (x.abs().mean((0, 2), keepdim=True) * math.sqrt(math.pi / 2))  # unit variance without the watermark
    llr = rho * x - rho**2 / 2
    length = signs.shape[1]
    steps = {1: 1 - edit, 2: .35 * edit, 0: .35 * edit, 3: .1 * edit, -1: .1 * edit, 4: .05 * edit, -2: .05 * edit}
    p = torch.full(llr.shape[1:], 0.5 / length)  # the text may start anywhere, most likely at row 0
    p[:, 0] += 0.5
    total = torch.zeros(len(p))
    for j in range(len(h)):
        if j > 0:
            q = torch.zeros_like(p)
            for d, w in steps.items():
                q[:, max(d, 0): length + min(d, 0)] += w * p[:, max(-d, 0): length - max(d, 0)]
            p = (1 - jump) * q + jump / length
            p = p / p.sum(1, keepdim=True)
        p = p * llr[j].exp()
        total += p.sum(1).log()
        p = p / p.sum(1, keepdim=True)
    return total


def alignment_test(h: torch.Tensor, key: str, length: int, n_ref=999, batch=100):
    """Edit-tolerant test. Compares the key with n_ref random keys; p = (1 + #{ref >= key}) / (n_ref + 1) is valid for any
    text written without the key, for a key chosen in advance. The smallest possible p is 1 / (n_ref + 1)."""
    import secrets
    salt = secrets.token_hex(8)
    keys = [key] + [f"reference/{salt}/{r}" for r in range(n_ref)]
    scores = torch.cat([alignment_score(h, torch.stack([key_signs(k, length, h.shape[1]) for k in keys[i:i + batch]]))
                        for i in range(0, len(keys), batch)])
    return float(scores[0]), (1 + int((scores[1:] >= scores[0]).sum())) / len(keys)
