"""Watermark one ELF-B sample and detect it from the published string. See README.md for setup."""
import argparse
import os
import random
import sys

import torch
from transformers import AutoTokenizer, T5EncoderModel

from watermark import alignment_test, plain_test, watermarked_noise

LENGTH, DIM = 256, 512  # canvas positions, T5-small width


def load_elf(src):
    """ELF-B with its released weights and default sampler settings (github.com/lillian039/ELF, branch pytorch_elf)."""
    src = os.path.abspath(src)
    sys.path.insert(0, src)
    from configs.config import load_config_from_yaml
    from modules.model import ELF_models
    from utils.checkpoint_utils import _download_hf_checkpoint, _restore_checkpoint
    cwd = os.getcwd()
    os.chdir(os.path.dirname(src))  # ELF resolves its config paths relative to the repository root
    config = load_config_from_yaml("src/configs/training_configs/train_owt_ELF-B.yml")
    os.chdir(cwd)
    config.use_bf16 = False
    model = ELF_models[config.model](
        text_encoder_dim=DIM, max_length=LENGTH, num_time_tokens=config.num_time_tokens,
        num_self_cond_cfg_tokens=config.num_self_cond_cfg_tokens, vocab_size=32100,
        num_model_mode_tokens=config.num_model_mode_tokens, bottleneck_dim=config.bottleneck_dim)
    ckpt = _restore_checkpoint(_download_hf_checkpoint("embedded-language-flows/ELF-B-owt-torch"))
    model.load_state_dict(ckpt.get("ema_params1") or ckpt["params"])
    return model.eval(), config


@torch.no_grad()
def generate(model, config, tok, noise, seed):
    """ELF's own stochastic sampler, unchanged. The only input we control is the initial noise."""
    from types import SimpleNamespace
    from utils.generation_utils import _generate_samples_single_batch
    from utils.sampling_utils import get_sampling_steps
    dev = next(model.parameters()).device
    torch.manual_seed(seed)
    times = get_sampling_steps(64, "logit_normal", config.denoiser_p_mean, config.denoiser_p_std, device=dev)
    z = _generate_samples_single_batch(
        model, torch.Generator().manual_seed(seed), noise[None].to(dev) * config.denoiser_noise_scale, times, None, None,
        config, SimpleNamespace(sampling_method="sde", sde_gamma=1.0), cfg_scale=1.0, self_cond_cfg_scale=3.0).float()
    t1, scale = torch.ones(1, device=dev), torch.full((1,), 3.0, device=dev)
    _, logits = model(torch.cat([z, torch.zeros_like(z)], -1), t1, deterministic=True, self_cond_cfg_scale=scale,
                      decoder_step_active=True)  # ELF's decoder head at t = 1
    ids = logits.argmax(-1)[0].tolist()
    ids = ids[: ids.index(tok.eos_token_id)] if tok.eos_token_id in ids else ids
    return tok.decode(ids, skip_special_tokens=True)


@torch.no_grad()
def embed_text(text, tok, encoder):
    """All the detector needs from the model family: T5 states of the published string."""
    ids = tok(text, return_tensors="pt", truncation=True, max_length=LENGTH).input_ids
    return encoder(ids).last_hidden_state[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--elf_src", default="../ELF/src")
    ap.add_argument("--key", default="generation-0001")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    tok, encoder = AutoTokenizer.from_pretrained("t5-small"), T5EncoderModel.from_pretrained("t5-small").eval()
    model, config = load_elf(args.elf_src)
    model.to("cuda" if torch.cuda.is_available() else "cpu")

    g = torch.Generator().manual_seed(args.seed)
    marked = generate(model, config, tok, watermarked_noise(args.key, LENGTH, DIM, g), args.seed)
    plain = generate(model, config, tok, torch.randn(LENGTH, DIM, generator=g), args.seed + 1)
    rng = random.Random(args.seed)
    edited = " ".join(w for w in marked.split() if rng.random() > 0.1)

    print("watermarked text:", marked[:300], "...\n")
    print(f"{'text':<34}{'key':<18}{'plain Z':>8}{'p (bound)':>12}{'alignment':>11}{'p (1000 keys)':>15}")
    for name, text, key in (("watermarked", marked, args.key), ("watermarked, 10% words deleted", edited, args.key),
                            ("watermarked", marked, "some-other-key"), ("not watermarked", plain, args.key)):
        h = embed_text(text, tok, encoder)
        (z, p), (s, q) = plain_test(h, key, LENGTH), alignment_test(h, key, LENGTH)
        print(f"{name:<34}{key:<18}{z:>8.2f}{p:>12.1e}{s:>11.1f}{q:>15.3f}")
