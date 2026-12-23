# Qwen3.8-Flash-Next from scratch

A readable PyTorch implementation of the Qwen3.8-Flash-Next text decoder (`qwen4_exp`), Qwen's preview of the Qwen4 architecture, in a single Jupyter notebook.

## What's inside

- **Gated DeltaNet:** linear attention, as a token loop and a chunked kernel
- **Qwen Sparse Attention (QSA):** a block indexer selects which past tokens to attend to
- **Mixture of experts:** 512 experts with top-10 routing, plus a gated shared expert
- **Gated Residual:** four parallel residual streams
- **N-gram embedding (PLE):** hashed bigram and trigram lookup at layer 2
- **Cached generation,** tests, a toy training run and a parameter count

## Verification

Results on a tiny configuration with the same structure as the released model:

| Check | Result |
|---|---|
| Cached decoding vs. full forward pass | max difference 9e-7 |
| Changing future tokens | past logits unchanged |
| vs. Transformers reference, same weights and tie-breaking | max logit difference 4.5e-7 |

At the released configuration the model has 176.94B parameters.

### A note on tie-breaking

QSA block scores pass through ReLU, so many blocks can tie at zero. This implementation uses a stable sort (the earliest block wins) to keep cached and full passes consistent. The unmodified Transformers reference uses `topk`, and its logits differed from this notebook by up to 0.054 in the tiny test. The two match when given the same rule.

## Quick start

```bash
pip install torch jupyter
jupyter notebook qwen3_8_flash_next_from_scratch.ipynb
```

The notebook runs on CPU. The parity section also needs a Transformers build that includes `qwen4_exp`, and is skipped otherwise:

```bash
pip install git+https://github.com/huggingface/transformers
```

## Scope

Not included: the vision encoder, the MTP draft layer, padded or packed batches, and loading of the released weights. The code favours clarity over speed: QSA uses a dense mask and experts run in a Python loop.

This is an independent educational implementation, not an official Qwen release.

## References

- [Qwen3.8-Flash-Next model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)
