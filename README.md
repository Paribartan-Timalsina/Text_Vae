# SequenceVAE

A sentence VAE built from frozen pretrained language models. A frozen encoder
(BERT or Flan-T5) and a frozen causal-LM decoder (GPT-2, OPT, Qwen, Llama or
Mistral) are connected through a small latent space; only the layers that map
into and out of the latent are trained, optionally with LoRA adapters on the
decoder. The design follows LangVAE (Carvalho et al., 2025) and Optimus
(Li et al., 2020).

## Method

**Encoder.** The frozen backbone produces token-level hidden states. K
learnable queries cross-attend to them, and each pooled query is projected to
the mean and log-variance of one latent token, so the posterior has shape
`(K, latent_dim)`. The default configuration uses a single 128-d vector
(`K = 1`).

**Decoder.** The latent conditions the frozen decoder through up to three
routes, each of which can be switched on or off:

| route | config | description |
|-------|--------|-------------|
| prefix | always on | K soft-prompt embeddings prepended to the input |
| embedding | `decoder.latent_pos_inject` | the projected latent is added to every input token embedding |
| key/value memory | `decoder.deep_inject` | the latent is projected to key/value pairs that every layer attends to |

With `decoder.kv_fanout_len = M`, the latent is expanded into M memory slots
per layer instead of one. Decoders with rotary position embeddings rotate keys
and queries by position, so injected keys must be rotated to their cache
positions (`fanout_mode: kv`), or the M slots can be passed as extra prefix
embeddings and positioned by the decoder itself (`fanout_mode: prefix`).

**Objective.** The loss is the negative ELBO with a weighted KL term, annealed
cyclically (Fu et al., 2019) and with an optional KL target. Three optional
terms encourage the decoder to rely on the latent instead of the
teacher-forced prefix: word dropout on the decoder input (Bowman et al., 2016),
an additional reconstruction pass in which every input token is masked, and a
self-distillation term that matches that pass to the teacher-forced one.

## Layout

```
configs/
  base.yaml             seed, paths, encoder defaults
  vae/default.yaml      architecture and training recipe
  vae/combos/           encoder/decoder pairings (see its README)
src/
  config/               schema, YAML loading, validation
  data/                 SQuAD v2 and EntailmentBank datasets, tokenizers
  models/vae/           encoder, decoder, losses, SequenceVAE
  pipelines/            train_vae, eval_vae, export_latents, quality_gate
  training/             optimizer, EMA, checkpointing
  evaluation/           EM/F1, BLEU/ROUGE, disentanglement metrics
scripts/                disentanglement evaluation, overfitting check
tests/
```

## Setup

Python 3.12 or newer is required.

```bash
pip install -e .          # or: uv sync
```

Some metrics use optional packages: `nltk` (BLEU during validation),
`sacrebleu` and `rouge-score` (corpus BLEU and ROUGE), and `scikit-learn` and
`saf-datasets` (disentanglement metrics).

## Training

Configuration files are merged from left to right, and any value can be
overridden on the command line with dot notation:

```bash
python -m src.pipelines.train_vae \
    --config configs/base.yaml configs/vae/default.yaml configs/vae/combos/bert_gpt2.yaml \
    --paths.checkpoint_dir checkpoints/bert_gpt2 \
    --vae_training.batch_size 32
```

The combos train on EntailmentBank explanatory sentences; `default.yaml` on
its own trains on SQuAD v2 answer spans. During training the model is
validated every `val_every_n_steps` steps by decoding autoregressively from
the posterior mean. The checkpoint with the best token F1 is saved to
`<checkpoint_dir>/vae_best.pt`, and metrics are logged to Weights & Biases
when it is available.

The injection routes and LoRA are controlled from the command line as well.
For example, to train without the embedding route and with a fully frozen
decoder:

```bash
python -m src.pipelines.train_vae \
    --config configs/base.yaml configs/vae/default.yaml configs/vae/combos/bert_gpt2.yaml \
    --decoder.latent_pos_inject false --decoder.use_lora false
```

## Evaluation

```bash
python -m src.pipelines.eval_vae \
    --config configs/base.yaml configs/vae/default.yaml configs/vae/combos/bert_gpt2.yaml \
    --paths.checkpoint_dir checkpoints/bert_gpt2
```

reports the loss terms, exact match, token F1 and BLEU on the validation
split, together with `f1_gap`: the F1 lost when each sentence is decoded from
another sentence's latent. A gap near zero means the decoder ignores the
latent.

Disentanglement metrics (z-diff, z-min-var, informativeness) over SRL
generative factors are computed with:

```bash
python -m scripts.eval_disentanglement \
    --config configs/base.yaml --config configs/vae/default.yaml \
    --config configs/vae/combos/bert_gpt2.yaml \
    --checkpoint checkpoints/bert_gpt2/vae_best.pt
```

## Reconstructing a sentence

```python
import torch

from src.config.loader import load_config
from src.data.tokenization import create_decoder_tokenizer, create_tokenizer
from src.models.vae.vae import SequenceVAE
from src.training.checkpoint import load_checkpoint

cfg = load_config([
    "configs/base.yaml",
    "configs/vae/default.yaml",
    "configs/vae/combos/bert_gpt2.yaml",
])
enc_tok = create_tokenizer(cfg.encoder.model_name)
dec_tok = create_decoder_tokenizer(cfg.decoder.model_name)

vae = SequenceVAE(cfg, encoder_vocab_size=len(enc_tok))
ckpt = load_checkpoint("checkpoints/bert_gpt2/vae_best.pt")
vae.load_state_dict(ckpt["model_state_dict"], strict=False)
vae.eval()

# The encoder input has no [CLS] and ends with [SEP], as in training.
text = "plants use sunlight to make food"
ids = enc_tok(text, add_special_tokens=False)["input_ids"] + [enc_tok.sep_token_id]
ids = torch.tensor([ids])

with torch.no_grad():
    _, mu, _ = vae.encode(ids, torch.ones_like(ids), deterministic=True)
    out = vae.decode_to_tokens(mu, eos_token_id=dec_tok.eos_token_id)
print(dec_tok.decode(out[0], skip_special_tokens=True).strip())
```

## Exporting latents

```bash
python -m src.pipelines.export_latents \
    --config configs/base.yaml configs/vae/default.yaml \
    --vae_checkpoint checkpoints/vae_best.pt
```

encodes SQuAD v2 with a trained model, writes standardised latents to
`latents/`, and fails if the latent space does not pass the checks in
`quality_gate`.

## Tests

```bash
pytest tests -q
```

The tests download pretrained tokenizers and SQuAD v2 on first use.

## References

- Bowman et al. (2016). Generating Sentences from a Continuous Space. CoNLL.
- Carvalho et al. (2025). LangVAE and LangSpace: Building and Probing for Language Model VAEs. arXiv:2505.00004.
- Dalvi et al. (2021). Explaining Answers with Entailment Trees. EMNLP.
- Eastwood & Williams (2018). A Framework for the Quantitative Evaluation of Disentangled Representations. ICLR.
- Fu et al. (2019). Cyclical Annealing Schedule: A Simple Approach to Mitigating KL Vanishing. NAACL.
- Higgins et al. (2017). beta-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework. ICLR.
- Hinton et al. (2015). Distilling the Knowledge in a Neural Network. arXiv:1503.02531.
- Jaegle et al. (2021). Perceiver: General Perception with Iterative Attention. ICML.
- Kim & Mnih (2018). Disentangling by Factorising. ICML.
- Kingma et al. (2016). Improved Variational Inference with Inverse Autoregressive Flow. NeurIPS.
- Li et al. (2020). Optimus: Organizing Sentences via Pre-trained Modeling of a Latent Space. EMNLP.
- Zhao et al. (2017). Learning Discourse-level Diversity for Neural Dialog Models using Conditional Variational Autoencoders. ACL.
