# Encoder/decoder combinations

Each file overrides the backbone names and a few backbone-specific settings on
top of `base.yaml` and `default.yaml`.

| config | encoder | decoder | positions | fan-out route | fan-out projection |
|--------|---------|---------|-----------|---------------|--------------------|
| `bert_gpt2` | bert-base-cased | gpt2 | absolute | key/value | 118M |
| `flant5_gpt2` | google/flan-t5-base | gpt2 | absolute | key/value | 118M |
| `bert_opt350` | bert-base-cased | facebook/opt-350m | absolute | key/value | 315M |
| `bert_qwen15` | bert-base-cased | Qwen/Qwen2.5-1.5B | rotary | prefix | 10M |
| `bert_llama` | bert-base-cased | meta-llama/Llama-3.2-3B | rotary | prefix | 20M |
| `bert_mistral` | bert-base-cased | mistralai/Mistral-7B-v0.3 | rotary | prefix | 26M |

All of them fan the latent out to 50 slots (`decoder.kv_fanout_len`).

## Running

```bash
python -m src.pipelines.train_vae \
    --config configs/base.yaml configs/vae/default.yaml configs/vae/combos/bert_qwen15.yaml
```

`eval_vae` takes the same arguments.

## Size of the fan-out projection

The last column counts the weights of the layer that expands the latent.

- Key/value route: `latent_dim * n_layer * 2 * n_kv_head * head_dim * kv_fanout_len`.
- Prefix route: `latent_dim * kv_fanout_len * embed_dim`.

Setting `fanout_mode: kv` on a rotary-position decoder uses the key/value
route with rotated keys. Because Qwen, Llama and Mistral use grouped-query
attention, with few key/value heads, the projection then has about 92M, 367M
and 419M weights respectively.

## Gated models

Llama-3.2-3B and Mistral-7B-v0.3 are gated on the HuggingFace Hub. Accept the
licence on the model page and run `huggingface-cli login` (or set `HF_TOKEN`)
before training with them.

## Memory

The Llama and Mistral configs load the decoder in bfloat16. `load_in_4bit`
builds a 4-bit quantised decoder, but the training and evaluation pipelines
move the whole model with `.to(device)`, which quantised models do not
support, so 4-bit loading is not usable from those pipelines yet.
