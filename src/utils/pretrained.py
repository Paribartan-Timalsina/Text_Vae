"""Loading of pretrained encoder backbones."""

from __future__ import annotations

from transformers import AutoModel, AutoModelForTextEncoding


def load_pretrained_encoder_model(model_name: str, freeze: bool = True):
    """Load a pretrained text encoder from the HuggingFace Hub.

    ``AutoModelForTextEncoding`` is tried first because, for encoder-decoder
    models such as Flan-T5, it loads only the encoder stack. Architectures it
    does not cover fall back to ``AutoModel``.

    With *freeze* set, the model is put in eval mode and its parameters do not
    require gradients.
    """
    try:
        model = AutoModelForTextEncoding.from_pretrained(model_name)
    except (ValueError, KeyError, EnvironmentError):
        model = AutoModel.from_pretrained(model_name)
    if freeze:
        model.eval()
        model.requires_grad_(False)
    return model
