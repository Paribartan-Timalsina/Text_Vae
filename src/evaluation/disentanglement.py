"""Supervised disentanglement metrics for the VAE latent space.

Implements the three metrics reported for LangVAE (Carvalho et al., 2025,
Table 1):

* z-diff, the beta-VAE metric (Higgins et al., 2017); higher is better.
* z-min-var, the FactorVAE metric (Kim & Mnih, 2018); lower is better.
* informativeness, from the DCI framework (Eastwood & Williams, 2018); higher
  is better.

Each metric measures how well individual latent dimensions isolate known
generative factors. As in LangVAE, the factors are groups of semantic roles
taken from SRL annotations. The implementation follows the
``DisentanglementProbe`` of the LangSpace library, applied to the latents of
this model.

The metrics take one vector per sentence, ``(N, D)``, together with the
per-sentence factor labels. Models with K > 1 latent tokens are mean-pooled
by the caller.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Generative factors and the SRL roles that belong to each, taken from the
# LangSpace example ``definition_vae.py``. Roles are matched after the BIO
# prefix is removed (see ``token_srl_role``). "C-AGR2" is spelled as it is
# upstream.
GEN_FACTORS: dict[str, list[str]] = {
    "direction": ["ARGM-DIR"],
    "because": ["ARGM-CAU"],
    "purpose": ["ARGM-PRP", "ARGM-PNC", "ARGM-GOL"],
    "more": ["ARGM-EXT"],
    "location": ["ARGM-LOC"],
    "argument": ["ARG0", "ARG1", "ARG2", "ARG3", "ARG4"],
    "manner": ["ARGM-MNR"],
    "can": ["ARGM-MOD"],
    "argm-prd": ["ARGM-PRD"],
    "empty": ["O"],
    "negation": ["ARGM-NEG"],
    "verb": ["V"],
    "if-then": ["ARGM-ADV", "ARGM-DIS"],
    "time": ["ARGM-TMP"],
    "C-ARG": ["C-ARG1", "C-ARG0", "C-AGR2"],
}


def token_srl_role(srl: list[str] | str) -> str:
    """Reduce a token's SRL annotation to a single role label.

    saf-datasets stores one BIO-prefixed label per predicate frame, e.g.
    ``["B-ARG1"]`` or ``["O", "I-ARG2"]``. The first label other than ``O`` is
    used, and its ``B-``/``I-`` prefix is removed so that begin and inside
    tokens map to the same role.
    """
    if isinstance(srl, str):
        srl = [srl]
    label = "O"
    for frame in srl:
        if frame and frame != "O":
            label = frame
            break
    if len(label) > 2 and label[1] == "-" and label[0] in ("B", "I"):
        label = label[2:]
    return label


@dataclass
class FactorBuckets:
    """Sentences grouped by the value they take for each generative factor.

    For factor ``i``, ``value_space[i]`` lists the distinct values observed,
    ``sample_space[i][j]`` lists the indices of the sentences with value ``j``,
    and ``representation_space[i][j]`` holds their latents, ``(n_j, D)``, once
    :func:`attach_representations` has been called.
    """

    generative_factors: list[str]
    value_space: list[list[tuple]]
    sample_space: list[list[list[int]]]
    representation_space: list[list[torch.Tensor]] = field(default_factory=list)


def build_factor_buckets(
    sentences_srl: list[list[str]],
    gen_factors: dict[str, list[str]] = GEN_FACTORS,
) -> FactorBuckets:
    """Group sentences by their value for each generative factor.

    A sentence's value for a factor is the ordered tuple of that factor's
    roles occurring in the sentence. Sentences without any role of a factor
    are left out of that factor's buckets.

    Parameters
    ----------
    sentences_srl:
        For each sentence, the role of every token in order (see
        :func:`token_srl_role`).
    gen_factors:
        Maps each factor name to the roles that belong to it.
    """
    factors = list(gen_factors.keys())
    role_to_factor: dict[str, str] = {}
    for factor in factors:
        for role in gen_factors[factor]:
            role_to_factor[role] = factor

    value_space: list[list[tuple]] = [[] for _ in factors]
    sample_space: list[list[list[int]]] = [[] for _ in factors]

    for idx, roles in enumerate(sentences_srl):
        tagged = [r for r in roles if r in role_to_factor]
        present = {role_to_factor[r] for r in tagged}
        for factor in present:
            fi = factors.index(factor)
            pattern = tuple(r for r in tagged if role_to_factor[r] == factor)
            if pattern not in value_space[fi]:
                value_space[fi].append(pattern)
                sample_space[fi].append([idx])
            else:
                sample_space[fi][value_space[fi].index(pattern)].append(idx)

    return FactorBuckets(factors, value_space, sample_space)


def attach_representations(buckets: FactorBuckets, Z: torch.Tensor) -> None:
    """Attach the latents of each bucket's sentences to *buckets*.

    Row ``k`` of ``Z`` (``(N, D)``) must be the latent of sentence ``k`` in the
    list the buckets were built from.
    """
    Z = Z.detach().cpu()
    buckets.representation_space = [
        [Z[torch.tensor(idxs, dtype=torch.long)] for idxs in factor_buckets]
        for factor_buckets in buckets.sample_space
    ]


def _group_sampling(buckets: FactorBuckets, fi: int, vj: int, batch_size: int) -> torch.Tensor:
    """Sample up to *batch_size* latents that share value ``vj`` of factor ``fi``."""
    space = buckets.representation_space[fi][vj]
    n = space.shape[0]
    rows = random.sample(range(n), min(batch_size, n))
    return space[rows, :]


def _stratified_sampling(
    buckets: FactorBuckets, fi: int, sample_number: int
) -> list[torch.Tensor]:
    """Sample about *sample_number* latents for factor ``fi``, split across its
    values in proportion to their frequency. Returns one tensor per value."""
    sizes = [len(b) for b in buckets.sample_space[fi]]
    total = sum(sizes)
    samples: list[torch.Tensor] = []
    for vj, space in enumerate(buckets.representation_space[fi]):
        p = sizes[vj] / total if total else 0.0
        take = round(sample_number * p)
        n = space.shape[0]
        rows = random.sample(range(n), min(take, n))
        samples.append(space[rows, :])
    return samples


def _entropy(p: torch.Tensor) -> torch.Tensor:
    """Shannon entropy of *p* in nats, ignoring zero entries."""
    flat = p.flatten()
    flat = flat[flat > 0]
    return torch.sum(-flat * torch.log(flat))


def z_diff_score(
    buckets: FactorBuckets, batch_size: int = 64, sample_number: int = 50,
    n_classifiers: int = 10, n_epochs: int = 10,
) -> tuple[float, float]:
    """z-diff, the beta-VAE metric (Higgins et al., 2017). Higher is better.

    For each factor, a value is fixed and two batches sharing it are drawn.
    The absolute difference of the two batch means is one training example,
    labelled with the factor. A linear classifier is trained to predict the
    factor from that difference; it does well when each factor is tracked by
    its own latent dimensions.

    Returns the mean and standard deviation of the test accuracy over
    *n_classifiers* runs.
    """
    feats: list[torch.Tensor] = []
    labels: list[int] = []
    for fi in range(len(buckets.generative_factors)):
        usable = [vj for vj, b in enumerate(buckets.sample_space[fi]) if len(b) >= 2]
        if not usable:
            continue
        for _ in range(sample_number):
            vj = random.choice(usable)
            z1 = _group_sampling(buckets, fi, vj, batch_size)
            z2 = _group_sampling(buckets, fi, vj, batch_size)
            feats.append(torch.abs(z1.mean(0) - z2.mean(0)).unsqueeze(0))
            labels.append(fi)

    if not feats:
        return float("nan"), float("nan")

    x = torch.cat(feats, dim=0)
    y = F.one_hot(torch.tensor(labels), num_classes=len(buckets.generative_factors)).float()

    accs = torch.zeros(n_classifiers)
    for c in range(n_classifiers):
        perm = torch.randperm(x.shape[0])
        xs, ys = x[perm], y[perm]
        split = int(0.8 * xs.shape[0])
        xtr, xte, ytr, yte = xs[:split], xs[split:], ys[:split], ys[split:]
        if xte.shape[0] == 0:
            continue
        clf = nn.Sequential(nn.Linear(x.shape[1], y.shape[1]), nn.Softmax(dim=-1))
        opt = torch.optim.Adam(clf.parameters(), lr=0.01)
        xl = DataLoader(xtr, batch_size=64)
        yl = DataLoader(ytr, batch_size=64)
        for _ in range(n_epochs):
            clf.train()
            for bx, by in zip(xl, yl):
                opt.zero_grad()
                loss = nn.NLLLoss()(torch.log(clf(bx) + 1e-12), by.argmax(-1))
                loss.backward()
                opt.step()
        clf.eval()
        with torch.no_grad():
            correct = (clf(xte).argmax(-1) == yte.argmax(-1)).int().sum()
        accs[c] = correct / xte.shape[0]
    return accs.mean().item(), accs.std().item()


def z_min_var_score(
    buckets: FactorBuckets, batch_size: int = 64, sample_number: int = 1000,
    n_classifiers: int = 10,
) -> tuple[float, float]:
    """z-min-var, the FactorVAE metric (Kim & Mnih, 2018).

    Latents are scaled by their global per-dimension standard deviation. For a
    batch sharing one factor value, the dimension with the smallest variance
    is one training example, labelled with the factor. A majority-vote
    classifier then maps dimensions to factors.

    Returns the mean and standard deviation of the classifier's test accuracy
    over *n_classifiers* runs. This is the quantity LangSpace computes and
    LangVAE reports as lower-is-better; it is returned unchanged.
    """
    all_rows = torch.cat(
        [b for fb in buckets.representation_space for b in fb if b.shape[0] > 0], dim=0
    )
    scale = all_rows.std(dim=0).clamp(min=1e-8)

    xs: list[int] = []
    ys: list[int] = []
    for fi in range(len(buckets.generative_factors)):
        usable = [vj for vj, b in enumerate(buckets.sample_space[fi]) if len(b) >= 2]
        if not usable:
            continue
        for _ in range(sample_number):
            vj = random.choice(usable)
            z = _group_sampling(buckets, fi, vj, batch_size)
            z_var = (z / scale).var(dim=0)
            xs.append(int(z_var.argmin().item()))
            ys.append(fi)

    if not xs:
        return float("nan"), float("nan")

    x = torch.tensor(xs)
    y = torch.tensor(ys)
    n_dim = all_rows.shape[1]
    n_fac = len(buckets.generative_factors)
    accs = []
    for _ in range(n_classifiers):
        perm = torch.randperm(x.shape[0])
        xs_, ys_ = x[perm], y[perm]
        split = int(0.8 * xs_.shape[0])
        xtr, xte, ytr, yte = xs_[:split], xs_[split:], ys_[:split], ys_[split:]
        if xte.shape[0] == 0:
            continue
        V = torch.zeros((n_dim, n_fac))
        for d, f in zip(xtr.tolist(), ytr.tolist()):
            V[d, f] += 1
        correct = sum(int(V[d].argmax().item() == f) for d, f in zip(xte.tolist(), yte.tolist()))
        accs.append(correct / xte.shape[0])
    accs_t = torch.tensor(accs)
    return accs_t.mean().item(), accs_t.std().item()


def informativeness_score(
    buckets: FactorBuckets, sample_number: int = 10000, n_estimators: int = 10,
) -> dict[str, tuple[float, float]]:
    """DCI metrics (Eastwood & Williams, 2018). Higher is better for all three.

    For each factor, a random forest is trained to predict the factor's value
    from the latent. Informativeness is its test accuracy, averaged over
    factors. Disentanglement and completeness are computed from the entropy
    of the forests' feature importances, over factors and over latent
    dimensions respectively.

    Returns a dict mapping ``"informativeness"``, ``"disentanglement"`` and
    ``"completeness"`` to ``(mean, std)``.
    """
    from sklearn.ensemble import RandomForestClassifier

    informativeness: list[float] = []
    importances: list[np.ndarray] = []
    for fi in range(len(buckets.generative_factors)):
        samples = _stratified_sampling(buckets, fi, sample_number)
        xtr_l, xte_l, ytr_l, yte_l = [], [], [], []
        for vj, space in enumerate(samples):
            n = space.shape[0]
            if n == 0:
                continue
            cut = int(np.ceil(0.8 * n))
            xtr_l.append(space[:cut])
            xte_l.append(space[cut:])
            ytr_l.append(torch.full((cut,), vj, dtype=torch.long))
            yte_l.append(torch.full((n - cut,), vj, dtype=torch.long))
        if not xtr_l:
            continue
        xtr = torch.cat(xtr_l).numpy()
        ytr = torch.cat(ytr_l).numpy()
        xte = torch.cat(xte_l)
        yte = torch.cat(yte_l)
        # A classifier needs at least two classes and a non-empty test set.
        if xte.shape[0] == 0 or len(set(ytr.tolist())) < 2:
            continue
        clf = RandomForestClassifier(n_estimators=n_estimators)
        clf.fit(xtr, ytr)
        informativeness.append(float(clf.score(xte.numpy(), yte.numpy())))
        importances.append(clf.feature_importances_)

    if not informativeness:
        nan = (float("nan"), float("nan"))
        return {"informativeness": nan, "disentanglement": nan, "completeness": nan}

    info_t = torch.tensor(informativeness)
    out: dict[str, tuple[float, float]] = {
        "informativeness": (info_t.mean().item(), info_t.std().item()),
    }

    if len(importances) >= 1:
        r = torch.tensor(np.stack(importances))  # (n_factors, n_dim)
        # Per latent dimension: 1 - normalised entropy over factors.
        dis = []
        for d in range(r.shape[1]):
            p = r[:, d]
            p = p / p.sum() if p.sum() > 1e-7 else torch.zeros_like(p)
            dis.append(1 - _entropy(p) / math.log(max(r.shape[0], 2)))
        dis_t = torch.tensor(dis)
        # Per factor: 1 - normalised entropy over latent dimensions.
        comp = []
        for f in range(r.shape[0]):
            p = r[f, :]
            p = p / p.sum() if p.sum() > 1e-7 else torch.zeros_like(p)
            comp.append(1 - _entropy(p) / math.log(max(r.shape[1], 2)))
        comp_t = torch.tensor(comp)
        out["disentanglement"] = (dis_t.mean().item(), dis_t.std().item())
        out["completeness"] = (comp_t.mean().item(), comp_t.std().item())

    return out


def compute_disentanglement(
    Z: torch.Tensor,
    sentences_srl: list[list[str]],
    gen_factors: dict[str, list[str]] = GEN_FACTORS,
    metrics: tuple[str, ...] = ("z_diff", "z_min_var", "informativeness"),
    seed: int | None = None,
) -> dict[str, tuple[float, float]]:
    """Compute disentanglement metrics for the latents ``Z``.

    Parameters
    ----------
    Z:
        Latents ``(N, D)``, one row per sentence in ``sentences_srl``.
    sentences_srl:
        For each sentence, the role of every token (see
        :func:`token_srl_role`).
    gen_factors:
        Maps each factor name to the roles that belong to it.
    metrics:
        Any of ``"z_diff"``, ``"z_min_var"`` and ``"informativeness"``.
    seed:
        Seeds the sampling and the classifiers' initialisation.

    Returns ``{name: (mean, std)}``. Requesting ``"informativeness"`` also
    adds ``"disentanglement"`` and ``"completeness"``.
    """
    if seed is not None:
        random.seed(seed)
        torch.manual_seed(seed)

    buckets = build_factor_buckets(sentences_srl, gen_factors)
    attach_representations(buckets, Z)

    results: dict[str, tuple[float, float]] = {}
    if "z_diff" in metrics:
        results["z_diff"] = z_diff_score(buckets)
    if "z_min_var" in metrics:
        results["z_min_var"] = z_min_var_score(buckets)
    if "informativeness" in metrics:
        results.update(informativeness_score(buckets))
    return results
