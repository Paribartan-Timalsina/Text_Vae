"""Weights & Biases logging that degrades to a no-op when wandb is unavailable."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

try:
    import wandb as _wandb
except ImportError:
    _wandb = None

# True between a successful init_wandb() and finish_wandb().
_wandb_ok: bool = False


def init_wandb(config: dict, project: str) -> None:
    """Start a W&B run. Logging is disabled if wandb is missing or init fails."""
    global _wandb_ok
    if _wandb is None:
        logger.warning("wandb is not installed; W&B logging is disabled.")
        _wandb_ok = False
        return
    try:
        _wandb.init(project=project, config=config, reinit=True)
        _wandb_ok = True
        logger.info("wandb initialised (project=%s, run=%s)", project, _wandb.run.name)
    except Exception as exc:
        logger.warning("wandb.init failed (%s); W&B logging is disabled.", exc)
        _wandb_ok = False


def log_wandb(metrics: dict[str, Any], step: int | None = None) -> None:
    """Log scalar metrics. W&B requires *step* to increase monotonically."""
    if not _wandb_ok:
        return
    try:
        if step is None:
            _wandb.log(metrics)
        else:
            _wandb.log(metrics, step=step)
    except Exception as exc:
        logger.warning("wandb.log failed at step %s: %s", step, exc)


def log_wandb_table(
    key: str,
    columns: list[str],
    rows: list[list[Any]],
    step: int | None = None,
) -> None:
    """Log *rows* as a W&B table under *key*."""
    if not _wandb_ok:
        return
    try:
        table = _wandb.Table(columns=columns, data=rows)
        if step is None:
            _wandb.log({key: table})
        else:
            _wandb.log({key: table}, step=step)
    except Exception as exc:
        logger.warning("wandb table log failed at step %s: %s", step, exc)


def finish_wandb() -> None:
    """Finish the current W&B run, if any."""
    global _wandb_ok
    if not _wandb_ok:
        return
    try:
        _wandb.finish()
    except Exception as exc:
        logger.warning("wandb.finish failed: %s", exc)
    finally:
        _wandb_ok = False
