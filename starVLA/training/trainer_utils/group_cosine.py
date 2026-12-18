"""Optional cosine schedule with an absolute minimum for every LR group."""
import math
from functools import partial
from torch.optim.lr_scheduler import LambdaLR


def _factor(step, *, peak, floor, warmup, total, start_step=0):
    step = max(0, step - start_step)
    if step < warmup:
        return float(step) / max(1, warmup)
    progress = min(1.0, max(0.0, (step-warmup) / max(1,total-warmup)))
    return (floor + (peak-floor)*0.5*(1+math.cos(math.pi*progress))) / peak


def cosine_per_group(optimizer, warmup, total, floor, start_step=0):
    duration = total - start_step
    if start_step < 0 or warmup < 0 or duration <= warmup or floor < 0:
        raise ValueError("Invalid cosine schedule")
    peaks = [g["lr"] for g in optimizer.param_groups]
    if any(p <= 0 or p < floor for p in peaks):
        raise ValueError("Peak LR must be positive and at least min_lr")
    return LambdaLR(optimizer, [partial(_factor, peak=p, floor=floor,
                    warmup=warmup, total=duration, start_step=start_step) for p in peaks])


def align_resumed_cosine(scheduler, optimizer, completed_steps, start_step):
    """Apply the configured curve after full-state loading, preserving Adam moments.

    Keep absolute scheduler steps so resuming a later checkpoint does not restart
    warmup again. Accelerate/DeepSpeed may wrap the original LambdaLR.
    """
    if completed_steps < start_step:
        raise ValueError("Resume checkpoint predates the configured LR restart")
    raw = scheduler
    while hasattr(raw, "scheduler"):
        raw = raw.scheduler
    if not isinstance(raw, LambdaLR) or raw.last_epoch != completed_steps:
        raise ValueError("LR restart requires LambdaLR aligned with completed steps")
    if len(optimizer.param_groups) != len(raw.base_lrs):
        raise ValueError("Optimizer/scheduler parameter groups differ")
    lrs = []
    for peak, fn in zip(raw.base_lrs, raw.lr_lambdas):
        if not isinstance(fn, partial) or fn.keywords.get("start_step") != start_step:
            raise ValueError("Scheduler does not use the configured restart origin")
        if not math.isclose(peak, fn.keywords["peak"], rel_tol=1e-12):
            raise ValueError("Saved and configured peak learning rates differ")
        lrs.append(peak * fn(completed_steps))
    for groups in (raw.optimizer.param_groups, optimizer.param_groups):
        for group, lr in zip(groups, lrs):
            group["lr"] = lr
    raw._last_lr = list(lrs)
    return lrs
