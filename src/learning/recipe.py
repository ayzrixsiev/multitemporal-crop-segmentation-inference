"""
The modern training recipe for U-TAE. Not upstream.

Everything here is switched on by a flag of train_semantic.py and is off by
default, so a run with no new flags behaves exactly as before. Each piece is
something a 2024-2026 paper on this dataset does:

    flag                      plain words                              who does it
    --optimizer adamw         Adam, with weight decay done properly    MAESTRO, PTAViT3D
    --warmup_epochs N         small first steps, then the normal rate  MAESTRO, PTAViT3D
    --grad_clip 1.0           never let one bad batch jump too far     PTAViT3D
    --ema 0.999               keep a slow running average of weights   MAESTRO, TEA
    --amp                     16-bit arithmetic: faster on a T4 GPU    PTAViT3D
    --temporal_subsample a b  each sample keeps a random a..b dates    MAESTRO, PTAViT3D, TEA
    --distill_from DIR        learn from a teacher's saved answers     (our thesis)
    --self_distill            the running average is the teacher       TEA

`train_epoch` is the training loop used when any of these is on. The
upstream loop, `train_semantic.iterate`, is left untouched and still runs
validation and testing.
"""

import copy
import math
import time

import torch

from src.learning.meters import AverageValueMeter
from src.learning.miou import IoU
from src.learning.temporal import subsample_batch


def uses_recipe_loop(config):
    """True when a flag needs the extended loop instead of upstream's iterate."""
    return bool(
        getattr(config, "amp", False)
        or getattr(config, "ema", 0)
        or getattr(config, "grad_clip", 0)
        or getattr(config, "temporal_subsample", None)
        or getattr(config, "distill_from", None)
        or getattr(config, "self_distill", False)
    )


# --------------------------------------------------------------------------- #
#  Optimiser and learning-rate schedule
# --------------------------------------------------------------------------- #


def build_optimizer(config, model):
    """Adam (upstream) or AdamW.

    Weight decay pulls every weight a little towards zero at each step, which
    discourages memorising the training patches. In Adam it gets mixed into
    the gradient and is weakened; AdamW applies it separately (Loshchilov and
    Hutter), which is what the recent papers use.
    """
    name = getattr(config, "optimizer", "adam")
    wd = getattr(config, "weight_decay", 0.0)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=wd)
    return torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=wd)


def build_scheduler(config, optimizer):
    """None, plain cosine (as before), or linear warm-up followed by cosine.

    Stepped once per epoch. With 5 warm-up epochs and lr 0.001 the rates are

        epoch:  1      2      3      4      5      6 ...           last
        lr:     2e-4   4e-4   6e-4   8e-4   1e-3   1e-3 -> slowly -> ~0
    """
    warmup = getattr(config, "warmup_epochs", 0)
    cosine = config.lr_schedule == "cosine"
    if warmup <= 0:
        if cosine:
            return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
        return None

    total = config.epochs

    def factor(epoch_index):  # 0-based epoch index
        if epoch_index < warmup:
            return (epoch_index + 1) / warmup
        if not cosine:
            return 1.0
        progress = (epoch_index - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=factor)


# --------------------------------------------------------------------------- #
#  Weight averaging (EMA)
# --------------------------------------------------------------------------- #


class WeightEMA:
    """A slow-moving copy of the model.

    After every training step:  average = decay * average + (1 - decay) * model
    With decay 0.999 the average remembers roughly the last 1,000 steps. Our
    validation score shakes by ~1.5 mIoU from epoch to epoch (Section 2 of
    IMPROVEMENT_PLAN.md); the average does not shake like that, so the best
    checkpoint is less a matter of luck.

    Integer buffers (BatchNorm's step counter) are copied, not averaged.
    """

    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        live = model.state_dict()
        for name, avg in self.module.state_dict().items():
            new = live[name].detach()
            if avg.dtype.is_floating_point:
                avg.mul_(self.decay).add_(new, alpha=1 - self.decay)
            else:
                avg.copy_(new)

    def state_dict(self):
        return self.module.state_dict()

    def load_state_dict(self, state):
        self.module.load_state_dict(state)


# --------------------------------------------------------------------------- #
#  The extended training loop
# --------------------------------------------------------------------------- #


def _to_device(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device, non_blocking=True)
    if isinstance(x, dict):
        return {k: _to_device(v, device) for k, v in x.items()}
    return [_to_device(c, device) for c in x]


def train_epoch(
    model,
    data_loader,
    criterion,
    config,
    optimizer,
    device,
    scaler=None,
    ema=None,
    distill=None,
):
    """One training epoch with the recipe switches. Same metrics as iterate().

    Per batch:
      1. (optional) the teacher's answer: from the saved files, or from the
         running average looking at *all* dates;
      2. (optional) the student keeps only a random handful of dates;
      3. forward pass, in 16-bit if --amp;
      4. loss: labels only, or labels + teacher;
      5. backward, (optional) gradient clipping, optimiser step;
      6. (optional) update the running average.
    """
    loss_meter = AverageValueMeter()
    iou_meter = IoU(
        num_classes=config.num_classes,
        ignore_index=config.ignore_index,
        cm_device=config.device,
    )
    use_amp = scaler is not None
    amp_device = "cuda" if str(device).startswith("cuda") else "cpu"
    subsample = getattr(config, "temporal_subsample", None)
    t_start = time.time()

    for i, batch in enumerate(data_loader):
        batch = _to_device(batch, device)
        (x, dates), y = batch
        teacher = None
        if isinstance(y, (list, tuple)):
            y, teacher = y
        y = y.long()

        x_full, dates_full = x, dates
        if subsample:
            x, dates = subsample_batch(
                x, dates, subsample[0], subsample[1], pad_value=config.pad_value
            )

        if getattr(config, "self_distill", False):
            with torch.no_grad(), torch.autocast(amp_device, enabled=use_amp):
                teacher = ema.module(x_full, batch_positions=dates_full)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(amp_device, enabled=use_amp):
            out = model(x, batch_positions=dates)
        out = out.float()

        if distill is not None and teacher is not None:
            loss = distill(out, y, teacher)
        else:
            loss = criterion(out, y)

        # Fail loudly. A NaN forward pass also corrupts BatchNorm's running
        # averages, which the loss scaler cannot undo, so carrying on would
        # silently produce a broken model.
        if not torch.isfinite(loss):
            raise FloatingPointError(
                "Non-finite loss at step {}.{}".format(
                    i + 1,
                    " With --amp this is usually the GPU's 16-bit convolution "
                    "library: GTX 16xx cards return NaN in fp16 (seen on a "
                    "GTX 1650). Run without --amp there."
                    if use_amp
                    else "",
                )
            )

        clip = getattr(config, "grad_clip", 0)
        if use_amp:
            scaler.scale(loss).backward()
            if clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()

        if ema is not None:
            ema.update(model)

        with torch.no_grad():
            pred = out.argmax(dim=1)
        iou_meter.add(pred, y)
        loss_meter.add(loss.item())

        if (i + 1) % config.display_step == 0:
            miou, acc = iou_meter.get_miou_acc()
            extra = ""
            if distill is not None and distill.last_parts:
                extra = ", CE {ce:.4f}, KL {kl:.4f}".format(**distill.last_parts)
            print(
                "Step [{}/{}], Loss: {:.4f}{}, Acc : {:.2f}, mIoU {:.2f}".format(
                    i + 1, len(data_loader), loss_meter.value()[0], extra, acc, miou
                )
            )

    total_time = time.time() - t_start
    print("Epoch time : {:.1f}s".format(total_time))
    miou, acc = iou_meter.get_miou_acc()
    return {
        "train_accuracy": acc,
        "train_loss": loss_meter.value()[0],
        "train_IoU": miou,
        "train_epoch_time": total_time,
    }
