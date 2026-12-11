"""
Knowledge distillation: a big model (the teacher) helps train U-TAE (the
student). Not upstream.

The idea in one picture. For one pixel, the label and the teacher say:

    label:    wheat 100 %   barley  0 %   meadow 0 %
    teacher:  wheat  70 %   barley 25 %   meadow 5 %

The label only says "wheat". The teacher also says "this looks a bit like
barley". The student is graded on both. That second answer is extra
information on every pixel, for free once the teacher's answers are saved.

Two ways to get a teacher, both supported by train_semantic.py:

1. Saved answers from another model (`--distill_from <folder>`), written once
   by `tools/export_teacher.py`: one `<patch_id>.npy` file per training patch,
   20 x 128 x 128 raw scores ("logits") in float16. MAESTRO (WACV 2026) or a
   committee of U-TAE runs. `TeacherTargets` hands them to the student.
2. The student's own running average (`--self_distill`, needs `--ema`). The
   average sees all dates; the student sees only a few. This is the
   self-teaching idea of TEA (Kang et al., 2026), in a simplified form: TEA
   matches inner features too, we match only the final answers.

The loss (Hinton-style distillation, with temperature t):

    loss = (1 - w) * cross_entropy(student, label)
         +      w  * t^2 * KL( softmax(teacher / t) || softmax(student / t) )

w = how much the teacher counts (--distill_weight), t = how much the answers
are softened so second and third choices become visible (--distill_temp).
The t^2 keeps the size of the teacher's push the same whatever t is.
Void pixels (class 19) are left out of both terms.
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as tdata

from src.learning.temporal import base_dataset


def void_class_of(num_classes, ignore_index):
    """ignore_index=-1 means "the last class", exactly as upstream's weights[-1]=0."""
    return ignore_index if ignore_index >= 0 else num_classes + ignore_index


class TeacherTargets(tdata.Dataset):
    """
    Not upstream. Wraps the training dataset and returns the teacher's saved
    answers next to the label:

        ((data, dates), target)  ->  ((data, dates), (target, teacher))

    teacher is (num_classes, H, W) float16. Apply this wrapper *before*
    SpatialAugment so a flip turns the image, the label and the teacher's map
    together.
    """

    def __init__(self, dataset, folder):
        super(TeacherTargets, self).__init__()
        self.dataset = dataset
        self.folder = folder
        self.id_patches = base_dataset(dataset).id_patches
        missing = [
            int(p)
            for p in self.id_patches
            if not os.path.exists(os.path.join(folder, "{}.npy".format(int(p))))
        ]
        if missing:
            raise FileNotFoundError(
                "{} of {} training patches have no teacher file in {} (first: {}). "
                "Run tools/export_teacher.py on the training folds first.".format(
                    len(missing), len(self.id_patches), folder, missing[:3]
                )
            )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, item):
        (data, dates), target = self.dataset[item]
        pid = int(self.id_patches[item])
        teacher = np.load(os.path.join(self.folder, "{}.npy".format(pid)))
        return (data, dates), (target, torch.from_numpy(teacher.astype(np.float16)))


class DistillLoss(nn.Module):
    """Not upstream. Labels plus teacher, mixed by `weight`, softened by `temp`."""

    def __init__(self, ce_criterion, weight=0.5, temp=2.0, void_class=19):
        super(DistillLoss, self).__init__()
        self.ce = ce_criterion
        self.weight = weight
        self.temp = temp
        self.void_class = void_class
        self.last_parts = {}

    def forward(self, student, target, teacher):
        ce = self.ce(student, target)
        t = self.temp
        log_p_student = F.log_softmax(student.float() / t, dim=1)
        p_teacher = F.softmax(teacher.float() / t, dim=1)
        # KL per pixel: sum over classes of p_t * (log p_t - log p_s)
        kl = (p_teacher * (torch.log(p_teacher.clamp_min(1e-8)) - log_p_student)).sum(1)
        keep = target != self.void_class
        kl = kl[keep].mean() if keep.any() else kl.sum() * 0.0
        self.last_parts = {"ce": float(ce.detach()), "kl": float(kl.detach())}
        return (1 - self.weight) * ce + self.weight * t * t * kl
