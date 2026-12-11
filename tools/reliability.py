"""
Can the model tell when it is wrong? Not upstream. (IMPROVEMENT_PLAN.md, Part C)

Run on Kaggle, after training:

    python tools/reliability.py --dataset_folder $PASTIS --weight_folder results/S3 --fold 1

Three measurements, each written to <weight_folder>/Fold_<k>/:

C1  Error detection (reliability.json).
    Sort pixels (and fields) from least to most confident. If confidence is
    useful, the mistakes pile up at the unsure end. Two numbers:
      - AUROC: pick one right and one wrong prediction at random; the chance
        that the wrong one had lower confidence. 50 % = useless, 100 % = perfect.
      - "errors found when checking the least-confident X %" (a curve).

C2  Honest percentages (calibration.json, key "temperature").
    When the model says "80 % sure", is it right 80 % of the time? Usually
    not. Temperature scaling (Guo et al. 2017, the standard fix) finds ONE
    number T on the validation fold so that softmax(scores / T) is honest.
    The gap is measured as ECE: the average distance between "how sure it
    says it is" and "how often it is right", over 15 confidence bins.

C3  A list of plausible crops with a guarantee (calibration.json, key "qhat").
    Conformal prediction (here the simple split version; see Mossina et al.,
    CVPR Workshops 2024, for segmentation). On validation fields we measure
    how low the probability of the *true* crop can get; the cut-off `qhat`
    is chosen so that on new fields

        the list {crops with field probability >= 1 - qhat}

    contains the true crop at least 90 % of the time (alpha = 0.10).
    Sure fields get one crop, hard fields two or three. We check the promise
    on the test fold and report how often it held.

    Small example, one field, qhat = 0.85 so the cut-off is 0.15:
        wheat 0.62   barley 0.27   meadow 0.08   ...
        list = [wheat, barley]       (meadow is below 0.15)

Fields come from PASTIS's INSTANCE_ANNOTATIONS/INSTANCES_<id>.npy. A field's
crop is the majority label of its pixels; a field's probabilities are the
average of its pixels' probabilities.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.utils.data as tdata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import utils  # noqa: E402
from src.dataset import Pastis_Dataset  # noqa: E402
from tools.export_teacher import FOLD_SEQUENCE, _WithId  # noqa: E402

VOID = 19
BINS = 15


# --------------------------------------------------------------------------- #
#  Small, exact helpers (numpy only, so they are easy to check by hand)
# --------------------------------------------------------------------------- #


def auroc_from_hist(right_hist, wrong_hist):
    """AUROC of "confidence separates right from wrong", from two histograms
    over the same confidence bins (low -> high). Ties count one half."""
    right = np.asarray(right_hist, dtype=np.float64)
    wrong = np.asarray(wrong_hist, dtype=np.float64)
    if right.sum() == 0 or wrong.sum() == 0:
        return None
    right_below = np.cumsum(right) - right  # right ones in strictly lower bins
    wins = (wrong * (right.sum() - right_below - right)).sum()  # wrong below right
    ties = (wrong * right).sum()
    return float((wins + 0.5 * ties) / (right.sum() * wrong.sum()))


def errors_found_curve(right_hist, wrong_hist, checks=(1, 2, 5, 10, 20, 30, 50)):
    """Share of all mistakes found when checking the least-confident X % first."""
    right = np.asarray(right_hist, dtype=np.float64)
    wrong = np.asarray(wrong_hist, dtype=np.float64)
    total = right + wrong
    cum_total = np.cumsum(total) / max(total.sum(), 1)
    cum_wrong = np.cumsum(wrong) / max(wrong.sum(), 1)
    out = {}
    for pct in checks:
        out[str(pct)] = round(float(np.interp(pct / 100, cum_total, cum_wrong)) * 100, 2)
    return out


def ece(conf, correct, bins=BINS):
    """Expected calibration error in percent."""
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            total += sel.mean() * abs(conf[sel].mean() - correct[sel].mean())
    return round(total * 100, 3)


def fit_temperature(logits, labels, steps=200):
    """One number T that minimises the log-loss of softmax(logits / T)."""
    logits = torch.as_tensor(logits, dtype=torch.float32)
    labels = torch.as_tensor(labels, dtype=torch.long)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=steps)
    nll = torch.nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        loss = nll(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp())


def conformal_qhat(true_probs, alpha):
    """Split-conformal cut-off from validation fields' true-crop probabilities."""
    scores = 1.0 - np.asarray(true_probs, dtype=np.float64)
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def plausible_set(field_probs, qhat):
    """Crops with probability >= 1 - qhat; never empty (top crop always in)."""
    keep = np.where(field_probs >= 1.0 - qhat)[0].tolist()
    top = int(np.argmax(field_probs))
    if top not in keep:
        keep.append(top)
    return sorted(keep, key=lambda c: -field_probs[c])


def field_table(probs, target, instances):
    """Per field: (true crop, mean probabilities, n pixels). probs is (C, H, W)."""
    rows = []
    for fid in np.unique(instances):
        if fid == 0:
            continue
        mask = instances == fid
        labels = target[mask]
        labels = labels[labels != VOID]
        if labels.size == 0:
            continue
        true = int(np.bincount(labels, minlength=VOID + 1).argmax())
        mean = probs[:, mask].mean(axis=1)
        mean[VOID] = 0.0
        mean = mean / max(mean.sum(), 1e-9)
        rows.append((true, mean, int(mask.sum())))
    return rows


# --------------------------------------------------------------------------- #
#  Passes over a fold
# --------------------------------------------------------------------------- #


def run_fold(model, ds, device, batch_size, num_workers, root, fn):
    """Call fn(pid, logits(C,H,W) numpy float32, target(H,W), instances(H,W))."""
    loader = tdata.DataLoader(_WithId(ds), batch_size=batch_size, shuffle=False,
                              num_workers=num_workers,
                              collate_fn=lambda b: utils.pad_collate(b, pad_value=0))
    with torch.no_grad():
        for (x, dates), ids in loader:
            out = model(x.to(device), batch_positions=dates.to(device)).float().cpu().numpy()
            for pid, logits in zip(ids.tolist(), out):
                target = np.load(os.path.join(root, "ANNOTATIONS", "TARGET_{}.npy".format(pid)))[0].astype(int)
                inst_path = os.path.join(root, "INSTANCE_ANNOTATIONS", "INSTANCES_{}.npy".format(pid))
                instances = np.load(inst_path) if os.path.exists(inst_path) else None
                fn(pid, logits, target, instances)


def softmax_np(logits, t=1.0):
    z = logits / t
    z = z - z.max(axis=0, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=0, keepdims=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset_folder", required=True)
    p.add_argument("--weight_folder", required=True)
    p.add_argument("--fold", default=1, type=int)
    p.add_argument("--alpha", default=0.10, type=float, help="1 - promised coverage")
    p.add_argument("--pixels_per_patch", default=2000, type=int,
                   help="Random labelled pixels per validation patch used to fit T")
    p.add_argument("--batch_size", default=4, type=int)
    p.add_argument("--num_workers", default=4, type=int)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    from webapp.inference import load_bundle

    device = args.device if torch.cuda.is_available() else "cpu"
    bundle = load_bundle(args.weight_folder, args.fold, device=device)
    model = bundle.model
    root = args.dataset_folder
    _, val_fold, test_fold = FOLD_SEQUENCE[args.fold - 1]
    mk = lambda folds: Pastis_Dataset(folder=root, norm=True, target="semantic", folds=folds,
                                      reference_date=bundle.config.get("ref_date", "2018-09-01"),
                                      sats=["S2"])
    rng = np.random.default_rng(0)

    # ---- validation pass 1: pixels for the temperature ----------------------
    sample_logits, sample_labels = [], []

    def collect(pid, logits, target, instances):
        idx = np.flatnonzero(target.ravel() != VOID)
        if idx.size == 0:
            return
        idx = rng.choice(idx, min(args.pixels_per_patch, idx.size), replace=False)
        sample_logits.append(logits.reshape(logits.shape[0], -1)[:, idx].T)
        sample_labels.append(target.ravel()[idx])

    print("Validation fold {}: fitting the temperature...".format(val_fold))
    ds_val = mk(val_fold)
    run_fold(model, ds_val, device, args.batch_size, args.num_workers, root, collect)
    vl, vy = np.concatenate(sample_logits), np.concatenate(sample_labels)
    temperature = fit_temperature(vl, vy)
    print("  T = {:.3f}".format(temperature))

    # ---- validation pass 2: field scores for conformal ----------------------
    val_true_probs = []
    has_fields = {"val": True, "test": True}

    def collect_fields(pid, logits, target, instances):
        if instances is None:
            has_fields["val"] = False
            return
        for true, mean, _ in field_table(softmax_np(logits, temperature), target, instances):
            val_true_probs.append(mean[true])

    run_fold(model, ds_val, device, args.batch_size, args.num_workers, root, collect_fields)
    qhat = conformal_qhat(val_true_probs, args.alpha) if val_true_probs else None

    # ---- test pass: everything we report ------------------------------------
    edges = np.linspace(0, 1, 101)
    hist = {k: np.zeros(100) for k in ("px_right", "px_wrong", "f_right", "f_wrong")}
    px_conf_raw, px_conf_cal, px_ok = [], [], []
    covered, sizes = [], []

    def evaluate(pid, logits, target, instances):
        p_raw = softmax_np(logits)
        p_cal = softmax_np(logits, temperature)
        pred = p_cal.argmax(0)
        lab = target != VOID
        ok = (pred == target)[lab]
        conf = p_cal.max(0)[lab]
        hist["px_right"] += np.histogram(conf[ok], edges)[0]
        hist["px_wrong"] += np.histogram(conf[~ok], edges)[0]
        sel = rng.choice(ok.size, min(args.pixels_per_patch, ok.size), replace=False) if ok.size else []
        px_conf_raw.append(p_raw.max(0)[lab][sel]); px_conf_cal.append(conf[sel]); px_ok.append(ok[sel])
        if instances is None:
            has_fields["test"] = False
            return
        for true, mean, _ in field_table(p_cal, target, instances):
            right = int(np.argmax(mean)) == true
            hist["f_right" if right else "f_wrong"] += np.histogram([mean.max()], edges)[0]
            if qhat is not None:
                s = plausible_set(mean, qhat)
                covered.append(true in s)
                sizes.append(len(s))

    print("Test fold {}: measuring...".format(test_fold))
    run_fold(model, mk(test_fold), device, args.batch_size, args.num_workers, root, evaluate)

    raw, cal, ok = map(np.concatenate, (px_conf_raw, px_conf_cal, px_ok))
    report = {
        "fold": args.fold,
        "weight_folder": args.weight_folder,
        "pixels": {
            "auroc": auroc_from_hist(hist["px_right"], hist["px_wrong"]),
            "errors_found_pct_when_checking_least_confident_pct": errors_found_curve(
                hist["px_right"], hist["px_wrong"]),
            "ece_before_pct": ece(raw, ok),
            "ece_after_pct": ece(cal, ok),
        },
        "fields": None,
        "conformal": None,
    }
    if has_fields["test"]:
        report["fields"] = {
            "auroc": auroc_from_hist(hist["f_right"], hist["f_wrong"]),
            "errors_found_pct_when_checking_least_confident_pct": errors_found_curve(
                hist["f_right"], hist["f_wrong"]),
            "n_fields": int(hist["f_right"].sum() + hist["f_wrong"].sum()),
            "accuracy_pct": round(100 * hist["f_right"].sum()
                                  / max(1, hist["f_right"].sum() + hist["f_wrong"].sum()), 2),
        }
    if covered:
        sizes = np.array(sizes)
        report["conformal"] = {
            "alpha": args.alpha,
            "promised_coverage_pct": round(100 * (1 - args.alpha), 1),
            "measured_coverage_pct": round(100 * float(np.mean(covered)), 2),
            "mean_list_length": round(float(sizes.mean()), 3),
            "list_length_share_pct": dict(
                {str(k): round(100 * float((sizes == k).mean()), 2) for k in range(1, 4)},
                **{"4+": round(100 * float((sizes >= 4).mean()), 2)}),
            "n_val_fields": len(val_true_probs),
            "n_test_fields": len(covered),
        }

    fold_dir = os.path.join(args.weight_folder, "Fold_{}".format(args.fold))
    with open(os.path.join(fold_dir, "reliability.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    with open(os.path.join(fold_dir, "calibration.json"), "w") as fh:
        json.dump({"temperature": temperature, "qhat": qhat, "alpha": args.alpha,
                   "fitted_on": "validation fold {}".format(val_fold),
                   "n_val_fields": len(val_true_probs)}, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
