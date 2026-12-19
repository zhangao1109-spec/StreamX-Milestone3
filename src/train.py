"""Train the final NeuMF model with the Milestone 2 winning configuration.

Usage
-----
    python -m src.train                 # train + save artifacts/neumf_best.pt
    python -m src.train --device cpu    # force CPU

The script writes three artifacts:
  artifacts/cache.npz       split + fixed evaluation candidate sets
  artifacts/neumf_best.pt   weights + id maps + training metadata
  artifacts/meta.json       human-readable model card (metrics, config, counts)
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .config import BEST_CONFIG, CHECKPOINT_PATH, META_PATH, TOP_K
from .data import build_cache, load_cache
from .model import NeuMF, build_train_arrays, evaluate


def train(
    lr: float,
    batch_size: int,
    neg_ratio: int,
    seed: int,
    max_epochs: int = 20,
    patience: int = 3,
    device: torch.device | None = None,
    verbose: bool = True,
):
    """Train with early stopping on validation NDCG@10. Returns (model, info)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    z = load_cache()
    n_users, n_items = int(z["n_users"]), int(z["n_items"])
    val_u, val_pos, val_neg = z["eval_u"], z["eval_pos"], z["eval_neg"]

    t0 = time.time()
    u_arr, i_arr, y_arr = build_train_arrays(z, neg_ratio, seed)
    n_samples = len(u_arr)
    if verbose:
        print(f"device={device}  train samples={n_samples:,}", flush=True)

    ut = torch.from_numpy(u_arr).to(device)
    it_ = torch.from_numpy(i_arr).to(device)
    yt = torch.from_numpy(y_arr).to(device)

    model = NeuMF(n_users, n_items).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()

    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    best_ndcg, best_hr, best_epoch, best_state = -1.0, -1.0, -1, None
    no_improve = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_samples, device=device, generator=generator)
        total_loss = torch.zeros((), device=device)
        nb = 0
        for s in range(0, n_samples, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = bce(model(ut[idx], it_[idx]), yt[idx])
            loss.backward()
            opt.step()
            total_loss += loss.detach()
            nb += 1

        hr, ndcg = evaluate(model, val_u, val_pos, val_neg, device, k=TOP_K)
        epoch_loss = total_loss.item() / nb
        history.append(
            {"epoch": epoch, "loss": round(epoch_loss, 5),
             "val_hr10": round(hr, 5), "val_ndcg10": round(ndcg, 5)}
        )
        marker = ""
        if ndcg > best_ndcg:
            best_ndcg, best_hr, best_epoch = ndcg, hr, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            marker = " *"
        else:
            no_improve += 1
        if verbose:
            print(f"  epoch {epoch:2d}  loss={epoch_loss:.4f}  "
                  f"HR@10={hr:.4f}  NDCG@10={ndcg:.4f}{marker}", flush=True)
        if no_improve >= patience:
            if verbose:
                print(f"  early stop at epoch {epoch}", flush=True)
            break

    model.load_state_dict(best_state)
    model.eval()

    test_hr, test_ndcg = evaluate(
        model, z["test_eval_u"], z["test_eval_pos"], z["test_eval_neg"], device, k=TOP_K
    )

    info = {
        "config": {"lr": lr, "batch_size": batch_size, "neg_ratio": neg_ratio,
                   "seed": seed, "max_epochs": max_epochs, "patience": patience},
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "val_hr10": round(best_hr, 5),
        "val_ndcg10": round(best_ndcg, 5),
        "test_hr10": round(test_hr, 5),
        "test_ndcg10": round(test_ndcg, 5),
        "train_time_s": round(time.time() - t0, 1),
        "history": history,
    }
    return model, info, z


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the StreamX NeuMF recommender")
    ap.add_argument("--lr", type=float, default=BEST_CONFIG["lr"])
    ap.add_argument("--batch_size", type=int, default=BEST_CONFIG["batch_size"])
    ap.add_argument("--neg_ratio", type=int, default=BEST_CONFIG["neg_ratio"])
    ap.add_argument("--seed", type=int, default=BEST_CONFIG["seed"])
    ap.add_argument("--max_epochs", type=int, default=BEST_CONFIG["max_epochs"])
    ap.add_argument("--patience", type=int, default=BEST_CONFIG["patience"])
    ap.add_argument("--device", default=None, choices=[None, "cpu", "cuda"])
    ap.add_argument("--out", type=Path, default=CHECKPOINT_PATH)
    args = ap.parse_args()

    device = torch.device(args.device) if args.device else None

    print("Preparing data cache ...", flush=True)
    build_cache()

    model, info, z = train(
        lr=args.lr,
        batch_size=args.batch_size,
        neg_ratio=args.neg_ratio,
        seed=args.seed,
        max_epochs=args.max_epochs,
        patience=args.patience,
        device=device,
    )

    used_device = next(model.parameters()).device
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "arch": model.config(),
            "user_ids": z["user_ids"].tolist(),
            "item_ids": z["item_ids"].tolist(),
            "info": info,
        },
        args.out,
    )

    counts = {
        "train_interactions": int(len(z["train_r"])),
        "train_positives": int((z["train_r"] >= 4).sum()),
        "val_interactions": int(len(z["val_r"])),
        "test_interactions": int(len(z["test_r"])),
        "eval_users_val": int(len(z["eval_u"])),
        "eval_users_test": int(len(z["test_eval_u"])),
        "users": int(z["n_users"]),
        "items": int(z["n_items"]),
    }

    meta = {
        "model": "NeuMF",
        "architecture": model.config(),
        "training": info,
        "counts": counts,
        "evaluation_protocol": {
            "description": "1 held-out positive + 99 sampled negatives, "
                           "HR@10 and NDCG@10, fixed candidate seed",
            "k": TOP_K,
        },
        "selection_note": (
            "Hyper-parameters selected by the Milestone 2 design-of-experiments study "
            "(3 factors x 3 levels = 27 combinations x 5 seeds = 135 runs, "
            "manual tuning only, no automated search)."
        ),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(used_device),
        },
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== Final model ===")
    print(f"  best epoch      : {info['best_epoch']} / {info['epochs_run']} run")
    print(f"  validation      : HR@10={info['val_hr10']:.4f}  NDCG@10={info['val_ndcg10']:.4f}")
    print(f"  test            : HR@10={info['test_hr10']:.4f}  NDCG@10={info['test_ndcg10']:.4f}")
    print(f"  checkpoint      : {args.out}")
    print(f"  model card      : {META_PATH}")


if __name__ == "__main__":
    main()
