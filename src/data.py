"""MovieLens 1M loading, time-ordered leave-one-out split and metadata.

The split and the evaluation candidate sets follow exactly the protocol used in
Milestone 1 and Milestone 2, so the metrics reported by the UI are directly
comparable with the DoE results in the Milestone 2 report.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .config import (
    CACHE_PATH,
    EVAL_SEED,
    ITEMS_PATH,
    RATINGS_PATH,
    TEST_EVAL_SEED,
    USERS_PATH,
)

Rating = Tuple[int, int, int, int]  # user, item, rating, timestamp


def _split_line(line: str) -> List[str]:
    """MovieLens 1M files are '::' separated, but tolerate tabs/spaces."""
    if "::" in line:
        return line.split("::")
    if "\t" in line:
        return line.split("\t")
    return line.split()


def load_ratings(path: Path = RATINGS_PATH) -> List[Rating]:
    ratings: List[Rating] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = _split_line(line)
            if len(parts) < 4:
                continue
            ratings.append((int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])))
    return ratings


def load_items(path: Path = ITEMS_PATH) -> Dict[int, Tuple[str, List[str]]]:
    """item id -> (title, genres)."""
    items: Dict[int, Tuple[str, List[str]]] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = _split_line(line)
            if len(parts) < 3:
                continue
            genres = [g for g in parts[2].split("|") if g]
            items[int(parts[0])] = (parts[1], genres)
    return items


def load_users(path: Path = USERS_PATH) -> Dict[int, Tuple[str, str, int, str]]:
    """user id -> (gender, age code, occupation code, zip)."""
    users: Dict[int, Tuple[str, str, int, str]] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = _split_line(line)
            if len(parts) < 5:
                continue
            users[int(parts[0])] = (parts[1], parts[2], int(parts[3]), parts[4])
    return users


def build_cache(cache_path: Path = CACHE_PATH, force: bool = False) -> Path:
    """Build the split cache plus the fixed validation / test candidate sets.

    A rating is relevant when it is >= 4 stars.  Users with at least three
    interactions contribute their latest interaction to the test set and their
    second latest to the validation set (time-ordered leave-one-out).
    """
    if cache_path.exists() and not force:
        return cache_path

    ratings = load_ratings()
    ratings.sort(key=lambda x: x[3])  # stable sort by timestamp

    by_user: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for u, i, r, _ in ratings:
        by_user[u].append((i, r))

    train, val, test = [], [], []
    for u in sorted(by_user):
        items = by_user[u]
        if len(items) >= 3:
            test.append((u, items[-1][0], items[-1][1]))
            val.append((u, items[-2][0], items[-2][1]))
            train.extend((u, it[0], it[1]) for it in items[:-2])
        else:
            train.extend((u, it[0], it[1]) for it in items)

    users = sorted({u for u, _, _ in train + val + test})
    items_all = sorted({i for _, i, _ in train + val + test})
    umap = {u: k for k, u in enumerate(users)}
    imap = {i: k for k, i in enumerate(items_all)}
    n_users, n_items = len(users), len(items_all)

    tr = [(umap[u], imap[i], r) for u, i, r in train]
    va = [(umap[u], imap[i], r) for u, i, r in val]
    te = [(umap[u], imap[i], r) for u, i, r in test]

    observed: Dict[int, set] = defaultdict(set)
    for u, i, _ in tr + va + te:
        observed[u].add(i)

    def sample_candidates(split, seed):
        rng = np.random.default_rng(seed)
        eu, ep, en = [], [], []
        for u, i, r in split:
            if r < 4:
                continue
            excl = observed[u]
            negs: List[int] = []
            while len(negs) < 99:
                c = int(rng.integers(0, n_items))
                if c not in excl and c != i and c not in negs:
                    negs.append(c)
            eu.append(u)
            ep.append(i)
            en.append(negs)
        return np.array(eu, np.int64), np.array(ep, np.int64), np.array(en, np.int64)

    val_u, val_pos, val_neg = sample_candidates(va, EVAL_SEED)
    test_u, test_pos, test_neg = sample_candidates(te, TEST_EVAL_SEED)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        train_u=np.array([x[0] for x in tr], np.int64),
        train_i=np.array([x[1] for x in tr], np.int64),
        train_r=np.array([x[2] for x in tr], np.int8),
        val_u=np.array([x[0] for x in va], np.int64),
        val_i=np.array([x[1] for x in va], np.int64),
        val_r=np.array([x[2] for x in va], np.int8),
        test_u=np.array([x[0] for x in te], np.int64),
        test_i=np.array([x[1] for x in te], np.int64),
        test_r=np.array([x[2] for x in te], np.int8),
        eval_u=val_u,
        eval_pos=val_pos,
        eval_neg=val_neg,
        test_eval_u=test_u,
        test_eval_pos=test_pos,
        test_eval_neg=test_neg,
        user_ids=np.array(users, np.int64),
        item_ids=np.array(items_all, np.int64),
        n_users=np.int64(n_users),
        n_items=np.int64(n_items),
    )
    return cache_path


def load_cache(cache_path: Path = CACHE_PATH):
    if not cache_path.exists():
        build_cache(cache_path)
    return np.load(cache_path, allow_pickle=False)
