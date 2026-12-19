"""Inference service: loads the trained checkpoint and answers UI queries.

Everything the UI needs is served from memory:
  * per-user recommendations (unseen items only)
  * user profile and rating history
  * movie search / details
  * item-to-item similarity from the learned GMF item embeddings
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from .config import (
    AGE_LABELS,
    CHECKPOINT_PATH,
    HISTORY_PATH,
    META_PATH,
    OCCUPATION_LABELS,
    TOP_K,
)
from .data import load_cache, load_items, load_users
from .model import NeuMF


class Recommender:
    def __init__(self, checkpoint: Path = CHECKPOINT_PATH):
        if not checkpoint.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint}\n"
                "Train the model first:  python -m src.train"
            )
        blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
        arch = blob["arch"]
        self.model = NeuMF(
            arch["n_users"], arch["n_items"],
            gmf_dim=arch["gmf_dim"], mlp_dim=arch["mlp_dim"],
            mlp_layers=arch["mlp_layers"],
        )
        self.model.load_state_dict(blob["state_dict"])
        self.model.eval()

        self.user_ids: List[int] = blob["user_ids"]
        self.item_ids: List[int] = blob["item_ids"]
        self.info: dict = blob["info"]
        self.n_users = arch["n_users"]
        self.n_items = arch["n_items"]

        self.user_index = {u: k for k, u in enumerate(self.user_ids)}
        self.item_index = {i: k for k, i in enumerate(self.item_ids)}

        self.items_meta = load_items()
        self.users_meta = load_users()

        # Rebuild the rating history from the cache so the UI can show what the
        # user has already seen and which items must be filtered out.
        z = load_cache()
        self._build_history(z)

        # Popularity from the training split, used as an explanatory signal.
        counts = np.zeros(self.n_items, dtype=np.int64)
        np.add.at(counts, z["train_i"], 1)
        self.item_popularity = counts
        order = np.argsort(-counts)
        n_head = int(0.2 * self.n_items)
        n_tail = int(0.6 * self.n_items)
        self.bucket = np.full(self.n_items, "mid", dtype=object)
        self.bucket[order[:n_head]] = "head"
        self.bucket[order[n_tail:]] = "tail"

        # Item-item similarity from the GMF item embeddings (cosine).
        gmf_item = self.model.gmf_item.weight.detach()
        norm = gmf_item / (gmf_item.norm(dim=1, keepdim=True) + 1e-8)
        self._item_emb = norm

        self.meta = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}

    # -------------------------------------------------------------- internals
    def _build_history(self, z) -> None:
        """Per-user interaction lists, newest first, with original ids."""
        hist: Dict[int, List[tuple]] = {}
        for split, su, si, sr in (
            ("train", z["train_u"], z["train_i"], z["train_r"]),
            ("val", z["val_u"], z["val_i"], z["val_r"]),
            ("test", z["test_u"], z["test_i"], z["test_r"]),
        ):
            for u, i, r in zip(su.tolist(), si.tolist(), sr.tolist()):
                hist.setdefault(int(u), []).append((int(i), int(r), split))

        self.seen = {u: {i for i, _, _ in v} for u, v in hist.items()}
        self.history = {}
        for u, rows in hist.items():
            rows.sort(key=lambda x: (x[2] != "test", x[2] != "val"))
            self.history[u] = rows
        self.history_arrays = {
            u: (np.array([r[0] for r in rows], np.int64),
                np.array([r[1] for r in rows], np.int8))
            for u, rows in hist.items()
        }

    def _movie(self, internal_idx: int) -> dict:
        orig = self.item_ids[internal_idx]
        title, genres = self.items_meta.get(orig, (f"Movie {orig}", []))
        return {
            "item_id": orig,
            "title": title,
            "genres": genres,
            "popularity": int(self.item_popularity[internal_idx]),
            "bucket": str(self.bucket[internal_idx]),
        }

    def _profile(self, internal_idx: int) -> dict:
        orig = self.user_ids[internal_idx]
        meta = self.users_meta.get(orig)
        if not meta:
            return {"user_id": orig, "gender": "?", "age": "?", "occupation": "?", "zip": "?"}
        gender, age, occ, zipc = meta
        return {
            "user_id": orig,
            "gender": gender,
            "age_code": age,
            "age_label": AGE_LABELS.get(age, age),
            "occupation": OCCUPATION_LABELS.get(occ, str(occ)),
            "zip": zipc,
        }

    # ------------------------------------------------------------- public API
    @torch.no_grad()
    def _score_all(self, user_idx: int) -> np.ndarray:
        u = torch.full((self.n_items,), user_idx, dtype=torch.long)
        i = torch.arange(self.n_items, dtype=torch.long)
        logits = self.model(u, i)
        return torch.sigmoid(logits).numpy()

    def recommend(self, user_id: int, top_n: int = 10, include_seen: bool = False) -> dict:
        if user_id not in self.user_index:
            raise KeyError(f"Unknown user id {user_id}")
        uidx = self.user_index[user_id]
        scores = self._score_all(uidx)

        candidates = np.arange(self.n_items)
        if not include_seen:
            seen = self.seen.get(uidx, set())
            if seen:
                mask = np.ones(self.n_items, dtype=bool)
                mask[list(seen)] = False
                candidates = candidates[mask]

        top_n = max(1, min(top_n, len(candidates)))
        part = np.argpartition(-scores[candidates], top_n - 1)[:top_n]
        picked = candidates[part]
        picked = picked[np.argsort(-scores[picked])]

        recs = []
        for rank, idx in enumerate(picked, start=1):
            item = self._movie(int(idx))
            item["rank"] = rank
            item["score"] = round(float(scores[idx]), 4)
            recs.append(item)

        prof = self._profile(uidx)
        n_rated = len(self.history.get(uidx, []))
        n_liked = int((self.history_arrays[uidx][1] >= 4).sum())
        prof.update({"ratings": n_rated, "liked": n_liked})

        return {"profile": prof, "recommendations": recs,
                "candidates_scored": int(len(candidates))}

    def user_history(self, user_id: int, limit: int = 60) -> dict:
        if user_id not in self.user_index:
            raise KeyError(f"Unknown user id {user_id}")
        uidx = self.user_index[user_id]
        rows = self.history.get(uidx, [])[:limit]
        out = []
        for i, r, split in rows:
            m = self._movie(i)
            m.update({"rating": int(r), "split": split})
            out.append(m)
        return {"profile": self._profile(uidx), "history": out,
                "total": len(self.history.get(uidx, []))}

    def search_movies(self, query: str, limit: int = 20) -> List[dict]:
        q = (query or "").strip().lower()
        if not q:
            return []
        hits = []
        for idx, orig in enumerate(self.item_ids):
            title, genres = self.items_meta.get(orig, ("", []))
            if q in title.lower() or any(q in g.lower() for g in genres):
                hits.append(idx)
            if len(hits) >= limit * 4:
                break
        hits.sort(key=lambda k: -self.item_popularity[k])
        return [self._movie(i) for i in hits[:limit]]

    @torch.no_grad()
    def similar_movies(self, item_id: int, top_n: int = 10) -> List[dict]:
        if item_id not in self.item_index:
            raise KeyError(f"Unknown item id {item_id}")
        idx = self.item_index[item_id]
        sims = (self._item_emb @ self._item_emb[idx]).numpy()
        sims[idx] = -2.0
        picked = np.argsort(-sims)[:top_n]
        out = []
        for rank, j in enumerate(picked, start=1):
            m = self._movie(int(j))
            m["rank"] = rank
            m["similarity"] = round(float(sims[j]), 4)
            out.append(m)
        return out

    def movie_detail(self, item_id: int) -> dict:
        if item_id not in self.item_index:
            raise KeyError(f"Unknown item id {item_id}")
        idx = self.item_index[item_id]
        m = self._movie(idx)
        m["similar"] = self.similar_movies(item_id, top_n=8)
        return m

    def popular_movies(self, limit: int = 24) -> List[dict]:
        """Most-rated movies in the training split, for catalogue browsing."""
        picked = np.argsort(-self.item_popularity)[:limit]
        out = []
        for rank, idx in enumerate(picked, start=1):
            m = self._movie(int(idx))
            m["rank"] = rank
            out.append(m)
        return out

    def random_user(self, seed: Optional[int] = None) -> int:
        rng = np.random.default_rng(seed)
        return int(self.user_ids[int(rng.integers(0, self.n_users))])

    def overview(self) -> dict:
        return {
            "model": "NeuMF (Neural Matrix Factorization)",
            "architecture": self.meta.get("architecture", {}),
            "metrics": {
                "validation": {"hr10": self.info.get("val_hr10"),
                               "ndcg10": self.info.get("val_ndcg10")},
                "test": {"hr10": self.info.get("test_hr10"),
                         "ndcg10": self.info.get("test_ndcg10")},
            },
            "config": self.info.get("config", {}),
            "counts": self.meta.get("counts", {}),
            "protocol": self.meta.get("evaluation_protocol", {}),
            "top_k": TOP_K,
            "selection_note": self.meta.get("selection_note", ""),
            "user_range": [int(self.user_ids[0]), int(self.user_ids[-1])],
            "n_users": self.n_users,
            "n_items": self.n_items,
        }
