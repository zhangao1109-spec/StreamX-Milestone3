"""NeuMF: Neural Matrix Factorization (He et al., WWW 2017).

Architecture as fixed in the Milestone 1 specification:
  * GMF branch  - 16-dimensional user/item embeddings, element-wise product
  * MLP branch  - 64-dimensional embeddings, hidden layers 64-32-16-8, ReLU
  * Fusion      - concatenation (16 + 8) -> a single sigmoid output
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class NeuMF(nn.Module):
    def __init__(
        self,
        n_users: int,
        n_items: int,
        gmf_dim: int = 16,
        mlp_dim: int = 64,
        mlp_layers=(64, 32, 16, 8),
    ):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.gmf_dim = gmf_dim
        self.mlp_dim = mlp_dim
        self.mlp_layers = tuple(mlp_layers)

        self.gmf_user = nn.Embedding(n_users, gmf_dim)
        self.gmf_item = nn.Embedding(n_items, gmf_dim)
        self.mlp_user = nn.Embedding(n_users, mlp_dim)
        self.mlp_item = nn.Embedding(n_items, mlp_dim)

        layers = []
        in_dim = mlp_dim * 2
        for hidden in mlp_layers:
            layers.append(nn.Linear(in_dim, hidden))
            layers.append(nn.ReLU())
            in_dim = hidden
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(gmf_dim + mlp_layers[-1], 1)

        self._init_weights()

    def _init_weights(self) -> None:
        for emb in (self.gmf_user, self.gmf_item, self.mlp_user, self.mlp_item):
            nn.init.normal_(emb.weight, mean=0.0, std=0.01)
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.xavier_uniform_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, u: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        """Return raw logits; apply sigmoid for a relevance probability."""
        gmf = self.gmf_user(u) * self.gmf_item(i)
        mlp_in = torch.cat([self.mlp_user(u), self.mlp_item(i)], dim=-1)
        mlp_out = self.mlp(mlp_in)
        return self.out(torch.cat([gmf, mlp_out], dim=-1)).squeeze(-1)

    # ------------------------------------------------------------------ utils
    def config(self) -> dict:
        return {
            "n_users": self.n_users,
            "n_items": self.n_items,
            "gmf_dim": self.gmf_dim,
            "mlp_dim": self.mlp_dim,
            "mlp_layers": list(self.mlp_layers),
        }


class GMF(nn.Module):
    """Plain matrix factorization baseline used in the Milestone 2 report."""

    def __init__(self, n_users: int, n_items: int, dim: int = 16):
        super().__init__()
        self.u = nn.Embedding(n_users, dim)
        self.i = nn.Embedding(n_items, dim)
        self.out = nn.Linear(dim, 1)
        nn.init.normal_(self.u.weight, 0.0, 0.01)
        nn.init.normal_(self.i.weight, 0.0, 0.01)
        nn.init.xavier_uniform_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, u: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        return self.out(self.u(u) * self.i(i)).squeeze(-1)


def build_train_arrays(z, neg_ratio: int, seed: int):
    """Positives (rating >= 4) plus uniformly sampled negatives.

    The negative pool is every item except the user's own positive items.
    """
    rng = np.random.default_rng(seed)
    tu, ti, tr = z["train_u"], z["train_i"], z["train_r"]
    n_items = int(z["n_items"])
    n_users = int(z["n_users"])

    pos_mask = tr >= 4
    pu, pi = tu[pos_mask], ti[pos_mask]

    order = np.argsort(pu, kind="stable")
    pu, pi = pu[order], pi[order]
    counts = np.bincount(pu, minlength=n_users)

    forbidden = np.zeros((n_users, n_items), dtype=bool)
    forbidden[pu, pi] = True

    u_out, i_out, y_out = [], [], []
    start = 0
    for u in range(n_users):
        c = counts[u]
        if c == 0:
            continue
        upos = pu[start : start + c]
        ipos = pi[start : start + c]
        start += c

        u_out.append(upos)
        i_out.append(ipos)
        y_out.append(np.ones(c, dtype=np.float32))

        cand = rng.integers(0, n_items, size=(c, neg_ratio))
        bad = forbidden[u][cand]
        while bad.any():
            redraw = rng.integers(0, n_items, size=(c, neg_ratio))
            cand[bad] = redraw[bad]
            bad = forbidden[u][cand]

        u_out.append(np.repeat(upos, neg_ratio))
        i_out.append(cand.reshape(-1))
        y_out.append(np.zeros(c * neg_ratio, dtype=np.float32))

    return (
        np.concatenate(u_out),
        np.concatenate(i_out),
        np.concatenate(y_out),
    )


@torch.no_grad()
def evaluate(model, eval_u, eval_pos, eval_neg, device, k: int = 10, chunk: int = 2048):
    """HR@k and NDCG@k under the 1 positive + 99 negatives protocol."""
    model.eval()
    hr = ndcg = 0.0
    n = len(eval_u)
    for s in range(0, n, chunk):
        eu = torch.from_numpy(eval_u[s : s + chunk]).to(device)
        ep = torch.from_numpy(eval_pos[s : s + chunk]).to(device)
        en = torch.from_numpy(eval_neg[s : s + chunk]).to(device)
        bu = eu.unsqueeze(1).expand(-1, 100).reshape(-1)
        bi = torch.cat([ep.unsqueeze(1), en], dim=1).reshape(-1)
        scores = model(bu, bi).view(-1, 100)
        topk = torch.topk(scores, k, dim=1).indices
        hit = (topk == 0).any(dim=1)
        hr += hit.sum().item()
        pos_rank = (topk == 0).float().argmax(dim=1)
        ndcg += (1.0 / torch.log2(pos_rank.float() + 2))[hit].sum().item()
    return hr / n, ndcg / n
