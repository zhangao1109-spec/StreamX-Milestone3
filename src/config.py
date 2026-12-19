"""Central configuration for the StreamX movie recommender.

Every path is derived from the repository root so the project runs unchanged
on Windows, Linux and macOS, inside or outside Docker.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
DOCS_DIR = ROOT / "docs"
FIGURES_DIR = DOCS_DIR / "figures"

RATINGS_PATH = DATA_DIR / "ml1m_ratings.dat"
ITEMS_PATH = DATA_DIR / "ml1m_items.dat"
USERS_PATH = DATA_DIR / "ml1m_users.dat"

CACHE_PATH = ARTIFACT_DIR / "cache.npz"
HISTORY_PATH = ARTIFACT_DIR / "history.npz"
CHECKPOINT_PATH = ARTIFACT_DIR / "neumf_best.pt"
META_PATH = ARTIFACT_DIR / "meta.json"

# Evaluation protocol (identical to Milestone 1 / Milestone 2):
# one held-out positive + 99 sampled negatives, fixed seed shared by every run.
EVAL_SEED = 999
TEST_EVAL_SEED = 888
TOP_K = 10

# Best hyper-parameter combination selected by the Milestone 2 DoE study
# (3 factors x 3 levels = 27 combinations x 5 seeds = 135 training runs).
BEST_CONFIG = {
    "lr": 5e-4,
    "batch_size": 256,
    "neg_ratio": 6,
    "seed": 104,
    "max_epochs": 20,
    "patience": 3,
}

# MovieLens 1M demographic code books (used by the UI).
AGE_LABELS = {
    "1": "Under 18",
    "18": "18-24",
    "25": "25-34",
    "35": "35-44",
    "45": "45-49",
    "50": "50-55",
    "56": "56+",
}

OCCUPATION_LABELS = {
    0: "other",
    1: "academic / educator",
    2: "artist",
    3: "clerical / admin",
    4: "college / grad student",
    5: "customer service",
    6: "doctor / health care",
    7: "executive / managerial",
    8: "farmer",
    9: "homemaker",
    10: "K-12 student",
    11: "lawyer",
    12: "programmer",
    13: "retired",
    14: "sales / marketing",
    15: "scientist",
    16: "self-employed",
    17: "technician / engineer",
    18: "tradesman / craftsman",
    19: "unemployed",
    20: "writer",
}
