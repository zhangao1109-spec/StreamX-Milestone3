"""End-to-end checks for the trained recommender and the HTTP API.

Usage:
    python -m tests.test_recommender            # model + API checks (server must run)
    python -m tests.test_recommender --offline  # model checks only
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(ok), detail))
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail else ""), flush=True)


def offline_checks() -> None:
    from src.recommender import Recommender

    rec = Recommender()
    check("checkpoint loads", rec.n_users > 0 and rec.n_items > 0,
          f"{rec.n_users} users / {rec.n_items} items")

    r = rec.recommend(1, top_n=10)
    recs = r["recommendations"]
    check("top-10 returned", len(recs) == 10, f"got {len(recs)}")
    check("scores descending",
          all(recs[i]["score"] >= recs[i + 1]["score"] for i in range(len(recs) - 1)))
    check("scores in (0,1)", all(0.0 < m["score"] < 1.0 for m in recs))
    check("titles resolved", all(m["title"] and not m["title"].startswith("Movie ") for m in recs))
    check("no already-seen items",
          not ({m["item_id"] for m in recs} & {rec.item_ids[i] for i in rec.seen[rec.user_index[1]]}))

    hist = rec.user_history(1, limit=200)
    check("history non-empty", len(hist["history"]) > 0, f"{hist['total']} ratings")
    check("profile has gender/age",
          hist["profile"]["gender"] in {"M", "F"} and hist["profile"]["age_label"])

    hits = rec.search_movies("Toy Story")
    check("search finds Toy Story", any("Toy Story" in h["title"] for h in hits),
          f"{len(hits)} hits")

    sim = rec.similar_movies(1, top_n=5)
    check("similar movies returned", len(sim) == 5)
    check("similar excludes itself", all(s["item_id"] != 1 for s in sim))
    check("similarity descending",
          all(sim[i]["similarity"] >= sim[i + 1]["similarity"] for i in range(len(sim) - 1)))

    bad = False
    try:
        rec.recommend(999999)
    except KeyError:
        bad = True
    check("unknown user raises KeyError", bad)

    pop = rec.popular_movies(limit=10)
    check("popular movies returned", len(pop) == 10)
    check("popular sorted by rating count",
          all(pop[i]["popularity"] >= pop[i + 1]["popularity"] for i in range(len(pop) - 1)))

    ov = rec.overview()
    check("metrics present",
          ov["metrics"]["test"]["hr10"] is not None and ov["metrics"]["test"]["ndcg10"] is not None,
          f"HR@10={ov['metrics']['test']['hr10']} NDCG@10={ov['metrics']['test']['ndcg10']}")

    # Determinism: two calls must agree exactly.
    again = rec.recommend(1, top_n=10)["recommendations"]
    check("deterministic output",
          [m["item_id"] for m in again] == [m["item_id"] for m in recs])


def api_checks(base: str) -> None:
    def get(path: str):
        with urllib.request.urlopen(base + path, timeout=20) as fh:
            return json.loads(fh.read().decode("utf-8"))

    h = get("/api/health")
    check("GET /api/health", h.get("status") == "ok", f"{h.get('users')} users")

    ov = get("/api/overview")
    check("GET /api/overview", "metrics" in ov and ov["n_users"] > 0)

    r = get("/api/recommend?user_id=42&top_n=10")
    check("GET /api/recommend", len(r["recommendations"]) == 10)

    hist = get("/api/user/42/history?limit=20")
    check("GET /api/user/<id>/history", "history" in hist and "profile" in hist)

    s = get("/api/movies/search?q=Matrix")
    check("GET /api/movies/search", isinstance(s["results"], list), f"{len(s['results'])} hits")

    pop = get("/api/movies/popular?limit=10")
    check("GET /api/movies/popular", len(pop["results"]) == 10)
    check("popular sorted by rating count",
          all(pop["results"][i]["popularity"] >= pop["results"][i + 1]["popularity"]
              for i in range(len(pop["results"]) - 1)))
    check("popular top is American Beauty",
          pop["results"][0]["title"].startswith("American Beauty"),
          pop["results"][0]["title"])

    m = get("/api/movie/1")
    check("GET /api/movie/<id>", m["item_id"] == 1 and len(m["similar"]) > 0)

    with urllib.request.urlopen(base + "/", timeout=20) as fh:
        html = fh.read().decode("utf-8")
    check("GET / serves HTML", "<title>StreamX" in html)

    with urllib.request.urlopen(base + "/static/app.js", timeout=20) as fh:
        js = fh.read().decode("utf-8")
    check("GET /static/app.js", "loadRecommendations" in js)

    with urllib.request.urlopen(base + "/docs/figures/main_effect_nr.png", timeout=20) as fh:
        png = fh.read()
    check("GET /docs/figures/*.png", png[:8] == b"\x89PNG\r\n\x1a\n", f"{len(png)} bytes")

    try:
        get("/api/recommend?user_id=999999")
        check("unknown user -> 404", False, "no error raised")
    except urllib.error.HTTPError as exc:
        check("unknown user -> 404", exc.code == 404, f"HTTP {exc.code}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    offline_checks()
    if not args.offline:
        api_checks(args.base.rstrip("/"))

    failed = [n for n, ok, _ in CHECKS if not ok]
    print(f"\n{len(CHECKS) - len(failed)}/{len(CHECKS)} checks passed")
    if failed:
        print("FAILED: " + ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
