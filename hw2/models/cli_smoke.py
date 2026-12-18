"""Small local smoke run on the real archive; no data is written to Git."""
from __future__ import annotations

import argparse
from pathlib import Path

from .data import load_item_meta, load_user_ratings, split_train_history
from .recommender import ItemKNNIndex, filter_i2i, fit_attractiveness_model, fit_relevance_model, ndcg_at_k, recall_at_k, recommend_for_user


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("--users", type=int, default=200)
    ap.add_argument("--neighbors", type=int, default=20)
    args = ap.parse_args()

    users = load_user_ratings(args.archive, max_users=args.users)
    train = {u.user_id: u.train for u in users}
    # Candidate construction sees train only; test ratings are reserved for metrics.
    item_ids = set().union(*(set(u.train) for u in users))
    counts = {}
    for user in users:
        for item, rating in user.train.items():
            if int(rating) == 1:
                counts[item] = counts.get(item, 0) + 1
    meta = load_item_meta(args.archive, item_ids=item_ids)
    index = ItemKNNIndex.fit(meta)
    raw_i2i = index.build_i2i(k=args.neighbors)
    rel = fit_relevance_model(raw_i2i, meta, counts)
    filtered = filter_i2i(raw_i2i, meta, rel, counts)
    history = {u.user_id: split_train_history(u.train)[0] for u in users}
    attractiveness = fit_attractiveness_model(history, filtered, counts)
    vals = []
    for user in users:
        recs = recommend_for_user(user.train, filtered, counts, attractiveness, k=10)
        targets = [item for item, rating in user.test.items() if int(rating) == 1]
        if targets:
            vals.append((recall_at_k(recs, targets), ndcg_at_k(recs, targets)))
    print({"users": len(users), "items_with_meta": len(meta), "i2i_items": len(raw_i2i), "filtered_pairs": sum(map(len, filtered.values())), "evaluated_users": len(vals)})
    if vals:
        print({"mean_recall@10": sum(x[0] for x in vals) / len(vals), "mean_ndcg@10": sum(x[1] for x in vals) / len(vals)})


if __name__ == "__main__":
    main()
