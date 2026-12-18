"""Streaming loaders and deterministic splits for the Zen dataset."""
from __future__ import annotations

import ast
import csv
import gzip
import io
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, Mapping, Optional, Sequence, Set, Tuple

# Zen articles can contain very long HTML/text fields.
csv.field_size_limit(100_000_000)


@dataclass(frozen=True)
class UserRatings:
    user_id: str
    train: Dict[str, int]
    test: Dict[str, int]


@dataclass(frozen=True)
class ItemMeta:
    item_id: str
    title: str
    content: str


def _member_path(name: str) -> str:
    name = name.lstrip("/")
    if name.startswith("zen_dataset/"):
        return name
    return f"zen_dataset/{name}"


def _open_member(archive_path: str | Path, member: str):
    """Yield a UTF-8 text stream for a member of the outer tar.gz archive."""
    tar = tarfile.open(archive_path, mode="r:gz")
    raw = tar.extractfile(_member_path(member))
    if raw is None:
        tar.close()
        raise FileNotFoundError(f"Member not found in archive: {member}")
    binary = gzip.GzipFile(fileobj=raw) if member.endswith(".gz") else raw
    text = io.TextIOWrapper(binary, encoding="utf-8", errors="replace", newline="")
    try:
        yield text
    finally:
        text.close()
        tar.close()


def iter_user_ratings(archive_path: str | Path) -> Iterator[UserRatings]:
    """Stream user train/test ratings without extracting the 700+ MB archive."""
    stream = _open_member(archive_path, "user_ratings.gz")
    text = next(stream)
    try:
        for row in csv.DictReader(text):
            user_id = str(row["userId"])
            train = {str(k): int(v) for k, v in ast.literal_eval(row["trainRatings"]).items()}
            test = {str(k): int(v) for k, v in ast.literal_eval(row["testRatings"]).items()}
            yield UserRatings(user_id=user_id, train=train, test=test)
    finally:
        stream.close()


def load_user_ratings(
    archive_path: str | Path,
    max_users: Optional[int] = None,
    user_ids: Optional[Set[str]] = None,
) -> list[UserRatings]:
    """Load a deterministic prefix or an explicit set of users.

    The source file has a stable order.  The notebook records the selected user IDs,
    so a subset can be reproduced without uploading the source data.
    """
    result: list[UserRatings] = []
    for row in iter_user_ratings(archive_path):
        if user_ids is not None and row.user_id not in user_ids:
            continue
        result.append(row)
        if max_users is not None and len(result) >= max_users:
            break
    return result


def iter_item_meta(archive_path: str | Path) -> Iterator[ItemMeta]:
    stream = _open_member(archive_path, "item_meta.gz")
    text = next(stream)
    try:
        for row in csv.DictReader(text):
            yield ItemMeta(
                item_id=str(row["itemId"]),
                title=row.get("title", "") or "",
                content=row.get("content", "") or "",
            )
    finally:
        stream.close()


def load_item_meta(
    archive_path: str | Path,
    item_ids: Optional[Set[str]] = None,
) -> Dict[str, ItemMeta]:
    result: Dict[str, ItemMeta] = {}
    for item in iter_item_meta(archive_path):
        if item_ids is None or item.item_id in item_ids:
            result[item.item_id] = item
    return result


def load_item_counts(archive_path: str | Path) -> Dict[str, int]:
    """Load the item popularity table (columns: index, count, itemId)."""
    stream = _open_member(archive_path, "item_counts.csv")
    text = next(stream)
    result: Dict[str, int] = {}
    try:
        for row in csv.DictReader(text):
            result[str(row["itemId"])] = int(row["count"])
    finally:
        stream.close()
    return result


def split_train_history(
    train_ratings: Mapping[str, int],
    validation_fraction: float = 0.2,
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """Deterministic per-user split when timestamps are unavailable.

    Positive interactions are ordered by item ID and the tail is held out for
    validation.  Negative observations remain in the attractiveness pool.
    """
    positives = sorted(str(item) for item, rating in train_ratings.items() if int(rating) == 1)
    if len(positives) < 2:
        return dict(train_ratings), {}
    n_val = max(1, int(round(len(positives) * validation_fraction)))
    val_ids = set(positives[-n_val:])
    history = {str(item): int(rating) for item, rating in train_ratings.items() if item not in val_ids}
    validation = {item: int(train_ratings[item]) for item in val_ids}
    return history, validation


def positive_history(train_ratings: Mapping[str, int]) -> list[str]:
    return sorted(str(item) for item, rating in train_ratings.items() if int(rating) == 1)
