"""Build ReChorus MovieLens_1M Top-K splits from the GroupLens archive.

Based on ReChorus/data/MovieLens_1M/MovieLens-1M.ipynb (Top-K section).
Only GeneralModel columns are needed. Use UTC+8 explicitly to reproduce
the notebook's natural-day boundaries regardless of the server timezone.
"""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "references" / "ml-1m.zip"
DEST = ROOT / "ReChorus" / "data" / "MovieLens_1M"
URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
SHA256 = "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20"
COLS = ["user_id", "item_id", "time"]


def read_ratings():
    if ARCHIVE.exists():
        content = ARCHIVE.read_bytes()
    else:
        with urlopen(URL, timeout=120) as response:
            content = response.read()
    if sha256(content).hexdigest() != SHA256:
        raise ValueError(f"Unexpected SHA-256 for {ARCHIVE}, check the GroupLens archive")
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        ARCHIVE.write_bytes(content)
    with ZipFile(BytesIO(content)) as archive:
        raw = archive.read("ml-1m/ratings.dat")
    return pd.read_csv(BytesIO(raw.replace(b"::", b",")),
                       names=["user_id", "item_id", "rating", "time"])


def split_ratings(ratings):
    # Calculate the start day on all retained ratings, including those below 4.
    while True:
        pos = ratings[ratings.rating >= 4]
        users = pos.user_id.value_counts()
        items = pos.item_id.value_counts()
        keep = (ratings.user_id.isin(users[users >= 5].index)
                & ratings.item_id.isin(items[items >= 5].index))
        if keep.all():
            break
        ratings = ratings[keep]
    days = (ratings.time + 8 * 3600) // 86400
    pos = pos[COLS].copy()
    pos["day"] = days.loc[pos.index] - days.min()
    first, second = (int(pos.day.max() * q) for q in (0.8, 0.9))
    train = pos[pos.day <= first]
    future = pos[pos.day > first].sort_values("time")
    future = future[future.user_id.isin(train.user_id) & future.item_id.isin(train.item_id)]
    splits = [train, future[future.day <= second], future[future.day > second]]
    frames = [df[COLS].copy() for df in splits]
    # The notebook reads the original IDs as strings, so its sorted order
    # is lexicographic. Both user and item index zero are reserved.
    for col in ("user_id", "item_id"):
        mapping = {v: k for k, v in enumerate(sorted(train[col].unique(), key=str), 1)}
        for frame in frames:
            frame[col] = frame[col].map(mapping)
    return frames


def sample_negatives(frame, items, clicked, seed):
    # Match the notebook's RandomState draw order. Reject duplicates and
    # each user's positives across all three splits, for evaluation only.
    rng = np.random.RandomState(seed)
    negatives = rng.choice(items, (len(frame), 99))
    for user, row in zip(frame.user_id, negatives):
        excluded = clicked[user].copy()
        if len(items) - len(excluded) < len(row):
            raise ValueError(f"Not enough negative items for user {user}")
        for j in range(len(row)):
            while row[j] in excluded:
                row[j] = rng.choice(items)
            excluded.add(row[j])
    return negatives.tolist()


def main():
    train, dev, test = split_ratings(read_ratings())
    if not train.time.max() < dev.time.min() <= dev.time.max() < test.time.min():
        raise ValueError("Overlapping time intervals")
    all_df = pd.concat([train, dev, test], ignore_index=True)
    if all_df.duplicated(["user_id", "item_id"]).any():
        raise ValueError("Duplicate positive user-item pairs")
    items = all_df.item_id.unique()
    clicked = all_df.groupby("user_id").item_id.agg(set).to_dict()
    for seed, frame in enumerate((dev, test), 1):
        frame["neg_items"] = sample_negatives(frame, items, clicked, seed)
    DEST.mkdir(parents=True, exist_ok=True)
    for name, frame, expected in (("train", train, (568761, 6032, 3125)),
                                  ("dev", dev, (2562, 214, 1198)),
                                  ("test", test, (2874, 226, 1260))):
        stats = (len(frame), frame.user_id.nunique(), frame.item_id.nunique())
        if stats != expected:
            raise ValueError(f"{name} has {stats}, expected {expected} from ReChorus")
        out = DEST / f"{name}.csv"
        frame.sort_values("time", kind="stable").to_csv(out, sep="\t", index=False)
        print(f"{name}: rows={stats[0]} users={stats[1]} items={stats[2]} "
              f"sha256={sha256(out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
