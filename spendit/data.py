"""Load public post data into one schema and replace creator names with IDs.

Two input formats are accepted:
  * "trending": the daily YouTube trending files (video_id, trending_date, channel_title, ...)
  * "generic":  the CSV written by scripts/collect_youtube.py

`known_at` is the moment a post's view count could first have been seen. Features
for a new post only use earlier posts whose `known_at` is before it went live.
"""
from __future__ import annotations

import hashlib
import zipfile

import pandas as pd

CATEGORY_NAMES = {
    1: "Film & Animation", 2: "Autos & Vehicles", 10: "Music", 15: "Pets & Animals",
    17: "Sports", 19: "Travel & Events", 20: "Gaming", 22: "People & Blogs",
    23: "Comedy", 24: "Entertainment", 25: "News & Politics", 26: "Howto & Style",
    27: "Education", 28: "Science & Technology", 29: "Nonprofits & Activism",
    30: "Movies", 43: "Shows",
}

# How many days a collected view count is assumed to need before it is comparable.
MATURITY_DAYS = 7

COLUMNS = ["creator", "post_id", "published_at", "known_at", "title", "category",
           "tag_count", "views", "likes", "comments", "comments_disabled"]


def _category(value) -> str:
    try:
        return CATEGORY_NAMES.get(int(value), "Other")
    except (TypeError, ValueError):
        return str(value) if isinstance(value, str) and value else "Other"


def _tag_count(tags) -> int:
    if not isinstance(tags, str) or tags.strip() in ("", "[none]"):
        return 0
    return len(tags.split("|"))


def _from_trending(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    recorded = pd.to_datetime(df["trending_date"], format="%y.%d.%m", errors="coerce", utc=True)
    df["known_at"] = recorded + pd.Timedelta(hours=23, minutes=59)
    df["published_at"] = pd.to_datetime(df["publish_time"], errors="coerce", utc=True)
    df = df.rename(columns={"channel_title": "creator", "video_id": "post_id",
                            "comment_count": "comments"})
    df = df[~df["post_id"].astype(str).str.startswith("#")]
    # One row per video: the first day it appeared, so later growth is never used.
    df = df.sort_values("known_at", kind="stable").drop_duplicates("post_id", keep="first")
    df["category"] = df["category_id"].map(_category)
    df["tag_count"] = df["tags"].map(_tag_count)
    return df


def _from_generic(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
    df["known_at"] = df["published_at"] + pd.Timedelta(days=MATURITY_DAYS)
    df = df.rename(columns={"channel_id": "creator", "video_id": "post_id"})
    df["category"] = df["category_id"].map(_category)
    df = df.drop_duplicates("post_id", keep="first")
    return df


def pseudonyms(names) -> dict:
    """Stable IDs such as C014. This hides names on screen; it is not strong anonymisation."""
    ordered = sorted(set(names), key=lambda n: hashlib.sha256(n.encode("utf-8")).hexdigest())
    width = max(3, len(str(len(ordered))))
    return {name: f"C{i + 1:0{width}d}" for i, name in enumerate(ordered)}


def _read(path: str) -> pd.DataFrame:
    options = {"encoding": "utf-8", "encoding_errors": "replace"}
    if not zipfile.is_zipfile(path):
        return pd.read_csv(path, **options)
    with zipfile.ZipFile(path) as archive:  # some copies also carry macOS "__MACOSX" entries
        names = [n for n in archive.namelist() if n.lower().endswith(".csv") and not n.startswith("__MACOSX")]
        if len(names) != 1:
            raise ValueError(f"Expected one CSV inside {path}, found {len(names)}.")
        with archive.open(names[0]) as handle:
            return pd.read_csv(handle, **options)


def load(path: str) -> tuple[pd.DataFrame, str]:
    raw = _read(path)
    if {"trending_date", "channel_title", "publish_time"} <= set(raw.columns):
        df, kind = _from_trending(raw), "trending"
    elif {"channel_id", "video_id", "published_at"} <= set(raw.columns):
        df, kind = _from_generic(raw), "generic"
    else:
        raise ValueError("Unrecognised columns: " + ", ".join(raw.columns))

    for col in ("views", "likes", "comments"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "comments_disabled" not in df:
        df["comments_disabled"] = False
    df["comments_disabled"] = df["comments_disabled"].astype(str).str.lower().eq("true")
    df["title"] = df["title"].fillna("").astype(str)
    df = df.dropna(subset=["creator", "published_at", "known_at", "views"])
    df = df[df["views"] > 0].copy()
    df["creator"] = df["creator"].astype(str)
    df["creator"] = df["creator"].map(pseudonyms(df["creator"]))
    df = df[COLUMNS].sort_values(["published_at", "post_id"], kind="stable").reset_index(drop=True)
    return df, kind
