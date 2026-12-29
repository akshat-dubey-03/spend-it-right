"""Collect full upload histories for chosen public channels (YouTube Data API v3).

You need your own free API key from Google Cloud, in the YOUTUBE_API_KEY variable.
Read the YouTube API Services terms before using or keeping the data.

    python scripts/collect_youtube.py --channels channels.txt --out data/youtube.csv

channels.txt holds one channel ID (starts with UC) per line.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import urllib.parse
import urllib.request
from datetime import datetime, timezone

API = "https://www.googleapis.com/youtube/v3/"
FIELDS = ["channel_id", "video_id", "published_at", "recorded_at", "title", "category_id",
          "tag_count", "views", "likes", "comments", "comments_disabled", "followers"]


def call(path: str, **params) -> dict:
    params["key"] = os.environ["YOUTUBE_API_KEY"]
    with urllib.request.urlopen(API + path + "?" + urllib.parse.urlencode(params), timeout=30) as r:
        return json.load(r)


def channel_videos(channel_id: str, limit: int) -> list:
    info = call("channels", part="contentDetails,statistics", id=channel_id)["items"][0]
    uploads = info["contentDetails"]["relatedPlaylists"]["uploads"]
    ids, page = [], None
    while len(ids) < limit:
        extra = {"pageToken": page} if page else {}
        data = call("playlistItems", part="contentDetails", playlistId=uploads, maxResults=50, **extra)
        ids += [i["contentDetails"]["videoId"] for i in data["items"]]
        page = data.get("nextPageToken")
        if not page:
            break
    now = datetime.now(timezone.utc).isoformat()
    rows = []
    for start in range(0, len(ids[:limit]), 50):
        data = call("videos", part="snippet,statistics", id=",".join(ids[:limit][start:start + 50]))
        for v in data["items"]:
            s, st = v["snippet"], v["statistics"]
            if "viewCount" not in st:
                continue
            rows.append({
                "channel_id": channel_id, "video_id": v["id"], "published_at": s["publishedAt"],
                "recorded_at": now, "title": s["title"], "category_id": s["categoryId"],
                "tag_count": len(s.get("tags", [])), "views": st["viewCount"],
                "likes": st.get("likeCount", 0), "comments": st.get("commentCount", 0),
                "comments_disabled": "commentCount" not in st,
                # followers is today's figure, recorded after the post, so it is never a feature
                "followers": info["statistics"].get("subscriberCount", ""),
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channels", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--per-channel", type=int, default=100)
    args = parser.parse_args()
    if not os.getenv("YOUTUBE_API_KEY"):
        raise SystemExit("Set YOUTUBE_API_KEY first.")
    with open(args.channels) as handle:
        channels = [line.strip() for line in handle if line.strip()]
    with open(args.out, "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        writer.writeheader()
        for i, channel in enumerate(channels, 1):
            try:
                writer.writerows(channel_videos(channel, args.per_channel))
            except Exception as error:  # keep going; report without printing the key
                print(f"channel {i} failed: {type(error).__name__}")
    print("Saved", args.out)


if __name__ == "__main__":
    main()
