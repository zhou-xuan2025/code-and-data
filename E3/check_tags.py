"""Check the retrieval manifest against the archived preprocessing function. Standard library only."""
from pathlib import Path
import csv
import json
import sys

root = Path(__file__).resolve().parents[1] / "Records/work/Music4All_DMFF"
sys.dont_write_bytecode = True
sys.path.insert(0, str(root / "code"))
from prepare import top_tags

def rows(name):
    with (root / "manifests" / name).open(encoding="utf-8-sig", newline="") as fp:
        yield from csv.DictReader(fp)

def main():
    artists = {r["artist_id"]: r["split"] for r in rows("artist_splits.csv")}
    tracks = {r["track_id"]: (r["artist_id"], r["split"]) for r in rows("alignment.csv")
              if r["status"] == "retained"}
    seen = set()
    count = 0
    for r in rows("tracks.csv"):
        track, artist = r["track_id"], r["artist_id"]
        if tracks.pop(track, None) != (artist, r["split"]) or artists.get(artist) != r["split"]:
            raise ValueError(f"ID or split mismatch for {track}")
        seen.add(artist)
        tags = json.loads(r["tags_json"])
        if len(tags) != 5 or len(set(tags)) != 5 or json.loads(top_tags(r["tags_json"])) != tags:
            raise ValueError(f"Label or order mismatch for {track}")
        count += 1
    if tracks or seen != set(artists) or count != 106914 or len(seen) != 42518:
        raise ValueError("Manifest counts differ")
    print(f"Verified {count:,} tracks, {len(seen):,} artists and {count:,} ordered five-tag lists.")
    print("This checks consistency of the saved lists, not their origin.")

if __name__ == "__main__":
    main()
