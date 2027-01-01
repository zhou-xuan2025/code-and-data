import argparse
import csv
import json
import math
import unicodedata
from collections import Counter
from pathlib import Path
from common import SPLITS, dump, split_data, write_csv


MEDIA = ("audio_path", "lyrics_path", "cover_path")
COLUMNS = ("track_id", "artist_id", "album_id", *MEDIA, "split", "tags_json")


def media_path(root, value):
    path = (root / value).resolve()
    if root not in path.parents or not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or invalid media file: {value}")
    return path.relative_to(root).as_posix()


def weighted_tags(pairs):
    weights = {}
    for key, val in pairs:
        label = " ".join(unicodedata.normalize("NFC", key).casefold().split())
        if not label or type(val) not in (int, float) or not math.isfinite(val) or val < 0:
            raise ValueError("invalid_tag_or_weight")
        if label in weights:
            raise ValueError("duplicate_tag")
        weights[label] = val
    return weights


def top_tags(raw):
    tags = json.loads(raw, object_pairs_hook=weighted_tags)
    if isinstance(tags, dict):
        tags = sorted(tags, key=lambda label: (-tags[label], label))
    if not isinstance(tags, list) or not all(isinstance(v, str) for v in tags):
        raise ValueError("Expected ordered tags or numeric tag weights")
    ranked = [" ".join(unicodedata.normalize("NFC", t).casefold().split()) for t in tags[:5]]
    if len(set(ranked)) != 5 or not all(ranked):
        raise ValueError("Expected five distinct tags")
    return json.dumps(ranked, ensure_ascii=False, separators=(",", ":"))


def prepare(manifest, root, out):
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    tracks, artists, recordings = {}, {}, {}
    counts = Counter()
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not set(COLUMNS).issubset(fields):
            raise ValueError("Required fields: " + ", ".join(COLUMNS))
        for raw in reader:
            row = {k: (raw.get(k) or "").strip() for k in COLUMNS}
            tid, aid, split = row["track_id"], row["artist_id"], row["split"]
            if not tid or not aid or not row["album_id"] or split not in SPLITS:
                raise ValueError(f"Invalid identifier or split on line {reader.line_num}")
            if tid in tracks:
                if tracks[tid]["artist_id"] != aid or tracks[tid]["split"] != split:
                    raise ValueError(f"Inconsistent split or artist for {tid}")
                continue
            if artists.setdefault(aid, split) != split:
                raise ValueError(f"Artist {aid} belongs to multiple splits")
            for key in MEDIA:
                row[key] = media_path(root, row[key])
            if recordings.setdefault(row["audio_path"], split) != split:
                raise ValueError(f"Audio for {tid} belongs to multiple splits")
            row["tags_json"] = top_tags(row["tags_json"])
            tracks[tid] = row
            counts[aid] += 1
    if not tracks:
        raise ValueError("Empty training manifest")
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "tracks.csv", list(tracks.values()))
    _, sizes = split_data(out / "tracks.csv")
    write_csv(
        out / "artist_splits.csv",
        [dict(artist_id=a, split=s, tracks=counts[a]) for a, s in artists.items()],
    )
    with (out / "alignment.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS[:-1], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(tracks.values())
    dump(out / "dataset.json", dict(unit="track", retained=len(tracks), split_counts=sizes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("manifest", "root", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    prepare(**vars(parser.parse_args()))
