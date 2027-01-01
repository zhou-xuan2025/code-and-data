import csv
import statistics
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

SEEDS = (42, 123, 456, 789, 1011)
MODALITIES = ("audio", "lyrics", "cover")
METRICS = ("MAP@10", "NDCG@10", "P@10", "R@10", "NDCG@5", "P@5", "R@5", "NDCG@20", "P@20", "R@20")
SPLITS = ("train", "val", "test")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dump(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def split_data(path):
    rows = read_csv(path)
    if not rows or {r["split"] for r in rows} != set(SPLITS):
        raise ValueError("Expected train, val and test")
    partitions = {s: [] for s in SPLITS}
    artists = {}
    tracks = set()
    for r in rows:
        t, a, s = r["track_id"].strip(), r["artist_id"].strip(), r["split"]
        if not t or not a or t in tracks or artists.setdefault(a, s) != s:
            raise ValueError("Duplicate track or artist across splits: " + t)
        tags = json.loads(r["tags_json"])
        if (
            not isinstance(tags, list)
            or len(tags) != 5
            or len(set(tags)) != 5
            or not all(isinstance(x, str) and x.strip() for x in tags)
        ):
            raise ValueError("Expected five distinct ordered tags: " + t)
        tracks.add(t)
        partitions[s].append(r)
    counts = Counter(artists.values())
    sizes = {k: dict(tracks=len(v), artists=counts[k]) for k, v in partitions.items()}
    if len(partitions["train"]) < 2 or min(len(partitions[s]) for s in ("val", "test")) < 21:
        raise ValueError("Need at least two training tracks and 21 tracks per retrieval split")
    return partitions, sizes


def summarize(runs, seeds, reports):
    records, curves = [], []
    for seed in seeds:
        path = runs / f"seed_{seed}"
        result = read(path / "metrics.json")
        scores = result["test"]
        row = {"seed": seed, "queries": scores["total"]}
        for key in ("epochs_completed", "best_epoch", "validation_map10"):
            if key in result:
                row[key] = result[key]
        row.update({key: scores[key] for key in METRICS})
        row["hits_at_10"] = round(scores["P@10"] * scores["total"] * 10)
        row["mean_hits_at_10"] = row["hits_at_10"] / scores["total"]
        records.append(row)
        curves.append(read_csv(path / "ndcg_at_k.csv"))

    def stats(values):
        return dict(
            n=len(values),
            mean=statistics.mean(values),
            sample_sd=statistics.stdev(values) if len(values) > 1 else None,
        )

    reports.mkdir(parents=True, exist_ok=True)
    write_csv(reports / "seed_metrics.csv", records)
    write_csv(
        reports / "summary.csv",
        [dict(metric=key, **stats([row[key] for row in records])) for key in METRICS],
    )
    write_csv(
        reports / "ndcg_at_k.csv",
        [dict(k=i + 1, **stats([float(c[i]["ndcg"]) for c in curves])) for i in range(20)],
    )
