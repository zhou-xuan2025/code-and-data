import argparse
import csv
import json
from collections import Counter
from functools import lru_cache
from itertools import combinations
from operator import index
from pathlib import Path

import numpy as np
from common import SEEDS, dump, summarize


@lru_cache(maxsize=131072)
def _labels(raw):
    labels = json.loads(raw)
    if not isinstance(labels, list) or len(labels) != 5:
        raise ValueError("Expected a ranked list of five tags")
    if any(not isinstance(t, str) or not t.strip() for t in labels):
        raise ValueError("Empty or invalid tag")
    tags = frozenset(t.strip().casefold() for t in labels)
    if len(tags) != 5:
        raise ValueError("Expected five different tags")
    return tags


def batch_relevance(rows, indices):
    positions = [index(i) for i in indices]
    if any(i < 0 or i >= len(rows) for i in positions):
        raise IndexError("Invalid track index")
    labels = [_labels(rows[i]["tags_json"]) for i in positions]
    ids = [rows[i]["track_id"] for i in positions]
    result = np.zeros((len(labels), len(labels)), dtype=np.bool_)
    for i, tags in enumerate(labels):
        for j in range(i):
            if ids[i] != ids[j] and len(tags & labels[j]) >= 3:
                result[i, j] = result[j, i] = True
    return result


def _counts(labels):
    ordered = [sorted(tags) for tags in labels]
    counts = np.zeros(len(labels), dtype=np.int64)
    for size, coefficient in ((3, 1), (4, -3), (5, 6)):
        frequencies = Counter(key for tags in ordered for key in combinations(tags, size))
        for i, tags in enumerate(ordered):
            counts[i] += coefficient * sum(frequencies[key] - 1 for key in combinations(tags, size))
    return counts


def _numpy_search(z):
    for start in range(0, len(z), 256):
        block = z[start : start + 256] @ z.T
        rr = np.arange(len(block))
        block[rr, start + rr] = -np.inf
        threshold = np.partition(block, -20, axis=1)[:, -20]
        for scores, cutoff in zip(block, threshold):
            candidates = np.flatnonzero(scores >= cutoff)
            order = candidates[np.argsort(-scores[candidates], kind="stable")[:20]]
            yield order, scores[order]


def _faiss_search(z):
    import faiss

    gallery = faiss.IndexFlatIP(z.shape[1])
    gallery.add(z)
    k = min(22, len(z))
    for start in range(0, len(z), 256):
        scores, ids = gallery.search(z[start : start + 256], k)
        for i, (s, idx) in enumerate(zip(scores, ids), start):
            keep = (idx >= 0) & (idx != i)
            idx, s = idx[keep], s[keep]
            if k < len(z) and s[19] == s[-1]:
                extra_s, extra_i = gallery.search(z[i : i + 1], len(z))
                keep = (extra_i[0] >= 0) & (extra_i[0] != i)
                idx, s = extra_i[0, keep], extra_s[0, keep]
            order = np.lexsort((idx, -s))[:20]
            yield idx[order], s[order]


def _csv(path, header, records):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(records)


def evaluate(rows, embeddings, weights=None, out=None, backend="numpy"):
    n = len(rows)
    if n < 21:
        raise ValueError("At least 21 tracks are required for top-20 retrieval")
    if {r["split"] for r in rows} not in ({"val"}, {"test"}):
        raise ValueError("Each evaluation must use only the validation or only the test partition")
    ids = [r["track_id"].strip() for r in rows]
    if len(set(ids)) != n or "" in ids:
        raise ValueError("Expected unique, nonempty track IDs")
    vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != n or not np.isfinite(vectors).all():
        raise ValueError("Expected a finite embedding matrix aligned with the tracks")
    search_vectors = vectors.astype(np.float64) if backend == "numpy" else vectors
    norms = np.linalg.norm(search_vectors, axis=1, keepdims=True)
    if np.any(norms <= 0) or not np.isfinite(norms).all():
        raise ValueError("Invalid embedding norm")
    z = search_vectors / norms
    gates = (
        np.asarray(weights, dtype=np.float32) if weights is not None else np.empty((n, 0), np.float32)
    )
    if gates.shape not in ((n, 3), (n, 0)) or not np.isfinite(gates).all():
        raise ValueError("Expected finite weights for audio, lyrics and cover")
    search = {"numpy": _numpy_search, "faiss": _faiss_search}.get(backend)
    if search is None:
        raise ValueError("Unknown search backend")
    labels = [_labels(r["tags_json"]) for r in rows]
    counts = _counts(labels)
    ranking = np.empty((n, 20), dtype=np.int64)
    cosines = np.empty((n, 20), dtype=z.dtype)
    hit = np.empty((n, 20), dtype=np.bool_)
    for i, (order, scores) in enumerate(search(z)):
        ranking[i] = order
        cosines[i] = np.clip(scores, -1, 1)
        hit[i] = [len(labels[i] & labels[j]) >= 3 for j in order]
    ranks = np.arange(1, 21)
    discount = 1.0 / np.log2(ranks + 1)
    cumulative = np.cumsum(hit, axis=1)
    precision = cumulative / ranks
    recall = cumulative / np.maximum(1, counts[:, None])
    dcg = np.cumsum(hit * discount, axis=1)
    ideal = np.cumsum((ranks <= counts[:, None]) * discount, axis=1)
    ndcg = dcg / np.maximum(1.0, ideal)
    ap = (precision[:, :10] * hit[:, :10]).sum(axis=1) / np.clip(counts, 1, 10)
    per_query = {"AP@10": ap}
    for k in (5, 10, 20):
        for key, values in (("P", precision), ("R", recall), ("NDCG", ndcg)):
            per_query[f"{key}@{k}"] = values[:, k - 1]
    metrics = {
        "MAP@10" if key == "AP@10" else key: float(values.mean()) for key, values in per_query.items()
    }
    nonempty = int(np.count_nonzero(counts))
    metrics.update(total=n, queries_with_relevant=nonempty, queries_without_relevant=n - nonempty)
    if out is not None:
        out = Path(out)
        out.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(
            out / "test_embeddings.npz", track_ids=np.asarray(ids), embeddings=vectors, weights=gates
        )
        _csv(
            out / "top20.csv",
            ["query_id", "rank", "candidate_id", "cosine", "relevant"],
            (
                (ids[i], k + 1, ids[j], float(cosines[i, k]), int(hit[i, k]))
                for i, order in enumerate(ranking)
                for k, j in enumerate(order)
            ),
        )
        gate_names = ["audio_weight", "lyrics_weight", "cover_weight"] if gates.shape[1] else []
        _csv(
            out / "queries.csv",
            ["query_id", "artist_id", "relevant_count", *per_query, *gate_names],
            (
                (
                    ids[i],
                    rows[i]["artist_id"],
                    int(counts[i]),
                    *(float(v[i]) for v in per_query.values()),
                    *gates[i].tolist(),
                )
                for i in range(n)
            ),
        )
        _csv(out / "ndcg_at_k.csv", ["k", "ndcg"], enumerate(ndcg.mean(axis=0), 1))
    return metrics


def main():
    base = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Run cosine retrieval on test embeddings.")
    parser.add_argument("--data", type=Path, default=base / "manifests" / "tracks.csv")
    parser.add_argument("--runs", type=Path, default=base / "runs")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--backend", choices=("numpy", "faiss"), default="numpy")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be distinct")
    if args.out.exists():
        parser.error("Choose a new output directory")
    with args.data.open(encoding="utf-8-sig", newline="") as f:
        rows = {r["track_id"]: r for r in csv.DictReader(f) if r["split"] == "test"}
    runs = args.out / "runs"
    for seed in args.seeds:
        name = f"seed_{seed}"
        with np.load(args.runs / name / "test_embeddings.npz", allow_pickle=False) as data:
            ids = data["track_ids"].tolist()
            if len(ids) != len(rows) or set(ids) != rows.keys():
                raise ValueError(f"Test track identifiers differ for seed {seed}")
            ordered = [rows[k] for k in ids]
            scores = evaluate(
                ordered, data["embeddings"], data.get("weights"), runs / name, args.backend
            )
        dump(runs / name / "metrics.json", dict(seed=seed, operation="evaluate_rankings", test=scores))
        print(seed, "MAP@10", scores["MAP@10"], flush=True)
    summarize(runs, args.seeds, args.out / "reports")


if __name__ == "__main__":
    main()
