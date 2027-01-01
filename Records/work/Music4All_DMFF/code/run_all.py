import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from common import SEEDS, summarize


def main():
    p = argparse.ArgumentParser()
    for n in ("manifest", "root", "resnet", "text", "vit", "out"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--eval-batch", type=int, default=32)
    p.add_argument("--mlm-batch", type=int, default=8)
    p.add_argument("--accumulate", type=int, default=1)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--backend", choices=["faiss", "numpy"], default="numpy")
    p.add_argument("--fp32", action="store_true")
    a = p.parse_args()
    if len(set(a.seeds)) != len(a.seeds) or min(a.seeds) < 0 or max(a.seeds) >= 2 ** 32:
        p.error("Seeds must be unique uint32 values")
    if (
        a.batch < 2
        or min(a.eval_batch, a.mlm_batch, a.accumulate, a.epochs, a.patience) < 1
        or a.workers < 0
    ):
        p.error("Invalid training parameters")
    for f in (a.manifest, a.resnet, a.vit):
        if not f.is_file():
            p.error("Missing file: " + str(f))
    for d in (a.root, a.text):
        if not d.is_dir():
            p.error("Missing directory: " + str(d))
    libs = [
        "torch",
        "torchvision",
        "numpy",
        "transformers",
        "timm",
        "librosa",
        "soundfile",
        "safetensors",
        "PIL",
    ]
    if a.backend == "faiss":
        libs.append("faiss")
    absent = [key for key in libs if importlib.util.find_spec(key) is None]
    if absent:
        p.error("Missing packages: " + ", ".join(absent))
    a.out.mkdir(parents=True, exist_ok=False)
    env = dict(
        os.environ,
        PYTHONUTF8="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )

    def call(name, *args):
        script = Path(__file__).resolve().with_name(name + ".py")
        subprocess.run([sys.executable, "-B", "-u", str(script), *map(str, args)], env=env, check=True)

    prepared = a.out / "manifests"
    call("prepare", "--manifest", a.manifest, "--root", a.root, "--out", prepared)
    data = prepared / "tracks.csv"
    runs = a.out / "runs"
    for seed in a.seeds:
        text = a.out / "mlm" / f"seed_{seed}"
        call(
            "adapt",
            "--data",
            data,
            "--root",
            a.root,
            "--text",
            a.text,
            "--out",
            text,
            "--seed",
            seed,
            "--batch",
            a.mlm_batch,
            "--device",
            a.device,
        )
        call(
            "train",
            "--data",
            data,
            "--root",
            a.root,
            "--resnet",
            a.resnet,
            "--text",
            text,
            "--vit",
            a.vit,
            "--out",
            runs,
            "--seeds",
            seed,
            "--device",
            a.device,
            "--batch",
            a.batch,
            "--eval-batch",
            a.eval_batch,
            "--accumulate",
            a.accumulate,
            "--epochs",
            a.epochs,
            "--patience",
            a.patience,
            "--workers",
            a.workers,
            "--backend",
            a.backend,
            *(["--fp32"] if a.fp32 else []),
        )
    summarize(runs, a.seeds, a.out / "reports")


if __name__ == "__main__":
    main()
