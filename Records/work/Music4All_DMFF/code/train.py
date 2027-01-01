import argparse
import json
import math
import platform
import random
import time
from pathlib import Path
from common import SEEDS, MODALITIES, dump, now, split_data, write_csv


def options():
    p = argparse.ArgumentParser()
    for name in ("data", "root", "resnet", "text", "vit", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--backend", choices=["numpy", "faiss"], default="numpy")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--eval-batch", type=int, default=32)
    p.add_argument("--accumulate", type=int, default=1)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--fp32", action="store_true")
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0 or max(args.seeds) >= 2 ** 32:
        p.error("Seeds must be unique uint32 values")
    if (
        args.batch < 2
        or min(args.eval_batch, args.patience, args.accumulate, args.epochs) < 1
        or args.workers < 0
    ):
        p.error("Invalid training parameters")
    for n in ("data", "resnet", "vit"):
        if not getattr(args, n).is_file():
            p.error("Missing " + n + " file")
    for n in ("root", "text"):
        if not getattr(args, n).is_dir():
            p.error("Missing " + n + " directory")
    return args


def record(folder, event, **data):
    with (folder / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(time=now(), event=event, **data), allow_nan=False) + "\n")


def checkpoint(path, payload):
    import torch

    tmp = path.with_suffix(".part")
    torch.save(payload, tmp)
    tmp.replace(path)


def batches(dataset, args, training):
    from torch.utils.data import DataLoader

    return DataLoader(
        dataset,
        batch_size=args.batch if training else args.eval_batch,
        shuffle=training,
        num_workers=args.workers,
        pin_memory=args.device == "cuda",
        drop_last=training and len(dataset) % args.batch == 1,
    )


def move(values, device):
    return tuple(t.to(device, non_blocking=True) for t in values)


def infer(model, loader, args):
    import torch
    import numpy as np

    model.eval()
    vectors = []
    weights = []
    order = []
    with torch.no_grad():
        for b in loader:
            result = model(*move(b["main"], args.device))
            vectors.append(result["fused"].float().cpu().numpy())
            weights.append(result["weights"].float().cpu().numpy())
            order.extend(b["index"].tolist())
    if order != list(range(len(loader.dataset))):
        raise RuntimeError("Unexpected embedding order")
    return np.concatenate(vectors), np.concatenate(weights)


def fit(args, part, sizes, seed):
    import numpy as np
    import torch
    from inputs import TrackDataset
    from model import DMFF, objective
    from retrieval import batch_relevance, evaluate

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    net = DMFF(args.resnet, args.text, args.vit).to(args.device)
    n_gpu = torch.cuda.device_count() if args.device == "cuda" else 0
    model = torch.nn.DataParallel(net) if n_gpu > 1 else net
    loaders = {
        s: batches(TrackDataset(r, args.root, args.text, train=s == "train"), args, s == "train")
        for s, r in part.items()
    }
    train = loaders["train"]
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    amp = bool(n_gpu and not args.fp32)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    path = args.out / f"seed_{seed}"
    path.mkdir(parents=True, exist_ok=False)
    config = dict(
        dataset="Music4All-Onion",
        unit="track",
        modalities=MODALITIES,
        method="DMFF",
        seed=seed,
        splits=sizes,
        network=dict(width=768, heads=12, depth=6),
        optimizer="AdamW",
        lr=1e-4,
        weight_decay=0.01,
        scheduler="cosine",
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch,
        accumulation=args.accumulate,
        effective_batch_size=args.batch * args.accumulate,
        eval_batch=args.eval_batch,
        ranking="cosine",
        backend=args.backend,
        selection="maximum validation MAP@10; first on ties",
        tau=0.07,
        margin=0.3,
        loss_weights=[0.5, 1.0, 1.0, 0.3, 0.1, 0.0001],
        python=platform.python_version(),
        torch=str(torch.__version__),
        device=args.device,
        gpus=[torch.cuda.get_device_name(i) for i in range(n_gpu)],
        amp=amp,
        started_utc=now(),
    )
    dump(path / "run.json", config)
    record(path, "start", seed=seed)
    history = []
    best = -1.0
    best_epoch = 0
    started = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        model.train()
        lr = opt.param_groups[0]["lr"]
        sums = {}
        seen = 0
        t = time.monotonic()
        opt.zero_grad(set_to_none=True)
        for j, b in enumerate(train):
            ids = b["index"].tolist()
            rel = torch.as_tensor(
                batch_relevance(part["train"], ids), device=args.device, dtype=torch.bool
            )
            factor = min(args.accumulate, len(train) - j // args.accumulate * args.accumulate)
            with torch.autocast(device_type=args.device, dtype=torch.float16, enabled=amp):
                output = model(
                    *move(b["main"], args.device),
                    aug1=move(b["aug1"], args.device),
                    aug2=move(b["aug2"], args.device),
                )
                loss, terms = objective(net, *output, rel)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Loss {epoch}:{j+1}")
            scaler.scale(loss / factor).backward()
            stepped = (j + 1) % args.accumulate == 0 or j + 1 == len(train)
            if stepped:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            values = {"loss": float(loss.detach()), **{k: float(v) for k, v in terms.items()}}
            for k, v in values.items():
                sums[k] = sums.get(k, 0.0) + v * len(ids)
            seen += len(ids)
            record(
                path,
                "batch",
                epoch=epoch,
                step=j + 1,
                items=len(ids),
                anchors=int(rel.any(dim=1).sum()),
                **values,
            )
            del output, loss, terms, b, rel
        scheduler.step()
        z, w = infer(model, loaders["val"], args)
        result = evaluate(part["val"], z, weights=w, backend=args.backend)
        score = float(result["MAP@10"])
        if not math.isfinite(score):
            raise FloatingPointError("Validation MAP@10")
        row = dict(
            epoch=epoch,
            lr=lr,
            items=seen,
            seconds=time.monotonic() - t,
            **{"train_" + k: v / seen for k, v in sums.items()},
            **{"val_" + k: v for k, v in result.items()},
        )
        history.append(row)
        write_csv(path / "history.csv", history)
        record(path, "epoch", **row)
        print(seed, epoch, "loss", row["train_loss"], "validation MAP@10", score, flush=True)
        if score > best:
            best = score
            best_epoch = epoch
            checkpoint(
                path / "best.pt",
                dict(state_dict=net.state_dict(), epoch=epoch, seed=seed, validation_map10=score),
            )
        if epoch - best_epoch >= args.patience:
            break
    checkpoint(
        path / "last.pt",
        dict(
            state_dict=net.state_dict(),
            optimizer=opt.state_dict(),
            epoch=epoch,
            seed=seed,
            scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(),
        ),
    )
    del opt, scheduler
    best_state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(best_state["state_dict"])
    del best_state
    z, w = infer(model, loaders["test"], args)
    scores = evaluate(part["test"], z, weights=w, out=path, backend=args.backend)
    result = dict(
        seed=seed,
        best_epoch=best_epoch,
        epochs_completed=len(history),
        validation_map10=best,
        test=scores,
        finished_utc=now(),
        elapsed_seconds=time.monotonic() - started,
    )
    dump(path / "metrics.json", result)
    record(path, "complete", **result)
    print(seed, "test MAP@10", scores["MAP@10"], flush=True)


def main():
    a = options()
    part, sizes = split_data(a.data)
    import torch

    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Choose --device cpu for CPU execution.")
    for k in a.seeds:
        if (a.out / f"seed_{k}").exists():
            raise FileExistsError(a.out / f"seed_{k}")
    for k in a.seeds:
        fit(a, part, sizes, k)


if __name__ == "__main__":
    main()
