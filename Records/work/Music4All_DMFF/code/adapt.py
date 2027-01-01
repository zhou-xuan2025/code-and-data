import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from inputs import lyric_input, read_tokens, tokenizer_at


class Lyrics(Dataset):
    def __init__(self, data, root, tokenizer):
        self.tokenizer = tokenizer
        self.paths = []
        artists = {}
        seen = set()
        with data.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                track, artist, split = row["track_id"], row["artist_id"], row["split"]
                if not track or track in seen or not artist or split not in ("train", "val", "test"):
                    raise ValueError("Invalid track or split")
                seen.add(track)
                if artists.setdefault(artist, split) != split:
                    raise ValueError("Artist overlap across partitions")
                if split == "train":
                    path = (root / row["lyrics_path"]).resolve(strict=True)
                    if root not in path.parents:
                        raise ValueError("Lyrics path outside media root")
                    self.paths.append(path)
        if not self.paths:
            raise ValueError("No training lyrics")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        tokens = read_tokens(self.tokenizer, self.paths[index])
        ids, mask = lyric_input(self.tokenizer, tokens)
        return {"input_ids": ids, "attention_mask": mask}


def run(a):
    from transformers import DataCollatorForLanguageModeling, RobertaForMaskedLM

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    a.out.mkdir(exist_ok=True, parents=True)
    if any(a.out.iterdir()):
        raise FileExistsError(a.out)
    device = torch.device(a.device)
    tok = tokenizer_at(a.text)
    training = Lyrics(a.data, a.root.resolve(strict=True), tok)
    collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=True, mlm_probability=0.15)
    loader = DataLoader(training, batch_size=a.batch, shuffle=True, collate_fn=collator)
    model = RobertaForMaskedLM.from_pretrained(str(a.text.resolve(strict=True)), local_files_only=True)
    if model.config.hidden_size != 768 or len(tok) != model.config.vocab_size:
        raise ValueError("Expected RoBERTa-base with matching tokenizer")
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    info = dict(
        seed=a.seed,
        train_count=len(training),
        batch_size=a.batch,
        epochs=2,
        lr=a.lr,
        weight_decay=0.01,
        mask_probability=0.15,
        history=[],
    )
    with (a.out / "mlm.jsonl").open("x", encoding="utf-8") as log:
        for epoch in (1, 2):
            total = count = 0
            for i, b in enumerate(loader, 1):
                size = int(b["labels"].ne(-100).sum())
                if not size:
                    continue
                optimizer.zero_grad(set_to_none=True)
                loss = model(**{k: t.to(device) for k, t in b.items()}).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite MLM loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total += size * loss.item()
                count += size
                log.write(
                    json.dumps(dict(epoch=epoch, step=i, masked_tokens=size, loss=loss.item())) + "\n"
                )
            if not count:
                raise ValueError("No masked targets available")
            summary = dict(epoch=epoch, tokens=count, loss=total / count)
            info["history"].append(summary)
            log.flush()
            print(json.dumps(summary), flush=True)
    model.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    (a.out / "adaptation.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    for name in ("data", "root", "text", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())


if __name__ == "__main__":
    main()
