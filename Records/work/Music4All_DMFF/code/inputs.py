import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


RATE = 22050
LIMIT = 512


def tokenizer_at(path):
    from transformers import RobertaTokenizerFast

    local = Path(path).resolve(strict=True)
    tok = RobertaTokenizerFast.from_pretrained(str(local), local_files_only=True)
    if None in (tok.pad_token_id, tok.mask_token_id, tok.bos_token_id, tok.eos_token_id):
        raise ValueError("Incomplete RoBERTa vocabulary")
    return tok


def read_tokens(tokenizer, path):
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        raise ValueError("Empty lyrics at " + str(path))
    tokens = tokenizer.encode(text, add_special_tokens=False, verbose=False)
    if not tokens:
        raise ValueError("Empty token sequence at " + str(path))
    return tokens


def lyric_input(tokenizer, tokens, augment=False):
    limit = min(LIMIT - 2, len(tokens))
    length = random.randint(min(128, limit), limit) if augment else limit
    start = random.randint(0, len(tokens) - length) if augment else 0
    body = list(tokens[start : start + length])
    if augment:
        for i in random.sample(range(length), round(0.15 * length)):
            body[i] = tokenizer.mask_token_id
    ids = tokenizer.build_inputs_with_special_tokens(body)
    padding = LIMIT - len(ids)
    if padding < 0:
        raise ValueError("Tokenizer boundary length")
    return (
        torch.tensor(ids + [tokenizer.pad_token_id] * padding),
        torch.tensor([1] * len(ids) + [0] * padding),
    )


def waveform(path):
    import librosa

    y, _ = librosa.load(str(path), sr=RATE, mono=True, dtype=np.float32, duration=30.25)
    if not np.isfinite(y).all() or abs(len(y) - 30 * RATE) > RATE * 0.25:
        raise ValueError("Invalid audio length or samples at " + str(path))
    return librosa.util.fix_length(y, size=30 * RATE)


def spectrogram(y, augment=False):
    import librosa

    if augment:
        pos = random.randint(0, len(y) - 10 * RATE)
        y = y[pos : pos + 10 * RATE] * (10 ** (random.uniform(-6.0, 6.0) / 20))
    power = librosa.feature.melspectrogram(
        y=y, sr=RATE, n_fft=2048, hop_length=512, n_mels=128, power=2.0
    )
    mel = torch.as_tensor(librosa.power_to_db(power, ref=1.0, top_db=80), dtype=torch.float32)
    if augment:
        for axis, maximum in ((0, 16), (1, 32)):
            width = random.randint(1, maximum)
            start = random.randint(0, mel.shape[axis] - width)
            mel.narrow(axis, start, width).fill_(mel.min().item())
    return mel.unsqueeze(0)


def vision(augment):
    from torchvision import transforms as T

    ops = (
        [
            T.RandomResizedCrop(224, scale=(0.6, 1.0), antialias=True),
            T.RandomHorizontalFlip(0.5),
            T.ColorJitter(0.4, 0.4, 0.4, 0.1),
            T.RandomGrayscale(0.2),
        ]
        if augment
        else [T.Resize((224, 224), antialias=True)]
    )
    return T.Compose(ops + [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


class TrackDataset(Dataset):
    def __init__(self, rows, root, text_path, train=False):
        self.rows = rows
        self.root = Path(root).resolve(strict=True)
        self.tokenizer = tokenizer_at(text_path)
        self.train = train
        self.clean = vision(False)
        self.augmented = vision(True) if train else None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from PIL import Image

        row = self.rows[index]
        y = waveform(self.root / row["audio_path"])
        tokens = read_tokens(self.tokenizer, self.root / row["lyrics_path"])
        with Image.open(self.root / row["cover_path"]) as source:
            im = source.convert("RGB")
        if im.size != (640, 640):
            raise ValueError("Invalid cover shape")

        def view(augmented):
            ids, mask = lyric_input(self.tokenizer, tokens, augmented)
            pixels = (self.augmented if augmented else self.clean)(im)
            return spectrogram(y, augmented), ids, mask, pixels

        result = {"index": index, "main": view(False)}
        if self.train:
            result.update(aug1=view(True), aug2=view(True))
        return result
