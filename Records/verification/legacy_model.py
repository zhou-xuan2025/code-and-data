import math
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


DIM = 768
HEADS = 12
LAYERS = 6
LOSS_WEIGHTS = (0.5, 1.0, 1.0, 0.3, 0.1, 1e-4)
TEMPERATURE = 0.07
MARGIN = 0.3


def _load_weights(path):
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    for k in ("state_dict", "model"):
        if k in state and isinstance(state[k], dict):
            state = state[k]
            break
    if state and all(k.startswith("module.") for k in state):
        state = {k[7:]: v for k, v in state.items()}
    return state


def _audio_cnn(path):
    from torchvision.models import resnet50

    net = resnet50(weights=None)
    net.load_state_dict(_load_weights(path), strict=True)
    rgb = net.conv1.weight.detach()
    net.conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
    with torch.no_grad():
        net.conv1.weight.copy_(rgb.mean(dim=1, keepdim=True))
    block = net.layer4[0]
    block.conv2.stride = (2, 1)
    block.downsample[0].stride = (2, 1)
    block.stride = (2, 1)
    return nn.Sequential(*list(net.children())[:-2])


def _lyrics_encoder(path):
    from transformers import RobertaModel

    encoder, info = RobertaModel.from_pretrained(
        str(path), local_files_only=True, add_pooling_layer=False, output_loading_info=True
    )
    if encoder.config.hidden_size != DIM or info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError("Expected a complete local RoBERTa-base encoder with hidden size 768")
    return encoder


def _image_encoder(path):
    import timm

    net = timm.create_model("vit_base_patch16_224", pretrained=False)
    net.load_state_dict(_load_weights(path), strict=True)
    net.reset_classifier(0)
    return net


@contextmanager
def _restore_batch_norm(module):
    values = [
        (b, b.clone())
        for layer in module.modules()
        if isinstance(layer, nn.modules.batchnorm._BatchNorm)
        for b in layer.buffers()
        if b is not None
    ]
    try:
        yield
    finally:
        with torch.no_grad():
            for dst, src in values:
                dst.copy_(src)


def _stack():
    return nn.ModuleList(
        nn.TransformerEncoderLayer(DIM, HEADS, DIM * 4, 0.1, "gelu", batch_first=True, norm_first=True)
        for _ in range(LAYERS)
    )


def _positions(x):
    i = torch.arange(x.size(1), device=x.device, dtype=torch.float32)
    f = torch.arange(0, x.size(-1), 2, device=x.device, dtype=torch.float32)
    angle = i[:, None] * torch.exp(-math.log(10000.0) * f[None] / x.size(-1))
    return torch.stack((angle.sin(), angle.cos()), -1).flatten(1).to(x.dtype)


class DMFF(nn.Module):
    def __init__(self, resnet_path, text_path, vit_path, activation_checkpointing=True):
        super().__init__()
        self.activation_checkpointing = activation_checkpointing
        self.cnn = _audio_cnn(resnet_path)
        self.lyrics = _lyrics_encoder(text_path)
        self.image = _image_encoder(vit_path)
        self.audio_projection = nn.Linear(2048, DIM)
        self.temporal = _stack()
        self.audio_norm = nn.LayerNorm(DIM)
        self.directions = tuple((i, j) for i in range(3) for j in range(3) if i != j)
        self.pairwise = nn.ModuleList(
            nn.MultiheadAttention(DIM, HEADS, batch_first=True) for _ in self.directions
        )
        self.gate = nn.Sequential(nn.Linear(3 * DIM, DIM), nn.ReLU(), nn.Linear(DIM, 3))
        self.fusion = _stack()
        self.output_norm = nn.LayerNorm(DIM)
        self.decoders = nn.ModuleList(
            nn.Sequential(nn.Linear(DIM, DIM), nn.ReLU(), nn.Linear(DIM, DIM)) for _ in range(3)
        )

    def _call(self, fn, *args):
        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
            if fn is self.cnn:
                return checkpoint(
                    fn,
                    *args,
                    use_reentrant=False,
                    context_fn=lambda: (nullcontext(), _restore_batch_norm(self.cnn))
                )
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def _text_tokens(self, ids, mask):
        return self.lyrics(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state

    def _encode(self, mel, ids, mask, pixels):
        audio = self._call(self.cnn, mel).mean(dim=2).transpose(1, 2)
        audio = self.audio_projection(audio)
        audio = audio + _positions(audio)
        for layer in self.temporal:
            audio = self._call(layer, audio)
        audio = self.audio_norm(audio)
        text = self._call(self._text_tokens, ids, mask)
        visual = self._call(self.image.forward_features, pixels)
        vectors = torch.stack((audio.mean(1), text[:, 0], visual.mean(1)), dim=1)
        return vectors, (audio, text, visual)

    def encode_views(self, mel, ids, mask, pixels):
        return {"global_vectors": self._encode(mel, ids, mask, pixels)[0]}

    def _fuse(self, vectors, tokens, mask):
        updates = [[], [], []]
        for (i, j), attention in zip(self.directions, self.pairwise):
            padding = ~mask.bool() if j == 1 else None
            cross, _ = attention(
                vectors[:, i : i + 1], tokens[j], tokens[j], key_padding_mask=padding, need_weights=False
            )
            updates[i].append(cross[:, 0])
        context = torch.stack([(a + b) * 0.5 for a, b in updates], 1)
        weights = self.gate(vectors.flatten(1)).softmax(-1)
        w = weights.unsqueeze(-1)
        sequence = w * vectors + (1 - w) * context
        for layer in self.fusion:
            sequence = self._call(layer, sequence)
        return self.output_norm(sequence).mean(dim=1), weights

    def forward(self, mel, ids, mask, pixels, aug1=None, aug2=None):
        if (aug1 is None) != (aug2 is None):
            raise ValueError("Provide both augmented views together")
        vectors, tokens = self._encode(mel, ids, mask, pixels)
        fused, weights = self._fuse(vectors, tokens, mask)
        main = dict(fused=fused, weights=weights, global_vectors=vectors)
        if self.training:
            main["reconstructed"] = torch.stack([d(fused) for d in self.decoders], 1)
        if aug1 is None:
            return main
        return main, self.encode_views(*aug1), self.encode_views(*aug2)

    def projection_penalty(self):
        value = self.audio_projection.weight.float().square().sum()
        for m in self.modules():
            if isinstance(m, nn.MultiheadAttention):
                value = (
                    value
                    + m.in_proj_weight.float().square().sum()
                    + m.out_proj.weight.float().square().sum()
                )
        return value


def _intra_modal(aug1, aug2, eye):
    x = F.normalize(aug1["global_vectors"].float(), dim=-1).transpose(0, 1)
    y = F.normalize(aug2["global_vectors"].float(), dim=-1).transpose(0, 1)
    positive = (x * y).sum(-1, keepdim=True) / TEMPERATURE
    negatives = torch.bmm(x, x.transpose(1, 2)) / TEMPERATURE
    logits = torch.cat((positive, negatives.masked_fill(eye, -torch.inf)), -1)
    return (torch.logsumexp(logits, -1) - positive.squeeze(-1)).mean(1).sum()


def _cross_modal(vectors):
    x = F.normalize(vectors.float(), dim=-1).transpose(0, 1)
    logits = torch.bmm(x, x.roll(1, 0).transpose(1, 2)) / TEMPERATURE
    paired = logits.diagonal(dim1=1, dim2=2)
    loss = 0.5 * (torch.logsumexp(logits, 1) + torch.logsumexp(logits, 2)) - paired
    return loss.mean(1).sum()


def _ranking(fused, relevant, eye):
    x = F.normalize(fused.float(), dim=-1)
    distance = 1 - x @ x.T
    positive = relevant & ~eye
    negative = ~relevant & ~eye
    anchors = positive.any(1) & negative.any(1)
    selector = torch.rand_like(distance).masked_fill(~positive, -1).argmax(1, keepdim=True)
    dp = distance.gather(1, selector)
    semi = negative & (distance > dp) & (distance < dp + MARGIN)
    selected = torch.where(semi.any(1, keepdim=True), semi, negative)
    dn = distance.masked_fill(~selected, 3.0).min(1).values
    losses = F.relu(dp.squeeze(1) - dn + MARGIN)
    return (losses * anchors).sum() / anchors.sum().clamp_min(1)


def objective(model, main, aug1, aug2, relevant):
    module = getattr(model, "module", model)
    vectors = main["global_vectors"]
    n = vectors.size(0)
    if relevant.shape != (n, n) or relevant.dtype != torch.bool:
        raise ValueError("Expected a square Boolean relevance matrix for the current batch")
    eye = torch.eye(n, device=vectors.device, dtype=torch.bool)
    with torch.autocast(device_type=vectors.device.type, enabled=False):
        decoded = main.get("reconstructed")
        if decoded is None:
            decoded = torch.stack([decoder(main["fused"].float()) for decoder in module.decoders], 1)
        terms = {
            "intra": _intra_modal(aug1, aug2, eye),
            "cross": _cross_modal(vectors),
            "triplet": _ranking(main["fused"], relevant.to(vectors.device), eye),
            "reconstruction": (vectors.float() - decoded.float()).square().sum((1, 2)).mean(),
            "balance": (main["weights"].float() - 1 / 3).abs().sum(1).mean(),
            "regularization": module.projection_penalty(),
        }
        loss = sum(coefficient * term for coefficient, term in zip(LOSS_WEIGHTS, terms.values()))
    return loss, {key: value.detach() for key, value in terms.items()}
